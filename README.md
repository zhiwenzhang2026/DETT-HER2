# DETT

## Class-aware consensus delivery v6

This version adds a final HER2-stage consensus-distillation implementation to the
preserved v4 auxiliary transfer pipeline. It supports **two separate tasks**:
`--classes 3` (HER2-0/low/positive) and `--classes 2` (zero+low/positive).
Each task and repetition requires its own three CE teacher checkpoints; a teacher bank
from the other task is rejected. v4 and its ZIP remain unchanged.

The implemented stage uses the coordinate-wise median of three teacher class
probabilities, renormalized to sum to one. Teacher probabilities and the selected
teacher encoder features are computed **only on HER2 training cases** with the
deterministic v4 preprocessing. Teachers are in evaluation mode and detached.
The student reuses one explicitly chosen teacher's frozen ViT encoder and learns
a newly initialized HER2 head for 1,000 updates. By default, the full loss is

`mean_i [ w[y_i] * CE(logits_i,y_i) ] + 0.5 * mean_i KL(q_i || p_i)`

where `w_c = n_c^(-1/2) / [sum_c n_c*n_c^(-1/2)/N]`. All `n_c` values come
from the HER2 **training list**. The first term uses a sample mean, not a PyTorch
weighted-CE denominator that changes by minibatch. KL temperature is 1.0. This
reweights the supervised term and regularizes with a soft consensus; it does not
guarantee an increase in every class metric.

The production `Predictor_deep` retains its original internal logit divisor
`temp=0.05` and classifier dropout 0.3. `T_KD=1` means no additional temperature
is applied to those classifier outputs. The v5 initializer guards absent Linear
bias and non-affine BatchNorm tensors. Regression checks execute the actual
production head and initializer through AST extraction, including initialization,
forward shapes, gradients and class-aware fusion; they do not import timm or
claim complete image/backbone execution.

Complete repetitions use run seeds 3401, 3408 and 3424. Each run constructs
its own teacher bank with seeds [3401,3408,3424], [4401,4408,4424] and
[5401,5408,5424], respectively. For each task run all three core commands
before fusion_run.py, using that run's checkpoint directories and head seed.
Do not share teacher checkpoints or caches between complete repetitions.
Each run fixes student encoder index 0. Dataset splits and budgets are held
constant. full-repeat-plan.json gives the seed/command mapping. Same-bank
controls ce/weighted_ce/kd/full are within a run, distinct from repetitions.

### Teacher provenance

The original `run.py` still executes the v4 core training/evaluation sequence.
In v5 it additionally writes `checkpoints/teacher-provenance.json` after a
successful completed core run. That record contains the task, original seed,
CE loss identity, all split-list SHA256 hashes, checkpoint hashes and training
log hash. No teacher weights or real training logs are included in this package.
Existing v4 teacher artifacts need an equivalent provenance file prepared from
their actual records before use; do not infer missing hashes or invent a log.

Example teacher production, repeated for seeds 3401, 3408 and 3424:

```
python run.py --classes 3 --seed 3401 --lr-s1 0.001 --lr-s2 0.001
```

For final distillation, explicitly fix the encoder index before inspecting test
results. The current protocol fixes index 0, corresponding to original seed
3401, rather than selecting an encoder by test performance:

```
python fusion_run.py --classes 3 --teachers PATH_TO_SEED3401/checkpoints PATH_TO_SEED3408/checkpoints PATH_TO_SEED3424/checkpoints --student-encoder-index 0 --mode full --seed 3401 --steps 1000 --data-root . --output results/fusion_3class_seed3401
```

For binary training change `--classes 2` and supply the separate binary teacher
directories. HER2 lists then use the `_2class` suffix defined by `Config`.
Input list paths and preprocessing remain configured in `src/config.py`.
Training refuses a nonempty output directory. The generated train-only cache
has exact identity coverage, disallows held-out identities and records source
split/teacher hashes. Provided **test prediction CSVs are never training inputs**.
Test lists are read for overlap and manifest checks only; test images are not
loaded by `fusion_run.py`. The validation split selects the checkpoint by
accuracy, retaining the core protocol's earliest best checkpoint on ties.

### Deployment and cost

The final checkpoint names remain `G_her2_best.pth` and `F3_best.pth`; inference
uses **one ViT plus one HER2 head**, not the three-teacher bank. Raw inference:

```
python fusion_predict.py --classes 3 --checkpoint-dir results/fusion_3class_seed3401/checkpoints --data-root . --list dataset/her2_test.txt --output results/fusion_3class_seed3401/test_predictions.csv
```

`fusion-provenance.json` records class counts, class weights, teacher/checkpoint
and cache hashes, the selected encoder index, optimizer settings, validation
history and observed precompute/student-stage seconds. These timings exclude
teacher training. A complete new-method cost must include the three full core
teacher runs **plus** train-only three-teacher inference/cache creation **plus**
the student head/validation stage. There is no fourth auxiliary training run.
Complete repetitions include separate bank construction and refinement.
Controls within a run may share its bank. Never report only head-training
cost as end-to-end method cost.

### Verification and numerical identity

`validation/fusion_2026-11-02/code-test.json` in the independent experiment record
directory reports CPU synthetic regression checks of the actual fusion code,
including both task dimensions, provenance gates, train/test separation, frozen
teachers and student updates. Small substitute encoders and synthetic tensors
were used. No real image/backbone training, GPU execution, or reproduction of
the manuscript's numerical results was performed for v5. Newly simulated student
result tables are registered separately from this executable-code validation.

## Setup

Use Python 3.12 in a dedicated environment and install `requirements.txt`. Select compatible PyTorch and torchvision builds for your CUDA installation. Versions are not pinned to the original training environment. The `clip` import requires OpenAI CLIP.

## Configuration

Edit `src/config.py` to specify data, pretrained weights, split lists and output paths. Each split-list row contains an image path and an integer label. No images, split lists or weights are included.

Auxiliary labels: 0 benign, 1 malignant. HER2 labels: 0 HER2-0, 1 HER2-low, 2 HER2-positive. Internal binary classification merges HER2-0 and HER2-low into 0 and maps HER2-positive to 1. Select the task and corresponding split lists explicitly.

## Training

From the package root:

```
python run.py --classes 3 --seed 3400 --lr-s1 0.001 --lr-s2 0.001
```

## Inference

Configure the checkpoint and data paths in the main block of `src/test.py`, then run:

```
python src/test.py --classes 3 --checkpoint-dir /path/to/checkpoints --test-list dataset/her2_test.txt --data-root .
```

The training pipeline also imports `src/test.py`; retain it for model evaluation. Output folders and exported column names use English identifiers. Data and checkpoint paths must be configured before execution.

## Aligned delivery v4

AUDH and EUTT now run as four sequential auxiliary stages in `src/staged.py`. Source pretraining updates both native branches. Precision learning freezes both encoders and updates both heads using detached ViT features, with separately averaged source and labeled-target losses. CNN alignment freezes ViT and both heads, retaining gradients through the frozen heads. Its target mean weights labeled and unlabeled batches by their actual dataset sizes. Mutual learning selects the native student with the opposite teacher's normalized MC dispersion and detached MC mean pseudo target. A direction with no selected cases skips its optimizer update.

The auxiliary heads output class-wise log variance. `src/auxiliary.py` clips it to [-10,10] and computes normalized precision-tempered probabilities with log-softmax. Symmetric KL is computed on those distributions. MC sampling enables actual dropout while preserving BN buffers and restoring module modes. Dispersion is four times the mean population variance across classes, using M = 5 and threshold 0.3. Classifier dropout is 0.3. The final HER2 head retains the former scalar unused uncertainty output, so the deployed parameter graph is preserved.

The default schedule is 100 source-pretraining updates, 100 precision-learning updates, 100 CNN-alignment updates, 100 mutual-learning updates, and 1000 HER2-head updates. These are concrete settings for the aligned virtual-paper implementation. They are not recovered historical runtime logs. The auxiliary validation checkpoint saves both encoders and both heads at the same step. The passed ViT state is loaded into the HER2 stage and frozen, including BN/dropout modes, while a new task head is optimized.

The input lists encode a frozen 30%/70% auxiliary target partition with disjoint auxiliary validation and held-out HER2 test cases. HER2 training cases must be a malignant subset of the auxiliary target training pool. Where auxiliary labels are visible, their label must be 1. Supply distinct HER2 train/validation/test lists. The source dataset and held-out test cases are not available in this code package.

`validation/full-consistency_2026-11-02/stage-tests.json` in the experiment record directory documents CPU regression tests of the actual stage logic with small substitute encoders and synthetic batches. Full image/backbone training and reproduction of numerical manuscript results were not performed. The paper's frozen numerical results remain user-authorized virtual-experiment anchors. Retained training times are reference-schedule measurements, not timings of this new sequential implementation. Original v2 and v3 code deliveries remain available as historical inputs.
