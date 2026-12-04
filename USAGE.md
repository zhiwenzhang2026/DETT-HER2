# DETT

Implementation of Dual-Uncertainty Enhanced Task Transfer for breast ultrasound
HER2 classification. The auxiliary task uses benign/malignant labels and a
ViT-B/16–ResNet-34 pair. AUDH performs supervised pretraining, precision-aware
supervision and cross-branch alignment; EUTT uses MC-dropout uncertainty to guide
mutual learning. HER2 learning transfers the ViT encoder, then combines
class-weighted supervision with consensus distillation. Deployment uses one ViT
encoder and one HER2 classification head.

## Installation and data

Install a compatible PyTorch/torchvision build for your hardware, then install
`requirements.txt` in a Python environment. Training defaults to CUDA when
available; `--device cpu` selects CPU. ImageNet initialization is enabled by
default and requires downloaded/cached ViT-B/16 and ResNet-34 weights.

Split lists use one UTF-8 line per image: `relative/path.png integer_label` for
labeled lists, or `relative/path.png` for the unlabeled list. Paths are relative
to `--data-root`. Keep patient assignments consistent across all lists.
Private ultrasound data and pretrained/checkpoint weights are not distributed.

| List under `dataset/` | Labels |
|---|---|
| `Source.txt` | Source benign/malignant: 0/1 |
| `Target_labeled.txt` | Target auxiliary benign/malignant: 0/1 |
| `Target_unlabeled.txt` | Target training images, without labels |
| `Target_val.txt` | Auxiliary validation benign/malignant: 0/1 |
| `her2_train.txt`, `her2_val.txt`, `her2_test.txt` | HER2-0/low/positive: 0/1/2 |
| `her2_train_2class.txt`, `her2_val_2class.txt`, `her2_test_2class.txt` | HER2-negative/positive: 0/1 |

Binary HER2-negative groups HER2-0 and HER2-low. Test cases cannot appear in the
training or validation lists. Target auxiliary and HER2 training lists may
contain the same training images under their respective task labels.
List locations can be overridden through the named `--*-list` options; see
`python run.py --help` and `python fusion_run.py --help`.

## Training

Each complete run first trains three transfer-stage reference classifiers with
ordinary HER2 cross-entropy. It then constructs consensus targets on HER2
training images and trains a new head on the prespecified frozen ViT encoder.
The following PowerShell example runs the first three-class repetition:

```powershell
$data = 'D:/HER2_DATA'
$runs = 'D:/HER2_RUNS'
foreach ($seed in 3401, 3408, 3424) {
  python run.py --classes 3 --seed $seed --data-root $data --output "$runs/tri_$seed"
}
python fusion_run.py --classes 3 --teachers "$runs/tri_3401/checkpoints" "$runs/tri_3408/checkpoints" "$runs/tri_3424/checkpoints" --student-encoder-index 0 --seed 3401 --data-root $data --output "$runs/tri_final_3401"
```

Use `--classes 2` and separate output directories/teacher banks for binary
classification. Three complete repetitions use the following mapping for
**each** task:

| Final-head seed | Ordered teacher seeds | Student encoder index |
|---|---|---|
| 3401 | 3401, 3408, 3424 | 0 |
| 3408 | 4401, 4408, 4424 | 0 |
| 3424 | 5401, 5408, 5424 | 0 |

Train all three teachers anew for each repetition, use their checkpoint
directories in the stated order, and set the corresponding final-head seed.
Do not share teacher banks between tasks or complete repetitions. Fix the
student encoder index before test evaluation. Existing nonempty output
directories are rejected to prevent accidental overwrite.

Defaults match the main configuration: 224×224 images, batch size 16, SGD with
learning rate 0.001, momentum 0.9, weight decay 1e-5 and Nesterov momentum;
100 updates for each auxiliary stage; five stochastic passes and uncertainty
threshold 0.3; 1,000 updates for the HER2 reference head and 1,000 for the final
head. Validation accuracy selects the earliest best checkpoint. The encoder
remains frozen during both HER2 head-training stages.

The final objective is

`mean_i [w[y_i] * CE(logits_i, y_i)] + 0.5 * KL(q_i || softmax(logits_i))`.

Here `q` is the coordinate-wise median of the three teacher probability vectors,
renormalized to sum to one. Training-list counts determine
`w_c = n_c^(-1/2) / [sum_c n_c*n_c^(-1/2)/N]`. Weighted CE uses a sample mean.
The classifier's internal logit divisor is 0.05 with dropout 0.3; distillation
applies no additional temperature. Teachers run in evaluation mode with
detached outputs. The train-only cache contains consensus targets and the
prespecified teacher's encoder features; test images are never loaded by the
refinement script.

## Inference

```powershell
python fusion_predict.py --classes 3 --checkpoint-dir "$runs/tri_final_3401/checkpoints" --data-root $data --list "$data/dataset/her2_test.txt" --output "$runs/tri_final_3401/test_predictions.csv" --device cuda
```

The same command supports a separately labeled external evaluation list and
the binary task with `--classes 2`. It exports the filename, true label,
argmax prediction and class probabilities for every image. Final deployment
loads only `G_her2_best.pth` and `F3_best.pth`; the teacher bank is unnecessary.

Teacher and refinement provenance records store task identity, split and
checkpoint hashes, seeds, training settings and validation selection.
Incompatible teacher banks are rejected. For computational-cost accounting,
include all three transfer/reference training runs, train-only consensus
precomputation and final-head training. Refinement timing alone does not
represent total training cost.
