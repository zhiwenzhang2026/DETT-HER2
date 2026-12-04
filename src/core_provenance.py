"""Record actual completed core runs for later consensus distillation."""
from pathlib import Path
import json
from fusion import sha256, split_hashes, training_protocol


def write_core_provenance(config):
    directory = Path(config.checkpoint_dir).resolve()
    log = Path(config.output_dir).resolve() / 'training_log.txt'
    import os
    record = dict(format='DETT-core-teacher-v1', seed=config.seed, classes=config.class_num_2,
                   her2_loss='ce',
                   encoder='vit_base_patch16_224',
                   auxiliary_variant=config.auxiliary_variant, transfer_branch=config.transfer_branch,
                   lr_vit=config.lr_vit, lr_cnn=config.lr_cnn,
                   reliable_threshold=config.reliable_threshold,
                   training_protocol=training_protocol(config),
                  split_hashes=split_hashes(config),
                  checkpoint_sha256={name: sha256(directory / name)
                                     for name in ('G_her2_best.pth', 'F3_best.pth')},
                  training_log_relative=os.path.relpath(log, directory),
                  training_log_sha256=sha256(log), config=vars(config))
    (directory / 'teacher-provenance.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    return record
