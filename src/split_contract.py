"""Validate split identity before training, without importing the model runtime."""
from pathlib import Path

def read_ids(config, field, labeled, label_map=None):
    path = Path(getattr(config, field))
    if not path.is_absolute():
        path = Path(config.data_root) / path
    values = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != (2 if labeled else 1):
            raise ValueError(f'{field}: expected image path' + (' and label' if labeled else ' only'))
        image = Path(parts[0])
        if not image.is_absolute():
            image = Path(config.data_root) / image
        if labeled:
            label = int(parts[1])
            classes = config.class_num_2 if field.startswith('her2') else 2
            if label not in range(classes):
                raise ValueError(f'{field}: label outside supported classes')
        identity = str(image.resolve()).casefold()
        values.append(identity)
        if labeled and label_map is not None:
            label_map[identity] = label
    if not values or len(values) != len(set(values)):
        raise ValueError(f'{field}: empty or duplicate image entries')
    return set(values)

def validate_split_lists(config):
    fields = ['source_train_dir', 'target_train_labeled_dir', 'target_train_unlabeled_dir',
              'target_val_dir', 'her2_train_dir', 'her2_val_dir', 'her2_test_dir']
    label_maps = {name: {} for name in fields}
    sets = {name: read_ids(config, name, name != 'target_train_unlabeled_dir', label_maps[name]) for name in fields}
    pairs = [('target_train_labeled_dir', 'target_train_unlabeled_dir'),
             ('target_train_labeled_dir', 'target_val_dir'),
             ('target_train_unlabeled_dir', 'target_val_dir'),
             ('her2_train_dir', 'her2_val_dir')]
    pairs += [(name, 'her2_val_dir') for name in ['source_train_dir', 'target_train_labeled_dir', 'target_train_unlabeled_dir']]
    pairs += [(name, 'her2_test_dir') for name in fields if name != 'her2_test_dir']
    for left, right in pairs:
        if sets[left] & sets[right]:
            raise ValueError(f'Split overlap between {left} and {right}')
    auxiliary_training = sets['target_train_labeled_dir'] | sets['target_train_unlabeled_dir']
    if not sets['her2_train_dir'] <= auxiliary_training:
        raise ValueError('HER2 training images must belong to the auxiliary target training pool')
    for identity in sets['her2_train_dir'] & sets['target_train_labeled_dir']:
        if label_maps['target_train_labeled_dir'][identity] != 1:
            raise ValueError('HER2 training images must be malignant in the labeled auxiliary task')
    count = len(sets['target_train_labeled_dir'])
    total = count + len(sets['target_train_unlabeled_dir'])
    if abs(count - 0.3 * total) > 1:
        raise ValueError('Target training lists must encode the frozen 30%/70% labeled split')
    return {name: len(values) for name, values in sets.items()}
