"""Sequential AUDH and EUTT auxiliary training, aligned with Methods Stages 1–4."""
from pathlib import Path
import json
import torch
import torch.nn.functional as F
from tqdm import tqdm
from model.basenet_2D import build_model
from utils.dataloader2D import build_dataloader
from auxiliary import (precision_supervision, symmetric_alignment,
                       estimate_epistemic_uncertainty, mutual_losses,
                       module_modes, restore_modes)


class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.device)
        self.stage_history = []

    def get_dataloader(self):
        loaders = []
        for field, labeled, shuffle in [
            ('source_train_dir', True, True),
            ('target_train_unlabeled_dir', False, True),
            ('target_train_labeled_dir', True, True),
            ('target_val_dir', True, False),
        ]:
            _, loader = build_dataloader(
                data_root=self.config.data_root, data_path=getattr(self.config, field),
                batch_size=self.config.batch_size, load_labels=labeled,
                shuffle=shuffle, image_size=self.config.image_size,
            )
            if len(loader) == 0:
                raise ValueError(f'No auxiliary batches in {field}')
            loaders.append(loader)
        return tuple(loaders)

    def _next(self, name):
        try:
            return next(self.iterators[name])
        except StopIteration:
            self.iterators[name] = iter(self.loaders[name])
            return next(self.iterators[name])

    def _images(self, batch, strong=False):
        return batch['img_2' if strong else 'img_1'].to(self.device)

    def _configure(self, trainable):
        for name, module in self.modules.items():
            module.requires_grad_(name in trainable)
            module.train(name in trainable)

    def _zero_grad(self):
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=True)

    def _optimise(self, loss, names):
        self._zero_grad()
        loss.backward()
        for name in names:
            self.optimizers[name].step()
        return float(loss.detach())

    def _pretrain_step(self):
        batch = self._next('source')
        images, labels = self._images(batch), batch['target'].to(self.device)
        loss = F.cross_entropy(self.vit_head(self.vit_encoder(images)), labels)
        loss = loss + F.cross_entropy(self.cnn_head(self.cnn_encoder(images)), labels)
        return self._optimise(loss, self.modules)

    def _precision_step(self):
        losses = []
        for name in ['source', 'target_labeled']:
            batch = self._next(name)
            with torch.no_grad():
                features = self.vit_encoder(self._images(batch))
            labels = batch['target'].to(self.device)
            domain_loss = []
            for head in [self.vit_head, self.cnn_head]:
                logits, variance = head(features, return_uncertainty=True)
                domain_loss.append(precision_supervision(logits, variance, labels))
            losses.append(sum(domain_loss))
        # Domain means are added separately, regardless of source/target batch sizes.
        return self._optimise(sum(losses), ['vit_head', 'cnn_head'])

    def _alignment_loss(self, images):
        features = self.cnn_encoder(images)
        first, first_variance = self.cnn_head(features, return_uncertainty=True)
        second, second_variance = self.vit_head(features, return_uncertainty=True)
        return symmetric_alignment(first, first_variance, second, second_variance)

    def _alignment_step(self):
        source = self._images(self._next('source'))
        labeled = self._images(self._next('target_labeled'))
        unlabeled = self._images(self._next('target_unlabeled'))
        labeled_count = len(self.loaders['target_labeled'].dataset)
        unlabeled_count = len(self.loaders['target_unlabeled'].dataset)
        # Frozen heads remain differentiable with respect to their CNN inputs.
        target_loss = (labeled_count * self._alignment_loss(labeled)
                       + unlabeled_count * self._alignment_loss(unlabeled))
        target_loss = target_loss / (labeled_count + unlabeled_count)
        loss = self._alignment_loss(source) + target_loss
        return self._optimise(loss, ['cnn_encoder'])

    def _mutual_step(self):
        batch = self._next('target_unlabeled')
        weak, strong = self._images(batch), self._images(batch, strong=True)
        vit_dispersion, vit_teacher = estimate_epistemic_uncertainty(
            self.vit_encoder, self.vit_head, weak, self.config.mc_samples
        )
        cnn_dispersion, cnn_teacher = estimate_epistemic_uncertainty(
            self.cnn_encoder, self.cnn_head, weak, self.config.mc_samples
        )
        threshold = self.config.reliable_threshold
        vit_stable = bool((vit_dispersion < threshold).any())
        cnn_stable = bool((cnn_dispersion < threshold).any())
        if not (vit_stable or cnn_stable):
            self._zero_grad()
            return 0.0
        vit_logits = strong.new_zeros((len(strong), self.config.class_num_1))
        cnn_logits = strong.new_zeros((len(strong), self.config.class_num_1))
        names = []
        if cnn_stable:
            vit_logits = self.vit_head(self.vit_encoder(strong))
            names += ['vit_encoder', 'vit_head']
        if vit_stable:
            cnn_logits = self.cnn_head(self.cnn_encoder(strong))
            names += ['cnn_encoder', 'cnn_head']
        losses = mutual_losses(vit_logits, cnn_logits, vit_teacher, cnn_teacher,
                               vit_dispersion, cnn_dispersion, threshold)
        return self._optimise(sum(losses), names)

    def _validate_binary(self, vit_encoder, cnn_encoder, vit_head, cnn_head, loader):
        networks = [vit_encoder, cnn_encoder, vit_head, cnn_head]
        modes = module_modes(*networks)
        try:
            for network in networks:
                network.eval()
            vit_correct = cnn_correct = total = 0
            with torch.no_grad():
                for batch in loader:
                    images, labels = self._images(batch), batch['target'].to(self.device)
                    vit_correct += int((vit_head(vit_encoder(images)).argmax(1) == labels).sum())
                    cnn_correct += int((cnn_head(cnn_encoder(images)).argmax(1) == labels).sum())
                    total += labels.numel()
            if total == 0:
                raise ValueError('Empty auxiliary validation set')
            return vit_correct / total, cnn_correct / total
        finally:
            restore_modes(modes)

    def _select_checkpoint(self, step):
        vit_acc, cnn_acc = self._validate_binary(
            self.vit_encoder, self.cnn_encoder, self.vit_head, self.cnn_head,
            self.loaders['validation'],
        )
        transfer_acc = vit_acc
        if transfer_acc > self.best_transfer_acc:
            self.best_transfer_acc = transfer_acc
            self.best_vit_acc = vit_acc
            self.best_cnn_acc = cnn_acc
            state = {name: module.state_dict() for name, module in self.modules.items()}
            state.update(step=step, vit_accuracy=vit_acc, cnn_accuracy=cnn_acc,
                         transfer_branch=self.config.transfer_branch,
                         auxiliary_variant=self.config.auxiliary_variant,
                         transfer_accuracy=transfer_acc)
            path = Path(self.config.checkpoint_dir) / 'auxiliary_best.pt'
            temporary = path.with_suffix('.tmp')
            try:
                torch.save(state, temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    def _run_stage(self, stage, steps, trainable, update, select_checkpoint=False):
        if steps < 1:
            raise ValueError(f'{stage} must have at least one update')
        self._configure(trainable)
        losses = []
        for step in tqdm(range(steps), desc=stage):
            losses.append(update())
            if select_checkpoint and ((step + 1) % self.config.val_interval == 0 or step + 1 == steps):
                self._select_checkpoint(step + 1)
        self.stage_history.append(dict(stage=stage, updates=steps, mean_loss=sum(losses) / steps))

    def train(self):
        source, unlabeled, labeled, validation = self.get_dataloader()
        self.loaders = dict(source=source, target_unlabeled=unlabeled,
                            target_labeled=labeled, validation=validation)
        self.iterators = {name: iter(loader) for name, loader in self.loaders.items()}
        self.vit_encoder, self.cnn_encoder, self.vit_head, self.cnn_head, her2_head = build_model(
            backbone_name_1=self.config.model_G1_name, backbone_name_2=self.config.model_G2_name,
            class_num_1=self.config.class_num_1, class_num_2=self.config.class_num_2,
            DEVICE=self.device, pretrain=self.config.pretrained,
            img_size=self.config.image_size, pretrained_dir=self.config.pretrained_dir,
        )
        self.modules = dict(vit_encoder=self.vit_encoder, cnn_encoder=self.cnn_encoder,
                            vit_head=self.vit_head, cnn_head=self.cnn_head)
        self.optimizers = {name: torch.optim.SGD(
            module.parameters(),
            lr=self.config.lr_vit if name.startswith('vit_') else self.config.lr_cnn,
            momentum=self.config.momentum,
            weight_decay=self.config.weight_decay, nesterov=self.config.nesterov,
        ) for name, module in self.modules.items()}
        self.best_vit_acc = float('-inf')
        self.best_transfer_acc = float('-inf')
        all_names = list(self.modules)
        stages = [
            ('pretrain', self.config.pretrain_steps, all_names, self._pretrain_step),
            ('precision', self.config.precision_steps, ['vit_head', 'cnn_head'], self._precision_step),
            ('alignment', self.config.alignment_steps, ['cnn_encoder'], self._alignment_step),
            ('mutual', self.config.adapt_iters_binary, all_names, self._mutual_step),
        ]
        for index, stage in enumerate(stages):
            self._run_stage(*stage, select_checkpoint=index == len(stages) - 1)
        checkpoint = torch.load(Path(self.config.checkpoint_dir) / 'auxiliary_best.pt',
                                map_location=self.device, weights_only=True)
        for name, module in self.modules.items():
            module.load_state_dict(checkpoint[name])
        # Legacy exports all come from the same selected checkpoint.
        for name, module in [('G1', self.vit_encoder), ('G2', self.cnn_encoder),
                             ('F1', self.vit_head), ('F2', self.cnn_head)]:
            torch.save(module.state_dict(), Path(self.config.checkpoint_dir) / (name + '_best.pth'))
        (Path(self.config.output_dir) / 'auxiliary_stages.json').write_text(
            json.dumps(dict(stages=self.stage_history, selected_step=checkpoint['step'],
                            selected_stage=stages[-1][0],
                            auxiliary_variant=self.config.auxiliary_variant,
                            transfer_branch=self.config.transfer_branch,
                            validation_score=checkpoint['transfer_accuracy']), indent=2), encoding='utf-8'
        )
        return self.vit_encoder, self.cnn_encoder, self.vit_head, self.cnn_head, her2_head
