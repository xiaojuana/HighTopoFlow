# -*- coding:utf-8 -*-
import os
import re
import yaml
from copy import deepcopy
from tqdm import tqdm

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from hightopoflow.utils.oom_decorator import OOMReturn, safe_backward
from hightopoflow.utils.logger import print_log
from hightopoflow.utils.checkpoint import CHECKPOINT_FORMAT_VERSION, load_checkpoint_payload

########### Import your packages below ##########

class TrainConfig:
    def __init__(self, save_dir, max_epoch, warmup=0,
                 metric_min_better=True, patience=3,
                 grad_clip=None, save_topk=-1,  # -1 for save all
                 grad_interval=1,  # parameter update interval
                 val_freq=1,       # frequence for validation
                 **kwargs):
        self.save_dir = save_dir
        self.max_epoch = max_epoch
        self.warmup = warmup
        self.metric_min_better = metric_min_better
        self.patience = patience if patience > 0 else max_epoch
        self.grad_clip = grad_clip
        self.save_topk = save_topk
        self.grad_interval = grad_interval
        self.val_freq = val_freq
        self.__dict__.update(kwargs)

    def add_parameter(self, **kwargs):
        self.__dict__.update(kwargs)

    def __str__(self):
        return str(self.__class__) + ': ' + str(self.__dict__)

class Trainer:
    def __init__(self, model, train_loader, valid_loader, config: dict, save_config: dict, resume_ckpt: str = None):
        self.model = model
        self.config = TrainConfig(**config)
        self.save_config = save_config
        self.optimizer = self.get_optimizer()
        sched_config = self.get_scheduler(self.optimizer)
        if sched_config is None:
            sched_config = {
                'scheduler': None,
                'frequency': None
            }
        self.scheduler = sched_config['scheduler']
        self.sched_freq = sched_config['frequency']
        self.train_loader = train_loader
        self.valid_loader = valid_loader

        # distributed training
        self.local_rank = -1

        # training process recording
        self.global_step = 0
        self.valid_global_step = 0
        self.epoch = 0
        self.last_valid_metric = None
        self.topk_ckpt_map = []  # smaller index means better ckpt
        self.patience = self.config.patience

        # resume checkpoint path
        self.resume_ckpt = resume_ckpt

        if resume_ckpt is not None:
            self.version = self._get_version_from_ckpt(resume_ckpt)
            print_log(f'Resuming training from checkpoint: {resume_ckpt}')
            print_log(f'Using version: {self.version}')
        else:
            self.version = self._get_version()
        self.config.save_dir = os.path.join(self.config.save_dir, f'version_{self.version}')
        self.model_dir = os.path.join(self.config.save_dir, 'checkpoint')
        self.writer = None  # initialize right before training
        self.writer_buffer = {}

    @classmethod
    def to_device(cls, data, device):
        if isinstance(data, dict):
            for key in data:
                data[key] = cls.to_device(data[key], device)
        elif isinstance(data, list) or isinstance(data, tuple):
            res = [cls.to_device(item, device) for item in data]
            data = type(data)(res)
        elif hasattr(data, 'to'):
            data = data.to(device)
        return data

    def _is_main_proc(self):
        return self.local_rank == 0 or self.local_rank == -1

    def _get_version(self):
        version, pattern = -1, r'version_(\d+)'
        if os.path.exists(self.config.save_dir):
            for fname in os.listdir(self.config.save_dir):
                ver = re.findall(pattern, fname)
                if len(ver):
                    version = max(int(ver[0]), version)
        return version + 1

    def _get_version_from_ckpt(self, ckpt_path):
        'Extract a version number from a checkpoint path.'
        pattern = r'version_(\d+)'
        match = re.search(pattern, ckpt_path)
        if match:
            return int(match.group(1))
        else:
            print_log(f'Warning: Cannot extract version from {ckpt_path}, using new version')
            return self._get_version()

    def _save_checkpoint(self, save_path):
        'Save model, optimizer, scheduler and training-progress state.'
        module_to_save = self.model.module if self.local_rank == 0 else self.model

        checkpoint = {
            'format_version': CHECKPOINT_FORMAT_VERSION,
            'condition_schema_version': getattr(
                getattr(module_to_save, 'flow_matching', None),
                'condition_schema_version',
                None,
            ),
            'model_config': deepcopy(self.save_config.get('model')),
            'train_config': deepcopy(self.save_config),
            'model_state_dict': module_to_save.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epoch': self.epoch,
            'global_step': self.global_step,
            'valid_global_step': self.valid_global_step,
            'last_valid_metric': self.last_valid_metric,
            'topk_ckpt_map': self.topk_ckpt_map,
            'patience': self.patience,
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        torch.save(checkpoint, save_path)

        if getattr(self.config, 'save_legacy_model', False):
            model_only_path = save_path.replace('.ckpt', '_model.ckpt')
            torch.save(module_to_save, model_only_path)

    def _load_checkpoint(self, ckpt_path, device):
        'Restore model and training-progress state.'
        print_log(f'Loading checkpoint from {ckpt_path}')

        checkpoint = load_checkpoint_payload(ckpt_path, map_location=device)
        expected_schema = getattr(
            getattr(self.model, 'flow_matching', None),
            'condition_schema_version',
            None,
        )
        if expected_schema is not None:
            if isinstance(checkpoint, dict):
                stored_schema = checkpoint.get('condition_schema_version')
            else:
                stored_schema = getattr(
                    getattr(checkpoint, 'flow_matching', None),
                    'condition_schema_version',
                    None,
                )

            if stored_schema is None:
                raise RuntimeError(
                    f'Legacy Prompt checkpoint {ckpt_path!r} does not contain '
                    'condition_schema_version. '
                    f'Stored schema: {stored_schema}; '
                    f'expected schema: {expected_schema}. Refusing to resume.'
                )
            if stored_schema != expected_schema:
                raise RuntimeError(
                    f'Condition schema mismatch for checkpoint {ckpt_path!r}: '
                    f'stored schema: {stored_schema}; '
                    f'expected schema: {expected_schema}. Refusing to resume.'
                )

        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            
            self.model.load_state_dict(checkpoint['model_state_dict'])
            if 'optimizer_state_dict' in checkpoint:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.epoch = checkpoint['epoch'] + 1  
            self.global_step = checkpoint['global_step']
            self.valid_global_step = checkpoint['valid_global_step']
            self.last_valid_metric = checkpoint['last_valid_metric']
            self.topk_ckpt_map = checkpoint.get('topk_ckpt_map', [])
            self.patience = checkpoint.get('patience', self.config.patience)

            if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            print_log(f'Resumed from epoch {checkpoint["epoch"]}, step {self.global_step}')
            print_log(f'Will start training from epoch {self.epoch}')
            print_log(f'Last valid metric: {self.last_valid_metric}')
            print_log(f'Patience remaining: {self.patience}')
        else:
            
            print_log('Detected old checkpoint format (full model), loading model only')
            if hasattr(checkpoint, 'state_dict'):
                self.model.load_state_dict(checkpoint.state_dict())
            else:
                
                self.model.load_state_dict(checkpoint)

            pattern = r'epoch(\d+)_step(\d+)'
            match = re.search(pattern, ckpt_path)
            if match:
                self.epoch = int(match.group(1)) + 1
                self.global_step = int(match.group(2))
                print_log(f'Extracted from filename: starting from epoch {self.epoch}, step {self.global_step}')
            else:
                print_log('Warning: Cannot extract epoch/step from filename, starting from epoch 0')

    def is_oom_return(self, value):
        return isinstance(value, OOMReturn)

    def _train_epoch(self, device):
        if self.train_loader.sampler is not None and self.local_rank != -1:  # distributed
            self.train_loader.sampler.set_epoch(self.epoch)
        t_iter = tqdm(self.train_loader) if self._is_main_proc() else self.train_loader
        for batch in t_iter:
            batch = self.to_device(batch, device)
            loss = self.train_step(batch, self.global_step)
            if self.is_oom_return(loss):
                print_log(f'Out of memory, local rank {self.local_rank}', level='WARN')
                loss = loss.fake_loss
            elif torch.isnan(loss):
                print_log(f'Loss is nan, local_rank {self.local_rank}', level='WARN')
                loss = sum([p.norm() for p in self.model.parameters() if p.dtype == torch.float]) * 0.0
            self.optimizer.zero_grad()
            backward_ok = safe_backward(loss, self.model)
            if not backward_ok:
                print_log(f'Backward out of memory, skip', level='WARN')
                loss = loss.detach() # manually delete the computing graph
            if self.config.grad_clip is not None:
                ori_grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                # recording gradients
                self.log('Grad Norm', ori_grad_norm.cpu(), self.global_step)
            self.optimizer.step()
            if hasattr(t_iter, 'set_postfix'):
                t_iter.set_postfix(loss=loss.item(), version=self.version)
            self.global_step += 1
            if self.sched_freq == 'batch':
                self.scheduler.step()
        if self.sched_freq == 'epoch':
            self.scheduler.step()
        self._train_epoch_end(device)
    
    def _train_epoch_end(self, device):
        return

    def _aggregate_val_metric(self, metric_arr):
        return np.mean(metric_arr)

    def _valid_epoch_begin(self, device):
        return

    def _valid_epoch(self, device):
        metric_arr = []
        self.model.eval()
        self._valid_epoch_begin(device)
        with torch.no_grad():
            t_iter = tqdm(self.valid_loader) if self._is_main_proc() else self.valid_loader
            for batch in t_iter:
                batch = self.to_device(batch, device)
                metric = self.valid_step(batch, self.valid_global_step)
                metric_arr.append(metric.cpu().item())
                self.valid_global_step += 1
        
        # judge
        valid_metric = self._aggregate_val_metric(metric_arr)
        if self._is_main_proc():
            save_path = os.path.join(self.model_dir, f'epoch{self.epoch}_step{self.global_step}.ckpt')
            self._save_checkpoint(save_path)
            self._maintain_topk_checkpoint(valid_metric, save_path)
            print_log(f'Validation: {valid_metric}, save path: {save_path}')
        if self._metric_better(valid_metric):
            self.patience = self.config.patience
        else:
            self.patience -= 1
        if self.sched_freq == 'val_epoch':
            self.scheduler.step(valid_metric)
        self.last_valid_metric = valid_metric
        # write valid_metric
        for name in self.writer_buffer:
            value = np.mean(self.writer_buffer[name])
            if self._is_main_proc():
                print_log(f'{name}: {value}')
            self.log(name, value, self.epoch)
        self.writer_buffer = {}
        self._valid_epoch_end(device)
        self.model.train()
    
    def _valid_epoch_end(self, device):
        return

    def _metric_better(self, new):
        old = self.last_valid_metric
        if old is None:
            return True
        if self.config.metric_min_better:
            return new < old
        else:
            return old < new

    def _maintain_topk_checkpoint(self, valid_metric, ckpt_path):
        topk = self.config.save_topk
        if self.config.metric_min_better:
            better = lambda a, b: a < b
        else:
            better = lambda a, b: a > b
        insert_pos = len(self.topk_ckpt_map)
        for i, (metric, _) in enumerate(self.topk_ckpt_map):
            if better(valid_metric, metric):
                insert_pos = i
                break
        self.topk_ckpt_map.insert(insert_pos, (valid_metric, ckpt_path))

        # maintain topk
        if topk > 0:
            while len(self.topk_ckpt_map) > topk:
                last_ckpt_path = self.topk_ckpt_map[-1][1]
                
                if os.path.exists(last_ckpt_path):
                    os.remove(last_ckpt_path)
                
                model_only_path = last_ckpt_path.replace('.ckpt', '_model.ckpt')
                if os.path.exists(model_only_path):
                    os.remove(model_only_path)
                self.topk_ckpt_map.pop()

        # save map
        topk_map_path = os.path.join(self.model_dir, 'topk_map.txt')
        with open(topk_map_path, 'w') as fout:
            for metric, path in self.topk_ckpt_map:
                fout.write(f'{metric}: {path}\n')

    def _modify_writer(self):
        return

    def train(self, device_ids, local_rank):
        # set local rank
        self.local_rank = local_rank
        # init writer
        if self._is_main_proc():
            
            os.makedirs(self.config.save_dir, exist_ok=True)
            os.makedirs(self.model_dir, exist_ok=True)
            self.writer = SummaryWriter(self.config.save_dir)
            self._modify_writer()
            
            if self.resume_ckpt is None:
                with open(os.path.join(self.config.save_dir, 'train_config.yaml'), 'w') as fout:
                    yaml.safe_dump(self.save_config, fout)
        # main device
        main_device_id = local_rank if local_rank != -1 else device_ids[0]
        device = torch.device('cpu' if main_device_id == -1 else f'cuda:{main_device_id}')
        self.model.to(device)

        if self.resume_ckpt is not None:
            self._load_checkpoint(self.resume_ckpt, device)

        if local_rank != -1:
            print_log(f'Using data parallel, local rank {local_rank}, all {device_ids}')
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model, device_ids=[local_rank], output_device=local_rank,
                find_unused_parameters=True
            )
        else:
            print_log(f'training on {device_ids}')

        start_epoch = self.epoch
        remaining_epochs = self.config.max_epoch - start_epoch
        if remaining_epochs <= 0:
            print_log(f'Training already completed (epoch {start_epoch} >= max_epoch {self.config.max_epoch})')
            return

        print_log(f'Starting training from epoch {start_epoch}, remaining {remaining_epochs} epochs')

        for _ in range(remaining_epochs):
            print_log(f'epoch{self.epoch} starts') if self._is_main_proc() else 1
            self._train_epoch(device)
            if (self.epoch + 1) % self.config.val_freq == 0:
                print_log(f'validating ...') if self._is_main_proc() else 1
                self._valid_epoch(device)
            self.epoch += 1
            if self.patience <= 0:
                break

    def log(self, name, value, step, val=False, batch_size=1):
        if self._is_main_proc():
            if isinstance(value, torch.Tensor):
                value = value.cpu().item()
            if val:
                if name not in self.writer_buffer:
                    self.writer_buffer[name] = []
                self.writer_buffer[name].extend([value] * batch_size)
            else:
                self.writer.add_scalar(name, value, step)

    # define optimizer
    def get_optimizer(self):
        opt_cfg = deepcopy(self.config.optimizer)
        cls = getattr(torch.optim, opt_cfg.pop('class'))
        base_lr = opt_cfg.get('lr', 1e-4)

        # Check if model supports parameter groups (for differential learning rates)
        if hasattr(self.model, 'get_optimizer_param_groups'):
            param_groups = self.model.get_optimizer_param_groups(base_lr)
            if param_groups:
                print_log(f"Using differential learning rates with {len(param_groups)} param groups")
                for pg in param_groups:
                    print_log(f"  - {pg.get('name', 'unnamed')}: lr={pg['lr']}, params={len(pg['params'])}")
                # Remove lr from opt_cfg since it's in param_groups
                opt_cfg.pop('lr', None)
                optimizer = cls(param_groups, **opt_cfg)
                return optimizer

        # Default: use all trainable parameters with same lr
        optimizer = cls(filter(lambda p: p.requires_grad, self.model.parameters()), **opt_cfg)
        return optimizer

    # scheduler example: linear. Return None if no scheduler is needed.
    def get_scheduler(self, optimizer):
        if not hasattr(self.config, 'scheduler'):
            return None
        sched_cfg = deepcopy(self.config.scheduler)
        cls = getattr(torch.optim.lr_scheduler, sched_cfg.pop('class'))
        freq = sched_cfg.pop('frequency')
        return {
            'scheduler': cls(optimizer, **sched_cfg),
            'frequency': freq # batch/epoch/val_epoch
        }

    ########## Overload these functions below ##########
    # train step, note that batch should be dict/list/tuple/instance. Objects with .to(device) attribute will be automatically moved to the same device as the model
    def train_step(self, batch, batch_idx):
        loss = self.model(batch)
        self.log('Loss/train', loss, batch_idx)
        return loss

    # validation step
    def valid_step(self, batch, batch_idx):
        loss = self.model(batch)
        self.log('Loss/validation', loss, batch_idx, val=True)
        return loss
