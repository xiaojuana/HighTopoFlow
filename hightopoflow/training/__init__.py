# -*- coding:utf-8 -*-
from hightopoflow.training.autoencoder_trainer import AutoEncoderTrainer
from hightopoflow.training.ldm_trainer import LDMTrainer

import hightopoflow.utils.register as R

def create_trainer(config, model, train_loader, valid_loader, resume_ckpt=None):
    return R.construct(
        config['trainer'],
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        save_config=config,
        resume_ckpt=resume_ckpt)

