#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 17 02:13:11 2025

@author: kaiyi.lei
"""

# /blue/cis6261/Kaiyi/part2_config.py
DATA_ROOT = "/blue/cis6261/Kaiyi/part2_data"
OUT_DIR   = "/blue/cis6261/Kaiyi"
PACK_DIR  = f"{OUT_DIR}/part2_pack"
MODEL_FP  ="/blue/cis6261/Kaiyi/part2_model_cifar100.pt" 

# 训练超参（先小步跑通，后面再扩）
EPOCHS       = 80
BATCH_TRAIN  = 256
BATCH_EVAL   = 512
LR           = 0.02
MOMENTUM     = 0.9
WEIGHT_DECAY = 5e-4
NUM_WORKERS  = 4
