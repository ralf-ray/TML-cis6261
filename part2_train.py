#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, time
import math

import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from part2_config import *


def build_loaders():
    mean = (0.5071, 0.4867, 0.4408)
    std  = (0.2675, 0.2565, 0.2761)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    tr = datasets.CIFAR100(DATA_ROOT, train=True,  download=True, transform=train_tf)
    te = datasets.CIFAR100(DATA_ROOT, train=False, download=True, transform=test_tf)
    tr_loader = DataLoader(tr, batch_size=BATCH_TRAIN, shuffle=True,
                           num_workers=NUM_WORKERS, pin_memory=True)
    te_loader = DataLoader(te, batch_size=BATCH_EVAL, shuffle=False,
                           num_workers=NUM_WORKERS, pin_memory=True)
    return tr_loader, te_loader

@torch.no_grad()
def eval_top1(model, loader, device):
    model.eval()
    n, correct = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        n += y.size(0)
    return correct / n

def main():
    os.makedirs(os.path.dirname(MODEL_FP), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr_loader, te_loader = build_loaders()

    # model = models.resnet18(weights=None, num_classes=100).to(device)
    model = models.resnet18(weights=None, num_classes=100)
    # CIFAR-100: 3×3/stride=1；去掉 maxpool，别太早下采样
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model = model.to(device)
    opt = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM,
                    weight_decay=WEIGHT_DECAY, nesterov=True)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ce = nn.CrossEntropyLoss()

    # 新 API（Torch 2.4+）
    scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())

    best = 0.0
    t0 = time.time()
    for epoch in range(1, EPOCHS+1):
        model.train()
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                logits = model(x)
                loss = ce(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        sched.step()

        acc_tr = eval_top1(model, tr_loader, device)
        acc_te = eval_top1(model, te_loader, device)
        print(f"[{epoch:02d}/{EPOCHS}] train_acc={acc_tr:.3f}  test_acc={acc_te:.3f}  lr={sched.get_last_lr()[0]:.5f}")
        if acc_te > best:
            best = acc_te
            torch.save(model.state_dict(), MODEL_FP)

    print(f"Done. Best test_acc={best:.3f}; saved to {MODEL_FP}. Elapsed {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
