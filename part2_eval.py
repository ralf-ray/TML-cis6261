#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from part2_config import *

# --------- (optional) CATS for part2 inference ----------
@torch.no_grad()
def _weak_view(x):
    import random
    if random.random() < 0.2:
        x = torch.flip(x, dims=(3,))
    if random.random() < 0.3:
        x = (x + 0.01 * torch.randn_like(x)).clamp(0, 1)
    return x

@torch.no_grad()
def _js_div(p, q, eps=1e-12):
    m = 0.5*(p+q)
    kl_pm = (p.clamp_min(eps)*(p.clamp_min(eps).log()-m.clamp_min(eps).log())).sum(dim=1)
    kl_qm = (q.clamp_min(eps)*(q.clamp_min(eps).log()-m.clamp_min(eps).log())).sum(dim=1)
    return 0.5*(kl_pm+kl_qm)

class CATSDefender:
    def __init__(self, model, T_low=1.9, T_high=4.6, alpha=0.14, js_cap=0.45, device='cuda'):
        self.model = model.eval()
        self.T_low, self.T_high, self.alpha, self.js_cap = float(T_low), float(T_high), float(alpha), float(js_cap)
        self.device = device

    @torch.no_grad()
    def __call__(self, x, device='cuda'):
        x = x.to(self.device)
        x1, x2 = _weak_view(x.clone()), _weak_view(x.clone())
        z1, z2 = self.model(x1), self.model(x2)
        p1, p2 = F.softmax(z1, dim=1), F.softmax(z2, dim=1)
        js = _js_div(p1, p2)
        js_norm = (js / self.js_cap).clamp(0.0, 1.0)
        Ti = self.T_low + (self.T_high - self.T_low) * js_norm
        z0 = 0.5 * (z1 + z2)
        probs = F.softmax(z0 / Ti.unsqueeze(1), dim=1)
        if self.alpha > 0:
            C = probs.size(1)
            probs = (1.0 - self.alpha) * probs + self.alpha * (1.0 / C)
        return torch.log(probs.clamp_min(1e-12))

@torch.no_grad()
def basic_predict(model, x, device="cuda"):
    x = x.to(device)
    logits = model(x)
    return logits

def build_loader():
    mean = (0.5071, 0.4867, 0.4408)
    std  = (0.2675, 0.2565, 0.2761)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    te = datasets.CIFAR100(DATA_ROOT, train=False, download=True, transform=tf)
    return DataLoader(te, batch_size=BATCH_EVAL, shuffle=False,
                      num_workers=NUM_WORKERS, pin_memory=True)

@torch.no_grad()
def eval_top1(predict_fn, loader, device):
    n, correct = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = predict_fn(x, device)   # predict_fn 统一入口
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        n += y.size(0)
    return correct / n

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--defense", choices=["off","cats"], default="off")
    parser.add_argument("--T_low",  type=float, default=1.9)
    parser.add_argument("--T_high", type=float, default=4.6)
    parser.add_argument("--alpha",  type=float, default=0.14)
    parser.add_argument("--js_cap", type=float, default=0.45)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    loader = build_loader()

    model = models.resnet18(weights=None, num_classes=100).to(device)
    assert os.path.exists(MODEL_FP), f"Missing model file: {MODEL_FP}"
    state = torch.load(MODEL_FP, map_location=device, weights_only=False)
    model.load_state_dict(state)

    if args.defense == "cats":
        print(f"[Defense] CATS enabled: T_low={args.T_low}, T_high={args.T_high}, alpha={args.alpha}, js_cap={args.js_cap}")
        cats = CATSDefender(model, T_low=args.T_low, T_high=args.T_high, alpha=args.alpha, js_cap=args.js_cap, device=device)
        predict_fn = lambda x, dev: cats(x, device=dev)
    else:
        print("[Defense] OFF")
        predict_fn = lambda x, dev: basic_predict(model, x, device=dev)

    acc = eval_top1(predict_fn, loader, device)
    print(f"Test Acc: {acc:.4f}")

if __name__ == "__main__":
    main()
