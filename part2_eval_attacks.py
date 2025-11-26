#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 18 18:14:59 2025

@author: kaiyi.lei
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, argparse, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

# ====== 基本超参 ======
DATA_ROOT = "/blue/cis6261/Kaiyi/.data"      # 与 part2_train 相同
BATCH_EVAL = 256
NUM_WORKERS = 4
MODEL_FP   = "/blue/cis6261/Kaiyi/checkpoints/resnet18_cifar100.pt"

# ====== CATS 防御（复用你 Part1 版本，精简写在本文件）======
@torch.no_grad()
def _weak_view(x):
    import random, torch.nn.functional as F
    pad = random.choice([0,1,2])
    if pad > 0:
        x = F.pad(x, (pad,pad,pad,pad), mode='reflect')
        B,C,H,W = x.shape
        import random
        i, j = random.randint(0, H-32), random.randint(0, W-32)
        x = x[:, :, i:i+32, j:j+32]
    return x

@torch.no_grad()
def _js_div(p, q, eps=1e-12):
    m = 0.5*(p+q)
    kl_pm = (p.clamp_min(eps)*(p.clamp_min(eps).log()-m.clamp_min(eps).log())).sum(dim=1)
    kl_qm = (q.clamp_min(eps)*(q.clamp_min(eps).log()-m.clamp_min(eps).log())).sum(dim=1)
    return 0.5*(kl_pm+kl_qm)

class CATSDefender:
    def __init__(self, model, T_low=1.8, T_high=4.0, alpha=0.12, js_cap=0.50, device='cuda'):
        self.model = model.eval()
        self.T_low, self.T_high, self.alpha, self.js_cap = float(T_low), float(T_high), float(alpha), float(js_cap)
        self.device = device
    @torch.no_grad()
    def __call__(self, x, device='cuda'):
        x = x.to(self.device)
        x1, x2 = _weak_view(x.clone()), _weak_view(x.clone())
        z1, z2 = self.model(x1), self.model(x2)
        p1, p2 = F.softmax(z1, dim=1), F.softmax(z2, dim=1)
        js = _js_div(p1, p2); js_norm = (js/self.js_cap).clamp(0.0, 1.0)
        Ti = self.T_low + (self.T_high - self.T_low) * js_norm
        z0 = 0.5*(z1+z2)
        probs = F.softmax(z0 / Ti.unsqueeze(1), dim=1)
        if self.alpha > 0:
            C = probs.size(1)
            probs = (1.0-self.alpha)*probs + self.alpha*(1.0/C)
        return torch.log(probs.clamp_min(1e-12))

def defense_predict_none(model, x, device='cuda'):
    return model(x.to(device))

def defense_predict_cats(model, x, device='cuda', T_low=1.8, T_high=4.0, alpha=0.12, js_cap=0.50):
    global _cats_predictor
    if '_cats_predictor' not in globals() or globals()['_cats_predictor'] is None:
        globals()['_cats_predictor'] = CATSDefender(model, T_low, T_high, alpha, js_cap, device)
    return globals()['_cats_predictor'](x, device=device)

# ====== 简单 MIA：信心阈值/最大 logit 阈值 + TA 能量扫描 ======
@torch.no_grad()
def simple_conf_threshold_mia(predict_fn, x, device="cuda", thresh=0.999):
    pred_y = predict_fn(x, device).cpu()
    pred_y_probas = torch.softmax(pred_y, dim=1).numpy()
    conf = np.max(pred_y_probas, axis=-1)
    return (conf > thresh).astype(int)

@torch.no_grad()
def simple_logits_threshold_mia(predict_fn, x, device="cuda", thresh=11):
    pred_y = predict_fn(x, device).cpu().numpy()
    lmax = np.max(pred_y, axis=-1)
    return (lmax > thresh).astype(int)

@torch.no_grad()
def ta_mia_energy_scan(predict_fn, x, device="cuda", tau_list=(1.0,2.0,3.0,4.0,5.0)):
    logits_or_logp = predict_fn(x, device).cpu()
    B, _ = logits_or_logp.shape
    lse = torch.logsumexp(logits_or_logp, dim=1)
    is_logprob = torch.median(torch.abs(lse)).item() < 1e-3
    if is_logprob:
        p = torch.softmax(logits_or_logp, dim=1); yhat = p.argmax(dim=1)
        scores = []
        for tau in tau_list:
            p_tau = (p ** (1.0/tau)); p_tau = p_tau / (p_tau.sum(dim=1, keepdim=True) + 1e-12)
            l_tau = -torch.log(p_tau[torch.arange(B), yhat] + 1e-12)
            scores.append(l_tau.unsqueeze(1))
        scores = torch.cat(scores, dim=1)
    else:
        yhat = logits_or_logp.argmax(dim=1)
        scores = []
        for tau in tau_list:
            l_tau = -F.log_softmax(logits_or_logp / tau, dim=1)[torch.arange(B), yhat]
            scores.append(l_tau.unsqueeze(1))
        scores = torch.cat(scores, dim=1)
    score_min = scores.min(dim=1).values.numpy()
    thresh = np.median(score_min)
    return (score_min < thresh).astype(int)

# ====== TR-PGD 对抗样本（目标: 多温度期望损失）======
@torch.enable_grad()
def tr_pgd_attack(model, x, y, eps=8/255, alpha=2/255, iters=10, tau_list=(1.0,2.5,4.0), device='cuda'):
    model.eval()
    x = x.to(device); y = y.to(device)
    x_adv = x.clone().detach().requires_grad_(True)
    ce = torch.nn.CrossEntropyLoss(reduction='mean')
    for _ in range(iters):
        logits = model(x_adv)
        loss = sum(ce(logits/T, y) for T in tau_list) / float(len(tau_list))
        grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]
        x_adv = (x_adv + alpha * grad.sign()).detach()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0,1).detach().requires_grad_(True)
    return x_adv.detach()

# ====== 数据加载 ======
def build_loaders():
    mean = (0.5071, 0.4867, 0.4408)
    std  = (0.2675, 0.2565, 0.2761)
    tf_tr = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean,std)])
    tf_te = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean,std)])
    tr = datasets.CIFAR100(DATA_ROOT, train=True,  download=True, transform=tf_tr)
    te = datasets.CIFAR100(DATA_ROOT, train=False, download=True, transform=tf_te)
    # 用一小段 train 作为 MIA 的 in（例如 4 个 batch）
    in_subset = Subset(tr, list(range(0, 4*BATCH_EVAL)))
    in_loader  = DataLoader(in_subset, batch_size=BATCH_EVAL, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    out_loader = DataLoader(te,        batch_size=BATCH_EVAL, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    return in_loader, out_loader, DataLoader(te, batch_size=BATCH_EVAL, shuffle=False,
                                             num_workers=NUM_WORKERS, pin_memory=True)

@torch.no_grad()
def eval_top1(model, loader, predict_fn, device):
    model.eval()
    n, correct = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = predict_fn(x, device)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        n += y.size(0)
    return correct / n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--defense", choices=["off","cats"], default="off")
    ap.add_argument("--T_low", type=float, default=1.9)
    ap.add_argument("--T_high", type=float, default=4.6)
    ap.add_argument("--alpha",  type=float, default=0.14)
    ap.add_argument("--js_cap", type=float, default=0.45)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = models.resnet18(weights=None, num_classes=100).to(device)
    assert os.path.exists(MODEL_FP), f"Missing checkpoint: {MODEL_FP}"
    model.load_state_dict(torch.load(MODEL_FP, map_location=device, weights_only=False))

    in_loader, out_loader, test_loader = build_loaders()

    if args.defense == "cats":
        print(f"[Defense] CATS enabled: T_low={args.T_low}, T_high={args.T_high}, alpha={args.alpha}, js_cap={args.js_cap}")
        predict_fn = lambda x, dev: defense_predict_cats(model, x, device=dev,
                                                         T_low=args.T_low, T_high=args.T_high,
                                                         alpha=args.alpha, js_cap=args.js_cap)
    else:
        print("[Defense] OFF")
        predict_fn = lambda x, dev: defense_predict_none(model, x, device=dev)

    # ---- 干净准确率 ----
    acc_clean = eval_top1(model, test_loader, predict_fn, device)
    print(f"[Clean] Test Acc: {acc_clean:.4f}")

    # ---- MIA 评估 ----
    xin, yin = next(iter(in_loader)); xout, yout = next(iter(out_loader))
    mia_x = torch.cat([xin, xout], 0)
    mia_y = torch.cat([torch.ones(xin.size(0),1), torch.zeros(xout.size(0),1)], 0).numpy().astype(int)

    def _run_mia(name, fn):
        pred = fn(predict_fn, mia_x, device=device).reshape((-1,1))
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(mia_y, pred, labels=[0,1])
        tn, fp, fn_, tp = cm.ravel()
        acc = (tp+tn)/cm.sum()
        tpr = tp/(tp+fn_) if (tp+fn_)>0 else 0.0
        fpr = fp/(fp+tn)  if (fp+tn) >0 else 0.0
        adv = tpr - fpr
        print(f"[MIA:{name}] acc={100*acc:.2f}%  advantage={adv:.3f}")

    _run_mia("Conf",   simple_conf_threshold_mia)
    _run_mia("Logits", simple_logits_threshold_mia)
    _run_mia("TA-Scan", ta_mia_energy_scan)

    # ---- 对抗评估（TR-PGD）----
    @torch.no_grad()
    def _eval_adv():
        model.eval()
        n, correct = 0, 0
        for x, y in test_loader:
            xa = tr_pgd_attack(model, x, y, eps=8/255, alpha=2/255, iters=10, device=device)
            logits = predict_fn(xa, device)
            pred = logits.argmax(dim=1)
            y = y.to(device)
            correct += (pred == y).sum().item()
            n += y.size(0)
        return correct/n

    acc_adv = _eval_adv()
    print(f"[TR-PGD] Adv Acc: {acc_adv:.4f}")

if __name__ == "__main__":
    main()
