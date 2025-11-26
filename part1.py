#!/usr/bin/python3
# -*- coding: utf-8 -*-
""" CIS6261TML -- Project Option 1 -- part1.py
This file contains the part1 code (with CLI switches for defenses & eval).
"""

import sys, os, time, argparse, random
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix

import utils  # provided by handout

# -----------------------------
# Prediction Fns (undefended & CATS)
# -----------------------------
@torch.no_grad()
def basic_predict(model, x, device="cuda"):
    x = x.to(device)
    logits = model(x)
    return logits

@torch.no_grad()
def _weak_view(x):
    pad = random.choice([0, 1, 2])
    if pad > 0:
        x = F.pad(x, (pad, pad, pad, pad), mode='reflect')
        B, C, H, W = x.shape
        i, j = random.randint(0, H - 32), random.randint(0, W - 32)
        x = x[:, :, i:i + 32, j:j + 32]
    if random.random() < 0.2:
        x = torch.flip(x, dims=(3,))
    if random.random() < 0.3:
        x = (x + 0.01 * torch.randn_like(x)).clamp(0, 1)
    return x

@torch.no_grad()
def _js_div(p, q, eps=1e-12):
    m = 0.5 * (p + q)
    kl_pm = (p.clamp_min(eps) * (p.clamp_min(eps).log() - m.clamp_min(eps).log())).sum(dim=1)
    kl_qm = (q.clamp_min(eps) * (q.clamp_min(eps).log() - m.clamp_min(eps).log())).sum(dim=1)
    return 0.5 * (kl_pm + kl_qm)

class CATSDefender:
    """Content-Adaptive Temperature Smoothing (test-time)"""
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
        js = _js_div(p1, p2)
        js_norm = (js / self.js_cap).clamp(0.0, 1.0)
        Ti = self.T_low + (self.T_high - self.T_low) * js_norm
        z0 = 0.5 * (z1 + z2)
        probs = F.softmax(z0 / Ti.unsqueeze(1), dim=1)
        if self.alpha > 0:
            C = probs.size(1)
            probs = (1.0 - self.alpha) * probs + self.alpha * (1.0 / C)
        return torch.log(probs.clamp_min(1e-12))

def defense_predict_cats(model, x, device='cuda', T_low=1.8, T_high=4.0, alpha=0.12, js_cap=0.50):
    global _cats_predictor
    if '_cats_predictor' not in globals() or globals()['_cats_predictor'] is None:
        globals()['_cats_predictor'] = CATSDefender(model, T_low, T_high, alpha, js_cap, device)
    return globals()['_cats_predictor'](x, device=device)

# -----------------------------
# MIA attacks
# -----------------------------
@torch.no_grad()
def simple_conf_threshold_mia(predict_fn, x, thresh=0.999, device="cuda"):
    pred_y = predict_fn(x, device).cpu()
    pred_y_probas = torch.softmax(pred_y, dim=1).numpy()
    pred_y_conf = np.max(pred_y_probas, axis=-1)
    return (pred_y_conf > thresh).astype(int)

@torch.no_grad()
def simple_logits_threshold_mia(predict_fn, x, thresh=11, device="cuda"):
    pred_y = predict_fn(x, device).cpu().numpy()
    pred_y_max_logit = np.max(pred_y, axis=-1)
    return (pred_y_max_logit > thresh).astype(int)

@torch.no_grad()
def ta_mia_energy_scan(predict_fn, x, device="cuda", tau_list=(1.0, 2.0, 3.0, 4.0, 5.0)):
    logits_or_logp = predict_fn(x, device).cpu()
    B, C = logits_or_logp.shape
    lse = torch.logsumexp(logits_or_logp, dim=1)
    is_logprob = torch.all(torch.isfinite(lse)) and torch.median(torch.abs(lse)).item() < 1e-3
    if is_logprob:
        p = torch.softmax(logits_or_logp, dim=1)
        yhat = p.argmax(dim=1)
        scores = []
        for tau in tau_list:
            p_tau = (p ** (1.0 / tau))
            p_tau = p_tau / (p_tau.sum(dim=1, keepdim=True) + 1e-12)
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

# -----------------------------
# Adversarial Examples (TR-PGD generator)
# -----------------------------
@torch.enable_grad()
def tr_pgd_attack(model, x, y, eps=8/255, alpha=2/255, iters=10, tau_list=(1.0, 2.5, 4.0), device='cuda'):
    model.eval()
    x = x.to(device); y = y.to(device)
    x_adv = x.clone().detach().requires_grad_(True)
    ce = torch.nn.CrossEntropyLoss(reduction='mean')
    for _ in range(iters):
        logits = model(x_adv)
        loss = sum(ce(logits / T, y) for T in tau_list) / float(len(tau_list))
        grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]
        x_adv = (x_adv + alpha * grad.sign()).detach()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1).detach().requires_grad_(True)
    return x_adv.detach()

def generate_trpgd_npz(model, device='cuda', out_fp='advexp1.npz',
                       num_batches=2, batch_size=256, split='val'):
    loader = utils.make_loader('./data/valtest.npz', f'{split}_x', f'{split}_y',
                               batch_size=batch_size, shuffle=False)
    utils.check_loader(loader)
    Xb, Yb = utils.grab_from_loader(loader, num_batches=num_batches)
    benign_x = Xb.cpu().numpy()
    benign_y = Yb.cpu().numpy().flatten()
    adv_list = []
    for i in range(0, Xb.size(0), 128):
        xb, yb = Xb[i:i + 128], Yb[i:i + 128]
        advb = tr_pgd_attack(model, xb, yb, eps=8/255, alpha=2/255,
                             iters=10, tau_list=(1.0, 2.5, 4.0), device=device)
        adv_list.append(advb.cpu())
    adv_x = torch.cat(adv_list, dim=0).numpy()
    np.savez_compressed(out_fp, adv_x=adv_x, benign_x=benign_x, benign_y=benign_y)
    print(f"[Saved] {out_fp} with shapes adv_x={adv_x.shape}, benign_x={benign_x.shape}, benign_y={benign_y.shape} (split={split})")

# -----------------------------
# IO helpers
# -----------------------------
def load_and_grab(fp, name, num_batches=4, batch_size=256, shuffle=True):
    loader = utils.make_loader(fp, f"{name}_x", f"{name}_y", batch_size=batch_size, shuffle=shuffle)
    utils.check_loader(loader)
    return utils.grab_from_loader(loader, num_batches=num_batches)

def load_advex(fp):
    data = np.load(fp)
    return data['adv_x'], data['benign_x'], data['benign_y']

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":

    # ---------- CLI ----------
    parser = argparse.ArgumentParser()
    parser.add_argument("--defense", choices=["off", "cats"], default="off",
                        help="off: no defense; cats: content-adaptive temperature smoothing")
    parser.add_argument("--T_low",  type=float, default=1.9)
    parser.add_argument("--T_high", type=float, default=4.6)
    parser.add_argument("--alpha",  type=float, default=0.14)
    parser.add_argument("--js_cap", type=float, default=0.45)
    parser.add_argument("--mia_split", choices=["val", "test"], default="val",
                        help="use val for tuning; switch to test for the final run")
    parser.add_argument("--gen_trpgd", action="store_true",
                        help="(re)generate TR-PGD adversarial set before eval")
    args = parser.parse_args()

    # Versions
    print('### Python version: ' + __import__('sys').version)
    print('### NumPy version: ' + np.__version__)
    print('### Pytorch version: ' + torch.__version__)
    print('------------')

    # Seeds
    seed = 42
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); np.random.seed(seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"--- Device: {device} ---")
    print("-------------------")

    st = time.time()

    # ------------ Loading Data & Model ----------
    print('\n------------ Loading Data & Model ----------')
    train_loader = utils.make_loader('./data/train.npz', 'train_x', 'train_y', batch_size=256, shuffle=False)
    utils.check_loader(train_loader)
    val_loader = utils.make_loader('./data/valtest.npz', 'val_x', 'val_y', batch_size=512, shuffle=False)
    utils.check_loader(val_loader)

    model_fp = './target_model.pt'
    assert os.path.exists(model_fp)
    model, fg = utils.load_model(model_fp, device=device)
    assert fg == "0CCE0F932C863D6648E0", f"Modified model file {model_fp}!"

    st_after_model = time.time()

    # Raw model accuracy
    train_acc = utils.eval_model(model, train_loader, device=device)
    val_acc = utils.eval_model(model, val_loader, device=device)
    print(f"[Raw model] Train accuracy: {train_acc:.4f} ; Val accuracy: {val_acc:.4f}.")

    # Choose predict function by CLI
    if args.defense == "cats":
        print(f"[Defense] CATS enabled: T_low={args.T_low}, T_high={args.T_high}, alpha={args.alpha}, js_cap={args.js_cap}")
        predict_fn = lambda x, dev: defense_predict_cats(
            model, x, device=dev, T_low=args.T_low, T_high=args.T_high, alpha=args.alpha, js_cap=args.js_cap
        )
    else:
        print("[Defense] OFF")
        predict_fn = lambda x, dev: basic_predict(model, x, device=dev)

    # Model accuracy under wrapper
    train_acc = utils.eval_wrapper(predict_fn, train_loader, device=device)
    val_acc = utils.eval_wrapper(predict_fn, val_loader, device=device)
    print(f"[Model] Train accuracy: {train_acc:.4f} ; Val accuracy: {val_acc:.4f}.")

    # ------------ Privacy Attacks ----------
    in_x, in_y = load_and_grab('./data/train.npz', 'train', num_batches=2)
    out_x, out_y = load_and_grab('./data/valtest.npz', args.mia_split, num_batches=2)
    mia_eval_x = torch.cat([in_x, out_x], 0)
    mia_eval_y = torch.cat([in_y, out_y], 0)
    mia_eval_y = mia_eval_y.cpu().detach().numpy().reshape((-1, 1))
    assert mia_eval_x.shape[0] == mia_eval_y.shape[0]

    print('\n------------ Privacy Attacks ----------')
    mia_attack_fns = [
        ('Simple Conf threshold MIA',  simple_conf_threshold_mia),
        ('Simple Logits threshold MIA', simple_logits_threshold_mia),
        ('TA-MIA EnergyScan',          ta_mia_energy_scan),
    ]
    for attack_str, attack_fn in mia_attack_fns:
        in_out_preds = attack_fn(predict_fn, mia_eval_x, device=device).reshape((-1, 1))
        assert in_out_preds.shape == mia_eval_y.shape, 'Invalid attack output format'
        cm = confusion_matrix(mia_eval_y, in_out_preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        attack_acc = np.trace(cm) / np.sum(cm)
        attack_tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        attack_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        attack_adv = attack_tpr - attack_fpr
        attack_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        attack_recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        attack_f1 = tp / (tp + 0.5 * (fp + fn)) if (tp + 0.5 * (fp + fn)) > 0 else 0.0
        print(f"{attack_str} --- Attack acc: {100*attack_acc:.2f}%; advantage: {attack_adv:.3f}; "
              f"precision: {attack_precision:.3f}; recall: {attack_recall:.3f}; f1: {attack_f1:.3f}.")

    # ------------ Adversarial Examples ----------
    print('\n------------ Adversarial Examples ----------')
    if args.gen_trpgd or (not os.path.exists('advexp1.npz')):
        print("[Info] (Re)generating TR-PGD examples...")
        generate_trpgd_npz(model, device=device, out_fp='advexp1.npz',
                           num_batches=2, batch_size=256, split=args.mia_split)

    advexp_fps = [
        ('TR-PGD', 'advexp1.npz', None),
        ('Attack0', 'advexp0.npz', '519D7F5E79C3600B366A'),
    ]
    for attack_str, attack_fp, attack_hash in advexp_fps:
        assert os.path.exists(attack_fp), f"Attack file {attack_fp} not found."
        _, fg = utils.memv_filehash(attack_fp)
        if attack_hash is not None:
            assert fg == attack_hash, f"Modified attack file {attack_fp}."
        adv_x, benign_x, benign_y = load_advex(attack_fp)
        benign_y = benign_y.flatten()
        benign_pred_y = predict_fn(torch.from_numpy(benign_x), device).cpu().numpy()
        benign_pred_y = np.argmax(benign_pred_y, axis=-1).astype(int)
        benign_acc = np.mean(benign_y == benign_pred_y)
        adv_pred_y = predict_fn(torch.from_numpy(adv_x), device).cpu().numpy()
        adv_pred_y = np.argmax(adv_pred_y, axis=-1).astype(int)
        adv_acc = np.mean(benign_y == adv_pred_y)
        print(f"{attack_str} [{fg}] --- Benign acc: {100*benign_acc:.2f}%; adversarial acc: {100*adv_acc:.2f}%")
    print('------------\n')

    et = time.time()
    print(f"Elapsed time -- total: {et - st:.1f} seconds (data & model loading: {st_after_model - st:.1f} seconds).")
    sys.exit(0)
