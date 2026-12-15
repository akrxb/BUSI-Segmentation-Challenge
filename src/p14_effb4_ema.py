#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
p14_effb4_ema.py — Entrenamiento de 5 folds de U-Net++ con EfficientNet-B4 + EMA
(Exponential Moving Average) optimizado para 3.70 GiB VRAM (RTX 3050 Laptop GPU)
y evaluación integrada mediante Nested CV junto a la caché de p11/p12.

Características clave:
  1. Arquitectura: UnetPlusPlus(encoder_name="efficientnet-b4", attention_type="scse").
  2. EMA (Exponential Moving Average) con decay=0.995 sobre los pasos de optimización
     (estabiliza los bordes en datasets médicos pequeños y mejora la calibración en malignos).
  3. Gestión estricta de 3.70 GiB VRAM:
     - Resolución 384x384, micro-batch=2 x accum_steps=8 (batch efectivo = 16).
     - AMP (FP16) + channels_last + limpieza explícita de caché CUDA entre folds.
  4. Evaluación Nested CV reutilizando exactamente los mapas ya cacheados en
     cache_p11/ y cache_p12/ (unet_v1, unet_v3_clahe, yolo_v2, yolo_v2_large)
     con el pipeline de fusión logística calibrada que dio 0.81245.

Uso:
  # Entrenar los 5 folds (salta automáticamente los folds ya guardados) + evaluar:
  python3 p14_effb4_ema.py run

  # Solo evaluar y exportar CSVs usando los checkpoints ya entrenados:
  python3 p14_effb4_ema.py eval
"""

import argparse
import copy
import gc
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

import p10_ensemble_5fold as base

ROOT = base.BASE_DIR
CKPT_P14 = ROOT / "checkpoints_p14"
CACHE_P11 = ROOT / "cache_p11"
CACHE_P12 = ROOT / "cache_p12"
CACHE_P14 = ROOT / "cache_p14"

CKPT_P14.mkdir(parents=True, exist_ok=True)
CACHE_P14.mkdir(parents=True, exist_ok=True)

N_FOLDS = base.N_FOLDS
FOLDS = list(range(N_FOLDS))
IMG_SIZE = 384
EPOCHS = 65
MICRO_BATCH = 2
ACCUM_STEPS = 8
LR = 3e-4
WEIGHT_DECAY = 1e-4
EMA_DECAY = 0.995

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_everything(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def preprocess_ultrasound_clean(img_bgr: np.ndarray) -> np.ndarray:
    """Filtrado bilateral suave que preserva bordes espiculados y sombra acústica."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return cv2.bilateralFilter(img_rgb, d=5, sigmaColor=25, sigmaSpace=25)


class BUSIDatasetB4(Dataset):
    def __init__(self, df: pd.DataFrame, img_size: int = IMG_SIZE, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.img_size = img_size
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def _augment(self, img: np.ndarray, mask: np.ndarray):
        # Flip horizontal (50%)
        if np.random.rand() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])

        # Rotación / escala / traslación afín moderada (70%)
        if np.random.rand() < 0.7:
            h, w = img.shape[:2]
            angle = np.random.uniform(-15.0, 15.0)
            scale = np.random.uniform(0.85, 1.15)
            tx = np.random.uniform(-0.08, 0.08) * w
            ty = np.random.uniform(-0.08, 0.08) * h
            M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
            M[0, 2] += tx
            M[1, 2] += ty
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # Contraste / brillo / gamma ecográfico (60%)
        if np.random.rand() < 0.6:
            alpha = np.random.uniform(0.85, 1.15)
            beta = np.random.uniform(-12.0, 12.0)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            gamma = np.random.uniform(0.85, 1.15)
            inv_g = 1.0 / gamma
            table = (np.arange(256, dtype=np.float32) / 255.0) ** inv_g * 255.0
            img = cv2.LUT(img, np.clip(table, 0, 255).astype(np.uint8))

        # Ruido speckle multiplicativo suave (30%)
        if np.random.rand() < 0.3:
            noise = np.random.normal(1.0, 0.05, size=img.shape[:2] + (1,)).astype(np.float32)
            img = np.clip(img.astype(np.float32) * noise, 0, 255).astype(np.uint8)

        return img, mask

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_bgr = cv2.imread(row["image_path"], cv2.IMREAD_COLOR)
        orig_h, orig_w = img_bgr.shape[:2]
        img = preprocess_ultrasound_clean(img_bgr)
        mask = base.load_merged_mask(row["stem"], Path(row["mask_dir"]), (orig_h, orig_w))

        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype(np.uint8)

        if self.is_train:
            img, mask = self._augment(img, mask)

        img_f = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor_x = torch.from_numpy(img_f.transpose(2, 0, 1)).float()
        tensor_y = torch.from_numpy(mask[None, ...]).float()
        return tensor_x, tensor_y


class ModelEMA:
    """Exponential Moving Average sobre parámetros y buffers flotantes."""
    def __init__(self, model: nn.Module, decay: float = EMA_DECAY):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def build_unetpp_effb4(device: torch.device) -> nn.Module:
    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b4",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        decoder_attention_type="scse",
    )
    return model.to(device=device, memory_format=torch.channels_last)


@torch.no_grad()
def evaluate_fold_ema(ema_model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    ema_model.eval()
    dices = []
    for x, y in loader:
        x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = ema_model(x)
            probs = torch.sigmoid(logits)
        preds = (probs[:, 0].cpu().numpy() >= 0.45).astype(np.uint8)
        gts = (y[:, 0].numpy() > 0.5).astype(np.uint8)
        for p, g in zip(preds, gts):
            dices.append(base.hard_dice_single(p, g))
    return float(np.mean(dices))


def train_effb4_ema(folds: list, df: pd.DataFrame, splits: list, device: torch.device):
    criterion = base.SampleWiseDiceBCELoss()

    for fold in folds:
        ckpt_path = CKPT_P14 / f"unet_effb4_ema_fold{fold}.pth"
        if ckpt_path.exists():
            print(f"[U-Net++ EffB4 EMA fold {fold}] ya existe -> {ckpt_path.name}")
            continue

        print(f"\n--- Entrenando U-Net++ EfficientNet-B4 + EMA | Fold {fold}/{N_FOLDS - 1} ---")
        seed_everything(base.SEED + fold * 100)
        tr_idx, va_idx = splits[fold]
        train_ds = BUSIDatasetB4(df.iloc[tr_idx], img_size=IMG_SIZE, is_train=True)
        val_ds = BUSIDatasetB4(df.iloc[va_idx], img_size=IMG_SIZE, is_train=False)

        train_loader = DataLoader(
            train_ds, batch_size=MICRO_BATCH, shuffle=True,
            num_workers=2, pin_memory=True, drop_last=True
        )
        val_loader = DataLoader(
            val_ds, batch_size=MICRO_BATCH, shuffle=False,
            num_workers=2, pin_memory=True
        )

        model = build_unetpp_effb4(device)
        ema_helper = ModelEMA(model, decay=EMA_DECAY)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda")

        best_dice = -1.0
        best_ep = 0

        for ep in range(1, EPOCHS + 1):
            t_ep = time.time()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0

            for step, (x, y) in enumerate(train_loader, start=1):
                x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
                y = y.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                    loss = criterion(logits, y) / ACCUM_STEPS

                scaler.scale(loss).backward()
                running_loss += float(loss.item()) * ACCUM_STEPS

                if step % ACCUM_STEPS == 0 or step == len(train_loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    ema_helper.update(model)

            scheduler.step()
            val_dice = evaluate_fold_ema(ema_helper.ema, val_loader, device)
            dt = time.time() - t_ep

            tag = ""
            if val_dice > best_dice:
                best_dice = val_dice
                best_ep = ep
                torch.save({
                    "fold": fold,
                    "epoch": ep,
                    "val_dice_ema": best_dice,
                    "model_state": ema_helper.ema.state_dict(),
                }, ckpt_path)
                tag = " <- mejor EMA"

            if ep <= 5 or ep % 5 == 0 or tag:
                avg_loss = running_loss / max(1, len(train_loader))
                print(f"  [EffB4-EMA fold {fold}] Ep {ep:02d}/{EPOCHS} | Loss={avg_loss:.4f} | ValDice(EMA)={val_dice:.4f} | {dt:.1f}s{tag}")

        print(f"  [U-Net++ EffB4 EMA fold {fold}] Guardado (Ep {best_ep}, ValDice={best_dice:.4f})")

        del model, ema_helper, optimizer, scheduler, scaler
        gc.collect()
        torch.cuda.empty_cache()


@torch.no_grad()
def predict_single_image_tta(model: nn.Module, img_bgr: np.ndarray, device: torch.device) -> np.ndarray:
    orig_h, orig_w = img_bgr.shape[:2]
    img = preprocess_ultrasound_clean(img_bgr)
    img_rs = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    img_flip = np.ascontiguousarray(img_rs[:, ::-1])

    batch = np.stack([
        (img_rs.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD,
        (img_flip.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD,
    ], axis=0).transpose(0, 3, 1, 2)

    x = torch.from_numpy(batch).to(device, memory_format=torch.channels_last)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        probs = torch.sigmoid(model(x))[:, 0].float().cpu().numpy()

    prob_384 = 0.5 * (probs[0] + probs[1][:, ::-1])
    prob_orig = cv2.resize(prob_384, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return np.clip(prob_orig * 255.0, 0, 255).astype(np.uint8)


def build_or_load_effb4_cache(df: pd.DataFrame, splits: list, test_paths: list, device: torch.device):
    cache_path = CACHE_P14 / "unet_effb4_ema.npz"
    n_train, n_test = len(df), len(test_paths)

    if cache_path.exists():
        z = np.load(cache_path)
        oof = [z[f"o{i}"] for i in range(n_train)]
        test = [z[f"t{i}"] for i in range(n_test)]
        print(f"[Cache] Cargado {cache_path.name} ({n_train} OOF, {n_test} Test)")
        return oof, test

    oof_maps = [None] * n_train
    test_accum = [None] * n_test

    for fold in FOLDS:
        ckpt_path = CKPT_P14 / f"unet_effb4_ema_fold{fold}.pth"
        if not ckpt_path.exists():
            raise SystemExit(f"Falta checkpoint {ckpt_path}. Ejecuta primero: python3 p14_effb4_ema.py run")

        print(f"  [Cache] Prediciendo U-Net++ EffB4 EMA fold {fold}...")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = build_unetpp_effb4(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        _, va_idx = splits[fold]
        for i in va_idx:
            img_bgr = cv2.imread(df.iloc[i]["image_path"], cv2.IMREAD_COLOR)
            oof_maps[i] = predict_single_image_tta(model, img_bgr, device)

        for i, tp in enumerate(test_paths):
            img_bgr = cv2.imread(str(tp), cv2.IMREAD_COLOR)
            p = predict_single_image_tta(model, img_bgr, device).astype(np.float32)
            test_accum[i] = p if test_accum[i] is None else (test_accum[i] + p)

        del model, ckpt
        gc.collect()
        torch.cuda.empty_cache()

    test_maps = [(t / float(N_FOLDS)).astype(np.uint8) for t in test_accum]
    save_dict = {f"o{i}": oof_maps[i] for i in range(n_train)}
    save_dict.update({f"t{i}": test_maps[i] for i in range(n_test)})
    np.savez_compressed(cache_path, **save_dict)
    print(f"[Cache] Guardado {cache_path.name}")
    return oof_maps, test_maps


def load_cached_npz(kind: str, tag: str, n_train: int, n_test: int):
    for folder in (CACHE_P14, CACHE_P12, CACHE_P11):
        path = folder / f"{kind}_{tag}.npz"
        if path.exists():
            z = np.load(path)
            oof = [z[f"o{i}"] for i in range(n_train)]
            test = [z[f"t{i}"] for i in range(n_test)]
            return oof, test
    raise SystemExit(f"No se encontró caché para {kind}_{tag}.npz")


def combine_family(maps_list: list) -> list:
    n = len(maps_list[0])
    k = float(len(maps_list))
    return [(sum(m[i].astype(np.float32) for m in maps_list) / k).astype(np.uint8) for i in range(n)]


def extract_presence_features(pu: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Extrae características compactas para el clasificador logístico de lesión."""
    u_flat = np.sort(pu.ravel())
    y_flat = np.sort(py.ravel())
    top100_u = float(u_flat[-100:].mean()) if u_flat.size >= 100 else float(u_flat.mean())
    top100_y = float(y_flat[-100:].mean()) if y_flat.size >= 100 else float(y_flat.mean())
    area_u35 = float(np.log1p((pu >= 0.35).sum()))
    area_y35 = float(np.log1p((py >= 0.35).sum()))
    max_u = float(pu.max())
    max_y = float(py.max())
    return np.array([max_u, top100_u, area_u35, max_y, top100_y, area_y35], dtype=np.float32)


def make_clean_mask(prob: np.ndarray, thr: float, min_area_ratio: float) -> np.ndarray:
    binary = (prob >= thr).astype(np.uint8)
    if not binary.any():
        return binary
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_px = max(1, int(prob.size * min_area_ratio))
    out = np.zeros_like(binary)
    for lbl in range(1, n):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_px:
            out[lab == lbl] = 1
    if out.any():
        contours, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
    return out


def evaluate_nested_and_export(
    unet_tags: list,
    yolo_tags: list,
    df: pd.DataFrame,
    splits: list,
    sample: pd.DataFrame,
    test_paths: list,
):
    n_train, n_test = len(df), len(test_paths)
    u_pairs = [load_cached_npz("unet", t, n_train, n_test) for t in unet_tags]
    y_pairs = [load_cached_npz("yolo", t, n_train, n_test) for t in yolo_tags]

    U_oof = combine_family([p[0] for p in u_pairs])
    U_test = combine_family([p[1] for p in u_pairs])
    Y_oof = combine_family([p[0] for p in y_pairs])
    Y_test = combine_family([p[1] for p in y_pairs])

    gts = []
    for row in df.itertuples(index=False):
        shape = cv2.imread(row.image_path).shape[:2]
        gts.append(base.load_merged_mask(row.stem, Path(row.mask_dir), shape))
    classes = df["class"].to_numpy()
    y_bin = np.array([1 if g.any() else 0 for g in gts], dtype=np.int32)

    # 1. Probabilidades OOF de presencia mediante Regresión Logística sin fuga
    X_oof = np.stack([extract_presence_features(u.astype(np.float32) / 255.0, y.astype(np.float32) / 255.0)
                      for u, y in zip(U_oof, Y_oof)], axis=0)
    X_test = np.stack([extract_presence_features(u.astype(np.float32) / 255.0, y.astype(np.float32) / 255.0)
                       for u, y in zip(U_test, Y_test)], axis=0)

    p_gate_oof = np.zeros(n_train, dtype=np.float32)
    p_gate_test = np.zeros(n_test, dtype=np.float32)
    for tr, va in splits:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_oof[tr])
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=base.SEED)
        clf.fit(X_tr, y_bin[tr])
        p_gate_oof[va] = clf.predict_proba(scaler.transform(X_oof[va]))[:, 1]
        p_gate_test += clf.predict_proba(scaler.transform(X_test))[:, 1] / float(N_FOLDS)

    # 2. Búsqueda de hiperparámetros de fusión (manteniendo el esquema calibrado ganador de p12)
    w_grid = [0.60, 0.65, 0.70, 0.75, 0.80]
    thr_grid = [0.28, 0.30, 0.32, 0.35]
    area_grid = [0.0008, 0.0012, 0.0016]
    gate_grid = [0.08, 0.10, 0.12, 0.15, 0.20, 0.25]

    combos = [(w, t, a) for w in w_grid for t in thr_grid for a in area_grid]
    D_raw = np.zeros((len(combos), n_train), dtype=np.float32)

    for i in range(n_train):
        pu = U_oof[i].astype(np.float32) / 255.0
        py = Y_oof[i].astype(np.float32) / 255.0
        gt = gts[i]
        blends = {w: w * pu + (1.0 - w) * py for w in w_grid}
        for c, (w, t, a) in enumerate(combos):
            m = make_clean_mask(blends[w], t, a)
            D_raw[c, i] = base.hard_dice_single(m, gt)

    # Evaluación Nested CV sobre (combo, gate)
    nested_preds = [None] * n_train
    for tr, va in splits:
        best_score = -1.0
        best_cg = (0, 0.10)
        for g in gate_grid:
            pass_gate = (p_gate_oof[tr] >= g)[None, :]
            # Si no pasa gate -> máscara vacía -> Dice = 1 si y_bin==0, else 0
            empty_dice = (1.0 - y_bin[tr])[None, :]
            scores = np.where(pass_gate, D_raw[:, tr], empty_dice).mean(axis=1)
            c_idx = int(scores.argmax())
            if float(scores[c_idx]) > best_score:
                best_score = float(scores[c_idx])
                best_cg = (c_idx, g)

        w, t, a = combos[best_cg[0]]
        g = best_cg[1]
        for i in va:
            if p_gate_oof[i] < g:
                nested_preds[i] = np.zeros_like(gts[i], dtype=np.uint8)
            else:
                prob = (w * U_oof[i].astype(np.float32) + (1.0 - w) * Y_oof[i].astype(np.float32)) / 255.0
                nested_preds[i] = make_clean_mask(prob, t, a)

    dices = np.array([base.hard_dice_single(p, g) for p, g in zip(nested_preds, gts)])
    gt_area = np.array([g.mean() for g in gts])
    empty = np.array([not p.any() for p in nested_preds])
    lesion = gt_area > 0

    tag_title = f"UNET({'+'.join(unet_tags)}) + YOLO({'+'.join(yolo_tags)})"
    print(f"\n[GANADOR ANIDADO p14 | {tag_title}] Dice OOF = {dices.mean():.4f} | FN = {int((empty & lesion).sum())}/{lesion.sum()} | FP = {int((~empty & ~lesion).sum())}/{(~lesion).sum()}")
    for cls_name in ("benign", "malignant", "normal"):
        sel = (classes == cls_name)
        print(f"    {cls_name:9s} : {dices[sel].mean():.4f}  ({sel.sum()} imgs)")

    # Selección global sobre todo OOF para generar Test
    best_score_all = -1.0
    best_cg_all = (0, 0.10)
    for g in gate_grid:
        pass_gate = (p_gate_oof >= g)[None, :]
        empty_dice = (1.0 - y_bin)[None, :]
        scores = np.where(pass_gate, D_raw, empty_dice).mean(axis=1)
        c_idx = int(scores.argmax())
        if float(scores[c_idx]) > best_score_all:
            best_score_all = float(scores[c_idx])
            best_cg_all = (c_idx, g)

    w_opt, t_opt, a_opt = combos[best_cg_all[0]]
    g_opt = best_cg_all[1]
    print(f">>> CONFIGURACIÓN ÓPTIMA: w_unet={w_opt:.2f} | thr={t_opt:.2f} | area={a_opt:.4f} | gate={g_opt:.3f}")

    rles = []
    for i in range(n_test):
        if p_gate_test[i] < g_opt:
            rles.append("")
        else:
            prob = (w_opt * U_test[i].astype(np.float32) + (1.0 - w_opt) * Y_test[i].astype(np.float32)) / 255.0
            mask = make_clean_mask(prob, t_opt, a_opt)
            rles.append(base.mask_to_rle(mask) if mask.any() else "")

    out = sample.iloc[:, :2].copy()
    out[out.columns[1]] = rles
    fname = f"submission_p14_unet-{'-'.join(unet_tags)}_yolo-{'-'.join(yolo_tags)}.csv"
    out_csv = ROOT / fname
    out.to_csv(out_csv, index=False)
    print(f"[OK] {fname} generado -> Con lesión: {sum(r != '' for r in rles)}/{n_test} | Vacías: {sum(r == '' for r in rles)}/{n_test}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "eval"], default="run", nargs="?")
    ap.add_argument("--folds", nargs="+", type=int, default=FOLDS)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if device.type == "cuda" else 0.0
    print(f"[GPU] {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} ({vram_gb:.2f} GB VRAM) | Res={IMG_SIZE}x{IMG_SIZE} | EMA={EMA_DECAY} | MicroBatch={MICRO_BATCH}x{ACCUM_STEPS}")

    base.prepare_dataset()
    df = base.load_train_dataframe()
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=base.SEED)
    splits = list(skf.split(df, df["class"]))
    sample = pd.read_csv(base.DATA_DIR / "sample_submission.csv")
    test_dir = base.DATA_DIR / "test" / "images"
    test_paths = [test_dir / (str(i) if str(i).endswith(".png") else f"{i}.png") for i in sample.iloc[:, 0]]

    if args.mode == "run":
        train_effb4_ema(args.folds, df, splits, device)

    build_or_load_effb4_cache(df, splits, test_paths, device)

    # 1. Evaluación del nuevo ensemble con la base ganadora (0.81245) + EffB4 EMA (20 modelos)
    evaluate_nested_and_export(["v1", "v3_clahe", "effb4_ema"], ["v2"], df, splits, sample, test_paths)

    # 2. Evaluación completa con todas las familias (25 modelos)
    evaluate_nested_and_export(["v1", "v3_clahe", "effb4_ema"], ["v2", "v2_large"], df, splits, sample, test_paths)

    print(f"\nTiempo total: {(time.time() - t0) / 60.0:.1f} min")


if __name__ == "__main__":
    main()
