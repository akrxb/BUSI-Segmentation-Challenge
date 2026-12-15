#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
p12_refine_night.py — Entrenamiento nocturno y fusión optimizada (U-Net++ v1/v3_clahe + YOLOv8m-seg v2 + YOLOv8l-seg v2)

Uso:
  # 1. Ejecutar por la noche (entrena U-Net++ v3_clahe 5 folds + YOLOv8l-seg 640 5 folds + evalúa y genera CSVs):
  python3 p12_refine_night.py run

  # 2. Si solo quieres evaluar y generar CSVs con los modelos ya entrenados (sin entrenar nada nuevo, ~15 seg):
  python3 p12_refine_night.py eval --unet v1 --yolo v2
"""

import argparse
import os
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import p10_ensemble_5fold as base
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

ROOT = base.BASE_DIR
CKPT_P11 = ROOT / "checkpoints_p11"
CKPT_P12 = ROOT / "checkpoints_p12"
CACHE_P11 = ROOT / "cache_p11"
CACHE_P12 = ROOT / "cache_p12"

SIZE_UNET = 384
SIZE_YOLO = 640
FOLDS = list(range(base.N_FOLDS))

# Grids ampliados hacia YOLO v2 (w_unet=0.0 significa 100% YOLO, 0.15 = 85% YOLO + 15% U-Net++)
W_GRID = [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.55, 0.70]
T_GRID = [round(x, 2) for x in np.arange(0.20, 0.61, 0.05)]
AREA_GRID = [0.0002, 0.0005, 0.0012]
GATE_GRID = np.arange(0.10, 0.926, 0.025)


# ==============================================================================
# 1. UTILIDADES DE DATOS Y PREPROCESADO
# ==============================================================================
def read_rgb(path: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def load_data():
    base.prepare_dataset()
    df = base.load_train_dataframe()
    skf = StratifiedKFold(n_splits=base.N_FOLDS, shuffle=True, random_state=base.SEED)
    splits = list(skf.split(df, df["class"]))
    sample = pd.read_csv(base.DATA_DIR / "sample_submission.csv")
    test_dir = base.DATA_DIR / "test" / "images"
    test_paths = [test_dir / (str(i) if str(i).endswith(".png") else f"{i}.png") for i in sample.iloc[:, 0]]
    return df, splits, sample, test_paths


def enhance_ultrasound_v3_clahe(img_rgb: np.ndarray) -> np.ndarray:
    """
    Preprocesado que dio 0.79571 en Kaggle:
    1. Filtro bilateral suave (d=5, sigmaColor=30, sigmaSpace=30)
    2. Apertura/cierre morfológico 3x3 en luminancia L
    3. CLAHE calibrado (clipLimit=2.0, tileGridSize=8x8) en espacio LAB
    Sin padding negro para no distorsionar la normalización ImageNet.
    """
    denoised = cv2.bilateralFilter(img_rgb, d=5, sigmaColor=30, sigmaSpace=30)
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    l_clean = cv2.morphologyEx(l, cv2.MORPH_OPEN, kernel)
    l_clean = cv2.morphologyEx(l_clean, cv2.MORPH_CLOSE, kernel)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_clean)
    return cv2.cvtColor(cv2.merge((l_eq, a, b)), cv2.COLOR_LAB2RGB)


def to_tensor_v3(img_rgb: np.ndarray) -> torch.Tensor:
    img = enhance_ultrasound_v3_clahe(img_rgb)
    img = cv2.resize(img, (SIZE_UNET, SIZE_UNET), interpolation=cv2.INTER_AREA)
    x = (img.astype(np.float32) / 255.0 - base.IMAGENET_MEAN) / base.IMAGENET_STD
    return torch.from_numpy(x.astype(np.float32)).permute(2, 0, 1).contiguous()


# ==============================================================================
# 2. DATASET Y ENTRENAMIENTO U-NET++ V3 (CON CLAHE + SAMPLE-WISE DICE+BCE)
# ==============================================================================
class DatasetV3Clahe(Dataset):
    def __init__(self, df: pd.DataFrame, augment: bool = False, samples_per_epoch: int = 550):
        self.augment = augment
        self.base_len = len(df)
        self.virtual_len = samples_per_epoch if augment else self.base_len
        self.imgs = np.empty((self.base_len, SIZE_UNET, SIZE_UNET, 3), dtype=np.uint8)
        self.masks = np.empty((self.base_len, SIZE_UNET, SIZE_UNET), dtype=np.uint8)

        for i, row in enumerate(df.itertuples(index=False)):
            rgb = read_rgb(row.image_path)
            mask = base.load_merged_mask(row.stem, Path(row.mask_dir), rgb.shape[:2])
            enh = enhance_ultrasound_v3_clahe(rgb)
            self.imgs[i] = cv2.resize(enh, (SIZE_UNET, SIZE_UNET), interpolation=cv2.INTER_AREA)
            self.masks[i] = cv2.resize(mask, (SIZE_UNET, SIZE_UNET), interpolation=cv2.INTER_NEAREST)

    def __len__(self) -> int:
        return self.virtual_len

    def __getitem__(self, idx: int):
        real_i = idx % self.base_len
        img, mask = self.imgs[real_i], self.masks[real_i]
        if self.augment:
            img, mask = base.augment_ultrasound_pair(img, mask)
        x = (img.astype(np.float32) / 255.0 - base.IMAGENET_MEAN) / base.IMAGENET_STD
        img_t = torch.from_numpy(x.astype(np.float32)).permute(2, 0, 1).contiguous()
        mask_t = torch.from_numpy((mask > 0).astype(np.float32)).unsqueeze(0)
        return img_t, mask_t


def train_unet_v3_clahe(folds: list, df: pd.DataFrame, splits: list, device: torch.device) -> None:
    CKPT_P12.mkdir(exist_ok=True)
    for k in folds:
        out_path = CKPT_P12 / f"unet_v3_clahe_fold{k}.pth"
        if out_path.exists():
            ck = torch.load(out_path, map_location="cpu", weights_only=False)
            print(f"[U-Net++ v3_clahe fold {k}] ya existe -> Val Dice={ck['best_val_dice']:.4f}")
            continue

        base.seed_everything(base.SEED + 100 + k)
        tr_idx, va_idx = splits[k]
        tr_ds = DatasetV3Clahe(df.iloc[tr_idx], augment=True, samples_per_epoch=base.TRAIN_SAMPLES_PER_EPOCH)
        va_ds = DatasetV3Clahe(df.iloc[va_idx], augment=False)

        gen = torch.Generator().manual_seed(base.SEED + 100 + k)
        dl_tr = DataLoader(tr_ds, batch_size=4, shuffle=True, generator=gen,
                           pin_memory=(device.type == "cuda"), drop_last=True)
        dl_va = DataLoader(va_ds, batch_size=4, shuffle=False, pin_memory=(device.type == "cuda"))

        model = base.build_unetpp_model(device)
        criterion = base.SampleWiseDiceBCELoss(smooth=1.0, bce_weight=0.5).to(device)
        opt = optim.AdamW(model.parameters(), lr=base.UNET_LR, weight_decay=base.UNET_WEIGHT_DECAY)
        sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=base.UNET_EPOCHS, eta_min=1e-6)
        amp = (device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp)

        best_dice, best_ep, best_state = -1.0, 0, None
        accum_steps = 4  # 4 x 4 = batch efectivo 16 (cabe en 3.7 GB VRAM con AMP)

        print(f"\n--- Entrenando U-Net++ v3_clahe Fold {k}/4 ---")
        for ep in range(1, base.UNET_EPOCHS + 1):
            t0 = time.time()
            model.train()
            opt.zero_grad(set_to_none=True)
            for step, (x, t) in enumerate(dl_tr):
                x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
                t = t.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    logits = model(x)
                loss = criterion(logits.float(), t) / accum_steps
                scaler.scale(loss).backward()
                if (step + 1) % accum_steps == 0 or (step + 1) == len(dl_tr):
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
            sch.step()

            model.eval()
            vd = 0.0
            with torch.no_grad():
                for x, t in dl_va:
                    x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
                    t = t.to(device, non_blocking=True)
                    with torch.autocast(device_type=device.type, enabled=amp):
                        logits = model(x)
                    vd += base.hard_dice_batch_sum(logits, t).item()
            val_dice = vd / len(va_ds)
            mark = ""
            if val_dice > best_dice:
                best_dice, best_ep = val_dice, ep
                best_state = {key: val.detach().cpu().clone() for key, val in model.state_dict().items()}
                mark = " <- mejor"
            if ep % 5 == 0 or ep == 1 or mark:
                print(f"  [v3_clahe fold {k}] Ep {ep:02d}/{base.UNET_EPOCHS} | ValDice={val_dice:.4f} | {time.time() - t0:.1f}s{mark}", flush=True)

        torch.save({"model_state_dict": best_state, "best_val_dice": best_dice, "best_epoch": best_ep}, out_path)
        print(f"  [U-Net++ v3_clahe fold {k}] Guardado (Ep {best_ep}, ValDice={best_dice:.4f})")
        del model, opt, sch, scaler, dl_tr, dl_va, tr_ds, va_ds
        base.clear_gpu_memory()


# ==============================================================================
# 3. ENTRENAMIENTO YOLOv8l-seg (640px) PARA DIVERSIDAD DE ARQUITECTURA YOLO
# ==============================================================================
def train_yolo_large_640(folds: list, df: pd.DataFrame, splits: list, device: torch.device, batch: int = 4) -> None:
    CKPT_P12.mkdir(exist_ok=True)
    base.YOLO_WORK_DIR = ROOT / "yolo_p12_large_work"
    for k in folds:
        dest = CKPT_P12 / f"yolo_v2_large_fold{k}.pt"
        if dest.exists():
            print(f"[YOLOv8l-seg 640 fold {k}] ya existe")
            continue
        tr_idx, va_idx = splits[k]
        yaml_path = base.prepare_yolo_fold_dataset(k, df.iloc[tr_idx], df.iloc[va_idx])
        print(f"\n--- Entrenando YOLOv8l-seg 640 Fold {k}/4 ---")
        model = base.YOLO("yolov8l-seg.pt")
        model.train(
            data=str(yaml_path),
            epochs=80,
            patience=20,
            imgsz=SIZE_YOLO,
            batch=batch,
            device=0 if device.type == "cuda" else "cpu",
            project=str(base.YOLO_WORK_DIR / "runs"),
            name=f"fold_{k}",
            exist_ok=True,
            seed=base.SEED + 200 + k,
            workers=2,
            amp=True,
            degrees=10.0,
            translate=0.10,
            scale=0.35,
            shear=3.0,
            flipud=0.0,
            fliplr=0.5,
            mosaic=0.0,
            mixup=0.0,
            verbose=False,
        )
        shutil.copy2(model.trainer.best, dest)
        print(f"  [YOLOv8l-seg 640 fold {k}] Guardado -> {dest.name}")
        del model
        base.clear_gpu_memory()


# ==============================================================================
# 4. CACHÉ Y PREDICCIÓN MULTI-MODELO
# ==============================================================================
def get_ckpt_path(kind: str, tag: str, k: int) -> Path:
    if kind == "unet":
        if tag == "v1":
            return base.CHECKPOINT_DIR / f"unetpp_effb3_384_fold{k}.pth"
        if tag == "v3_clahe":
            return CKPT_P12 / f"unet_v3_clahe_fold{k}.pth"
    if kind == "yolo":
        if tag == "v2":
            return CKPT_P11 / f"yolo_v2_fold{k}.pt"
        if tag == "v2_large":
            return CKPT_P12 / f"yolo_v2_large_fold{k}.pt"
    raise ValueError(f"Modelo desconocido: {kind} {tag}")


def load_predictor(kind: str, tag: str, k: int, device: torch.device):
    path = get_ckpt_path(kind, tag, k)
    if kind == "yolo":
        model = base.YOLO(str(path))

        def predict(rgb: np.ndarray):
            h, w = rgb.shape[:2]
            bgr = cv2.cvtColor(base.enhance_ultrasound_clean(rgb), cv2.COLOR_RGB2BGR)
            total = np.zeros((h, w), dtype=np.float32)
            for flip in (False, True):
                src = np.ascontiguousarray(bgr[:, ::-1]) if flip else bgr
                res = model.predict(source=src, imgsz=SIZE_YOLO, conf=0.05, iou=0.5,
                                    retina_masks=True, verbose=False)[0]
                prob = np.zeros((h, w), dtype=np.float32)
                if res.masks is not None:
                    for m, c in zip(res.masks.data.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                        if m.shape != (h, w):
                            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
                        prob = np.maximum(prob, m * float(c))
                total += prob[:, ::-1] if flip else prob
            total /= 2.0
            return (total * 255).astype(np.uint8), np.array([total.max(), (total > 0.25).mean(), np.nan])
        return predict

    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = base.build_unetpp_model(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    @torch.no_grad()
    def predict(rgb: np.ndarray):
        h, w = rgb.shape[:2]
        x = to_tensor_v3(rgb)[None].to(device) if tag == "v3_clahe" else base.preprocess_image_tensor(rgb, SIZE_UNET)[None].to(device)
        if device.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        out = model(torch.cat([x, torch.flip(x, dims=[-1])]))
        p = torch.sigmoid(out.float())
        p = ((p[0] + torch.flip(p[1], dims=[-1])) / 2.0)[0].cpu().numpy()
        score = float(np.sort(p.ravel())[-100:].mean())
        full = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
        return (full * 255).astype(np.uint8), np.array([score, (full > 0.5).mean(), np.nan])
    return predict


def get_preds(kind: str, tag: str, df: pd.DataFrame, splits: list, test_paths: list, device: torch.device):
    # Reutilizar caché de p11 si ya existe para unet v1 o yolo v2
    p11_cache = CACHE_P11 / f"{kind}_{tag}.npz"
    if p11_cache.exists():
        z = np.load(p11_cache)
        return ([z[f"o{i}"] for i in range(len(df))], z["of"],
                [z[f"t{i}"] for i in range(len(test_paths))], z["tf"])

    paths = [get_ckpt_path(kind, tag, k) for k in FOLDS]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"Faltan checkpoints de {kind} {tag}: {missing}")

    CACHE_P12.mkdir(exist_ok=True)
    cache = CACHE_P12 / f"{kind}_{tag}.npz"
    if cache.exists() and cache.stat().st_mtime > max(p.stat().st_mtime for p in paths):
        z = np.load(cache)
        return ([z[f"o{i}"] for i in range(len(df))], z["of"],
                [z[f"t{i}"] for i in range(len(test_paths))], z["tf"])

    oof, of = [None] * len(df), np.zeros((len(df), 3))
    acc, tf = [None] * len(test_paths), np.zeros((len(test_paths), 3))
    for k in FOLDS:
        print(f"  [Cache] prediciendo {kind} {tag} fold {k}...", flush=True)
        predict = load_predictor(kind, tag, k, device)
        for i in splits[k][1]:
            oof[i], of[i] = predict(read_rgb(df.iloc[i]["image_path"]))
        for i, path in enumerate(test_paths):
            m, f = predict(read_rgb(path))
            acc[i] = m.astype(np.float32) if acc[i] is None else acc[i] + m
            tf[i] += f / base.N_FOLDS
        del predict
        base.clear_gpu_memory()

    tm = [(a / base.N_FOLDS).astype(np.uint8) for a in acc]
    np.savez_compressed(cache, of=of, tf=tf,
                        **{f"o{i}": m for i, m in enumerate(oof)},
                        **{f"t{i}": m for i, m in enumerate(tm)})
    return oof, of, tm, tf


def combine_family(preds_list: list):
    mean_maps = lambda maps: (sum(m.astype(np.float32) for m in maps) / len(maps)).astype(np.uint8)
    oof = [mean_maps(ms) for ms in zip(*[p[0] for p in preds_list])]
    test = [mean_maps(ms) for ms in zip(*[p[2] for p in preds_list])]
    return oof, np.stack([p[1] for p in preds_list], 1), test, np.stack([p[3] for p in preds_list], 1)


# ==============================================================================
# 5. DOS ESTRATEGIAS DE FUSIÓN (SIN RESCATE AGRESIVO) + VALIDACIÓN ANIDADA
# ==============================================================================
def clean_components(binary: np.ndarray, min_area_ratio: float) -> np.ndarray:
    if not binary.any():
        return binary
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    min_px = max(25, min_area_ratio * binary.size)
    keep = np.where(areas >= min_px)[0] + 1
    if len(keep) == 0:
        return np.zeros_like(binary, dtype=np.uint8)
    out = np.isin(lab, keep).astype(np.uint8)
    contours, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
    return out


def make_mask_linear(pu: np.ndarray, py: np.ndarray, w_u: float, thr: float, area_ratio: float) -> np.ndarray:
    """Fusión lineal ponderada sin rescate artificial 0.5*max."""
    m = (w_u * pu.astype(np.float32) + (1.0 - w_u) * py.astype(np.float32)) / 255.0
    binary = (m > thr).astype(np.uint8)
    return clean_components(binary, area_ratio)


def make_mask_yolo_anchored(pu: np.ndarray, py: np.ndarray, w_u: float, thr: float, area_ratio: float) -> np.ndarray:
    """
    Fusión anclada espacialmente en YOLO v2:
    Usa la región dilatada donde YOLO detecta lesión (prob > 0.15) para impedir que U-Net++
    alucine falsos positivos fuera del tumor, refinando únicamente los bordes internos.
    """
    py_f = py.astype(np.float32) / 255.0
    pu_f = pu.astype(np.float32) / 255.0
    anchor = (py_f > 0.15).astype(np.uint8)
    if not anchor.any():
        return np.zeros_like(anchor, dtype=np.uint8)

    k_size = max(15, int(min(py.shape) * 0.05) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    roi = cv2.dilate(anchor, kernel, iterations=1).astype(np.float32)

    m = (w_u * pu_f + (1.0 - w_u) * py_f) * roi
    binary = (m > thr).astype(np.uint8)
    return clean_components(binary, area_ratio)


def extract_gate_features(uf: np.ndarray, yf: np.ndarray) -> np.ndarray:
    cols = [
        uf[:, :, 0].mean(1),
        np.log(uf[:, :, 1].mean(1) + 1e-4),
        yf[:, :, 0].mean(1),
        np.log(yf[:, :, 1].mean(1) + 1e-4),
        yf[:, :, 0].max(1),
    ]
    return np.stack(cols, axis=1)


def report_metrics(title: str, preds: list, gts: list) -> float:
    dice = np.array([base.hard_dice_single(p, g) for p, g in zip(preds, gts)])
    gt_area = np.array([g.mean() for g in gts])
    empty = np.array([not p.any() for p in preds])
    lesion = gt_area > 0
    print(f"\n[{title}] Dice OOF={dice.mean():.4f} | FN={int((empty & lesion).sum())}/{lesion.sum()} "
          f"| FP={int((~empty & ~lesion).sum())}/{(~lesion).sum()}")
    q1, q2 = np.quantile(gt_area[lesion], [1 / 3, 2 / 3])
    for label, sel in [("pequeños", lesion & (gt_area <= q1)),
                       ("medianos", (gt_area > q1) & (gt_area <= q2)),
                       ("grandes", gt_area > q2)]:
        print(f"    {label:9s} n={sel.sum():3d} Dice={dice[sel].mean():.4f} FN={int(empty[sel].sum())} "
              f"mal localizados (Dice<0.3)={int((dice[sel] < 0.3).sum())}")
    return float(dice.mean())


def evaluate_and_export(unet_tags: list, yolo_tags: list, df: pd.DataFrame, splits: list,
                        sample: pd.DataFrame, test_paths: list, device: torch.device) -> None:
    U = combine_family([get_preds("unet", t, df, splits, test_paths, device) for t in unet_tags])
    Y = combine_family([get_preds("yolo", t, df, splits, test_paths, device) for t in yolo_tags])

    gts = []
    for row in df.itertuples(index=False):
        shape = cv2.imread(row.image_path).shape[:2]
        gts.append(base.load_merged_mask(row.stem, Path(row.mask_dir), shape))
    N = len(df)
    y_has_lesion = np.array([g.any() for g in gts])

    # Baseline puro YOLO v2 para comparar
    yolo_only_ref = [clean_components((v.astype(np.float32) / 255.0 > 0.35).astype(np.uint8), 0.0004) for v in Y[0]]
    report_metrics("Referencia YOLO solo (thr=0.35)", yolo_only_ref, gts)

    X, Xt = extract_gate_features(U[1], Y[1]), extract_gate_features(U[3], Y[3])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    p_lesion = np.zeros(N)
    for tr, va in splits:
        p_lesion[va] = clf.fit(X[tr], y_has_lesion[tr]).predict_proba(X[va])[:, 1]

    combos = [(mode, w, t, a)
              for mode in ("linear", "anchored")
              for w in W_GRID
              for t in T_GRID
              for a in AREA_GRID]
    print(f"\nEvaluando {len(combos)} combinaciones x {len(GATE_GRID)} umbrales de filtro en 546 imgs OOF...")

    D = np.zeros((len(combos), N), dtype=np.float32)
    for i in range(N):
        pu, py, gt = U[0][i], Y[0][i], gts[i]
        for c, (mode, w, t, a) in enumerate(combos):
            mask = make_mask_linear(pu, py, w, t, a) if mode == "linear" else make_mask_yolo_anchored(pu, py, w, t, a)
            D[c, i] = base.hard_dice_single(mask, gt)
        if (i + 1) % 100 == 0:
            print(f"  Progreso OOF: {i + 1}/{N}", flush=True)

    keep = p_lesion[None, :] >= GATE_GRID[:, None]
    empty_score = (~y_has_lesion).astype(np.float32)

    def best_on(idx):
        scores = np.stack([np.where(k[idx], D[:, idx], empty_score[idx]).mean(1) for k in keep])
        g, c = np.unravel_index(scores.argmax(), scores.shape)
        return float(GATE_GRID[g]), int(c)

    # Estimación honesta anidada
    nested_preds = [None] * N
    for tr, va in splits:
        thr_g, c = best_on(tr)
        mode, w, t, a = combos[c]
        for i in va:
            if p_lesion[i] >= thr_g:
                nested_preds[i] = (make_mask_linear(U[0][i], Y[0][i], w, t, a)
                                   if mode == "linear" else make_mask_yolo_anchored(U[0][i], Y[0][i], w, t, a))
            else:
                nested_preds[i] = np.zeros_like(gts[i])

    report_metrics("GANADOR ANIDADO (Estimación Honesta)", nested_preds, gts)

    # Ajuste final sobre los 546 OOF para exportar Test
    thr_g, c = best_on(np.arange(N))
    mode, w, t, a = combos[c]
    print(f"\n>>> CONFIGURACIÓN ÓPTIMA FINAL: modo={mode} | gate={thr_g:.3f} | w_unet={w:.2f} | thr={t:.2f} | area={a}")

    pt = clf.fit(X, y_has_lesion).predict_proba(Xt)[:, 1]
    rles = []
    for i in range(len(test_paths)):
        if pt[i] >= thr_g:
            mask = (make_mask_linear(U[2][i], Y[2][i], w, t, a)
                    if mode == "linear" else make_mask_yolo_anchored(U[2][i], Y[2][i], w, t, a))
            rles.append(base.mask_to_rle(mask))
        else:
            rles.append("")

    out = sample.iloc[:, :2].copy()
    out[out.columns[1]] = rles
    tag_str = f"unet-{'-'.join(unet_tags)}_yolo-{'-'.join(yolo_tags)}"
    out_csv = ROOT / f"submission_p12_{tag_str}.csv"
    out.to_csv(out_csv, index=False)
    print(f"[OK] {out_csv.name} generado -> Con lesión: {sum(r != '' for r in rles)}/{len(rles)} | Vacías: {sum(r == '' for r in rles)}/{len(rles)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["run", "eval", "unet_v3", "yolo_large"])
    ap.add_argument("--folds", type=int, nargs="+", default=FOLDS)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--unet", nargs="+", default=["v1", "v3_clahe"], choices=["v1", "v3_clahe"])
    ap.add_argument("--yolo", nargs="+", default=["v2", "v2_large"], choices=["v2", "v2_large"])
    args = ap.parse_args()

    t0 = time.time()
    base.seed_everything(base.SEED)
    device = base.setup_device()
    df, splits, sample, test_paths = load_data()

    if args.action == "run":
        train_unet_v3_clahe(args.folds, df, splits, device)
        train_yolo_large_640(args.folds, df, splits, device, batch=args.batch)
        # Genera tanto la combinación v1 + yolo v2 (segura) como el ensemble completo de 20 modelos
        evaluate_and_export(["v1"], ["v2"], df, splits, sample, test_paths, device)
        evaluate_and_export(["v1", "v3_clahe"], ["v2", "v2_large"], df, splits, sample, test_paths, device)
    elif args.action == "unet_v3":
        train_unet_v3_clahe(args.folds, df, splits, device)
    elif args.action == "yolo_large":
        train_yolo_large_640(args.folds, df, splits, device, batch=args.batch)
    else:
        evaluate_and_export(args.unet, args.yolo, df, splits, sample, test_paths, device)

    print(f"\nTiempo total: {(time.time() - t0) / 60.0:.1f} min")


if __name__ == "__main__":
    main()
