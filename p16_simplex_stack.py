#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
p16_simplex_stack.py — Optimización continua de pesos individuales por modelo
(unet_v1, unet_v3_clahe, unet_effb4_ema, yolo_v2, yolo_v2_large) + suavizado de bordes
sobre los cachés ya guardados (~30 segundos, cero entrenamiento).
"""

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold

import p10_ensemble_5fold as base

ROOT = base.BASE_DIR
CACHE_DIRS = [ROOT / "cache_p14", ROOT / "cache_p12", ROOT / "cache_p11"]
N_FOLDS = base.N_FOLDS


def load_cached_npz(kind: str, tag: str, n_train: int, n_test: int):
    for folder in CACHE_DIRS:
        path = folder / f"{kind}_{tag}.npz"
        if path.exists():
            z = np.load(path)
            oof = [z[f"o{i}"].astype(np.float32) / 255.0 for i in range(n_train)]
            test = [z[f"t{i}"].astype(np.float32) / 255.0 for i in range(n_test)]
            return oof, test
    raise SystemExit(f"No se encontró caché para {kind}_{tag}.npz")


def soft_dice_dataset(probs_list: list, gts: list) -> float:
    """Soft Dice medio por imagen (diferenciable/suave para optimizar pesos)."""
    total = 0.0
    for p, g in zip(probs_list, gts):
        g_f = g.astype(np.float32)
        inter = float((p * g_f).sum())
        denom = float(p.sum() + g_f.sum())
        total += (2.0 * inter + 1e-5) / (denom + 1e-5)
    return total / len(gts)


def postprocess_clean(prob: np.ndarray, thr: float, peak_thr: float, min_area_ratio: float, smooth_k: int = 0) -> np.ndarray:
    """
    Postprocesado quirúrgico:
      1. Histéresis leve: requiere pico máximo >= peak_thr para evitar FP en normales.
      2. Binariza a umbral `thr` (más bajo para capturar bordes espiculados en malignas).
      3. Filtra ruido menor a `min_area_ratio`, rellena huecos y opcionalmente suaviza contorno.
    """
    if prob.max() < peak_thr:
        return np.zeros_like(prob, dtype=np.uint8)

    binary = (prob >= thr).astype(np.uint8)
    if not binary.any():
        return binary

    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_px = max(20, int(prob.size * min_area_ratio))
    out = np.zeros_like(binary)
    for lbl in range(1, n):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_px:
            out[lab == lbl] = 1

    if out.any():
        contours, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
        if smooth_k > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (smooth_k, smooth_k))
            out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k)
            out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k)
    return out


def optimize_model_weights(models_oof: list, gts: list, idx: np.ndarray) -> np.ndarray:
    """Encuentra pesos no negativos que suman 1 maximizando Soft Dice en el subconjunto `idx`."""
    m = len(models_oof)
    sub_gts = [gts[i] for i in idx]
    sub_models = [[models_oof[k][i] for i in idx] for k in range(m)]

    def loss_fn(raw_w):
        w = np.exp(raw_w)
        w = w / w.sum()
        blended = []
        for j in range(len(idx)):
            acc = w[0] * sub_models[0][j]
            for k in range(1, m):
                acc = acc + w[k] * sub_models[k][j]
            blended.append(acc)
        return -soft_dice_dataset(blended, sub_gts)

    res = minimize(loss_fn, np.zeros(m, dtype=np.float64), method="Nelder-Mead",
                   options={"maxiter": 180, "xatol": 1e-3, "fatol": 1e-5})
    w_opt = np.exp(res.x)
    return (w_opt / w_opt.sum()).astype(np.float32)


def run_experiment(name: str, model_specs: list, df: pd.DataFrame, splits: list,
                   gts: list, sample: pd.DataFrame, test_paths: list):
    n_train, n_test = len(df), len(test_paths)
    classes = df["class"].to_numpy()
    y_bin = np.array([1 if g.any() else 0 for g in gts], dtype=np.int32)

    loaded = [load_cached_npz(kind, tag, n_train, n_test) for kind, tag in model_specs]
    models_oof = [x[0] for x in loaded]
    models_test = [x[1] for x in loaded]
    labels = [f"{k}_{t}" for k, t in model_specs]

    # 1. Evaluación individual de cada modelo con umbral 0.35 para ver su fuerza real
    if len(model_specs) == 5:
        print("\n--- RENDIMIENTO INDIVIDUAL EN OOF (thr=0.35, area=0.0008) ---")
        for lbl, m_oof in zip(labels, models_oof):
            d_ind = np.mean([base.hard_dice_single(postprocess_clean(p, 0.35, 0.35, 0.0008), g)
                             for p, g in zip(m_oof, gts)])
            print(f"  {lbl:20s}: Dice OOF = {d_ind:.4f}")

    # 2. Optimización anidada de pesos individuales + umbral/histéresis
    print(f"\n[{name}] Optimizando pesos individuales en cada fold (Nested CV)...")
    oof_blended = [None] * n_train
    fold_weights = []
    for k, (tr, va) in enumerate(splits):
        w_f = optimize_model_weights(models_oof, gts, tr)
        fold_weights.append(w_f)
        for i in va:
            acc = w_f[0] * models_oof[0][i]
            for m_idx in range(1, len(models_oof)):
                acc = acc + w_f[m_idx] * models_oof[m_idx][i]
            oof_blended[i] = acc

    mean_w = np.mean(fold_weights, axis=0)
    mean_w /= mean_w.sum()
    print("  Pesos medios aprendidos:", " | ".join(f"{l}={w:.3f}" for l, w in zip(labels, mean_w)))

    # 3. Búsqueda compacta de (thr, peak_thr, area, smooth_k) sobre los mapas ya ponderados
    grid = [
        (thr, peak, area, sm)
        for thr in (0.28, 0.30, 0.32, 0.35, 0.38)
        for peak in (0.30, 0.35, 0.42, 0.48) if peak >= thr
        for area in (0.0006, 0.0008, 0.0012)
        for sm in (0, 3)
    ]

    D = np.zeros((len(grid), n_train), dtype=np.float32)
    for i in range(n_train):
        p, g = oof_blended[i], gts[i]
        for c, (thr, peak, area, sm) in enumerate(grid):
            D[c, i] = base.hard_dice_single(postprocess_clean(p, thr, peak, area, sm), g)

    nested_preds = [None] * n_train
    for tr, va in splits:
        best_c = int(D[:, tr].mean(axis=1).argmax())
        thr, peak, area, sm = grid[best_c]
        for i in va:
            nested_preds[i] = postprocess_clean(oof_blended[i], thr, peak, area, sm)

    dices = np.array([base.hard_dice_single(p, g) for p, g in zip(nested_preds, gts)])
    empty = np.array([not p.any() for p in nested_preds])
    lesion = y_bin == 1
    print(f"[{name}] Dice OOF ANIDADO = {dices.mean():.4f} | FN = {int((empty & lesion).sum())}/{lesion.sum()} | FP = {int((~empty & ~lesion).sum())}/{(~lesion).sum()}")
    for cls_name in ("benign", "malignant", "normal"):
        sel = (classes == cls_name)
        print(f"    {cls_name:9s} : {dices[sel].mean():.4f}")

    best_c_all = int(D.mean(axis=1).argmax())
    thr_o, peak_o, area_o, sm_o = grid[best_c_all]
    print(f">>> ÓPTIMO [{name}]: thr={thr_o:.2f} | peak={peak_o:.2f} | area={area_o:.4f} | smooth={sm_o}")

    # Exportar Test usando los pesos medios de los 5 folds
    rles = []
    for i in range(n_test):
        acc = mean_w[0] * models_test[0][i]
        for m_idx in range(1, len(models_test)):
            acc = acc + mean_w[m_idx] * models_test[m_idx][i]
        mask = postprocess_clean(acc, thr_o, peak_o, area_o, sm_o)
        rles.append(base.mask_to_rle(mask) if mask.any() else "")

    out = sample.iloc[:, :2].copy()
    out[out.columns[1]] = rles
    fname = f"submission_p16_{name}.csv"
    out.to_csv(ROOT / fname, index=False)
    print(f"[OK] {fname} -> Con lesión: {sum(r != '' for r in rles)}/{n_test} | Vacías: {sum(r == '' for r in rles)}/{n_test}")


def main():
    t0 = time.time()
    base.prepare_dataset()
    df = base.load_train_dataframe()
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=base.SEED)
    splits = list(skf.split(df, df["class"]))
    sample = pd.read_csv(base.DATA_DIR / "sample_submission.csv")
    test_dir = base.DATA_DIR / "test" / "images"
    test_paths = [test_dir / (str(i) if str(i).endswith(".png") else f"{i}.png") for i in sample.iloc[:, 0]]
    gts = [base.load_merged_mask(r.stem, Path(r.mask_dir), cv2.imread(r.image_path).shape[:2])
           for r in df.itertuples(index=False)]

    # A) Todos los 5 modelos con pesos individuales óptimos
    all_5 = [
        ("unet", "v1"),
        ("unet", "v3_clahe"),
        ("unet", "effb4_ema"),
        ("yolo", "v2"),
        ("yolo", "v2_large"),
    ]
    run_experiment("all5_simplex", all_5, df, splits, gts, sample, test_paths)

    # B) El núcleo ganador de p12 (0.81245) + effb4_ema (quitando v2_large si diluía)
    core_4 = [
        ("unet", "v1"),
        ("unet", "v3_clahe"),
        ("unet", "effb4_ema"),
        ("yolo", "v2"),
    ]
    run_experiment("core4_simplex", core_4, df, splits, gts, sample, test_paths)

    print(f"\nTiempo total: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()