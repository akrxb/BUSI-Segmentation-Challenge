#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
p15_smart_fusion.py — Diagnóstico radiómico/morfológico de errores OOF + Fusión Adaptativa
sobre los cachés ya generados (cache_p11/, cache_p12/, cache_p14/) en ~20 segundos.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import p10_ensemble_5fold as base

ROOT = base.BASE_DIR
CACHE_DIRS = [ROOT / "cache_p14", ROOT / "cache_p12", ROOT / "cache_p11"]
N_FOLDS = base.N_FOLDS


def load_cached_npz(kind: str, tag: str, n_train: int, n_test: int):
    for folder in CACHE_DIRS:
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


def extract_rich_features(pu_u8: np.ndarray, py_u8: np.ndarray, img_path: str) -> np.ndarray:
    """
    Extrae 18 características de cada par (mapa U-Net++, mapa YOLOv8, imagen ecográfica):
      - Confianzas máximas y top-100 de cada familia
      - Acuerdo espacial entre U-Net++ y YOLOv8 (Dice suave y duro, diferencia de áreas)
      - Morfología de la componente principal (solidez, compacidad)
      - Contraste ecográfico interno vs anillo circundante (sombra acústica / hipoecogenicidad)
    """
    pu = pu_u8.astype(np.float32) / 255.0
    py = py_u8.astype(np.float32) / 255.0
    h, w = pu.shape
    total_px = float(h * w)

    # 1. Estadísticos de activación
    max_u, max_y = float(pu.max()), float(py.max())
    u_sort = np.sort(pu.ravel())
    y_sort = np.sort(py.ravel())
    top100_u = float(u_sort[-100:].mean())
    top100_y = float(y_sort[-100:].mean())

    area_u30 = float((pu >= 0.30).sum()) / total_px
    area_u50 = float((pu >= 0.50).sum()) / total_px
    area_y25 = float((py >= 0.25).sum()) / total_px
    area_y50 = float((py >= 0.50).sum()) / total_px

    # 2. Acuerdo entre arquitecturas (clave para detectar alucinaciones)
    inter_soft = float(np.minimum(pu, py).sum())
    union_soft = float(pu.sum() + py.sum()) + 1e-6
    soft_dice_uy = (2.0 * inter_soft) / union_soft

    bu = (pu >= 0.35).astype(np.uint8)
    by = (py >= 0.30).astype(np.uint8)
    inter_hard = float((bu & by).sum())
    denom_hard = float(bu.sum() + by.sum())
    hard_dice_uy = (2.0 * inter_hard / denom_hard) if denom_hard > 0 else 1.0
    area_diff = abs(area_u30 - area_y25)

    # 3. Morfología (Solidez y Compacidad NB4-01) sobre mezcla 0.5/0.5
    blend = 0.5 * pu + 0.5 * py
    b_mask = (blend >= 0.35).astype(np.uint8)
    solidity, compactness, n_comps = 0.0, 0.0, 0.0
    if b_mask.any():
        n_c, lab, stats, _ = cv2.connectedComponentsWithStats(b_mask, connectivity=8)
        n_comps = float(n_c - 1)
        if n_c > 1:
            largest_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            comp = (lab == largest_lbl).astype(np.uint8)
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cnt = max(contours, key=cv2.contourArea)
                area = float(cv2.contourArea(cnt))
                perim = float(cv2.arcLength(cnt, True))
                hull = cv2.convexHull(cnt)
                hull_area = float(cv2.contourArea(hull))
                solidity = (area / hull_area) if hull_area > 0 else 0.0
                compactness = (perim ** 2 / area) if area > 0 else 0.0

    # 4. Radiómica básica sobre ecografía (contraste lesión vs anillo periférico)
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        contrast_ratio, std_inside = 1.0, 0.0
    else:
        gray_f = gray.astype(np.float32) / 255.0
        if b_mask.any():
            dil = cv2.dilate(b_mask, np.ones((21, 21), np.uint8), iterations=1)
            ring = (dil > 0) & (b_mask == 0)
            mean_in = float(gray_f[b_mask > 0].mean())
            std_inside = float(gray_f[b_mask > 0].std())
            mean_ring = float(gray_f[ring].mean()) if ring.any() else float(gray_f.mean())
            contrast_ratio = mean_in / (mean_ring + 1e-4)
        else:
            contrast_ratio, std_inside = 1.0, float(gray_f.std())

    return np.array([
        max_u, max_y, top100_u, top100_y,
        np.log1p(area_u30 * 1e4), np.log1p(area_u50 * 1e4),
        np.log1p(area_y25 * 1e4), np.log1p(area_y50 * 1e4),
        soft_dice_uy, hard_dice_uy, area_diff,
        solidity, np.log1p(compactness), n_comps,
        contrast_ratio, std_inside,
        max_u * max_y, abs(max_u - max_y)
    ], dtype=np.float32)


def fuse_anchored_adaptive(pu_u8: np.ndarray, py_u8: np.ndarray, w_u: float, thr: float,
                           anchor_thr: float, min_area_ratio: float) -> np.ndarray:
    """
    Fusión híbrida:
      - Si anchor_thr > 0, usa YOLO dilatado como ROI espacial para evitar FP de U-Net++ en sombras.
      - Si YOLO no activa pero U-Net++ tiene altísima confianza (>0.75), rescata la lesión.
    """
    pu = pu_u8.astype(np.float32) / 255.0
    py = py_u8.astype(np.float32) / 255.0
    blend = w_u * pu + (1.0 - w_u) * py

    if anchor_thr > 0.0:
        anchor = (py >= anchor_thr).astype(np.uint8)
        if anchor.any():
            k_size = max(15, int(min(py.shape) * 0.06) | 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
            roi = cv2.dilate(anchor, kernel, iterations=1).astype(np.float32)
            # Permite salir del ROI si U-Net tiene confianza muy alta (>0.70)
            prob = np.where((roi > 0) | (pu >= 0.70), blend, blend * 0.35)
        else:
            # Rescate si U-Net++ está muy seguro aunque YOLO no disparase
            prob = blend if pu.max() >= 0.75 else np.zeros_like(blend)
    else:
        prob = blend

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
    return out


def main():
    t0 = time.time()
    base.prepare_dataset()
    df = base.load_train_dataframe()
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=base.SEED)
    splits = list(skf.split(df, df["class"]))
    sample = pd.read_csv(base.DATA_DIR / "sample_submission.csv")
    test_dir = base.DATA_DIR / "test" / "images"
    test_paths = [test_dir / (str(i) if str(i).endswith(".png") else f"{i}.png") for i in sample.iloc[:, 0]]

    n_train, n_test = len(df), len(test_paths)
    gts = [base.load_merged_mask(r.stem, Path(r.mask_dir), cv2.imread(r.image_path).shape[:2])
           for r in df.itertuples(index=False)]
    classes = df["class"].to_numpy()
    y_bin = np.array([1 if g.any() else 0 for g in gts], dtype=np.int32)

    # Cargar tus modelos cacheados (incluye la base 0.81245 + effb4_ema)
    u_tags = ["v1", "v3_clahe", "effb4_ema"]
    y_tags = ["v2", "v2_large"]
    U_oof = combine_family([load_cached_npz("unet", t, n_train, n_test)[0] for t in u_tags])
    U_test = combine_family([load_cached_npz("unet", t, n_train, n_test)[1] for t in u_tags])
    Y_oof = combine_family([load_cached_npz("yolo", t, n_train, n_test)[0] for t in y_tags])
    Y_test = combine_family([load_cached_npz("yolo", t, n_train, n_test)[1] for t in y_tags])

    print("Extrayendo 18 características morfológicas, radiómicas y de acuerdo U-Net/YOLO...")
    X_oof = np.stack([extract_rich_features(U_oof[i], Y_oof[i], df.iloc[i]["image_path"]) for i in range(n_train)])
    X_test = np.stack([extract_rich_features(U_test[i], Y_test[i], test_paths[i]) for i in range(n_test)])

    # Diagnóstico rápido de características en OOF
    base_masks = [fuse_anchored_adaptive(U_oof[i], Y_oof[i], 0.55, 0.35, 0.15, 0.0005) for i in range(n_train)]
    dices_ref = np.array([base.hard_dice_single(p, g) for p, g in zip(base_masks, gts)])
    fn_idx = np.where((y_bin == 1) & np.array([not p.any() for p in base_masks]))[0]
    fp_idx = np.where((y_bin == 0) & np.array([p.any() for p in base_masks]))[0]
    ok_idx = np.where((y_bin == 1) & (dices_ref >= 0.75))[0]

    print(f"\n[DIAGNÓSTICO DE CARACTERÍSTICAS OOF] Dice ref={dices_ref.mean():.4f} | FN={len(fn_idx)} | FP={len(fp_idx)}")
    print(f"  Aciertos claros (Dice>=0.75, n={len(ok_idx)}): max_u={X_oof[ok_idx,0].mean():.2f}, max_y={X_oof[ok_idx,1].mean():.2f}, acuerdo_UY={X_oof[ok_idx,9].mean():.2f}, contraste={X_oof[ok_idx,14].mean():.2f}")
    if len(fn_idx):
        print(f"  Falsos Negativos (n={len(fn_idx)}):           max_u={X_oof[fn_idx,0].mean():.2f}, max_y={X_oof[fn_idx,1].mean():.2f}, acuerdo_UY={X_oof[fn_idx,9].mean():.2f}, contraste={X_oof[fn_idx,14].mean():.2f}")
    if len(fp_idx):
        print(f"  Falsos Positivos (n={len(fp_idx)}):           max_u={X_oof[fp_idx,0].mean():.2f}, max_y={X_oof[fp_idx,1].mean():.2f}, acuerdo_UY={X_oof[fp_idx,9].mean():.2f}, contraste={X_oof[fp_idx,14].mean():.2f}")

    # Meta-clasificador de presencia regularizado (mezcla Logistic + ExtraTrees poco profundo)
    p_gate_oof = np.zeros(n_train, dtype=np.float32)
    p_gate_test = np.zeros(n_test, dtype=np.float32)
    for tr, va in splits:
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=1000, random_state=base.SEED))
        et = ExtraTreesClassifier(n_estimators=300, max_depth=4, min_samples_leaf=8, random_state=base.SEED)
        lr.fit(X_oof[tr], y_bin[tr])
        et.fit(X_oof[tr], y_bin[tr])
        p_gate_oof[va] = 0.5 * lr.predict_proba(X_oof[va])[:, 1] + 0.5 * et.predict_proba(X_oof[va])[:, 1]
        p_gate_test += (0.5 * lr.predict_proba(X_test)[:, 1] + 0.5 * et.predict_proba(X_test)[:, 1]) / float(N_FOLDS)

    # Grid compacto y limpio (recuperando el anclaje ganador de p12 + pesos equilibrados)
    combos = [(w, t, anc, a)
              for w in (0.35, 0.45, 0.55, 0.65)
              for t in (0.30, 0.35, 0.40)
              for anc in (0.0, 0.15)
              for a in (0.0004, 0.0008)]
    gate_grid = [0.0, 0.12, 0.18, 0.24, 0.30]

    D_raw = np.zeros((len(combos), n_train), dtype=np.float32)
    for i in range(n_train):
        for c, (w, t, anc, a) in enumerate(combos):
            D_raw[c, i] = base.hard_dice_single(
                fuse_anchored_adaptive(U_oof[i], Y_oof[i], w, t, anc, a), gts[i]
            )

    nested_preds = [None] * n_train
    for tr, va in splits:
        best_s, best_cg = -1.0, (0, 0.0)
        for g in gate_grid:
            pass_g = (p_gate_oof[tr] >= g)[None, :]
            scores = np.where(pass_g, D_raw[:, tr], (1.0 - y_bin[tr])[None, :]).mean(axis=1)
            c_idx = int(scores.argmax())
            if float(scores[c_idx]) > best_s:
                best_s, best_cg = float(scores[c_idx]), (c_idx, g)
        w, t, anc, a = combos[best_cg[0]]
        g = best_cg[1]
        for i in va:
            nested_preds[i] = (np.zeros_like(gts[i]) if p_gate_oof[i] < g
                               else fuse_anchored_adaptive(U_oof[i], Y_oof[i], w, t, anc, a))

    dices = np.array([base.hard_dice_single(p, g) for p, g in zip(nested_preds, gts)])
    empty = np.array([not p.any() for p in nested_preds])
    lesion = y_bin == 1
    print(f"\n[GANADOR ANIDADO p15] Dice OOF = {dices.mean():.4f} | FN = {int((empty & lesion).sum())}/{lesion.sum()} | FP = {int((~empty & ~lesion).sum())}/{(~lesion).sum()}")
    for cls_name in ("benign", "malignant", "normal"):
        sel = (classes == cls_name)
        print(f"    {cls_name:9s} : {dices[sel].mean():.4f}")

    # Selección global y exportación
    best_s_all, best_cg_all = -1.0, (0, 0.0)
    for g in gate_grid:
        pass_g = (p_gate_oof >= g)[None, :]
        scores = np.where(pass_g, D_raw, (1.0 - y_bin)[None, :]).mean(axis=1)
        c_idx = int(scores.argmax())
        if float(scores[c_idx]) > best_s_all:
            best_s_all, best_cg_all = float(scores[c_idx]), (c_idx, g)

    w_o, t_o, anc_o, a_o = combos[best_cg_all[0]]
    g_o = best_cg_all[1]
    print(f">>> ÓPTIMO p15: w_unet={w_o:.2f} | thr={t_o:.2f} | anchor_yolo={anc_o:.2f} | area={a_o:.4f} | gate={g_o:.2f}")

    rles = []
    for i in range(n_test):
        if p_gate_test[i] < g_o:
            rles.append("")
        else:
            mask = fuse_anchored_adaptive(U_test[i], Y_test[i], w_o, t_o, anc_o, a_o)
            rles.append(base.mask_to_rle(mask) if mask.any() else "")

    out = sample.iloc[:, :2].copy()
    out[out.columns[1]] = rles
    out_csv = ROOT / "submission_p15_smart_fusion.csv"
    out.to_csv(out_csv, index=False)
    print(f"[OK] {out_csv.name} -> Con lesión: {sum(r != '' for r in rles)}/{n_test} | Vacías: {sum(r == '' for r in rles)}/{n_test} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()