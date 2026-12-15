#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
p13_eval_postproc.py — Postprocesado quirúrgico (keep_largest + histéresis pixel_thr/peak_thr)
sobre los mapas de probabilidad ya cacheados en cache_p11/ y cache_p12/ (cero entrenamiento, ~20 seg).

Uso:
  # 1. Evaluar y exportar tanto el ensemble de 15 modelos (0.81245 base) como el de 20 modelos:
  python3 p13_eval_postproc.py

  # 2. Evaluar una combinación personalizada:
  python3 p13_eval_postproc.py --unet v1 v3_clahe --yolo v2
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import p10_ensemble_5fold as base

ROOT = base.BASE_DIR
CACHE_P11 = ROOT / "cache_p11"
CACHE_P12 = ROOT / "cache_p12"
FOLDS = list(range(base.N_FOLDS))

# Rejilla inspirada en el análisis: pesos, pixel_thr alrededor de 0.45, peak_thr alrededor de 0.60
W_GRID = [0.55, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.00]
PIXEL_THR_GRID = [0.35, 0.40, 0.42, 0.45, 0.48, 0.50, 0.52, 0.55]
PEAK_THR_GRID = [0.45, 0.50, 0.55, 0.58, 0.60, 0.62, 0.65, 0.70]
KEEP_LARGEST_GRID = [True, False]


def load_data():
    base.prepare_dataset()
    df = base.load_train_dataframe()
    skf = StratifiedKFold(n_splits=base.N_FOLDS, shuffle=True, random_state=base.SEED)
    splits = list(skf.split(df, df["class"]))
    sample = pd.read_csv(base.DATA_DIR / "sample_submission.csv")
    test_dir = base.DATA_DIR / "test" / "images"
    test_paths = [test_dir / (str(i) if str(i).endswith(".png") else f"{i}.png") for i in sample.iloc[:, 0]]
    return df, splits, sample, test_paths


def load_cached_npz(kind: str, tag: str, n_train: int, n_test: int):
    for folder in (CACHE_P11, CACHE_P12):
        path = folder / f"{kind}_{tag}.npz"
        if path.exists():
            z = np.load(path)
            oof = [z[f"o{i}"] for i in range(n_train)]
            test = [z[f"t{i}"] for i in range(n_test)]
            return oof, test
    raise SystemExit(f"No se encontró caché para {kind}_{tag}.npz en cache_p11/ ni cache_p12/")


def combine_family(maps_list: list) -> list:
    n = len(maps_list[0])
    k = float(len(maps_list))
    return [(sum(m[i].astype(np.float32) for m in maps_list) / k).astype(np.uint8) for i in range(n)]


def postprocess_hysteresis_largest(prob: np.ndarray, pixel_thr: float, peak_thr: float, keep_largest: bool) -> np.ndarray:
    """
    Postprocesado de histéresis + componente conexa principal:
      1. Si el pico máximo de probabilidad en la imagen no supera peak_thr -> máscara vacía (normal).
      2. Binariza en pixel_thr y conserva solo las componentes conexas que contengan al menos un píxel >= peak_thr.
      3. Si keep_largest=True, conserva exclusivamente la lesión principal más grande.
      4. Rellena cavidades internas de la lesión.
    """
    if prob.max() < peak_thr:
        return np.zeros_like(prob, dtype=np.uint8)

    binary = (prob >= pixel_thr).astype(np.uint8)
    if not binary.any():
        return binary

    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return np.zeros_like(prob, dtype=np.uint8)

    # Filtrar componentes que alcanzan peak_thr
    valid_labels = []
    valid_areas = []
    for lbl in range(1, n):
        comp_mask = (lab == lbl)
        if prob[comp_mask].max() >= peak_thr:
            valid_labels.append(lbl)
            valid_areas.append(stats[lbl, cv2.CC_STAT_AREA])

    if not valid_labels:
        return np.zeros_like(prob, dtype=np.uint8)

    if keep_largest:
        best_idx = int(np.argmax(valid_areas))
        out = (lab == valid_labels[best_idx]).astype(np.uint8)
    else:
        out = np.isin(lab, valid_labels).astype(np.uint8)

    contours, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
    return out


def report_by_class_and_size(title: str, preds: list, gts: list, classes: np.ndarray) -> float:
    dice = np.array([base.hard_dice_single(p, g) for p, g in zip(preds, gts)])
    gt_area = np.array([g.mean() for g in gts])
    empty = np.array([not p.any() for p in preds])
    lesion = gt_area > 0

    print(f"\n[{title}] Dice OOF = {dice.mean():.4f} | FN = {int((empty & lesion).sum())}/{lesion.sum()} | FP = {int((~empty & ~lesion).sum())}/{(~lesion).sum()}")
    print("  Desglose por clase (comparable con compañero):")
    for cls_name in ("benign", "malignant", "normal"):
        sel = (classes == cls_name)
        print(f"    {cls_name:9s} : {dice[sel].mean():.4f}  ({sel.sum()} imágenes)")

    q1, q2 = np.quantile(gt_area[lesion], [1 / 3, 2 / 3])
    print("  Desglose por tamaño de tumor:")
    for label, sel in [("pequeños", lesion & (gt_area <= q1)),
                       ("medianos", (gt_area > q1) & (gt_area <= q2)),
                       ("grandes", gt_area > q2)]:
        print(f"    {label:9s} : {dice[sel].mean():.4f}  (n={sel.sum()}, FN={int(empty[sel].sum())})")
    return float(dice.mean())


def run_eval(unet_tags: list, yolo_tags: list, df: pd.DataFrame, splits: list, sample: pd.DataFrame, test_paths: list):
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

    # 1. Prueba directa con los parámetros exactos del compañero (pixel=0.45, peak=0.60, keep_largest=True)
    fixed_preds = [
        postprocess_hysteresis_largest((0.70 * u.astype(np.float32) + 0.30 * y.astype(np.float32)) / 255.0,
                                       pixel_thr=0.45, peak_thr=0.60, keep_largest=True)
        for u, y in zip(U_oof, Y_oof)
    ]
    report_by_class_and_size(f"Fijo estilo compañero (w=0.70, pix=0.45, peak=0.60, largest=True) [{ '+'.join(unet_tags) } | { '+'.join(yolo_tags) }]",
                             fixed_preds, gts, classes)

    # 2. Búsqueda rápida por Nested CV sobre (w, pixel_thr, peak_thr, keep_largest)
    combos = [(w, pix, peak, kl)
              for w in W_GRID
              for pix in PIXEL_THR_GRID
              for peak in PEAK_THR_GRID if peak >= pix
              for kl in KEEP_LARGEST_GRID]

    print(f"\nOptimizando {len(combos)} combinaciones de histéresis + keep_largest en 546 imgs OOF...")
    D = np.zeros((len(combos), n_train), dtype=np.float32)
    for i in range(n_train):
        pu = U_oof[i].astype(np.float32) / 255.0
        py = Y_oof[i].astype(np.float32) / 255.0
        gt = gts[i]
        # Precalcular mezclas por peso w
        blends = {w: w * pu + (1.0 - w) * py for w in W_GRID}
        for c, (w, pix, peak, kl) in enumerate(combos):
            mask = postprocess_hysteresis_largest(blends[w], pix, peak, kl)
            D[c, i] = base.hard_dice_single(mask, gt)

    nested_preds = [None] * n_train
    for tr, va in splits:
        best_c = int(D[:, tr].mean(1).argmax())
        w, pix, peak, kl = combos[best_c]
        for i in va:
            prob = (w * U_oof[i].astype(np.float32) + (1.0 - w) * Y_oof[i].astype(np.float32)) / 255.0
            nested_preds[i] = postprocess_hysteresis_largest(prob, pix, peak, kl)

    report_by_class_and_size("GANADOR ANIDADO p13 (Nested CV)", nested_preds, gts, classes)

    best_c_all = int(D.mean(1).argmax())
    w, pix, peak, kl = combos[best_c_all]
    print(f"\n>>> PARÁMETROS ÓPTIMOS p13: w_unet={w:.2f} | pixel_thr={pix:.2f} | peak_thr={peak:.2f} | keep_largest={kl}")

    # Exportar Test
    rles = []
    for i in range(n_test):
        prob = (w * U_test[i].astype(np.float32) + (1.0 - w) * Y_test[i].astype(np.float32)) / 255.0
        mask = postprocess_hysteresis_largest(prob, pix, peak, kl)
        rles.append(base.mask_to_rle(mask) if mask.any() else "")

    out = sample.iloc[:, :2].copy()
    out[out.columns[1]] = rles
    tag_str = f"unet-{'-'.join(unet_tags)}_yolo-{'-'.join(yolo_tags)}"
    out_csv = ROOT / f"submission_p13_postproc_{tag_str}.csv"
    out.to_csv(out_csv, index=False)
    print(f"[OK] {out_csv.name} generado -> Con lesión: {sum(r != '' for r in rles)}/{n_test} | Vacías: {sum(r == '' for r in rles)}/{n_test}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet", nargs="+", default=None, choices=["v1", "v3_clahe"])
    ap.add_argument("--yolo", nargs="+", default=None, choices=["v2", "v2_large"])
    args = ap.parse_args()

    t0 = time.time()
    df, splits, sample, test_paths = load_data()

    if args.unet and args.yolo:
        run_eval(args.unet, args.yolo, df, splits, sample, test_paths)
    else:
        # Evalúa ambas combinaciones cacheadas: la de 15 modelos (0.81245 base) y la de 20 modelos
        run_eval(["v1", "v3_clahe"], ["v2"], df, splits, sample, test_paths)
        run_eval(["v1", "v3_clahe"], ["v2", "v2_large"], df, splits, sample, test_paths)

    print(f"Tiempo total: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
