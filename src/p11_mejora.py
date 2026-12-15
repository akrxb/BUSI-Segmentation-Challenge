#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
p11: mejora de FN/FP sobre p10_ensemble_5fold.py (dejar en la MISMA carpeta).

  python p11_mejora.py eval                               # modelos actuales, sin reentrenar
  python p11_mejora.py yolo                               # YOLO a 640
  python p11_mejora.py unet --folds 0 1                   # prueba sin CLAHE
  python p11_mejora.py unet --clahe --folds 0 1           # prueba con CLAHE
  python p11_mejora.py unet --clahe                       # los 5 folds (reutiliza los ya hechos)
  python p11_mejora.py eval --unet v1 v2_clahe --yolo v2  # combinar y generar submission
"""
import argparse
import os
import random
import shutil

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import p10_ensemble_5fold as base   # importa torch, smp y ultralytics
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

ROOT = base.BASE_DIR
CKPT = ROOT / "checkpoints_p11"
CACHE = ROOT / "cache_p11"
SIZE = 384
FOLDS = range(base.N_FOLDS)
YOLO_SIZE = {"v1": 384, "v2": 640}

W_GRID = [0.40, 0.50, 0.60, 0.65, 0.75, 0.85, 1.00]
T_GRID = [round(x, 2) for x in np.arange(0.15, 0.61, 0.05)]
AREA_GRID = [0.0, 0.0004, 0.0015]
GATE_GRID = np.arange(0.05, 0.951, 0.025)


# ---------------------------------------------------------------- datos
def read_rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def load_data():
    base.prepare_dataset()
    df = base.load_train_dataframe()
    skf = StratifiedKFold(n_splits=base.N_FOLDS, shuffle=True, random_state=base.SEED)
    splits = list(skf.split(df, df["class"]))   # mismos folds que p10
    sample = pd.read_csv(base.DATA_DIR / "sample_submission.csv")
    test_dir = base.DATA_DIR / "test" / "images"
    test = [test_dir / (str(i) if str(i).endswith(".png") else f"{i}.png") for i in sample.iloc[:, 0]]
    return df, splits, sample, test


def apply_clahe(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def pad_square(a):
    h, w = a.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    out = np.zeros((side, side) + a.shape[2:], dtype=a.dtype)
    out[top:top + h, left:left + w] = a
    return out, top, left


def prep_v2(rgb, clahe):
    img = base.enhance_ultrasound_clean(rgb)
    if clahe:
        img = apply_clahe(img)
    sq, _, _ = pad_square(img)
    return cv2.resize(sq, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def to_tensor(img):
    x = (img.astype(np.float32) / 255.0 - base.IMAGENET_MEAN) / base.IMAGENET_STD
    return torch.from_numpy(x.astype(np.float32)).permute(2, 0, 1).contiguous()


# ---------------------------------------------------------------- U-Net++ v2
def build_unet_v2(device, pretrained=True):
    model = base.smp.UnetPlusPlus(
        encoder_name="efficientnet-b3", encoder_weights="imagenet" if pretrained else None,
        in_channels=3, classes=1, decoder_attention_type="scse",
        aux_params={"classes": 1, "pooling": "avg", "dropout": 0.3})
    return model.to(device)


class DatasetV2(Dataset):
    def __init__(self, df, clahe, augment):
        self.augment, self.items, self.area = augment, [], []
        for row in df.itertuples(index=False):
            rgb = read_rgb(row.image_path)
            mask = base.load_merged_mask(row.stem, base.Path(row.mask_dir), rgb.shape[:2])
            self.area.append(float(mask.mean()))
            m = cv2.resize(pad_square(mask)[0], (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
            self.items.append((prep_v2(rgb, clahe), m))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, mask = self.items[i]
        if self.augment:
            img, mask = base.augment_ultrasound_pair(img, mask)
            if random.random() < 0.4:   # variación de tamaño (tumores pequeños/grandes)
                M = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), 0, random.uniform(0.75, 1.35))
                img = cv2.warpAffine(img, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
                mask = cv2.warpAffine(mask, M, (SIZE, SIZE), flags=cv2.INTER_NEAREST)
        return to_tensor(img), torch.from_numpy((mask > 0).astype(np.float32))[None]


def seg_loss(logits, cls_logits, t):
    bce = nn.functional.binary_cross_entropy_with_logits
    p, g = torch.sigmoid(logits).flatten(1), t.flatten(1)
    tp = (p * g).sum(1)
    fp = (p * (1 - g)).sum(1)
    fn = ((1 - p) * g).sum(1)
    tversky = (tp + 1) / (tp + 0.4 * fp + 0.6 * fn + 1)   # FN pesa más que FP
    has = (g.sum(1) > 0).float()[:, None]
    return 0.4 * bce(logits, t) + 0.6 * (1 - tversky).mean() + 0.2 * bce(cls_logits, has)


def train_unet(args, df, splits, device):
    tag = "v2_clahe" if args.clahe else "v2"
    CKPT.mkdir(exist_ok=True)
    for k in args.folds:
        path = CKPT / f"unet_{tag}_fold{k}.pth"
        if path.exists():
            print(f"[{tag} fold {k}] ya existe, Val Dice={torch.load(path, weights_only=False)['dice']:.4f}")
            continue
        base.seed_everything(base.SEED + k)
        tr_idx, va_idx = splits[k]
        tr = DatasetV2(df.iloc[tr_idx], args.clahe, augment=True)
        va = DatasetV2(df.iloc[va_idx], args.clahe, augment=False)
        areas = np.array(tr.area)
        small = (areas > 0) & (areas <= np.quantile(areas[areas > 0], 1 / 3))
        sampler = WeightedRandomSampler(np.where(small, 2.0, 1.0).tolist(), base.TRAIN_SAMPLES_PER_EPOCH)
        dl_tr = DataLoader(tr, batch_size=base.UNET_BATCH_SIZE, sampler=sampler, drop_last=True)
        dl_va = DataLoader(va, batch_size=base.UNET_BATCH_SIZE)

        model = build_unet_v2(device)
        opt = torch.optim.AdamW(model.parameters(), lr=base.UNET_LR, weight_decay=base.UNET_WEIGHT_DECAY)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=base.UNET_EPOCHS, eta_min=1e-6)
        amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        best = -1.0
        tmp = path.with_suffix(".tmp")

        for ep in range(1, base.UNET_EPOCHS + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            for step, (x, t) in enumerate(dl_tr):
                x, t = x.to(device), t.to(device)
                with torch.autocast(device_type=device.type, enabled=amp):
                    logits, cls = model(x)
                loss = seg_loss(logits.float(), cls.float(), t)
                scaler.scale(loss / base.UNET_ACCUM_STEPS).backward()
                if (step + 1) % base.UNET_ACCUM_STEPS == 0 or (step + 1) == len(dl_tr):
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
            sch.step()

            model.eval()
            total = 0.0
            with torch.no_grad():
                for x, t in dl_va:
                    logits, _ = model(x.to(device))
                    total += base.hard_dice_batch_sum(logits, t.to(device)).item()
            dice = total / len(va)
            if dice > best:
                best = dice
                torch.save({"state": model.state_dict(), "dice": dice, "epoch": ep}, tmp)
            if ep % 5 == 0 or ep == 1:
                print(f"[{tag} fold {k}] ep {ep:02d} val={dice:.4f} mejor={best:.4f}", flush=True)
        os.replace(tmp, path)
        print(f"[{tag} fold {k}] FIN. Mejor Val Dice={best:.4f}")
        del model, opt, scaler
        base.clear_gpu_memory()


# ---------------------------------------------------------------- YOLO v2
def train_yolo(args, df, splits, device):
    CKPT.mkdir(exist_ok=True)
    base.YOLO_WORK_DIR = ROOT / "yolo_p11_work"
    for k in args.folds:
        dest = CKPT / f"yolo_v2_fold{k}.pt"
        if dest.exists():
            print(f"[YOLO v2 fold {k}] ya existe")
            continue
        tr_idx, va_idx = splits[k]
        yaml = base.prepare_yolo_fold_dataset(k, df.iloc[tr_idx], df.iloc[va_idx])
        model = base.YOLO(str(ROOT / base.YOLO_MODEL_NAME))
        model.train(data=str(yaml), epochs=80, patience=20, imgsz=YOLO_SIZE["v2"],
                    batch=args.batch, device=0 if device.type == "cuda" else "cpu",
                    project=str(base.YOLO_WORK_DIR / "runs"), name=f"fold_{k}", exist_ok=True,
                    seed=base.SEED + k, workers=2, degrees=10.0, translate=0.1, scale=0.4,
                    shear=3.0, flipud=0.0, fliplr=0.5, mosaic=0.0, mixup=0.0, verbose=False)
        shutil.copy2(model.trainer.best, dest)
        del model
        base.clear_gpu_memory()


# ---------------------------------------------------------------- predicción
def ckpt_path(kind, tag, k):
    if tag == "v1":
        name = f"unetpp_effb3_384_fold{k}.pth" if kind == "unet" else f"yolov8m_seg_384_fold{k}.pt"
        return base.CHECKPOINT_DIR / name
    return CKPT / (f"unet_{tag}_fold{k}.pth" if kind == "unet" else f"yolo_{tag}_fold{k}.pt")


def load_predictor(kind, tag, k, device):
    """Devuelve f(rgb) -> (mapa uint8 a tamaño original, [puntuación, área, clasificador])."""
    path = ckpt_path(kind, tag, k)

    if kind == "yolo":
        model = base.YOLO(str(path))

        def predict(rgb):
            h, w = rgb.shape[:2]
            bgr = cv2.cvtColor(base.enhance_ultrasound_clean(rgb), cv2.COLOR_RGB2BGR)
            total = np.zeros((h, w), np.float32)
            for flip in (False, True):
                src = np.ascontiguousarray(bgr[:, ::-1]) if flip else bgr
                res = model.predict(source=src, imgsz=YOLO_SIZE[tag], conf=0.05, iou=0.5,
                                    retina_masks=True, verbose=False)[0]
                prob = np.zeros((h, w), np.float32)
                if res.masks is not None:
                    for m, c in zip(res.masks.data.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                        if m.shape != (h, w):
                            m = cv2.resize(m, (w, h))
                        prob = np.maximum(prob, m * float(c))
                total += prob[:, ::-1] if flip else prob
            total /= 2
            return (total * 255).astype(np.uint8), np.array([total.max(), (total > 0.25).mean(), np.nan])
        return predict

    ck = torch.load(path, map_location="cpu", weights_only=False)
    v2 = tag != "v1"
    model = build_unet_v2(device, pretrained=False) if v2 else base.build_unetpp_model(device)
    model.load_state_dict(ck["state"] if v2 else ck["model_state_dict"])
    model.eval()

    @torch.no_grad()
    def predict(rgb):
        h, w = rgb.shape[:2]
        if v2:
            x = to_tensor(prep_v2(rgb, tag.endswith("clahe")))[None].to(device)
        else:
            x = base.preprocess_image_tensor(rgb, SIZE)[None].to(device)
        out = model(torch.cat([x, torch.flip(x, dims=[-1])]))
        logits, cls = out if v2 else (out, None)
        p = torch.sigmoid(logits.float())
        p = ((p[0] + torch.flip(p[1], dims=[-1])) / 2)[0].cpu().numpy()
        score = float(np.sort(p.ravel())[-100:].mean())
        if v2:   # deshacer el relleno a cuadrado
            side = max(h, w)
            top, left = (side - h) // 2, (side - w) // 2
            full = cv2.resize(p, (side, side))[top:top + h, left:left + w]
            c = float(torch.sigmoid(cls.float()).mean())
        else:
            full, c = cv2.resize(p, (w, h)), np.nan
        return (full * 255).astype(np.uint8), np.array([score, (full > 0.5).mean(), c])
    return predict


def get_preds(kind, tag, df, splits, test, device):
    paths = [ckpt_path(kind, tag, k) for k in FOLDS]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"Faltan checkpoints de {kind} {tag}: {missing}")
    CACHE.mkdir(exist_ok=True)
    cache = CACHE / f"{kind}_{tag}.npz"
    if cache.exists() and cache.stat().st_mtime > max(p.stat().st_mtime for p in paths):
        z = np.load(cache)
        return ([z[f"o{i}"] for i in range(len(df))], z["of"],
                [z[f"t{i}"] for i in range(len(test))], z["tf"])

    oof, of = [None] * len(df), np.zeros((len(df), 3))
    acc, tf = [None] * len(test), np.zeros((len(test), 3))
    for k in FOLDS:
        print(f"  prediciendo {kind} {tag} fold {k}...", flush=True)
        predict = load_predictor(kind, tag, k, device)
        for i in splits[k][1]:
            oof[i], of[i] = predict(read_rgb(df.iloc[i]["image_path"]))
        for i, path in enumerate(test):
            m, f = predict(read_rgb(path))
            acc[i] = m.astype(np.float32) if acc[i] is None else acc[i] + m
            tf[i] += f / base.N_FOLDS   # media de puntuaciones: igual escala que OOF
        del predict
        base.clear_gpu_memory()
    tm = [(a / base.N_FOLDS).astype(np.uint8) for a in acc]
    np.savez_compressed(cache, of=of, tf=tf, **{f"o{i}": m for i, m in enumerate(oof)},
                        **{f"t{i}": m for i, m in enumerate(tm)})
    return oof, of, tm, tf


def combine(preds):
    """Media de varios modelos del mismo tipo."""
    mean = lambda maps: (sum(m.astype(np.float32) for m in maps) / len(maps)).astype(np.uint8)
    oof = [mean(ms) for ms in zip(*[p[0] for p in preds])]
    test = [mean(ms) for ms in zip(*[p[2] for p in preds])]
    return (oof, np.stack([p[1] for p in preds], 1), test, np.stack([p[3] for p in preds], 1))


# ---------------------------------------------------------------- decisión
def make_mask(pu, py, w, t, area):
    """Contorno de una imagen que el filtro ya ha marcado como 'con lesión'."""
    m = (w * pu.astype(np.float32) + (1 - w) * py.astype(np.float32)) / 255.0
    binary = (m > t).astype(np.uint8)
    if not binary.any():   # rescate: tumor tenue o que solo ve un modelo
        if m.max() < 0.05:
            return binary
        binary = (m > 0.5 * m.max()).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.where(areas >= max(20, area * m.size))[0] + 1
    if len(keep) == 0:
        keep = [int(areas.argmax()) + 1]
    out = np.isin(lab, keep).astype(np.uint8)
    contours, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
    return out


def features(uf, yf):
    """uf, yf: [N, n_modelos, 3] -> variables del clasificador 'hay lesión'."""
    cols = [uf[:, :, 0].mean(1), np.log(uf[:, :, 1].mean(1) + 1e-4),
            yf[:, :, 0].mean(1), np.log(yf[:, :, 1].mean(1) + 1e-4)]
    has_cls = ~np.isnan(uf[0, :, 2])
    if has_cls.any():
        cols.append(uf[:, has_cls, 2].mean(1))
    return np.stack(cols, 1)


def report(name, preds, gts):
    dice = np.array([base.hard_dice_single(p, g) for p, g in zip(preds, gts)])
    gt_area = np.array([g.mean() for g in gts])
    empty = np.array([not p.any() for p in preds])
    lesion = gt_area > 0
    print(f"\n[{name}] Dice OOF={dice.mean():.4f} | FN={int((empty & lesion).sum())}/{lesion.sum()} "
          f"| FP={int((~empty & ~lesion).sum())}/{(~lesion).sum()}")
    q1, q2 = np.quantile(gt_area[lesion], [1 / 3, 2 / 3])
    for label, sel in [("pequeños", lesion & (gt_area <= q1)),
                       ("medianos", (gt_area > q1) & (gt_area <= q2)),
                       ("grandes", gt_area > q2)]:
        print(f"    {label:9s} n={sel.sum():3d} Dice={dice[sel].mean():.4f} FN={int(empty[sel].sum())} "
              f"mal localizados (Dice<0.3)={int((dice[sel] < 0.3).sum())}")


def evaluate(args, df, splits, sample, test, device):
    U = combine([get_preds("unet", t, df, splits, test, device) for t in args.unet])
    Y = combine([get_preds("yolo", t, df, splits, test, device) for t in args.yolo])
    gts = []
    for row in df.itertuples(index=False):
        shape = cv2.imread(row.image_path).shape[:2]
        gts.append(base.load_merged_mask(row.stem, base.Path(row.mask_dir), shape))
    N = len(df)
    y = np.array([g.any() for g in gts])

    # Referencia: regla actual de p10
    ref = [base.apply_gated_hysteresis_mask((0.65 * u.astype(np.float32) + 0.35 * v) / 255.0, 0.55, 0.35)
           for u, v in zip(U[0], Y[0])]
    report("Regla actual p10", ref, gts)

    # 1) ¿Hay lesión?
    X, Xt = features(U[1], Y[1]), features(U[3], Y[3])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    p_lesion = np.zeros(N)
    for tr, va in splits:
        p_lesion[va] = clf.fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]

    # 2) ¿Qué contorno?
    combos = [(w, t, a) for w in W_GRID for t in T_GRID for a in AREA_GRID]
    print(f"\nBuscando entre {len(combos)} contornos x {len(GATE_GRID)} filtros (varios minutos)...")
    D = np.zeros((len(combos), N), np.float32)
    for i in range(N):
        for c, (w, t, a) in enumerate(combos):
            D[c, i] = base.hard_dice_single(make_mask(U[0][i], Y[0][i], w, t, a), gts[i])
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{N}", flush=True)
    keep = p_lesion[None, :] >= GATE_GRID[:, None]        # [filtros, imágenes]
    empty_score = (~y).astype(np.float32)

    def best_on(idx):
        scores = np.stack([np.where(k[idx], D[:, idx], empty_score[idx]).mean(1) for k in keep])
        g, c = np.unravel_index(scores.argmax(), scores.shape)
        return float(GATE_GRID[g]), int(c)

    nested = [None] * N      # parámetros elegidos sin mirar el fold evaluado
    for tr, va in splits:
        thr, c = best_on(tr)
        for i in va:
            nested[i] = (make_mask(U[0][i], Y[0][i], *combos[c]) if p_lesion[i] >= thr
                         else np.zeros_like(gts[i]))
    report("NUEVA (estimación honesta)", nested, gts)

    thr, c = best_on(np.arange(N))
    w, t, a = combos[c]
    print(f"\nParámetros finales: filtro={thr:.3f} w_unet={w} t={t} area_min={a}")
    pt = clf.fit(X, y).predict_proba(Xt)[:, 1]
    rles = [base.mask_to_rle(make_mask(U[2][i], Y[2][i], w, t, a)) if pt[i] >= thr else ""
            for i in range(len(test))]
    out = sample.iloc[:, :2].copy()
    out[out.columns[1]] = rles
    name = ROOT / f"submission_p11_{'-'.join(args.unet)}_yolo-{'-'.join(args.yolo)}.csv"
    out.to_csv(name, index=False)
    print(f"[OK] {name.name}: {sum(r == '' for r in rles)}/{len(rles)} vacías")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["eval", "yolo", "unet"])
    ap.add_argument("--clahe", action="store_true")
    ap.add_argument("--folds", type=int, nargs="+", default=list(FOLDS))
    ap.add_argument("--batch", type=int, default=4, help="batch de YOLO")
    ap.add_argument("--unet", nargs="+", default=["v1"], choices=["v1", "v2", "v2_clahe"])
    ap.add_argument("--yolo", nargs="+", default=["v1"], choices=["v1", "v2"])
    args = ap.parse_args()

    base.seed_everything(base.SEED)
    device = base.setup_device()
    df, splits, sample, test = load_data()
    if args.mode == "unet":
        train_unet(args, df, splits, device)
    elif args.mode == "yolo":
        train_yolo(args, df, splits, device)
    else:
        evaluate(args, df, splits, sample, test, device)


if __name__ == "__main__":
    main()