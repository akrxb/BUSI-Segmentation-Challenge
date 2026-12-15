#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UPCT Medical Image Segmentation Challenge 2026-27
Pipeline Optimizado (5-Fold CV + Ensemble Heterogéneo U-Net++ & YOLOv8m-seg + Gate Anti-FP)

Características principales:
1. Descompresión automática de upct-medical-image-segmentation-challenge-2026-27.zip en el directorio actual.
2. Fusión automática de múltiples máscaras si existen (_mask.png, _mask_1.png, _mask_2.png).
3. Preprocesamiento limpio (Denoising Bilateral suave sin CLAHE agresivo para evitar alucinaciones en clase normal).
4. Data Augmentation anatómicamente válido para ecografía mamaria (flip horizontal, afín suave, elástica leve, TGC/gamma, speckle).
5. Modelo 1: 5-Fold Stratified U-Net++ (EfficientNet-B3 + scSE) a resolución 384x384 con AMP + Gradient Accumulation (4 GB VRAM).
6. Modelo 2: 5-Fold Stratified YOLOv8m-seg a resolución 384x384 entrenado directamente sobre máscaras poligonales extraídas de BUSI.
7. Optimización Out-Of-Fold (OOF) sobre el 100% de las 546 imágenes de entrenamiento:
   - Peso óptimo de fusión (w_unet * P_unet + (1 - w_unet) * P_yolo)
   - Filtro Gate de doble umbral (T_high para confirmar lesión, T_low para expandir contorno) + filtrado de área mínima.
8. Inferencia Test (234 imágenes) con Ensemble 10 modelos (5 U-Net++ con TTA + 5 YOLOv8m-seg con TTA) -> RLE exacto.
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import gc
import random
import shutil
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from ultralytics import YOLO


# ==============================================================================
# CONFIGURACIÓN GLOBAL (CALIBRADA PARA RTX 3050 4 GB VRAM + 16 GB RAM)
# ==============================================================================
SEED = 42
N_FOLDS = 5
IMG_SIZE = 384

# Hiperparámetros U-Net++
UNET_EPOCHS = 55
UNET_LR = 1.5e-4
UNET_WEIGHT_DECAY = 1e-4
UNET_BATCH_SIZE = 2          # Micro-batch seguro para 384x384 en 4 GB VRAM
UNET_ACCUM_STEPS = 8         # 2 x 8 = batch efectivo de 16
TRAIN_SAMPLES_PER_EPOCH = 550
USE_AMP = True

# Hiperparámetros YOLOv8-seg
YOLO_MODEL_NAME = "yolov8m-seg.pt"
YOLO_EPOCHS = 65
YOLO_BATCH = 8
YOLO_PATIENCE = 18

FORCE_RETRAIN = False

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

BASE_DIR = Path(__file__).resolve().parent
ZIP_EXPECTED_NAME = "upct-medical-image-segmentation-challenge-2026-27.zip"
DATA_DIR = BASE_DIR / "upct-medical-image-segmentation-challenge-2026-27"
YOLO_WORK_DIR = BASE_DIR / "yolo_5fold_work"
OUTPUT_DIR = BASE_DIR / "outputs"
CHECKPOINT_DIR = BASE_DIR / "checkpoints_5fold"

SUBMISSION_UNET_PATH = BASE_DIR / "submission_unetpp_5fold.csv"
SUBMISSION_ENSEMBLE_PATH = BASE_DIR / "submission_ensemble_final.csv"


# ==============================================================================
# UTILIDADES BASE Y REPRODUCIBILIDAD
# ==============================================================================
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_device() -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[GPU] {name} ({vram:.2f} GB VRAM) | Res={IMG_SIZE}x{IMG_SIZE} | "
              f"AMP={'ON' if USE_AMP else 'OFF'} | MicroBatch={UNET_BATCH_SIZE} x Accum={UNET_ACCUM_STEPS}")
        return torch.device("cuda")
    print("[CPU] CUDA no disponible: ejecutando en CPU.")
    return torch.device("cpu")


def clear_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==============================================================================
# 1. PREPARACIÓN Y DESCOMPRESIÓN DEL DATASET
# ==============================================================================
def prepare_dataset() -> None:
    if not (DATA_DIR / "train" / "images").exists():
        zip_path = BASE_DIR / ZIP_EXPECTED_NAME
        if not zip_path.exists():
            zips = sorted(BASE_DIR.glob("*.zip"))
            if not zips:
                raise FileNotFoundError(
                    f"No se encontró '{ZIP_EXPECTED_NAME}' ni ningún .zip en {BASE_DIR}"
                )
            zip_path = zips[0]

        print(f"[Dataset] Descomprimiendo {zip_path.name} en {DATA_DIR} ...")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)

        # Aplanar si el .zip contiene una subcarpeta raíz intermedia
        if not (DATA_DIR / "train").exists():
            subdirs = [d for d in DATA_DIR.iterdir() if d.is_dir()]
            for sub in subdirs:
                if (sub / "train").exists():
                    for item in sub.iterdir():
                        dst = DATA_DIR / item.name
                        if dst.exists():
                            shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
                        shutil.move(str(item), str(dst))
                    sub.rmdir()
                    break

    n_tr = len(list((DATA_DIR / "train" / "images").glob("*.png")))
    n_ma = len(list((DATA_DIR / "train" / "masks").glob("*.png")))
    n_te = len(list((DATA_DIR / "test" / "images").glob("*.png")))
    ok_csv = (DATA_DIR / "sample_submission.csv").exists()
    print(f"[Dataset] Train imgs: {n_tr} | Train mask files: {n_ma} | Test imgs: {n_te} | sample_submission: {ok_csv}")
    if n_tr == 0 or not ok_csv:
        raise RuntimeError("Estructura del dataset incompleta tras descomprimir.")


def load_merged_mask(img_stem: str, mask_dir: Path, shape_hw: tuple) -> np.ndarray:
    """
    Carga y fusiona con OR lógico todas las máscaras asociadas a una imagen
    (_mask.png, _mask_1.png, _mask_2.png) por si existen lesiones múltiples.
    """
    h, w = shape_hw
    merged = np.zeros((h, w), dtype=np.uint8)
    candidates = sorted(mask_dir.glob(f"{img_stem}_mask*.png"))
    if not candidates:
        exact = mask_dir / f"{img_stem}.png"
        if exact.exists():
            candidates = [exact]

    for mp in candidates:
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is not None:
            if m.shape[:2] != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            merged = np.maximum(merged, (m > 127).astype(np.uint8))
    return merged


def load_train_dataframe() -> pd.DataFrame:
    classes = ["benign", "malignant", "normal"]
    img_dir = DATA_DIR / "train" / "images"
    mask_dir = DATA_DIR / "train" / "masks"
    rows = []
    for img_path in sorted(img_dir.glob("*.png")):
        lower_name = img_path.name.lower()
        img_class = next((c for c in classes if c in lower_name), "unknown")
        rows.append({
            "filename": img_path.name,
            "stem": img_path.stem,
            "class": img_class,
            "image_path": str(img_path),
            "mask_dir": str(mask_dir),
        })
    df = pd.DataFrame(rows)
    print(f"[Dataset] Distribución de clases en Train ({len(df)} imgs):\n{df['class'].value_counts().to_string()}")
    return df


# ==============================================================================
# 2. CODIFICACIÓN RLE (EXACTA PARA KAGGLE)
# ==============================================================================
def mask_to_rle(mask: np.ndarray) -> str:
    if mask.sum() == 0:
        return ""
    pixels = mask.flatten(order="F")
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


def rle_to_mask(rle_string: str, height: int, width: int) -> np.ndarray:
    if not rle_string or pd.isna(rle_string):
        return np.zeros((height, width), dtype=np.uint8)
    s = str(rle_string).split()
    starts = np.asarray(s[0::2], dtype=int) - 1
    lengths = np.asarray(s[1::2], dtype=int)
    img = np.zeros(height * width, dtype=np.uint8)
    for lo, hi in zip(starts, starts + lengths):
        img[lo:hi] = 1
    return img.reshape((height, width), order="F")


def verify_rle_roundtrip(df_train: pd.DataFrame) -> None:
    sample_row = df_train[df_train["class"] == "benign"].iloc[0]
    img = cv2.imread(sample_row["image_path"])
    m = load_merged_mask(sample_row["stem"], Path(sample_row["mask_dir"]), img.shape[:2])
    rec = rle_to_mask(mask_to_rle(m), *m.shape)
    assert np.array_equal(m, rec), "Error crítico: mask_to_rle y rle_to_mask no son inversas."


# ==============================================================================
# 3. PREPROCESAMIENTO LIMPIO + DATA AUGMENTATION ANATÓMICO
# ==============================================================================
def enhance_ultrasound_clean(img_rgb: np.ndarray) -> np.ndarray:
    """
    Preprocesamiento conservador:
    Solo filtro bilateral ligero para reducir el ruido granular (speckle) sin alterar
    los niveles de gris ni amplificar sombras acústicas en mamas normales (evita FP).
    """
    return cv2.bilateralFilter(img_rgb, d=5, sigmaColor=25, sigmaSpace=25)


def preprocess_image_tensor(img_rgb: np.ndarray, img_size: int = IMG_SIZE) -> torch.Tensor:
    img = enhance_ultrasound_clean(img_rgb)
    img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    img_f = img.astype(np.float32) / 255.0
    img_f = (img_f - IMAGENET_MEAN) / IMAGENET_STD
    return torch.tensor(img_f, dtype=torch.float32).permute(2, 0, 1).contiguous()


def augment_ultrasound_pair(img: np.ndarray, mask: np.ndarray):
    """
    Data Augmentation específico para ecografía mamaria (respeta anatomía dorsal-ventral):
    1. Flip horizontal (p=0.5): simetría lateral válida.
    2. Afín moderada (p=0.70): rotación ±10°, escala 0.90-1.10, traslación ±5%, cizalla ±3°.
    3. Deformación elástica leve (p=0.30): simula presión variable del transductor.
    4. Fotometría ecográfica (p=0.50): gamma (0.88-1.12) + gradiente TGC vertical (±8%).
    5. Ruido speckle gaussiano suave (p=0.25): sigma 1.5-3.5.
    """
    h, w = img.shape[:2]

    if random.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1])
        mask = np.ascontiguousarray(mask[:, ::-1])

    if random.random() < 0.70:
        angle = random.uniform(-10.0, 10.0)
        scale = random.uniform(0.90, 1.10)
        tx = random.uniform(-0.05, 0.05) * w
        ty = random.uniform(-0.05, 0.05) * h
        shear = np.deg2rad(random.uniform(-3.0, 3.0))
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        M[0, 1] += np.tan(shear)
        M[0, 2] += tx
        M[1, 2] += ty
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    if random.random() < 0.30:
        rng = np.random.default_rng(random.randint(0, 2**31 - 1))
        dx = cv2.GaussianBlur((rng.random((h, w), dtype=np.float32) * 2.0 - 1.0), (0, 0), 8.0) * 10.0
        dy = cv2.GaussianBlur((rng.random((h, w), dtype=np.float32) * 2.0 - 1.0), (0, 0), 8.0) * 10.0
        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        img = cv2.remap(img, grid_x + dx, grid_y + dy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.remap(mask, grid_x + dx, grid_y + dy, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    if random.random() < 0.50:
        gamma = random.uniform(0.88, 1.12)
        img_f = (img.astype(np.float32) / 255.0) ** gamma
        gain_slope = random.uniform(-0.08, 0.08)
        depth_grad = np.linspace(1.0 - gain_slope, 1.0 + gain_slope, h, dtype=np.float32)[:, None, None]
        img = np.clip(img_f * depth_grad * 255.0, 0, 255).astype(np.uint8)

    if random.random() < 0.25:
        rng = np.random.default_rng(random.randint(0, 2**31 - 1))
        sigma = random.uniform(1.5, 3.5)
        noise = rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return img, mask


class BUSIDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_size: int = IMG_SIZE,
                 augment: bool = False, samples_per_epoch: int = None):
        self.df = df.reset_index(drop=True)
        self.augment = augment
        self.base_len = len(self.df)
        self.virtual_len = samples_per_epoch if (augment and samples_per_epoch) else self.base_len

        self.raw_images = np.empty((self.base_len, img_size, img_size, 3), dtype=np.uint8)
        self.raw_masks = np.empty((self.base_len, img_size, img_size), dtype=np.uint8)

        for i, row in enumerate(self.df.itertuples(index=False)):
            img_bgr = cv2.imread(row.image_path)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            mask = load_merged_mask(row.stem, Path(row.mask_dir), img_rgb.shape[:2])

            img_clean = enhance_ultrasound_clean(img_rgb)
            self.raw_images[i] = cv2.resize(img_clean, (img_size, img_size), interpolation=cv2.INTER_AREA)
            self.raw_masks[i] = cv2.resize(mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)

    def __len__(self) -> int:
        return self.virtual_len

    def __getitem__(self, idx: int):
        real_idx = idx % self.base_len
        img = self.raw_images[real_idx]
        mask = self.raw_masks[real_idx]

        if self.augment:
            img, mask = augment_ultrasound_pair(img, mask)

        img_f = img.astype(np.float32) / 255.0
        img_f = (img_f - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.tensor(img_f, dtype=torch.float32).permute(2, 0, 1).contiguous()
        mask_t = torch.from_numpy((mask > 0).astype(np.float32)).unsqueeze(0)
        return img_t, mask_t


# ==============================================================================
# 4. ARQUITECTURA U-NET++ Y FUNCIÓN DE PÉRDIDA SAMPLE-WISE
# ==============================================================================
def build_unetpp_model(device: torch.device) -> nn.Module:
    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b3",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        activation=None,
        decoder_attention_type="scse",
    )
    model = model.to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    return model


class SampleWiseDiceBCELoss(nn.Module):
    """
    Calcula Dice imagen por imagen (sample-wise) en lugar de flatten global,
    alineando el gradiente con la métrica real de Kaggle (incluyendo imágenes normales vacías).
    """
    def __init__(self, smooth: float = 1.0, bce_weight: float = 0.5):
        super().__init__()
        self.smooth = smooth
        self.bce_weight = bce_weight
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits).flatten(1)
        t = targets.flatten(1)

        inter = (probs * t).sum(dim=1)
        denom = probs.sum(dim=1) + t.sum(dim=1)
        dice_per_sample = (2.0 * inter + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice_per_sample.mean()
        return self.bce_weight * bce_loss + (1.0 - self.bce_weight) * dice_loss


def hard_dice_batch_sum(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    preds = (torch.sigmoid(logits.float()) > threshold).to(torch.int32).flatten(1)
    t = (targets > 0.5).to(torch.int32).flatten(1)
    p_sum = preds.sum(1).float()
    t_sum = t.sum(1).float()
    inter = (preds * t).sum(1).float()
    denom = p_sum + t_sum
    dice = torch.where(denom == 0, torch.ones_like(denom), (2.0 * inter) / torch.clamp(denom, min=1.0))
    return dice.sum()


def hard_dice_single(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    p_sum = int(pred_bin.sum())
    g_sum = int(gt_bin.sum())
    if p_sum == 0 and g_sum == 0:
        return 1.0
    if p_sum == 0 or g_sum == 0:
        return 0.0
    inter = int((pred_bin & gt_bin).sum())
    return (2.0 * inter) / float(p_sum + g_sum)


# ==============================================================================
# 5. ENTRENAMIENTO 5-FOLD DE U-NET++
# ==============================================================================
def train_unetpp_fold(fold: int, train_df: pd.DataFrame, val_df: pd.DataFrame, device: torch.device) -> Path:
    ckpt_path = CHECKPOINT_DIR / f"unetpp_effb3_384_fold{fold}.pth"
    if ckpt_path.exists() and not FORCE_RETRAIN:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        print(f"  [U-Net++ Fold {fold}] Checkpoint cargado -> Val Dice {ck['best_val_dice']:.4f} (ep {ck['best_epoch']})")
        return ckpt_path

    seed_everything(SEED + fold)
    train_ds = BUSIDataset(train_df, img_size=IMG_SIZE, augment=True, samples_per_epoch=TRAIN_SAMPLES_PER_EPOCH)
    val_ds = BUSIDataset(val_df, img_size=IMG_SIZE, augment=False)

    gen = torch.Generator().manual_seed(SEED + fold)
    train_loader = DataLoader(
        train_ds, batch_size=UNET_BATCH_SIZE, shuffle=True, generator=gen,
        pin_memory=(device.type == "cuda"), drop_last=(len(train_ds) % UNET_BATCH_SIZE == 1)
    )
    val_loader = DataLoader(
        val_ds, batch_size=UNET_BATCH_SIZE, shuffle=False, pin_memory=(device.type == "cuda")
    )

    model = build_unetpp_model(device)
    criterion = SampleWiseDiceBCELoss(smooth=1.0, bce_weight=0.5).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=UNET_LR, weight_decay=UNET_WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=UNET_EPOCHS, eta_min=1e-6)
    use_amp = USE_AMP and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_dice, best_epoch, best_state = -1.0, 0, None
    n_tr, n_va = len(train_ds), len(val_ds)
    num_batches = len(train_loader)

    print(f"\n--- Entrenando U-Net++ Fold {fold}/{N_FOLDS - 1} ({len(train_df)} tr / {len(val_df)} val) ---")
    for epoch in range(1, UNET_EPOCHS + 1):
        t0 = time.time()
        model.train()
        tl = torch.zeros((), device=device)
        td = torch.zeros((), device=device)
        optimizer.zero_grad(set_to_none=True)

        for step, (images, masks) in enumerate(train_loader):
            images = images.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            masks = masks.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
            raw_loss = criterion(logits.float(), masks)
            scaler.scale(raw_loss / UNET_ACCUM_STEPS).backward()

            if (step + 1) % UNET_ACCUM_STEPS == 0 or (step + 1) == num_batches:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            tl += raw_loss.detach() * images.size(0)
            td += hard_dice_batch_sum(logits.detach(), masks)

        model.eval()
        vl = torch.zeros((), device=device)
        vd = torch.zeros((), device=device)
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
                masks = masks.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(images)
                vl += criterion(logits.float(), masks).detach() * images.size(0)
                vd += hard_dice_batch_sum(logits, masks)

        scheduler.step()
        e_tl, e_td = tl.item() / n_tr, td.item() / n_tr
        e_vl, e_vd = vl.item() / n_va, vd.item() / n_va

        mark = ""
        if e_vd > best_dice:
            best_dice, best_epoch = e_vd, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " <- mejor"

        if epoch % 5 == 0 or epoch == 1 or mark:
            print(f"  [Fold {fold}] Ep {epoch:02d}/{UNET_EPOCHS} | TrLoss {e_tl:.4f} | VaLoss {e_vl:.4f} | "
                  f"TrDice {e_td:.4f} | VaDice {e_vd:.4f} | {time.time() - t0:.1f}s{mark}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": best_state,
        "best_val_dice": best_dice,
        "best_epoch": best_epoch,
        "fold": fold,
    }, ckpt_path)
    print(f"  [U-Net++ Fold {fold}] Guardado mejor modelo (Ep {best_epoch}, Val Dice 384={best_dice:.4f})")

    del model, optimizer, scheduler, scaler, train_loader, val_loader, train_ds, val_ds
    clear_gpu_memory()
    return ckpt_path


@torch.no_grad()
def predict_unetpp_single_image_tta(models: list, img_rgb: np.ndarray, device: torch.device) -> np.ndarray:
    """
    Predice el mapa de probabilidad continua a resolución original promediando
    todos los modelos U-Net++ recibidos y su flip horizontal (TTA).
    """
    orig_h, orig_w = img_rgb.shape[:2]
    x = preprocess_image_tensor(img_rgb, IMG_SIZE).unsqueeze(0).to(device=device, dtype=torch.float32)
    if device.type == "cuda":
        x = x.contiguous(memory_format=torch.channels_last)
    x_flip = torch.flip(x, dims=[-1])

    prob_acc = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    views = 0
    for model in models:
        model.eval()
        p1 = torch.sigmoid(model(x).float())[0, 0].cpu().numpy()
        p2 = torch.flip(torch.sigmoid(model(x_flip).float()), dims=[-1])[0, 0].cpu().numpy()
        prob_acc += (p1 + p2)
        views += 2

    prob_mean = prob_acc / float(views)
    return cv2.resize(prob_mean, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


# ==============================================================================
# 6. PREPARACIÓN Y ENTRENAMIENTO 5-FOLD DE YOLOv8m-seg
# ==============================================================================
def mask_to_yolo_polygons(mask_bin: np.ndarray) -> list:
    h, w = mask_bin.shape[:2]
    if mask_bin.sum() == 0:
        return []
    contours, _ = cv2.findContours(mask_bin.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 20:
            continue
        epsilon = 0.002 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        if len(approx) < 3:
            continue
        pts = approx.reshape(-1, 2).astype(np.float32)
        pts[:, 0] = np.clip(pts[:, 0] / float(w), 0.0, 1.0)
        pts[:, 1] = np.clip(pts[:, 1] / float(h), 0.0, 1.0)
        coords_str = " ".join(f"{x:.6f} {y:.6f}" for x, y in pts)
        polygons.append(f"0 {coords_str}")
    return polygons


def prepare_yolo_fold_dataset(fold: int, train_df: pd.DataFrame, val_df: pd.DataFrame) -> Path:
    fold_dir = YOLO_WORK_DIR / f"fold_{fold}"
    yaml_path = fold_dir / "dataset.yaml"
    if yaml_path.exists() and not FORCE_RETRAIN:
        return yaml_path

    if fold_dir.exists():
        shutil.rmtree(fold_dir)

    for split_name, split_df in [("train", train_df), ("val", val_df)]:
        img_out = fold_dir / "images" / split_name
        lbl_out = fold_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for row in split_df.itertuples(index=False):
            img_bgr = cv2.imread(row.image_path)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_clean = enhance_ultrasound_clean(img_rgb)
            cv2.imwrite(str(img_out / row.filename), cv2.cvtColor(img_clean, cv2.COLOR_RGB2BGR))

            mask_bin = load_merged_mask(row.stem, Path(row.mask_dir), img_rgb.shape[:2])
            polys = mask_to_yolo_polygons(mask_bin)
            lbl_file = lbl_out / f"{row.stem}.txt"
            lbl_file.write_text("\n".join(polys), encoding="utf-8")

    yaml_content = (
        f"path: {fold_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: lesion\n"
    )
    yaml_path.write_text(yaml_content, encoding="utf-8")
    return yaml_path


def train_yolo_fold(fold: int, train_df: pd.DataFrame, val_df: pd.DataFrame, device: torch.device) -> Path:
    best_dest = CHECKPOINT_DIR / f"yolov8m_seg_384_fold{fold}.pt"
    if best_dest.exists() and not FORCE_RETRAIN:
        print(f"  [YOLOv8-seg Fold {fold}] Checkpoint cargado -> {best_dest.name}")
        return best_dest

    yaml_path = prepare_yolo_fold_dataset(fold, train_df, val_df)
    print(f"\n--- Entrenando YOLOv8m-seg Fold {fold}/{N_FOLDS - 1} ---")

    yolo_device = 0 if device.type == "cuda" else "cpu"
    model = YOLO(YOLO_MODEL_NAME)
    model.train(
        data=str(yaml_path),
        epochs=YOLO_EPOCHS,
        imgsz=IMG_SIZE,
        batch=YOLO_BATCH,
        patience=YOLO_PATIENCE,
        device=yolo_device,
        project=str(YOLO_WORK_DIR / "runs"),
        name=f"fold_{fold}",
        exist_ok=True,
        seed=SEED + fold,
        workers=2,
        amp=USE_AMP,
        # Augmentations ecográficas seguras (sin flip vertical)
        degrees=10.0,
        translate=0.05,
        scale=0.10,
        shear=3.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.0,
        mixup=0.0,
        verbose=False,
    )

    trained_best = YOLO_WORK_DIR / "runs" / f"fold_{fold}" / "weights" / "best.pt"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trained_best, best_dest)
    print(f"  [YOLOv8-seg Fold {fold}] Guardado mejor modelo -> {best_dest.name}")

    del model
    clear_gpu_memory()
    return best_dest


def _yolo_single_view_prob(yolo_model: YOLO, img_bgr: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    res = yolo_model.predict(
        source=img_bgr,
        imgsz=IMG_SIZE,
        conf=0.12,
        iou=0.50,
        retina_masks=True,
        verbose=False,
    )[0]

    prob_map = np.zeros((orig_h, orig_w), dtype=np.float32)
    if res.masks is not None and res.boxes is not None and len(res.masks.data) > 0:
        masks_np = res.masks.data.cpu().numpy()
        confs_np = res.boxes.conf.cpu().numpy()
        for m, c in zip(masks_np, confs_np):
            if m.shape[:2] != (orig_h, orig_w):
                m = cv2.resize(m, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            # Ponderamos la máscara suave por la confianza de detección de la instancia
            prob_map = np.maximum(prob_map, m * float(c))
    return prob_map


def predict_yolo_single_image_tta(yolo_models: list, img_rgb: np.ndarray) -> np.ndarray:
    """
    Predice el mapa de probabilidad continua con YOLOv8-seg + flip horizontal (TTA).
    """
    orig_h, orig_w = img_rgb.shape[:2]
    img_clean = enhance_ultrasound_clean(img_rgb)
    img_bgr = cv2.cvtColor(img_clean, cv2.COLOR_RGB2BGR)
    img_bgr_flip = np.ascontiguousarray(img_bgr[:, ::-1])

    prob_acc = np.zeros((orig_h, orig_w), dtype=np.float32)
    views = 0
    for ym in yolo_models:
        p1 = _yolo_single_view_prob(ym, img_bgr, orig_h, orig_w)
        p2 = _yolo_single_view_prob(ym, img_bgr_flip, orig_h, orig_w)[:, ::-1]
        prob_acc += (p1 + p2)
        views += 2

    return prob_acc / float(views)


# ==============================================================================
# 7. POST-PROCESADO CON GATE ANTI-ALUCINACIÓN (CLASE NORMAL = PENALIZACIÓN 0)
# ==============================================================================
def apply_gated_hysteresis_mask(
    prob_map: np.ndarray,
    t_high: float = 0.72,
    t_low: float = 0.45,
    min_area_ratio: float = 0.0004,
) -> np.ndarray:
    """
    Doble umbral (histéresis) + filtrado de área mínima:
    1. Si la probabilidad máxima en toda la ecografía no supera `t_high`, devuelve máscara vacía (0).
       Evita alucinaciones en imágenes sanas (normal), donde 1 píxel falso pone Dice = 0.
    2. Si existe núcleo seguro (>= t_high), conserva solo las componentes conexas de `prob_map > t_low`
       que contengan al menos un píxel >= t_high, rellena huecos y descarta motas diminutas.
    """
    if prob_map.max() < t_high:
        return np.zeros(prob_map.shape[:2], dtype=np.uint8)

    h, w = prob_map.shape[:2]
    min_pixels = max(45, int(min_area_ratio * h * w))

    low_bin = (prob_map > t_low).astype(np.uint8)
    high_bin = (prob_map >= t_high).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(low_bin, connectivity=8)
    gated = np.zeros_like(low_bin, dtype=np.uint8)

    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] < min_pixels:
            continue
        comp_mask = (labels == lbl)
        # Mantener solo componentes respaldadas por un núcleo de alta confianza
        if np.any(high_bin[comp_mask]):
            gated[comp_mask] = 1

    if gated.sum() == 0:
        return gated

    # Rellenar huecos internos dentro de la lesión
    contours, _ = cv2.findContours(gated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(gated, contours, -1, 1, thickness=cv2.FILLED)
    return gated


def evaluate_oof_predictions(
    probs_list: list,
    gts_list: list,
    classes_list: list,
    t_high: float,
    t_low: float,
) -> dict:
    dices, lesion_dices, normal_hits = [], [], []
    normal_fp = 0
    lesion_fn = 0

    for p, gt, cls in zip(probs_list, gts_list, classes_list):
        pred = apply_gated_hysteresis_mask(p, t_high=t_high, t_low=t_low)
        d = hard_dice_single(pred, gt)
        dices.append(d)
        if cls == "normal":
            if pred.sum() == 0:
                normal_hits.append(1.0)
            else:
                normal_hits.append(0.0)
                normal_fp += 1
        else:
            lesion_dices.append(d)
            if pred.sum() == 0:
                lesion_fn += 1

    return {
        "oof_dice": float(np.mean(dices)),
        "lesion_dice": float(np.mean(lesion_dices)),
        "normal_spec": float(np.mean(normal_hits)),
        "normal_fp": normal_fp,
        "normal_total": len(normal_hits),
        "lesion_fn": lesion_fn,
        "lesion_total": len(lesion_dices),
    }


def optimize_ensemble_and_thresholds_oof(
    oof_unet_probs: list,
    oof_yolo_probs: list,
    gts_list: list,
    classes_list: list,
) -> dict:
    print("\n" + "=" * 96)
    print(" OPTIMIZACIÓN OUT-OF-FOLD (546 IMÁGENES REALES): PESO ENSEMBLE + GATE ANTI-FP")
    print("=" * 96)

    # 1. Evaluar U-Net++ solo (referencia umbral 0.50 estándar vs Gate)
    m_unet_std = evaluate_oof_predictions(oof_unet_probs, gts_list, classes_list, t_high=0.50, t_low=0.50)
    print(f"  [OOF Solo U-Net++ 5-Fold | thr=0.50]   Dice={m_unet_std['oof_dice']:.4f} | "
          f"Lesión={m_unet_std['lesion_dice']:.4f} | Normal Spec={m_unet_std['normal_spec']*100:.1f}% "
          f"(FP={m_unet_std['normal_fp']}/{m_unet_std['normal_total']})")

    m_yolo_std = evaluate_oof_predictions(oof_yolo_probs, gts_list, classes_list, t_high=0.45, t_low=0.35)
    print(f"  [OOF Solo YOLOv8m-seg 5-Fold | 0.45/0.35] Dice={m_yolo_std['oof_dice']:.4f} | "
          f"Lesión={m_yolo_std['lesion_dice']:.4f} | Normal Spec={m_yolo_std['normal_spec']*100:.1f}% "
          f"(FP={m_yolo_std['normal_fp']}/{m_yolo_std['normal_total']})")

    # 2. Búsqueda conjunta de peso w_unet y umbrales (t_high, t_low)
    best_cfg = {"oof_dice": -1.0}
    weights_grid = [0.55, 0.65, 0.75, 0.85, 1.00]
    t_high_grid = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    t_low_grid = [0.35, 0.40, 0.45, 0.50, 0.55]

    for w_u in weights_grid:
        w_y = 1.0 - w_u
        blended = [w_u * pu + w_y * py for pu, py in zip(oof_unet_probs, oof_yolo_probs)]
        for th in t_high_grid:
            for tl in t_low_grid:
                if tl > th:
                    continue
                res = evaluate_oof_predictions(blended, gts_list, classes_list, t_high=th, t_low=tl)
                if res["oof_dice"] > best_cfg["oof_dice"]:
                    best_cfg = {
                        "w_unet": w_u,
                        "w_yolo": w_y,
                        "t_high": th,
                        "t_low": tl,
                        **res,
                    }

    print("-" * 96)
    print(f"  [GANADOR OOF ENSEMBLE] w_unet={best_cfg['w_unet']:.2f} + w_yolo={best_cfg['w_yolo']:.2f} | "
          f"Gate (T_high={best_cfg['t_high']:.2f}, T_low={best_cfg['t_low']:.2f})")
    print(f"  -> OOF Real Dice = {best_cfg['oof_dice']:.4f} | Dice Lesiones = {best_cfg['lesion_dice']:.4f} | "
          f"Especificidad Normal = {best_cfg['normal_spec']*100:.1f}% "
          f"(FP Normal = {best_cfg['normal_fp']}/{best_cfg['normal_total']}, "
          f"FN Total = {best_cfg['lesion_fn']}/{best_cfg['lesion_total']})")
    print("=" * 96)

    # También guardamos el mejor umbral para U-Net++ solo (submission de respaldo)
    best_unet_only = {"oof_dice": -1.0}
    for th in t_high_grid:
        for tl in t_low_grid:
            if tl > th:
                continue
            res = evaluate_oof_predictions(oof_unet_probs, gts_list, classes_list, t_high=th, t_low=tl)
            if res["oof_dice"] > best_unet_only["oof_dice"]:
                best_unet_only = {"t_high": th, "t_low": tl, **res}
    best_cfg["unet_only_best"] = best_unet_only
    return best_cfg


# ==============================================================================
# 8. GENERACIÓN DE SUBMISSIONS FINALES (TEST SET: 234 IMÁGENES)
# ==============================================================================
def generate_test_submissions(
    unet_models: list,
    yolo_models: list,
    best_cfg: dict,
    device: torch.device,
) -> None:
    print("\n" + "=" * 96)
    print(" GENERANDO SUBMISSIONS FINALES EN TEST (234 IMÁGENES CON 10 MODELOS + TTA)")
    print("=" * 96)

    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    id_col, rle_col = sample.columns[0], sample.columns[1]
    test_dir = DATA_DIR / "test" / "images"

    w_u = best_cfg["w_unet"]
    w_y = best_cfg["w_yolo"]
    th_ens, tl_ens = best_cfg["t_high"], best_cfg["t_low"]
    th_u, tl_u = best_cfg["unet_only_best"]["t_high"], best_cfg["unet_only_best"]["t_low"]

    rows_ens = []
    rows_unet = []

    for idx, img_id in enumerate(sample[id_col]):
        name = str(img_id)
        img_path = test_dir / (name if name.endswith(".png") else f"{name}.png")
        if not img_path.exists():
            raise FileNotFoundError(f"Imagen de test no encontrada: {img_path}")

        img_bgr = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        p_unet = predict_unetpp_single_image_tta(unet_models, img_rgb, device)
        p_yolo = predict_yolo_single_image_tta(yolo_models, img_rgb)

        # 1. Submission Ensemble Heterogéneo (U-Net++ + YOLOv8m-seg)
        p_ens = w_u * p_unet + w_y * p_yolo
        mask_ens = apply_gated_hysteresis_mask(p_ens, t_high=th_ens, t_low=tl_ens)
        rows_ens.append({id_col: img_id, rle_col: mask_to_rle(mask_ens)})

        # 2. Submission Respaldo (Solo U-Net++ 5-Fold)
        mask_u = apply_gated_hysteresis_mask(p_unet, t_high=th_u, t_low=tl_u)
        rows_unet.append({id_col: img_id, rle_col: mask_to_rle(mask_u)})

        if (idx + 1) % 50 == 0 or (idx + 1) == len(sample):
            print(f"  Progreso inferencia test: {idx + 1}/{len(sample)}")

    df_ens = pd.DataFrame(rows_ens)
    df_ens.to_csv(SUBMISSION_ENSEMBLE_PATH, index=False)

    df_unet = pd.DataFrame(rows_unet)
    df_unet.to_csv(SUBMISSION_UNET_PATH, index=False)

    ens_non_empty = sum(len(r[rle_col]) > 0 for r in rows_ens)
    unet_non_empty = sum(len(r[rle_col]) > 0 for r in rows_unet)
    print(f"\n[OK] {SUBMISSION_ENSEMBLE_PATH.name} generado -> Con lesión: {ens_non_empty}/{len(df_ens)} | "
          f"Vacías (normal): {len(df_ens) - ens_non_empty}/{len(df_ens)}")
    print(f"[OK] {SUBMISSION_UNET_PATH.name} generado -> Con lesión: {unet_non_empty}/{len(df_unet)} | "
          f"Vacías (normal): {len(df_unet) - unet_non_empty}/{len(df_unet)}")


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    t_start = time.time()
    seed_everything(SEED)
    OUTPUT_DIR.mkdir(exist_ok=True)
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    device = setup_device()

    prepare_dataset()
    df_train = load_train_dataframe()
    verify_rle_roundtrip(df_train)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    splits = list(skf.split(df_train, df_train["class"]))

    # Fase 1: Entrenar 5 Folds de U-Net++ (384x384)
    unet_ckpt_paths = []
    for fold, (tr_idx, va_idx) in enumerate(splits):
        p = train_unetpp_fold(fold, df_train.iloc[tr_idx], df_train.iloc[va_idx], device)
        unet_ckpt_paths.append(p)

    # Fase 2: Entrenar 5 Folds de YOLOv8m-seg (384x384)
    yolo_ckpt_paths = []
    for fold, (tr_idx, va_idx) in enumerate(splits):
        p = train_yolo_fold(fold, df_train.iloc[tr_idx], df_train.iloc[va_idx], device)
        yolo_ckpt_paths.append(p)

    # Fase 3: Predicciones Out-Of-Fold (OOF) a resolución original sobre las 546 imágenes
    print("\n[OOF] Calculando probabilidades Out-Of-Fold a resolución original (546 imágenes)...")
    n_total = len(df_train)
    oof_unet_probs = [None] * n_total
    oof_yolo_probs = [None] * n_total
    gts_list = [None] * n_total
    classes_list = df_train["class"].tolist()

    for fold, (_, va_idx) in enumerate(splits):
        u_model = build_unetpp_model(device)
        ck = torch.load(unet_ckpt_paths[fold], map_location="cpu", weights_only=False)
        u_model.load_state_dict(ck["model_state_dict"])

        y_model = YOLO(str(yolo_ckpt_paths[fold]))

        for idx in va_idx:
            row = df_train.iloc[idx]
            img_rgb = cv2.cvtColor(cv2.imread(row["image_path"]), cv2.COLOR_BGR2RGB)
            gts_list[idx] = load_merged_mask(row["stem"], Path(row["mask_dir"]), img_rgb.shape[:2])
            oof_unet_probs[idx] = predict_unetpp_single_image_tta([u_model], img_rgb, device)
            oof_yolo_probs[idx] = predict_yolo_single_image_tta([y_model], img_rgb)

        del u_model, y_model
        clear_gpu_memory()

    # Fase 4: Optimización conjunta OOF (peso Ensemble + Gate Anti-FP)
    best_cfg = optimize_ensemble_and_thresholds_oof(oof_unet_probs, oof_yolo_probs, gts_list, classes_list)

    # Fase 5: Cargar los 10 modelos en inferencia y generar submissions finales
    unet_models = []
    for p in unet_ckpt_paths:
        m = build_unetpp_model(device)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model_state_dict"])
        unet_models.append(m)

    yolo_models = [YOLO(str(p)) for p in yolo_ckpt_paths]
    generate_test_submissions(unet_models, yolo_models, best_cfg, device)

    elapsed_min = (time.time() - t_start) / 60.0
    print(f"\nPipeline completo finalizado en {elapsed_min:.1f} minutos.")


if __name__ == "__main__":
    main()
