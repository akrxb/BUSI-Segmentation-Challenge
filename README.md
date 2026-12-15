# Segmentación de Lesiones Mamarias en Ecografía (BUSI Challenge)

**Asignatura:** Procesado de Imagen Médica (Curso 26/27)  
**Institución:** Universidad Politécnica de Cartagena (UPCT)  
**Autor:** [@akrxb](https://github.com/akrxb)

---

## 1. Descripción del Proyecto

Este repositorio contiene el código fuente, las predicciones fuera de muestra (*Out-of-Fold*, OOF), las métricas de evaluación y los archivos de entrega (*submissions*) desarrollados para el reto de segmentación automática de lesiones mamarias sobre el conjunto de datos **BUSI** (*Breast Ultrasound Images*).

El problema aborda la segmentación binaria de regiones tumorales frente a tejido sano en ecografías de tres categorías clínicas (546 imágenes en entrenamiento y 234 en test):
- **`benign`** (306 muestras): lesiones benignas con contornos generalmente más definidos.
- **`malignant`** (147 muestras): lesiones malignas con bordes irregulares, espiculados y presencia frecuente de sombra acústica posterior.
- **`normal`** (93 muestras): tejido mamario sano sin lesión (máscara *ground-truth* completamente vacía), donde la métrica **Dice Score por imagen** exige una especificidad estricta ($\text{Dice} = 1.0$ si y solo si la predicción también es vacía).

### Arquitectura y Metodología
Para maximizar tanto la precisión en el contorno de la lesión como la especificidad en tejido sano, el sistema final (**20 modelos en total con TTA horizontal**) implementa un **ensamble híbrido validado mediante Stratified 5-Fold Cross-Validation**:
1. **Familia U-Net++ (EfficientNet-B3 + atención scSE, 384×384):**
   - **`v1`:** Entrenada sobre imagen ecográfica limpia sin ecualización mediante pérdida híbrida *Sample-Wise Dice + BCE*.
   - **`v3_clahe`:** Preprocesada mediante filtro bilateral ($d=5$), apertura/cierre morfológico ($3 \times 3$) en luminancia `L` y realce local adaptativo (**CLAHE**, `clipLimit=2.0`) en espacio `LAB` para mitigar el ruido *speckle* y delimitar bordes a nivel de píxel.
2. **Familia YOLOv8-Seg (640×640):**
   - **`YOLOv8m-seg (v2)`** y **`YOLOv8l-seg (v2_large)`:** Segmentación de instancias a resolución `640×640` sin *mosaic/mixup* para preservar la textura acústica y las sombras posteriores, aportando contexto espacial global.
3. **Gate Logístico y Anclaje Espacial (`YOLO-Anchored`):**
   - Un clasificador logístico (`StandardScaler + LogisticRegression`, $\text{AUC} = 0.9551$, $\text{AP} = 0.9873$) evalúa los estadísticos de activación de ambas ramas para filtrar imágenes sanas antes de segmentar ($\tau_{\text{gate}} = 0.525$).
   - Sobre las imágenes positivas, la máscara final se restringe a una región de interés dilatada alrededor de la detección de YOLO ($w_{\text{unet}} = 0.20$, $\tau = 0.30$), evitando falsos positivos periféricos de U-Net++ mientras se refinan los contornos internos y se eliminan componentes conexas residuales.

---

## 2. Estructura del Repositorio

```text
BUSI-Segmentation-Challenge/
├── cache_p11/                  # Predicciones OOF (546) y Test (234) de los modelos base (.npz)
├── cache_p12/                  # Predicciones OOF y Test refinadas (CLAHE + YOLOv8l-seg) (.npz)
├── outputs/
│   └── figuras_memoria/        # Gráficas de evaluación, curvas de entrenamiento y tabla resumen
│       ├── 01_comparativa_modelos_dice.png
│       ├── 02_dice_por_tamano_lesion.png
│       ├── 03_matrices_confusion_gate.png
│       ├── 04_curvas_roc_pr_gate.png
│       ├── 05_ejemplos_segmentacion_oof.png
│       ├── 06_ejemplos_test_sin_gt.png
│       ├── 07_curvas_entrenamiento_yolo.png
│       └── tabla_metricas_resumen.csv
├── src/                        # Scripts reproducibles de entrenamiento, evaluación, ablación y ensamble
│   ├── p10_ensemble_5fold.py
│   ├── p11_mejora.py
│   ├── p12_refine_night.py
│   ├── p13_eval_postproc.py
│   ├── p14_effb4_ema.py
│   ├── p15_smart_fusion.py
│   ├── p16_simplex_stack.py
│   └── comparar.py
├── submissions/                # Archivos CSV codificados en RLE listos para evaluación en Kaggle
│   ├── submission_p12_unet-v1-v3_clahe_yolo-v2-v2_large.csv
│   └── submission_p12_unet-v1-v3_clahe_yolo-v2.csv
├── requirements.txt            # Dependencias exactas del entorno virtual (.venv_busi)
├── .gitignore                  # Exclusión de datasets crudos y checkpoints pesados
└── README.md                   # Documentación del proyecto
```

---

## 3. Instalación y Reproducibilidad

### Requisitos del entorno
1. Clonar el repositorio:
   ```bash
   git clone https://github.com/akrxb/BUSI-Segmentation-Challenge.git
   cd BUSI-Segmentation-Challenge
   ```
2. Crear un entorno virtual e instalar las dependencias:
   ```bash
   python3 -m venv .venv_busi
   source .venv_busi/bin/activate
   pip install -r requirements.txt
   ```

### Descarga de Pesos Entrenados (`.pth` / `.pt`)
Para mantener el repositorio ligero y ágil de clonar desde Google Colab, los checkpoints pesados de los modelos entrenados en los 5 folds se encuentran alojados en la sección de **Releases**:
- [**Descargar Pesos Entrenados (`v1.0-weights`)**](https://github.com/akrxb/BUSI-Segmentation-Challenge/releases)

### Ejecución Rápida (Evaluación y Generación de Submission)
Con los pesos o cachés OOF/Test disponibles en el directorio raíz, es posible reproducir la evaluación cruzada anidada y generar la entrega ganadora (`0.81245` LB) sin necesidad de reentrenar:
```bash
python3 src/p12_refine_night.py eval --unet v1 v3_clahe --yolo v2 v2_large
```

---

## 4. Resultados Experimentales

### Métricas Out-Of-Fold (546 imágenes) y Kaggle Leaderboard (234 imágenes)

| Modelo / Configuración | Dice Global | Dice Benign (306) | Dice Malignant (147) | Especificidad Normal (93) | FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **U-Net++ v1 (384)** | 0.775 | 0.779 | 0.692 | 89.2% | 10 / 29 |
| **U-Net++ v3 CLAHE (384)** | 0.785 | 0.792 | **0.708** | — | — |
| **YOLOv8m-seg (640)** | 0.751 | 0.753 | 0.644 | — | — |
| **YOLOv8l-seg (640)** | 0.737 | 0.754 | 0.585 | — | — |
| **Ensemble Final + Gate (OOF)** | **0.791** | **0.795** | 0.690 | **93.5%** | **6 / 43** |
| **Ensemble Final + Gate (Test LB)** | **0.81245** | — | — | — | — |

---

## 5. Análisis Visual y Validación

### Comparativa por Arquitectura, Subtipo Clínico y Tamaño de Lesión
![Comparativa de modelos](outputs/figuras_memoria/01_comparativa_modelos_dice.png)
![Dice por tamaño de lesión](outputs/figuras_memoria/02_dice_por_tamano_lesion.png)

### Control de Falsos Positivos en Tejido Normal (Gate + Anclaje Espacial)
![Matrices de confusión](outputs/figuras_memoria/03_matrices_confusion_gate.png)
![Curvas ROC y PR del Gate](outputs/figuras_memoria/04_curvas_roc_pr_gate.png)

### Segmentación Cualitativa en Validación (OOF) y Test
![Ejemplos OOF](outputs/figuras_memoria/05_ejemplos_segmentacion_oof.png)
![Ejemplos Test](outputs/figuras_memoria/06_ejemplos_test_sin_gt.png)

### Curvas de Entrenamiento (YOLOv8m-seg y YOLOv8l-seg, 5 Folds)
![Curvas YOLO](outputs/figuras_memoria/07_curvas_entrenamiento_yolo.png)