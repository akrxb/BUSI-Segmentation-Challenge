# Segmentación de Lesiones Mamarias en Ecografía (BUSI Challenge)

**Asignatura:** Procesado de Imagen Médica (Curso 26/27)  
**Institución:** Universidad Politécnica de Cartagena (UPCT)  
**Autor:** [@akrxb](https://github.com/akrxb)

---

## 1. Descripción del Proyecto

Este repositorio contiene el código fuente, las predicciones fuera de muestra (*Out-of-Fold*, OOF) y los archivos de entrega (*submissions*) desarrollados para el reto de segmentación automática de lesiones mamarias sobre el conjunto de datos **BUSI** (*Breast Ultrasound Images*).

El problema aborda la segmentación binaria de regiones tumorales frente a tejido sano en ecografías de tres categorías clínicas:
- **`benign`** (306 muestras): lesiones benignas con contornos generalmente más definidos.
- **`malignant`** (147 muestras): lesiones malignas con bordes irregulares, espiculados y presencia frecuente de sombra acústica posterior.
- **`normal`** (93 muestras): tejido mamario sano sin lesión (máscara *ground-truth* completamente vacía), donde la métrica **Dice Score por imagen** exige una especificidad estricta ($\text{Dice} = 1.0$ si y solo si la predicción también es vacía).

### Arquitectura y Metodología
Para maximizar tanto la precisión en el contorno de la lesión como la especificidad en tejido sano, el sistema implementa un **ensamble híbrido validado mediante Stratified 5-Fold Cross-Validation**:
1. **Familia U-Net / U-Net++ (CNN):** Codificadores convolucionales con realce local de contraste adaptativo (**CLAHE**) para mitigar el ruido *speckle* característico de la ecografía y delimitar bordes a nivel de píxel.
2. **Familia YOLOv8-Seg:** Segmentación basada en detección global de instancias que aporta contexto espacial y reduce drásticamente los falsos positivos en casos `normal`.
3. **Fusión Ponderada y Postprocesado:** Combinación lineal calibrada en validación cruzada con optimización del umbral de decisión ($\tau$) y filtrado morfológico de componentes conexas residuales.

---

## 2. Estructura del Repositorio

```text
BUSI-Segmentation-Challenge/
├── cache_p11/          # Predicciones OOF (546) y Test (234) de los modelos base en float16 (.npz)
├── cache_p12/          # Predicciones OOF y Test refinadas (CLAHE + YOLOv8l-seg) en float16 (.npz)
├── src/                # Scripts reproducibles de entrenamiento, evaluación, ablación y ensamble
│   ├── p10_ensemble_5fold.py
│   ├── p11_mejora.py
│   ├── p12_refine_night.py
│   ├── p13_eval_postproc.py
│   ├── p14_effb4_ema.py
│   ├── p15_smart_fusion.py
│   ├── p16_simplex_stack.py
│   └── comparar.py
├── submissions/        # Archivos CSV codificados en RLE listos para evaluación en Kaggle
│   ├── submission_p12_unet-v1-v3_clahe_yolo-v2-v2_large.csv
│   └── submission_p12_unet-v1-v3_clahe_yolo-v2.csv
├── requirements.txt    # Dependencias exactas del entorno virtual (.venv_busi)
├── .gitignore          # Exclusión de datasets crudos y checkpoints pesados
└── README.md           # Documentación del proyecto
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

---

## 4. Ejecución Rápida (Evaluación y Ensamble sin Reentrenar)

Las carpetas `cache_p11/` y `cache_p12/` almacenan las matrices de probabilidad fuera de muestra (`oof`) y de inferencia (`test`) comprimidas en `float16`. Esto permite reproducir el cálculo de métricas por clase, el ajuste de umbral, el estudio de ablación y la generación de las entregas RLE en menos de 2 minutos desde Google Colab sin necesidad de reentrenar las redes desde cero.