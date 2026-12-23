# EEGScope

[![CI](https://github.com/adrianJG11/eeg-adhd-clasificacion/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adrianJG11/eeg-adhd-clasificacion/actions/workflows/ci.yml)
[![Quality Gate](https://sonarcloud.io/api/project_badges/measure?project=adrianJG11_eeg-adhd-clasificacion&metric=alert_status)](https://sonarcloud.io/summary/new_code?id=adrianJG11_eeg-adhd-clasificacion)
[![Coverage](https://sonarcloud.io/api/project_badges/measure?project=adrianJG11_eeg-adhd-clasificacion&metric=coverage)](https://sonarcloud.io/summary/new_code?id=adrianJG11_eeg-adhd-clasificacion)
[![Licencia](https://img.shields.io/github/license/adrianJG11/eeg-adhd-clasificacion)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
[![Abrir EEGScope](https://img.shields.io/badge/Abrir-EEGScope-2563EB)](https://app.eegscope.dev)

[Research Summary (English)](#research-summary-english) · [Documentación original (Español)](#documentación-en-español)

## Research Summary (English)

### Objective

EEGScope is an academic Bachelor's Thesis (*Trabajo de Fin de Grado* in Computer Engineering, University of Burgos) that investigates and compares classical Machine Learning and Deep Learning pipelines for binary classification of multi-channel EEG recordings into **ADHD** and **Control** classes. Alongside the offline experimental pipeline, the repository includes a full-stack web application (FastAPI, Celery, Redis, PostgreSQL, React/TypeScript) for uploading EEG datasets, running asynchronous training jobs, tracking experiments, and performing inference with reference or user-trained models.

### Dataset

Experiments use the Kaggle distribution of the [IEEE DataPort EEG Data for ADHD/Control Children](https://ieee-dataport.org/open-access/eeg-data-adhd-control-children) dataset:

- **Subjects:** 121 pediatric subjects (`ADHD` and `Control`).
- **Channels:** 19 electrodes following the 10–20 system (`Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T7, T8, P7, P8, Fz, Cz, Pz`).
- **Sampling rate:** 128 Hz.
- **Segmentation and preprocessing:**
  - **Classical ML pipeline:** 15 s windows (`1,920` samples, 50% overlap / step `960`), yielding **2,079 epochs** and **458 combined features** (228 time-domain statistics + 230 Welch PSD spectral features across delta, theta, alpha, beta, and gamma bands), without bandpass filtering or z-scoring.
  - **Deep Learning pipeline:** 4th-order Butterworth bandpass filter (`0.5–50 Hz`) and per-subject channel-wise z-score normalization, segmented into 4 s windows (`512` samples, 50% overlap / step `256`), yielding **8,279 epochs** of shape `(512, 19)`.

### Experimental Pipeline & Validation Methodology

```mermaid
flowchart LR
    EEG["19-Channel EEG (128 Hz)\n121 Subjects (ADHD / Control)"] --> Split["5-Fold StratifiedGroupKFold\nSubject-Disjoint Splits"]
    Split -->|"15 s windows (2,079 epochs)\n458 Time + Welch PSD features"| ML["Classical ML\nRF, XGBoost, SVC, k-NN, LogReg"]
    Split -->|"0.5-50 Hz filter + z-score\n4 s windows (8,279 epochs)"| DL["Deep Learning\n1D CNN, CNN-LSTM, EEGNet"]
    ML --> Eval["Epoch-Level CV Metrics\n& Reference Model Export"]
    DL -->|"Inner subject validation:\nearly stopping & threshold"| Eval
```

- **Cross-subject splitting:** Both paradigms are evaluated with **5-fold `StratifiedGroupKFold`** grouped by subject `ID`, ensuring zero subject overlap between training and test folds.
- **Classical ML (5 models):** Logistic Regression, RBF-kernel SVC, k-Nearest Neighbors (each wrapped in a `StandardScaler` pipeline inside CV to prevent leakage), Random Forest, and XGBoost, with balanced class/sample weighting.
- **Deep Learning (3 architectures):** 1D CNN (`cnn_1d`), CNN-LSTM (`cnn_lstm`), and EEGNet (`eegnet`), trained in TensorFlow/Keras using Adam (`lr = 3e-4`, `clipnorm = 1.0`), label-smoothed binary cross-entropy (`0.05`), balanced class weights, dropout (`0.4`), `EarlyStopping` (patience 4), and `ReduceLROnPlateau`. Within each outer training fold, a **subject-disjoint inner validation split** selects early stopping and calibrates the decision threshold (`0.20–0.80`, maximizing balanced accuracy with weighted F1 tie-break).
- **Model selection:** Reference models (`random_forest` for ML and `cnn_1d` for DL) are selected by mean epoch-level weighted F1 across the 5 outer folds.

### Model Evaluation Results

Metrics below are extracted directly from [`results/ml_cv_summary.csv`](results/ml_cv_summary.csv) and [`results/dl_cv_summary.csv`](results/dl_cv_summary.csv) (5-fold subject-disjoint cross-validation, epoch-level `mean ± std`; precision, recall, and F1 are weighted):

| Family | Model | Accuracy | Balanced Accuracy | Precision (W) | Recall (W) | F1 (W) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Deep Learning | **1D CNN (`cnn_1d`)** | 0.8037 ± 0.0759 | 0.8046 ± 0.0756 | 0.8187 ± 0.0651 | 0.8037 ± 0.0759 | **0.8014 ± 0.0776** |
| Classical ML | **Random Forest** | 0.7886 ± 0.0582 | 0.7825 ± 0.0558 | 0.7927 ± 0.0572 | 0.7886 ± 0.0582 | **0.7872 ± 0.0578** |
| Deep Learning | CNN-LSTM (`cnn_lstm`) | 0.7901 ± 0.0215 | 0.7863 ± 0.0240 | 0.8088 ± 0.0139 | 0.7901 ± 0.0215 | 0.7864 ± 0.0228 |
| Classical ML | XGBoost | 0.7751 ± 0.0562 | 0.7722 ± 0.0513 | 0.7794 ± 0.0522 | 0.7751 ± 0.0562 | 0.7746 ± 0.0554 |
| Classical ML | RBF SVC | 0.7537 ± 0.0423 | 0.7489 ± 0.0467 | 0.7573 ± 0.0425 | 0.7537 ± 0.0423 | 0.7520 ± 0.0448 |
| Classical ML | k-NN | 0.7373 ± 0.0578 | 0.7275 ± 0.0611 | 0.7404 ± 0.0580 | 0.7373 ± 0.0578 | 0.7338 ± 0.0589 |
| Deep Learning | EEGNet (`eegnet`) | 0.7435 ± 0.1336 | 0.7408 ± 0.1525 | 0.8021 ± 0.0857 | 0.7435 ± 0.1336 | 0.7141 ± 0.1835 |
| Classical ML | Logistic Regression | 0.6885 ± 0.0756 | 0.6866 ± 0.0839 | 0.6926 ± 0.0827 | 0.6885 ± 0.0756 | 0.6878 ± 0.0779 |

For Deep Learning models, mean outer-fold test loss and inner-validation calibrated thresholds were `0.5601 ± 0.1601` / `0.358 ± 0.2061` (`cnn_1d`), `0.6224 ± 0.1106` / `0.422 ± 0.1724` (`cnn_lstm`), and `0.6576 ± 0.4251` / `0.588 ± 0.1870` (`eegnet`).

#### Evaluation Figures

![Classical ML 5-fold cross-subject F1 comparison](Figuras/cv_model_comparison_f1.png)

![Classical ML cross-subject ROC curves](Figuras/roc_curves_ml_comparison.png)

![1D CNN cross-subject ROC curve](Figuras/cnn_1d_tf_cv_roc_curve.png)

### Limitations

- **Academic prototype without clinical validation:** Not certified or intended for medical diagnosis or clinical decision support.
- **Single-cohort sample size:** Evaluated on 121 subjects from a single public dataset with no external or multi-center validation set.
- **Pipeline-level comparison:** ML and DL pipelines use different window lengths (15 s vs. 4 s) and preprocessing (raw signal vs. bandpass filtering + per-subject z-score), so differences reflect end-to-end pipelines rather than architecture alone.
- **Inter-subject variability and threshold sensitivity:** Cross-subject folds exhibit notable variance (particularly `eegnet`, F1 std `0.1835`, and `cnn_1d` fold thresholds ranging from `0.20` to `0.71`).
- **Epoch-level CV vs. patient-level inference:** Reported CV metrics are computed per epoch; at inference time, the web application aggregates epoch predictions into a single recording-level outcome.
- **Fixed acquisition requirements:** Reference models require the 19 specified 10–20 EEG channels sampled at 128 Hz.

---

## Documentación en español

EEGScope es una aplicación web desarrollada como Trabajo de Fin de Grado en Ingeniería Informática en la Universidad de Burgos. Permite trabajar con señales EEG y comparar modelos de Machine Learning y Deep Learning para clasificarlas como TDAH o Control.

El repositorio incluye la aplicación, los scripts de investigación, los resultados experimentales y enlaces a las fuentes consultadas.

**[Página del proyecto](https://eegscope.dev) · [Aplicación web](https://app.eegscope.dev)**

Es un prototipo académico sin validación clínica. La versión publicada depende de que el equipo que aloja los servicios esté encendido y conectado.

## Funcionalidades

- Registro e inicio de sesión, con acceso a los recursos de cada usuario.
- Carga, análisis y reutilización de datasets en CSV.
- Configuración y entrenamiento de modelos ML y DL.
- Historial de experimentos con parámetros, métricas y resultados.
- Predicción sobre el registro de un paciente con modelos propios o de referencia.
- Análisis y entrenamientos en segundo plano, sin bloquear la navegación.

El flujo habitual es **cargar datos → entrenar → consultar resultados → utilizar el modelo**. También se puede predecir con un modelo de referencia sin entrenar uno propio.

## Instalación local

Necesitas **Git y Docker con Docker Compose**, con soporte para contenedores Linux. No hace falta instalar Python ni Node.js por separado para ejecutar la aplicación con Docker.

### 1. Descargar el proyecto

```bash
git clone https://github.com/adrianJG11/eeg-adhd-clasificacion.git
cd eeg-adhd-clasificacion
```

### 2. Configurar el entorno

Copia `.env.example` a `.env`:

```powershell
# PowerShell
Copy-Item .env.example .env
```

```bash
# Linux o macOS
cp .env.example .env
```

Edita `.env` y configura:

- `POSTGRES_PASSWORD`: sustituye `cambiame` por una contraseña propia.
- `JWT_SECRET_KEY`: introduce una clave aleatoria de al menos 32 caracteres.

No publiques `.env` ni sus claves. `CLOUDFLARE_TUNNEL_TOKEN` puede quedar vacío para la ejecución local.

### 3. Iniciar la aplicación

Con Docker en ejecución:

```bash
docker compose up --build -d
```

La primera construcción necesita conexión a Internet y puede tardar varios minutos. Docker inicia los servicios y aplica las migraciones de la base de datos.

- **Aplicación:** http://localhost:5173
- **Documentación de la API:** http://localhost:8000/docs

Abre la aplicación y crea una cuenta para comenzar.

Para consultar el estado y los mensajes de los servicios:

```bash
docker compose ps
docker compose logs --tail=100 backend worker
```

Para detenerlos conservando los volúmenes de datos:

```bash
docker compose down
```

## Datos y modelos

### Dataset

Los experimentos utilizan la copia del [EEG Dataset for ADHD disponible en Kaggle](https://www.kaggle.com/datasets/danizo/eeg-dataset-for-adhd), cuyo conjunto original procede de [IEEE DataPort](https://ieee-dataport.org/open-access/eeg-data-adhd-control-children).

El CSV preparado para los experimentos **no está incluido en el repositorio**. Los scripts esperan encontrarlo en `data/adhdata.csv`; desde la aplicación se carga mediante la interfaz.

La carga de datasets de entrenamiento admite también un **ZIP con un único CSV**, sin contraseña, de hasta 512 MiB descomprimido. El servidor guarda el CSV original y conserva su hash, de modo que subirlo comprimido no duplica el dataset. En el despliegue público, el archivo enviado también debe respetar el límite de subida del proxy; comprimir `adhdata.csv` reduce su tamaño de unos 267 MB a 46 MB. La predicción individual sigue utilizando CSV.

### Formato de entrada

El CSV de entrenamiento debe estar separado por comas. Cada fila representa una muestra temporal y contiene valores numéricos para estos 19 canales:

```text
Fp1,Fp2,F3,F4,C3,C4,P3,P4,O1,O2,F7,F8,T7,T8,P7,P8,Fz,Cz,Pz
```

También debe incluir:

| Columna | Contenido |
|---|---|
| `ID` | Identificador del sujeto. |
| `Class` | `ADHD` o `Control`; también se aceptan `1` y `0`, respectivamente. |

Las muestras deben conservar su orden temporal y cada sujeto debe tener una única clase. Se necesitan sujetos de ambas clases suficientes para las particiones configuradas.

Para **predicción**, se carga el registro de un único paciente con los canales requeridos por el modelo. Los datos deben ser compatibles con su configuración; los modelos de referencia utilizan **128 Hz**.

### Modelos

El repositorio incluye modelos de referencia y sus metadatos en `models/ml/` y `models/dl/`.

Los modelos entrenados desde la aplicación se guardan por separado en el volumen Docker `trained_models`. PostgreSQL conserva sus metadatos y su relación con el experimento.

## Evaluación experimental

La validación mantiene separados los sujetos de entrenamiento y prueba: las ventanas de una misma persona no aparecen en ambos grupos.

- **ML:** validación cruzada mediante `StratifiedGroupKFold`.
- **DL:** particiones externas por sujeto y validación interna por sujeto para la parada temprana y la elección del umbral.

Las métricas experimentales se calculan **por ventana** y se resumen mediante la media y la desviación típica entre particiones. En inferencia, la aplicación combina las predicciones de las ventanas para clasificar el registro del paciente.

ML y DL utilizan distintas configuraciones de ventanas y preprocesamiento. Las diferencias de rendimiento no pueden atribuirse únicamente al modelo, ni generalizarse sin una evaluación con datos externos.

## Scripts de investigación

Para ejecutarlos fuera de Docker necesitas **Python 3.13, uv y el CSV preparado**. Ejecuta los comandos desde la raíz del repositorio.

Instalar dependencias:

```bash
uv sync --locked --no-build
```

Entrenar y evaluar:

```bash
uv run --locked --no-build python -m scripts.train_ml
uv run --locked --no-build python -m scripts.train_dl
```

Exportar los modelos finales a partir de las configuraciones seleccionadas:

```bash
uv run --locked --no-build python -m scripts.export_model
uv run --locked --no-build python -m scripts.export_model_dl
```

La exportación puede sustituir los modelos de referencia existentes.

Con el modelo ML y sus metadatos disponibles, calcular la importancia por permutación:

```bash
uv run --locked --no-build python -m scripts.feature_importance
uv run --locked --no-build python -m scripts.feature_importance_xgboost
```

Los análisis utilizan datos de prueba separados por sujeto. Los resultados se guardan en `results/` y las gráficas en `Figuras/`.

## Pruebas y calidad

Las pruebas cubren procesamiento EEG, particiones por sujeto, autenticación, permisos, servicios y endpoints de la API.

Comprobaciones de Python:

```bash
uv sync --locked --no-build
uv run --locked --no-build ruff check backend scripts tests
uv run --locked --no-build pytest -m "not slow" --cov --cov-report=term --cov-report=xml
```

Comprobaciones del frontend, con Node.js 22 y npm:

```bash
cd frontend
npm ci --ignore-scripts
npm run typecheck
npm run lint
npm run build
```

GitHub Actions ejecuta estas comprobaciones y SonarQube Cloud analiza el código. La cobertura publicada corresponde al código Python incluido en la medición, no al frontend.

## Tecnologías y estructura

**Backend:** Python, FastAPI, SQLAlchemy, Alembic y PostgreSQL.  
**Frontend:** React, TypeScript y Vite.  
**Procesamiento y modelos:** NumPy, pandas, SciPy, scikit-learn, XGBoost y TensorFlow/Keras.  
**Ejecución:** Docker Compose, Celery, Redis, Caddy y Cloudflare.

```text
backend/      API, autenticación, recursos y tareas en segundo plano.
frontend/     Interfaz web.
landing/      Página de presentación.
alembic/      Migraciones de la base de datos.
scripts/      Procesamiento, entrenamiento y análisis experimental.
models/       Modelos de referencia y metadatos.
results/      Configuraciones y resultados experimentales.
Figuras/      Gráficas de los experimentos.
notebooks/    Pruebas exploratorias.
tests/        Pruebas unitarias y de integración.
docs/         Fuentes consultadas y documentación complementaria.
```

## Autor y licencia

Desarrollado por **Adrián Jiménez García** como Trabajo de Fin de Grado en la Universidad de Burgos.
El código propio se distribuye bajo la [licencia MIT](LICENSE). Los datasets y las dependencias mantienen sus respectivas licencias y condiciones de uso.
