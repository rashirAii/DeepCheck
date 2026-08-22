# DeepShield AI - Deepfake Detection System (Python / 100% Offline)

![DeepCheck Banner](thumbnail.jpg)

A state-of-the-art, standalone Deepfake Detection System built entirely in Python without relying on external cloud APIs or paid services. It uses an **Ensemble Detection Architecture** combining deep neural network feature classification with computer vision spectral analysis and Error Level Analysis (ELA).

---

## Key Features

- **100% Local & Privacy-First Execution**: Runs locally on CPU or GPU using open-source PyTorch, OpenCV, MediaPipe, scikit-learn, and Flask. Zero external cloud API calls or paid subscriptions required.
- **Multi-Modal Ensemble Detection Engine**:
  1. **PyTorch Spatial Neural Network (`MesoInception4`)**: Convolutional model trained to detect micro-manipulation patterns in face regions.
  2. **2D Fast Fourier Transform (FFT) Spectral Analysis**: Analyzes high-frequency grid artifacts left by generative AI models (GANs, Diffusion models) in the spatial frequency domain.
  3. **Error Level Analysis (ELA)**: Detects differential JPEG re-compression rates and localized pixel manipulation boundaries.
  4. **Facial Boundary & Noise Inconsistency**: Evaluates seam gradient continuity around facial bounding boxes and Laplacian noise variance.
- **Support for Multiple Input Formats**:
  - **Image Analysis**: Processes JPG, PNG, WEBP, and BMP files.
  - **Video Analysis**: Samples keyframes from MP4, AVI, MOV videos and measures temporal flicker across timelines.
  - **Live Webcam Scanning**: Real-time camera stream detection.
- **Web Dashboard & CLI Interface**:
  - Cyberpunk/Dark Glassmorphic Web UI with confidence gauges, visual evidence heatmaps, and downloadable reports.
  - Command Line Interface (`cli.py`) for batch processing directories.
- **Built-in Training Pipeline (`train.py`)**: Script for training/fine-tuning PyTorch models on custom deepfake datasets.

---

## Directory Architecture

```
deepfake_detection_system/
├── app.py                     # Flask Web Application Server
├── cli.py                     # Command Line Interface (Single & Batch Scanning)
├── train.py                   # PyTorch Model Trainer & Synthetic Calibrator
├── requirements.txt           # Dependency Requirements
├── README.md                  # System Documentation
├── core/                      # Detection Engine Core
│   ├── deep_model.py          # PyTorch MesoInception4 Classifier
│   ├── frequency_analyzer.py  # 2D FFT Spectral & Radial Profile Analyzer
│   ├── artifact_analyzer.py   # ELA & Laplacian Noise Variance Analyzer
│   ├── face_detector.py       # Face ROI Localization & Boundary Blending
│   └── pipeline.py            # Master Ensemble Fusion Pipeline
├── utils/                     # Processing Utilities
│   ├── video_processor.py     # Frame Sampler & Temporal Consistency Analyzer
│   └── report_generator.py    # HTML & JSON Report Exporter
├── static/                    # Frontend Assets
│   ├── css/style.css          # Glassmorphic Dark Dashboard Styling
│   ├── js/main.js            # Interactivity, AJAX & Chart.js Controllers
│   └── uploads/               # Uploaded Media Storage
└── templates/
    └── index.html             # Main Dashboard HTML Template
```

---

## Installation & Setup

1. **Verify Prerequisites**:
   Python 3.10+ installed.

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run

### 1. Launching Web Dashboard
Run the Flask server:
```bash
python app.py
```
Open your browser and navigate to: **`http://127.0.0.1:5000`**

### 2. Running Command-Line Tool (CLI)
- **Analyze Single Image**:
  ```bash
  python cli.py --image path/to/sample.jpg
  ```
- **Analyze Video**:
  ```bash
  python cli.py --video path/to/sample.mp4
  ```
- **Batch Scan Directory & Save JSON Report**:
  ```bash
  python cli.py --dir path/to/media_folder/ --output report.json
  ```

### 3. Training / Calibrating Custom PyTorch Model
To train the MesoInception4 model on a dataset structured with `dataset/real` and `dataset/fake` subfolders:
```bash
python train.py --dataset path/to/dataset --epochs 10 --weights models/custom_mesonet.pth
```

---

## Detection Methodology & Scoring Formula

The system computes a weighted composite ensemble score $S_{composite} \in [0, 1]$:

$$S_{composite} = 0.40 \cdot S_{deep} + 0.25 \cdot S_{fft} + 0.20 \cdot S_{ela} + 0.15 \cdot S_{boundary}$$

Where:
- $S_{deep}$: Deep Neural Network fake probability score.
- $S_{fft}$: High-frequency power ratio and spectral anomaly score from 2D FFT magnitude spectrum.
- $S_{ela}$: Error Level Analysis JPEG compression variance score.
- $S_{boundary}$: Face bounding box boundary gradient blending artifact score.

### Decision Classification:
- **`REAL`**: $S_{composite} < 0.40$
- **`SUSPICIOUS`**: $0.40 \le S_{composite} < 0.65$
- **`DEEPFAKE`**: $S_{composite} \ge 0.65$
