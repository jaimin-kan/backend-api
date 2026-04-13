# PrintMatch Backend API – Setup & Execution Guide

## 📌 Overview

This repository contains the backend API for the PrintMatch software, responsible for image matching, slide processing, and related operations.

---

## 🚀 Getting Started

### 1. Clone the Repository

git clone https://github.com/jaimin-kan/backend-api.git
cd backend-api

---

## 📁 Project Structure

Inside the `api` folder (`backend-api/api`), ensure the following directories exist:

- image_matching
- json2marks
- slide_matching
- cross_detection
- models
- openslide
- l25_v2, l25_v3
- m1h, m1l, m84_v1
- vips
- venv (after setup)

---

## ⚠️ Important Dependency (libvips)

If you encounter:
ModuleNotFoundError: No module named '\_libvips'

Fix:

1. Download vips-dev-8.16
2. Place it inside: backend-api/api/vips/
3. Ensure the path contains: vips-dev-8.16/bin/libvips-42.dll

---

## 🐍 Environment Setup

### 2. Create Virtual Environment (Python 3.12)

cd backend-api
cd api

py -0
py -3.12 -m venv venv
venv\Scripts\activate
python --version

---

## 📦 Install Dependencies

### Upgrade pip

python -m pip install --upgrade pip

---

### Step 1: Install Core Dependencies (excluding valis)

venv\Scripts\python.exe -m pip install Flask==3.1.3 waitress==3.0.2 loguru==0.7.3 PyYAML==6.0.3 watchdog==6.0.0 numpy==2.4.4 pandas==3.0.1 scipy==1.17.1 opencv-python==4.13.0.92 opencv-contrib-python-headless==4.13.0.92 Pillow==12.1.1 tifffile==2026.3.3 ImageIO==2.37.3 tqdm==4.67.3 imutils==0.5.4 pyvips==3.1.1 openslide-python==1.4.3 scikit-image==0.26.0 scikit-learn==1.8.0 shapely==2.1.2 tensorflow==2.21.0 keras==3.13.2 h5py==3.14.0 kornia==0.8.2 simpleitk==2.5.3 lxml==6.0.2 rich==14.3.3 semver==3.0.4 psutil==7.2.2 requests==2.33.0 colorama==0.4.6 pydantic==2.12.5 xsdata==26.2

---

### Step 2: Install PyTorch (CPU)

venv\Scripts\python.exe -m pip install torch==2.11.0+cpu torchvision==0.26.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu

---

### Step 3: Install valis (without dependencies)

venv\Scripts\python.exe -m pip install valis-wsi==1.2.0 --no-deps
venv\Scripts\python.exe -m pip install beautifulsoup4==4.14.3 colour-science==0.4.7 fastcluster==1.3.0 jpype1==1.6.0 scyjava==1.12.4 weightedstats==0.4.1 ome-types==0.6.3 aicspylibczi==3.3.1

pip install matplotlib pqdm einops or

venv\Scripts\python.exe -m pip install matplotlib pqdm einops

---

### Step 4: Install Additional Libraries

Install slideflow and smac without their dependency checks
venv\Scripts\python.exe -m pip install slideflow --no-deps
venv\Scripts\python.exe -m pip install smac --no-deps

Install slideflow's runtime dependencies
venv\Scripts\python.exe -m pip install tabulate fpdf2 crc32c gdown glfw pyopengl pyperclip parameterized saliency seaborn rasterio triangle pyarrow tensorboard zarr umap-learn ConfigSpace imgui opencv-python-headless

---

### Step 5: Compatibility Fixes

Install fastcluster (before numpy downgrade)
venv\Scripts\python.exe -m pip install fastcluster

Downgrade opencv to 4.9 (needed for DAISY_create)
venv\Scripts\python.exe -m pip install opencv-contrib-python-headless==4.9.0.80 opencv-python==4.9.0.80

Downgrade numpy last (needed for opencv 4.9 compatibility)
venv\Scripts\python.exe -m pip install numpy==1.26.4 --no-deps

---

## ▶️ Running the API

cd api
python run_api.py

or

venv\Scripts\python.exe run_api.py

---

## ✅ Expected Output Logs

API Started!
Starting queue worker..
Checking Queue..
Nothing to do..

---

## 🧠 Notes

- Install valis last to avoid dependency conflicts.
- Ensure NumPy and OpenCV versions are compatible.
- Ensure required folders and models are present.
- Optimized for Windows + Python 3.12.

## 🧪 Running via Test Harness (Without UI)

You can execute the backend processing directly using the harness:

```bash
cd backend-api/api
```

### Process all batches (default input folder: PrintMatch/input/)

```bash
python run_backend.py
```

### Process a specific batch

```bash
python run_backend.py --batch batch_001
```

### Use custom input and output folders

```bash
python run_backend.py --input_folder C:/data/slides --output C:/results/
```

### Use custom configuration file

```bash
python run_backend.py --config custom_config.yaml
```
