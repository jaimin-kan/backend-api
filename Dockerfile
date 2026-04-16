FROM python:3.12-slim

# System dependencies (Linux equivalents of Windows openslide/ and vips/ folders)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libopenslide-dev \
    libvips-dev \
    libvips-tools \
    build-essential \
    default-jre \
    gcc \
    make \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Upgrade pip + set trusted hosts globally for corporate proxy/firewall
RUN pip install --no-cache-dir --upgrade pip
RUN pip config set global.trusted-host "pypi.org files.pythonhosted.org download.pytorch.org"

# Step 1: Core dependencies
RUN pip install --no-cache-dir \
    Flask==3.1.3 waitress==3.0.2 loguru==0.7.3 PyYAML==6.0.3 watchdog==6.0.0 \
    pandas==3.0.1 scipy==1.17.1 Pillow==12.1.1 tifffile==2026.3.3 \
    ImageIO==2.37.3 tqdm==4.67.3 imutils==0.5.4 pyvips==3.1.1 \
    openslide-python==1.4.3 scikit-image==0.26.0 scikit-learn==1.8.0 \
    shapely==2.1.2 tensorflow==2.21.0 keras==3.13.2 h5py==3.14.0 \
    kornia==0.8.2 simpleitk==2.5.3 lxml==6.0.2 rich==14.3.3 \
    semver==3.0.4 psutil==7.2.2 requests==2.33.0 colorama==0.4.6 \
    pydantic==2.12.5 xsdata==26.2 matplotlib pqdm einops

# Step 2: PyTorch CPU (install regular torch since +cpu variant needs pytorch CDN with SSL issues)
RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0

# Step 3: Valis (without dependencies) + its runtime deps
RUN pip install --no-cache-dir valis-wsi==1.2.0 --no-deps && \
    pip install --no-cache-dir \
    beautifulsoup4==4.14.3 colour-science==0.4.7 fastcluster==1.3.0 \
    jpype1==1.6.0 scyjava==1.12.4 weightedstats==0.4.1 \
    ome-types==0.6.3 aicspylibczi==3.3.1

# Step 4: Slideflow + smac (no deps) + runtime deps
RUN pip install --no-cache-dir slideflow --no-deps && \
    pip install --no-cache-dir smac --no-deps && \
    pip install --no-cache-dir \
    tabulate fpdf2 crc32c gdown glfw pyopengl pyperclip parameterized \
    saliency seaborn rasterio triangle pyarrow tensorboard zarr \
    umap-learn ConfigSpace imgui opencv-python-headless

# Step 5: Compatibility fixes (order matters)
RUN pip install --no-cache-dir fastcluster && \
    pip install --no-cache-dir \
    opencv-contrib-python-headless==4.9.0.80 \
    opencv-python-headless==4.9.0.80 && \
    pip install --no-cache-dir numpy==1.26.4 --no-deps

# Copy source code
COPY api/ ./api/

# Graph segmentation (optional - only needed for PyHIST pipeline, not current workflow)
# RUN cd api/src/graph_segmentation && make clean 2>/dev/null; make && cd /app

# Create required directories
RUN mkdir -p api/logs api/tmp api/res

WORKDIR /app/api

EXPOSE 5001

CMD ["python", "run_api.py"]
