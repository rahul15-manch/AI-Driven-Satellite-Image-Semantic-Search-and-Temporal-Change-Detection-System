#!/usr/bin/env bash
# Render Build Script for AI-Driven Satellite Image Semantic Search & Change Detection System
set -o errexit

echo "================================================================================"
echo "Starting Render Deployment Build: Satellite AI System (CPU-Optimized)"
echo "================================================================================"

# 1. Upgrade pip, setuptools, wheel
python -m pip install --upgrade pip setuptools wheel

# 2. Install CPU-only PyTorch first to prevent downloading 2GB+ CUDA wheels
echo "==> Installing CPU-only PyTorch (lightweight footprint)..."
python -m pip install --no-cache-dir torch>=2.0.0 --index-url https://download.pytorch.org/whl/cpu

# 3. Install remaining production dependencies
echo "==> Installing project dependencies from requirements.txt..."
python -m pip install --no-cache-dir -r requirements.txt

# 4. Pre-cache CLIP model weights into deterministic project directory
echo "==> Pre-caching CLIP model weights into deterministic cache directory..."
export HF_HOME="${PWD}/experiments/cache/huggingface"
export TRANSFORMERS_CACHE="${PWD}/experiments/cache/huggingface"
python scripts/cache_clip_model.py --cache-dir "${PWD}/experiments/cache/huggingface"

# 5. Verification check
echo "==> Verifying core dependencies and offline CLIP availability..."
python -c "import torch, faiss, fastapi, uvicorn; from src.semantic_search.clip_model import CLIPRetriever; r = CLIPRetriever(); print(f'Verification SUCCESS: PyTorch {torch.__version__} (CPU: {not torch.cuda.is_available()}) | CLIP Cached OK')"

echo "================================================================================"
echo "Render Build Completed Successfully!"
echo "================================================================================"
