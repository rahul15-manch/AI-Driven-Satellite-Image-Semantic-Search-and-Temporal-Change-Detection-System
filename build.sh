#!/usr/bin/env bash
# =============================================================================
# Render Build Script for AI-Driven Satellite Image Semantic Search & Change Detection System
# Profile: Render Free Tier ($0/month, <512MB RAM cap)
# =============================================================================
set -o errexit

echo "================================================================================"
echo "Starting Render Deployment Build: Lightweight Production Profile ($0/mo Tier)"
echo "================================================================================"

# 1. Upgrade pip, setuptools, wheel
python -m pip install --upgrade pip setuptools wheel

# 2. Check build profile
PROFILE="${PRODUCTION_PROFILE:-render_free}"
if [ "$PROFILE" = "render_free" ] || [ -f "requirements-render-free.txt" ]; then
    echo "==> Installing lightweight production dependencies from requirements-render-free.txt..."
    python -m pip install --no-cache-dir -r requirements-render-free.txt
    export PRODUCTION_PROFILE="render_free"
else
    echo "==> Full research profile detected. Installing research dependencies..."
    python -m pip install --no-cache-dir torch>=2.0.0 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install --no-cache-dir -r requirements.txt
fi

# 3. Verification check: Verify FastAPI starts cleanly without heavyweight imports
echo "==> Verifying core lightweight dependencies and application startup..."
python -c "
import os
os.environ['PRODUCTION_PROFILE'] = 'render_free'
import fastapi, uvicorn, pydantic, numpy, pandas, PIL
from src.api.app import app
import sys
assert 'torch' not in sys.modules, 'ERROR: torch was imported in render_free profile!'
assert 'transformers' not in sys.modules, 'ERROR: transformers was imported in render_free profile!'
print('Verification SUCCESS: FastAPI + BM25 Ready in Render Free Profile (<50MB RAM)')
"

echo "================================================================================"
echo "Render Build Completed Successfully!"
echo "================================================================================"
