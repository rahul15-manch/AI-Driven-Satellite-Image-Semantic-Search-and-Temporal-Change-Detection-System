"""Build-time pre-caching script for CLIP ViT-B/32 model and processor.

Downloads the pinned Hugging Face model revision to a deterministic project cache directory
(experiments/cache/huggingface) to guarantee 100% offline-ready deployment on Render.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

# Project root resolution
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_NAME = "openai/clip-vit-base-patch32"
PINNED_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
DEFAULT_CACHE_DIR = ROOT / "experiments" / "cache" / "huggingface"


def cache_clip_model(cache_dir: Path, revision: str = PINNED_REVISION) -> None:
    """Downloads or synchronizes and verifies CLIP model weights in the target cache directory."""
    print("================================================================================")
    print("Pre-caching CLIP ViT-B/32 Model & Processor for Production Deployment")
    print(f"Model ID:   {MODEL_NAME}")
    print(f"Revision:   {revision}")
    print(f"Cache Dir:  {cache_dir.resolve()}")
    print("================================================================================")

    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["TRANSFORMERS_CACHE"] = str(cache_dir)

    # 1. Check if user already has the model cached locally in ~/.cache/huggingface
    home_cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--openai--clip-vit-base-patch32"
    target_hub_model = cache_dir / "hub" / "models--openai--clip-vit-base-patch32"

    if home_cache.exists() and not (target_hub_model / "snapshots").exists():
        print(f"==> Detected verified local cache at {home_cache}. Synchronizing to project cache...")
        target_hub_model.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copytree(str(home_cache), str(target_hub_model), symlinks=True, dirs_exist_ok=True)
            print("    [SUCCESS] Local cache synchronized successfully.")
        except Exception as e:
            print(f"    [WARN] Cache sync encountered: {e}. Falling back to standard download.")

    from transformers import CLIPModel, CLIPProcessor
    import torch

    print("==> Step 1: Loading & caching CLIPModel weights...")
    model = CLIPModel.from_pretrained(
        MODEL_NAME,
        revision=revision,
        cache_dir=str(cache_dir),
    )
    model.to("cpu")
    model.eval()
    print("    [SUCCESS] Model weights cached and verified on CPU.")

    print("==> Step 2: Loading & caching CLIPProcessor...")
    processor = CLIPProcessor.from_pretrained(
        MODEL_NAME,
        revision=revision,
        cache_dir=str(cache_dir),
    )
    print("    [SUCCESS] Processor and tokenizer configurations cached.")

    print("==> Step 3: Verifying offline loading (local_files_only=True)...")
    offline_model = CLIPModel.from_pretrained(
        MODEL_NAME,
        revision=revision,
        cache_dir=str(cache_dir),
        local_files_only=True,
    )
    offline_processor = CLIPProcessor.from_pretrained(
        MODEL_NAME,
        revision=revision,
        cache_dir=str(cache_dir),
        local_files_only=True,
    )
    offline_model.to("cpu")
    offline_model.eval()

    # Dry-run text encoding
    inputs = offline_processor(text=["satellite view of an airport runway"], return_tensors="pt")
    with torch.no_grad():
        out = offline_model.get_text_features(**inputs)
        text_emb = out[0] if hasattr(out, "ndim") else out
    print(f"    [SUCCESS] Dry-run offline text encoding generated tensor shape: {tuple(text_emb.shape)}")

    # Report cache size
    total_bytes = sum(f.stat().st_size for f in cache_dir.rglob("*") if f.is_file())
    print(f"==> Total pre-cached CLIP disk footprint: {total_bytes / (1024 * 1024):.2f} MB")
    print("================================================================================")
    print("CLIP Model Pre-Caching Complete!")
    print("================================================================================")


def main():
    parser = argparse.ArgumentParser(description="Pre-cache CLIP model for Render deployment")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"Target cache directory (default: {DEFAULT_CACHE_DIR})",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=PINNED_REVISION,
        help=f"Pinned Hugging Face model commit revision (default: {PINNED_REVISION})",
    )
    args = parser.parse_args()
    cache_clip_model(args.cache_dir, revision=args.revision)


if __name__ == "__main__":
    main()
