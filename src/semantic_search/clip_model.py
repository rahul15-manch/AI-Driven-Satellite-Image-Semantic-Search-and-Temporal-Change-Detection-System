"""CLIP Vision-Language Model Wrapper for Zero-Shot Cross-Modal Retrieval (Method A2).

Provides CPU-only image and text embedding extraction with mandatory L2 normalization.
Wraps Hugging Face transformers CLIPModel and CLIPProcessor.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union
import numpy as np
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor
from utils.config_loader import get_project_root

logger = logging.getLogger(__name__)

PINNED_CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def get_default_hf_cache_dir() -> Path:
    """Returns the deterministic project-level Hugging Face cache directory."""
    env_cache = os.environ.get("HF_HOME") or os.environ.get("TRANSFORMERS_CACHE")
    if env_cache:
        return Path(env_cache)
    return get_project_root() / "experiments" / "cache" / "huggingface"


def load_clip_model(
    model_name: str = "openai/clip-vit-base-patch32",
    device: str = "cpu",
    revision: str = PINNED_CLIP_REVISION,
    cache_dir: Optional[Path | str] = None,
) -> Tuple[CLIPModel, CLIPProcessor]:
    """Loads a pretrained CLIP model and processor strictly forced onto CPU.

    Implements an offline-first caching strategy:
    1. Attempts to load from deterministic local cache (local_files_only=True) using pinned revision.
    2. If missing and online download is enabled, downloads and warns.
    3. If missing and offline mode is strictly required, raises an informative actionable error.

    Args:
        model_name: HuggingFace model identifier.
        device: Target execution device. Must be 'cpu' for M4 research integrity.
        revision: Pinned commit hash ensuring reproducible inference.
        cache_dir: Deterministic cache directory path.

    Returns:
        Tuple of (CLIPModel, CLIPProcessor).
    """
    if device.lower() != "cpu":
        logger.warning(
            f"Requested device '{device}' overrides CPU constraint. Forcing 'cpu' for M4 evaluation integrity."
        )
        device = "cpu"

    hf_cache = Path(cache_dir) if cache_dir is not None else get_default_hf_cache_dir()
    logger.info(f"Loading CLIP model '{model_name}' (rev: {revision[:8]}) from {hf_cache} on CPU")
    print(f"[CLIP Model Loader] Device: CPU (Model: {model_name}, Revision: {revision[:8]}, Cache: {hf_cache})")

    model = None
    processor = None

    # Step 1: Attempt offline loading from pre-cached files
    if hf_cache.exists():
        try:
            model = CLIPModel.from_pretrained(
                model_name,
                revision=revision,
                cache_dir=str(hf_cache),
                local_files_only=True,
            )
            processor = CLIPProcessor.from_pretrained(
                model_name,
                revision=revision,
                cache_dir=str(hf_cache),
                local_files_only=True,
            )
            logger.info("Successfully loaded CLIP model and processor from local cache without network call.")
        except Exception as offline_err:
            logger.debug(f"Offline cache load missed or incomplete: {offline_err}")

    # Step 2: Fallback to online loading if offline failed and online downloads are permitted
    if model is None or processor is None:
        allow_online = os.environ.get("ALLOW_ONLINE_MODEL_DOWNLOAD", "1").strip().lower() in ("1", "true", "yes")
        if allow_online:
            logger.warning(
                f"CLIP model not found in offline cache at '{hf_cache}'. Initiating runtime download from Hugging Face..."
            )
            try:
                model = CLIPModel.from_pretrained(
                    model_name,
                    revision=revision,
                    cache_dir=str(hf_cache),
                    local_files_only=False,
                )
                processor = CLIPProcessor.from_pretrained(
                    model_name,
                    revision=revision,
                    cache_dir=str(hf_cache),
                    local_files_only=False,
                )
            except Exception as dl_err:
                raise RuntimeError(
                    f"Failed downloading CLIP model from Hugging Face: {dl_err}. "
                    f"Please run 'python scripts/cache_clip_model.py' to pre-populate '{hf_cache}'."
                ) from dl_err
        else:
            raise RuntimeError(
                f"Required CLIP model artifacts not found in pre-downloaded cache at '{hf_cache}'. "
                "Online runtime downloads are disabled in strict production mode. "
                "Run 'python scripts/cache_clip_model.py' during build to pre-populate cache."
            )

    model.to(device)
    model.eval()

    return model, processor


class CLIPRetriever:
    """Encapsulates image and text encoding using CLIP ViT-B/32 on CPU."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str = "cpu",
        batch_size: int = 32,
        revision: str = PINNED_CLIP_REVISION,
        cache_dir: Optional[Path | str] = None,
    ) -> None:
        """Initializes CLIPRetriever.

        Args:
            model_name: Model identifier string.
            device: Execution device (forced to 'cpu').
            batch_size: Batch size for image and text forward passes.
            revision: Pinned Hugging Face model revision.
            cache_dir: Optional override for HF cache directory.
        """
        self.device = "cpu"
        self.batch_size = batch_size
        self.model_name = model_name
        self.revision = revision
        self.cache_dir = cache_dir
        self.model, self.processor = load_clip_model(
            model_name=model_name,
            device=self.device,
            revision=self.revision,
            cache_dir=self.cache_dir,
        )

    def encode_images(
        self,
        image_inputs: Sequence[Union[Path, str, Image.Image]],
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """Extracts L2-normalized image embeddings for a sequence of image paths or PIL Images.

        Args:
            image_inputs: Sequence of file paths or PIL Image objects.
            batch_size: Optional batch size override.

        Returns:
            Float32 array of shape (N, 512) where each row vector has unit L2 norm.
        """
        bs = batch_size or self.batch_size
        all_embeddings: List[np.ndarray] = []

        total_images = len(image_inputs)
        logger.info(f"Encoding {total_images} images in batches of {bs} on CPU...")

        for start_idx in range(0, total_images, bs):
            batch_items = image_inputs[start_idx : start_idx + bs]
            pil_images: List[Image.Image] = []

            for item in batch_items:
                if isinstance(item, (str, Path)):
                    with Image.open(item) as img:
                        pil_images.append(img.convert("RGB"))
                elif isinstance(item, Image.Image):
                    pil_images.append(item.convert("RGB"))
                else:
                    raise TypeError(f"Unsupported image input type: {type(item)}")

            # Preprocess and tokenize
            inputs = self.processor(images=pil_images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                features = self.model.get_image_features(**inputs)
                if not isinstance(features, torch.Tensor):
                    if hasattr(features, "image_embeds") and features.image_embeds is not None:
                        features = features.image_embeds
                    elif hasattr(features, "pooler_output") and features.pooler_output is not None:
                        features = features.pooler_output
                # L2 normalize
                features = features / torch.norm(features, p=2, dim=-1, keepdim=True)
                all_embeddings.append(features.cpu().numpy().astype(np.float32))

        embeddings = np.vstack(all_embeddings)
        return embeddings

    def encode_text(
        self,
        texts: Sequence[str],
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """Extracts L2-normalized text embeddings for a sequence of query strings.

        Args:
            texts: Sequence of natural-language text queries.
            batch_size: Optional batch size override.

        Returns:
            Float32 array of shape (N, 512) with unit L2 norm.
        """
        bs = batch_size or self.batch_size
        all_embeddings: List[np.ndarray] = []

        total_texts = len(texts)

        for start_idx in range(0, total_texts, bs):
            batch_texts = list(texts[start_idx : start_idx + bs])

            inputs = self.processor(
                text=batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                features = self.model.get_text_features(**inputs)
                if not isinstance(features, torch.Tensor):
                    if hasattr(features, "text_embeds") and features.text_embeds is not None:
                        features = features.text_embeds
                    elif hasattr(features, "pooler_output") and features.pooler_output is not None:
                        features = features.pooler_output
                    elif hasattr(features, "last_hidden_state") and features.last_hidden_state is not None:
                        features = features.last_hidden_state[:, 0, :]
                # L2 normalize
                features = features / torch.norm(features, p=2, dim=-1, keepdim=True)
                all_embeddings.append(features.cpu().numpy().astype(np.float32))

        embeddings = np.vstack(all_embeddings)
        return embeddings

    def encode_single_query(self, query: str) -> np.ndarray:
        """Encodes a single query string into a normalized (1, 512) vector."""
        return self.encode_text([query], batch_size=1)
