"""Semantic Retrieval module for RSICD cross-modal search."""

import os
from src.semantic_search.bm25 import BM25Retriever

__all__ = ["BM25Retriever"]

if os.environ.get("PRODUCTION_PROFILE", "render_free").strip().lower() != "render_free":
    try:
        from src.semantic_search.clip_model import CLIPRetriever, load_clip_model
        __all__.extend(["CLIPRetriever", "load_clip_model"])
    except ImportError:
        CLIPRetriever = None  # type: ignore
        load_clip_model = None  # type: ignore

    try:
        from src.semantic_search.faiss_index import FAISSFlatIPIndex
        __all__.append("FAISSFlatIPIndex")
    except ImportError:
        FAISSFlatIPIndex = None  # type: ignore

    try:
        from src.semantic_search.prompt_ensembler import PromptEnsembler
        __all__.append("PromptEnsembler")
    except ImportError:
        PromptEnsembler = None  # type: ignore

    try:
        from src.semantic_search.retrieval_evaluator import RetrievalEvaluator, RetrievalMetrics
        __all__.extend(["RetrievalEvaluator", "RetrievalMetrics"])
    except ImportError:
        RetrievalEvaluator = None  # type: ignore
        RetrievalMetrics = None  # type: ignore
