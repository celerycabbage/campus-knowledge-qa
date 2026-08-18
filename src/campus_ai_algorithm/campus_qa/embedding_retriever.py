"""Sentence-transformers embedding retrievers for campus QA demos."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np

from .paths import PROJECT_ROOT
from .schemas import KnowledgeItem, RetrievalCandidate

BGE_SMALL_ZH_MODEL = "BAAI/bge-small-zh-v1.5"
BGE_MIN_TRUSTED_SCORE = 0.50


class EmbeddingRetrieverUnavailable(RuntimeError):
    """Raised when an embedding backend cannot be initialized."""


class BgeSmallZhRetriever:
    """Full-table cosine retriever backed by BAAI/bge-small-zh-v1.5.

    Document embeddings are cached by model and knowledge content hash so a
    normal restart does not have to encode the full knowledge base again.
    """

    model_name = BGE_SMALL_ZH_MODEL
    backend_name = f"sentence_transformers:{BGE_SMALL_ZH_MODEL}"
    min_trusted_score = BGE_MIN_TRUSTED_SCORE

    def __init__(
        self,
        items: list[KnowledgeItem],
        batch_size: int = 32,
        device: str | None = None,
    ):
        if not items:
            raise ValueError("BgeSmallZhRetriever requires knowledge items.")

        self.items = items
        self.batch_size = batch_size
        self.device = device

        hf_home = default_hf_home()
        os.environ.setdefault("HF_HOME", str(hf_home))

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - dependency is optional.
            raise EmbeddingRetrieverUnavailable(
                "sentence-transformers is required for retrieval_mode='bge_only'. "
                "Install the root project dependencies first."
            ) from exc

        model_ref = resolve_local_hf_model(BGE_SMALL_ZH_MODEL, hf_home)
        local_files_only = model_ref != BGE_SMALL_ZH_MODEL
        self.model = SentenceTransformer(
            str(model_ref),
            device=device,
            local_files_only=local_files_only,
        )

        start = time.perf_counter()
        cache_path = embedding_cache_path(items, self.model_name)
        if cache_path.is_file():
            self.doc_embeddings = np.load(cache_path, allow_pickle=False)["embeddings"]
            self.cache_hit = True
        else:
            self.doc_embeddings = self.model.encode(
                [item.retrieval_text for item in items],
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = cache_path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary_path, embeddings=self.doc_embeddings)
            temporary_path.replace(cache_path)
            self.cache_hit = False
        self.embedding_cache_path = cache_path
        self.index_build_ms = round((time.perf_counter() - start) * 1000, 2)

    def retrieve(self, query: str, top_k: int = 20) -> list[RetrievalCandidate]:
        if not query.strip():
            return []

        query_embedding = self.model.encode(
            [query],
            batch_size=1,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        scores = self.doc_embeddings @ query_embedding
        order = scores.argsort()[::-1][:top_k]
        return [
            RetrievalCandidate(
                item=self.items[int(doc_index)],
                score=float(scores[int(doc_index)]),
                rank=rank,
                retriever=self.backend_name,
            )
            for rank, doc_index in enumerate(order, start=1)
        ]


def default_hf_home() -> Path:
    """Return the repo-local Hugging Face cache used by benchmark scripts."""
    return PROJECT_ROOT / ".hf_cache"


def embedding_cache_path(items: list[KnowledgeItem], model_name: str) -> Path:
    digest = hashlib.sha256()
    digest.update(model_name.encode("utf-8"))
    for item in items:
        digest.update(item.knowledge_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(item.retrieval_text.encode("utf-8"))
        digest.update(b"\0")
    return PROJECT_ROOT / ".index_cache" / f"bge-{digest.hexdigest()[:20]}.npz"


def resolve_local_hf_model(model_name: str, hf_home: Path | None = None) -> str | Path:
    """Resolve a Hugging Face model id to a local snapshot when it is cached."""
    cache_home = hf_home or default_hf_home()
    model_dir = cache_home / "hub" / f"models--{model_name.replace('/', '--')}"
    ref_path = model_dir / "refs" / "main"
    snapshots_dir = model_dir / "snapshots"

    if ref_path.exists():
        commit = ref_path.read_text(encoding="utf-8").strip()
        snapshot = snapshots_dir / commit
        if snapshot.exists():
            return snapshot

    if snapshots_dir.exists():
        snapshots = sorted(path for path in snapshots_dir.glob("*") if path.is_dir())
        if snapshots:
            return snapshots[-1]

    return model_name
