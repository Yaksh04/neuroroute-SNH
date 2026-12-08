from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Protocol, Self

import numpy as np
from numpy.typing import NDArray

from .config import ConfigError, load_config

if TYPE_CHECKING:
    from faiss import Index

DEFAULT_INDEX = Path("data/cache/corpus.faiss.npz")
_PASSAGE_WORDS = 128
_PASSAGE_OVERLAP = 16


class _Encoder(Protocol):
    def encode(
        self, sentences: list[str], *, normalize_embeddings: bool
    ) -> NDArray[np.float32]: ...


@dataclass(frozen=True)
class Document:
    source_id: str
    text: str


@dataclass
class Retriever:
    _index: Index
    _passages: list[tuple[str, str]]
    _encoder: _Encoder

    @classmethod
    def build(
        cls, documents: Iterable[Document], index_path: str | Path = DEFAULT_INDEX
    ) -> Self:
        """Embed the corpus and persist the FAISS index with its passage metadata."""
        passages = [
            (passage, document.source_id)
            for document in documents
            for passage in _split_passages(document.text)
        ]
        if not passages:
            raise ValueError("The corpus contains no passages to index")

        model_name = load_config().embedding_model
        if model_name is None:
            raise ConfigError("Set embedding_model in config/models.yaml")
        import faiss

        encoder = _load_encoder(model_name)
        embeddings = _embed(encoder, [text for text, _ in passages])
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        _save_index(Path(index_path), index, passages, model_name)
        return cls(index, passages, encoder)

    @classmethod
    def load(cls, index_path: str | Path = DEFAULT_INDEX) -> Self:
        """Load a locally built index and the encoder used to create it."""
        import faiss

        with np.load(index_path, allow_pickle=False) as archive:
            index = faiss.deserialize_index(archive["index"])
            metadata = json.loads(archive["metadata"].item())
        passages = [(text, source_id) for text, source_id in metadata["passages"]]
        if index.ntotal != len(passages):
            raise ValueError("The index and passage metadata have different counts")
        return cls(index, passages, _load_encoder(metadata["embedding_model"]))

    def retrieve(self, query: str, k: int = 5) -> list[tuple[str, float, str]]:
        """Return (passage, cosine similarity, source ID) in descending score order."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError("k must be a non-negative integer")
        query = query.strip()
        if not query:
            raise ValueError("query must be a non-empty string")
        if k == 0:
            return []

        vector = self.embed_queries([query])
        scores, positions = self._index.search(vector, min(k, len(self._passages)))
        results = []
        for score, position in zip(scores[0], positions[0], strict=True):
            passage, source_id = self._passages[position]
            results.append((passage, float(score), source_id))
        return results

    def embed_queries(self, queries: Sequence[str]) -> NDArray[np.float32]:
        """Encode queries on the model already loaded for the search index."""
        return _embed(self._encoder, [query.strip() for query in queries])


def _load_encoder(model_name: str) -> _Encoder:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def _embed(encoder: _Encoder, passages: list[str]) -> NDArray[np.float32]:
    return np.ascontiguousarray(
        encoder.encode(passages, normalize_embeddings=True), dtype=np.float32
    )


def _split_passages(text: str) -> Iterator[str]:
    words = text.split()
    if len(words) <= _PASSAGE_WORDS:
        if words:
            yield text.strip()
        return

    step = _PASSAGE_WORDS - _PASSAGE_OVERLAP
    for start in range(0, len(words), step):
        stop = start + _PASSAGE_WORDS
        yield " ".join(words[start:stop])
        if stop >= len(words):
            return


def _save_index(
    path: Path, index: Index, passages: list[tuple[str, str]], model_name: str
) -> None:
    import faiss

    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps({"embedding_model": model_name, "passages": passages})
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        with temporary.open("wb") as staged:
            np.savez_compressed(
                staged, index=faiss.serialize_index(index), metadata=metadata
            )
        temporary.replace(path)
