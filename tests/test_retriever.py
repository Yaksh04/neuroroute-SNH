import json
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from data.ingest import main, read_documents
from neuroroute import retriever
from neuroroute.config import load_config
from neuroroute.retriever import Document, Retriever


class MockEncoder:
    def encode(
        self, sentences: list[str], *, normalize_embeddings: bool
    ) -> NDArray[np.float32]:
        assert normalize_embeddings
        vectors = {
            "Paris is the capital of France.": (1.0, 0.0),
            "The Seine passes through Paris.": (0.6, 0.8),
            "Where is the capital of France?": (1.0, 0.0),
        }
        return np.array(
            [vectors.get(text, (0.0, 1.0)) for text in sentences], dtype=np.float32
        )


def test_ingest_and_load_rank_passages_with_source_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    first = {"id": "unrelated", "text": "Penguins cannot fly."}
    second = {"id": "fr-capital", "text": "Paris is the capital of France."}
    third = {"id": 42, "text": "The Seine passes through Paris."}
    (corpus / "a.jsonl").write_text(json.dumps(first) + "\n", encoding="utf-8")
    (corpus / "b.jsonl").write_text(
        json.dumps(second) + "\n\n" + json.dumps(third) + "\n", encoding="utf-8"
    )

    loaded_models: list[str] = []

    def load_encoder(name: str) -> MockEncoder:
        loaded_models.append(name)
        return MockEncoder()

    index_path = tmp_path / "cache" / "index.npz"
    monkeypatch.setattr(retriever, "_load_encoder", load_encoder)
    monkeypatch.setattr(
        sys,
        "argv",
        ["data/ingest.py", "--corpus", str(corpus), "--index", str(index_path)],
    )
    main()
    index = Retriever.load(index_path)
    expected_model = load_config(env_path=tmp_path / ".env").embedding_model
    assert loaded_models == [expected_model, expected_model]

    hits = index.retrieve("Where is the capital of France?", k=2)
    assert [(text, source) for text, _, source in hits] == [
        (second["text"], "fr-capital"),
        (third["text"], "42"),
    ]
    assert [score for _, score, _ in hits] == pytest.approx([1.0, 0.6])
    assert len(index.retrieve("Where is the capital of France?", k=10)) == 3
    assert index.retrieve("Where is the capital of France?", k=0) == []


def test_long_document_keeps_source_id_on_each_passage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retriever, "_load_encoder", lambda _name: MockEncoder())
    text = " ".join(f"word{i}" for i in range(200))
    index = Retriever.build([Document("chapter", text)], tmp_path / "index.npz")

    hits = index.retrieve("chapter", k=5)

    assert len(hits) == 2
    assert {source for _, _, source in hits} == {"chapter"}
    assert any(passage.startswith("word0 ") for passage, _, _ in hits)
    assert any(passage.endswith(" word199") for passage, _, _ in hits)


@pytest.mark.parametrize(
    "invalid_row", ["{", '{"id":"a","text":" "}', '{"text":"Haystack"}']
)
def test_ingestion_reports_invalid_rows(tmp_path: Path, invalid_row: str) -> None:
    (tmp_path / "broken.jsonl").write_text("\n" + invalid_row, encoding="utf-8")

    with pytest.raises(ValueError, match=r"broken\.jsonl:2"):
        list(read_documents(tmp_path))


def test_empty_corpus_fails_before_loading_encoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        retriever, "_load_encoder", lambda _name: pytest.fail("encoder loaded")
    )
    with pytest.raises(ValueError, match="no passages"):
        Retriever.build(read_documents(tmp_path), tmp_path / "index.npz")
