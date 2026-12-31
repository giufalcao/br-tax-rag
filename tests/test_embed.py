import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from br_tax_rag.embed import BgeM3, MissingExtra, load_embedder

REVISION = "5617a9f61b028005a4858fdac845db406aefb181"


def fake_libraries(monkeypatch: pytest.MonkeyPatch, mps: bool) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def snapshot_download(repo: str, **kwargs: Any) -> str:
        seen["download"] = {"repo": repo, **kwargs}
        return "/cache/snapshot"

    class SentenceTransformer:
        def __init__(self, path: str, device: str) -> None:
            seen["model"] = (path, device)

        def encode(self, texts: list[str], **kwargs: Any) -> np.ndarray:
            seen["encode"] = kwargs
            return np.ones((len(texts), 2), dtype=np.float64)

    backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps))
    for name, module in (
        ("huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download)),
        ("sentence_transformers", SimpleNamespace(SentenceTransformer=SentenceTransformer)),
        ("torch", SimpleNamespace(backends=backends)),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return seen


@pytest.mark.parametrize(("mps", "device"), [(True, "mps"), (False, "cpu")])
def test_bge_m3_is_pinned_and_takes_no_onnx(
    monkeypatch: pytest.MonkeyPatch, mps: bool, device: str
) -> None:
    seen = fake_libraries(monkeypatch, mps)
    vectors = BgeM3().encode(["a", "b"])
    assert vectors.dtype == np.float32 and vectors.shape == (2, 2)
    assert seen["download"]["repo"] == "BAAI/bge-m3"
    assert seen["download"]["revision"] == REVISION
    patterns = seen["download"]["allow_patterns"]
    assert "pytorch_model.bin" in patterns and "tokenizer.json" in patterns
    assert not any("onnx" in pattern or "*" in pattern for pattern in patterns)
    assert seen["model"] == (str(Path("/cache/snapshot")), device)
    assert seen["encode"]["normalize_embeddings"] is True


def test_without_the_extra_the_message_says_how_to_get_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(MissingExtra, match="uv sync --extra embed"):
        BgeM3()


def test_embedders_are_loaded_by_the_name_an_index_stores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_libraries(monkeypatch, mps=False)
    assert load_embedder("fake").name == "fake"
    assert load_embedder(BgeM3.name).name == f"BAAI/bge-m3@{REVISION}"
    with pytest.raises(ValueError, match="unknown embedder"):
        load_embedder("other")
