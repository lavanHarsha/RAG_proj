import os
from functools import cached_property
from pathlib import Path

import numpy as np
from tokenizers import Encoding, Tokenizer

from ..config import Settings, load_settings
from .chunks import MODEL_LIMIT

MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MODEL_FILES = ("tokenizer.json", "onnx/model.onnx")
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class ModelUnavailable(RuntimeError):
    pass


class ModelInputTooLong(ValueError):
    pass


def cpu_session(path: Path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def padded_model_inputs(session, tokenizer: Tokenizer, encodings: list[Encoding]) -> dict[str, np.ndarray]:
    length = max(len(encoding.ids) for encoding in encodings)
    if length > MODEL_LIMIT:
        raise ModelInputTooLong("Model input exceeds 512 tokens including special tokens")
    shape = (len(encodings), length)
    ids = np.full(shape, tokenizer.token_to_id("[PAD]"), dtype=np.int64)
    attention = np.zeros(shape, dtype=np.int64)
    types = np.zeros(shape, dtype=np.int64)
    for index, encoding in enumerate(encodings):
        count = len(encoding.ids)
        ids[index, :count] = encoding.ids
        attention[index, :count] = encoding.attention_mask
        types[index, :count] = encoding.type_ids
    available = {"input_ids": ids, "attention_mask": attention, "token_type_ids": types}
    return {item.name: available[item.name] for item in session.get_inputs()}


def model_directory(settings: Settings) -> Path:
    return settings.database_path.parent / "models" / "bge-small-en-v1.5" / MODEL_REVISION


def download_model(settings: Settings) -> Path:
    from huggingface_hub import hf_hub_download

    directory = model_directory(settings)
    for filename in MODEL_FILES:
        hf_hub_download(
            repo_id=settings.embedding_model,
            revision=MODEL_REVISION,
            filename=filename,
            local_dir=directory,
            token=False,
        )
    return directory


class BgeEmbedder:
    def __init__(self, directory: Path):
        self.directory = directory

    def require_file(self, name: str) -> Path:
        path = self.directory / name
        if not path.is_file():
            raise ModelUnavailable("BGE model files are missing. Run python -m backend.indexing.embeddings and retry.")
        return path

    @cached_property
    def tokenizer(self) -> Tokenizer:
        tokenizer = Tokenizer.from_file(str(self.require_file("tokenizer.json")))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        return tokenizer

    @cached_property
    def session(self):
        return cpu_session(self.require_file("onnx/model.onnx"))

    def embed_passages(self, passages: list[str]) -> np.ndarray:
        return self._encode(passages)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode([QUERY_INSTRUCTION + query])[0]

    def _encode(self, texts: list[str]) -> np.ndarray:
        encodings = self.tokenizer.encode_batch(texts)
        inputs = padded_model_inputs(self.session, self.tokenizer, encodings)
        hidden = self.session.run(["last_hidden_state"], inputs)[0]
        vectors = hidden[:, 0, :]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)) or np.any(norms == 0):
            raise ValueError("BGE returned an invalid embedding")
        return vectors / norms


if __name__ == "__main__":
    print(download_model(load_settings()))
