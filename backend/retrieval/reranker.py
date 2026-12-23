from functools import cached_property
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from ..config import Settings, load_settings
from ..indexing.embeddings import ModelUnavailable, cpu_session, padded_model_inputs

MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
MODEL_FILES = ("tokenizer.json", "onnx/model.onnx")
MAX_PAIR_TOKENS = 512
BATCH_SIZE = 8


def model_directory(settings: Settings) -> Path:
    return settings.database_path.parent / "models" / "ms-marco-MiniLM-L6-v2" / MODEL_REVISION


def download_model(settings: Settings) -> Path:
    from huggingface_hub import hf_hub_download

    directory = model_directory(settings)
    for filename in MODEL_FILES:
        hf_hub_download(
            repo_id=settings.reranker_model, revision=MODEL_REVISION, filename=filename,
            local_dir=directory, token=False,
        )
    return directory


class CrossEncoder:
    def __init__(self, directory: Path):
        self.directory = directory

    def require_file(self, filename: str) -> Path:
        path = self.directory / filename
        if not path.is_file():
            raise ModelUnavailable(
                "Reranker weights are missing. Run python -m backend.retrieval.reranker and retry."
            )
        return path

    @cached_property
    def tokenizer(self) -> Tokenizer:
        tokenizer = Tokenizer.from_file(str(self.require_file("tokenizer.json")))
        tokenizer.no_padding()
        tokenizer.enable_truncation(max_length=MAX_PAIR_TOKENS, strategy="longest_first")
        return tokenizer

    @cached_property
    def session(self):
        return cpu_session(self.require_file("onnx/model.onnx"))

    def score(self, query: str, passages: list[str]) -> list[float]:
        scores = []
        for start in range(0, len(passages), BATCH_SIZE):
            batch = passages[start:start + BATCH_SIZE]
            encodings = self.tokenizer.encode_batch([(query, passage) for passage in batch])
            inputs = padded_model_inputs(self.session, self.tokenizer, encodings)
            logits = self.session.run(["logits"], inputs)[0].reshape(-1)
            if len(logits) != len(batch) or not np.all(np.isfinite(logits)):
                raise ValueError("The reranker returned invalid scores")
            scores.extend(logits.tolist())
        return scores


if __name__ == "__main__":
    print(download_model(load_settings()))
