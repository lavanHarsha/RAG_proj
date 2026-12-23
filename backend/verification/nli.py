import json
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from ..config import Settings, load_settings
from ..indexing.embeddings import ModelUnavailable, cpu_session, padded_model_inputs

MODEL_REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"
MODEL_FILES = ("config.json", "tokenizer.json", "onnx/model.onnx")
LABELS = {"contradiction", "entailment", "neutral"}
BATCH_SIZE = 4
Scores = dict[str, float]


class NliUnavailable(ModelUnavailable):
    pass


def model_directory(settings: Settings) -> Path:
    return settings.database_path.parent / "models" / "nli-deberta-v3-small" / MODEL_REVISION


def download_model(settings: Settings) -> Path:
    from huggingface_hub import hf_hub_download

    directory = model_directory(settings)
    for filename in MODEL_FILES:
        hf_hub_download(
            repo_id=settings.nli_model, revision=MODEL_REVISION, filename=filename,
            local_dir=directory, token=False,
        )
    return directory


def label_order(config: dict) -> tuple[str, ...]:
    mapping = config.get("id2label")
    if not isinstance(mapping, dict) or set(mapping) != {"0", "1", "2"}:
        raise NliUnavailable("The NLI model config must declare its three labels in id2label.")
    order = tuple(str(mapping[str(index)]).strip().casefold() for index in range(3))
    if set(order) != LABELS:
        raise NliUnavailable("The NLI model config must identify entailment, contradiction and neutral.")
    return order


def probabilities(logits: np.ndarray, order: tuple[str, ...]) -> list[Scores]:
    if logits.ndim != 2 or logits.shape[1] != len(order) or not np.all(np.isfinite(logits)):
        raise ValueError("The NLI model returned invalid logits")
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    scores = weights / weights.sum(axis=1, keepdims=True)
    return [dict(zip(order, row, strict=True)) for row in scores.tolist()]


class NliModel:
    def __init__(self, directory: Path):
        self.directory = directory

    def require_file(self, filename: str) -> Path:
        path = self.directory / filename
        if not path.is_file():
            raise NliUnavailable("NLI weights are missing. Run python -m backend.verification.nli and retry.")
        return path

    @cached_property
    def config(self) -> dict:
        try:
            return json.loads(self.require_file("config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise NliUnavailable("The NLI model config could not be read.") from exc

    @cached_property
    def labels(self) -> tuple[str, ...]:
        return label_order(self.config)

    @cached_property
    def tokenizer(self) -> Tokenizer:
        tokenizer = Tokenizer.from_file(str(self.require_file("tokenizer.json")))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        return tokenizer

    @cached_property
    def session(self):
        return cpu_session(self.require_file("onnx/model.onnx"))

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[Scores | None]:
        """Score (premise, hypothesis) pairs. Overlong pairs stay unscored."""
        if not pairs:
            return []
        limit = min(512, int(self.config["max_position_embeddings"]))
        labels = self.labels
        results: list[Scores | None] = [None] * len(pairs)
        for start in range(0, len(pairs), BATCH_SIZE):
            encoded = self.tokenizer.encode_batch(list(pairs[start:start + BATCH_SIZE]))
            eligible = [(index, item) for index, item in enumerate(encoded, start) if len(item.ids) <= limit]
            if not eligible:
                continue
            inputs = padded_model_inputs(self.session, self.tokenizer, [item for _, item in eligible])
            logits = self.session.run(["logits"], inputs)[0]
            for (index, _), scores in zip(eligible, probabilities(logits, labels), strict=True):
                results[index] = scores
        return results


if __name__ == "__main__":
    print(download_model(load_settings()))
