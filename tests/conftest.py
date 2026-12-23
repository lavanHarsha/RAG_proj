import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.normalizers import BertNormalizer
from tokenizers.pre_tokenizers import BertPreTokenizer
from tokenizers.processors import TemplateProcessing

from backend.indexing import service


@pytest.fixture
def test_tokenizer():
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "word", "first", "second", "policy",
                  "heading", "after", "before", "third", "line", "cafe", ".", "?"]
    tokenizer = Tokenizer(WordPiece({word: i for i, word in enumerate(vocabulary)}, unk_token="[UNK]"))
    tokenizer.normalizer = BertNormalizer(lowercase=True, strip_accents=True)
    tokenizer.pre_tokenizer = BertPreTokenizer()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    return tokenizer


@pytest.fixture
def fake_embedder(test_tokenizer, monkeypatch):
    class FakeEmbedder:
        def __init__(self, directory):
            self.tokenizer = test_tokenizer

        def embed_passages(self, passages):
            assert all(len(self.tokenizer.encode(text).ids) <= 512 for text in passages)
            vectors = np.array([[1.0, len(text) % 7 + 1.0, 2.0] for text in passages], dtype=np.float32)
            return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

        def embed_query(self, query):
            return self.embed_passages([query])[0]

    monkeypatch.setattr(service, "BgeEmbedder", FakeEmbedder)
    return FakeEmbedder
