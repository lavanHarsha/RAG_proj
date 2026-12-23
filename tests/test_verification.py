from unittest.mock import Mock

import numpy as np
import pytest

from backend.config import Settings
from backend.generation.answer import Sentence, parse_citations
from backend.verification.claims import Claim, EvidenceWindow, atomic_claims, evidence_windows
from backend.verification.nli import NliUnavailable, label_order, probabilities
from backend.verification.verify import ClaimVerifier, classify

CLAIM = "The deadline is Friday."
SUPPORT = "The deadline is Friday."
OPPOSITION = "The deadline is Monday."
NEUTRAL = "The office has a parking lot."
SCORES = {
    "entailment": {"entailment": .95, "contradiction": .02, "neutral": .03},
    "contradiction": {"entailment": .02, "contradiction": .95, "neutral": .03},
    "neutral": {"entailment": .02, "contradiction": .03, "neutral": .95},
}


def window(text, chunk="a", document="doc-a", start=0):
    return EvidenceWindow(chunk, document, text, start, start + len(text))


def verifier():
    ranker = Mock()
    ranker.score.side_effect = lambda claim, windows: [10.0 if "deadline" in text else -2.0 for text in windows]
    current = ClaimVerifier(Settings(), ranker)
    current.model = Mock()
    return current


@pytest.mark.parametrize(("premise", "nli_label", "expected"), [
    (SUPPORT, "entailment", "SUPPORTED"),
    (OPPOSITION, "contradiction", "CONTRADICTED"),
    (NEUTRAL, "neutral", "INSUFFICIENT"),
])
def test_claim_labels_and_premise_hypothesis_order(premise, nli_label, expected):
    current = verifier()
    current.model.predict.return_value = [SCORES[nli_label]]
    result = current.verify(Claim(0, CLAIM, ("a",)), [window(premise)])
    current.model.predict.assert_called_once_with([(premise, CLAIM)])
    assert result["label"] == expected
    assert result["evidence_sentence"] == premise
    assert result["evidence"][0]["scores"] == SCORES[nli_label]
    assert not result["sources_disagree"]


def mixed_verifier():
    current = verifier()
    current.model.predict.side_effect = lambda pairs: [
        SCORES["entailment"] if premise == hypothesis else SCORES["contradiction"]
        for premise, hypothesis in pairs
    ]
    return current


def test_mixed_evidence_shows_both_and_flags_cross_document_disagreement():
    current = mixed_verifier()
    result = current.verify(Claim(0, CLAIM, ("a",)), [window(SUPPORT), window(OPPOSITION, "b", "doc-b")])
    assert result["label"] == "INSUFFICIENT" and result["mixed_evidence"]
    assert result["sources_disagree"]
    assert [item["label"] for item in result["evidence"]] == ["SUPPORTED", "CONTRADICTED"]
    assert [item["text"] for item in result["evidence"]] == [SUPPORT, OPPOSITION]
    assert current.model.predict.call_args_list[-1].args[0] == [(SUPPORT, OPPOSITION), (OPPOSITION, SUPPORT)]


def test_mixed_evidence_alone_does_not_establish_a_disagreement():
    current = mixed_verifier()
    same_document = current.verify(Claim(0, CLAIM, ("a",)), [
        window(SUPPORT), window(OPPOSITION, "b", start=len(SUPPORT) + 1),
    ])
    assert same_document["mixed_evidence"] and not same_document["sources_disagree"]

    scoped_claim = "Before 2025, the deadline is Friday."
    dated = current.verify(Claim(0, scoped_claim, ("a",)), [
        window(scoped_claim), window("After 2025, the deadline is Monday.", "b", "doc-b"),
    ])
    assert dated["mixed_evidence"] and not dated["sources_disagree"]


def test_thresholds_are_strict_and_configurable():
    probabilities_at_limit = {"entailment": .8, "contradiction": .1, "neutral": .1}
    assert classify(probabilities_at_limit, Settings()) == "INSUFFICIENT"
    assert classify(probabilities_at_limit, Settings(nli_entailment_threshold=.75)) == "SUPPORTED"
    assert classify(SCORES["contradiction"], Settings(nli_contradiction_threshold=.97)) == "INSUFFICIENT"


def test_config_label_order_translates_model_logits():
    order = label_order({"id2label": {"0": "Neutral", "1": "CONTRADICTION", "2": "entailment"}})
    (scores,) = probabilities(np.array([[0.1, 0.2, 5.0]]), order)
    assert max(scores, key=scores.__getitem__) == "entailment"
    assert sum(scores.values()) == pytest.approx(1)
    with pytest.raises(NliUnavailable):
        label_order({"id2label": {"0": "LABEL_0", "1": "LABEL_1", "2": "LABEL_2"}})


def test_only_independent_clauses_are_split_and_list_numbers_are_ignored():
    source = parse_citations("1. The fee is $5; the deadline is Friday. [a]\n2. The fee covers labor and parts. [b]", {"a", "b"})
    claims = list(atomic_claims(source))
    assert [claim.text for claim in claims] == ["The fee is $5", "the deadline is Friday.", "The fee covers labor and parts."]
    assert [claim.sentence_index for claim in claims] == [0, 0, 1]
    assert [claim.cited_chunk_ids for claim in claims] == [("a",), ("a",), ("b",)]
    conditional = Sentence("The fee is $5 if you apply early; the fee is $10 otherwise.", ("a",))
    assert len(list(atomic_claims([conditional]))) == 1


def test_evidence_windows_keep_exact_offsets_and_at_most_three_sentences():
    text = "The office is\nopen. The deadline is Friday. The fee is $5. The notice is short."
    rows = [{"chunk_id": "a", "document_id": "doc-a", "char_start": 9, "text": text}]
    windows = evidence_windows(rows)
    assert len(windows) == 9
    assert windows[0].text == "The office is\nopen."
    assert max(item.text.count(".") for item in windows) == 3
    assert all(text[item.char_start - 9:item.char_end - 9] == item.text for item in windows)


def test_top_context_window_does_not_hide_its_supporting_sentence():
    current = verifier()
    context = f"{SUPPORT} {NEUTRAL}"
    current.reranker.score.side_effect = lambda claim, windows: [10.0 if text == context else 5.0 for text in windows]
    current.model.predict.side_effect = lambda pairs: [
        SCORES["entailment"] if premise == SUPPORT else SCORES["neutral"] for premise, _ in pairs
    ]
    result = current.verify(Claim(0, CLAIM, ("a",)), [window(context), window(SUPPORT), window(SUPPORT, "b")])
    current.model.predict.assert_called_once_with([(context, CLAIM), (SUPPORT, CLAIM)])
    assert result["label"] == "SUPPORTED"
    assert result["evidence_sentence"] == SUPPORT
