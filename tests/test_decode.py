import csv
import math

import numpy as np
import pytest

from src import config as C
from src.decode import (BOS, LM_ALPHABET, CharLM, _apply_key, _lm_context,
                        _to_symbol_stream, beam_decode, decode_labels,
                        train_lm_from_sessions)

LETTERS = list("abcdefghijklmnopqrstuvwxyz")
CLASSES = LETTERS + ["space", "backspace", "enter", "shift"]


def probs_for(peaks, classes=CLASSES):
    """One row per peak from {key: probability}; the rest is spread uniformly."""
    col = {c: i for i, c in enumerate(classes)}
    out = np.zeros((len(peaks), len(classes)))
    for i, given in enumerate(peaks):
        out[i] = (1.0 - sum(given.values())) / (len(classes) - len(given))
        for k, p in given.items():
            out[i, col[k]] = p
    return out


def test_to_symbol_stream_normalises():
    assert _to_symbol_stream("Hello, World!\n42 ok") == "hello world ok"
    assert _to_symbol_stream("...") == ""


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5])
def test_default_weights_shape_and_sum(order):
    lm = CharLM(order)
    assert len(lm.weights) == order + 1
    assert lm.weights.sum() == pytest.approx(1.0)


def test_bad_order_and_bad_weights():
    with pytest.raises(ValueError):
        CharLM(0)
    with pytest.raises(ValueError):
        CharLM(3).set_weights([1, 1])


def test_unfitted_lm_is_finite_and_uniform():
    lm = CharLM(3)
    vals = {lm.logprob(c, (BOS, BOS)) for c in LM_ALPHABET}
    assert len(vals) == 1 and all(math.isfinite(v) for v in vals)
    assert math.isfinite(lm.logprob("?", ()))   # out-of-alphabet symbol


def test_seen_context_distribution_sums_to_one():
    lm = CharLM(3).fit_text("abc abd abc")
    s = sum(lm.prob(c, ("a", "b")) for c in LM_ALPHABET)
    assert s == pytest.approx(1.0)


def test_lm_context_stops_at_newline_and_pads():
    node = None
    for k in ["a", "b", "enter", "c"]:
        node = _apply_key(node, k)
    assert _lm_context(node, 3) == (BOS, BOS, "c")
    node = _apply_key(node, "backspace")
    assert _lm_context(node, 2) == (BOS, BOS)


def test_beam_decode_empty_and_length():
    lm = CharLM(3).fit_text("casa masa")
    assert beam_decode(np.zeros((0, len(CLASSES))), CLASSES, lm) == []
    probs = probs_for([{"c": 0.9}, {"a": 0.9}, {"s": 0.9}, {"a": 0.9}])
    out = beam_decode(probs, CLASSES, lm)
    assert len(out) == 4 and set(out) <= set(CLASSES)


def test_beam_decode_single_peak_single_class():
    lm = CharLM(3).fit_text("aaaa")
    assert beam_decode(np.array([[1.0]]), ["a"], lm) == ["a"]


def test_beam_decode_fixes_substitution_from_context():
    lm = CharLM(3).fit_text("casa " * 50)
    probs = probs_for([{"c": 0.9}, {"a": 0.9}, {"d": 0.5, "s": 0.4}, {"a": 0.9}])
    assert beam_decode(probs, CLASSES, lm, lam=1.0) == list("casa")


def test_decode_labels_keeps_forced_label_reachable():
    class M:
        classes_ = np.array(CLASSES)
    lm = CharLM(3).fit_text("ab ab ab")
    probs = probs_for([{"a": 0.9}, {"b": 0.9}])
    out = decode_labels(M(), probs, ["a", "b"], lm, topk=1)
    assert out == ["a", "b"]


def test_train_lm_from_final_text_and_from_labels(tmp_path):
    s1 = tmp_path / "s1"
    s1.mkdir()
    with open(s1 / "final_text.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["line", "start_sec", "end_sec", "text"])
        w.writerow([1, "0.1", "0.5", "zzz zzz"])
    s2 = tmp_path / "s2"
    s2.mkdir()
    (s2 / "labels.csv").write_text("timestamp_sec,key\n0.1,Q\n0.2,x\n0.3,backspace\n0.4,q\n")
    lm = train_lm_from_sessions([s1, s2])
    assert lm.prob("z", (BOS, BOS)) > lm.prob("a", (BOS, BOS))
    # labels path: "Q x <bs> q" -> "qq" ; normalize_key lowercases
    assert lm.prob("q", (BOS, "q")) > lm.prob("x", (BOS, "q"))


def test_none_class_is_never_emitted_as_a_key():
    # models trained with `prepare --with-none` have a `_none` column; it is not a key
    classes = LETTERS + ["space", C.NONE_LABEL]
    lm = CharLM(3).fit_text("the quick brown fox " * 20)
    probs = probs_for([{"q": 0.6, C.NONE_LABEL: 0.3}], classes)
    assert C.NONE_LABEL not in beam_decode(probs, classes, lm, lam=0.6)
    # even when `_none` is the only top-k candidate (and the forced label)
    probs = probs_for([{C.NONE_LABEL: 0.7, "q": 0.2}], classes)
    assert beam_decode(probs, classes, lm, topk=1, force_labels=[C.NONE_LABEL]) == ["q"]
