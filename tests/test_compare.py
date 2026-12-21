import csv
import math
import warnings

import numpy as np
import pytest
import soundfile as sf

from src import config as C
from src.compare import MISSED, _segments, _text, compare_session, edit_distance
from src.decode import CharLM
from src.features import extract_features_batch
from src.lexdecode import Lexicon
from src.prepare import prepare_sessions
from src.synth import synth_session
from src.train import load_processed, train_model


class StubDetector:
    """Press probability ``p`` for every peak (two columns, like the real detector)."""
    classes_ = np.array([0, 1])

    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 1 - self.p), np.full(n, self.p)])


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(42)
    keys = ["a", "s", "d"]
    for s in range(3):
        presses, t = [], 0.3
        for _ in range(20):
            presses.append((keys[rng.integers(len(keys))], round(t, 3)))
            t += 0.3
        synth_session(raw / f"session_{s:02d}", presses, total_dur=t + 0.3)
    return raw


@pytest.fixture(scope="module")
def svm_model(dataset, tmp_path_factory):
    proc = tmp_path_factory.mktemp("proc")
    prepare_sessions(dataset, proc, verbose=False)
    X, y = load_processed(proc)
    return train_model(extract_features_batch(X), y)


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "abc") == 0

def test_text_keeps_missed_marker_and_applies_backspace():
    assert _text(["a", MISSED, "x", "backspace", "space", "b"]) == f"a{MISSED} b"

def test_segments_split_after_enter():
    assert _segments(["a", "enter", "b", "c"]) == [[0, 1], [2, 3]]


def test_compare_on_silent_recording_does_not_crash(tmp_path, svm_model):
    s = tmp_path / "mute"
    s.mkdir()
    sf.write(s / "audio.wav", np.zeros(C.SR, dtype=np.float32), C.SR)
    (s / "labels.csv").write_text("timestamp_sec,key\n0.5,a\n")
    r = compare_session(svm_model, s, tmp_path / "o")
    assert r["peaks"] == 0 and r["detected"] == 0
    assert r["char_acc_blind"] == 0.0 and r["char_acc_known_times"] == 0.0
    assert math.isnan(r["key_acc"])
    assert (tmp_path / "o" / "predicted_text.csv").exists()


def test_compare_with_no_text_in_labels_gives_a_number(dataset, svm_model, tmp_path):
    # labels.csv with only modifier keys: no character to score, no 0/0 warning
    s = tmp_path / "mods"
    s.mkdir()
    (s / "audio.wav").write_bytes((sorted(dataset.iterdir())[0] / "audio.wav").read_bytes())
    (s / "labels.csv").write_text("timestamp_sec,key\n0.3,shift\n0.6,shift\n")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r = compare_session(svm_model, s, tmp_path / "o")
    for k in ("key_acc", "char_acc_known_times", "char_acc_blind"):
        assert isinstance(r[k], float) and math.isnan(r[k])
    assert "nan" not in (tmp_path / "o" / "text_vs_model.txt").read_text()


@pytest.fixture(scope="module")
def session(dataset):
    return sorted(dataset.iterdir())[0]


def test_compare_default_path_without_lm(svm_model, session, tmp_path):
    r = compare_session(svm_model, session, tmp_path / "out")
    assert r["labels"] == 20 and r["detected"] >= 18
    assert 0.0 <= r["char_acc_blind"] <= 1.0 and 0.0 <= r["key_acc"] <= 1.0
    for f in ("keys_vs_pred.csv", "predicted_text.csv", "text_vs_model.txt"):
        assert (tmp_path / "out" / f).exists()
    with open(tmp_path / "out" / "keys_vs_pred.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 20
    assert {row["status"] for row in rows} <= {"corect", "greșit", "nedetectat",
                                               "clasă_necunoscută"}


def test_compare_with_lm_and_detector(svm_model, session, tmp_path):
    lm = CharLM(3).fit_text("asd sad dad " * 20)
    r = compare_session(svm_model, session, tmp_path / "o", lm=lm, detector=StubDetector(0.9))
    assert 0.0 <= r["char_acc_blind"] <= 1.0


def test_compare_marks_unknown_class_and_undetected(tmp_path, svm_model):
    # 'g' is not a class of the model; a label with no audio click -> 'nedetectat'
    s = tmp_path / "s"
    synth_session(s, [("a", 0.3), ("g", 0.6), ("s", 0.9)], total_dur=2.0)
    with open(s / "labels.csv", "a", newline="") as f:
        csv.writer(f).writerow(["1.5000", "d"])
    compare_session(svm_model, s, tmp_path / "o")
    with open(tmp_path / "o" / "keys_vs_pred.csv", newline="") as f:
        status = [r["status"] for r in csv.DictReader(f)]
    assert status[1] == "clasă_necunoscută" and status[3] == "nedetectat"


def test_doubtful_peaks_are_dropped_without_a_lexicon(svm_model, session, tmp_path):
    r = compare_session(svm_model, session, tmp_path / "o", detector=StubDetector(0.1))
    assert r["rows"] and all(row[7] == "" for row in r["rows"])
    assert r["char_acc_blind"] == 0.0


def test_lexicon_sees_doubtful_peaks_with_their_press_probability(svm_model, session,
                                                                  tmp_path, monkeypatch):
    # the lexicon decoder weighs press probabilities itself: the default threshold
    # is lexdecode.PRESS_THRESHOLD (0.05), and each kept peak's p is passed on
    calls = []

    def fake_lexicon_decode(probs, classes, lexicon, **kw):
        calls.append(kw)
        return [str(k) for k in kw["force_labels"]]

    monkeypatch.setattr("src.lexdecode.lexicon_decode", fake_lexicon_decode)
    lexicon = Lexicon({"sad": 5.0, "dad": 5.0, "as": 5.0, "add": 5.0, "a": 5.0})
    r = compare_session(svm_model, session, tmp_path / "o", detector=StubDetector(0.1),
                        lexicon=lexicon)
    assert calls and any(row[7] for row in r["rows"])
    for kw in calls:
        assert kw["press_prob"] is not None
        np.testing.assert_allclose(kw["press_prob"], np.full(len(kw["force_labels"]), 0.1))
