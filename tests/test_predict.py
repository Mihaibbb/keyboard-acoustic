import librosa
import numpy as np
import pytest
import soundfile as sf

from src import config as C
from src.decode import CharLM
from src.features import extract_features_batch, features_for
from src.lexdecode import Lexicon
from src.predict import predict_audio
from src.prepare import prepare_sessions
from src.segment import segment_audio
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


LEXICON = Lexicon({"sad": 5.0, "dad": 5.0, "as": 5.0, "add": 5.0, "a": 5.0})


def recording_lexicon_decode(calls, prefix=()):
    """Stand-in for lexdecode.lexicon_decode: records the keyword arguments and
    returns the forced labels (one key per peak), after the pairs in ``prefix``."""
    def fake(probs, classes, lexicon, **kw):
        calls.append(kw)
        pairs = list(prefix) + [(j, str(k)) for j, k in enumerate(kw["force_labels"])]
        return pairs if kw.get("aligned") else [k for _, k in pairs]
    return fake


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


@pytest.fixture(scope="module")
def wav(dataset):
    return sorted(dataset.iterdir())[0] / "audio.wav"


def peak_proba(model, wav):
    audio, _ = librosa.load(wav, sr=C.SR, mono=True)
    windows, peaks, _ = segment_audio(audio, sr=C.SR)
    return peaks / C.SR, model.predict_proba(features_for(model, windows, sr=C.SR))


def test_predict_never_returns_none_label_after_decoding(svm_model, wav):
    # peaks labelled `_none` are dropped before decoding; the decoder must not
    # turn a kept peak back into `_none`
    class WithNone:
        classes_ = np.array(["a", "d", "s", C.NONE_LABEL])
        feature_kind_ = "summary"

        def predict_proba(self, X):
            p = svm_model.predict_proba(X) * 0.65
            return np.column_stack([p, np.full(len(X), 0.35)])

        def predict(self, X):
            return svm_model.predict(X)

    res = predict_audio(WithNone(), wav, lm=CharLM(3).fit_text("asd sad dad " * 20))
    assert res and all(r["key"] != C.NONE_LABEL for r in res)


def test_decoded_key_reports_its_own_confidence(svm_model, wav, monkeypatch):
    classes = [str(c) for c in svm_model.classes_]
    flipped = {}

    def fake_beam_decode(probs, classes_, lm, lam=0.7, force_labels=None, **kw):
        keys = [str(k) for k in force_labels]
        keys[0] = flipped["key"] = next(c for c in classes_ if c != keys[0])
        return keys

    monkeypatch.setattr("src.decode.beam_decode", fake_beam_decode)
    res = predict_audio(svm_model, wav, lm=CharLM(3))
    peak_t, proba = peak_proba(svm_model, wav)
    assert [r["time_sec"] for r in res] == pytest.approx(list(peak_t))
    assert res[0]["key"] == flipped["key"]
    for i, r in enumerate(res):
        assert r["confidence"] == pytest.approx(proba[i, classes.index(r["key"])])


def test_predict_on_digital_silence_returns_empty(tmp_path, svm_model):
    silence = tmp_path / "silence.wav"
    sf.write(silence, np.zeros(C.SR * 2, dtype=np.float32), C.SR)
    assert predict_audio(svm_model, silence) == []


def test_predict_with_detector_threshold_filters(svm_model, wav):
    assert predict_audio(svm_model, wav, detector=StubDetector(0.3)) == []
    kept = predict_audio(svm_model, wav, detector=StubDetector(0.9))
    assert len(kept) >= 15 and all(r["press_prob"] == pytest.approx(0.9) for r in kept)
    # an explicit threshold overrides the default, in both directions
    assert len(predict_audio(svm_model, wav, detector=StubDetector(0.3), threshold=0.2)) >= 15
    assert predict_audio(svm_model, wav, detector=StubDetector(0.9), threshold=0.95) == []


def test_predict_with_char_lm_keeps_one_key_per_peak(svm_model, wav):
    base = predict_audio(svm_model, wav)
    lm = CharLM(3).fit_text("asd sad dad " * 20)
    dec = predict_audio(svm_model, wav, lm=lm)
    assert [r["time_sec"] for r in dec] == [r["time_sec"] for r in base]
    assert all(r["key"] in set(svm_model.classes_) for r in dec)


def test_doubtful_peaks_are_dropped_without_a_lexicon(svm_model, wav):
    assert predict_audio(svm_model, wav, detector=StubDetector(0.1)) == []


def test_lexicon_sees_doubtful_peaks_with_their_press_probability(svm_model, wav,
                                                                  monkeypatch):
    # the lexicon decoder weighs press probabilities itself: the default threshold
    # is lexdecode.PRESS_THRESHOLD (0.05), and each kept peak's p is passed on
    calls = []
    monkeypatch.setattr("src.lexdecode.lexicon_decode", recording_lexicon_decode(calls))
    res = predict_audio(svm_model, wav, detector=StubDetector(0.1), lexicon=LEXICON)
    assert len(res) >= 15 and len(calls) == 1
    assert calls[0]["press_prob"] is not None
    np.testing.assert_allclose(calls[0]["press_prob"], np.full(len(res), 0.1))
    assert all(r["press_prob"] == pytest.approx(0.1) for r in res)


def test_lexicon_without_detector_uses_the_prior(svm_model, wav, monkeypatch):
    calls = []
    monkeypatch.setattr("src.lexdecode.lexicon_decode", recording_lexicon_decode(calls))
    assert predict_audio(svm_model, wav, lexicon=LEXICON)
    assert calls[0]["press_prob"] is None


def test_lexicon_inserted_key_is_marked(svm_model, wav, monkeypatch):
    calls = []
    monkeypatch.setattr("src.lexdecode.lexicon_decode",
                        recording_lexicon_decode(calls, prefix=[(-1, "a")]))
    res = predict_audio(svm_model, wav, detector=StubDetector(0.9), lexicon=LEXICON)
    peak_t, _ = peak_proba(svm_model, wav)
    assert res[0] == {"time_sec": pytest.approx(peak_t[0]), "key": "a", "confidence": 0.0,
                      "press_prob": 0.0, "inserted": True}
    assert res[1]["inserted"] is False and res[1]["time_sec"] == res[0]["time_sec"]
    assert all(not r["inserted"] for r in res[1:])
