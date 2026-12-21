import numpy as np
import pytest
from src.detector import context_features, train_detector, press_probability
from src.synth import synth_session
from src import config as C

def test_context_features_shape_and_level_sign():
    rng = np.random.default_rng(0)
    windows = rng.normal(0, 1, (5, 200)).astype(np.float32)
    windows[2] *= 8.0                       # vârf mult mai tare
    pt = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    f = context_features(windows, pt)
    assert f.shape == (5, 10)
    assert f[2, 0] == f[:, 0].max()         # nivelul relativ: cel mai tare

def test_context_features_empty():
    assert context_features(np.zeros((0, 200)), np.zeros(0)).shape == (0, 10)

def make_dataset(root, n_sessions=3, n_presses=20, keys=("a", "s", "d"), seed=42,
                 releases=False):
    """Sesiuni sintetice. releases=True adaugă după fiecare apăsare, la 120ms, un
    click neetichetat și mai slab (ca eliberarea tastei): negativele detectorului."""
    rng = np.random.default_rng(seed)
    for s in range(n_sessions):
        path = root / f"session_{s:02d}"
        presses, t = [], 0.3
        for _ in range(n_presses):
            presses.append((keys[rng.integers(len(keys))], round(t, 3)))
            t += 0.3
        synth_session(path, presses, total_dur=t + 0.3)
        if releases:
            import soundfile as sf
            from src.synth import synth_click
            audio, sr = sf.read(path / "audio.wav", dtype="float32")
            for _, tp in presses:
                c = synth_click(4000.0, dur_ms=30.0, amp=0.15, sr=sr)
                st = int((tp + 0.12) * sr)
                audio[st:st + len(c)] += c[: len(audio) - st]
            sf.write(path / "audio.wav", audio, sr)
    return root

def test_detector_scores_presses_above_releases(tmp_path):
    import librosa
    from src.segment import segment_audio
    from src.prepare import read_labels, estimate_offset, match_one_to_one
    raw = make_dataset(tmp_path / "raw", n_sessions=3, n_presses=20, releases=True)
    det, n = train_detector(raw, verbose=False)
    assert n > 0
    assert set(det.classes_) == {0, 1}
    s = sorted(raw.iterdir())[0]
    audio, _ = librosa.load(s / "audio.wav", sr=C.SR)
    win, peaks, _ = segment_audio(audio)
    pt = peaks / C.SR
    pp = press_probability(det, win, pt)
    assert pp.shape == (len(peaks),)
    assert pp.min() >= 0.0 and pp.max() <= 1.0
    lt, _ = read_labels(s / "labels.csv")
    m = match_one_to_one(pt, lt + estimate_offset(pt, lt))
    is_press = np.array([i in m for i in range(len(pt))])
    assert is_press.any() and (~is_press).any()
    assert pp[is_press].mean() > 0.8 and pp[~is_press].mean() < 0.2

def test_train_detector_refuses_single_class(tmp_path):
    # Doar apăsări (niciun vârf neetichetat): un HGB cu o singură clasă ar da
    # ~2e-15 pe coloana 1 și predict/compare ar arunca toate tastele.
    raw = make_dataset(tmp_path / "raw", n_sessions=2, n_presses=10)
    with pytest.raises(RuntimeError):
        train_detector(raw, verbose=False)

def test_press_probability_rejects_single_class_detector():
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(0)
    windows = rng.normal(0, 0.1, (6, C.WINDOW_SAMPLES)).astype(np.float32)
    pt = np.arange(6) * 0.3
    from src.detector import detector_features
    X = detector_features(windows, pt)
    det = HistGradientBoostingClassifier(max_iter=5).fit(X, np.ones(len(X), dtype=int))
    with pytest.raises(ValueError):
        press_probability(det, windows, pt)

def test_press_probability_rejects_other_signal_config(tmp_path):
    import librosa
    from src.segment import segment_audio
    raw = make_dataset(tmp_path / "raw", n_sessions=2, n_presses=10, releases=True)
    det, _ = train_detector(raw, verbose=False)
    assert det.signal_config_ == C.signal_signature()
    audio, _ = librosa.load(raw / "session_00" / "audio.wav", sr=C.SR)
    win, peaks, _ = segment_audio(audio)
    assert press_probability(det, win, peaks / C.SR).shape == (len(peaks),)
    # Detector antrenat pe ferestre de 80ms: aceleași coloane, recall prăbușit.
    det.signal_config_ = dict(det.signal_config_, window_samples=3528)
    with pytest.raises(ValueError, match="window_samples"):
        press_probability(det, win, peaks / C.SR)
