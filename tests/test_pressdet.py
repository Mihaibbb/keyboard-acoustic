import csv

import numpy as np
import pytest
import soundfile as sf

from src import config as C
from src import pressdet as P
from src import segment2
from src import unsup as U
from src.segment import bandpass


def _click(freqs, amp, rng, sr=C.SR, dur=0.04):
    t = np.arange(int(sr * dur)) / sr
    wave = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 0.3)) for f in freqs)
    return amp * np.exp(-t * 180.0) * wave / len(freqs)


def _keyboard(seed, n_presses=110, sr=C.SR):
    """A synthetic typist: every press is a loud click followed 90-130 ms later by a
    quieter release click. Returns (audio, press times)."""
    rng = np.random.default_rng(seed)
    keys = [(rng.uniform(400, 1500), rng.uniform(1600, 3200)) for _ in range(5)]
    gaps = rng.uniform(0.22, 0.45, n_presses)
    press_t = 0.5 + np.cumsum(gaps)
    audio = rng.normal(0, 0.002, int((press_t[-1] + 1.0) * sr))
    for t in press_t:
        key = keys[rng.integers(len(keys))]
        for at, amp, freqs in ((t, rng.uniform(0.35, 0.6), key),
                               (t + rng.uniform(0.09, 0.13), rng.uniform(0.08, 0.16),
                                (key[0] * 1.3, key[1] * 0.8))):
            click = _click(freqs, amp, rng)
            start = int(at * sr)
            audio[start:start + len(click)] += click
    return audio.astype(np.float32), press_t


def _prepared(seed):
    audio, press_t = _keyboard(seed)
    _, peaks, filtered = segment2.segment_audio(audio)
    sim = U.xcorr_similarity(U.lowband_windows(filtered, peaks))
    return filtered, peaks, sim, press_t


@pytest.fixture(scope="module")
def trained():
    examples = [P.recording_example(*_prepared(seed)) for seed in (1, 2, 3)]
    detector, oof = P.train(examples, groups=["a", "b", "c"], folds=3)
    return detector, examples, oof


def test_candidate_features_level_and_gaps():
    sr = C.SR
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.002, 3 * sr)
    for at, amp in ((0.5, 0.5), (0.7, 0.05), (1.5, 0.5)):
        click = _click((900.0, 2100.0), amp, rng)
        audio[int(at * sr):int(at * sr) + len(click)] += click
    filtered = bandpass(audio)
    peaks = (np.array([0.5, 0.7, 1.5]) * sr).astype(int)
    feats = P.candidate_features(filtered, peaks)
    assert feats.shape == (3, 2 + 4 * P.NEIGH + 1 + len(P.ENVELOPE))
    level = feats[:, 0]
    assert level[0] > level[1] + 10 and level[2] > level[1] + 10
    assert feats[0, 4] == pytest.approx(0.2, abs=1e-3)        # gap to the next peak
    assert feats[0, 5] == pytest.approx(level[0] - level[1], abs=1e-4)
    assert feats[0, 2] == pytest.approx(P.MAX_GAP)            # no peak before the first
    assert P.candidate_features(filtered, np.zeros(0, int)).shape == (0, feats.shape[1])


def test_drop_auto_repeats_keeps_only_physical_presses():
    press_t = np.array([0.0, 0.5, 0.53, 0.56, 1.0, 1.2])
    press_k = ["a", "b", "b", "b", "A", "b"]
    keep = P.drop_auto_repeats(press_t, press_k, np.array([0.1, 0.9, 1.1]), ["a", "b", "a"])
    assert keep.tolist() == [0, 1, 4, 5]


def test_fit_clock_recovers_offset_and_drift():
    rng = np.random.default_rng(0)
    log_t = np.cumsum(rng.uniform(0.1, 0.4, 900))
    a, b = 1.0 + 45e-6, 3.217
    peaks = np.sort(np.concatenate([a * log_t + b + rng.normal(0, 0.003, len(log_t)),
                                    rng.uniform(0, log_t[-1], 300)]))
    fa, fb = P.fit_clock(peaks, log_t, duration=log_t[-1] + 10)
    mapped = fa * log_t + fb
    assert np.abs(mapped - (a * log_t + b)).max() < 0.004
    assert P.fit_clock(np.zeros(0), log_t, 10.0) == (1.0, 0.0)


def test_anchor_labels_take_the_loudest_peak_in_the_window_one_to_one():
    times = np.array([0.970, 1.000, 1.060, 1.500, 2.000, 2.010])
    level = np.array([20.0, 10.0, 15.0, 12.0, 5.0, 9.0])
    y, match = P.anchor_labels(times, level, np.array([1.0, 2.0, 2.02]))
    assert y.tolist() == [1, 0, 0, 0, 1, 1]          # 0.97 beats 1.00; 1.06 and 1.5 are outside
    assert match == {0: 0, 5: 1, 4: 2} or match == {0: 0, 5: 2, 4: 1}
    assert P.anchor_labels(times, level, np.zeros(0))[0].sum() == 0


def test_event_scores_count_each_press_once():
    times = np.array([1.0, 1.01, 2.0, 3.0])
    pr, rc = P.event_scores(times, np.array([True, True, True, False]), np.array([1.0, 2.0, 3.0]))
    assert pr == pytest.approx(2 / 3) and rc == pytest.approx(2 / 3)
    assert P.event_scores(times, np.zeros(4, bool), np.array([1.0])) == (0.0, 0.0)


def test_lookalike_and_sequence_features_shapes():
    rng = np.random.default_rng(0)
    n = 40
    feats = rng.normal(size=(n, 7)).astype(np.float32)
    sim = rng.uniform(size=(n, n)).astype(np.float32)
    nb = P.lookalikes(sim)
    assert nb.shape == (n, P.K_LOOKALIKE) and not (nb == np.arange(n)[:, None]).any()
    out = P.lookalike_features(feats, np.arange(n) * 0.2, nb)
    assert out.shape == (n, 7 * 3 + 1)
    assert np.allclose(out[:, 7:14], feats[nb].mean(axis=1), atol=1e-6)
    seq = P.sequence_features(rng.uniform(size=n), nb)
    assert seq.shape == (n, 1 + 2 * P.SEQ + 2 + 2 * P.SEQ)
    assert seq[0, 1] == 0.0                                    # nothing before the first peak
    with pytest.raises(ValueError):
        P.lookalikes(sim[:5, :5])


def test_recentre_moves_presses_to_the_energy_maximum_and_merges_doubles():
    sr = C.SR
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.001, 2 * sr)
    for at in (0.5, 1.2):
        click = _click((900.0, 2100.0), 0.5, rng)
        audio[int(at * sr):int(at * sr) + len(click)] += click
    filtered = bandpass(audio)
    peaks = (np.array([0.488, 0.512, 1.19]) * sr).astype(int)
    moved, keep = P.recentre(filtered, peaks)
    assert keep.tolist() == [True, False, True]                # two onsets of one keystroke
    assert abs(moved[0] / sr - 0.5) < 0.008 and abs(moved[2] / sr - 1.2) < 0.008
    assert moved[0] == moved[1]
    empty, none = P.recentre(filtered, np.zeros(0, int))
    assert len(empty) == 0 and len(none) == 0


def test_detector_finds_the_presses_of_an_unseen_keyboard(trained):
    detector, examples, oof = trained
    for example, p in zip(examples, oof):                      # each typist held out in turn
        pr, rc = P.event_scores(example["t"], p > P.THRESHOLD, example["press_t"])
        assert pr > 0.9 and rc > 0.9
    filtered, peaks, sim, press_t = _prepared(9)
    p = detector.probability(filtered, peaks, sim)
    assert p.shape == (len(peaks),)
    pr, rc = P.event_scores(peaks / C.SR, p > P.THRESHOLD, press_t)
    assert pr > 0.9 and rc > 0.9
    assert len(peaks) > 1.6 * len(press_t)                     # the releases were candidates too


def test_training_needs_two_typists_and_both_classes(trained):
    _, examples, _ = trained
    with pytest.raises(ValueError):
        P.train(examples[:1], groups=["a"])
    only_presses = [dict(e, y=np.ones_like(e["y"])) for e in examples[:2]]
    with pytest.raises(ValueError):
        P.train(only_presses, groups=["a", "b"])


def test_detector_refuses_another_signal_configuration_and_other_files(trained, tmp_path):
    import joblib
    detector, _, _ = trained
    path = tmp_path / "det.joblib"
    P.save(detector, path)
    loaded = P.load(path)
    filtered, peaks, sim, _ = _prepared(9)
    assert np.allclose(loaded.probability(filtered, peaks, sim),
                       detector.probability(filtered, peaks, sim))
    loaded.signal_config = dict(loaded.signal_config, n_mels=64)
    with pytest.raises(C.ArtifactMismatchError):
        loaded.probability(filtered, peaks, sim)
    joblib.dump({"not": "a detector"}, path)
    with pytest.raises(C.ArtifactMismatchError):
        P.load(path)


def test_decode_recording_uses_the_detector_on_segment2_peaks(trained, tmp_path, monkeypatch):
    detector, _, _ = trained
    audio, press_t = _keyboard(9, n_presses=260)
    seen = {}

    def fake_decode(sim, word_models, n_clusters=40, seed=0, log=None, **kw):
        seen["n"] = len(sim)
        post = np.full((len(sim), U.N_SYM), 1.0 / U.N_SYM)
        return post, post.copy(), 0.5, next(iter(word_models))

    monkeypatch.setattr(U, "decode_presses", fake_decode)
    lex = tmp_path / "en.txt"
    lex.write_text("the 50\nand 30\ncat 10\n")
    res = U.decode_recording(audio, lexicon_files=[lex], press_detector=detector,
                             press_finder="detector")
    assert res.press_finder == "detector" and seen["n"] == int(res.is_press.sum())
    assert (np.diff(res.peaks[res.is_press]) > 0).all()
    pr, rc = P.event_scores(res.peaks / C.SR, res.is_press, press_t)
    assert pr > 0.9 and rc > 0.9
    with pytest.raises(ValueError):
        U.decode_recording(audio, lexicon_files=[lex], press_finder="detector")
    with pytest.raises(ValueError):
        U.decode_recording(audio, lexicon_files=[lex], press_finder="loudest")


def test_decode_recording_auto_keeps_the_finder_with_the_higher_gain(trained, tmp_path,
                                                                     monkeypatch):
    detector, _, _ = trained
    audio, _ = _keyboard(9, n_presses=260)
    gains = iter([0.2, 0.6, 0.3])                              # heuristic, detector; then heuristic alone
    sizes = []

    def fake_decode(sim, word_models, n_clusters=40, seed=0, log=None, **kw):
        sizes.append(len(sim))
        post = np.full((len(sim), U.N_SYM), 1.0 / U.N_SYM)
        return post, post.copy(), next(gains), next(iter(word_models))

    monkeypatch.setattr(U, "decode_presses", fake_decode)
    monkeypatch.setattr(U, "split_presses",
                        lambda sim, filtered, peaks, *a, **kw: np.arange(len(peaks)) % 2 == 0)
    lex = tmp_path / "en.txt"
    lex.write_text("the 50\nand 30\ncat 10\n")
    res = U.decode_recording(audio, lexicon_files=[lex], press_detector=detector)
    assert len(sizes) == 2 and res.press_finder == "detector"
    assert res.gain_per_key == pytest.approx(0.6) and len(res.posteriors) == sizes[1]
    assert any("heuristic 0.200" in n and "detector 0.600" in n for n in res.notes)
    res = U.decode_recording(audio, lexicon_files=[lex])       # no detector: heuristic only
    assert res.press_finder == "heuristic" and len(sizes) == 3


def _script(name):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _skaid_folder(root, seeds):
    (root / "wav").mkdir(parents=True)
    logs = root / "logs" / "Keystroke Logs"
    logs.mkdir(parents=True)
    for seed in seeds:
        pid = f"qt_{seed:04d}"
        rows = []
        for kind, phase, clock0 in (("email_1", "Phase 1", 1_700_000_000_000),
                                    ("free_form", "Phase 2", 1_700_000_400_000)):
            audio, press_t = _keyboard(seed * 10 + len(kind), n_presses=70)
            sf.write(root / "wav" / f"{pid}_{kind}.wav", audio, C.SR)
            for t in press_t:                  # the log clock starts 0.5 s into the audio
                ms = clock0 + int(round((t - 0.5) * 1000))
                rows.append([pid, ms, "press", "a", phase])
                rows.append([pid, ms + 100, "release", "a", phase])
        with open(logs / f"{pid}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Session ID", "Timestamp (ms)", "Event", "Key", "Phase"])
            w.writerows(rows)
        (logs / f"{pid}_full_text.csv").write_text("Session ID,Text,Phase\n")


def test_training_script_on_a_small_skaid_like_folder(tmp_path, capsys):
    T = _script("train_press_detector")
    root = tmp_path / "skaid"
    _skaid_folder(root, seeds=(1, 2, 3))
    out = tmp_path / "models" / "press_detector.joblib"
    out.parent.mkdir()
    out.write_bytes(b"old")
    T.main(["--skaid", str(root), "--out", str(out), "--jobs", "1", "--exclude", "qt_0003"])
    text = capsys.readouterr().out
    assert "4 înregistrări, 2 persoane" in text and "F1" in text
    assert out.with_name("press_detector_prev.joblib").read_bytes() == b"old"
    detector = P.load(out)
    assert isinstance(detector, P.PressDetector) and "without qt_0003" in detector.trained_on


def test_training_script_clean_errors(tmp_path, capsys):
    T = _script("train_press_detector")
    with pytest.raises(SystemExit) as e:
        T.main(["--skaid", str(tmp_path / "missing")])
    assert e.value.code == 1 and "Eroare" in capsys.readouterr().err
    root = tmp_path / "skaid"
    _skaid_folder(root, seeds=(1,))
    with pytest.raises(SystemExit) as e:
        T.main(["--skaid", str(root), "--eval", str(tmp_path / "nosession")])
    assert e.value.code == 1 and "Eroare" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        T.main(["--skaid", str(root), "--exclude", "qt_9999"])
    assert e.value.code == 1 and "qt_9999" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:                       # one typist is not enough
        T.main(["--skaid", str(root), "--out", str(tmp_path / "m.joblib"), "--jobs", "1"])
    assert e.value.code == 1 and "două persoane" in capsys.readouterr().err


def test_decode_script_detector_errors(tmp_path, capsys):
    import joblib
    D = _script("unsupervised_decode")
    wav = tmp_path / "quiet.wav"
    sf.write(wav, np.zeros(C.SR, dtype=np.float32), C.SR)
    lex = tmp_path / "ro.txt"
    lex.write_text("casa 5\nmasa 3\n", encoding="utf-8")
    base = ["--audio", str(wav), "--lexicon", str(lex)]
    with pytest.raises(SystemExit) as e:
        D.main(base + ["--detector", str(tmp_path / "none.joblib")])
    assert e.value.code == 1 and "train_press_detector" in capsys.readouterr().err
    other = tmp_path / "other.joblib"
    joblib.dump({"not": "a detector"}, other)
    with pytest.raises(SystemExit) as e:
        D.main(base + ["--detector", str(other)])
    assert e.value.code == 1 and "not a press detector" in capsys.readouterr().err
