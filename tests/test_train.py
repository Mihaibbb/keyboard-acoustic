import numpy as np
import pytest
from sklearn.model_selection import train_test_split
from src.train import save_processed, load_processed, train_model
from src.features import extract_features_batch, FEAT_DIM
from src import config as C

def test_train_synthetic_two_classes(tmp_path):
    rng = np.random.default_rng(0)
    n = 20
    sr = C.SR
    t = np.arange(4410) / sr
    Xa = (rng.normal(0, 0.1, (n, 4410)) +
          0.5 * np.sin(2 * np.pi * 500 * t)).astype(np.float32)
    Xb = (rng.normal(0, 0.1, (n, 4410)) +
          0.5 * np.sin(2 * np.pi * 2000 * t)).astype(np.float32)
    X = np.vstack([Xa, Xb])
    y = np.array(["a"] * n + ["b"] * n)

    path = tmp_path / "proc"
    save_processed(path, X, y)
    X2, y2 = load_processed(path)
    assert np.array_equal(X, X2) and np.array_equal(y, y2)

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = train_model(extract_features_batch(Xtr), ytr)
    assert model.score(extract_features_batch(Xte), yte) >= 0.9

def test_shift_windows_and_augmentation():
    from src.train import shift_windows, augment_time_shifts
    X = np.arange(12, dtype=np.float32).reshape(2, 6)
    assert np.array_equal(shift_windows(X, 2)[0], [0, 0, 0, 1, 2, 3])
    assert np.array_equal(shift_windows(X, -2)[0], [2, 3, 4, 5, 0, 0])
    assert shift_windows(X, 0) is X
    y = np.array(["a", "b"])
    Xa, ya = augment_time_shifts(X, y, shift=1)
    assert Xa.shape == (6, 6) and list(ya) == ["a", "b"] * 3
    assert np.array_equal(Xa[2:4], X)          # originalul rămâne în set
    Xn, yn = augment_time_shifts(X, y, shift=0)
    assert Xn is X and yn is y

def test_train_model_stamps_signal_config():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (10, FEAT_DIM)).astype(np.float32)
    y = np.array(["a", "b"] * 5)
    model = train_model(X, y, probability=False)
    assert model.signal_config_ == C.signal_signature()

def test_processed_signal_config_roundtrip_and_mismatch(tmp_path):
    import json
    X = np.zeros((3, C.WINDOW_SAMPLES), dtype=np.float32)
    y = np.array(["a", "b", "a"])
    save_processed(tmp_path / "ok", X, y)
    X2, y2 = load_processed(tmp_path / "ok")
    assert np.array_equal(X, X2) and np.array_equal(y, y2)

    # Ferestre făcute cu altă configurație (80ms): eroare, nu rezultate greșite.
    other = dict(C.signal_signature(), window_samples=3528)
    (tmp_path / "bad").mkdir()
    np.savez_compressed(tmp_path / "bad" / "windows.npz", X=np.zeros((3, 3528)), y=y,
                        signal_config=np.array(json.dumps(other)))
    with pytest.raises(ValueError, match="window_samples"):
        load_processed(tmp_path / "bad")

    # windows.npz vechi (doar X, y) cu altă lungime: merge, dar avertizează.
    (tmp_path / "legacy").mkdir()
    np.savez_compressed(tmp_path / "legacy" / "windows.npz", X=np.zeros((3, 3528)), y=y)
    with pytest.warns(UserWarning):
        X3, _ = load_processed(tmp_path / "legacy")
    assert X3.shape == (3, 3528)


def _mel_feats(n=400, seed=0):
    from src.features import extract_mel_features_batch
    rng = np.random.default_rng(seed)
    return extract_mel_features_batch(rng.normal(0, 0.1, (n, C.WINDOW_SAMPLES)).astype(np.float32))


def test_augment_mel_eq_adds_a_smooth_gain_curve_per_example():
    from src.train import augment_mel_eq
    from src.features import N_MELS, MEL_DIM
    F = _mel_feats()
    G = augment_mel_eq(F, rms_db=4.0, seed=1)
    assert G.shape == F.shape == (400, MEL_DIM) and G.dtype == np.float32
    # Aceeași normalizare ca features-urile reale: maxim 0 dB, podea -80 dB.
    assert np.allclose(G.max(axis=1), 0.0) and G.min() >= -80.0
    # Curba e aceeași pe toate cadrele unui exemplu și diferă între exemple.
    d = (G - F).reshape(len(F), N_MELS, -1)
    d = d - d.mean(axis=1, keepdims=True)        # renormalizarea la maxim mută tot cu o constantă
    assert np.allclose(d, d[:, :, :1], atol=1e-3)
    curves = d[:, :, 0]
    assert not np.allclose(curves[0], curves[1], atol=0.5)
    # ... e netedă (benzile vecine diferă puțin) și are amplitudinea cerută.
    assert np.abs(np.diff(curves, axis=1)).max() < 2.0
    assert 3.4 < np.sqrt((curves ** 2).mean()) < 4.6


def test_augment_mel_eq_is_reproducible_and_can_be_turned_off():
    from src.train import augment_mel_eq
    F = _mel_feats(20)
    assert np.array_equal(augment_mel_eq(F, seed=3), augment_mel_eq(F, seed=3))
    assert not np.array_equal(augment_mel_eq(F, seed=3), augment_mel_eq(F, seed=4))
    assert augment_mel_eq(F, rms_db=0) is F
    assert len(augment_mel_eq(F[:0])) == 0
    with pytest.raises(ValueError):              # rezumat MFCC (120 coloane), nu log-mel
        augment_mel_eq(np.zeros((3, 120), np.float32))
