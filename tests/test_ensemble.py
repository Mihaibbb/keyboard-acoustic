import joblib
import numpy as np
import pytest
from src import config as C


def _mel_xy(n=24, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(C.WINDOW_SAMPLES) / C.SR
    X = np.vstack([rng.normal(0, 0.1, (n, C.WINDOW_SAMPLES)) + np.sin(2 * np.pi * f * t)
                   for f in (500, 2000, 4000)]).astype(np.float32)
    y = np.array(["a"] * n + ["b"] * n + ["c"] * n)
    return X, y


@pytest.fixture(scope="module")
def ensemble_file(tmp_path_factory):
    from src.ensemble import train_ensemble
    from src.features import extract_mel_features_batch
    X, y = _mel_xy()
    d = train_ensemble(extract_mel_features_batch(X), y)
    p = tmp_path_factory.mktemp("ens") / "ens.joblib"
    joblib.dump(d, p)
    return p, X, y


def test_ensemble_load_any_predicts(ensemble_file):
    from src.ensemble import EnsembleClassifier, load_any
    from src.features import features_for, predict_keys
    p, X, y = ensemble_file
    m = load_any(p)
    assert isinstance(m, EnsembleClassifier)
    assert m.feature_kind_ == "mel"
    assert m.signal_config_ == C.signal_signature()
    P = m.predict_proba(features_for(m, X))
    assert P.shape == (len(X), 3) and np.allclose(P.sum(1), 1.0)
    keys, conf = predict_keys(m, features_for(m, X))
    assert (keys == y).mean() >= 0.9 and np.all((conf >= 0) & (conf <= 1))


def test_ensemble_weights_select_member(ensemble_file):
    from src.ensemble import EnsembleClassifier
    from src.features import extract_mel_features_batch
    p, X, _ = ensemble_file
    F = extract_mel_features_batch(X)
    only_svm = EnsembleClassifier(p, weights=(1.0, 0.0, 0.0))
    svm = joblib.load(p)["svm"]
    assert np.allclose(only_svm.predict_proba(F), svm.predict_proba(F))


def test_load_any_returns_plain_model_unchanged(tmp_path):
    from src.ensemble import load_any
    from src.train import train_model
    from src.features import extract_features_batch
    X, y = _mel_xy(8)
    m = train_model(extract_features_batch(X), y)
    joblib.dump(m, tmp_path / "m.joblib")
    assert type(load_any(tmp_path / "m.joblib")) is type(m)


def test_ensemble_honours_saved_feature_kind(tmp_path):
    # train_ensemble salvează feature_kind; un ensemble pe rezumat MFCC nu
    # trebuie să primească features mel (320 coloane în loc de 120).
    from src.ensemble import train_ensemble, load_any
    from src.features import extract_features_batch, features_for, predict_keys
    X, y = _mel_xy()
    joblib.dump(train_ensemble(extract_features_batch(X), y, feature_kind="summary"),
                tmp_path / "e.joblib")
    m = load_any(tmp_path / "e.joblib")
    assert m.feature_kind_ == "summary"
    keys, _ = predict_keys(m, features_for(m, X))
    assert (keys == y).mean() >= 0.9


def test_ensemble_feature_kind_aliases(ensemble_file, tmp_path):
    # ensemble_trio salvează feature_kind="mel320" (nu e o cheie din FEATURE_KINDS).
    from src.ensemble import load_any
    p, _, _ = ensemble_file
    d = joblib.load(p)
    d["feature_kind"] = "mel320"
    joblib.dump(d, tmp_path / "mel320.joblib")
    assert load_any(tmp_path / "mel320.joblib").feature_kind_ == "mel"
    del d["feature_kind"]                  # fișiere vechi, fără cheie: mel
    joblib.dump(d, tmp_path / "old.joblib")
    assert load_any(tmp_path / "old.joblib").feature_kind_ == "mel"
    d["feature_kind"] = "spectru"
    joblib.dump(d, tmp_path / "bad.joblib")
    with pytest.raises(ValueError):
        load_any(tmp_path / "bad.joblib")
