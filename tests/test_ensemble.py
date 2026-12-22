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


def _train_ensemble_script():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "scripts" / "train_ensemble.py"
    spec = importlib.util.spec_from_file_location("train_ensemble_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_train_ensemble_script_trains_from_processed_folder(tmp_path, capsys):
    # scripts/train_ensemble.py: rețeta lui ensemble_trio, de la windows.npz la model.
    from src.ensemble import load_any
    from src.features import features_for, predict_keys
    from src.train import save_processed
    X, y = _mel_xy()
    Xr = np.vstack([X, X[:3]])                       # o clasă rară, sub --min-samples
    yr = np.concatenate([y, ["rar"] * 3])
    save_processed(tmp_path / "proc", Xr, yr)
    out = tmp_path / "models" / "ens.joblib"
    script = _train_ensemble_script()
    script.main(["--data", str(tmp_path / "proc"), "--out", str(out), "--min-samples", "5"])
    assert f"{3 * len(X)} exemple" in capsys.readouterr().out     # augmentat ×3, fără „rar”
    m = load_any(out)
    assert sorted(m.classes_) == ["a", "b", "c"]
    assert m.signal_config_ == C.signal_signature()
    # Implicit: rețeta modelului curent (augmentare spectrală, 5 MLP-uri).
    saved = joblib.load(out)
    assert saved["eq_db"] == C.AUG_EQ_DB and saved["mlp_bag"] == 5
    keys, _ = predict_keys(m, features_for(m, X))
    assert (keys == y).mean() >= 0.9

    # Un model existent nu se rescrie fără --overwrite (antrenarea reală durează minute).
    before = out.read_bytes()
    with pytest.raises(SystemExit) as e:
        script.main(["--data", str(tmp_path / "proc"), "--out", str(out)])
    assert e.value.code == 1 and out.read_bytes() == before
    assert "--overwrite" in capsys.readouterr().err

    # Prima variantă a modelului: fără augmentare spectrală, un singur MLP.
    out1 = tmp_path / "models" / "v1.joblib"
    script.main(["--data", str(tmp_path / "proc"), "--out", str(out1), "--min-samples", "5",
                 "--eq-db", "0", "--mlp-bag", "1"])
    saved = joblib.load(out1)
    assert saved["eq_db"] == 0.0 and saved["mlp_bag"] == 1


def test_train_ensemble_script_clean_errors(tmp_path, capsys):
    from src.train import save_processed
    script = _train_ensemble_script()
    with pytest.raises(SystemExit) as e:             # folder fără windows.npz
        script.main(["--data", str(tmp_path), "--out", str(tmp_path / "e.joblib")])
    assert e.value.code == 1 and "windows.npz" in capsys.readouterr().err
    X, y = _mel_xy(8)
    save_processed(tmp_path / "proc", X[:8], y[:8])  # o singură clasă
    with pytest.raises(SystemExit) as e:
        script.main(["--data", str(tmp_path / "proc"), "--out", str(tmp_path / "e.joblib"),
                     "--min-samples", "2"])
    assert e.value.code == 1 and not (tmp_path / "e.joblib").exists()


def test_train_ensemble_eq_augment_and_mlp_bag(tmp_path):
    # Rețeta robustă la altă sesiune: SVM + MLP pe features cu augment_mel_eq, HistGB pe
    # cele curate, MLP = vot a mai multor semințe. Fișierul rămâne compatibil cu load_any.
    from sklearn.ensemble import VotingClassifier
    from src.ensemble import load_any, train_ensemble
    from src.features import extract_mel_features_batch, features_for, predict_keys
    from src.train import augment_mel_eq
    X, y = _mel_xy()
    F = extract_mel_features_batch(X)
    d = train_ensemble(F, y, eq_db=4.0, mlp_bag=2)
    assert d["eq_db"] == 4.0 and d["mlp_bag"] == 2
    assert isinstance(d["mlp"], VotingClassifier) and len(d["mlp"].estimators_) == 2
    # SVM-ul a văzut features augmentate, HistGB pe cele curate.
    assert np.allclose(d["svm"][0].mean_, augment_mel_eq(F, rms_db=4.0).mean(0), atol=1e-3)
    assert not np.allclose(d["svm"][0].mean_, F.mean(0), atol=1e-3)
    joblib.dump(d, tmp_path / "e.joblib")
    m = load_any(tmp_path / "e.joblib")
    P = m.predict_proba(features_for(m, X))
    assert P.shape == (len(X), 3) and np.allclose(P.sum(1), 1.0)
    keys, _ = predict_keys(m, features_for(m, X))
    assert (keys == y).mean() >= 0.9
    # Implicit: rețeta veche, fără augmentare și cu un singur MLP.
    d0 = train_ensemble(F, y)
    assert d0["eq_db"] == 0.0 and d0["mlp_bag"] == 1
    assert np.allclose(d0["svm"][0].mean_, F.mean(0), atol=1e-3)


def test_train_ensemble_rejects_bad_options():
    from src.ensemble import train_ensemble
    from src.features import extract_features_batch
    X, y = _mel_xy(8)
    F = extract_features_batch(X)
    with pytest.raises(ValueError):          # augmentarea e definită doar pe log-mel
        train_ensemble(F, y, feature_kind="summary", eq_db=4.0)
    with pytest.raises(ValueError):
        train_ensemble(F, y, feature_kind="summary", mlp_bag=0)
