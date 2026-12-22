"""Soft-voting ensemble classifier: SVM(rbf, proba) + MLP + HistGradientBoosting
on the mel320 log-mel features (same `extract_mel_features` the SVM baseline uses).

Drop-in for the single SVC: exposes `classes_`, `predict`, `predict_proba` and
`feature_kind_ = "mel"`, so it works unchanged with `features.features_for`,
`features.predict_keys`, `compare.py`, `evaluate.py`, `predict.py`.

Model file is a plain dict {"svm","mlp","hgb","classes"} (no custom-class pickle),
so loading only needs this module on the path.
"""
from pathlib import Path
import joblib
import numpy as np
from . import config as C
from .features import FEATURE_KINDS

DEFAULT_PATH = C.MODELS / "ensemble_trio.joblib"


class EnsembleClassifier:
    """Equal-weight soft-vote of svm+mlp+hgb over aligned class-probability columns."""
    feature_kind_ = "mel"

    def __init__(self, path=DEFAULT_PATH, weights=(1.0, 1.0, 1.0)):
        d = joblib.load(Path(path))
        self.members = [("svm", d["svm"], weights[0]),
                        ("mlp", d["mlp"], weights[1]),
                        ("hgb", d["hgb"], weights[2])]
        self.classes_ = np.asarray(d["classes"]).astype(str)
        # Tipul de features salvat de train_ensemble; "mel320" (ensemble_trio) e tot mel.
        fk = str(d.get("feature_kind", "mel"))
        fk = "mel" if fk.startswith("mel") else fk
        if fk not in FEATURE_KINDS:
            raise ValueError(f"feature_kind necunoscut {fk!r} în {path}")
        self.feature_kind_ = fk
        # Fișierele vechi nu au signal_config → features.check_signal avertizează.
        self.signal_config_ = d.get("signal_config")
        self._idx = {nm: [list(np.asarray(m.classes_).astype(str)).index(c)
                          for c in self.classes_] for nm, m, _ in self.members}

    def predict_proba(self, feats):
        P = sum(w * m.predict_proba(feats)[:, self._idx[nm]]
                for nm, m, w in self.members)
        return P / P.sum(1, keepdims=True)

    def predict(self, feats):
        return self.classes_[self.predict_proba(feats).argmax(1)].astype(str)


def train_ensemble(X_feats: np.ndarray, y: np.ndarray, feature_kind: str = "mel",
                   eq_db: float = 0.0, mlp_bag: int = 1):
    """Fit svm(proba)+mlp+hgb on standardized mel features; return a dict to joblib.dump.
    Hyperparameters match the tuned configuration from the classifier sweep.

    eq_db > 0 (mel features only): the SVM and the MLP are fitted on features passed
    through train.augment_mel_eq (a random smooth gain curve per example), which makes
    them tolerate the spectral shift between recording sessions. HistGB stays on the
    clean features: the augmentation costs it about a point.
    mlp_bag > 1: the MLP member is a soft vote of mlp_bag MLPs with different seeds.
    Defaults (0, 1) are the recipe of the first ensemble_trio.joblib; the current one is
    trained by scripts/train_ensemble.py with eq_db=config.AUG_EQ_DB and mlp_bag=5."""
    from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if eq_db > 0 and feature_kind != "mel":
        raise ValueError("eq_db needs mel features (feature_kind='mel'), "
                         f"got {feature_kind!r}")
    if mlp_bag < 1:
        raise ValueError(f"mlp_bag must be >= 1, got {mlp_bag}")

    def make_mlp(seed):
        return Pipeline([("s", StandardScaler()),
                         ("m", MLPClassifier((256, 128), alpha=1e-3, max_iter=200,
                                             batch_size=256, early_stopping=True,
                                             n_iter_no_change=10, random_state=seed))])

    svm = Pipeline([("s", StandardScaler()),
                    ("m", SVC(kernel="rbf", C=10.0, gamma="scale",
                              probability=True, random_state=C.SEED))])
    mlp = make_mlp(C.SEED) if mlp_bag == 1 else VotingClassifier(
        [(f"mlp{i}", make_mlp(C.SEED + i)) for i in range(mlp_bag)], voting="soft")
    hgb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1,
                                         l2_regularization=1.0, random_state=C.SEED)
    X_eq = X_feats
    if eq_db > 0:
        from .train import augment_mel_eq
        X_eq = augment_mel_eq(X_feats, rms_db=eq_db)
    svm.fit(X_eq, y)
    mlp.fit(X_eq, y)
    hgb.fit(X_feats, y)
    classes = np.asarray(sorted(set(y))).astype(str)
    return {"svm": svm, "mlp": mlp, "hgb": hgb, "classes": classes,
            "feature_kind": feature_kind, "signal_config": C.signal_signature(),
            "eq_db": float(eq_db), "mlp_bag": int(mlp_bag)}


def load_ensemble(path=DEFAULT_PATH) -> EnsembleClassifier:
    return EnsembleClassifier(path=path)


# Membrele cheie ale dict-ului salvat de train_ensemble; servesc la detecția
# fișierelor de ensemble vs modelele sklearn obișnuite (un singur SVC etc.).
_ENSEMBLE_KEYS = {"svm", "mlp", "hgb", "classes"}


def load_any(path):
    """Încarcă un model: dacă fișierul e dict-ul ensemble-ului, îl împachetează
    în EnsembleClassifier; altfel întoarce obiectul joblib ca atare (SVC vechi)."""
    obj = joblib.load(Path(path))
    if isinstance(obj, dict) and _ENSEMBLE_KEYS <= set(obj):
        return EnsembleClassifier(path=path)
    return obj
