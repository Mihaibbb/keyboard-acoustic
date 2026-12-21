"""Antrenare SVM + StandardScaler, salvare și încărcare."""
import json
import warnings
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from . import config as C

def save_processed(path: Path, X: np.ndarray, y: np.ndarray) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    # Configurația ferestrelor, ca șir JSON (tablou 0-d, se citește fără pickle).
    np.savez_compressed(path / "windows.npz", X=X, y=y,
                        signal_config=np.array(json.dumps(C.signal_signature())))

def load_processed(path: Path):
    data = np.load(Path(path) / "windows.npz")
    X, y = data["X"], data["y"]
    current = C.signal_signature()
    if "signal_config" in data.files:
        stored = json.loads(str(data["signal_config"]))
        diff = [k for k in sorted(set(stored) | set(current))
                if stored.get(k) != current.get(k)]
        if diff:
            detalii = ", ".join(f"{k}: fișier={stored.get(k)!r}, curent={current.get(k)!r}"
                                for k in diff)
            raise C.ArtifactMismatchError(
                f"{Path(path) / 'windows.npz'} a fost făcut cu altă "
                f"configurație de semnal decât config.py ({detalii}); "
                "refă-l cu prepare sau readu config.py la valorile lui")
    elif X.ndim == 2 and X.shape[1] != C.WINDOW_SAMPLES:
        # windows.npz vechi (fără signal_config): trebuie să meargă în continuare.
        warnings.warn(f"{Path(path) / 'windows.npz'}: ferestre de {X.shape[1]} "
                      f"eșantioane, config.WINDOW_SAMPLES = {C.WINDOW_SAMPLES}; fișierul "
                      "nu are signal_config, deci configurația nu poate fi verificată",
                      UserWarning, stacklevel=2)
    return X, y

def split(X: np.ndarray, y: np.ndarray, test_size: float = 0.2):
    return train_test_split(X, y, test_size=test_size,
                            random_state=C.SEED, stratify=y)
    
def filter_classes(X, y, min_samples: int = 15):
    from collections import Counter
    counts = Counter(y)
    keep = {k for k, v in counts.items() if v >= min_samples}
    mask = np.array([label in keep for label in y])
    return X[mask], y[mask], counts

def shift_windows(X: np.ndarray, k: int) -> np.ndarray:
    """Decalează ferestrele cu k eșantioane (k>0: mai târziu), completând cu zero."""
    if k == 0:
        return X
    out = np.zeros_like(X)
    if k > 0:
        out[:, k:] = X[:, :-k]
    else:
        out[:, :k] = X[:, -k:]
    return out

def augment_time_shifts(X: np.ndarray, y: np.ndarray,
                        shift: int = C.AUG_SHIFT_SAMPLES):
    """Triplează setul de antrenare: original + decalat cu ±shift eșantioane.
    Doar pentru antrenare; validarea și predicția folosesc ferestrele ca atare."""
    if shift <= 0 or len(X) == 0:
        return X, y
    return (np.concatenate([shift_windows(X, -shift), X, shift_windows(X, shift)]),
            np.tile(y, 3))

def train_model(X_feats: np.ndarray, y: np.ndarray, feature_kind: str = "summary",
                probability: bool = True):
    """SVM RBF pe features standardizate.

    Fără CalibratedClassifierCV: cu cv=3 antrena 3 modele pe câte 2/3 din date
    și alegea eticheta din probabilitățile mediate, ceea ce pierdea câteva
    puncte de acuratețe. probability=True păstrează predict_proba, iar
    eticheta vine din predict (decizia SVM-ului antrenat pe toate datele).
    """
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10.0, gamma="scale", probability=probability,
                    random_state=C.SEED)),
    ])
    model.fit(X_feats, y)
    model.feature_kind_ = feature_kind   # vezi features.features_for
    model.signal_config_ = C.signal_signature()   # vezi features.check_signal
    return model
