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
from .features import N_MELS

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

# Ponderile celor 4 cosinusuri din curba de câștig: mai ales înclinare lentă în frecvență.
_EQ_WEIGHTS = np.array([1.5, 1.0, 0.7, 0.5])

def augment_mel_eq(feats: np.ndarray, rms_db: float = C.AUG_EQ_DB,
                   seed: int = C.SEED) -> np.ndarray:
    """Augmentare pe features log-mel (features.extract_mel_features): fiecare
    exemplu primește o curbă netedă aleatoare de câștig peste benzile mel, aceeași
    pe toate cadrele, de rms_db dB RMS. Imită altă poziție a microfonului: între
    sesiuni profilul spectral mediu diferă neted în frecvență, iar un model
    antrenat fără asta pierde câteva puncte pe o sesiune nouă.

    Înlocuiește exemplele (același număr de rânduri), deci nu lungește antrenarea.
    Doar pentru antrenare. rms_db <= 0: întoarce feats neschimbat."""
    if rms_db <= 0 or len(feats) == 0:
        return feats
    n = len(feats)
    if feats.ndim != 2 or feats.shape[1] % N_MELS:
        raise ValueError(f"se așteaptă features log-mel (multiplu de {N_MELS} coloane), "
                         f"primit shape {feats.shape}")
    b = np.arange(N_MELS)
    basis = np.stack([np.cos(np.pi * j * b / (N_MELS - 1)) for j in range(1, 5)], axis=1)
    sigma = _EQ_WEIGHTS * rms_db / np.sqrt(((basis * _EQ_WEIGHTS) ** 2).sum(axis=1).mean())
    rng = np.random.default_rng(seed)
    curves = (rng.standard_normal((n, 4)) * sigma) @ basis.T        # (n, N_MELS)
    mel = feats.reshape(n, N_MELS, -1) + curves[:, :, None]
    # Aceeași normalizare ca extract_mel_features: maximul la 0 dB, podeaua la -80 dB.
    mel = mel - mel.max(axis=(1, 2), keepdims=True)
    return np.maximum(mel, -80.0).reshape(n, -1).astype(np.float32)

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
