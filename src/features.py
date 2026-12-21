"""Extragere MFCC + Δ + ΔΔ, rezumate prin medie și deviație standard."""
import warnings
import numpy as np
import librosa
from . import config as C

FEAT_DIM = C.N_MFCC * 3 * 2  # 120

def _safe_delta(mfcc: np.ndarray):
    """Δ și ΔΔ, cu lățimea limitată la numărul de cadre.

    librosa.feature.delta cere width impar ≤ nr. cadre; fereastra scurtă (25ms)
    dă doar ~5 cadre, iar implicitul width=9 arunca eroare. Sub 3 cadre nu se
    poate estima o pantă, deci Δ devine zero (forma statică rămâne în MFCC)."""
    n = mfcc.shape[1]
    if n < 3:
        z = np.zeros_like(mfcc)
        return z, z
    width = min(9, n if n % 2 else n - 1)
    delta = librosa.feature.delta(mfcc, width=width)
    delta2 = librosa.feature.delta(mfcc, width=width, order=2)
    return delta, delta2

def _check_sr(sr: int) -> None:
    if sr != C.SR:
        raise ValueError(f"rata de eșantionare {sr} Hz diferă de config.SR = {C.SR} Hz; "
                         "ferestrele și features sunt calculate pentru config.SR")

def extract_features(window: np.ndarray, sr: int = C.SR) -> np.ndarray:
    _check_sr(sr)
    if window.size == 0:
        return np.zeros(FEAT_DIM, dtype=np.float32)
    # Normalizare per apăsare: sesiunile au niveluri diferite (gain microfon,
    # distanță), iar MFCC depind de nivel. Contează forma spectrului, nu volumul.
    window = window.astype(np.float32)
    window = window / (np.max(np.abs(window)) + 1e-9)
    mfcc = librosa.feature.mfcc(y=window, sr=sr,
                                 n_mfcc=C.N_MFCC, n_fft=C.N_FFT,
                                 hop_length=C.HOP_LENGTH)
    delta, delta2 = _safe_delta(mfcc)
    feats = np.vstack([mfcc, delta, delta2])
    return np.concatenate([feats.mean(axis=1), feats.std(axis=1)]).astype(np.float32)

def extract_features_batch(windows: np.ndarray, sr: int = C.SR) -> np.ndarray:
    if windows.shape[0] == 0:
        return np.zeros((0, FEAT_DIM), dtype=np.float32)
    return np.stack([extract_features(w, sr) for w in windows])

# --- Spectrogramă log-mel întreagă -------------------------------------------
# Rezumatul de mai sus (medie + deviație în timp) șterge forma în timp a
# apăsării; tastele vecine au spectru mediu aproape identic și diferă mai ales
# prin cum evoluează sunetul în cele 80ms. Aici se păstrează toate cadrele.
N_MELS = 64
MEL_FMIN = 100.0
MEL_FMAX = 10000.0
MEL_FRAMES = 1 + C.WINDOW_SAMPLES // C.HOP_LENGTH
MEL_DIM = N_MELS * MEL_FRAMES

def extract_mel_features(window: np.ndarray, sr: int = C.SR) -> np.ndarray:
    _check_sr(sr)
    if window.size == 0:
        return np.zeros(MEL_DIM, dtype=np.float32)
    window = window.astype(np.float32)
    window = window / (np.max(np.abs(window)) + 1e-9)
    if len(window) != C.WINDOW_SAMPLES:      # dimensiune fixă a vectorului
        window = librosa.util.fix_length(window, size=C.WINDOW_SAMPLES)
    mel = librosa.feature.melspectrogram(y=window, sr=sr, n_fft=C.N_FFT,
                                         hop_length=C.HOP_LENGTH, n_mels=N_MELS,
                                         fmin=MEL_FMIN, fmax=MEL_FMAX)
    return librosa.power_to_db(mel, ref=np.max, top_db=80.0).ravel().astype(np.float32)

def extract_mel_features_batch(windows: np.ndarray, sr: int = C.SR) -> np.ndarray:
    if windows.shape[0] == 0:
        return np.zeros((0, MEL_DIM), dtype=np.float32)
    return np.stack([extract_mel_features(w, sr) for w in windows])

FEATURE_KINDS = {"summary": extract_features_batch, "mel": extract_mel_features_batch}

# Modelele vechi nu au signal_config_: avertismentul apare o singură dată pe proces.
_LEGACY_WARNED = False

def check_signal(model, windows: np.ndarray, truncation_ok: bool = False) -> None:
    """Verifică că modelul (clasificator sau detector) a fost antrenat cu aceeași
    configurație de semnal ca cea curentă (config.signal_signature()) și că
    ferestrele au lungimea pentru care a fost antrenat. MFCC-rezumat dă același
    număr de coloane pentru orice lungime, deci fără verificare un model de 80ms
    ar rula pe ferestre de 25ms fără eroare, cu rezultate greșite."""
    global _LEGACY_WARNED
    current = C.signal_signature()
    stored = getattr(model, "signal_config_", None)
    if stored is None:
        if not _LEGACY_WARNED:
            _LEGACY_WARNED = True
            warnings.warn("modelul nu are signal_config_ (antrenat înainte ca ea să fie "
                          "salvată), deci configurația ferestrei nu poate fi verificată; "
                          "reantrenează-l ca să dispară avertismentul", UserWarning,
                          stacklevel=3)
        expected = current["window_samples"]
    else:
        diff = [k for k in sorted(set(stored) | set(current))
                if stored.get(k) != current.get(k)]
        if diff:
            detalii = ", ".join(f"{k}: model={stored.get(k)!r}, curent={current.get(k)!r}"
                                for k in diff)
            raise C.ArtifactMismatchError(
                "modelul a fost antrenat cu altă configurație de semnal "
                f"decât config.py ({detalii}); reantrenează modelul sau "
                "readu config.py la valorile lui")
        expected = stored["window_samples"]
    if len(windows) and windows.shape[1] != expected:
        msg = (f"ferestrele au {windows.shape[1]} eșantioane, modelul așteaptă "
               f"{expected} (config.WINDOW_SAMPLES)")
        if not truncation_ok:
            raise C.ArtifactMismatchError(msg)
        warnings.warn(msg + "; spectrograma mel le trunchiază/completează",
                      UserWarning, stacklevel=3)

def features_for(model, windows: np.ndarray, sr: int = C.SR) -> np.ndarray:
    """Features în formatul cu care a fost antrenat modelul (cele vechi: rezumat MFCC)."""
    kind = getattr(model, "feature_kind_", "summary")
    check_signal(model, windows, truncation_ok=(kind == "mel"))
    return FEATURE_KINDS[kind](windows, sr)

def predict_keys(model, feats: np.ndarray):
    """(taste, încredere). Eticheta vine din decizia SVM-ului; probabilitățile
    (Platt) pot da alt argmax și sunt puțin mai slabe, deci rămân doar ca încredere."""
    probs = model.predict_proba(feats)
    keys = np.asarray(model.predict(feats)).astype(str)
    col = {str(c): i for i, c in enumerate(model.classes_)}
    conf = probs[np.arange(len(keys)), [col[k] for k in keys]]
    return keys, conf
