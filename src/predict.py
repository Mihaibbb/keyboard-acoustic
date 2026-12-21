"""Inferență pe un fișier audio nou."""
import librosa
import numpy as np
from . import config as C
from .features import features_for, predict_keys
from .segment import segment_audio

# Vârfuri cu probabilitate de apăsare sub pragul ăsta (detector binar) sunt
# eliberări de tastă / zgomot / voce și se aruncă. Vezi src/detector.py.
PRESS_THRESHOLD = 0.6

def predict_audio(model, audio_path, sr: int = C.SR, detector=None,
                  threshold: float = None, lm=None, lam: float = 0.6,
                  lexicon=None):
    if threshold is None:
        # Decodarea cu lexicon își alege singură vârfurile: prag mult mai jos.
        from .lexdecode import PRESS_THRESHOLD as LEX_THRESHOLD
        threshold = LEX_THRESHOLD if lexicon is not None else PRESS_THRESHOLD
    audio, _ = librosa.load(audio_path, sr=sr, mono=True)
    windows, sample_peaks, _ = segment_audio(audio, sr=sr)
    if windows.shape[0] == 0:
        return []
    feats = features_for(model, windows, sr=sr)
    preds, confs = predict_keys(model, feats)
    peak_t = sample_peaks / sr
    if detector is not None:
        from .detector import press_probability
        press_p = press_probability(detector, windows, peak_t, sr=sr)
    else:
        press_p = np.ones(len(sample_peaks))
    # Vârfurile păstrate (apăsare detectată), în ordinea timpului.
    kept = [i for i in range(len(sample_peaks))
            if str(preds[i]) != C.NONE_LABEL and press_p[i] >= threshold]
    if lexicon is not None and kept:
        return _predict_with_lexicon(model, feats, preds, sample_peaks / sr, press_p,
                                     kept, lexicon, lm, detector is not None)
    keys = {i: str(preds[i]) for i in kept}
    conf_out = {i: float(confs[i]) for i in kept}
    # Cu model de limbaj: recombină întreg fluxul de taste prin beam search
    # (enter resetează contextul intern al LM-ului).
    if lm is not None and kept:
        from .decode import beam_decode
        classes = [str(c) for c in model.classes_]
        proba = model.predict_proba(feats)
        dkeys = beam_decode(proba[kept], classes, lm, lam=lam,
                            force_labels=[preds[i] for i in kept])
        keys = {i: dk for i, dk in zip(kept, dkeys)}
        # Încrederea tastei alese de decodare, nu a etichetei clasificatorului.
        col = {c: j for j, c in enumerate(classes)}
        conf_out = {i: float(proba[i, col[dk]]) for i, dk in zip(kept, dkeys)}
    return [
        {"time_sec": float(sample_peaks[i] / sr), "key": keys[i],
         "confidence": conf_out[i], "press_prob": float(press_p[i])}
        for i in kept
    ]


def _predict_with_lexicon(model, feats, preds, peak_t, press_p, kept, lexicon, lm,
                          has_detector: bool):
    """Decodare la nivel de cuvânt (src/lexdecode.py). Față de calea de mai sus,
    rezultatul nu mai are o tastă per vârf: un vârf poate fi sărit (zgomot), iar o
    tastă poate fi adăugată fără vârf (apăsare ratată de segmentare) — aceea apare
    cu ``inserted=True``, la momentul tastei dinaintea ei și cu încredere 0."""
    from .lexdecode import lexicon_decode
    classes = [str(c) for c in model.classes_]
    col = {c: i for i, c in enumerate(classes)}
    proba = model.predict_proba(feats)[kept]
    pairs = lexicon_decode(proba, classes, lexicon, charlm=lm,
                           press_prob=press_p[kept] if has_detector else None,
                           force_labels=[preds[i] for i in kept], aligned=True)
    out, last_t = [], float(peak_t[kept[0]])
    for j, key in pairs:
        if j < 0:
            out.append({"time_sec": last_t, "key": key, "confidence": 0.0,
                        "press_prob": 0.0, "inserted": True})
            continue
        i = kept[j]
        last_t = float(peak_t[i])
        out.append({"time_sec": last_t, "key": key,
                    "confidence": float(proba[j, col[key]]),
                    "press_prob": float(press_p[i]), "inserted": False})
    return out
