"""Which peaks of a recording are key presses, on a keyboard never heard before. Experimental.

``unsup.split_presses`` answers this with a heuristic on the recording alone. This module
learns the answer from other keyboards: recordings that come with a keystroke log (the
public SKAID set, see ``scripts/train_press_detector.py``). ``unsup.decode_recording`` uses
it when it is handed a trained detector.

The candidates are the peaks of ``segment2`` (spectral-flux onsets). One keystroke gives
several of them: the finger landing, the key bottoming out, the release ~100 ms later. The
target is one *anchor* per keystroke, the loudest candidate inside a short window around
the logged key-down time; every other candidate is "not a press".

What carries over from one keyboard and recorder to another was measured, and decides the
features:

* Timing and level do. Gaps to the neighbouring peaks, level against them, and the
  loudness envelope from 100 ms before to 300 ms after the peak.
* The spectrum does not. A classifier on log-mel patches tells press from release on
  unseen typists of the training set (AUC 0.97, laptops and desktops alike) and fails on
  recordings made with another recorder (AUC 0.6). It is not used.

Three steps, all on features of the first kind:

1. per-peak features (``candidate_features``);
2. the same features averaged over the peak's lookalikes, its nearest neighbours by
   waveform similarity inside the recording (``lookalike_features``): what usually happens
   around sounds like this one;
3. a second pass that also sees the first-pass log-odds of the peaks before and after it
   in time and of its lookalikes (``sequence_features``).

Measured accuracy is in the README.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config as C
from .prepare import estimate_offset

N_MELS = 40
HOP = 256
NFFT = 1024
ENVELOPE = np.arange(-18, 52, 2)    # pairs of frames around the peak: -105 .. +300 ms
NEIGH = 3                           # peaks before / after, in time
MAX_GAP = 1.0
K_LOOKALIKE = 10
SEQ = 4                             # second pass: first-pass log-odds of this many peaks each side
WINDOW = (-0.050, 0.025)            # a keystroke's sound, relative to its logged key-down time
THRESHOLD = 0.5


# ---- features ---------------------------------------------------------------
def _level_track(filtered: np.ndarray, sr: int) -> np.ndarray:
    """Broadband level per frame, in dB above the recording's background."""
    import librosa
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # empty mel filters above the band-pass
        mel = librosa.feature.melspectrogram(
            y=np.ascontiguousarray(filtered, dtype=np.float32), sr=sr, n_fft=NFFT,
            hop_length=HOP, n_mels=N_MELS, fmin=C.LOWCUT, fmax=C.HIGHCUT, power=2.0)
    db = 10.0 * np.log10(mel + 1e-12)
    return (db - np.median(db, axis=1, keepdims=True)).mean(axis=0)


def candidate_features(filtered: np.ndarray, peaks: np.ndarray, sr: int = C.SR) -> np.ndarray:
    """Per peak: level, level and gap against ``NEIGH`` peaks on each side, local peak rate,
    and the level envelope around it relative to its own level. Column 0 is the level."""
    peaks = np.asarray(peaks, dtype=np.int64)
    n = len(peaks)
    width = 2 + 4 * NEIGH + 1 + len(ENVELOPE)
    if n == 0:
        return np.zeros((0, width), dtype=np.float32)
    track = _level_track(filtered, sr)
    pad = 64
    padded = np.pad(track, pad, mode="edge")
    frame = np.clip(np.round(peaks / HOP).astype(int), 0, len(track) - 1) + pad
    level = padded[frame[:, None] + np.arange(4)[None, :]].max(axis=1)
    at = frame[:, None] + ENVELOPE[None, :]
    envelope = 0.5 * (padded[at] + padded[at + 1]) - level[:, None]
    t = peaks / sr
    cols = [level, level - np.median(level)]
    for k in range(1, NEIGH + 1):
        for sign in (-1, 1):
            idx = np.arange(n) + sign * k
            ok = (idx >= 0) & (idx < n)
            j = np.clip(idx, 0, n - 1)
            gap = np.minimum(np.where(ok, np.abs(t[j] - t), MAX_GAP), MAX_GAP)
            cols += [gap, np.where(ok & (gap < MAX_GAP), level - level[j], 0.0)]
    cols.append((np.searchsorted(t, t + 0.5) - np.searchsorted(t, t - 0.5) - 1).astype(float))
    return np.hstack([np.stack(cols, axis=1), envelope]).astype(np.float32)


def lookalikes(sim: np.ndarray, k: int = K_LOOKALIKE) -> np.ndarray:
    """Indices of each peak's ``k`` most similar other peaks (``unsup.xcorr_similarity``)."""
    from .unsup import _neighbours
    if len(sim) <= k:
        raise ValueError(f"only {len(sim)} peaks; the press detector needs more than {k}")
    return _neighbours(sim, k)


def lookalike_features(feats: np.ndarray, times: np.ndarray, nb: np.ndarray) -> np.ndarray:
    """``feats`` plus their mean and spread over the lookalikes, and how far away in time
    the lookalikes are."""
    around = feats[nb]
    apart = np.log1p(np.abs(times[nb] - times[:, None])).mean(axis=1, keepdims=True)
    return np.hstack([feats, around.mean(axis=1), around.std(axis=1), apart]).astype(np.float32)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-3, 1.0 - 1e-3)
    return np.log(p / (1.0 - p))


def sequence_features(p: np.ndarray, nb: np.ndarray) -> np.ndarray:
    """First-pass log-odds of the peak, of ``SEQ`` peaks before and after it, and of its
    lookalikes and the peaks around them."""
    n = len(p)
    z = _logit(p)
    cols = []
    for offset in list(range(-SEQ, 0)) + list(range(1, SEQ + 1)):
        j = np.arange(n) + offset
        cols.append(np.where((j >= 0) & (j < n), z[np.clip(j, 0, n - 1)], 0.0))
    around = np.stack(cols, axis=1)
    like = z[nb]
    return np.hstack([z[:, None], around, like.mean(axis=1, keepdims=True),
                      like.std(axis=1, keepdims=True), around[nb].mean(axis=1)]).astype(np.float32)


# ---- positions for the decoder ----------------------------------------------
RECENTRE_MS = 25.0


def recentre(filtered: np.ndarray, peaks: np.ndarray,
             half_ms: float = RECENTRE_MS) -> Tuple[np.ndarray, np.ndarray]:
    """Move each press to the maximum of the RMS envelope within ``half_ms`` of it.

    An onset peak sits a few ms off from one press of a key to the next; the energy
    maximum does not, and the waveform comparison of ``unsup`` needs that (nearest
    neighbour of the same key: 0.81 against 0.72 on the project's recordings). Returns
    the new positions and a mask of the presses kept: two that land on the same maximum
    were one keystroke."""
    from .segment import rms_envelope
    peaks = np.asarray(peaks, dtype=np.int64)
    if len(peaks) == 0:
        return peaks, np.zeros(0, dtype=bool)
    env = rms_envelope(np.asarray(filtered, dtype=np.float64))
    half = int(half_ms / 1000.0 * C.SR / C.RMS_HOP)
    out = np.empty(len(peaks), dtype=np.int64)
    for n, p in enumerate(peaks):
        centre = (int(p) - C.RMS_WIN // 2) // C.RMS_HOP
        lo, hi = max(centre - half, 0), min(centre + half + 1, len(env))
        if lo >= hi:
            out[n] = p
            continue
        out[n] = (lo + int(np.argmax(env[lo:hi]))) * C.RMS_HOP + C.RMS_WIN // 2
    keep = np.ones(len(out), dtype=bool)
    keep[1:] = out[1:] > np.maximum.accumulate(out)[:-1]
    return out, keep


# ---- labels from a keystroke log --------------------------------------------
def drop_auto_repeats(press_times: np.ndarray, press_keys: Sequence[str],
                      release_times: np.ndarray, release_keys: Sequence[str]) -> np.ndarray:
    """Indices of the presses that are physical: a key held down logs further presses
    that make no sound."""
    events = sorted([(float(t), 0, str(k).lower(), i)
                     for i, (t, k) in enumerate(zip(press_times, press_keys))] +
                    [(float(t), 1, str(k).lower(), -1)
                     for t, k in zip(release_times, release_keys)])
    down, keep = set(), []
    for _, kind, key, i in events:
        if kind == 1:
            down.discard(key)
        else:
            if key not in down:
                keep.append(i)
            down.add(key)
    return np.array(sorted(keep), dtype=int)


def _nearest_residual(peak_times: np.ndarray, shifted: np.ndarray) -> np.ndarray:
    idx = np.clip(np.searchsorted(peak_times, shifted), 1, len(peak_times) - 1)
    cand = np.stack([peak_times[idx], peak_times[idx - 1]])
    return cand[np.argmin(np.abs(cand - shifted), axis=0), np.arange(len(shifted))] - shifted


def fit_clock(peak_times: np.ndarray, press_times: np.ndarray, duration: float,
              tol: float = C.TOLERANCE_SEC) -> Tuple[float, float]:
    """(a, b) with audio time = a * log time + b.

    The log clock starts at an unknown point of the recording and drifts against the
    sound card (tens of ppm, i.e. tens of ms over ten minutes). The offset comes from the
    correlation of the two impulse trains, the drift from a line through the residuals."""
    peak_times = np.sort(np.asarray(peak_times, dtype=np.float64))
    press_times = np.asarray(press_times, dtype=np.float64)
    if len(peak_times) < 2 or len(press_times) < 2:
        return 1.0, 0.0
    step = 0.01
    shift = -min(0.0, float(press_times.min()))
    n = int((duration + press_times.max() + shift + 20.0) / step) + 2
    a_train, b_train = np.zeros(n), np.zeros(n)
    np.add.at(a_train, np.round(peak_times / step).astype(int), 1.0)
    np.add.at(b_train, np.round((press_times + shift) / step).astype(int), 1.0)
    a_train = np.convolve(a_train, [0.5, 1.0, 0.5], "same")
    size = 1 << int(np.ceil(np.log2(2 * n)))
    corr = np.fft.irfft(np.fft.rfft(a_train, size) * np.conj(np.fft.rfft(b_train, size)), size)
    lag = int(np.argmax(corr))
    if lag > size // 2:
        lag -= size
    b = lag * step - shift
    b += estimate_offset(peak_times, press_times + b, search=0.1, tol=tol)
    a = 1.0
    for _ in range(3):
        resid = _nearest_residual(peak_times, a * press_times + b)
        ok = np.abs(resid) <= tol
        if ok.sum() < 20:
            break
        design = np.stack([press_times[ok], np.ones(int(ok.sum()))], axis=1)
        da, db = np.linalg.lstsq(design, resid[ok], rcond=None)[0]
        a, b = a + float(da), b + float(db)
    return a, b


def _assign(times: np.ndarray, press_times: np.ndarray, order_key, window) -> Dict[int, int]:
    """Greedy one-to-one {peak: press} among the peaks inside each press's window."""
    lo = np.searchsorted(times, press_times + window[0])
    hi = np.searchsorted(times, press_times + window[1], side="right")
    pairs = sorted((order_key(i, j), i, j) for j in range(len(press_times))
                   for i in range(lo[j], hi[j]))
    used_peaks, used_presses, out = set(), set(), {}
    for _, i, j in pairs:
        if i in used_peaks or j in used_presses:
            continue
        used_peaks.add(i)
        used_presses.add(j)
        out[i] = j
    return out


def anchor_labels(times: np.ndarray, level: np.ndarray, press_times: np.ndarray,
                  window: Tuple[float, float] = WINDOW) -> Tuple[np.ndarray, Dict[int, int]]:
    """1 for the anchor of each logged press (the loudest peak in its window), 0 for every
    other peak; and the {peak: press} assignment."""
    times = np.asarray(times, dtype=np.float64)
    press_times = np.asarray(press_times, dtype=np.float64)
    match = _assign(times, press_times,
                    lambda i, j: (-float(level[i]), abs(times[i] - press_times[j])), window)
    y = np.zeros(len(times), dtype=int)
    y[list(match)] = 1
    return y, match


def event_scores(times: np.ndarray, is_press: np.ndarray, press_times: np.ndarray,
                 window: Tuple[float, float] = WINDOW) -> Tuple[float, float]:
    """(precision, recall) of the predicted presses against the logged ones, one to one."""
    picked = np.asarray(times, dtype=np.float64)[np.asarray(is_press, dtype=bool)]
    press_times = np.asarray(press_times, dtype=np.float64)
    if len(press_times) == 0:
        return 0.0, 0.0
    match = _assign(picked, press_times, lambda i, j: abs(picked[i] - press_times[j]), window)
    return len(match) / max(len(picked), 1), len(match) / len(press_times)


# ---- model ------------------------------------------------------------------
def _signature() -> dict:
    return {"sr": C.SR, "lowcut": C.LOWCUT, "highcut": C.HIGHCUT, "n_mels": N_MELS,
            "hop": HOP, "nfft": NFFT, "envelope": ENVELOPE.tolist(), "neigh": NEIGH,
            "k_lookalike": K_LOOKALIKE, "seq": SEQ}


@dataclass
class PressDetector:
    first: object
    second: object
    signal_config: dict = field(default_factory=_signature)
    trained_on: str = ""

    def probability(self, filtered: np.ndarray, peaks: np.ndarray, sim: np.ndarray,
                    sr: int = C.SR) -> np.ndarray:
        """P(press anchor) for ``segment2`` peaks; ``sim`` is their waveform similarity."""
        if self.signal_config != _signature():
            raise C.ArtifactMismatchError(
                "press detector trained with another signal configuration; retrain it "
                "(scripts/train_press_detector.py)")
        peaks = np.asarray(peaks, dtype=np.int64)
        nb = lookalikes(sim)
        feats = lookalike_features(candidate_features(filtered, peaks, sr), peaks / sr, nb)
        p = self.first.predict_proba(feats)[:, 1]
        return self.second.predict_proba(np.hstack([feats, sequence_features(p, nb)]))[:, 1]


def recording_example(filtered: np.ndarray, peaks: np.ndarray, sim: np.ndarray,
                      press_times: np.ndarray, covered: Optional[Tuple[float, float]] = None,
                      sr: int = C.SR) -> dict:
    """Features and labels of one recording. ``press_times`` are in audio time. Peaks
    outside ``covered`` (the stretch of audio the log describes) get the label -1."""
    peaks = np.asarray(peaks, dtype=np.int64)
    times = peaks / sr
    nb = lookalikes(sim)
    base = candidate_features(filtered, peaks, sr)
    y, _ = anchor_labels(times, base[:, 0], press_times)
    if covered is not None:
        y[(times < covered[0]) | (times > covered[1])] = -1
    return {"X": lookalike_features(base, times, nb), "nb": nb, "y": y, "t": times,
            "press_t": np.asarray(press_times, dtype=np.float64)}


def _fit(X: np.ndarray, y: np.ndarray, seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                          random_state=seed).fit(X, y)


def _stack(examples: Sequence[dict], key: str) -> Tuple[np.ndarray, np.ndarray]:
    X = np.vstack([e[key][e["y"] >= 0] for e in examples])
    return X, np.concatenate([e["y"][e["y"] >= 0] for e in examples])


def _fold_ids(groups: Sequence, folds: int) -> np.ndarray:
    names = sorted(set(groups))
    order = np.random.default_rng(0).permutation(len(names))
    fold = {names[g]: i % folds for i, g in enumerate(order)}
    return np.array([fold[g] for g in groups])


def out_of_fold(examples: Sequence[dict], groups: Sequence, folds: int = 5,
                seed: int = C.SEED, key: str = "X") -> List[np.ndarray]:
    """P(press) for every recording from a model that never saw its group (its typist)."""
    n_groups = len(set(groups))
    if n_groups < 2:
        raise ValueError("training needs recordings from at least two typists")
    ids = _fold_ids(groups, min(folds, n_groups))
    out: List[Optional[np.ndarray]] = [None] * len(examples)
    for f in sorted(set(ids.tolist())):
        model = _fit(*_stack([e for e, i in zip(examples, ids) if i != f], key), seed)
        for n, (e, i) in enumerate(zip(examples, ids)):
            if i == f:
                out[n] = model.predict_proba(e[key])[:, 1]
    return out  # type: ignore[return-value]


def train(examples: Sequence[dict], groups: Sequence, folds: int = 5, seed: int = C.SEED,
          trained_on: str = "") -> Tuple[PressDetector, List[np.ndarray]]:
    """Fit both passes. The second pass trains on first-pass probabilities that are out
    of fold by group, as it will meet them on a new keyboard. Also returns the second
    pass's own out-of-fold probabilities, for reporting."""
    y_all = np.concatenate([e["y"][e["y"] >= 0] for e in examples])
    if np.unique(y_all).size < 2:
        raise ValueError("training needs both presses and other peaks")
    first_oof = out_of_fold(examples, groups, folds, seed)
    for e, p in zip(examples, first_oof):
        e["X2"] = np.hstack([e["X"], sequence_features(p, e["nb"])])
    second_oof = out_of_fold(examples, groups, folds, seed, key="X2")
    detector = PressDetector(first=_fit(*_stack(examples, "X"), seed),
                             second=_fit(*_stack(examples, "X2"), seed),
                             trained_on=trained_on)
    return detector, second_oof


def save(detector: PressDetector, path: Path) -> None:
    import joblib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(detector, path)


def load(path: Path) -> PressDetector:
    import joblib
    detector = joblib.load(Path(path))
    if not isinstance(detector, PressDetector):
        raise C.ArtifactMismatchError(f"{path} is not a press detector")
    return detector
