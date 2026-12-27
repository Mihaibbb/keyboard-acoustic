"""Unsupervised decoding: text from a recording of an unknown keyboard, with no labelled
presses and no model of that keyboard. Experimental.

The only knowledge used is generic: word frequency lists (``data/lexicon``), the fact
that a key sounds like itself and, optionally, a press detector trained on other
keyboards (``pressdet``). The steps:

1. **Similarity.** Peaks are compared by the cross-correlation of their low-band
   waveforms (maximum over a few ms of lag). Unlike the log-mel features of the trained
   path this keeps the phase, and on the project's recordings a peak's nearest neighbour
   is the same key about 80% of the time (60% with log-mel).
2. **Presses.** Peaks are clustered on that similarity; a peak's neighbours are almost
   always of its own kind (press / release / noise). Clusters are ranked by how much
   louder their peaks are than the peaks around them in time, and the quiet tail is cut
   where the word-length structure of the stream makes its largest jump. With a press
   detector the recording is decoded a second time on the presses it finds, and the
   decoding with the higher likelihood gain is kept (``decode_recording``).
3. **Space.** An HMM that knows only the distribution of word lengths learns which
   clusters are the space bar.
4. **Letters.** With the stream cut into words, EM over the lexicon learns
   P(cluster | letter): a word between two spaces must be a lexicon word of that length.
   Several space candidates and random restarts are tried; the likelihood picks.
5. **Refinement.** Clusters are dropped. Each peak takes the soft votes of its nearest
   neighbours, and a segmental forward-backward (word, space, word, ...) turns them into
   new posteriors; spaces are inferred again at every round, so step 3's mistakes can be
   undone. The language is the lexicon whose refinement ends with the highest likelihood.
6. **Edits.** Up to here a word must have one press per letter, so a missed press, a
   stray peak or a corrected typo spoils its word. The decoding is polished with a model
   that allows one such edit per word (``wordedit``), and the text is written from it:
   presses that are no text left out, keys that had no press put back.

What it needs: several minutes of ordinary text in a language that has a lexicon file,
and most presses found. Short recordings, random strings and passwords give nothing to
hold on to. Shift, digits and punctuation are not modelled: at best they are left out
as presses that are no letter, and so is a backspace together with the letter it
removes. Measured accuracy is in the README.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.special import logsumexp

from . import config as C
from .detector import context_features
from .lexdecode import Lexicon, default_lexicon_files, lexicon_decode, strip_diacritics
from .segment import extract_windows, segment_audio

LETTERS = "abcdefghijklmnopqrstuvwxyz"
SPACE = 26                      # index of the space class; letters are 0..25
N_SYM = 27
_NEG = -1e30

# ---- 1. waveform similarity -------------------------------------------------
SIM_HIGHCUT = 2500.0            # the coherent part of the key sound is below this
SIM_SR = 22050
SIM_MAXLAG_MS = 4.0             # peak positions jitter by a few ms


def lowband_windows(filtered: np.ndarray, peaks: np.ndarray, sr: int = C.SR) -> np.ndarray:
    """The repo's window around each peak, low-passed and resampled to ``SIM_SR``."""
    sos = butter(4, [C.LOWCUT / (sr / 2), SIM_HIGHCUT / (sr / 2)], btype="bandpass",
                 output="sos")
    low = sosfiltfilt(sos, np.asarray(filtered, dtype=np.float64))
    windows = extract_windows(low, peaks).astype(np.float64)
    if len(windows) == 0:
        return np.zeros((0, C.WINDOW_SAMPLES * SIM_SR // sr), dtype=np.float32)
    return resample_poly(windows, SIM_SR, sr, axis=1).astype(np.float32)


def xcorr_similarity(windows: np.ndarray, sr: float = SIM_SR,
                     maxlag_ms: float = SIM_MAXLAG_MS) -> np.ndarray:
    """S[i, j] = max over |lag| <= maxlag of the normalised cross-correlation."""
    w = windows - windows.mean(axis=1, keepdims=True)
    w = (w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
    n, length = w.shape
    sim = w @ w.T
    for lag in range(1, int(maxlag_ms / 1000.0 * sr) + 1):
        part = w[:, :length - lag] @ w[:, lag:].T      # i leads j; the transpose is j leads i
        np.maximum(sim, part, out=sim)
        np.maximum(sim, part.T, out=sim)
    return sim


def _neighbours(sim: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k most similar other items, per row (unordered)."""
    s = sim.copy()
    np.fill_diagonal(s, -np.inf)
    k = min(k, len(s) - 1)
    return np.argpartition(-s, k - 1, axis=1)[:, :k]


def spectral_clusters(sim: np.ndarray, n_clusters: int, k: int = 10, seed: int = 0) -> np.ndarray:
    """Spectral clustering of the k-nearest-neighbour graph of ``sim``."""
    from sklearn.cluster import SpectralClustering
    n = len(sim)
    n_clusters = max(2, min(n_clusters, n // 3))
    nb = _neighbours(sim, k)
    aff = np.zeros_like(sim)
    rows = np.repeat(np.arange(n), nb.shape[1])
    aff[rows, nb.ravel()] = sim[rows, nb.ravel()]
    aff = np.maximum(np.maximum(aff, aff.T), 0.0)
    model = SpectralClustering(n_clusters, affinity="precomputed", assign_labels="kmeans",
                               random_state=seed, n_init=4)
    return model.fit(aff).labels_


# ---- language knowledge -----------------------------------------------------
def read_word_probs(files: Sequence[Path]) -> Dict[str, float]:
    """``word count`` lists -> word probabilities; several files are mixed equally."""
    files = [Path(f) for f in files]
    if not files:
        raise ValueError("no lexicon file given")
    mixed: Dict[str, float] = {}
    for path in files:
        counts: Dict[str, float] = {}
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                parts = line.split()
                if len(parts) != 2:
                    continue
                word = strip_diacritics(parts[0])
                if not word or not set(word) <= set(LETTERS):
                    continue
                try:
                    counts[word] = counts.get(word, 0.0) + float(parts[1])
                except ValueError:
                    continue
        total = sum(counts.values())
        if total <= 0.0:
            raise ValueError(f"no usable word in {path}")
        for word, c in counts.items():
            mixed[word] = mixed.get(word, 0.0) + c / total / len(files)
    return mixed


class WordModel:
    """Lexicon words grouped by length, as letter-index matrices with log-probabilities."""

    def __init__(self, word_probs: Dict[str, float], top: int = 30000, max_len: int = 14):
        items = sorted(word_probs.items(), key=lambda x: -x[1])[:top]
        total = sum(p for _, p in items)
        if total <= 0.0:
            raise ValueError("empty lexicon")
        index = {c: i for i, c in enumerate(LETTERS)}
        groups: Dict[int, Tuple[list, list]] = {}
        uni = np.zeros(26)
        lengths = np.zeros(max_len + 3)
        for word, p in items:
            lengths[min(len(word), max_len + 2)] += p
            for ch in word:
                uni[index[ch]] += p
            if len(word) > max_len:
                continue
            g = groups.setdefault(len(word), ([], []))
            g[0].append([index[ch] for ch in word])
            g[1].append(p / total)
        self.max_len = max_len
        self.by_len = {n: (np.array(w), np.log(np.array(p))) for n, (w, p) in groups.items()}
        self.uni = uni / uni.sum()                 # letter frequencies, for out-of-lexicon words
        self.length_probs = lengths / lengths.sum()


# ---- 3. the space bar -------------------------------------------------------
def _space_hmm(length_probs: np.ndarray, max_len: int = 16, p_double: float = 0.03) -> np.ndarray:
    """State 0 = space, state j = j-th letter of a word; leaving a word follows the
    hazard of the word-length distribution."""
    p = np.zeros(max_len + 1)
    for n, v in enumerate(length_probs):
        p[min(n, max_len)] += v
    surv = np.cumsum(p[::-1])[::-1]
    hazard = np.clip(np.where(surv > 0, p / np.maximum(surv, 1e-12), 1.0), 0.01, 0.95)
    hazard[max_len] = 0.5
    a = np.zeros((max_len + 1, max_len + 1))
    a[0, 0], a[0, 1] = p_double, 1.0 - p_double
    for j in range(1, max_len):
        a[j, 0], a[j, j + 1] = hazard[j], 1.0 - hazard[j]
    a[max_len, 0], a[max_len, max_len] = hazard[max_len], 1.0 - hazard[max_len]
    return a


def find_space(obs: np.ndarray, n_clusters: int, length_probs: np.ndarray,
               rng: np.random.Generator, restarts: int = 64, iters: int = 40,
               smooth: float = 0.1):
    """EM over two emission distributions (space / any letter) under the word-length HMM.

    Returns (loglik per restart, P(space | position) per restart as (T, restarts))."""
    a = _space_hmm(length_probs)
    n_states, t_len = a.shape[0], len(obs)
    pi = np.full(n_states, 1.0 / n_states)
    e_space = rng.dirichlet(np.ones(n_clusters), size=restarts)
    e_letter = rng.dirichlet(np.ones(n_clusters), size=restarts)
    onehot = np.eye(n_clusters)[obs]
    loglik = np.zeros(restarts)
    post = np.zeros((t_len, restarts))
    for _ in range(iters):
        es, el = e_space[:, obs], e_letter[:, obs]                 # (R, T)

        def emit(cur, t):                                          # state 0 = space
            cur[:, 0] *= es[:, t]
            cur[:, 1:] *= el[:, t][:, None]
            return cur

        alpha = np.zeros((t_len, restarts, n_states))
        scale = np.zeros((t_len, restarts))
        cur = emit(np.repeat(pi[None], restarts, axis=0), 0)
        scale[0] = cur.sum(1)
        alpha[0] = cur / scale[0][:, None]
        for t in range(1, t_len):
            cur = emit(alpha[t - 1] @ a, t)
            scale[t] = cur.sum(1)
            alpha[t] = cur / scale[t][:, None]
        beta = np.ones((restarts, n_states))
        post[t_len - 1] = alpha[t_len - 1][:, 0]
        for t in range(t_len - 2, -1, -1):
            beta = emit(beta.copy(), t + 1) @ a.T / scale[t + 1][:, None]
            g = alpha[t] * beta
            post[t] = g[:, 0] / g.sum(1)
        loglik = np.log(scale).sum(0)
        e_space = post.T @ onehot + smooth
        e_space /= e_space.sum(1, keepdims=True)
        e_letter = (1.0 - post).T @ onehot + smooth
        e_letter /= e_letter.sum(1, keepdims=True)
    return loglik, post


def space_candidates(obs: np.ndarray, n_clusters: int, length_probs: np.ndarray,
                     rng: np.random.Generator, restarts: int = 128, max_candidates: int = 4):
    """Distinct space solutions of ``find_space``, best likelihood first, as boolean masks.

    Word lengths alone do not always separate the space bar from a frequent letter, so
    the caller scores each candidate with the lexicon."""
    loglik, post = find_space(obs, n_clusters, length_probs, rng, restarts=restarts)
    size = np.maximum(np.bincount(obs, minlength=n_clusters), 1)
    out: List[Tuple[frozenset, np.ndarray]] = []
    for r in np.argsort(-loglik):
        share = np.bincount(obs, weights=post[:, r], minlength=n_clusters) / size
        cset = frozenset(np.flatnonzero(share > 0.5).tolist())
        if not cset or any(len(cset & c) / len(cset | c) > 0.5 for c, _ in out):
            continue
        out.append((cset, post[:, r] > 0.5))
        if len(out) >= max_candidates:
            break
    return [mask for _, mask in out]


# ---- 4. letters: dictionary EM over fixed words -----------------------------
P_OOV = 0.15                    # share of tokens that are not lexicon words
_OOV_LEN = np.log(0.05)         # flat length prior of such a token
P_EMPTY = 0.02                  # two spaces in a row


def _tokens(is_space: np.ndarray) -> Dict[int, np.ndarray]:
    """Runs of non-space positions, grouped by length: {L: (n, L) position matrix}."""
    groups: Dict[int, list] = {}
    cur: List[int] = []
    for t, sp in enumerate(is_space):
        if sp:
            if cur:
                groups.setdefault(len(cur), []).append(cur)
                cur = []
        else:
            cur.append(t)
    if cur:
        groups.setdefault(len(cur), []).append(cur)
    return {n: np.array(v) for n, v in groups.items()}


def _word_posteriors(log_e: np.ndarray, e: np.ndarray, pos: np.ndarray, wm: WordModel):
    """One group of same-length tokens. ``e`` (T, 26) letter likelihoods, ``pos`` (n, L).

    Returns (log-likelihood per token, letter posteriors (n, L, 26))."""
    n, length = pos.shape
    oov = np.log(P_OOV) + _OOV_LEN + np.log(np.maximum(e[pos] @ wm.uni, 1e-300)).sum(1)
    gamma = np.zeros((n, length, 26))
    if length in wm.by_len:
        words, logp = wm.by_len[length]
        score = np.tile(logp[None, :] + np.log(1.0 - P_OOV), (n, 1))
        for i in range(length):
            score += log_e[pos[:, i]][:, words[:, i]]
        top = np.maximum(score.max(1), oov)
        total = top + np.log(np.exp(score - top[:, None]).sum(1) + np.exp(oov - top))
        post = np.exp(score - total[:, None])
        p_oov = np.exp(oov - total)
        for i in range(length):
            col = words[:, i]
            for s in np.unique(col):
                gamma[:, i, s] = post[:, col == s].sum(1)
    else:
        total, p_oov = oov, np.ones(n)
    q = e[pos] * wm.uni[None, None, :]                     # letters of an out-of-lexicon token
    gamma += p_oov[:, None, None] * q / np.maximum(q.sum(2, keepdims=True), 1e-300)
    return total, gamma


def dict_em(obs: np.ndarray, n_clusters: int, is_space: np.ndarray, wm: WordModel,
            rng: np.random.Generator, iters: int = 40, emission: Optional[np.ndarray] = None,
            smooth: float = 0.05):
    """EM for P(cluster | letter) with the spaces fixed.

    Returns (emission (26, K), total log-likelihood, letter posteriors (T, 26))."""
    groups = _tokens(is_space)
    b = rng.dirichlet(np.ones(n_clusters), size=26) if emission is None else emission.copy()
    gamma = np.zeros((len(obs), 26))
    loglik = 0.0
    for _ in range(iters):
        e = b[:, obs].T                                    # (T, 26)
        log_e = np.log(e)
        counts = np.zeros((26, n_clusters))
        loglik = 0.0
        for pos in groups.values():
            total, g = _word_posteriors(log_e, e, pos, wm)
            loglik += total.sum()
            gamma[pos.ravel()] = g.reshape(-1, 26)
            np.add.at(counts.T, obs[pos.ravel()], g.reshape(-1, 26))
        b = counts + smooth
        b /= b.sum(1, keepdims=True)
    # the spaces themselves, so that different space candidates are comparable
    sp = obs[is_space]
    e_sp = np.bincount(sp, minlength=n_clusters) + 0.1
    e_sp = e_sp / e_sp.sum()
    doubles = int((is_space[1:] & is_space[:-1]).sum())
    loglik += np.log(e_sp[sp]).sum() + doubles * np.log(P_EMPTY)
    return b, float(loglik), gamma


# ---- 5. segmental forward-backward (spaces free) ----------------------------
def _token_scores(log_e: np.ndarray, e: np.ndarray, wm: WordModel, block: int = 1500) -> np.ndarray:
    """scores[t0, L] = log P(positions t0 .. t0+L-1 are one word), L = 0 .. max_len."""
    t_len, max_len = len(e), wm.max_len
    scores = np.full((t_len + 1, max_len + 1), _NEG)
    scores[:, 0] = np.log(P_EMPTY)
    cum = np.concatenate([[0.0], np.cumsum(np.log(np.maximum(e @ wm.uni, 1e-300)))])
    for length in range(1, max_len + 1):
        n = t_len - length + 1
        if n <= 0:
            break
        t0 = np.arange(n)
        oov = np.log(P_OOV) + _OOV_LEN + (cum[t0 + length] - cum[t0])
        if length not in wm.by_len:
            scores[:n, length] = oov
            continue
        words, logp = wm.by_len[length]
        base = (logp + np.log(1.0 - P_OOV)).astype(np.float32)
        lex = np.empty(n)
        for s in range(0, n, block):
            tt = t0[s:s + block]
            sc = np.tile(base[None, :], (len(tt), 1))
            for i in range(length):
                sc += log_e[tt + i][:, words[:, i]]
            top = sc.max(1)
            lex[s:s + block] = top + np.log(np.exp(sc - top[:, None]).sum(1))
        scores[:n, length] = np.logaddexp(lex, oov)
    return scores


def segmental_posteriors(lik: np.ndarray, wm: WordModel, prune: float = 1e-3):
    """Posteriors of a stream modelled as word, space, word, space, ...

    ``lik`` (T, 27): likelihood (any positive scale per column) of each position being
    each letter or the space. Returns (posteriors (T, 27), log-likelihood)."""
    t_len = len(lik)
    if t_len == 0:
        return np.zeros((0, N_SYM)), 0.0
    e = np.maximum(lik[:, :26], 1e-12).astype(np.float64)
    log_e = np.log(e)
    scores = _token_scores(log_e.astype(np.float32), e, wm)
    max_len = wm.max_len
    log_sp = np.concatenate([np.log(np.maximum(lik[:, SPACE], 1e-12)), [0.0]])  # virtual space at T
    # fwd[b + 1]: everything up to boundary b explained, b in -1 .. T
    fwd = np.full(t_len + 2, _NEG)
    fwd[0] = 0.0
    for b in range(t_len + 1):
        lens = np.arange(0, min(max_len, b) + 1)
        fwd[b + 1] = log_sp[b] + logsumexp(fwd[b - lens] + scores[b - lens, lens])
    bwd = np.full(t_len + 2, _NEG)
    bwd[t_len + 1] = 0.0
    for b in range(t_len - 1, -2, -1):
        lens = np.arange(0, min(max_len, t_len - b - 1) + 1)
        nxt = b + 1 + lens
        bwd[b + 1] = logsumexp(scores[b + 1, lens] + log_sp[nxt] + bwd[nxt + 1])
    total = fwd[t_len + 1]
    post = np.zeros((t_len, N_SYM))
    post[:, SPACE] = np.exp(fwd[1:t_len + 1] + bwd[1:t_len + 1] - total)
    for length in range(1, max_len + 1):
        t0 = np.arange(0, t_len - length + 1)
        if len(t0) == 0:
            break
        lp = fwd[t0] + scores[t0, length] + log_sp[t0 + length] + bwd[t0 + length + 1] - total
        keep = lp > np.log(prune)
        if not keep.any():
            continue
        pos = t0[keep][:, None] + np.arange(length)[None, :]
        _, g = _word_posteriors(log_e, e, pos, wm)
        np.add.at(post[:, :26], pos.ravel(),
                  (g * np.exp(lp[keep])[:, None, None]).reshape(-1, 26))
    post /= np.maximum(post.sum(1, keepdims=True), 1e-12)
    return post, float(total)


def refine(sim: np.ndarray, post0: np.ndarray, wm: WordModel, iters: int = 14, k: int = 10,
           beta: float = 4.0, alpha: float = 0.1):
    """Alternate neighbour votes on the similarity graph with ``segmental_posteriors``.

    Returns (posteriors (T, 27), acoustic probabilities (T, 27), log-likelihood). The
    log-likelihood is relative to the class priors, so 0 means "no structure found"."""
    nb = _neighbours(sim, k)
    w = np.maximum(np.take_along_axis(sim, nb, axis=1), 1e-6) ** beta
    w /= w.sum(1, keepdims=True)
    post, acoustic, loglik = post0.copy(), post0.copy(), 0.0
    for _ in range(iters):
        acoustic = (w[:, :, None] * post[nb]).sum(1)       # leave-one-out soft vote
        acoustic /= np.maximum(acoustic.sum(1, keepdims=True), 1e-9)
        prior = post.sum(0) + 1.0
        prior /= prior.sum()
        acoustic = (1.0 - alpha) * acoustic + alpha * prior[None]
        post, loglik = segmental_posteriors(acoustic / prior[None], wm)
    return post, acoustic, loglik


# ---- 2. presses vs other peaks ----------------------------------------------
PRESS_SHARE_MIN = 0.40          # at least this share of the peaks are presses


def split_presses(sim: np.ndarray, filtered: np.ndarray, peaks: np.ndarray,
                  length_probs: np.ndarray, n_clusters: int = 80, seed: int = 0,
                  sr: int = C.SR) -> np.ndarray:
    """Boolean mask of the peaks that are key presses.

    Clusters are ranked by how much louder their peaks are than the peaks around them in
    time (a release is quieter than the presses next to it). Adding them in that order,
    the word-length structure of the stream (gain of the space HMM over independent
    clusters, per peak) jumps when the last cluster of presses comes in; clusters after
    the largest jump are dropped. A heuristic: it held on the recordings it was tried on
    (94-97% of peaks right), but nothing guarantees the jump on another keyboard."""
    n = len(peaks)
    ctx = context_features(extract_windows(np.asarray(filtered, np.float64), peaks), peaks / sr)
    louder = ctx[:, [3, 5]].mean(1)                # level minus the level of the previous / next peak
    labels = spectral_clusters(sim, n_clusters, seed=seed)
    n_clusters = int(labels.max()) + 1
    size = np.bincount(labels, minlength=n_clusters)
    mean = np.array([louder[labels == c].mean() if size[c] else -np.inf for c in range(n_clusters)])
    order = np.argsort(-mean)
    share = np.cumsum(size[order]) / n
    first = int(np.searchsorted(share, PRESS_SHARE_MIN)) + 1
    cuts = list(range(first, n_clusters + 1))
    gains = []
    for j in cuts:
        keep = np.isin(labels, order[:j])
        remap = -np.ones(n_clusters, dtype=int)
        remap[order[:j]] = np.arange(j)
        obs = remap[labels[keep]]
        loglik, _ = find_space(obs, j, length_probs, np.random.default_rng(seed),
                               restarts=32, iters=25)
        freq = np.bincount(obs, minlength=j) / len(obs)
        gains.append((loglik.max() - np.log(freq[obs]).sum()) / len(obs))
    jumps = np.diff(np.array(gains))
    if len(jumps) == 0:
        return np.ones(n, dtype=bool)
    keep = np.isin(labels, order[:cuts[int(np.argmax(jumps)) + 1]])
    nb = _neighbours(sim, 10)
    for _ in range(2):                             # a peak follows most of its neighbours
        keep = keep[nb].mean(1) > 0.5
    return keep


# ---- the whole chain --------------------------------------------------------
@dataclass
class UnsupResult:
    text: str                       # the decoded text: ``wordedit.edited_text`` after polishing,
                                    # the lexicon decoder over the final probabilities without it
    raw_text: str                   # most probable key per press, nothing left out or put back
    peaks: np.ndarray               # sample position of every detected peak
    is_press: np.ndarray            # which peaks were taken as presses
    posteriors: np.ndarray          # (n_presses, 27): a-z, space; after polishing (n_presses, 28),
                                    # the last column being "no letter and no space"
    language: str                   # lexicon that explained the recording best
    gain_per_key: float             # log-likelihood gain per press. Near 0: nothing was found.
                                    # A high value is no proof: non-press peaks let through
                                    # by split_presses have given 0.2 on a wrong text.
    notes: List[str] = field(default_factory=list)
    press_finder: str = "heuristic"  # how the presses were found: "heuristic" or "detector"
    exact_text: str = ""            # the text before polishing (what ``tolerant=False`` returns)
    edits: Optional[object] = None  # ``wordedit.EditPosteriors`` of the polished decoding


def keys_text(post: np.ndarray) -> str:
    return "".join((LETTERS + " ")[i] for i in post[:, :N_SYM].argmax(1))


def decode_presses(sim: np.ndarray, word_models: Dict[str, WordModel], n_clusters: int = 40,
                   restarts: int = 20, seed: int = 0,
                   log: Optional[Callable[[str], None]] = None):
    """Steps 3-5 on a similarity matrix of presses only.

    ``word_models``: {language name: WordModel}; the entry "mix" (all lexicons together)
    is used for the cluster stage if present. Returns (posteriors, acoustic, gain, language)."""
    rng = np.random.default_rng(seed)
    boot = word_models.get("mix") or next(iter(word_models.values()))
    obs = spectral_clusters(sim, n_clusters, seed=seed)
    n_clusters = int(obs.max()) + 1
    starts = []
    for is_space in space_candidates(obs, n_clusters, boot.length_probs, rng):
        best = None
        for _ in range(restarts):
            _, loglik, gamma = dict_em(obs, n_clusters, is_space, boot, rng)
            if best is None or loglik > best[0]:
                best = (loglik, gamma)
        starts.append((best[0], is_space, best[1]))
    if not starts:
        raise ValueError("no space candidate found (recording too short?)")
    starts.sort(key=lambda s: -s[0])
    results = []
    for loglik, is_space, gamma in starts[:2]:
        post0 = np.zeros((len(obs), N_SYM))
        post0[:, :26] = gamma
        post0[is_space] = 0.0
        post0[is_space, SPACE] = 1.0
        for name, wm in word_models.items():
            post, acoustic, gain = refine(sim, post0, wm)
            results.append((gain, post, acoustic, name))
            if log:
                log(f"  start {loglik:.0f}, lexicon {name}: gain {gain / len(obs):.3f} per key")
    gain, post, acoustic, name = max(results, key=lambda r: r[0])
    return post, acoustic, gain / len(obs), name


def decode_recording(audio: np.ndarray, sr: int = C.SR,
                     lexicon_files: Optional[Sequence[Path]] = None,
                     n_clusters: int = 40, seed: int = 0, segmenter: Optional[Callable] = None,
                     press_detector=None, press_finder: str = "auto", tolerant: bool = True,
                     log: Optional[Callable[[str], None]] = None) -> UnsupResult:
    """Audio -> text with no labels and no model of this keyboard. See the module docstring.

    The presses can be found in two ways:

    * ``"heuristic"``: ``split_presses`` on the peaks of ``segmenter``
      (``segment.segment_audio`` by default; ``segment2.segment_audio`` finds more of the
      presses in fast typing at the price of more non-press peaks).
    * ``"detector"``: ``press_detector``, a ``pressdet.PressDetector`` trained on other
      keyboards, on the ``segment2`` peaks it was trained on.

    Neither wins everywhere, so ``press_finder="auto"`` with a detector decodes both ways
    and keeps the text the lexicon explains better (higher gain per key); that doubles
    the running time. Without a detector, auto is the heuristic.

    ``tolerant``: polish the decoding that was kept with ``wordedit`` (one missed press,
    stray peak or corrected typo per word) and write the text from that. A detector, if
    there is one, also tells it where such edits are likely, whichever way the presses
    were found. ``gain_per_key`` stays the gain of the exact model either way."""
    if press_finder not in ("auto", "heuristic", "detector"):
        raise ValueError(f"unknown press_finder {press_finder!r}")
    if press_finder == "detector" and press_detector is None:
        raise ValueError("press_finder='detector' needs a press detector")
    files = [Path(f) for f in (default_lexicon_files(C.LEXICON) if lexicon_files is None
                               else lexicon_files)]
    if not files:
        raise ValueError("unsupervised decoding needs word frequency lists (data/lexicon/*.txt)")
    word_models = {f.stem: WordModel(read_word_probs([f])) for f in files}
    if len(files) > 1:
        word_models["mix"] = WordModel(read_word_probs(files))
    boot = word_models.get("mix") or next(iter(word_models.values()))
    finders = (["heuristic"] if press_detector is None else ["heuristic", "detector"]) \
        if press_finder == "auto" else [press_finder]

    # The detector's candidate peaks and what it makes of them: the presses of the
    # "detector" finder, and for the polishing the places where a press may be missing.
    cand = cand_filtered = cand_prob = None
    if press_detector is not None and ("detector" in finders or tolerant):
        from . import segment2
        _, cand, cand_filtered = segment2.segment_audio(audio, sr=sr)
        if len(cand) >= 200:
            cand_prob = press_detector.probability(
                cand_filtered, cand, xcorr_similarity(lowband_windows(cand_filtered, cand, sr)), sr)

    results: List[UnsupResult] = []
    kept: List[dict] = []                      # per result: what the later steps need
    failures: List[str] = []
    for finder in finders:
        if finder == "detector":
            from .pressdet import THRESHOLD, recentre
            peaks, filtered = cand, cand_filtered
        else:
            _, peaks, filtered = (segmenter or segment_audio)(audio, sr=sr)
        if len(peaks) < 200:
            failures.append(f"only {len(peaks)} peaks found; unsupervised decoding needs a "
                            "few minutes of typing")
            continue
        if finder == "detector":
            is_press = cand_prob > THRESHOLD
            others = ~is_press                 # recentring only drops doubles of presses
            # The decoder compares waveforms, and those line up on the energy maximum of
            # the keystroke, not on its onset peak.
            idx = np.flatnonzero(is_press)
            moved, keep = recentre(filtered, peaks[idx])
            is_press[idx[~keep]] = False
            peaks = peaks.copy()
            peaks[idx[keep]] = moved[keep]
            idx = idx[keep]
            press_sim = xcorr_similarity(lowband_windows(filtered, peaks[idx], sr))
            priors = (cand[others] / sr, cand_prob[others], cand_prob[idx])
        else:
            sim = xcorr_similarity(lowband_windows(filtered, peaks, sr))
            is_press = split_presses(sim, filtered, peaks, boot.length_probs, seed=seed, sr=sr)
            idx = np.flatnonzero(is_press)
            press_sim = sim[np.ix_(idx, idx)]
            del sim
            priors = None if cand_prob is None else (cand / sr, cand_prob, None)
        if log:
            log(f"  [{finder}] {len(peaks)} peaks, {len(idx)} taken as presses")
        if len(idx) < 100:
            failures.append(f"the {finder} kept only {len(idx)} presses")
            continue
        post, acoustic, gain, language = decode_presses(press_sim, word_models,
                                                        n_clusters=n_clusters, seed=seed, log=log)
        results.append(UnsupResult(text="", raw_text=keys_text(post), peaks=peaks,
                                   is_press=is_press, posteriors=post, language=language,
                                   gain_per_key=float(gain), press_finder=finder))
        kept.append(dict(acoustic=acoustic, sim=press_sim, times=peaks[idx] / sr, priors=priors))
    if not results:
        raise ValueError("; ".join(failures))
    pick = int(np.argmax([r.gain_per_key for r in results]))
    best, acoustic = results[pick], kept[pick]["acoustic"]
    if len(results) > 1:
        best.notes.append("presses found two ways, gain per key: " + ", ".join(
            f"{r.press_finder} {r.gain_per_key:.3f}" for r in results)
            + f"; kept the {best.press_finder}")
    lex_files = files if best.language == "mix" else [f for f in files
                                                      if f.stem == best.language]
    lexicon = Lexicon.from_files(lex_files)
    classes = list(LETTERS) + ["space"]
    keys: List[str] = []
    for s in range(0, len(acoustic), 300):
        chunk = acoustic[s:s + 300]
        keys += lexicon_decode(chunk, classes, lexicon, press_prob=np.full(len(chunk), 0.95))
    best.text = best.exact_text = "".join(" " if k == "space" else k for k in keys)
    if tolerant:
        from . import wordedit
        miss = junk_prior = None
        if kept[pick]["priors"] is not None:
            miss, junk_prior = wordedit.edit_priors(kept[pick]["times"], *kept[pick]["priors"])
        edits, _ = wordedit.polish(kept[pick]["sim"], best.posteriors, word_models[best.language],
                                   miss=miss, junk_prior=junk_prior, log=log)
        best.edits, best.posteriors = edits, edits.post
        best.raw_text = keys_text(edits.post)
        best.text = wordedit.edited_text(edits)
        best.notes.append(f"one edit per word allowed: {int(wordedit.left_out(edits).sum())} "
                          f"presses left out of the text, {int(wordedit.put_back(edits).sum())} "
                          "keys with no press put back")
    if best.gain_per_key < 0.15:
        best.notes.append("low likelihood gain: the text is probably wrong (recording too "
                          "short, not ordinary text, or a language without a lexicon)")
    return best
