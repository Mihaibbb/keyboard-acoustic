"""Word matching that allows one edit, for the unsupervised decoder (``unsup``).

``unsup.segmental_posteriors`` reads the press stream as word, space, word, ... and a
word has to cover exactly as many presses as it has letters. One press that the press
finder lost, one peak that is no letter or one corrected typo then throws the whole word
out of the lexicon, and nothing is learned from its other letters. Here a token may
differ from its word by one edit:

* **miss**: one letter of the word has no press;
* **junk**: one press inside the word is no letter (a key release or a noise that the
  press finder let through, shift, a comma);
* **fix**: a wrong letter followed by the backspace that removes it;

and the space between two words may have no press. A token that needs two edits is
still an out-of-lexicon token. Presses get a 28th class, junk, next to the letters and
the space, so the sound of a press counts too: a press that sounds like presses already
taken as junk is more likely junk (``polish``).

Where an edit is likely can be known in advance (``edit_priors``): a press the detector
was unsure of is more often junk, and a gap that holds a peak the press finder rejected
more often hides a press.

With the edits every token can be read as many more words, and a round costs about three
times the exact one. Starting with them finds nothing that the exact model does not
find, so they are used to polish the decoding the exact model ends with, not to search
for one. Measured results are in the README.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, NamedTuple, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import logsumexp

from . import unsup as U

JUNK = 27                       # class index of "a press that is no letter and no space"
N_CLASSES = 28
_NEG = -1e30
_KINDS = ("oov", "exact", "miss", "junk", "fix")
_EXTRA = {"exact": 0, "miss": -1, "junk": 1, "fix": 2}      # presses of the token minus letters of its word

MISS_FLOOR = 0.05               # P(a gap hides a press) with no rejected peak in it ...
MISS_CAP = 0.5                  # ... and with one the detector would have taken
FAR = 0.030                     # s; a rejected peak closer than this to a press is that press again


@dataclass(frozen=True)
class Tolerance:
    """Log-probabilities of the edits. On the recordings they were chosen on, one unit
    stricter loses up to 3 points of characters and half a unit looser changes at most one."""
    miss: float = -3.0          # a key with no press, when ``edit_priors`` gives nothing per gap
    junk: float = -2.0          # a press inside a word that is no letter
    fix: float = -2.5           # a wrong letter and its backspace
    edit_top: int = 30000       # only the most frequent words may carry an edit


class EditPosteriors(NamedTuple):
    post: np.ndarray            # (T, 28): what each press is, a-z, space, junk
    loglik: float
    erased: np.ndarray          # (T,): P(the press is a letter that a backspace removes)
    missed: np.ndarray          # (T + 1, 27): P(a key with no press just before press t), by key


def edit_priors(press_times: np.ndarray, other_times: np.ndarray, other_prob: np.ndarray,
                press_prob: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Where edits are likely, from a press detector.

    ``other_times`` / ``other_prob``: the candidate peaks that are not in the press stream
    and the detector's press probability of each. ``press_prob``: the same for the presses
    of the stream, if the detector chose them.

    Returns (log P(a press is missing) per gap, (T + 1,), gap t being the one before press
    t; log-likelihood ratio junk / key per press, (T,), or None without ``press_prob``).
    """
    press_times = np.asarray(press_times, dtype=np.float64)
    other_times = np.asarray(other_times, dtype=np.float64)
    other_prob = np.asarray(other_prob, dtype=np.float64)
    best = np.zeros(len(press_times) + 1)
    if len(other_times) and len(press_times):
        gap = np.searchsorted(press_times, other_times)
        before = press_times[np.maximum(gap - 1, 0)]
        behind = press_times[np.minimum(gap, len(press_times) - 1)]
        far = np.minimum(np.abs(other_times - before), np.abs(other_times - behind)) > FAR
        np.maximum.at(best, gap[far], other_prob[far])
    miss = np.log(np.clip(best, MISS_FLOOR, MISS_CAP))
    if press_prob is None:
        return miss, None
    p = np.clip(np.asarray(press_prob, dtype=np.float64), 0.01, 0.99)
    mean = float(np.clip(p.mean(), 0.01, 0.99))
    not_press = ((1.0 - p) / p) / ((1.0 - mean) / mean)
    # junk is a peak that is no press about as often as a press of a key that is no letter
    return miss, np.log(0.5 + 0.5 * not_press)


def _lse_rows(a: np.ndarray) -> np.ndarray:
    top = a.max(1)
    return top + np.log(np.exp(a - top[:, None]).sum(1))


def _edit_counts(wm: U.WordModel, top: int) -> Dict[int, int]:
    """Per word length, how many of its words (sorted by frequency) are among the ``top``
    most frequent words of the lexicon."""
    logp = np.sort(np.concatenate([lp for _, lp in wm.by_len.values()]))[::-1]
    floor = logp[min(max(top, 1), len(logp)) - 1]
    return {m: int((lp >= floor).sum()) for m, (_, lp) in wm.by_len.items()}


def _token_scores(log_e: np.ndarray, lany: np.ndarray, ljunk: np.ndarray, miss: np.ndarray,
                  wm: U.WordModel, tol: Tolerance, counts: Dict[int, int],
                  block: int = 384) -> Dict[str, np.ndarray]:
    """parts[kind][t0, L] = log P(presses t0 .. t0+L-1 are one token read that way).

    ``log_e`` (T, 26) letter log-likelihoods, ``lany`` (T,) those of an unknown letter,
    ``ljunk`` (T,) those of junk, ``miss`` (T + 1,) per gap. For each word the position of
    the edit is the best one, not a sum over positions (so a word is not preferred for
    having several places where the edit fits).

    With P[t, w, d] = the first d letters of word w on presses t .. t+d-1 and F = P[., ., len]:
    a missing letter d costs    P[t0, w, d] + F[t0-1, w] - P[t0-1, w, d+1] + miss[t0+d],
    a junk press at offset j    P[t0, w, j] + F[t0+1, w] - P[t0+1, w, j]   + ljunk[t0+j],
    a typo and its backspace    P[t0, w, j] + F[t0+2, w] - P[t0+2, w, j]   + lany[t0+j] + ljunk[t0+j+1],
    so one pass over d with the rows of three neighbouring starts gives all of them.
    """
    t_len, max_len = len(log_e), wm.max_len
    parts = {k: np.full((t_len + 1, max_len + 1), _NEG) for k in _KINDS}
    cum = np.concatenate([[0.0], np.cumsum(lany)])
    for length in range(1, max_len + 1):
        n = t_len - length + 1
        if n <= 0:
            break
        parts["oov"][:n, length] = np.log(U.P_OOV) + U._OOV_LEN + cum[length:length + n] - cum[:n]
    # Rows are shifted by one (row p + 1 = press p) and padded with zeros, so that the
    # starts t0 - 1 and t0 + 2 exist everywhere; spans past the end are removed below.
    pad = max_len + 4
    le = np.zeros((t_len + 1 + pad, 26), np.float32)
    le[1:t_len + 1] = log_e
    lj = np.zeros(t_len + 1 + pad, np.float32)
    lj[1:t_len + 1] = ljunk
    la = np.zeros(t_len + 1 + pad, np.float32)
    la[1:t_len + 1] = lany
    mi = np.zeros(t_len + 2 + pad, np.float32)
    mi[1:t_len + 2] = miss
    for m, (words, logp) in wm.by_len.items():
        base = (logp + np.log(1.0 - U.P_OOV)).astype(np.float32)
        k = counts[m]
        kinds = [kind for kind in ("miss", "junk", "fix")
                 if k > 0 and 1 <= m + _EXTRA[kind] <= max_len]
        for s in range(0, t_len, block):
            e = min(s + block, t_len)
            n = e - s
            rows = np.arange(s - 1, e + 2) + 1             # starts s-1 .. e+1
            t0 = np.arange(s, e) + 1
            pd = np.zeros((n + 3, len(words)), np.float32)
            best = {kind: np.full((n, k), -np.inf, np.float32) for kind in kinds}
            tmp = np.empty((n, k), np.float32)
            for d in range(m + 1):
                cur = pd[1:n + 1, :k]
                if "junk" in best:
                    np.subtract(cur, pd[2:n + 2, :k], out=tmp)
                    tmp += lj[t0 + d][:, None]
                    np.maximum(best["junk"], tmp, out=best["junk"])
                if "fix" in best:
                    np.subtract(cur, pd[3:n + 3, :k], out=tmp)
                    tmp += (la[t0 + d] + lj[t0 + d + 1])[:, None]
                    np.maximum(best["fix"], tmp, out=best["fix"])
                if d < m:
                    nxt = pd + le[rows + d][:, words[:, d]]
                    if "miss" in best:
                        np.subtract(cur, nxt[0:n, :k], out=tmp)
                        tmp += mi[t0 + d][:, None]
                        np.maximum(best["miss"], tmp, out=best["miss"])
                    pd = nxt
            parts["exact"][s:e, m] = _lse_rows(pd[1:n + 1] + base[None])
            if "miss" in best:
                parts["miss"][s:e, m - 1] = _lse_rows(best["miss"] + pd[0:n, :k] + base[None, :k])
            if "junk" in best:
                parts["junk"][s:e, m + 1] = tol.junk + _lse_rows(
                    best["junk"] + pd[2:n + 2, :k] + base[None, :k])
            if "fix" in best:
                parts["fix"][s:e, m + 2] = tol.fix + _lse_rows(
                    best["fix"] + pd[3:n + 3, :k] + base[None, :k])
    for length in range(1, max_len + 1):
        for part in parts.values():
            part[max(t_len - length + 1, 0):, length] = _NEG
    return parts


def _token_posteriors(kind: str, log_e: np.ndarray, e: np.ndarray, pos: np.ndarray,
                      wm: U.WordModel, lany: np.ndarray, ljunk: np.ndarray, miss: np.ndarray,
                      counts: Dict[int, int]):
    """Tokens of one reading and one length; ``pos`` (n, L) are their presses.

    Returns (class posteriors (n, L, 28); for "miss" the key missing in each of the L + 1
    gaps, (n, L + 1, 26); for "fix" the share of each press that is the erased letter,
    (n, L); None otherwise)."""
    n, length = pos.shape
    gamma = np.zeros((n, length, N_CLASSES))
    free = e[pos] * wm.uni[None, None, :]                  # a letter the lexicon says nothing about
    free = free / np.maximum(free.sum(2, keepdims=True), 1e-300)
    if kind == "oov":
        gamma[:, :, :26] = free
        return gamma, None
    m = length - _EXTRA[kind]
    words, logp = wm.by_len[m]
    if kind != "exact":
        words, logp = words[:counts[m]], logp[:counts[m]]
    w = len(words)
    ones, cols = np.ones(w, np.float32), np.arange(w)
    letter = [csr_matrix((ones, (words[:, i], cols)), shape=(26, w)) for i in range(m)]

    def by_letter(i: int, q: np.ndarray) -> np.ndarray:
        """Shares of the words (n, w) -> shares of the letters they have at place i (n, 26)."""
        return (letter[i] @ q.T).T

    lp = log_e[pos]                                        # (n, L, 26)
    base = logp.astype(np.float32)

    def share(score: np.ndarray) -> np.ndarray:
        q = np.exp(score - score.reshape(n, -1).max(1)[:, None, None])
        return q / q.reshape(n, -1).sum(1)[:, None, None]

    if kind == "exact":
        score = np.tile(base[None], (n, 1))
        for i in range(length):
            score += lp[:, i][:, words[:, i]]
        q = share(score[:, :, None])[:, :, 0]
        for i in range(length):
            gamma[:, i, :26] += by_letter(i, q)
        return gamma, None
    if kind == "miss":                                     # q[., w, d]: letter d of word w has no press
        pre = np.zeros((n, w, m), np.float32)
        suf = np.zeros((n, w, m), np.float32)
        for d in range(m - 1):
            pre[:, :, d + 1] = pre[:, :, d] + lp[:, d][:, words[:, d]]
        for d in range(m - 1, 0, -1):
            suf[:, :, d - 1] = suf[:, :, d] + lp[:, d - 1][:, words[:, d]]
        q = share(pre + suf + base[None, :, None]
                  + miss[pos[:, :1] + np.arange(m)[None, :]][:, None, :])
        upto = np.cumsum(q, axis=2)
        total = upto[:, :, -1]
        for i in range(length):
            gamma[:, i, :26] += by_letter(i, total - upto[:, :, i]) + by_letter(i + 1, upto[:, :, i])
        return gamma, np.stack([by_letter(d, q[:, :, d]) for d in range(m)], axis=1)
    extra = _EXTRA[kind]                                   # q[., w, j]: the extra presses start at offset j
    pre = np.zeros((n, w, m + 1), np.float32)
    suf = np.zeros((n, w, m + 1), np.float32)
    for j in range(m):
        pre[:, :, j + 1] = pre[:, :, j] + lp[:, j][:, words[:, j]]
    for j in range(m - 1, -1, -1):
        suf[:, :, j] = suf[:, :, j + 1] + lp[:, j + extra][:, words[:, j]]
    if kind == "junk":
        cost = ljunk[pos]
    else:
        cost = lany[pos[:, :m + 1]] + ljunk[pos[:, 1:m + 2]]
    q = share(pre + suf + base[None, :, None] + cost[:, None, :])
    upto = np.cumsum(q, axis=2)
    total = upto[:, :, -1]
    at = q.sum(1)                                          # (n, m + 1)
    erased = np.zeros((n, length)) if kind == "fix" else None
    for p in range(length):
        if p <= m - 1:
            gamma[:, p, :26] += by_letter(p, total - upto[:, :, p])              # the extra comes later
        if p >= extra:
            gamma[:, p, :26] += by_letter(p - extra, upto[:, :, p - extra])      # the extra came before
        if kind == "junk":
            gamma[:, p, JUNK] += at[:, p]
        else:
            if p <= m:
                gamma[:, p, :26] += at[:, p][:, None] * free[:, p]               # the wrong letter
                erased[:, p] = at[:, p]
            if 1 <= p <= m + 1:
                gamma[:, p, JUNK] += at[:, p - 1]                                # its backspace
    return gamma, erased


def tolerant_posteriors(lik: np.ndarray, wm: U.WordModel, tol: Tolerance = Tolerance(),
                        miss: Optional[np.ndarray] = None,
                        junk_prior: Optional[np.ndarray] = None,
                        prune: float = 1e-3, block: int = 96) -> EditPosteriors:
    """``unsup.segmental_posteriors`` with one edit per word and spaces that may be missing.

    ``lik`` (T, 28): likelihood of each press being each letter, the space or junk (any
    positive scale per column). ``miss`` (T + 1,): log P(a key has no press) per gap,
    ``tol.miss`` everywhere if None. ``junk_prior`` (T,): added to the log-likelihood of
    junk. See ``edit_priors`` for both."""
    lik = np.asarray(lik, dtype=np.float64)
    t_len = len(lik)
    if t_len == 0:
        return EditPosteriors(np.zeros((0, N_CLASSES)), 0.0, np.zeros(0), np.zeros((1, U.N_SYM)))
    e = np.maximum(lik[:, :26], 1e-12)
    log_e = np.log(e).astype(np.float32)
    lany = np.log(np.maximum(e @ wm.uni, 1e-300))
    ljunk = np.log(np.maximum(lik[:, JUNK], 1e-12))
    if junk_prior is not None:
        ljunk = ljunk + np.asarray(junk_prior, dtype=np.float64)
    miss = np.full(t_len + 1, tol.miss) if miss is None else np.asarray(miss, dtype=np.float64)
    counts = _edit_counts(wm, tol.edit_top)
    parts = _token_scores(log_e, lany, ljunk, miss, wm, tol, counts)
    scores = logsumexp(np.stack([parts[k] for k in _KINDS]), axis=0)
    scores[:, 0] = np.log(U.P_EMPTY)
    max_len = wm.max_len
    log_sp = np.concatenate([np.log(np.maximum(lik[:, U.SPACE], 1e-12)), [_NEG]])
    # fwd[t]: presses before t explained and a token starts at t. The token before it ended
    # with the space at t - 1 (with_space) or with a space that has no press (no_space).
    fwd = np.full(t_len + 1, _NEG)
    fwd[0] = 0.0
    with_space = np.full(t_len + 1, _NEG)
    no_space = np.full(t_len + 1, _NEG)
    for t in range(1, t_len + 1):
        lens = np.arange(0, min(max_len, t - 1) + 1)
        with_space[t] = log_sp[t - 1] + logsumexp(fwd[t - 1 - lens] + scores[t - 1 - lens, lens])
        fwd[t] = with_space[t]
        if t < t_len:
            lens = np.arange(1, min(max_len, t) + 1)
            no_space[t] = miss[t] + logsumexp(fwd[t - lens] + scores[t - lens, lens])
            fwd[t] = np.logaddexp(with_space[t], no_space[t])
    lens = np.arange(0, min(max_len, t_len) + 1)
    total = logsumexp(fwd[t_len - lens] + scores[t_len - lens, lens])
    bwd = np.full(t_len + 2, _NEG)                          # bwd[t]: presses from t on, a token starts at t
    bwd[t_len] = scores[t_len, 0]

    def after(end: np.ndarray, lens: np.ndarray) -> np.ndarray:
        """What follows a token of ``lens`` presses that ends before press ``end``."""
        inside = end < t_len
        at = np.minimum(end, t_len)
        out = np.where(inside, log_sp[at] + bwd[np.minimum(end + 1, t_len + 1)], 0.0)
        gone = np.where(inside & (lens >= 1), miss[at] + bwd[at], _NEG)
        return np.logaddexp(out, gone)

    for t in range(t_len - 1, -1, -1):
        lens = np.arange(0, min(max_len, t_len - t) + 1)
        bwd[t] = logsumexp(scores[t, lens] + after(t + lens, lens))
    post = np.zeros((t_len, N_CLASSES))
    post[:, U.SPACE] = np.exp(with_space[1:] + bwd[1:t_len + 1] - total)
    missed = np.zeros((t_len + 1, U.N_SYM))
    missed[:t_len, U.SPACE] = np.exp(np.minimum(no_space[:t_len] + bwd[:t_len] - total, 0.0))
    erased = np.zeros(t_len)
    for length in range(1, max_len + 1):
        t0 = np.arange(0, t_len - length + 1)
        if len(t0) == 0:
            break
        outside = fwd[t0] + after(t0 + length, np.full(len(t0), length)) - total
        for kind in _KINDS:
            logw = outside + parts[kind][t0, length]
            keep = np.flatnonzero(logw > np.log(prune))
            for s in range(0, len(keep), block):
                kk = keep[s:s + block]
                pos = t0[kk][:, None] + np.arange(length)[None, :]
                gamma, more = _token_posteriors(kind, log_e, e, pos, wm, lany, ljunk, miss, counts)
                weight = np.exp(logw[kk])
                np.add.at(post, pos.ravel(), (gamma * weight[:, None, None]).reshape(-1, N_CLASSES))
                if kind == "miss":
                    gaps = t0[kk][:, None] + np.arange(length + 1)[None, :]
                    np.add.at(missed[:, :26], gaps.ravel(),
                              (more * weight[:, None, None]).reshape(-1, 26))
                elif kind == "fix":
                    np.add.at(erased, pos.ravel(), (more * weight[:, None]).ravel())
    norm = np.maximum(post.sum(1), 1e-12)                  # below 1 only by what was pruned
    return EditPosteriors(post / norm[:, None], float(total), erased / norm, missed)


def polish(sim: np.ndarray, post0: np.ndarray, wm: U.WordModel, tol: Tolerance = Tolerance(),
           rounds: int = 8, k: int = 10, beta: float = 4.0, alpha: float = 0.1,
           miss: Optional[np.ndarray] = None, junk_prior: Optional[np.ndarray] = None,
           log: Optional[Callable[[str], None]] = None) -> Tuple[EditPosteriors, np.ndarray]:
    """``unsup.refine`` continued with the tolerant model: neighbour votes over 28 classes,
    then ``tolerant_posteriors``. ``post0`` (T, 27) is where the exact model ended.

    Returns (the last posteriors, the acoustic probabilities (T, 28))."""
    nb = U._neighbours(sim, k)
    w = np.maximum(np.take_along_axis(sim, nb, axis=1), 1e-6) ** beta
    w /= w.sum(1, keepdims=True)
    post = np.zeros((len(post0), N_CLASSES))
    post[:, :post0.shape[1]] = post0
    result = EditPosteriors(post, 0.0, np.zeros(len(post)), np.zeros((len(post) + 1, U.N_SYM)))
    acoustic = post
    for r in range(rounds):
        acoustic = (w[:, :, None] * result.post[nb]).sum(1)
        acoustic /= np.maximum(acoustic.sum(1, keepdims=True), 1e-9)
        prior = result.post.sum(0) + 1.0
        prior /= prior.sum()
        acoustic = (1.0 - alpha) * acoustic + alpha * prior[None]
        result = tolerant_posteriors(acoustic / prior[None], wm, tol, miss, junk_prior)
        if log:
            log(f"  polish {r + 1}/{rounds}: {result.loglik / len(post):.3f} per key, "
                f"{float(result.post[:, JUNK].sum() + result.erased.sum()):.0f} presses out, "
                f"{float(result.missed.sum()):.0f} keys back")
    return result, acoustic


def left_out(result: EditPosteriors) -> np.ndarray:
    """Which presses are no text: junk is their most probable class, or they are more
    likely than not a letter that a backspace removes."""
    return (result.post.argmax(1) == JUNK) | (result.erased > 0.5)


def put_back(result: EditPosteriors) -> np.ndarray:
    """Which gaps (T + 1; gap t is before press t) more likely than not hold a key that
    has no press."""
    return result.missed.sum(1) > 0.5


def edited_text(result: EditPosteriors) -> str:
    """The most probable key of every press, without the presses that are no text and
    with the keys that had no press."""
    symbols = U.LETTERS + " "
    out, drop, add = [], left_out(result), put_back(result)
    for t in range(len(result.post) + 1):
        if add[t]:
            out.append(symbols[int(result.missed[t].argmax())])
        if t < len(result.post) and not drop[t]:
            out.append(symbols[int(result.post[t, :U.N_SYM].argmax())])
    return "".join(out)
