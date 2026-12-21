"""Word-level decoding: beam search over the acoustic key probabilities, constrained
by a word lexicon with unigram frequencies.

The char-trigram decoder in ``decode.py`` learns only from the text typed in the
training sessions, so it knows almost none of the words in a new recording. Here the
language knowledge comes from a frequency word list instead (one ``word count`` pair
per line, e.g. the hermitdave/FrequencyWords lists), and the search can also

- **skip** a peak (a key release or noise that got past the press detector), and
- **insert** a letter or a space that has no peak (a press the segmenter missed),

which the per-peak decoders cannot do: they emit exactly one key per peak.

Words outside the lexicon stay possible: they are scored by the char LM plus a fixed
penalty. This is a trade-off, not a guarantee: a short out-of-lexicon token that is
close to a frequent lexicon word can still be rewritten into it, or have letters
skipped or inserted (e.g. "pls" -> "plus", "brb" -> "barb"), especially without a
press detector (``press_prob``).
"""
from __future__ import annotations

import math
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import config as C
from .decode import CharLM, _lm_context

NEG_INF = float("-inf")
# Detector threshold to use in front of this decoder. Far below the 0.6 of the
# per-peak path: the decoder weighs each peak's press probability against the
# words it would make, so it should see the doubtful peaks instead of losing them.
PRESS_THRESHOLD = 0.05
_LETTERS = frozenset("abcdefghijklmnopqrstuvwxyz")
# Score of one letter inside an out-of-lexicon word when no char LM is given.
_UNIFORM_CHAR = -math.log(26.0)


def strip_diacritics(word: str) -> str:
    """Lowercase and drop combining marks: the keyboard stream has no diacritics."""
    decomposed = unicodedata.normalize("NFD", word.lower())
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


class Lexicon:
    """Trie over the lexicon words, with the unigram log-probability at each word
    end and, at every node, the best log-probability of any word below it.

    The second value is the usual LM lookahead: a partial word is scored with the
    best completion it can still reach, so a hypothesis is not pruned for being in
    the middle of a rare-looking prefix of a frequent word.
    """

    def __init__(self, word_probs: Dict[str, float]):
        total = float(sum(word_probs.values()))
        if total <= 0.0:
            raise ValueError("empty lexicon")
        self.children: List[Dict[str, int]] = [{}]
        self.word_logp: List[float] = [NEG_INF]
        self.best: List[float] = [NEG_INF]
        for word, p in word_probs.items():
            if p <= 0.0 or not word or not set(word) <= _LETTERS:
                continue
            lp = math.log(p / total)
            node = 0
            for ch in word:
                nxt = self.children[node].get(ch)
                if nxt is None:
                    nxt = len(self.children)
                    self.children[node][ch] = nxt
                    self.children.append({})
                    self.word_logp.append(NEG_INF)
                    self.best.append(NEG_INF)
                node = nxt
                if lp > self.best[node]:
                    self.best[node] = lp
            self.word_logp[node] = max(self.word_logp[node], lp)
        self.n_words = sum(lp > NEG_INF for lp in self.word_logp)
        if self.n_words == 0:
            raise ValueError("no usable word in the lexicon")

    def __len__(self) -> int:
        return self.n_words

    def __contains__(self, word: str) -> bool:
        node = 0
        for ch in word:
            node = self.children[node].get(ch)
            if node is None:
                return False
        return self.word_logp[node] > NEG_INF

    @classmethod
    def from_files(cls, paths: Iterable[Path]) -> "Lexicon":
        """Merge frequency lists (``word count`` per line), one per language.

        Each list is normalised to probabilities before mixing, so a language with
        a bigger corpus does not drown the others. Entries that are not plain a-z
        after removing diacritics (``two-``, ``yahoo.ca``) are dropped."""
        paths = [Path(p) for p in paths]
        if not paths:
            raise ValueError("no lexicon file given")
        mixed: Dict[str, float] = {}
        for path in paths:
            counts: Dict[str, float] = {}
            with open(path, encoding="utf-8-sig") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) != 2:
                        continue
                    word = strip_diacritics(parts[0])
                    if not word or not set(word) <= _LETTERS:
                        continue
                    try:
                        counts[word] = counts.get(word, 0.0) + float(parts[1])
                    except ValueError:
                        continue
            total = sum(counts.values())
            if total <= 0.0:
                raise ValueError(f"no usable word in {path}")
            for word, c in counts.items():
                mixed[word] = mixed.get(word, 0.0) + c / total / len(paths)
        return cls(mixed)


def default_lexicon_files(folder: Path) -> List[Path]:
    """Every ``*.txt`` frequency list in ``folder`` (sorted), or [] if none."""
    folder = Path(folder)
    return sorted(folder.glob("*.txt")) if folder.is_dir() else []


class _Node:
    """Immutable chain of emitted characters; backspace is ``node.parent``.

    Besides the character it carries everything the LM needs about the current
    word, so undoing a character also undoes its score:
      trie   lexicon node of the current word (0 = at a word start, -1 = the word
             has left the lexicon)
      wbase  weighted LM score of all completed words
      oovc   char-LM score of the current word's letters (its out-of-lexicon score)
      lmc    wbase + the current word's provisional score (what the beam compares)
    """
    __slots__ = ("parent", "ch", "trie", "wbase", "oovc", "lmc")

    def __init__(self, parent, ch, trie, wbase, oovc, lmc):
        self.parent = parent
        self.ch = ch
        self.trie = trie
        self.wbase = wbase
        self.oovc = oovc
        self.lmc = lmc


class _Hyp:
    __slots__ = ("ac", "node", "parent", "key", "peak")

    def __init__(self, ac, node, parent, key, peak):
        self.ac = ac          # acoustic score (+ skip / insertion penalties)
        self.node = node
        self.parent = parent
        self.key = key        # emitted key, or None for a skipped peak
        self.peak = peak      # index of the consumed peak, -1 for an inserted key


def lexicon_decode(
    probs: np.ndarray,
    classes: Sequence[str],
    lexicon: Lexicon,
    charlm: Optional[CharLM] = None,
    press_prob: Optional[np.ndarray] = None,
    lam: float = 0.5,
    oov_pen: float = -6.0,
    word_pen: float = 0.0,
    space_pen: float = -14.0,
    skip_pen: float = -2.0,
    ins_pen: float = -2.0,
    det_weight: float = 1.0,
    press_prior: float = 0.63,
    beam_width: int = 48,
    topk: int = 6,
    force_labels: Optional[Sequence[str]] = None,
    aligned: bool = False,
):
    """Decode one stream of peaks (time order) into keys.

    Parameters
    ----------
    probs : (n_peaks, n_classes) acoustic probabilities (``model.predict_proba``).
    classes : labels of the columns.
    lexicon : the word trie.
    charlm : char LM for the letters of out-of-lexicon words (uniform if None).
    press_prob : per-peak probability of being a real press (the detector's
        output). Skipping a peak costs ``skip_pen + det_weight*log(1-p)`` and
        emitting a key gains ``det_weight*log(p)``. Without a detector every peak
        gets ``press_prior`` instead (about the share of peaks that are presses
        when nothing filters them).
    lam : weight of the language score against the acoustic score.
    oov_pen : extra log-score of a word that is not in the lexicon.
    word_pen : log-score added per completed word (negative discourages splitting
        the stream into many short words).
    space_pen : log-score of a space that follows another space (or opens a line).
        A space closes a word and the word pays for it; a second one would be free,
        so without this a doubtful letter is cheapest to explain as a space.
    ins_pen : log-score of emitting a letter / space that has no peak.
    force_labels : the classifier's own label per peak, always kept as a candidate.
    aligned : return ``[(peak_index, key)]`` instead of the keys; an inserted key
        has peak index -1. Skipped peaks do not appear.

    The default weights were tuned on out-of-fold decodes of the training sessions
    (each session classified by models that had not seen it), with the detector
    threshold at ``PRESS_THRESHOLD``; see reports/experiments.md.

    The result can be shorter or longer than ``probs``. Backspaces are returned as
    keys, so ``text.final_chars`` rebuilds the text exactly as for any key stream.
    """
    probs = np.asarray(probs, dtype=np.float64)
    n = probs.shape[0]
    if n == 0:
        return []
    classes = [str(c) for c in classes]
    col = {c: i for i, c in enumerate(classes)}
    logp = np.log(probs + 1e-12)
    order_desc = np.argsort(-probs, axis=1)[:, :topk]
    if press_prob is None:
        press_prob = np.full(n, float(press_prior))
    pp = np.clip(np.asarray(press_prob, dtype=np.float64), 0.02, 0.98)
    emit_bonus = det_weight * np.log(pp)
    skip_cost = skip_pen + det_weight * np.log(1.0 - pp)

    children, word_logp, best = lexicon.children, lexicon.word_logp, lexicon.best
    k_ctx = (charlm.order - 1) if charlm is not None else 0
    char_cache: Dict[Tuple[Tuple[str, ...], str], float] = {}

    def char_score(node: _Node, ch: str) -> float:
        if charlm is None:
            return _UNIFORM_CHAR
        key = (_lm_context(node, k_ctx), ch)
        v = char_cache.get(key)
        if v is None:
            v = char_cache[key] = charlm.logprob(ch, key[0])
        return v

    def add_letter(node: _Node, ch: str) -> _Node:
        oovc = node.oovc + char_score(node, ch)
        nxt = children[node.trie].get(ch) if node.trie >= 0 else None
        if nxt is not None:
            return _Node(node, ch, nxt, node.wbase, oovc, node.wbase + lam * best[nxt])
        return _Node(node, ch, -1, node.wbase, oovc, node.wbase + lam * (oov_pen + oovc))

    def closed(node: _Node) -> float:
        """LM score of everything up to and including the current word, closed."""
        if node.trie == 0:
            return node.wbase                          # no word in progress
        score = oov_pen + node.oovc
        if node.trie > 0 and word_logp[node.trie] > score:
            score = word_logp[node.trie]
        return node.wbase + lam * (score + word_pen)

    def add_boundary(node: _Node, ch: str) -> _Node:
        base = closed(node)
        if ch == " " and node.trie == 0 and node.ch in " \n":
            base += lam * space_pen
        return _Node(node, ch, 0, base, 0.0, base)

    def apply(node: _Node, key: str) -> _Node:
        if key == "backspace":
            return node.parent if node.parent is not None else node
        if key == "space":
            return add_boundary(node, " ")
        if key == "enter":
            return add_boundary(node, "\n")
        if key == "tab":
            return add_boundary(node, "\t")
        if len(key) == 1:
            # digits / punctuation end the word like a space does
            return add_letter(node, key) if key in _LETTERS else add_boundary(node, key)
        return node                                    # shift etc.: no text effect

    def state(node: _Node):
        """Hypotheses that agree on this can be merged (the LM is a unigram)."""
        if node.trie == 0:
            # the next space costs space_pen only after ' ' / '\n' (add_boundary)
            return (0, node.ch in " \n")
        if node.trie > 0:
            return node.trie
        return (node.ch, node.parent.ch if node.parent is not None else "")

    def prune(hyps: List[_Hyp]) -> List[_Hyp]:
        merged: Dict[object, _Hyp] = {}
        for h in hyps:
            s = state(h.node)
            o = merged.get(s)
            if o is None or h.ac + h.node.lmc > o.ac + o.node.lmc:
                merged[s] = h
        out = sorted(merged.values(), key=lambda h: h.ac + h.node.lmc, reverse=True)
        return out[:beam_width]

    def with_insertions(hyps: List[_Hyp]) -> List[_Hyp]:
        """Add, for each hypothesis, the variants with one extra key that has no
        peak: a letter that continues a lexicon word, or a space after a word."""
        out = list(hyps)
        for h in hyps:
            t = h.node.trie
            if t < 0:
                continue
            for ch in children[t]:
                out.append(_Hyp(h.ac + ins_pen, add_letter(h.node, ch), h, ch, -1))
            if t > 0 and word_logp[t] > NEG_INF:
                out.append(_Hyp(h.ac + ins_pen, add_boundary(h.node, " "), h, "space", -1))
        return out

    root = _Node(None, "\n", 0, 0.0, 0.0, 0.0)
    beam = [_Hyp(0.0, root, None, None, -1)]
    use_ins = ins_pen > NEG_INF
    if use_ins:
        beam = prune(with_insertions(beam))
    none_i = col.get(C.NONE_LABEL)
    for i in range(n):
        cands = [int(c) for c in order_desc[i]]
        if force_labels is not None:
            fi = col.get(str(force_labels[i]))
            if fi is not None and fi not in cands:
                cands.append(fi)
        # NONE_LABEL is not a key: "not a press" is what skipping the peak means
        cands = [c for c in cands if c != none_i] or \
            [next(int(c) for c in np.argsort(-probs[i]) if c != none_i)]
        li, bonus = logp[i], emit_bonus[i]
        new: List[_Hyp] = []
        for h in beam:
            for ci in cands:
                key = classes[ci]
                new.append(_Hyp(h.ac + li[ci] + bonus, apply(h.node, key), h, key, i))
            new.append(_Hyp(h.ac + skip_cost[i], h.node, h, None, i))
        beam = prune(new)
        if use_ins:
            beam = prune(with_insertions(beam))

    final = max(beam, key=lambda h: h.ac + closed(h.node))
    out: List[Tuple[int, str]] = []
    cur: Optional[_Hyp] = final
    while cur is not None and cur.parent is not None:
        if cur.key is not None:
            out.append((cur.peak, cur.key))
        cur = cur.parent
    out.reverse()
    return out if aligned else [k for _, k in out]
