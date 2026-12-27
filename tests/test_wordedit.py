import numpy as np
import pytest
from scipy.special import logsumexp

from src import unsup as U
from src import wordedit as W
from tests.test_unsup import WORDS, _stream

OFF = W.Tolerance(miss=-1e30, junk=-1e30, fix=-1e30)
SYMBOLS = U.LETTERS + " "


@pytest.fixture(scope="module")
def word_model():
    return U.WordModel(WORDS)


def _symbols(text):
    return [SYMBOLS.index(ch) for ch in text]


def _lik(symbols, strength=6.0):
    """Strong evidence for the given class of every press; -1 = a press that says nothing."""
    symbols = np.asarray(symbols)
    lik = np.full((len(symbols), W.N_CLASSES), 0.2)
    known = symbols >= 0
    lik[np.flatnonzero(known), symbols[known]] = strength
    lik[~known] = 1.0
    return lik


def test_without_edits_it_is_the_exact_model(word_model):
    stream = _stream(n_words=40, seed=3)
    rng = np.random.default_rng(0)
    lik = rng.gamma(0.5, 1.0, size=(len(stream), W.N_CLASSES)) + 0.05
    lik[np.arange(len(stream)), stream] += 1.0
    post, loglik = U.segmental_posteriors(lik[:, :U.N_SYM], word_model, prune=1e-300)
    res = W.tolerant_posteriors(lik, word_model, OFF, prune=1e-300)
    assert res.loglik == pytest.approx(loglik, abs=1e-3)
    assert np.allclose(res.post[:, :U.N_SYM], post, atol=1e-5)
    assert res.post[:, W.JUNK].max() < 1e-9 and res.erased.max() < 1e-9
    assert res.missed.max() < 1e-9
    # and with them the same presses are explained better
    assert W.tolerant_posteriors(lik, word_model).loglik > loglik
    empty = W.tolerant_posteriors(np.zeros((0, W.N_CLASSES)), word_model)
    assert empty.post.shape == (0, W.N_CLASSES) and empty.missed.shape == (1, U.N_SYM)


def _direct(t0, length, log_e, lany, ljunk, miss, wm, tol):
    """The score of one token by enumeration: every word, every place for its edit."""
    span = list(range(t0, t0 + length))
    out = [np.log(U.P_OOV) + U._OOV_LEN + lany[span].sum()]

    def letters(word, presses):
        return sum(log_e[p, c] for c, p in zip(word, presses))

    for m, (words, logp) in wm.by_len.items():
        for word, lp in zip(words, logp + np.log(1.0 - U.P_OOV)):
            if m == length:
                out.append(lp + letters(word, span))
            if m == length + 1:                            # a letter with no press
                out.append(lp + max(miss[t0 + d] + letters(np.delete(word, d), span)
                                    for d in range(m)))
            if m == length - 1:                            # a press that is no letter
                out.append(lp + tol.junk + max(ljunk[t0 + j] + letters(word, span[:j] + span[j + 1:])
                                               for j in range(length)))
            if m == length - 2:                            # a wrong letter and its backspace
                out.append(lp + tol.fix + max(lany[t0 + j] + ljunk[t0 + j + 1]
                                              + letters(word, span[:j] + span[j + 2:])
                                              for j in range(length - 1)))
    return logsumexp(out)


def test_token_scores_match_a_direct_enumeration(word_model):
    rng = np.random.default_rng(1)
    t_len, tol = 13, W.Tolerance()
    e = rng.gamma(0.5, 1.0, size=(t_len, 26)) + 0.05
    log_e = np.log(e).astype(np.float32)
    lany = np.log(e @ word_model.uni)
    ljunk = np.log(rng.gamma(0.5, 1.0, size=t_len) + 0.05)
    miss = tol.miss + rng.normal(0.0, 0.7, size=t_len + 1)
    parts = W._token_scores(log_e, lany, ljunk, miss, word_model, tol,
                            W._edit_counts(word_model, tol.edit_top), block=5)
    scores = logsumexp(np.stack(list(parts.values())), axis=0)
    for length in range(1, word_model.max_len + 1):
        for t0 in range(t_len + 1):
            if t0 + length > t_len:
                assert scores[t0, length] < -1e29          # runs past the last press
            elif length <= 7:                              # longer tokens can only be out of lexicon
                want = _direct(t0, length, log_e.astype(np.float64), lany, ljunk, miss,
                               word_model, tol)
                assert scores[t0, length] == pytest.approx(want, abs=1e-3)


def test_edit_counts_keep_the_most_frequent_words(word_model):
    assert W._edit_counts(word_model, 30000) == {m: len(w) for m, (w, _) in word_model.by_len.items()}
    top3 = W._edit_counts(word_model, 3)                   # casa, la, pe
    assert sum(top3.values()) == 3 and top3[2] == 2 and top3[4] == 1


def test_each_edit_is_read_for_what_it_is(word_model):
    # la casa nu masa tot vine bine sus pe drum la, typed with four accidents
    typed, kinds = [], {}
    for word in "la casa nu masa tot vine bine sus pe drum la".split():
        sym = _symbols(word)
        if word == "casa":                                 # the s has no press
            kinds["gap of s"] = len(typed) + 2
            sym = sym[:2] + sym[3:]
        if word == "masa":                                 # a stray peak after "ma"
            kinds["junk"] = len(typed) + 2
            sym = sym[:2] + [-1] + sym[2:]
        if word == "vine":                                 # "vix", backspace, "ne"
            kinds["wrong"] = len(typed) + 2
            sym = sym[:2] + _symbols("x") + [-1] + sym[2:]
        typed += sym
        if word == "sus":                                  # no press of the space bar
            kinds["gap of space"] = len(typed)
        else:
            typed.append(U.SPACE)
    res = W.tolerant_posteriors(_lik(typed), word_model)
    assert np.allclose(res.post.sum(1), 1.0)
    assert res.missed[kinds["gap of s"]].argmax() == U.LETTERS.index("s")
    assert res.missed[kinds["gap of s"]].sum() > 0.8
    assert res.post[kinds["junk"], W.JUNK] > 0.8
    assert res.erased[kinds["wrong"]] > 0.8 and res.post[kinds["wrong"] + 1, W.JUNK] > 0.8
    assert res.missed[kinds["gap of space"], U.SPACE] > 0.8
    others = np.ones(len(typed), bool)
    others[[kinds["junk"], kinds["wrong"], kinds["wrong"] + 1]] = False
    assert (res.post[others, W.JUNK] + res.erased[others]).max() < 0.2
    assert W.edited_text(res).strip() == "la casa nu masa tot vine bine sus pe drum la"
    # the exact model has to take the broken words for something else
    exact = U.segmental_posteriors(_lik(typed)[:, :U.N_SYM], word_model)[0]
    assert "casa" not in U.keys_text(exact) and "vine" not in U.keys_text(exact)


def test_edited_text_writes_only_what_it_is_sure_of():
    post = np.zeros((3, W.N_CLASSES))
    post[0, U.LETTERS.index("a")] = 1.0
    post[1, [U.LETTERS.index("b"), W.JUNK]] = 0.3, 0.4     # junk is its likeliest class: left out
    post[1, U.LETTERS.index("d")] = 0.3
    post[2, [U.LETTERS.index("c"), W.JUNK]] = 0.6, 0.4
    missed = np.zeros((4, U.N_SYM))
    missed[0, [U.LETTERS.index("x"), U.LETTERS.index("z")]] = 0.4, 0.2     # likelier there than not
    missed[2, U.LETTERS.index("y")] = 0.4                  # likelier not
    missed[3, U.SPACE] = 0.85
    res = W.EditPosteriors(post, 0.0, np.zeros(3), missed)
    assert W.left_out(res).tolist() == [False, True, False]
    assert W.put_back(res).tolist() == [True, False, False, True]
    assert W.edited_text(res) == "xac "
    erased = np.array([0.0, 0.0, 0.6])                     # a letter a backspace removed
    assert W.edited_text(W.EditPosteriors(post, 0.0, erased, missed)) == "xa "


def test_edit_priors_from_rejected_peaks_and_doubtful_presses():
    presses = np.array([1.0, 2.0, 3.0])
    others = np.array([0.5, 1.01, 1.5, 2.6, 3.5])          # 1.01 is the press at 1.0 again
    prob = np.array([0.3, 0.9, 0.01, 0.9, 0.2])
    miss, junk = W.edit_priors(presses, others, prob, press_prob=np.array([0.99, 0.6, 0.9]))
    assert np.allclose(np.exp(miss), [0.3, W.MISS_FLOOR, W.MISS_CAP, 0.2])
    assert junk[1] > 0 > junk[2] > junk[0]                 # the doubtful press is the likelier junk
    miss, junk = W.edit_priors(presses, np.array([]), np.array([]))
    assert junk is None and np.allclose(np.exp(miss), W.MISS_FLOOR)
    assert W.edit_priors(np.array([]), others, prob)[0].shape == (1,)


def test_polish_recovers_keys_from_a_stream_with_accidents(word_model):
    rng = np.random.default_rng(5)
    stream = _stream(n_words=90, seed=4)
    keep = rng.random(len(stream)) > 0.07                  # 7% of the presses are lost
    typed = []
    for sym, kept in zip(stream, keep):
        if kept:
            typed.append(sym)
        if rng.random() < 0.05:
            typed.append(W.JUNK)                           # and some peaks are no key at all
    typed = np.array(typed)
    sim = (typed[:, None] == typed[None, :]) * 0.8 + rng.random((len(typed),) * 2) * 0.1
    sim = np.maximum(sim, sim.T).astype(np.float32)
    is_key = typed != W.JUNK
    post0 = np.full((len(typed), U.N_SYM), 1.0 / U.N_SYM)
    known = (rng.random(len(typed)) < 0.5) & is_key        # the exact model starts from half the keys
    post0[known] = np.eye(U.N_SYM)[typed[known]]
    exact, _, _ = U.refine(sim, post0, word_model, iters=4)
    said = []
    res, acoustic = W.polish(sim, exact, word_model, rounds=4, log=said.append)
    assert res.post.shape == (len(typed), W.N_CLASSES) and acoustic.shape == res.post.shape
    assert len(said) == 4 and "polish 4/4" in said[-1]
    before = (exact.argmax(1)[is_key] == typed[is_key]).mean()
    after = (res.post.argmax(1)[is_key] == typed[is_key]).mean()
    assert after > before and after > 0.9
    assert (res.post[~is_key, W.JUNK] > 0.5).mean() > 0.6  # junk sounds like junk
    assert (res.post[is_key, W.JUNK] > 0.5).mean() < 0.02


def test_decode_recording_polishes_what_the_exact_model_found(tmp_path, monkeypatch):
    from tests.test_pressdet import _keyboard
    audio, _ = _keyboard(9, n_presses=260)
    lex = tmp_path / "ro.txt"
    lex.write_text("\n".join(f"{w} {int(c)}" for w, c in WORDS.items()), encoding="utf-8")
    text = _stream(n_words=200, seed=2)

    def fake_decode(sim, word_models, n_clusters=40, seed=0, log=None, **kw):
        post = np.full((len(sim), U.N_SYM), 0.01)
        post[np.arange(len(sim)), text[:len(sim)]] = 1.0
        post /= post.sum(1, keepdims=True)
        return post, post.copy(), 0.5, next(iter(word_models))

    monkeypatch.setattr(U, "decode_presses", fake_decode)
    monkeypatch.setattr(U, "split_presses",
                        lambda sim, filtered, peaks, *a, **kw: np.arange(len(peaks)) % 2 == 0)
    said = []
    res = U.decode_recording(audio, lexicon_files=[lex], log=said.append)
    n = int(res.is_press.sum())
    assert res.posteriors.shape == (n, W.N_CLASSES) and res.edits.missed.shape == (n + 1, U.N_SYM)
    assert len(res.raw_text) == n and res.exact_text and res.gain_per_key == pytest.approx(0.5)
    assert sum("polish" in line for line in said) == 8
    plain = U.decode_recording(audio, lexicon_files=[lex], tolerant=False)
    assert plain.posteriors.shape == (n, U.N_SYM) and plain.edits is None
    assert plain.text == plain.exact_text == res.exact_text


def test_decode_script_can_switch_the_polishing_off_and_scores_plain_text():
    from tests.test_pressdet import _script
    script = _script("unsupervised_decode")
    parser = script.build_parser()
    assert parser.parse_args(["--audio", "x.wav", "--exact"]).exact
    assert not parser.parse_args(["--audio", "x.wav"]).exact
    assert script._plain("Ana are 2 mere.\n  Bine!") == "ana are mere bine"
