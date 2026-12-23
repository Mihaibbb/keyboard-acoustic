import numpy as np
import pytest

from src import config as C
from src import unsup as U

WORDS = {"casa": 50.0, "masa": 30.0, "vine": 25.0, "sus": 20.0, "pe": 40.0, "la": 45.0,
         "nu": 35.0, "apoi": 15.0, "lemn": 10.0, "drum": 12.0, "tot": 22.0, "bine": 18.0,
         "mic": 9.0, "frig": 7.0, "o": 30.0, "geam": 6.0, "vechi": 8.0, "zid": 5.0}


def _stream(n_words=260, seed=0):
    """Text sampled from WORDS as symbol indices (letters 0..25, space 26)."""
    rng = np.random.default_rng(seed)
    words = list(WORDS)
    p = np.array([WORDS[w] for w in words])
    out = []
    for w in rng.choice(words, size=n_words, p=p / p.sum()):
        out += [U.LETTERS.index(ch) for ch in w] + [U.SPACE]
    return np.array(out)


@pytest.fixture(scope="module")
def word_model():
    return U.WordModel(WORDS)


def test_read_word_probs_mixes_files_and_drops_non_letters(tmp_path):
    ro = tmp_path / "ro.txt"
    ro.write_text("să 60\nsa 20\nyahoo.ca 10\nbroken line here\ncasă 20\n", encoding="utf-8")
    en = tmp_path / "en.txt"
    en.write_text("the 90\nsa 10\n", encoding="utf-8")
    wp = U.read_word_probs([ro, en])
    assert set(wp) == {"sa", "casa", "the"}
    assert wp["sa"] == pytest.approx((80 / 100 + 10 / 100) / 2)
    with pytest.raises(ValueError):
        U.read_word_probs([])
    empty = tmp_path / "empty.txt"
    empty.write_text("123 5\n")
    with pytest.raises(ValueError):
        U.read_word_probs([empty])


def test_word_model_groups_words_by_length(word_model):
    words, logp = word_model.by_len[4]
    assert words.shape[1] == 4 and len(words) == len(logp)
    assert "".join(U.LETTERS[i] for i in words[np.argmax(logp)]) == "casa"
    assert word_model.uni.sum() == pytest.approx(1.0)
    assert word_model.length_probs.sum() == pytest.approx(1.0)
    assert word_model.length_probs[2] > word_model.length_probs[5]


def test_xcorr_similarity_ignores_a_small_shift_but_not_the_shape():
    rng = np.random.default_rng(0)
    t = np.arange(400) / U.SIM_SR
    a = np.exp(-t * 300) * np.sin(2 * np.pi * 900 * t)
    b = np.exp(-t * 300) * np.sin(2 * np.pi * 1700 * t + 1.0)
    shifted = np.concatenate([np.zeros(30), a[:-30]])            # 1.4 ms later
    w = np.stack([a, shifted, b]) + rng.normal(0, 1e-3, (3, 400))
    sim = U.xcorr_similarity(w.astype(np.float32))
    assert sim.shape == (3, 3) and np.allclose(sim, sim.T)
    assert sim[0, 1] > 0.9                                       # same sound, shifted
    assert sim[0, 2] < 0.6                                       # another sound
    far = np.concatenate([np.zeros(150), a[:-150]])              # 6.8 ms: beyond the lag range
    assert U.xcorr_similarity(np.stack([a, far]).astype(np.float32))[0, 1] < sim[0, 1]


def test_lowband_windows_shape_and_empty():
    audio = np.random.default_rng(0).normal(0, 0.1, C.SR)
    w = U.lowband_windows(audio, np.array([5000, 20000]))
    assert w.shape == (2, C.WINDOW_SAMPLES * U.SIM_SR // C.SR)
    assert U.lowband_windows(audio, np.array([], dtype=np.int64)).shape[0] == 0


def test_find_space_learns_the_space_cluster(word_model):
    stream = _stream()
    loglik, post = U.find_space(stream, 27, word_model.length_probs,
                                np.random.default_rng(0), restarts=16, iters=30)
    best = post[:, np.argmax(loglik)] > 0.5
    assert (best == (stream == U.SPACE)).mean() > 0.95


def test_space_candidates_are_distinct_masks(word_model):
    stream = _stream()
    masks = U.space_candidates(stream, 27, word_model.length_probs,
                               np.random.default_rng(0), restarts=32)
    assert 1 <= len(masks) <= 4
    assert any((m == (stream == U.SPACE)).mean() > 0.95 for m in masks)
    for i, a in enumerate(masks):
        for b in masks[:i]:
            assert (a != b).any()


def test_dict_em_solves_a_substitution_and_the_likelihood_picks_it(word_model):
    stream = _stream()
    perm = np.random.default_rng(1).permutation(27)              # cluster id of every symbol
    obs = perm[stream]
    is_space = stream == U.SPACE
    rng = np.random.default_rng(0)
    runs = [U.dict_em(obs, 27, is_space, word_model, rng, iters=30) for _ in range(8)]
    emission, loglik, gamma = max(runs, key=lambda r: r[1])
    letters = ~is_space
    assert (gamma[letters].argmax(1) == stream[letters]).mean() > 0.9
    assert emission.shape == (26, 27) and np.allclose(emission.sum(1), 1.0)
    # a wrong space set explains the stream worse
    wrong = stream == U.LETTERS.index("a")
    assert max(U.dict_em(obs, 27, wrong, word_model, rng, iters=30)[1] for _ in range(4)) < loglik


def test_segmental_posteriors_recover_letters_and_spaces(word_model):
    stream = _stream(n_words=60, seed=3)
    rng = np.random.default_rng(0)
    lik = np.full((len(stream), U.N_SYM), 0.4)
    lik[np.arange(len(stream)), stream] = 1.0                    # weak evidence for the truth
    noisy = rng.random(len(stream)) < 0.25                       # a quarter of the keys say nothing
    lik[noisy] = 1.0
    post, loglik = U.segmental_posteriors(lik, word_model)
    assert post.shape == (len(stream), U.N_SYM) and np.allclose(post.sum(1), 1.0)
    assert (lik.argmax(1) == stream).mean() < 0.85
    assert (post.argmax(1) == stream).mean() > 0.9
    # the same evidence attached to the wrong positions is not text: lower likelihood
    _, shuffled_ll = U.segmental_posteriors(lik[rng.permutation(len(stream))], word_model)
    assert loglik > shuffled_ll
    empty, ll0 = U.segmental_posteriors(np.zeros((0, U.N_SYM)), word_model)
    assert empty.shape == (0, U.N_SYM) and ll0 == 0.0


def test_refine_spreads_labels_over_the_similarity_graph(word_model):
    stream = _stream(n_words=80, seed=4)
    rng = np.random.default_rng(0)
    sim = (stream[:, None] == stream[None, :]) * 0.8 + rng.random((len(stream),) * 2) * 0.1
    sim = np.maximum(sim, sim.T).astype(np.float32)
    post0 = np.full((len(stream), U.N_SYM), 1.0 / U.N_SYM)
    known = rng.random(len(stream)) < 0.5                        # half the keys start unknown
    post0[known] = np.eye(U.N_SYM)[stream[known]]
    post, acoustic, loglik = U.refine(sim, post0, word_model, iters=4)
    assert (post0.argmax(1) == stream).mean() < 0.6
    assert (post.argmax(1) == stream).mean() > 0.95
    assert acoustic.shape == post.shape and loglik > 0
    assert U.keys_text(post[:5]) == "".join((U.LETTERS + " ")[i] for i in stream[:5])


def _key_wave(sym, rng, n):
    """A decaying two-tone click, different for every key, with a little jitter."""
    t = np.arange(n) / C.SR
    f1, f2 = 400.0 + 61.0 * sym, 900.0 + 37.0 * ((sym * 7) % 27)
    amp = rng.uniform(0.6, 1.0)
    return amp * np.exp(-t * 260.0) * (np.sin(2 * np.pi * f1 * t) + 0.6 * np.sin(2 * np.pi * f2 * t))


def test_decode_presses_reads_a_synthetic_keyboard(word_model):
    stream = _stream(n_words=170, seed=5)
    rng = np.random.default_rng(0)
    n = U.lowband_windows(np.zeros(C.SR), np.array([1000])).shape[1] * C.SR // U.SIM_SR
    waves = np.stack([_key_wave(s, rng, n) for s in stream]) + rng.normal(0, 0.02, (len(stream), n))
    low = U.resample_poly(waves, U.SIM_SR, C.SR, axis=1).astype(np.float32)
    sim = U.xcorr_similarity(low)
    post, acoustic, gain, language = U.decode_presses(sim, {"toy": word_model}, n_clusters=30,
                                                      restarts=6, seed=0)
    assert language == "toy" and gain > 0.5
    assert (post.argmax(1) == stream).mean() > 0.9


def test_decode_recording_refuses_what_it_cannot_do(tmp_path):
    lex = tmp_path / "ro.txt"
    lex.write_text("\n".join(f"{w} {int(c)}" for w, c in WORDS.items()), encoding="utf-8")
    silence = np.zeros(C.SR * 2, dtype=np.float32)
    with pytest.raises(ValueError, match="peaks"):
        U.decode_recording(silence, lexicon_files=[lex])
    with pytest.raises(ValueError, match="word frequency"):
        U.decode_recording(silence, lexicon_files=[], )


def test_unsupervised_decode_script_reports_clean_errors(tmp_path, capsys):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "scripts" / "unsupervised_decode.py"
    spec = importlib.util.spec_from_file_location("unsupervised_decode", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(SystemExit) as e:
        mod.main(["--audio", str(tmp_path / "missing.wav")])
    assert e.value.code == 1 and "nu există" in capsys.readouterr().err
    import soundfile as sf
    wav = tmp_path / "quiet.wav"
    sf.write(wav, np.zeros(C.SR, dtype=np.float32), C.SR)
    with pytest.raises(SystemExit) as e:
        mod.main(["--audio", str(wav), "--lexicon", str(tmp_path / "nolex.txt")])
    assert e.value.code == 1 and "listele de frecvență" in capsys.readouterr().err
    lex = tmp_path / "ro.txt"
    lex.write_text("casa 5\nmasa 3\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        mod.main(["--audio", str(wav), "--lexicon", str(lex)])
    assert e.value.code == 1 and "Eroare" in capsys.readouterr().err
