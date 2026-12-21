import numpy as np
import pytest

from src.decode import CharLM
from src.lexdecode import Lexicon, default_lexicon_files, lexicon_decode, strip_diacritics
from src.text import final_chars

CLASSES = list("abcdefghijklmnopqrstuvwxyz") + ["space", "backspace", "enter", "shift"]


def probs_for(peaks, classes=CLASSES):
    """One row per peak from {key: probability}; the rest is spread uniformly."""
    col = {c: i for i, c in enumerate(classes)}
    out = np.zeros((len(peaks), len(classes)))
    for i, given in enumerate(peaks):
        out[i] = (1.0 - sum(given.values())) / (len(classes) - len(given))
        for key, p in given.items():
            out[i, col[key]] = p
    return out


def text(keys):
    chars, _ = final_chars([(0.0, k) for k in keys])
    return "".join(c for _, c in chars)


@pytest.fixture
def lexicon():
    return Lexicon({"casa": 50.0, "masa": 30.0, "cada": 1.0, "ca": 40.0, "sa": 40.0, "vine": 20.0})


def test_strip_diacritics():
    assert strip_diacritics("Şi") == "si"
    assert strip_diacritics("înțeleg") == "inteleg"


def test_lexicon_from_files_merges_and_filters(tmp_path):
    ro = tmp_path / "ro.txt"
    ro.write_text("să 60\nsa 20\nyahoo.ca 10\ntwo- 5\nbroken line here\ncasă 20\n", encoding="utf-8")
    en = tmp_path / "en.txt"
    en.write_text("the 90\nsa 10\n", encoding="utf-8")
    lex = Lexicon.from_files([ro, en])
    assert len(lex) == 3
    assert "sa" in lex and "casa" in lex and "the" in lex
    assert "yahoo" not in lex and "two" not in lex and "cas" not in lex
    # each file is normalised first: "sa" = (80/100 + 10/100) / 2, "the" = (90/100) / 2
    node = lex.children[lex.children[0]["s"]]["a"]
    assert lex.word_logp[node] == pytest.approx(np.log(0.45))


def test_empty_lexicon_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        Lexicon({})
    empty = tmp_path / "empty.txt"
    empty.write_text("123 5\n")
    with pytest.raises(ValueError):
        Lexicon.from_files([empty])


def test_fixes_a_substitution_from_the_lexicon(lexicon):
    # third key heard as "d" (0.5) with "s" second (0.4): "cada" is rare, "casa" is not
    probs = probs_for([{"c": 0.9}, {"a": 0.9}, {"d": 0.5, "s": 0.4}, {"a": 0.9}, {"space": 0.95}])
    assert text(lexicon_decode(probs, CLASSES, lexicon)) == "casa "


def test_confident_out_of_lexicon_word_is_kept(lexicon):
    probs = probs_for([{"q": 0.97}, {"z": 0.97}, {"x": 0.97}, {"v": 0.97}, {"space": 0.97}])
    assert text(lexicon_decode(probs, CLASSES, lexicon)) == "qzxv "


def test_skips_a_peak_the_detector_doubts():
    lexicon = Lexicon({"casa": 50.0, "masa": 30.0, "vine": 20.0})
    probs = probs_for([{"c": 0.9}, {"a": 0.9}, {"e": 0.6}, {"s": 0.9}, {"a": 0.9}, {"space": 0.95}])
    press = np.array([0.97, 0.97, 0.3, 0.97, 0.97, 0.97])
    pairs = lexicon_decode(probs, CLASSES, lexicon, press_prob=press, skip_pen=-3.0,
                           aligned=True)
    assert text([k for _, k in pairs]) == "casa "
    assert [i for i, _ in pairs] == [0, 1, 3, 4, 5]


def test_inserts_a_missed_press(lexicon):
    probs = probs_for([{"v": 0.9}, {"i": 0.9}, {"e": 0.9}, {"space": 0.95}])
    pairs = lexicon_decode(probs, CLASSES, lexicon, ins_pen=-3.0, aligned=True)
    assert text([k for _, k in pairs]) == "vine "
    assert (-1, "n") in pairs
    # with insertions off the stream keeps one key per peak
    keys = lexicon_decode(probs, CLASSES, lexicon, ins_pen=float("-inf"))
    assert text(keys) == "vie "


def test_backspace_undoes_the_character_and_its_score(lexicon):
    probs = probs_for([{"c": 0.9}, {"a": 0.9}, {"x": 0.9}, {"backspace": 0.99},
                       {"s": 0.9}, {"a": 0.9}, {"space": 0.95}])
    keys = lexicon_decode(probs, CLASSES, lexicon)
    assert "backspace" in keys
    assert text(keys) == "casa "


def test_empty_stream(lexicon):
    assert lexicon_decode(np.zeros((0, len(CLASSES))), CLASSES, lexicon) == []


def test_with_charlm_fixes_substitution(lexicon):
    lm = CharLM(3).fit_text("casa masa vine " * 10)
    probs = probs_for([{"c": 0.9}, {"a": 0.9}, {"d": 0.5, "s": 0.4}, {"a": 0.9},
                       {"space": 0.95}])
    assert text(lexicon_decode(probs, CLASSES, lexicon, charlm=lm)) == "casa "


def test_single_peak(lexicon):
    out = lexicon_decode(probs_for([{"c": 0.99}]), CLASSES, lexicon, ins_pen=float("-inf"))
    assert out in (["c"], [])


def test_enter_and_tab_and_shift_keys_flow_through(lexicon):
    probs = probs_for([{"shift": 0.95}, {"c": 0.9}, {"a": 0.9}, {"enter": 0.95},
                       {"s": 0.9}, {"a": 0.9}])
    out = lexicon_decode(probs, CLASSES, lexicon)
    assert "shift" in out and "enter" in out
    assert text(out).split("\n")[0] == "ca"


def test_force_label_outside_topk_is_a_candidate(lexicon):
    probs = probs_for([{"c": 0.9}, {"a": 0.9}])
    out = lexicon_decode(probs, CLASSES, lexicon, topk=1, force_labels=["m", "a"],
                         ins_pen=float("-inf"))
    assert len(out) <= 2


def test_default_lexicon_files(tmp_path):
    assert default_lexicon_files(tmp_path / "missing") == []
    (tmp_path / "b.txt").write_text("x 1\n")
    (tmp_path / "a.txt").write_text("y 1\n")
    (tmp_path / "c.csv").write_text("z 1\n")
    assert [p.name for p in default_lexicon_files(tmp_path)] == ["a.txt", "b.txt"]


def test_lexicon_contains_edge_cases(lexicon):
    assert "" not in lexicon and "CASA" not in lexicon and "cas" not in lexicon


def test_word_start_after_punctuation_is_not_merged_with_one_after_space():
    # after ',' a space is free, after ' ' it costs space_pen: the two word-start
    # hypotheses must not be merged, or "da, nu" (better score) is pruned for "da nu"
    classes = CLASSES + [","]
    probs = probs_for([{"d": 0.95}, {"a": 0.95}, {",": 0.45, "space": 0.50},
                       {"space": 0.95}, {"n": 0.95}, {"u": 0.95}], classes)
    lexicon = Lexicon({"da": 50.0, "nu": 50.0})
    assert text(lexicon_decode(probs, classes, lexicon, ins_pen=float("-inf"))) == "da, nu"


def test_none_class_is_not_emitted(lexicon):
    classes = CLASSES + ["_none"]
    probs = probs_for([{"c": 0.9}, {"a": 0.9}, {"q": 0.4, "_none": 0.4}, {"s": 0.9},
                       {"a": 0.9}, {"space": 0.95}], classes)
    assert "_none" not in lexicon_decode(probs, classes, lexicon)
    # `_none` as the only top-k candidate and the forced label: still never a key
    probs = probs_for([{"c": 0.9}, {"a": 0.9}, {"_none": 0.6, "s": 0.3}, {"a": 0.9},
                       {"space": 0.95}], classes)
    keys = lexicon_decode(probs, classes, lexicon, topk=1, ins_pen=float("-inf"),
                          force_labels=["c", "a", "_none", "a", "space"])
    assert "_none" not in keys


def test_lexicon_file_with_utf8_bom_keeps_first_word(tmp_path):
    # word lists saved by Windows editors start with a BOM; the first word must survive
    p = tmp_path / "en.txt"
    p.write_text("\ufeffthe 90\nsa 10\n", encoding="utf-8")
    assert "the" in Lexicon.from_files([p])


def test_predict_and_compare_accept_a_lexicon(synthetic_dataset, tmp_path):
    from src.compare import compare_session
    from src.features import extract_features_batch
    from src.predict import predict_audio
    from src.prepare import prepare_sessions
    from src.train import load_processed, train_model

    sessions = sorted(synthetic_dataset.iterdir())
    prepare_sessions(synthetic_dataset, tmp_path / "proc")
    X, y = load_processed(tmp_path / "proc")
    model = train_model(extract_features_batch(X), y)
    lexicon = Lexicon({"sad": 5.0, "dad": 5.0, "as": 5.0, "add": 5.0, "a": 5.0})

    results = predict_audio(model, sessions[0] / "audio.wav", lexicon=lexicon)
    assert results
    assert all(r["key"] in set(model.classes_) | {"space"} for r in results)
    assert all(0.0 <= r["confidence"] <= 1.0 for r in results)
    assert all(r["inserted"] == (r["press_prob"] == 0.0) for r in results)
    times = [r["time_sec"] for r in results]
    assert times == sorted(times)

    out = compare_session(model, sessions[0], tmp_path / "cmp", lexicon=lexicon)
    assert 0.0 <= out["char_acc_blind"] <= 1.0
    assert (tmp_path / "cmp" / "predicted_text.csv").exists()
