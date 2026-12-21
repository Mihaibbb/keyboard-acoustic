"""Teste pentru src/cli.py. Toate căile (data/raw, data/lexicon, reports) sunt
redirecționate în tmp_path: nimic nu atinge data/, models/ sau reports/ din repo."""
import argparse
import re
import shlex
from pathlib import Path

import joblib
import numpy as np
import pytest

from src import cli
from src import config as C
from src.synth import synth_session

ROOT = Path(__file__).resolve().parent.parent
SUBCOMMANDS = ["record", "text", "prepare", "train", "evaluate", "detector",
               "predict", "compare"]


@pytest.fixture(autouse=True)
def isolate_repo_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "DATA_RAW", tmp_path / "no_data_raw")
    monkeypatch.setattr(C, "LEXICON", tmp_path / "no_lexicon")
    monkeypatch.setattr(C, "REPORTS", tmp_path / "reports_default")
    monkeypatch.setattr(C, "MODELS", tmp_path / "models_default")
    monkeypatch.setattr(C, "DATA_PROCESSED", tmp_path / "processed_default")


def make_raw(root, n_sessions=3, n_presses=20, keys=("a", "s", "d"), seed=42):
    """Sesiuni sintetice doar cu apăsări (fără eliberări)."""
    rng = np.random.default_rng(seed)
    for s in range(n_sessions):
        presses, t = [], 0.3
        for _ in range(n_presses):
            presses.append((keys[rng.integers(len(keys))], round(t, 3)))
            t += 0.3
        synth_session(root / f"session_{s:02d}", presses, total_dur=t + 0.3)
    return root


def train_args(data, model, *extra):
    return ["train", "--data", str(data), "--model", str(model), "--min-samples", "5",
            "--no-augment", "--features", "summary", *extra]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("cli")
    raw = make_raw(root / "raw")
    cli.main(["prepare", "--raw", str(raw), "--out", str(root / "proc")])
    cli.main(train_args(root / "proc", root / "m.joblib"))
    return root, raw


def write_lexicon(path):
    path.write_text("sad 5\ndad 5\nas 5\nadd 5\na 5\n")
    return path


# ---- parser -------------------------------------------------------------------------

@pytest.mark.parametrize("cmd", SUBCOMMANDS)
def test_help_for_every_subcommand(cmd):
    with pytest.raises(SystemExit) as e:
        cli.build_parser().parse_args([cmd, "--help"])
    assert e.value.code == 0


def _readme_cli_commands():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    cmds = []
    for block in re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.S):
        for line in block.replace("\\\n", " ").splitlines():
            line = line.strip()
            if line.startswith("python -m src.cli "):
                cmds.append(line)
    return cmds


def test_readme_has_cli_commands():
    assert len(_readme_cli_commands()) >= 8


@pytest.mark.parametrize("command", _readme_cli_commands())
def test_readme_cli_commands_parse(command):
    """Comenzile din README trebuie să fie acceptate de parserul actual."""
    args = cli.build_parser().parse_args(shlex.split(command)[3:])
    assert callable(args.func)


# ---- record (cli-1) -----------------------------------------------------------------

@pytest.fixture
def fake_record(monkeypatch):
    """Înlocuiește record_session (fără microfon / tastatură reale)."""
    import src.record
    calls = []

    def _fake(out_dir, duration, sr=C.SR):
        out_dir = Path(out_dir)
        calls.append(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "labels.csv").write_text("timestamp_sec,key\n")
        return 0, 0.0

    monkeypatch.setattr(src.record, "record_session", _fake)
    return calls


def _existing_session(tmp_path):
    sess = tmp_path / "session_01"
    sess.mkdir()
    (sess / "labels.csv").write_text("timestamp_sec,key\n0.5000,h\n0.7000,i\n")
    (sess / "audio.wav").write_bytes(b"PRECIOUS-RECORDING")
    return sess


def test_record_refuses_to_overwrite_an_existing_session(tmp_path, capsys, fake_record):
    sess = _existing_session(tmp_path)
    before = {p.name: p.read_bytes() for p in sess.iterdir()}
    with pytest.raises(SystemExit) as e:
        cli.main(["record", "--output", str(sess), "--duration", "0.01"])
    assert e.value.code == 1
    assert "--overwrite" in capsys.readouterr().err
    assert fake_record == []
    assert {p.name: p.read_bytes() for p in sess.iterdir()} == before


def test_record_overwrite_flag_records_again(tmp_path, fake_record):
    sess = _existing_session(tmp_path)
    cli.main(["record", "--output", str(sess), "--duration", "0.01", "--overwrite"])
    assert fake_record == [sess]
    assert (sess / "final_text.csv").exists()


def test_record_into_a_new_folder_needs_no_flag(tmp_path, fake_record):
    cli.main(["record", "--output", str(tmp_path / "new"), "--duration", "0.01"])
    assert fake_record == [tmp_path / "new"]


def test_record_help_mentions_esc_and_ctrl_c(capsys):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["record", "--help"])
    out = capsys.readouterr().out
    assert "Esc" in out and "Ctrl-C" in out


# ---- evaluate (ml-3+cli-3, ml-1) ----------------------------------------------------

def test_evaluate_on_a_raw_session_explains_prepare(trained, tmp_path, capsys):
    root, _ = trained
    sess = tmp_path / "val_01"
    synth_session(sess, [("a", 0.3), ("s", 0.6)], total_dur=1.0)
    with pytest.raises(SystemExit) as e:
        cli.main(["evaluate", "--holdout", "--data", str(sess),
                  "--model", str(root / "m.joblib"), "--reports", str(tmp_path / "rep")])
    assert e.value.code == 1
    err = capsys.readouterr().err
    assert "prepare" in err and "--out" in err and "brută" in err
    assert not (tmp_path / "rep").exists()


def test_evaluate_on_a_folder_without_windows_npz(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit) as e:
        cli.main(["evaluate", "--data", str(tmp_path / "empty"),
                  "--model", str(tmp_path / "missing.joblib")])
    assert e.value.code == 1
    assert "prepare" in capsys.readouterr().err


def test_evaluate_refuses_a_windows_npz_changed_since_training(tmp_path, capsys):
    proc, model = tmp_path / "proc", tmp_path / "m.joblib"
    cli.main(["prepare", "--raw", str(make_raw(tmp_path / "raw2", n_sessions=2)),
              "--out", str(proc)])
    cli.main(train_args(proc, model))
    assert isinstance(joblib.load(model).data_sha1_, str)
    assert joblib.load(model).trained_on_all_ is False
    cli.main(["evaluate", "--model", str(model), "--data", str(proc),
              "--reports", str(tmp_path / "rep")])
    capsys.readouterr()
    # Alt prepare în același folder: split-ul de test nu mai e cel de la train.
    cli.main(["prepare", "--raw", str(make_raw(tmp_path / "raw3", n_sessions=3)),
              "--out", str(proc)])
    with pytest.raises(SystemExit) as e:
        cli.main(["evaluate", "--model", str(model), "--data", str(proc),
                  "--reports", str(tmp_path / "rep2")])
    assert e.value.code == 1
    assert "windows.npz" in capsys.readouterr().err
    assert not (tmp_path / "rep2").exists()


def test_evaluate_warns_when_the_model_has_no_data_fingerprint(trained, tmp_path, capsys):
    root, _ = trained
    model = joblib.load(root / "m.joblib")
    if hasattr(model, "data_sha1_"):
        del model.data_sha1_
    legacy = tmp_path / "legacy.joblib"
    joblib.dump(model, legacy)
    capsys.readouterr()
    cli.main(["evaluate", "--model", str(legacy), "--data", str(root / "proc"),
              "--reports", str(tmp_path / "rep")])
    out, err = capsys.readouterr()
    assert "Accuracy" in out
    assert "--holdout" in err


def test_evaluate_on_windows_from_another_signal_config_is_a_clean_error(trained, tmp_path,
                                                                         capsys):
    import json
    root, _ = trained
    other = dict(C.signal_signature(), window_samples=3528)
    (tmp_path / "proc80").mkdir()
    np.savez_compressed(tmp_path / "proc80" / "windows.npz", X=np.zeros((4, 3528)),
                        y=np.array(["a", "s", "a", "s"]),
                        signal_config=np.array(json.dumps(other)))
    with pytest.raises(SystemExit) as e:
        cli.main(["evaluate", "--model", str(root / "m.joblib"), "--holdout",
                  "--data", str(tmp_path / "proc80"), "--reports", str(tmp_path / "rep")])
    assert e.value.code == 1
    err = capsys.readouterr().err
    assert "Eroare" in err and "window_samples" in err and "Traceback" not in err
    assert not (tmp_path / "rep").exists()


def test_predict_with_a_model_from_another_signal_config_is_a_clean_error(trained, tmp_path,
                                                                          capsys):
    root, raw = trained
    model = joblib.load(root / "m.joblib")
    model.signal_config_ = dict(model.signal_config_, window_samples=3528)
    joblib.dump(model, tmp_path / "m80.joblib")
    with pytest.raises(SystemExit) as e:
        cli.main(["predict", "--model", str(tmp_path / "m80.joblib"),
                  "--audio", str(sorted(raw.iterdir())[0] / "audio.wav")])
    assert e.value.code == 1
    assert "window_samples" in capsys.readouterr().err


# ---- promovate din sondele auditului (cli-9) ----------------------------------------

def test_text_writes_final_text(trained):
    _, raw = trained
    cli.main(["text", "--raw", str(raw)])
    assert all((s / "final_text.csv").exists() for s in raw.iterdir())


def test_text_with_no_sessions_exits_1(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit) as e:
        cli.main(["text", "--raw", str(tmp_path / "empty")])
    assert e.value.code == 1


def test_train_evaluate_predict_compare(trained, tmp_path, capsys):
    root, raw = trained
    cli.main(["evaluate", "--model", str(root / "m.joblib"), "--data", str(root / "proc"),
              "--reports", str(tmp_path / "rep")])
    assert (tmp_path / "rep" / "classification_report.txt").exists()
    sess = sorted(raw.iterdir())[0]
    cli.main(["predict", "--model", str(root / "m.joblib"),
              "--audio", str(sess / "audio.wav")])
    assert "Detectate" in capsys.readouterr().out
    cli.main(["compare", "--model", str(root / "m.joblib"), "--session", str(sess),
              "--reports", str(tmp_path / "cmp")])
    assert (tmp_path / "cmp" / sess.name / "predicted_text.csv").exists()


def test_evaluate_holdout(trained, tmp_path, capsys):
    root, _ = trained
    cli.main(["evaluate", "--model", str(root / "m.joblib"), "--data", str(root / "proc"),
              "--reports", str(tmp_path / "rep"), "--holdout"])
    assert "Accuracy" in capsys.readouterr().out


def test_train_final_flags_model_and_evaluate_warns(trained, tmp_path, capsys):
    root, _ = trained
    m = tmp_path / "final.joblib"
    cli.main(train_args(root / "proc", m, "--final"))
    assert getattr(joblib.load(m), "trained_on_all_", False)
    cli.main(["evaluate", "--model", str(m), "--data", str(root / "proc"),
              "--reports", str(tmp_path / "rep")])
    assert "--final" in capsys.readouterr().out


def test_lexicon_flag_with_an_empty_lexicon_folder_exits_1(trained):
    root, raw = trained
    with pytest.raises(SystemExit) as e:
        cli.main(["predict", "--model", str(root / "m.joblib"),
                  "--audio", str(sorted(raw.iterdir())[0] / "audio.wav"), "--lexicon"])
    assert e.value.code == 1


# ---- detector (cli-7) ---------------------------------------------------------------

def test_detector_on_presses_only_data_exits_1_and_writes_nothing(tmp_path, capsys):
    raw = make_raw(tmp_path / "raw", n_sessions=2)
    out = tmp_path / "det.joblib"
    with pytest.raises(SystemExit) as e:
        cli.main(["detector", "--raw", str(raw), "--out", str(out)])
    assert e.value.code == 1
    assert "Eroare" in capsys.readouterr().err
    assert not out.exists()


# ---- --min-samples (cli-10) ---------------------------------------------------------

@pytest.mark.parametrize("cmd", ["train", "evaluate"])
def test_min_samples_below_2_is_rejected_by_the_parser(cmd, tmp_path):
    with pytest.raises(SystemExit) as e:
        cli.main([cmd, "--data", str(tmp_path), "--model", str(tmp_path / "m.joblib"),
                  "--min-samples", "1"])
    assert e.value.code == 2


def test_train_with_too_few_windows_for_the_split_gives_a_clean_error(tmp_path, capsys):
    from src.train import save_processed
    labels = list("abcdefghij")
    X = np.random.default_rng(0).normal(size=(20, C.WINDOW_SAMPLES)).astype(np.float32)
    y = np.array([k for k in labels for _ in range(2)])     # 10 clase × 2 ferestre
    save_processed(tmp_path / "proc", X, y)
    with pytest.raises(SystemExit) as e:
        cli.main(["train", "--data", str(tmp_path / "proc"),
                  "--model", str(tmp_path / "m.joblib"), "--min-samples", "2",
                  "--no-augment", "--features", "summary"])
    assert e.value.code == 1
    assert "--min-samples" in capsys.readouterr().err
    assert not (tmp_path / "m.joblib").exists()


# ---- predict cu taste adăugate de lexicon (cli-5) -----------------------------------

def test_predict_marks_keys_inserted_by_the_lexicon(monkeypatch, capsys):
    import src.ensemble
    import src.predict
    monkeypatch.setattr(src.ensemble, "load_any", lambda path: object())
    rows = [{"time_sec": 0.5, "key": "d", "confidence": 0.9, "press_prob": 1.0,
             "inserted": False},
            {"time_sec": 0.5, "key": "a", "confidence": 0.0, "press_prob": 0.0,
             "inserted": True}]
    monkeypatch.setattr(src.predict, "predict_audio", lambda *a, **k: rows)
    cli.main(["predict", "--audio", "x.wav"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("Detectate 1 ")
    assert "1" in lines[0].split(":")[0].split("(")[1]       # 1 tastă adăugată
    assert "+a" in lines[-1] and "%" not in lines[-1]
    assert "d" in lines[-2] and "90.0%" in lines[-2]


def test_compare_prints_no_nan_for_a_session_without_keys(tmp_path, monkeypatch, capsys):
    """compare_session dă NaN când nu are ce compara (sesiune mută, doar modificatori)."""
    import src.compare
    import src.ensemble
    sess = tmp_path / "muted"
    sess.mkdir()
    (sess / "labels.csv").write_text("timestamp_sec,key\n")
    monkeypatch.setattr(src.ensemble, "load_any", lambda path: object())
    nan = float("nan")
    monkeypatch.setattr(src.compare, "compare_session", lambda *a, **k: {
        "labels": 0, "peaks": 0, "detected": 0, "key_acc": nan,
        "char_acc_known_times": nan, "char_acc_blind": nan, "rows": []})
    cli.main(["compare", "--session", str(sess), "--reports", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert "nan%" not in out
    assert out.count("—") >= 3


# ---- modele de limbaj și lexicon (cli-4 / ml-9 / ml-5) ------------------------------

@pytest.fixture
def lex_dir(tmp_path, monkeypatch):
    d = tmp_path / "lex"
    d.mkdir()
    write_lexicon(d / "ro.txt")
    monkeypatch.setattr(C, "LEXICON", d)
    return d


def _ns(decode=False, lexicon=None):
    return argparse.Namespace(decode=decode, lexicon=lexicon)


@pytest.mark.parametrize("raw_state", ["missing", "empty", "no_text"])
def test_lexicon_without_training_text_uses_no_char_lm(raw_state, tmp_path, monkeypatch,
                                                       lex_dir, capsys):
    from src.lexdecode import Lexicon
    raw = tmp_path / "raw"
    if raw_state != "missing":
        raw.mkdir()
    if raw_state == "no_text":
        (raw / "s1").mkdir()
        (raw / "s1" / "labels.csv").write_text("timestamp_sec,key\n")
    monkeypatch.setattr(C, "DATA_RAW", raw)
    lm, lexicon = cli._language_models(_ns(lexicon=["ro.txt"]))
    assert lm is None and isinstance(lexicon, Lexicon)
    assert "Atenție" in capsys.readouterr().err


@pytest.mark.parametrize("raw_state", ["missing", "empty", "no_text"])
def test_decode_without_training_text_exits_1(raw_state, tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    if raw_state != "missing":
        raw.mkdir()
    if raw_state == "no_text":
        (raw / "s1").mkdir()
        (raw / "s1" / "labels.csv").write_text("timestamp_sec,key\n")
    monkeypatch.setattr(C, "DATA_RAW", raw)
    with pytest.raises(SystemExit) as e:
        cli._language_models(_ns(decode=True))
    assert e.value.code == 1
    assert "Eroare" in capsys.readouterr().err


def test_decode_with_training_text_builds_a_fitted_lm(trained, monkeypatch):
    _, raw = trained
    monkeypatch.setattr(C, "DATA_RAW", raw)
    lm, lexicon = cli._language_models(_ns(decode=True))
    assert lm is not None and lm._fitted and lexicon is None


def test_decode_is_reported_as_ignored_with_lexicon(lex_dir, capsys):
    lm, lexicon = cli._language_models(_ns(decode=True, lexicon=[]))
    assert lexicon is not None
    assert "--decode" in capsys.readouterr().err


def test_build_lexicon_missing_file_is_a_clean_error(lex_dir, capsys):
    with pytest.raises(SystemExit) as e:
        cli._build_lexicon(["missing.txt"])
    assert e.value.code == 1
    assert "Eroare" in capsys.readouterr().err


def test_build_lexicon_file_without_words_is_a_clean_error(tmp_path, lex_dir, capsys):
    bad = tmp_path / "bad.txt"
    bad.write_text("nu-i bun\n")
    with pytest.raises(SystemExit) as e:
        cli._build_lexicon([str(bad)])
    assert e.value.code == 1
    assert "Eroare" in capsys.readouterr().err


def test_build_lexicon_accepts_a_folder(tmp_path, lex_dir):
    other = tmp_path / "other"
    other.mkdir()
    write_lexicon(other / "en.txt")
    assert "dad" in cli._build_lexicon([str(other)])


def test_build_lexicon_resolves_names_in_data_lexicon(lex_dir):
    assert "sad" in cli._build_lexicon(["ro.txt"])


def test_predict_with_lexicon_file_on_a_clean_clone(trained, tmp_path, capsys):
    root, raw = trained
    lex = write_lexicon(tmp_path / "lex.txt")
    cli.main(["predict", "--model", str(root / "m.joblib"),
              "--audio", str(sorted(raw.iterdir())[0] / "audio.wav"),
              "--lexicon", str(lex)])
    assert "Detectate" in capsys.readouterr().out


def test_predict_decode_on_a_clean_clone_exits_1(trained, capsys):
    root, raw = trained
    with pytest.raises(SystemExit) as e:
        cli.main(["predict", "--model", str(root / "m.joblib"),
                  "--audio", str(sorted(raw.iterdir())[0] / "audio.wav"), "--decode"])
    assert e.value.code == 1
    assert "Eroare" in capsys.readouterr().err
