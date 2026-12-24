"""Antrenează detectorul de apăsări pentru tastaturi necunoscute (src/pressdet.py) pe
setul public SKAID: 26 de persoane, fiecare cu tastatura ei, audio + jurnal cu momentul
fiecărei apăsări și eliberări.

    python scripts/train_press_detector.py --skaid data/external/skaid
    python scripts/train_press_detector.py --skaid data/external/skaid \
        --eval data/raw/session_08 data/raw/session_09      # și scor pe sesiuni proprii
    python scripts/train_press_detector.py --skaid data/external/skaid \
        --exclude qt_1746047498719 --out /tmp/det.joblib    # fără o persoană, pentru test

Folderul SKAID (Quattrone & Badr 2025, Zenodo) trebuie să conțină
`logs/Keystroke Logs/<id>.csv` și sunetul, fie convertit în `wav/<id>_email_1.wav` și
`wav/<id>_free_form.wav`, fie original în `rec/Participant Recordings/<id>/*.m4a`
(pentru .m4a e nevoie de ffmpeg).

Pașii, pe fiecare înregistrare: vârfuri cu segment2, potrivirea ceasului din jurnal cu
sunetul (decalaj necunoscut + derivă), eticheta „apăsare” pe cel mai puternic vârf din
fereastra fiecărei apăsări din jurnal, trăsături. Apoi validare încrucișată pe persoane
(nicio persoană nu e și la antrenare și la test) și modelul final pe toate datele.
Durează 10-15 minute. Modelul e scris în models/press_detector.joblib; cel vechi, dacă
există, e păstrat ca press_detector_prev.joblib.
"""
import argparse
import csv
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from src import config as C  # noqa: E402

KINDS = {"email_1": "Phase 1", "free_form": "Phase 2"}
MIN_PRESSES = 50
MIN_ALIGNED = 0.6          # share of logged presses with a peak within 20 ms


def build_parser():
    p = argparse.ArgumentParser(description="antrenează detectorul de apăsări pe SKAID")
    p.add_argument("--skaid", required=True, help="folderul setului SKAID")
    p.add_argument("--out", default=str(C.MODELS / "press_detector.joblib"))
    p.add_argument("--eval", nargs="*", default=[],
                   help="sesiuni proprii (audio.wav + labels.csv) pe care se măsoară "
                        "modelul final; nu intră în antrenare")
    p.add_argument("--exclude", nargs="*", default=[],
                   help="persoane (id-uri SKAID) lăsate complet deoparte, ca să poți măsura "
                        "apoi decodarea pe ele cu un detector care nu le-a văzut")
    p.add_argument("--jobs", type=int, default=3, help="înregistrări pregătite în paralel")
    p.add_argument("--seed", type=int, default=C.SEED)
    return p


def read_log(path: Path, phase: str):
    """(press times, press keys, release times, release keys), seconds from the first event."""
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["Phase"].strip() == phase]
    t = np.array([float(r["Timestamp (ms)"]) for r in rows]) / 1000.0
    event = np.array([r["Event"].strip() for r in rows])
    keys = np.array([r["Key"].strip() for r in rows])
    if len(t):
        t = t - t.min()
    press, release = event == "press", event == "release"
    return t[press], keys[press], t[release], keys[release]


def find_audio(root: Path, pid: str, kind: str):
    for path in (root / "wav" / f"{pid}_{kind}.wav",
                 root / "rec" / "Participant Recordings" / pid / f"{pid}_{kind}.m4a"):
        if path.exists():
            return path
    return None


def _example(filtered, peaks, press_times, covered):
    from src import pressdet as P
    from src import unsup as U
    sim = U.xcorr_similarity(U.lowband_windows(filtered, peaks))
    return P.recording_example(filtered, peaks, sim, press_times, covered)


def skaid_example(root: Path, pid: str, kind: str):
    """One training recording, or (None, reason)."""
    import librosa
    from src import pressdet as P
    from src import segment2
    warnings.simplefilter("ignore")
    name = f"{pid}_{kind}"
    press_t, press_k, rel_t, rel_k = read_log(root / "logs" / "Keystroke Logs" / f"{pid}.csv",
                                              KINDS[kind])
    if len(press_t) < MIN_PRESSES or press_t.max() <= 0.0:
        return name, None, "jurnal fără apăsări sau cu timpi stricați"
    press_t = press_t[P.drop_auto_repeats(press_t, press_k, rel_t, rel_k)]
    path = find_audio(root, pid, kind)
    if path is None:
        return name, None, "fără audio"
    audio, _ = librosa.load(path, sr=C.SR, mono=True)
    duration = len(audio) / C.SR
    _, peaks, filtered = segment2.segment_audio(audio)
    if len(peaks) <= P.K_LOOKALIKE:
        return name, None, "prea puține vârfuri"
    times = peaks / C.SR
    a, b = P.fit_clock(times, press_t, duration)
    in_audio = a * press_t + b
    in_audio = in_audio[(in_audio > 0.05) & (in_audio < duration - 0.3)]
    if len(in_audio) < MIN_PRESSES:
        return name, None, "jurnalul nu se suprapune cu sunetul"
    idx = np.clip(np.searchsorted(times, in_audio), 1, len(times) - 1)
    near = np.minimum(np.abs(times[idx] - in_audio), np.abs(times[idx - 1] - in_audio))
    aligned = float(np.mean(near <= C.TOLERANCE_SEC))
    if aligned < MIN_ALIGNED:
        return name, None, f"jurnalul nu se potrivește cu sunetul ({aligned:.0%} din apăsări)"
    covered = (float(in_audio.min()) - 1.0, float(in_audio.max()) + 1.0)
    return name, _example(filtered, peaks, in_audio, covered), ""


def session_example(path: Path):
    """A labelled session of this project (audio.wav + labels.csv), for scoring only."""
    import librosa
    from src import segment2
    from src.prepare import estimate_offset, read_labels
    audio, _ = librosa.load(path / "audio.wav", sr=C.SR, mono=True)
    _, peaks, filtered = segment2.segment_audio(audio)
    label_t, _ = read_labels(path / "labels.csv")
    press_times = label_t + estimate_offset(peaks / C.SR, label_t)
    return _example(filtered, peaks, press_times, None), filtered, peaks


def _scores(example, p):
    from src import pressdet as P
    covered = example["y"] >= 0
    return P.event_scores(example["t"], (p > P.THRESHOLD) & covered, example["press_t"])


def main(argv=None):
    args = build_parser().parse_args(argv)
    from joblib import Parallel, delayed
    from src import pressdet as P
    from src import unsup as U

    root = Path(args.skaid)
    logs = root / "logs" / "Keystroke Logs"
    if not logs.is_dir():
        print(f"Eroare: {logs} nu există; vezi structura așteptată în docstring.",
              file=sys.stderr)
        sys.exit(1)
    sessions = [Path(s) for s in args.eval]
    for s in sessions:
        if not (s / "audio.wav").exists() or not (s / "labels.csv").exists():
            print(f"Eroare: {s} nu are audio.wav + labels.csv.", file=sys.stderr)
            sys.exit(1)
    pids = sorted(p.stem for p in logs.glob("*.csv") if not p.stem.endswith("_full_text"))
    unknown = sorted(set(args.exclude) - set(pids))
    if unknown:
        print(f"Eroare: --exclude {', '.join(unknown)}: nu există în {logs}.", file=sys.stderr)
        sys.exit(1)
    pids = [pid for pid in pids if pid not in set(args.exclude)]
    start = time.time()
    results = Parallel(n_jobs=args.jobs)(delayed(skaid_example)(root, pid, kind)
                                         for pid in pids for kind in KINDS)
    names, examples = [], []
    for name, example, reason in results:
        if example is None:
            print(f"  [{name}] sărit: {reason}")
            continue
        names.append(name)
        examples.append(example)
    groups = [n[:-len("_email_1")] if n.endswith("_email_1") else n[:-len("_free_form")]
              for n in names]
    if len(set(groups)) < 2:
        print("Eroare: e nevoie de înregistrări de la cel puțin două persoane.", file=sys.stderr)
        sys.exit(1)
    n_peaks = sum(int((e["y"] >= 0).sum()) for e in examples)
    n_press = sum(int((e["y"] == 1).sum()) for e in examples)
    print(f"{len(examples)} înregistrări, {len(set(groups))} persoane, {n_peaks} vârfuri "
          f"({n_press} apăsări) [{time.time() - start:.0f}s]")

    detector, oof = P.train(examples, groups, seed=args.seed,
                            trained_on=f"SKAID, {len(examples)} recordings, "
                                       f"{len(set(groups))} typists"
                                       + (f", without {', '.join(sorted(args.exclude))}"
                                          if args.exclude else ""))
    rows = np.array([_scores(e, p) for e, p in zip(examples, oof)])
    f1 = 2 * rows[:, 0] * rows[:, 1] / (rows[:, 0] + rows[:, 1] + 1e-9)
    print("Validare pe persoane nevăzute (apăsări găsite față de jurnal, pe înregistrare):")
    print(f"  precizie {rows[:, 0].mean():.3f}  recall {rows[:, 1].mean():.3f}  "
          f"F1 {f1.mean():.3f} (minim {f1.min():.3f}, {names[int(np.argmin(f1))]})")

    for s in sessions:
        example, filtered, peaks = session_example(s)
        sim = U.xcorr_similarity(U.lowband_windows(filtered, peaks))
        pr, rc = _scores(example, detector.probability(filtered, peaks, sim))
        print(f"  [{s.name}] precizie {pr:.3f}  recall {rc:.3f}  "
              f"F1 {2 * pr * rc / (pr + rc + 1e-9):.3f}")

    out = Path(args.out)
    if out.exists():
        previous = out.with_name(out.stem + "_prev" + out.suffix)
        out.replace(previous)
        print(f"Modelul vechi păstrat ca {previous}")
    P.save(detector, out)
    print(f"Model scris în {out} [{time.time() - start:.0f}s]")
    return detector


if __name__ == "__main__":
    main()
