"""Text dintr-o înregistrare a unei tastaturi necunoscute, fără etichete și fără model
antrenat (src/unsup.py). Experimental.

Are nevoie de câteva minute de text obișnuit, într-o limbă pentru care există o listă de
frecvență în data/lexicon (vezi README, „Decodare cu lexicon”). Nu recunoaște shift,
cifre sau punctuație. Durează câteva minute pe o înregistrare de 3-10 minute.

    python scripts/unsupervised_decode.py --audio data/holdout/val_01/audio.wav
    python scripts/unsupervised_decode.py --audio rec.wav --labels labels.csv   # și scor

„Câștig pe tastă” e cât de bine explică lexiconul înregistrarea: aproape de 0 înseamnă
că nu s-a găsit nicio structură și textul e, cel mai probabil, greșit.

Dacă există models/press_detector.joblib (scripts/train_press_detector.py), apăsările
sunt căutate în două feluri, cu euristica și cu detectorul antrenat pe alte tastaturi,
și rămâne decodarea cu câștig mai mare; durează dublu. --presses alege un singur fel.

La sfârșit decodarea e șlefuită cu potrivirea tolerantă (src/wordedit.py): un cuvânt
poate avea o apăsare lipsă, un vârf care nu e literă sau o literă greșită ștearsă cu
backspace. Textul scris lasă deoparte apăsările care nu sunt text și pune la loc tastele
fără apăsare de care e destul de sigur. --exact sare peste pasul acesta.
"""
import argparse
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402


def build_parser():
    p = argparse.ArgumentParser(description="decodare nesupervizată: audio → text")
    p.add_argument("--audio", required=True, help="fișier audio (sau folder cu audio.wav)")
    p.add_argument("--lexicon", nargs="*", default=None,
                   help="liste de frecvență „cuvânt număr”; implicit toate din data/lexicon")
    p.add_argument("--labels", default=None,
                   help="labels.csv al aceleiași înregistrări: doar pentru scor, nu intră "
                        "în decodare")
    p.add_argument("--clusters", type=int, default=40,
                   help="câte grupuri de sunete se caută printre apăsări (implicit 40)")
    p.add_argument("--detector", default=None,
                   help="detector de apăsări antrenat pe alte tastaturi "
                        "(scripts/train_press_detector.py); implicit "
                        "models/press_detector.joblib, dacă există")
    p.add_argument("--presses", choices=("auto", "heuristic", "detector"), default="auto",
                   help="cum se găsesc apăsările: euristica din unsup.split_presses, "
                        "detectorul, sau auto = ambele dacă există un detector, păstrând "
                        "decodarea cu câștig mai mare (durează dublu)")
    p.add_argument("--exact", action="store_true",
                   help="fără potrivirea tolerantă de la sfârșit: fiecare cuvânt trebuie să "
                        "aibă exact câte o apăsare pe literă")
    p.add_argument("--seed", type=int, default=0,
                   help="implicit 0, sămânța cu care sunt măsurate cifrele din README")
    return p


def _plain(text: str) -> str:
    """Ce poate scrie decodarea: litere mici și câte un spațiu. Orice altceva e spațiu."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z]+", " ", text.lower())).strip()


def _truth(labels_path: Path) -> str:
    from src.prepare import normalize_key
    from src.text import final_chars, read_events
    events = [(t, normalize_key(k)) for t, k in read_events(labels_path)]
    chars, _ = final_chars(events)
    return _plain("".join(c for _, c in chars))


def main(argv=None):
    args = build_parser().parse_args(argv)
    import librosa
    from src.compare import edit_distance
    from src.lexdecode import default_lexicon_files
    from src.unsup import decode_recording

    audio_path = Path(args.audio)
    if audio_path.is_dir():
        audio_path = audio_path / "audio.wav"
    if not audio_path.exists():
        print(f"Eroare: {audio_path} nu există.", file=sys.stderr)
        sys.exit(1)
    files = [Path(f) for f in args.lexicon] if args.lexicon else default_lexicon_files(C.LEXICON)
    missing = [str(f) for f in files if not f.exists()]
    if missing or not files:
        print("Eroare: lipsesc listele de frecvență "
              f"({', '.join(missing) or C.LEXICON}); vezi README, „Decodare cu lexicon”.",
              file=sys.stderr)
        sys.exit(1)
    if args.labels and not Path(args.labels).exists():
        print(f"Eroare: {args.labels} nu există.", file=sys.stderr)
        sys.exit(1)

    detector = None
    if args.presses != "heuristic" or not args.exact:      # șlefuirea îl folosește și ea
        det_path = Path(args.detector) if args.detector else C.MODELS / "press_detector.joblib"
        if det_path.exists():
            from src import pressdet
            try:
                detector = pressdet.load(det_path)
            except C.ArtifactMismatchError as e:
                print(f"Eroare: {e}", file=sys.stderr)
                sys.exit(1)
        elif args.detector or args.presses == "detector":
            print(f"Eroare: {det_path} nu există; antrenează detectorul cu "
                  "scripts/train_press_detector.py.", file=sys.stderr)
            sys.exit(1)

    audio, _ = librosa.load(audio_path, sr=C.SR, mono=True)
    start = time.time()
    try:
        res = decode_recording(audio, lexicon_files=files, n_clusters=args.clusters,
                               seed=args.seed, press_detector=detector,
                               press_finder=args.presses, tolerant=not args.exact,
                               log=print)
    except (ValueError, C.ArtifactMismatchError) as e:
        print(f"Eroare: {e}", file=sys.stderr)
        sys.exit(1)
    finder = {"heuristic": "euristică", "detector": "detector"}[res.press_finder]
    print(f"\nVârfuri: {len(res.peaks)}, luate ca apăsări: {int(res.is_press.sum())} "
          f"({finder}) | lexicon: {res.language} | câștig pe tastă: "
          f"{res.gain_per_key:.3f} | {time.time() - start:.0f}s")
    for note in res.notes:
        print(f"Atenție: {note}")
    print("\nText:\n" + res.text)
    if args.labels:
        truth = _truth(Path(args.labels))
        if truth:
            texts = [("text", res.text), ("o tastă pe apăsare", res.raw_text)]
            if not args.exact:
                texts.append(("înainte de potrivirea tolerantă", res.exact_text))
            for name, text in texts:
                acc = 1.0 - edit_distance(truth, _plain(text)) / len(truth)
                print(f"Caractere corecte ({name}): {acc:.1%}")
    return res


if __name__ == "__main__":
    main()
