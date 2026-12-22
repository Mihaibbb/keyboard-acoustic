"""Antrenează ensemble-ul soft-vote (SVM + MLP + HistGradientBoosting) dintr-un folder procesat.

E rețeta cu care a fost făcut models/ensemble_trio.joblib:
  - clasele cu cel puțin --min-samples ferestre, în ordinea din windows.npz;
  - fiecare fereastră apare și decalată cu ±2.5 ms (train.augment_time_shifts);
  - features log-mel; SVM-ul și MLP-ul le primesc cu o curbă aleatoare de câștig
    peste benzile mel (train.augment_mel_eq, --eq-db), ca să tolereze altă poziție
    a microfonului; HistGB rămâne pe cele curate;
  - MLP-ul e votul a --mlp-bag rețele cu semințe diferite;
  - ensemble.train_ensemble pe TOATE datele.
Nu păstrează nimic pentru validare: măsoară modelul pe o sesiune separată, cu
`evaluate --holdout` sau `compare`. Pe ~8400 de ferestre durează cam 15 minute.

    python scripts/train_ensemble.py --data data/processed --out models/ensemble_trio.joblib

Prima variantă a modelului (fără augmentarea spectrală, un singur MLP) se reface
cu --eq-db 0 --mlp-bag 1.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import joblib  # noqa: E402
from src import config as C  # noqa: E402


def build_parser():
    p = argparse.ArgumentParser(description="antrenează ensemble-ul SVM + MLP + HistGB")
    p.add_argument("--data", default=str(C.DATA_PROCESSED),
                   help="folder procesat (windows.npz, făcut cu prepare)")
    p.add_argument("--out", default=str(C.MODELS / "ensemble_trio.joblib"))
    p.add_argument("--min-samples", type=int, default=15,
                   help="clasele cu mai puține ferestre sunt lăsate deoparte")
    p.add_argument("--no-augment", action="store_true",
                   help="fără ferestrele decalate în timp (mai rapid, puțin mai slab)")
    p.add_argument("--eq-db", type=float, default=C.AUG_EQ_DB,
                   help="augmentare spectrală pentru SVM și MLP (train.augment_mel_eq), "
                        f"în dB RMS (implicit {C.AUG_EQ_DB}); 0 = fără")
    p.add_argument("--mlp-bag", type=int, default=5,
                   help="câte MLP-uri cu semințe diferite intră în vot (implicit 5)")
    p.add_argument("--overwrite", action="store_true",
                   help="rescrie un model existent la --out")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    from src.ensemble import train_ensemble
    from src.features import extract_mel_features_batch
    from src.train import augment_time_shifts, filter_classes, load_processed

    data, out = Path(args.data), Path(args.out)
    if out.exists() and not args.overwrite:
        print(f"Eroare: {out} există deja; alege alt --out sau adaugă --overwrite.",
              file=sys.stderr)
        sys.exit(1)
    if not (data / "windows.npz").exists():
        print(f"Eroare: {data} nu conține windows.npz; rulează întâi "
              f"python -m src.cli prepare --out {data}.", file=sys.stderr)
        sys.exit(1)
    try:
        X, y = load_processed(data)
    except C.ArtifactMismatchError as e:
        print(f"Eroare: {e}", file=sys.stderr)
        sys.exit(1)
    X, y, counts = filter_classes(X, y, min_samples=args.min_samples)
    kept = len(set(y))
    print(f"Clase păstrate: {kept}/{len(counts)} (min {args.min_samples} mostre), "
          f"ferestre: {len(X)}")
    if kept < 2:
        print("Eroare: <2 clase după filtrare. Înregistrează mai multe date "
              "sau scade --min-samples.", file=sys.stderr)
        sys.exit(1)
    if not args.no_augment:
        X, y = augment_time_shifts(X, y)
    start = time.time()
    model = train_ensemble(extract_mel_features_batch(X), y, feature_kind="mel",
                           eq_db=args.eq_db, mlp_bag=args.mlp_bag)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out)
    print(f"Ensemble antrenat pe {len(X)} exemple în {time.time() - start:.0f}s → {out} "
          "(antrenat pe toate datele)")


if __name__ == "__main__":
    main()
