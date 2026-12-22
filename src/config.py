from pathlib import Path

SR = 44100
LOWCUT = 100.0
HIGHCUT = 8000.0
# Anvelopă fină: tastarea rapidă are pauze de ~60-120ms între taste.
RMS_WIN_MS = 10.0
RMS_HOP_MS = 5.0
PEAK_MAD_K = 3.5
# Trebuie să fie < intervalul minim dintre taste, altfel se pierd apăsări.
PEAK_MIN_DIST_MS = 50.0
# Fereastra începe puțin înainte de vârf. Scurtă (25ms) ca să nu prindă apăsarea
# următoare: la tastare rapidă (<80ms între taste) o fereastră de 80ms conținea
# și începutul tastei vecine și o confunda. 25ms acoperă atacul tastei, unde e
# informația care o deosebește, și crește acuratețea mai ales pe scrisul rapid.
WINDOW_MS = 25.0
PRE_PEAK_MS = 10.0
# Augmentare la antrenare: fiecare fereastră apare și decalată cu ±atât.
# Poziția vârfului are o imprecizie de câțiva ms (pasul anvelopei e 5ms), iar
# spectrograma întreagă e sensibilă la ea; modelul învață să o tolereze.
AUG_SHIFT_MS = 2.5
# A doua augmentare, pe features log-mel: o curbă netedă aleatoare de câștig peste
# benzile mel, de atâția dB RMS. Profilul spectral mediu diferă de la o sesiune la
# alta (altă poziție a microfonului) cu 0.5-3.5 dB; vezi train.augment_mel_eq.
AUG_EQ_DB = 4.3
N_MFCC = 20
N_FFT = 1024
HOP_LENGTH = 256
# Potrivire vârf ↔ etichetă după corecția decalajului (strâns, 1:1).
TOLERANCE_SEC = 0.02
# Vârfurile mai departe de orice etichetă decât asta devin clasa NONE_LABEL
# (sunete de eliberare a tastei, zgomot); cele între TOLERANCE și asta se ignoră.
NONE_MIN_DIST_SEC = 0.04
NONE_LABEL = "_none"
# Căutarea decalajului dintre ceasul etichetelor și ceasul audio.
OFFSET_SEARCH_SEC = 0.3
OFFSET_STEP_SEC = 0.002

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
# Liste de frecvență „cuvânt număr” pentru decodarea cu lexicon (src/lexdecode.py).
LEXICON = ROOT / "data" / "lexicon"
REPORTS = ROOT / "reports"
SEED = 42

WINDOW_SAMPLES = int(SR * WINDOW_MS / 1000)
PRE_PEAK_SAMPLES = int(SR * PRE_PEAK_MS / 1000)
AUG_SHIFT_SAMPLES = int(SR * AUG_SHIFT_MS / 1000)
RMS_WIN = int(SR * RMS_WIN_MS / 1000)
RMS_HOP = int(SR * RMS_HOP_MS / 1000)
PEAK_MIN_DIST = int(SR * PEAK_MIN_DIST_MS / 1000)

def signal_signature() -> dict:
    """Configurația de semnal/fereastră cu care se fac ferestrele. Se salvează în
    modele și în windows.npz; la încărcare se compară cu cea curentă, altfel un
    model de 80ms ar rula pe ferestre de 25ms fără nicio eroare."""
    return {"sr": SR, "window_samples": WINDOW_SAMPLES,
            "pre_peak_samples": PRE_PEAK_SAMPLES, "lowcut": LOWCUT,
            "highcut": HIGHCUT, "rms_win": RMS_WIN, "rms_hop": RMS_HOP,
            "peak_min_dist": PEAK_MIN_DIST}

class ArtifactMismatchError(ValueError):
    """Model, detector sau windows.npz care nu se potrivește cu config.py / datele
    (altă configurație de semnal, altă lungime de fereastră, detector cu o singură
    clasă). cli îl afișează ca „Eroare: ...”, fără traceback."""
