import numpy as np
import soundfile as sf
from scipy.signal import welch
from src import config as C
from src.synth import DEFAULT_FREQ, synth_session

def _dominant_freq(path):
    audio, sr = sf.read(path / "audio.wav")
    f, p = welch(audio, fs=sr, nperseg=4096)
    return f[np.argmax(p)]

def test_synth_session_files_and_labels(tmp_path):
    synth_session(tmp_path / "s", [("a", 0.3), ("zz", 0.6)], total_dur=1.0)
    audio, sr = sf.read(tmp_path / "s" / "audio.wav")
    assert sr == 44100 and len(audio) == 44100
    assert (tmp_path / "s" / "labels.csv").read_text().splitlines() == [
        "timestamp_sec,key", "0.3000,a", "0.6000,zz"]

def test_synth_click_past_the_end_extends_audio(tmp_path):
    synth_session(tmp_path / "s", [("a", 0.99)], total_dur=1.0)
    audio, sr = sf.read(tmp_path / "s" / "audio.wav")
    assert len(audio) > sr

def test_synth_session_is_reproducible(tmp_path):
    # Zgomotul vine dintr-un RNG cu seed: aceleași argumente → același fișier.
    for name in ("a", "b"):
        synth_session(tmp_path / name, [("a", 0.3), ("s", 0.6)], total_dur=1.0)
    assert ((tmp_path / "a" / "audio.wav").read_bytes()
            == (tmp_path / "b" / "audio.wav").read_bytes())

def test_synth_session_seed_changes_noise(tmp_path):
    synth_session(tmp_path / "a", [("a", 0.3)], total_dur=0.6, seed=1)
    synth_session(tmp_path / "b", [("a", 0.3)], total_dur=0.6, seed=2)
    a, _ = sf.read(tmp_path / "a" / "audio.wav")
    b, _ = sf.read(tmp_path / "b" / "audio.wav")
    assert not np.array_equal(a, b)

def test_default_keys_keep_their_frequencies(tmp_path):
    for key, freq in DEFAULT_FREQ.items():
        synth_session(tmp_path / key, [(key, 0.3)], total_dur=0.6, noise=0.0)
        assert abs(_dominant_freq(tmp_path / key) - freq) < 20

def test_unknown_keys_get_distinct_tones(tmp_path):
    # Înainte, orice tastă în afara a-g primea 1000 Hz, ca „s”.
    freqs = {}
    for key in "hjkls":
        synth_session(tmp_path / key, [(key, 0.3)], total_dur=0.6, noise=0.0)
        freqs[key] = _dominant_freq(tmp_path / key)
    vals = sorted(freqs.values())
    assert np.min(np.diff(vals)) > 20, freqs
    assert all(v < C.HIGHCUT for v in vals)
