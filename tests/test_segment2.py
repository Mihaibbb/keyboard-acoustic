import numpy as np
from src import config as C
from src.segment2 import detect_onset_samples, segment_audio

def test_segment2_empty_and_digital_silence():
    assert len(detect_onset_samples(np.zeros(0))) == 0
    w, p, _ = segment_audio(np.zeros(C.SR, dtype=np.float32))   # 1 s de liniște
    assert w.shape == (0, C.WINDOW_SAMPLES) and len(p) == 0

def test_segment2_very_short_audio():
    # Sub padlen-ul filtrului band-pass: fără vârfuri, fără excepție.
    w, p, _ = segment_audio(np.full(10, 0.1, dtype=np.float32))
    assert w.shape == (0, C.WINDOW_SAMPLES) and len(p) == 0
