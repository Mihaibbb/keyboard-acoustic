import csv
import importlib
import sys
from types import SimpleNamespace
import numpy as np
import pytest
import soundfile as sf
import src
from src.record import KeyTracker, write_keyup_csv


# ---- fakes pentru sounddevice / pynput (fără microfon sau tastatură reală) ----

class FakeTimeInfo:
    inputBufferAdcTime = 1.0

class FakeStatus:
    input_overflow = False

class FakeStream:
    instances = []
    fail_start = False
    seconds = 2.0      # cât audio livrează start()

    def __init__(self, samplerate, channels, dtype, callback):
        self.cb, self.sr = callback, samplerate
        self.time, self.latency = 1.0, 0.01
        self.stopped = self.closed = False
        FakeStream.instances.append(self)

    def start(self):
        if FakeStream.fail_start:
            raise RuntimeError("PortAudioError (simulat)")
        for _ in range(int(FakeStream.seconds * self.sr / 1024)):
            self.cb(np.full((1024, 1), 0.01, dtype=np.float32), 1024,
                    FakeTimeInfo(), FakeStatus())

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True

class FakeListener:
    instances = []

    def __init__(self, on_press, on_release):
        self.alive = self.stopped = False
        FakeListener.instances.append(self)

    def start(self):
        self.alive = True

    def stop(self):
        self.stopped, self.alive = True, False

class InterruptingEvent:
    """Ctrl-C în timpul înregistrării."""
    def set(self):
        pass

    def wait(self, timeout=None):
        raise KeyboardInterrupt

def _fresh_record(monkeypatch):
    """Importă src.record din nou, cu modulele din sys.modules de acum."""
    monkeypatch.setattr(src, "record", sys.modules["src.record"])
    monkeypatch.delitem(sys.modules, "src.record")
    return importlib.import_module("src.record")

@pytest.fixture
def fake_hw(monkeypatch):
    FakeStream.instances.clear()
    FakeListener.instances.clear()
    monkeypatch.setattr(FakeStream, "fail_start", False)
    monkeypatch.setattr(FakeStream, "seconds", 2.0)
    monkeypatch.setitem(sys.modules, "sounddevice",
                        SimpleNamespace(InputStream=FakeStream))
    monkeypatch.setitem(sys.modules, "pynput", SimpleNamespace(
        keyboard=SimpleNamespace(Listener=FakeListener,
                                 Key=SimpleNamespace(esc=object()))))
    # Reimport: nici un import la nivel de modul nu poate ajunge la hardware real.
    return _fresh_record(monkeypatch)

def test_ctrl_c_saves_the_session(fake_hw, monkeypatch, tmp_path, capsys):
    R = fake_hw
    monkeypatch.setattr(R, "threading", SimpleNamespace(Event=InterruptingEvent))
    n, dur = R.record_session(tmp_path / "s", 5)
    audio, sr = sf.read(tmp_path / "s" / "audio.wav")
    assert len(audio) > 0 and dur > 0
    assert (tmp_path / "s" / "labels.csv").exists()
    assert (tmp_path / "s" / "keyup.csv").exists()
    assert "Ctrl-C" in capsys.readouterr().out
    s, l = FakeStream.instances[-1], FakeListener.instances[-1]
    assert s.closed and l.stopped

def test_stream_start_failure_stops_listener_and_closes_stream(fake_hw, tmp_path):
    R = fake_hw
    FakeStream.fail_start = True
    with pytest.raises(RuntimeError):
        R.record_session(tmp_path / "s", 1)
    s, l = FakeStream.instances[-1], FakeListener.instances[-1]
    assert l.stopped and not l.alive
    assert s.closed

def test_empty_recording_still_writes_files(fake_hw, tmp_path, capsys):
    R = fake_hw
    FakeStream.seconds = 0.0
    n, dur = R.record_session(tmp_path / "s", 0.01)
    audio, _ = sf.read(tmp_path / "s" / "audio.wav")
    assert len(audio) == 0 and n == 0 and dur == 0
    assert (tmp_path / "s" / "labels.csv").exists()
    assert "Atenție" in capsys.readouterr().out

def test_import_without_audio_or_keyboard_backend(monkeypatch):
    # Fără PortAudio / display: KeyTracker și write_keyup_csv sunt Python pur.
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    monkeypatch.setitem(sys.modules, "pynput", None)
    R = _fresh_record(monkeypatch)
    k = R.KeyTracker()
    assert k.press(1, "a", 0.1)

def test_autorepeat_is_one_press_and_one_release():
    k = KeyTracker()
    assert k.press(1, "a", 0.10)
    assert not k.press(1, "a", 0.15)      # autorepeat OS
    assert k.release(1, 0.30)
    assert k.presses == [(0.10, "a")]
    assert k.releases == [(0.30, "a", 0.10)]

def test_shift_released_first_keeps_capital_name():
    # Shift↓ A↓ Shift↑ A↑: la eliberare pynput ar da „a”, dar e aceeași apăsare „A”.
    k = KeyTracker()
    k.press("shift", "shift", 1.00)
    k.press(0, "A", 1.10)
    k.release("shift", 1.20)
    k.release(0, 1.25)
    assert k.releases == [(1.20, "shift", 1.00), (1.25, "A", 1.10)]

def test_letter_released_first_and_shift_held_over_several_letters():
    # Shift↓ A↓ A↑ B↓ B↑ Shift↑ (cuvânt cu majuscule, Shift ținut)
    k = KeyTracker()
    k.press("shift", "shift", 0.0)
    k.press(0, "A", 0.1); k.release(0, 0.15)
    k.press(11, "B", 0.2); k.release(11, 0.25)
    k.release("shift", 0.4)
    assert [n for _, n in k.presses] == ["shift", "A", "B"]
    assert k.releases[-1] == (0.4, "shift", 0.0)

def test_release_without_press_is_ignored():
    k = KeyTracker()
    assert not k.release(5, 0.2)          # apăsată înainte de pornire
    assert k.releases == []

def test_write_keyup_csv_sorted(tmp_path):
    p = tmp_path / "keyup.csv"
    write_keyup_csv(p, [(0.5, "b", 0.4), (0.2, "a", 0.1)])
    rows = list(csv.DictReader(open(p)))
    assert rows == [{"timestamp_sec": "0.2000", "key": "a", "press_sec": "0.1000"},
                    {"timestamp_sec": "0.5000", "key": "b", "press_sec": "0.4000"}]
