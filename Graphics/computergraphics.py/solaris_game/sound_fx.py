from pathlib import Path
import subprocess
import sys
import tempfile
import wave
import numpy as np


SAMPLE_RATE = 22050


def _write_wav(path: Path, samples: np.ndarray):
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def _build_laser_wav(path: Path):
    dur = 0.11
    t = np.linspace(0.0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    freq = np.geomspace(1150.0, 210.0, len(t))
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    env = np.exp(-t * 28.0)
    tone = 0.72 * np.sin(phase) + 0.28 * np.sign(np.sin(phase * 2.0))
    _write_wav(path, tone * env * 0.45)


def _build_music_wav(path: Path):
    dur = 8.0
    t = np.linspace(0.0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    # Slow space synth arpeggio + warm pad
    notes = [110.0, 146.83, 164.81, 220.0, 196.0, 164.81, 146.83, 123.47]
    step_len = dur / len(notes)
    arp = np.zeros_like(t)
    for i, f in enumerate(notes):
        mask = (t >= i * step_len) & (t < (i + 1) * step_len)
        local_t = t[mask] - i * step_len
        seg_env = np.sin(np.pi * np.clip(local_t / step_len, 0.0, 1.0)) ** 0.7
        arp[mask] = (0.65 * np.sin(2.0 * np.pi * f * local_t) + 0.35 * np.sin(2.0 * np.pi * f * 2.0 * local_t)) * seg_env

    pad = 0.28 * np.sin(2.0 * np.pi * 55.0 * t) + 0.16 * np.sin(2.0 * np.pi * 82.41 * t)
    mix = (arp * 0.22 + pad * 0.16)
    _write_wav(path, mix)


class SoundManager:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="solaris_audio_"))
        self._laser_path = self._tmp_dir / "laser.wav"
        self._music_path = self._tmp_dir / "space_theme.wav"
        _build_laser_wav(self._laser_path)
        _build_music_wav(self._music_path)

        self._music_proc = None
        self._backend = self._detect_backend()
        if self.enabled:
            self.start_music()

    def _detect_backend(self) -> str:
        if sys.platform.startswith("win"):
            try:
                import winsound  # noqa: F401
                return "winsound"
            except Exception:
                return "none"
        if sys.platform == "darwin":
            return "afplay"
        for cmd in ("aplay", "paplay", "ffplay"):
            if subprocess.call(["which", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
                return cmd
        return "none"

    def set_enabled(self, enabled: bool):
        if self.enabled == enabled:
            return
        self.enabled = enabled
        if self.enabled:
            self.start_music()
        else:
            self.stop_music()

    def start_music(self):
        if not self.enabled or self._backend == "none":
            return
        self.stop_music()
        if self._backend == "afplay":
            self._music_proc = subprocess.Popen(
                ["afplay", str(self._music_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif self._backend == "aplay":
            self._music_proc = subprocess.Popen(
                ["aplay", "-q", str(self._music_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif self._backend == "paplay":
            self._music_proc = subprocess.Popen(
                ["paplay", str(self._music_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif self._backend == "ffplay":
            self._music_proc = subprocess.Popen(
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(self._music_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    def stop_music(self):
        if self._music_proc is not None:
            try:
                self._music_proc.terminate()
                self._music_proc.wait(timeout=0.2)
            except Exception:
                pass
            self._music_proc = None

    def update(self, dt: float):
        if not self.enabled:
            return
        if self._backend in ("afplay", "aplay", "paplay", "ffplay"):
            if self._music_proc is not None and self._music_proc.poll() is not None:
                self.start_music()

    def play_laser(self):
        if not self.enabled or self._backend == "none":
            return
        if self._backend == "winsound":
            import winsound
            winsound.PlaySound(str(self._laser_path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        elif self._backend == "afplay":
            subprocess.Popen(["afplay", str(self._laser_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif self._backend == "aplay":
            subprocess.Popen(["aplay", "-q", str(self._laser_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif self._backend == "paplay":
            subprocess.Popen(["paplay", str(self._laser_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif self._backend == "ffplay":
            subprocess.Popen(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(self._laser_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def destroy(self):
        self.stop_music()
        for f in (self._laser_path, self._music_path):
            try:
                if f.exists():
                    f.unlink()
            except Exception:
                pass
        try:
            if self._tmp_dir.exists():
                self._tmp_dir.rmdir()
        except Exception:
            pass