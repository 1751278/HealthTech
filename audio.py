import threading
import time
import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 48000
BLOCK_SIZE = 256
MAX_ITD_SAMPLES = max(2, int(0.00065 * SAMPLE_RATE))  # ~0.65 ms max ear-to-ear delay


def load_mono_audio(path: str, target_rate: int = SAMPLE_RATE) -> np.ndarray:
    data, file_rate = sf.read(path, dtype="float32", always_2d=True)
    if file_rate != target_rate:
        raise ValueError(
            f"Expected {target_rate} Hz audio, got {file_rate} Hz. Resample first."
        )
    mono = np.mean(data, axis=1, dtype=np.float32)
    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    mono = np.clip(mono, -1.0, 1.0)
    if mono.size == 0:
        raise ValueError("Audio file is empty.")
    return mono


class SpatialPanner:
    def __init__(
        self,
        source_mono: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        max_delay: int = MAX_ITD_SAMPLES,
        volume: float = 1.0,
    ):
        self.source_mono = np.asarray(source_mono, dtype=np.float32)
        self.sample_rate = sample_rate
        self.max_delay = max(2, int(max_delay))
        self._lock = threading.Lock()
        self._target_angle = 0.0  # degrees in [-90, 90]
        self._target_gain = float(np.clip(volume, 0.0, 2.0))
        self._current_gain = self._target_gain
        self._current_left_gain = float(np.cos(np.pi / 4.0))
        self._current_right_gain = float(np.sin(np.pi / 4.0))
        self._current_itd = 0.0
        self._play_idx = 0
        self._prev_tail = np.zeros(self.max_delay, dtype=np.float32)
        self._stream = None

    def set_angle(self, angle_deg: float) -> None:
        clamped = float(np.clip(angle_deg, -90.0, 90.0))
        with self._lock:
            self._target_angle = clamped

    def set_volume(self, volume: float) -> None:
        # 0.0 = mute, 1.0 = unity gain; values > 1.0 can clip if signal is loud
        clamped = float(np.clip(volume, 0.0, 2.0))
        with self._lock:
            self._target_gain = clamped

    def _compute_gains(self, angle_deg: float) -> tuple[float, float]:
        pan = (angle_deg + 90.0) / 180.0 * (np.pi / 2.0)
        return float(np.cos(pan)), float(np.sin(pan))

    def _callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        with self._lock:
            target_angle = self._target_angle
            target_gain = self._target_gain

        target_l, target_r = self._compute_gains(target_angle)
        ramp_l = np.linspace(self._current_left_gain, target_l, frames, dtype=np.float32)
        ramp_r = np.linspace(self._current_right_gain, target_r, frames, dtype=np.float32)
        ramp_vol = np.linspace(self._current_gain, target_gain, frames, dtype=np.float32)

        self._current_left_gain = float(ramp_l[-1])
        self._current_right_gain = float(ramp_r[-1])
        self._current_gain = float(ramp_vol[-1])

        # Pull looping mono samples
        src_len = len(self.source_mono)
        src_indices = (self._play_idx + np.arange(frames)) % src_len
        mono = self.source_mono[src_indices]
        self._play_idx = int((self._play_idx + frames) % src_len)

        # Prepend previous tail so lookback never wraps or overwrites mid-block
        extended = np.concatenate([self._prev_tail, mono])
        self._prev_tail = extended[-self.max_delay :].copy()

        # Smoothly ramp ITD across the block and clamp below max_delay for i0 + 1
        target_itd = float(np.sin(np.deg2rad(target_angle)) * (self.max_delay - 1))
        itd_ramp = np.linspace(self._current_itd, target_itd, frames, dtype=np.float32)
        self._current_itd = float(itd_ramp[-1])

        base_pos = np.arange(frames, dtype=np.float32) + self.max_delay
        max_idx = len(extended) - 1

        def sample_at(delay_arr: np.ndarray) -> np.ndarray:
            pos = base_pos - delay_arr
            i0 = np.floor(pos).astype(np.int64)
            i1 = np.minimum(i0 + 1, max_idx)
            frac = (pos - i0).astype(np.float32)
            return (1.0 - frac) * extended[i0] + frac * extended[i1]

        left_delay = np.clip(itd_ramp, 0.0, float(self.max_delay - 1))
        right_delay = np.clip(-itd_ramp, 0.0, float(self.max_delay - 1))

        left_out = sample_at(left_delay) * ramp_l * ramp_vol
        right_out = sample_at(right_delay) * ramp_r * ramp_vol

        if target_gain > 1.0:
            left_out = np.clip(left_out, -1.0, 1.0)
            right_out = np.clip(right_out, -1.0, 1.0)

        outdata[:, 0] = left_out
        outdata[:, 1] = right_out

    def start(self) -> None:
        if self._stream is None:
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                blocksize=BLOCK_SIZE,
                channels=2,
                dtype="float32",
                callback=self._callback,
            )
            self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


if __name__ == "__main__":
    audio_path = "SoundAssets/jazz.mp3"  # Replace with your 44100 Hz WAV/FLAC/OGG file path
    mono_clip = load_mono_audio(audio_path, SAMPLE_RATE)

    panner = SpatialPanner(mono_clip, volume=0.8)
    panner.start()
    try:
        duration = 6.0
        t0 = time.monotonic()
        while True:
            elapsed = time.monotonic() - t0
            angle = 90.0 * np.sin(2.0 * np.pi * elapsed / duration)
            vol = 0.5 + 0.5 * np.cos(2.0 * np.pi * elapsed / (duration * 2.0))
            panner.set_angle(angle)
            panner.set_volume(max((90-abs(angle))/90, 0.2))
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        panner.stop()