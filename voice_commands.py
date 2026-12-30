"""Push-to-talk helper that feeds a spoken destination into navigation.py.

navigation.py checks whether G is held and passes that state to this class.
This class records and transcribes the speech, but it does not run navigation
or decide what the words mean. It sends the recognized destination back through
the callback supplied by navigation.py; that callback updates args.goal and
signals the main loop to ask the LLM about the new destination.
"""

import threading
import time
from collections.abc import Callable


class VoiceCommands:
    """Record a destination while G is held, then hand its transcript to navigation."""

    def __init__(
        self,
        on_destination: Callable[[str], None],
        language: str = "en-US",
        max_recording_seconds: float = 10.0,
    ):
        # navigation.py gives us the function to call once Google recognizes speech.
        self._on_destination = on_destination
        self._language = language
        self._max_recording_seconds = max_recording_seconds
        # Key polling happens in navigation's loop, while recording happens in a thread.
        # These fields let those two parts share state without blocking the camera.
        self._lock = threading.Lock()
        self._key_down = False
        self._recording = False
        self._busy = False
        self._closed = False
        self._stop_event = None
        self._chunks = []
        # navigation.py draws this text over the camera view as voice-input feedback.
        self._status = "Hold G to speak a destination"
        self._thread = None

    @property
    def status(self) -> str:
        # This is just for the on-screen status; it is not sent to the LLM.
        with self._lock:
            return self._status

    def update_key_state(self, pressed: bool) -> None:
        # navigation.py calls this every frame with the current G-key state.
        start_thread = None
        with self._lock:
            if self._closed:
                return
            # Start only on the transition from up to down, not on every held frame.
            if pressed and not self._key_down:
                self._key_down = True
                if not self._busy:
                    self._busy = True
                    self._recording = True
                    self._chunks = []
                    self._stop_event = threading.Event()
                    self._status = "Listening... release G to submit"
                    start_thread = threading.Thread(
                        target=self._capture_and_transcribe,
                        args=(self._stop_event,),
                        daemon=True,
                    )
                    self._thread = start_thread
            # Releasing G ends the recording; the worker then sends it for transcription.
            elif not pressed and self._key_down:
                self._key_down = False
                if self._recording:
                    self._recording = False
                    self._status = "Transcribing..."
                    self._stop_event.set()

        if start_thread is not None:
            # Do mic setup in the background so navigation can keep reading camera frames.
            start_thread.start()

    def stop(self) -> None:
        # navigation.py calls this during shutdown so the microphone worker can exit too.
        with self._lock:
            self._closed = True
            self._key_down = False
            self._recording = False
            self._status = "Voice input stopped"
            if self._stop_event is not None:
                self._stop_event.set()
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)

    def _capture_and_transcribe(self, stop_event: threading.Event) -> None:
        # Load audio packages only when the user asks to record.
        try:
            import sounddevice as sd
            import speech_recognition as sr
        except ImportError as exc:
            self._finish(f"Voice input unavailable: {exc}")
            return

        try:
            # Use the PC's selected default microphone and its supported sample rate.
            sample_rate = int(sd.query_devices(kind="input")["default_samplerate"])
            if sample_rate <= 0:
                self._finish("Microphone error: invalid input sample rate")
                return

            def capture_callback(indata, frames, time_info, status):
                if status:
                    print(f"[voice] audio capture status: {status}")
                with self._lock:
                    # The audio library calls this while recording; ignore audio after G is released.
                    if self._recording and not self._closed:
                        self._chunks.append(indata.copy().tobytes())

            # The stream closes when G is released or when the safety time limit is reached.
            with sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="int16",
                callback=capture_callback,
            ):
                started_at = time.monotonic()
                while not stop_event.wait(0.05):
                    if time.monotonic() - started_at >= self._max_recording_seconds:
                        with self._lock:
                            self._recording = False
                            self._status = "Recording limit reached; transcribing..."
                        stop_event.set()

        except (OSError, sd.PortAudioError) as exc:
            self._finish(f"Microphone error: {exc}")
            return

        with self._lock:
            if self._closed:
                self._busy = False
                return
            audio_bytes = b"".join(self._chunks)
            self._chunks = []
            self._recording = False
            self._status = "Transcribing..."

        if not audio_bytes:
            self._finish("No audio captured; hold G and speak")
            return

        # Google turns the recording into words; this helper does not classify commands.
        try:
            audio = sr.AudioData(audio_bytes, sample_rate, 2)
            destination = sr.Recognizer().recognize_google(
                audio, language=self._language
            ).strip()
        except sr.UnknownValueError:
            self._finish("Speech not understood; try again")
            return
        except sr.RequestError as exc:
            self._finish(f"Online speech recognition failed: {exc}")
            return

        if not destination:
            self._finish("No destination recognized; try again")
            return

        with self._lock:
            if self._closed:
                self._busy = False
                return
        # This callback is the bridge back to navigation.py: it updates the active goal.
        self._on_destination(destination)
        self._finish(f"Destination set: {destination}")

    def _finish(self, status: str) -> None:
        with self._lock:
            self._status = status
            self._recording = False
            # Unlock voice input so the user can hold G again for another destination.
            self._busy = False
        print(f"[voice] {status}")
