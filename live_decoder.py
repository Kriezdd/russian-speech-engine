"""Streaming Russian transcription. All operations on a session use one worker thread."""
from collections import deque
from os.path import relpath
from pathlib import Path

from setup_model import DEFAULT_MODEL, DICT_PATH, FILES, HMM_PATH, LM_PATH

SAMPLE_RATE = 16000


class Session:
    """Consume signed little-endian PCM16 mono and emit (kind, text) pairs."""

    def __init__(self, model: Path = DEFAULT_MODEL):
        model = Path(model)
        for relative, (size, _) in FILES.items():
            path = model / relative
            if not path.is_file() or path.stat().st_size != size:
                raise FileNotFoundError(
                    f"Модель отсутствует или повреждена ({path}). Запустите python setup_model.py."
                )
        try:
            from pocketsphinx import Decoder, Vad
        except ImportError as exc:
            raise RuntimeError("Установите зависимости: python -m pip install -r requirements-live.txt") from exc
        # Keep paths relative for native Windows builds when launched inside the project.
        model = model.resolve()
        try:
            model = Path(relpath(model))
        except ValueError:
            pass  # Windows cannot express a relative path across drives.
        self._decoder = Decoder(
            hmm=str(model / HMM_PATH), dict=str(model / DICT_PATH),
            lm=str(model / LM_PATH), samprate=SAMPLE_RATE, loglevel="ERROR",
        )
        self._vad = Vad(sample_rate=SAMPLE_RATE, frame_length=0.03)
        self._pre_roll = deque(maxlen=round(0.18 / self._vad.frame_length))
        self._end_frames = round(0.9 / self._vad.frame_length)
        self._speech_frames = 0
        self._silence_frames = 0
        self._buffer = bytearray()
        self._closed = False
        self._active = False
        self._partial = ""
        self._since_partial = 0

    def _text(self):
        hypothesis = self._decoder.hyp()
        return hypothesis.hypstr.strip() if hypothesis else ""

    def _end_phrase(self, events):
        self._decoder.end_utt()
        events.append(("final", self._text()))
        self._partial = ""
        self._since_partial = 0
        self._active = False
        self._silence_frames = 0
        self._speech_frames = 0

    def _process_frame(self, frame, events):
        # VAD needs exactly one full frame, even if stop lands between frames.
        voiced = self._vad.is_speech(frame.ljust(self._vad.frame_bytes, b"\0"))
        if not self._active:
            self._pre_roll.append(frame)
            self._speech_frames = self._speech_frames + 1 if voiced else 0
            if self._speech_frames < 2:
                return
            self._decoder.start_utt()
            self._active = True
            frame = b"".join(self._pre_roll)
            self._pre_roll.clear()

        self._decoder.process_raw(frame, False, False)
        self._silence_frames = 0 if voiced else self._silence_frames + 1
        if self._silence_frames >= self._end_frames:
            self._end_phrase(events)
            return
        self._since_partial += len(frame)
        if self._since_partial >= int(SAMPLE_RATE * 2 * 0.15):
            text = self._text()
            if text != self._partial:
                events.append(("partial", text))
                self._partial = text
            self._since_partial = 0

    def feed(self, pcm: bytes) -> list[tuple[str, str]]:
        if self._closed:
            raise RuntimeError("Сессия уже завершена")
        self._buffer.extend(pcm)
        events = []
        frame_bytes = self._vad.frame_bytes
        consumed = len(self._buffer) // frame_bytes * frame_bytes
        for offset in range(0, consumed, frame_bytes):
            self._process_frame(bytes(self._buffer[offset:offset + frame_bytes]), events)
        del self._buffer[:consumed]
        return events

    def finish(self) -> list[tuple[str, str]]:
        if self._closed:
            return []
        if len(self._buffer) % 2:
            raise ValueError("Аудиопоток обрывается посередине 16-битного отсчёта")
        events = []
        if self._buffer:
            self._process_frame(bytes(self._buffer), events)
        if self._active:
            self._end_phrase(events)
        self._buffer.clear()
        self._pre_roll.clear()
        self._closed = True
        return events
