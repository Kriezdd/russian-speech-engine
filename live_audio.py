"""Local microphone and WAV sources for the live recognizer."""

from __future__ import annotations

import os
import queue
import sys
import threading
import wave
from array import array
from collections.abc import Iterator

SAMPLE_RATE = 16_000
BLOCK_FRAMES = 800
BUFFER_BLOCKS = 40


class AudioError(RuntimeError):
    """The audio source cannot deliver a continuous PCM stream."""


def _sounddevice():
    try:
        import sounddevice
    except (ImportError, OSError) as exc:
        raise AudioError(
            "Не удалось загрузить sounddevice/PortAudio для работы с микрофоном."
        ) from exc
    return sounddevice


def devices() -> list[tuple[int, str]]:
    """List PortAudio input IDs, preserving the original device indices."""
    sd = _sounddevice()
    try:
        return [
            (index, info["name"])
            for index, info in enumerate(sd.query_devices())
            if info["max_input_channels"] > 0
        ]
    except sd.PortAudioError as exc:
        raise AudioError(f"Не удалось получить список микрофонов: {exc}") from exc


def _little_endian(pcm: bytes) -> bytes:
    if sys.byteorder == "little":
        return pcm
    samples = array("h")
    samples.frombytes(pcm)
    samples.byteswap()
    return samples.tobytes()


def microphone(device: int | None, stop: threading.Event) -> Iterator[bytes]:
    """Read microphone blocks until stop, then drain all captured audio."""
    if stop.is_set():
        return
    sd = _sounddevice()
    blocks: queue.Queue[bytes] = queue.Queue(maxsize=BUFFER_BLOCKS)
    failures: queue.SimpleQueue[str] = queue.SimpleQueue()

    def receive(data, frames, time_info, status):
        if status:
            failures.put(f"Драйвер микрофона сообщил об ошибке: {status}")
            raise sd.CallbackAbort
        try:
            blocks.put_nowait(bytes(data))
        except queue.Full:
            failures.put("Переполнение буфера микрофона: часть звука потеряна.")
            raise sd.CallbackAbort

    def check_capture():
        try:
            message = failures.get_nowait()
        except queue.Empty:
            return
        raise AudioError(message)

    try:
        with sd.RawInputStream(
            device=device,
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=BLOCK_FRAMES,
            callback=receive,
        ) as stream:
            while not stop.is_set():
                check_capture()
                try:
                    block = blocks.get(timeout=0.05)
                except queue.Empty:
                    if not stream.active:
                        check_capture()
                        raise AudioError("Микрофон неожиданно прекратил передачу звука.")
                else:
                    yield _little_endian(block)
        # PortAudio has stopped the callback, so no further writes can race the drain.
        check_capture()
        while True:
            try:
                block = blocks.get_nowait()
            except queue.Empty:
                return
            yield _little_endian(block)
    except sd.PortAudioError as exc:
        raise AudioError(
            f"Не удалось использовать микрофон в режиме mono PCM16, 16 кГц: {exc}"
        ) from exc


def wav_chunks(path: str | os.PathLike[str]) -> Iterator[bytes]:
    """Stream a PCM16 mono 16 kHz WAV using the microphone block size."""
    try:
        with wave.open(os.fspath(path), "rb") as source:
            if (
                source.getcomptype() != "NONE"
                or source.getnchannels() != 1
                or source.getsampwidth() != 2
                or source.getframerate() != SAMPLE_RATE
            ):
                raise AudioError("Требуется несжатый WAV PCM16, mono, 16 кГц.")
            remaining = source.getnframes()
            while remaining:
                frames = min(remaining, BLOCK_FRAMES)
                block = source.readframes(frames)
                if len(block) != frames * 2:
                    raise AudioError("Данные WAV оборвались до конца заявленной записи.")
                yield _little_endian(block)
                remaining -= frames
    except (OSError, wave.Error, EOFError) as exc:
        raise AudioError(f"Не удалось прочитать WAV {path}: {exc}") from exc
