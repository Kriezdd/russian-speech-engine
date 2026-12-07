import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import live_audio as audio


class FakeDriver:
    class PortAudioError(Exception):
        pass

    class CallbackAbort(Exception):
        pass

    def __init__(self, chunks=(), status=None, active=True):
        self.chunks = chunks
        self.status = status
        self.active = active
        self.closed = False

    def RawInputStream(self, **kwargs):
        self.settings = kwargs
        return self

    def __enter__(self):
        for block in self.chunks:
            try:
                self.settings["callback"](block, len(block) // 2, None, self.status)
            except self.CallbackAbort:
                self.active = False
                break
        return self

    def __exit__(self, *args):
        self.closed = True

    def query_devices(self):
        return [
            {"name": "output", "max_input_channels": 0},
            {"name": "mic", "max_input_channels": 2},
        ]


class MicrophoneTests(unittest.TestCase):
    def test_input_indices(self):
        with patch.object(audio, "_sounddevice", return_value=FakeDriver()):
            self.assertEqual(audio.devices(), [(1, "mic")])

    def test_stop_drains_and_closes(self):
        chunks = [bytes([n, 0]) * audio.BLOCK_FRAMES for n in (1, 2, 3)]
        driver = FakeDriver(chunks)
        stop = threading.Event()
        with patch.object(audio, "_sounddevice", return_value=driver):
            source = audio.microphone(7, stop)
            self.assertEqual(next(source), chunks[0])
            stop.set()
            self.assertEqual(list(source), chunks[1:])
        self.assertTrue(driver.closed)
        self.assertEqual(driver.settings["device"], 7)
        self.assertEqual(driver.settings["samplerate"], 16000)

    def test_prestopped_skips_device(self):
        stop = threading.Event()
        stop.set()
        with patch.object(audio, "_sounddevice") as load:
            self.assertEqual(list(audio.microphone(None, stop)), [])
            load.assert_not_called()

    def test_early_close(self):
        driver = FakeDriver([bytes(1600)])
        with patch.object(audio, "_sounddevice", return_value=driver):
            source = audio.microphone(None, threading.Event())
            next(source)
            source.close()
        self.assertTrue(driver.closed)

    def test_failures_close_device(self):
        cases = (
            (FakeDriver([b"00"] * (audio.BUFFER_BLOCKS + 1)), "Переполнение"),
            (FakeDriver([b"00"], status="input overflow"), "input overflow"),
            (FakeDriver(active=False), "прекратил"),
        )
        for driver, error in cases:
            with self.subTest(error=error), patch.object(
                audio, "_sounddevice", return_value=driver
            ):
                with self.assertRaisesRegex(audio.AudioError, error):
                    list(audio.microphone(None, threading.Event()))
                self.assertTrue(driver.closed)


class WavTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "источник.wav"

    def write_wav(self, pcm, channels=1, rate=16000, width=2):
        with wave.open(str(self.path), "wb") as dest:
            dest.setparams((channels, width, rate, 0, "NONE", ""))
            dest.writeframes(pcm)

    def test_block_and_tail(self):
        pcm = b"\x03\x07" * (audio.BLOCK_FRAMES + 7)
        self.write_wav(pcm)
        blocks = list(audio.wav_chunks(self.path))
        self.assertEqual([len(b) for b in blocks], [audio.BLOCK_FRAMES * 2, 14])
        self.assertEqual(b"".join(blocks), pcm)

    def test_wrong_rates_channels_widths(self):
        for kwargs in ({"channels": 2}, {"rate": 44100}, {"width": 1}):
            with self.subTest(kwargs=kwargs):
                self.write_wav(bytes(16), **kwargs)
                with self.assertRaisesRegex(audio.AudioError, "PCM16"):
                    list(audio.wav_chunks(self.path))

    def test_truncated_payload(self):
        self.write_wav(bytes(200))
        self.path.write_bytes(self.path.read_bytes()[:-2])
        with self.assertRaisesRegex(audio.AudioError, "оборвались"):
            list(audio.wav_chunks(self.path))

    def test_empty_wav(self):
        self.write_wav(b"")
        self.assertEqual(list(audio.wav_chunks(self.path)), [])


if __name__ == "__main__":
    unittest.main()
