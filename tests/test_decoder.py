import contextlib
import importlib.util
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import live_decoder
import setup_model


class FakeVad:
    frame_bytes = 960
    frame_length = 0.03

    def __init__(self, **kwargs):
        pass

    def is_speech(self, frame):
        assert len(frame) == self.frame_bytes
        return frame[0] != 0


class FakeDecoder:
    def __init__(self, **kwargs):
        self.utterances = []
        self.open = False

    def start_utt(self):
        assert not self.open
        self.open = True
        self.utterances.append(bytearray())

    def process_raw(self, speech, no_search, full_utt):
        assert self.open
        assert not (no_search or full_utt)
        self.utterances[-1].extend(speech)

    def end_utt(self):
        assert self.open
        self.open = False

    def hyp(self):
        return SimpleNamespace(hypstr="черновик" if self.open else "итог")


class SessionTests(unittest.TestCase):
    def setUp(self):
        fake = SimpleNamespace(Decoder=FakeDecoder, Vad=FakeVad)
        with patch.dict("sys.modules", pocketsphinx=fake), patch.object(live_decoder, "FILES", {}):
            self.session = live_decoder.Session()
        self.speech = b"\1\0" * 480
        self.silence = bytes(960)

    def test_count_with_natural_pauses_stays_one_utterance(self):
        # 210 ms and 600 ms pauses inside the same phrase.
        pcm = self.speech * 5 + self.silence * 7 + self.speech * 5 + self.silence * 20 + self.speech * 5
        events = []
        for offset in range(0, len(pcm), 215):
            events.extend(self.session.feed(pcm[offset:offset + 215]))
        self.assertEqual(events, [("partial", "черновик")])
        self.assertEqual(self.session.finish(), [("final", "итог")])
        self.assertEqual(self.session._decoder.utterances, [pcm])

    def test_long_pause_starts_new_phrase_and_stop_flushes_tail(self):
        first = self.speech * 4 + self.silence * 30
        second = self.speech * 4 + b"\x01\x00"
        events = self.session.feed(first + second) + self.session.finish()
        self.assertEqual([text for kind, text in events if kind == "final"], ["итог", "итог"])
        self.assertEqual(self.session._decoder.utterances, [first, second])
        self.assertEqual(self.session.finish(), [])
        with self.assertRaises(RuntimeError):
            self.session.feed(b"")

    def test_brief_word_keeps_onset(self):
        pcm = self.silence * 3 + self.speech * 3
        self.session.feed(pcm)
        self.assertEqual(self.session.finish(), [("final", "итог")])
        self.assertEqual(self.session._decoder.utterances, [pcm])

    def test_silence(self):
        self.assertEqual(self.session.feed(self.silence * 15), [])
        self.assertEqual(self.session.finish(), [])

    def test_truncated_sample(self):
        self.session.feed(b"\x01")
        with self.assertRaisesRegex(ValueError, "отсчёта"):
            self.session.finish()


class InstallTests(unittest.TestCase):
    def test_offline_install_repair_and_corrupt_source(self):
        content = b"12345"
        digest = setup_model.blob_hash(5)
        digest.update(content)
        with TemporaryDirectory() as tmp, patch.object(
            setup_model, "FILES", {"net/lm": (5, digest.hexdigest())}
        ), contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            source = root / "input"
            path = source / "net/lm"
            path.parent.mkdir(parents=True)
            path.write_bytes(content)
            target = root / "output"
            setup_model.install(target, source)
            output = target / "net/lm"
            self.assertEqual(output.read_bytes(), content)
            output.write_bytes(b"other")
            setup_model.install(target, source)
            self.assertEqual(output.read_bytes(), content)
            path.unlink()
            setup_model.install(target, source)
            path.write_bytes(b"wrong")
            output.unlink()
            with self.assertRaises(ValueError):
                setup_model.install(target, source)
            self.assertEqual(list(output.parent.iterdir()), [])


@unittest.skipUnless(importlib.util.find_spec("pocketsphinx") and
                         (setup_model.DEFAULT_MODEL / setup_model.LM_PATH).is_file(),
                         "требуются PocketSphinx и установленная русская модель")
class NativeTests(unittest.TestCase):
    def test_silence_with_native_decoder(self):
        session = live_decoder.Session()
        self.assertEqual(session.feed(bytes(64000)) + session.finish(), [])


    def test_complete_russian_utterance(self):
        from live_audio import wav_chunks

        path = Path(__file__).resolve().parents[1] / "evaluation/sentences/040.wav"
        if not path.is_file():
            self.skipTest("Требуется локальная контрольная запись полной фразы")
        session = live_decoder.Session()
        events = []
        for block in wav_chunks(path):
            events.extend(session.feed(block))
        drafts = [text for kind, text in events if kind == "partial" and text.strip()]
        self.assertTrue(drafts, "No live draft while streaming the utterance")
        events.extend(session.finish())
        finals = " ".join(text for kind, text in events if kind == "final")
        self.assertRegex(finals.lower(), "[а-яё]", "No Russian final transcript")


if __name__ == "__main__":
    unittest.main()
