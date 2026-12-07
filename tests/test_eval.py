import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from live_eval import distance, evaluate, normalized


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "manifest.json"
        self.rows = [
            {"split": "train"},
            {"split": "test", "file": "one.wav", "label": "Да", "transcript": "Да это длинная фраза"},
            {"split": "test", "file": "two.wav", "text": "нет"},
        ]
        for n, row in enumerate(self.rows[1:]):
            audio = bytes([n]) * (n + 1) * 16000
            (self.root / row["file"]).write_bytes(audio)
            row["sha256"] = hashlib.sha256(audio).hexdigest()

    def score(self):
        self.manifest.write_text(json.dumps(self.rows), encoding="utf-8")

        class Session:
            def __init__(self, model):
                self.first = True

            def feed(self, block):
                if block[0]:
                    return []
                if self.first:
                    self.first = False
                    return [("partial", "д")]
                return []

            def finish(self):
                return [("final", "нет" if self.first else "ДА!")]

        def chunks(path):
            data = path.read_bytes()
            yield data[:8000]
            yield data[8000:]

        return evaluate(self.manifest, "test", self.root, Session, chunks,
                        clock=iter(range(100)).__next__)

    def test_corpus_totals_and_partial_coverage(self):
        self.rows[2]["text"] = "мир"
        result = self.score()
        self.assertEqual(result["cer"], 3 / 5)
        self.assertEqual(result["audio_seconds"], 1.5)
        self.assertEqual(result["rtf"], 6 / 1.5)
        self.assertEqual(result["files_without_partial"], 1)
        self.assertEqual(result["median_first_partial_audio_seconds"], 0.25)

    def test_checksum(self):
        self.rows[1]["sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "сумма"):
            self.score()

    def test_empty_split(self):
        self.rows.clear()
        with self.assertRaisesRegex(ValueError, "выборка"):
            self.score()

    def test_normalization(self):
        self.assertEqual(normalized("Ёж,  идёт! Стен+а и о́кна"), "еж идет стена и окна")
        self.assertEqual(distance("два", ""), 3)
        self.assertEqual(distance("абв", "абг"), 1)
