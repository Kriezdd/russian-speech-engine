import tempfile
import threading
import tkinter as tk
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import live_app


class WorkerTests(unittest.TestCase):
    def test_stop_drains_audio_and_flushes(self):
        stop = threading.Event()
        events = []
        decoder = Mock()
        decoder.feed.side_effect = [[("partial", "при")], [("partial", "привет")]]
        decoder.finish.return_value = [("final", "привет")]
        def audio(device, event):
            self.assertEqual(device, 7)
            yield b"01"
            event.set()
            yield b"23"

        modules = {"live_audio": SimpleNamespace(microphone=audio),
                   "live_decoder": SimpleNamespace(Session=lambda model: decoder)}
        with patch.dict("sys.modules", modules):
            live_app.record(7, stop, lambda *event: events.append(event))
        self.assertEqual(events, [("status", "Идёт диктовка"), ("partial", "при"),
                                  ("partial", "привет"), ("final", "привет"), ("done", "")])

    def test_error_releases_controls(self):
        emit = Mock()
        with patch.object(live_app, "capture", side_effect=OSError("устройство отключено")):
            live_app.record(None, threading.Event(), emit)
        self.assertEqual([event.args for event in emit.call_args_list],
                         [("error", "устройство отключено"), ("done", "")])

    def test_wav_stop_finishes_already_processed_audio(self):
        stop = threading.Event()
        path = Path("запись.wav")
        def chunks(selected):
            self.assertEqual(selected, path)
            yield b"01"
            stop.set()
            yield b"23"
        decoder = Mock()
        decoder.feed.return_value = [("partial", "сло")]
        decoder.finish.return_value = [("final", "слово")]
        modules = {"live_audio": SimpleNamespace(wav_chunks=chunks),
                   "live_decoder": SimpleNamespace(Session=lambda model: decoder)}
        emit = Mock()
        with patch.dict("sys.modules", modules):
            live_app.record(None, stop, emit, path)
        decoder.feed.assert_called_once_with(b"01")
        self.assertEqual([item.args for item in emit.call_args_list],
                         [("status", "Обработка WAV · запись.wav"), ("partial", "сло"),
                          ("final", "слово"), ("done", "")])


class DesktopTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        with patch.object(live_app.Dictation, "load_devices", return_value=None):
            self.app = live_app.Dictation(self.root)

    def test_wav_button_when_no_microphones(self):
        app = self.app
        app.emit("devices", [])
        app.poll()
        with patch.object(live_app.filedialog, "askopenfilename", return_value="пример.wav"), \
             patch.object(live_app.threading, "Thread") as worker:
            app.open_file.invoke()
        self.assertEqual(worker.call_args.kwargs["args"][-1], Path("пример.wav"))
        self.assertEqual(str(app.open_file["state"]), "disabled")
        app.toggle.invoke()
        self.assertTrue(app.stop.is_set())
        app.emit("done", "")
        app.poll()
        self.assertEqual(str(app.open_file["state"]), "normal")

    def test_partial_final_error_and_utf8_export(self):
        app = self.app
        app.emit("devices", [(2, "Микрофон")])
        app.emit("partial", "сло")
        app.poll()
        self.assertEqual(app.partial.get(), "сло")
        self.assertEqual(app.text.get("1.0", "end-1c"), "")
        app.emit("final", "слово")
        app.emit("error", "кабель отключён")
        app.emit("done", "")
        app.poll()
        self.assertEqual(app.partial.get(), "")
        self.assertIn("кабель отключён", app.status.get())
        self.assertEqual(str(app.toggle["state"]), "normal")
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "диктовка.txt"
            with patch.object(live_app.filedialog, "asksaveasfilename", return_value=str(output)):
                self.assertTrue(app.save())
            self.assertEqual(output.read_text(encoding="utf-8"), "слово\n")
        self.assertFalse(app.dirty)


if __name__ == "__main__":
    unittest.main()
