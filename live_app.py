"""Windows desktop interface for local, streaming Russian dictation."""
import queue
import threading
from contextlib import closing
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

MODEL = Path(__file__).resolve().parent / "models" / "ru"


def capture(device, stop, emit, wav_path=None):
    import live_audio
    from live_decoder import Session

    session = Session(MODEL)
    if not stop.is_set():
        source = live_audio.wav_chunks(wav_path) if wav_path else live_audio.microphone(device, stop)
        with closing(source) as chunks:
            first = True
            for chunk in chunks:
                if wav_path and stop.is_set():
                    break
                if first:
                    emit("status", f"Обработка WAV · {wav_path.name}" if wav_path else "Идёт диктовка")
                    first = False
                for kind, text in session.feed(chunk):
                    emit(kind, text)
    for kind, text in session.finish():
        emit(kind, text)


def record(device, stop, emit, wav_path=None):
    try:
        capture(device, stop, emit, wav_path)
    except Exception as exc:
        emit("error", str(exc) or type(exc).__name__)
    finally:
        emit("done", "")


class Dictation:
    def __init__(self, root):
        self.root = root
        root.title("Живая диктовка")
        root.minsize(560, 380)
        self.events = queue.SimpleQueue()
        self.stop = None
        self.closing = False
        self.dirty = False
        self.device_ids = [None]
        self.partial = tk.StringVar()
        self.status = tk.StringVar(value="Поиск микрофонов…")
        frame = ttk.Frame(root, padding=16)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(3, weight=1)
        ttk.Label(frame, text="Микрофон").grid(row=0, column=0, sticky="w")
        self.selector = ttk.Combobox(frame, state="readonly", values=["Системный по умолчанию"])
        self.selector.current(0)
        self.selector.grid(row=1, column=0, sticky="ew", pady=(2, 10))
        self.toggle = ttk.Button(frame, text="Начать", command=self.toggle_record, state="disabled")
        self.toggle.grid(row=1, column=1, padx=(8, 0), pady=(2, 10))
        ttk.Label(frame, text="Расшифровка").grid(row=2, column=0, sticky="w")
        self.open_file = ttk.Button(frame, text="Открыть WAV…", command=self.choose_file)
        self.open_file.grid(row=2, column=1, sticky="e", pady=(0, 4))
        self.text = ScrolledText(frame, width=64, height=12, wrap="word", state="disabled")
        self.text.grid(row=3, column=0, columnspan=2, sticky="nsew")
        ttk.Label(frame, text="Текущая фраза").grid(row=4, column=0, sticky="w", pady=(10, 0))
        self.preview = ttk.Label(frame, textvariable=self.partial, wraplength=500)
        self.preview.grid(row=5, column=0, columnspan=2, sticky="ew")
        frame.bind("<Configure>", lambda event: self.preview.configure(wraplength=max(240, event.width - 40)))
        ttk.Label(frame, textvariable=self.status, wraplength=380).grid(row=6, column=0, sticky="w", pady=(10, 0))
        self.export = ttk.Button(frame, text="Сохранить текст…", command=self.save, state="disabled")
        self.export.grid(row=6, column=1, sticky="e", pady=(10, 0))
        root.protocol("WM_DELETE_WINDOW", self.close)
        threading.Thread(target=self.load_devices, daemon=True).start()
        root.after(40, self.poll)

    def emit(self, kind, value):
        self.events.put((kind, value))

    def load_devices(self):
        try:
            from live_audio import devices

            self.emit("devices", devices())
        except Exception as exc:
            self.emit("devices", [])
            self.emit("device_error", f"Не удалось получить список микрофонов. {exc}")

    def choose_file(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("Запись WAV", "*.wav")])
        if path:
            self.start(Path(path))

    def toggle_record(self):
        if self.stop is not None:
            self.stop.set()
            self.toggle.configure(state="disabled")
            self.status.set("Завершение фразы…")
            return
        self.start()

    def start(self, wav_path=None):
        self.stop = threading.Event()
        self.status.set(f"Открывается WAV · {wav_path.name}" if wav_path else "Подготовка к диктовке…")
        self.partial.set("")
        self.selector.configure(state="disabled")
        self.open_file.configure(state="disabled")
        self.toggle.configure(text="Остановить", state="normal")
        device = self.device_ids[self.selector.current()]
        threading.Thread(target=record, args=(device, self.stop, self.emit, wav_path), daemon=True).start()

    def poll(self):
        for _ in range(100):
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "devices":
                self.device_ids = [None] + [identifier for identifier, _ in value]
                self.selector.configure(values=["Системный по умолчанию"] + [f"{identifier} · {name}" for identifier, name in value])
                self.selector.current(0)
                if self.stop is None:
                    self.toggle.configure(state="normal")
                    self.status.set("Готово к диктовке" if value else "Микрофоны не найдены. Можно открыть WAV.")
            elif kind == "device_error" and self.stop is None:
                self.status.set(value)
            elif kind == "status" and self.stop is not None and not self.stop.is_set():
                self.status.set(value)
            elif kind == "partial":
                self.partial.set(value)
            elif kind == "final":
                self.partial.set("")
                if value.strip():
                    self.text.configure(state="normal")
                    self.text.insert("end", value.strip() + "\n")
                    self.text.see("end")
                    self.text.configure(state="disabled")
                    self.dirty = True
                    self.export.configure(state="normal")
            elif kind == "error":
                self.status.set("Ошибка. " + value)
            elif kind == "done":
                self.stop = None
                self.partial.set("")
                self.toggle.configure(text="Начать", state="normal")
                self.open_file.configure(state="normal")
                self.selector.configure(state="readonly")
                if not self.status.get().startswith("Ошибка."):
                    self.status.set("Распознавание завершено")
                if self.closing:
                    if self.close():
                        return
        self.root.after(40, self.poll)

    def save(self):
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".txt",
                                           filetypes=[("Текст", "*.txt")])
        if not path:
            return False
        try:
            Path(path).write_text(self.text.get("1.0", "end-1c"), encoding="utf-8")
        except OSError as exc:
            messagebox.showerror("Сохранение", str(exc), parent=self.root)
            return False
        self.dirty = False
        return True

    def close(self):
        if self.stop is not None:
            self.closing = True
            self.toggle_record()
            return False
        self.closing = False
        if self.dirty:
            answer = messagebox.askyesnocancel("Завершить работу", "Сохранить расшифровку перед выходом?", parent=self.root)
            if answer is None or (answer and not self.save()):
                return False
        self.root.destroy()
        return True


if __name__ == "__main__":
    window = tk.Tk()
    Dictation(window)
    window.mainloop()
