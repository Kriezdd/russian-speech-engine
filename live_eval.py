"""Score the same recognizer and PCM blocks that drive the desktop application."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import statistics
import time
import unicodedata
from importlib.metadata import version


ROOT = Path(__file__).resolve().parent
PCM_BYTES_PER_SECOND = 16000 * 2


def normalized(text):
    text = unicodedata.normalize("NFC", text).lower().replace("ё", "е")
    text = text.replace("\u0301", "").replace("+", "")
    return " ".join(re.findall(r"[^\W_]+", text, re.UNICODE))


def distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for row, expected in enumerate(reference, start=1):
        current = [row]
        for col, actual in enumerate(hypothesis, start=1):
            current.append(min(current[-1] + 1, previous[col] + 1,
                               previous[col - 1] + (expected != actual)))
        previous = current
    return previous[-1]


def evaluate(manifest, split, model, session_factory, wav_chunks, clock=time.perf_counter):
    raw = manifest.read_bytes()
    rows = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("Манифест должен содержать массив записей")
    recordings = []
    seen = set()
    for row in rows:
        if row["split"] != split:
            continue
        path = manifest.parent / row["file"]
        reference = row["text"] if "text" in row else row["label"]
        target = normalized(reference)
        if not target:
            raise ValueError(f"Пустой эталон записи {path}")
        with path.open("rb") as wav:
            checksum = hashlib.file_digest(wav, "sha256").hexdigest()
        if "sha256" in row and checksum != row["sha256"].lower():
            raise ValueError(f"Контрольная сумма не совпала для {path}")
        if checksum in seen:
            raise ValueError(f"Повторная запись в выборке: {path}")
        seen.add(checksum)
        start = clock()
        session = session_factory(model)
        init_seconds = clock() - start
        duration_bytes = 0
        processing = 0.0
        first_partial = None
        finals = []
        for block in wav_chunks(path):
            duration_bytes += len(block)
            start = clock()
            events = session.feed(block)
            processing += clock() - start
            for kind, text in events:
                if kind == "partial" and text.strip() and first_partial is None:
                    first_partial = duration_bytes / PCM_BYTES_PER_SECOND
                if kind == "final" and text.strip():
                    finals.append(text.strip())
        start = clock()
        events = session.finish()
        processing += clock() - start
        finals.extend(text.strip() for kind, text in events if kind == "final" and text.strip())
        seconds = duration_bytes / PCM_BYTES_PER_SECOND
        if not seconds:
            raise ValueError(f"Пустой WAV: {path}")
        hypothesis = " ".join(finals)
        errors = distance(target, normalized(hypothesis))
        recordings.append(dict(file=row["file"], sha256=checksum, reference=reference,
                               hypothesis=hypothesis, errors=errors, reference_chars=len(target),
                               cer=errors / len(target), audio_seconds=seconds, init_seconds=init_seconds,
                               decode_seconds=processing, rtf=processing / seconds,
                               first_partial_audio_seconds=first_partial))
    if not recordings:
        raise ValueError(f"Пустая выборка {split!r}")
    total_errors = sum(r["errors"] for r in recordings)
    total_chars = sum(r["reference_chars"] for r in recordings)
    total_audio = sum(r["audio_seconds"] for r in recordings)
    total_decode = sum(r["decode_seconds"] for r in recordings)
    partials = [r["first_partial_audio_seconds"] for r in recordings
                if r["first_partial_audio_seconds"] is not None]
    return dict(manifest=str(manifest), manifest_sha256=hashlib.sha256(raw).hexdigest(),
                split=split, model=str(model), recordings=recordings, files=len(recordings),
                errors=total_errors, reference_chars=total_chars, cer=total_errors / total_chars,
                audio_seconds=total_audio, decode_seconds=total_decode, rtf=total_decode / total_audio,
                files_without_partial=len(recordings) - len(partials),
                median_first_partial_audio_seconds=statistics.median(partials) if partials else None)


def main():
    parser = argparse.ArgumentParser(description="Оценка CER, RTF и начала потоковой выдачи")
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifest.json")
    parser.add_argument("--split", default="test")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "ru")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        from live_audio import wav_chunks
        from live_decoder import Session
        if args.output and args.output.resolve() == args.manifest.resolve():
            raise ValueError("Файл отчёта должен отличаться от манифеста")
        report = evaluate(args.manifest, args.split, args.model, Session, wav_chunks)
        report.update(python=platform.python_version(), pocketsphinx=version("pocketsphinx"),
                      system=platform.platform(), cpu=platform.processor())
        serialized = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            args.output.write_text(serialized + "\n", encoding="utf-8")
        print(serialized)
    except (ImportError, ValueError, KeyError, OSError, RuntimeError) as error:
        parser.exit(1, f"Ошибка оценки: {error}\n")


if __name__ == "__main__":
    main()
