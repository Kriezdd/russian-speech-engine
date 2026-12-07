"""Install the pinned upstream Russian acoustic model, dictionary and language model."""
import argparse
import hashlib
from pathlib import Path
import os
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REVISION = "543dd32fdfef9cc966c34ad3484dfd07c7f737e2"
BASE_URL = f"https://raw.githubusercontent.com/nsu-ai-team/voxforge_ru_sphinx/{REVISION}"
DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "ru"
HMM_PATH = "model_parameters/voxforge_ru.cd_cont_200"
DICT_PATH = "voxforge_ru.dic"
LM_PATH = "voxforge_ru.lm.bin"
# Size and Git blob identifier from the upstream tree at REVISION.
FILES = {
    f"{HMM_PATH}/feat.params": (110, "475a8be4df29c308f258a52b5cf367ce2b157102"),
    f"{HMM_PATH}/mdef": (9835468, "486e983dc05a0ace28cdc5c6086bf1650e27ae7c"),
    f"{HMM_PATH}/means": (436868, "754ab11921d773a02265ac26cfb2c0fe5becba5d"),
    f"{HMM_PATH}/mixture_weights": (11264, "9a2d1736c5c32ce760507cea047d837f828c3ce0"),
    f"{HMM_PATH}/noisedict": (28, "3a54eda141c1ddaee3bd9275d71bda1ddb62343f"),
    f"{HMM_PATH}/transition_matrices": (2464, "42bcdc6161bb01f50f22fcc25003b01c1a52b307"),
    f"{HMM_PATH}/variances": (436868, "5cee1baa738c46a3554e1c09fe26745e623911f2"),
    DICT_PATH: (35382249, "e11d6ac81f4c0859472156bd542a2a40d3652f2e"),
    LM_PATH: (57598207, "1ac215344947afefd5a36eeef097821590d61ac7"),
}


def blob_hash(size):
    return hashlib.sha1(f"blob {size}\0".encode("ascii"))


def verified(path, size, checksum):
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = blob_hash(size)
    with path.open("rb") as data:
        for chunk in iter(lambda: data.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == checksum


def install(model, source=None):
    for relative, (size, checksum) in FILES.items():
        path = model / relative
        if verified(path, size, checksum):
            continue
        print(f"Установка {relative}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = (source / relative).open("rb") if source else urlopen(
            f"{BASE_URL}/{relative}", timeout=60
        )
        temp = None
        try:
            with stream, NamedTemporaryFile(dir=path.parent, delete=False) as out:
                temp = Path(out.name)
                remaining = size
                while remaining:
                    chunk = stream.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    out.write(chunk)
                    remaining -= len(chunk)
                if remaining or stream.read(1):
                    raise ValueError(f"Размер файла {relative} отличается от ожидаемого")
            if not verified(temp, size, checksum):
                raise ValueError(f"Контрольная сумма {relative} отличается от ожидаемой")
            os.replace(temp, path)
        finally:
            if temp:
                temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--source", type=Path, help="Локальная копия репозитория модели")
    args = parser.parse_args()
    try:
        install(args.model, args.source)
    except (OSError, ValueError) as error:
        sys.exit(f"Ошибка установки: {error}")
    print(f"Модель готова: {args.model}")
