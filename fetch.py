"""Rebuild the labelled first-word clips from the pinned human speech corpus."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import wave
from urllib.request import Request, urlopen
import numpy as np

ROOT = Path(__file__).resolve().parent
REV = '304c09e1c19ac53b0263b0d9c14a620bcd0b8286'
BASE = f'https://raw.githubusercontent.com/tseykovets/st_ru_rusakevich_remastered/{REV}'
WORDS = {'гусев','тогда','сквозь','лось'}


def get(name, headers=None):
    req = Request(f'{BASE}/{name}', headers=headers or {})
    with urlopen(req, timeout=60) as response:
        return response.read(384512) if headers else response.read()


def clip(row):
    raw = get('wav/'+row['id']+'.wav', {'Range':'bytes=0-384511'})
    with wave.open(io.BytesIO(raw)) as wav:
        assert (wav.getframerate(),wav.getsampwidth(),wav.getnchannels()) == (48000,2,2)
        x = np.frombuffer(wav.readframes(90000),'<i2').reshape(-1,2).mean(axis=1)
    # First word is labelled in the transcript. The corpus has no word timestamps.
    # Use the same fixed prefix after energy onset for every label and split.
    t = np.arange(-48,49)
    h = np.sinc(t*0.3125)*np.hamming(len(t))
    x = np.convolve(x,h/h.sum(),'same')[::3]
    blocks = x[:len(x)//160*160].reshape(-1,160)
    rms = np.sqrt((blocks**2).mean(axis=1))
    onset = int(np.flatnonzero(rms > max(180,0.08*rms.max()))[0])*160
    start = max(0,onset-160)
    samples = x[start:onset+6400].round().clip(-32768,32767).astype('<i2')
    path = ROOT/row['file']
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),'wb') as out:
        out.setparams((1,2,16000,0,'NONE',''))
        out.writeframes(samples.tobytes())
    row.update(start_seconds=start/16000,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return row


if __name__ == '__main__':
    prompts = json.loads(get('promts.json'))
    exclude = set(json.loads(get('promts_exclude.json')))
    items = []
    for word in sorted(WORDS):
        ids = [i for i in sorted(prompts) if i not in exclude and
               re.findall('[а-яё]+',prompts[i].lower().replace('+',''))[0] == word]
        if len(ids)<4:
            raise ValueError(f'Too few utterances for {word}')
        for index,i in enumerate(ids):
            items.append(dict(id=i, label=word, transcript=prompts[i], file=f'corpus/{i}.wav',
                              split='test' if index%3 == 2 else 'train'))
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(clip,items))
    (ROOT/'manifest.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    print(f'{len(rows)} recordings')
