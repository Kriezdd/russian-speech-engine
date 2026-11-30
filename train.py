"""Segmental Viterbi training from equally spaced initial state assignments."""
import argparse
from pathlib import Path
import json
import os
import tempfile
import hashlib
import numpy as np
from recognize import ROOT, read_audio, features, viterbi

STATES = 6


def fit_word(examples):
    # Pool within-word training frames for diagonal variance regularization.
    floor = np.maximum(np.vstack(examples).var(axis=0)*0.1,1e-3)
    paths = [np.arange(len(x))*STATES//len(x) for x in examples]
    for iteration in range(11):
        buckets = [np.vstack([x[p == i] for x,p in zip(examples,paths)]) for i in range(STATES)]
        mean = np.array([b.mean(axis=0) for b in buckets])
        var = np.array([np.maximum(b.var(axis=0),floor) for b in buckets])
        counts = np.array([len(b) for b in buckets])
        # Each example exits each state exactly once. Smooth both transition counts.
        stay = (counts-len(examples)+1)/(counts+2)
        if iteration == 10:
            break
        new_paths = [viterbi(x,mean,var,stay,alignment=True) for x in examples]
        if all(np.array_equal(a,b) for a,b in zip(paths,new_paths)):
            break
        paths = new_paths
    return mean,var,stay


def checked_rows():
    rows = json.loads((ROOT/'manifest.json').read_text(encoding='utf8'))
    for key in ('id','file','sha256'):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f'Duplicate corpus {key}')
    return rows


def verified_features(row):
    path = ROOT/row['file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
        raise ValueError(f'Corpus checksum mismatch: {path}')
    return features(read_audio(path)[0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example', nargs=2, action='append', default=[], metavar=('WORD','WAV'),
                        help='add a recording of a complete isolated word (repeatable)')
    parser.add_argument('--output', type=Path, default=ROOT/'trained.npz')
    args = parser.parse_args()
    train = [r for r in checked_rows() if r['split']=='train']
    groups = {}
    for row in train:
        groups.setdefault(row['label'], []).append(verified_features(row))
    for word,path in args.example:
        groups.setdefault(word, []).append(features(read_audio(path)[0]))
    words = sorted(groups)
    models = [fit_word(groups[w]) for w in words]
    mean,var,stay = map(np.array,zip(*models))
    with tempfile.NamedTemporaryFile(dir=args.output.resolve().parent,suffix='.npz',delete=False) as tmp:
        np.savez(tmp,words=words,mean=mean,var=var,stay=stay,train_ids=[r['id'] for r in train])
    os.replace(tmp.name, args.output)
    print(f'Trained {len(words)} word HMMs on {len(train)+len(args.example)} recordings')

