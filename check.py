"""Run the fixed held-out evaluation and report all predictions."""
from time import perf_counter
from recognize import ROOT, load_model, predict, viterbi
from train import checked_rows, verified_features
import numpy as np
import wave


def edit_distance(ref, hyp):
    row = list(range(len(hyp)+1))
    for i,a in enumerate(ref,1):
        nxt = [i]
        for j,b in enumerate(hyp,1):
            nxt.append(min(row[j]+1,nxt[-1]+1,row[j-1]+(a!=b)))
        row=nxt
    return row[-1]


if __name__=='__main__':
    fake = np.array([[0.],[0.],[3.],[3.]])
    path = viterbi(fake,np.array([[0.],[3.]]),np.ones((2,1)),np.full(2,0.5),alignment=True)
    np.testing.assert_array_equal(path,[0,0,1,1])
    rows = checked_rows()
    model = load_model()
    assert set(model['train_ids']) == {r['id'] for r in rows if r['split']=='train'}
    test = [r for r in rows if r['split']=='test']
    correct = edits = chars = 0
    elapsed = seconds = 0.
    for r in test:
        start = perf_counter()
        hyp = predict(verified_features(r),model)
        elapsed += perf_counter()-start
        with wave.open(str(ROOT/r['file'])) as w:
            seconds += w.getnframes()/w.getframerate()
        ref=r['label']
        print(r['id'],ref,'->',hyp)
        correct += ref == hyp
        edits += edit_distance(ref,hyp)
        chars += len(ref)
    print(f'Accuracy={correct}/{len(test)} ({correct/len(test):.1%})  CER={edits}/{chars} ({edits/chars:.1%})  RTF={elapsed/seconds:.3f}')
