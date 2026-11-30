"""Check order, repetition and three-word paths without inserting a pause."""
import numpy as np
from recognize import ROOT, load_model, read_audio
from sequence import recognize_sequence
from train import checked_rows

if __name__ == '__main__':
    model = load_model()
    clips = {}
    for row in checked_rows():
        if row['split'] == 'test':
            clips.setdefault(row['label'],read_audio(ROOT/row['file'])[0])
    cases = [('тогда','гусев'),('гусев','тогда'),('лось','лось'),('сквозь','лось','тогда')]
    for words in cases:
        signal = np.concatenate([clips[w] for w in words])
        actual = recognize_sequence(signal,model)
        print(' '.join(words),'->',actual)
    # Independently check repeated words on unambiguous artificial feature frames.
    from sequence import decode_sequence
    toy = dict(words=np.array(['a','b']), mean=np.array([[[0.],[5.]],[[20.],[25.]]]),
               var=np.full((2,2,1),.01),stay=np.full((2,2),.5))
    x=np.repeat([0.,5.,0.,5.,20.,25.],4)[:,None]
    assert decode_sequence(x,np.zeros(len(x),bool),toy,10.) == 'a a b'

