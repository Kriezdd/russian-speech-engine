"""Decode any number of vocabulary words with an optional non-speech state."""
import numpy as np


def decode_sequence(x, quiet, model, penalty):
    from recognize import emissions

    words = model['words']
    count, states = model['stay'].shape
    silence = count*states
    obs = np.concatenate([emissions(x, m, v) for m, v in zip(model['mean'], model['var'])],axis=1)
    # Subtract a common frame score; preserve relative word likelihoods.
    obs -= obs.max(axis=1,keepdims=True)
    obs = np.column_stack((obs,np.where(quiet, 0., -80.)))
    obs[quiet,:silence] -= 35.
    starts = np.arange(0,silence,states)
    ends = starts+states-1
    stay = np.log(model['stay'].ravel())
    step = np.log1p(-model['stay'].ravel())
    # Flat vocabulary prior and a fixed word entry cost to discourage insertions.
    entry = -np.log(count)-penalty
    best = np.full(silence+1,-np.inf)
    best[starts],best[silence] = entry,0.
    best += obs[0]
    history = np.empty((len(x),silence+1),int)
    ids = np.arange(silence+1)
    for t in range(1,len(x)):
        prev = ids.copy()
        scores = best.copy()
        scores[:silence] += stay
        shifted = best[:silence-1]+step[:-1]
        inside = np.flatnonzero((ids[1:silence]%states != 0) & (shifted > scores[1:silence]))+1
        scores[inside] = shifted[inside-1]
        prev[inside] = inside-1
        exits = best[ends]+step[ends]
        w = exits.argmax()
        source, value = ends[w], exits[w]
        if value > scores[silence]:
            scores[silence],prev[silence] = value,source
        if best[silence] > value:
            source,value = silence,best[silence]
        opened = starts[value+entry > scores[starts]]
        prev[opened], scores[opened] = source,value+entry
        history[t] = prev
        best = scores+obs[t]
    finals = np.r_[ends,silence]
    state = finals[np.argmax(np.r_[best[ends]+step[ends],best[silence]])]
    result = []
    for t in range(len(x)-1,-1,-1):
        parent = history[t,state] if t else -1
        if state != silence and state%states == 0 and parent != state:
            result.append(str(words[state//states]))
        state = parent
    return ' '.join(reversed(result))


def recognize_sequence(samples,model,penalty=300.):
    from recognize import features
    x = features(samples)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(samples,(0,max(0,410-len(samples)))),410)[::160]
    rms = np.sqrt(np.mean(frames**2,axis=1))
    quiet = rms < max(1.,rms.max()*0.045)
    # Restore local cepstral centering after sustained silence. Word transitions
    # are still possible on every frame, including in uninterrupted speech.
    edges = np.flatnonzero(np.diff(np.r_[False,quiet,False]))
    cuts = [(a+b)//2 for a,b in zip(edges[::2],edges[1::2]) if b-a >= 15]
    for a,b in zip([0,*cuts],[*cuts,len(x)]):
        voiced = ~quiet[a:b]
        if voiced.any() and cuts:
            x[a:b,:13] -= x[a:b,:13][voiced].mean(axis=0)
    return decode_sequence(x,quiet,model,penalty)




