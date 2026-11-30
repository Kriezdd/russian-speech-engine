"""Recognize one isolated Russian command using a locally trained word HMM."""
import argparse
from pathlib import Path
import wave
from time import perf_counter
import numpy as np

ROOT = Path(__file__).resolve().parent


def read_audio(path):
    with wave.open(str(path), 'rb') as wav:
        rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
        raw = wav.readframes(wav.getnframes())
        if not raw or len(raw) != wav.getnframes()*channels*width:
            raise ValueError(f'Empty or incomplete WAV: {path}')
    if width == 3:
        b = np.frombuffer(raw, 'u1').reshape(-1, 3).astype(np.int32)
        x = ((b[:, 0] | b[:, 1]<<8 | b[:, 2]<<16) ^ 0x800000) - 0x800000
    elif width in (1, 2, 4):
        x = np.frombuffer(raw, {1:'u1', 2:'<i2', 4:'<i4'}[width]).astype(float)
        if width == 1:
            x -= 128
    else:
        raise ValueError('Expected integer PCM')
    x = x.reshape(-1,channels).mean(axis=1) * 2**(16-8*width)
    duration = len(x)/rate
    if rate != 16000:
        if rate > 16000:
            t = np.arange(-48, 49)
            kernel = np.sinc(t*15000/rate)*np.hamming(len(t))
            x = np.convolve(np.pad(x,48), kernel/kernel.sum(), 'valid')
        x = np.interp(np.arange(round(duration*16000))*rate/16000, np.arange(len(x)), x)
    # Discard long recording margins before allocating frames to word states.
    blocks = np.pad(x,(0,(-len(x))%160)).reshape(-1,160)
    rms = np.sqrt(np.mean(blocks**2,axis=1))
    active = np.flatnonzero(rms > max(1.0, rms.max()*0.05))
    if not len(active):
        raise ValueError('No audible command')
    return x[max(0,(active[0]-3)*160):(active[-1]+4)*160], duration

def features(samples):
    # Static cepstra and centered first and second differences.
    signal = samples.copy()
    signal[1:] -= 0.97 * samples[:-1]
    width, hop = 410, 160
    padding = max(0, width - len(signal))
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(signal, (0, padding)), width)[::hop]
    power = abs(np.fft.rfft(frames * np.hamming(width), n=512)) ** 2
    mel_edges = np.linspace(np.log1p(130 / 700), np.log1p(6800 / 700), 27)
    edges = np.round(700 * np.expm1(mel_edges) * 512 / 16000)
    bins = np.arange(257)
    bank = []
    for low, center, high in zip(edges, edges[1:], edges[2:]):
        triangle = np.minimum((bins-low)/(center-low), (high-bins)/(high-center))
        bank.append(np.maximum(0, triangle) * 2 / ((high-low)*16000/512))
    logmel = np.log(np.maximum(power @ np.array(bank).T, 1e-10))
    k = np.arange(13)
    dct = np.cos(np.pi / 25 * (np.arange(25)[:, None]+0.5) * k) * np.sqrt(2/25)
    dct[:, 0] /= np.sqrt(2)
    cep = (logmel @ dct) * (1 + 11*np.sin(np.pi*k/22))
    voiced = cep[:, 0] >= 0
    cep -= (cep[voiced] if voiced.any() else cep).mean(axis=0)
    t = np.arange(len(cep))
    def at(offset):
        return cep[np.clip(t + offset, 0, len(t)-1)]
    return np.hstack((cep, at(2)-at(-2), at(3)-at(-1)-at(1)+at(-3)))



def emissions(x, mean, var):
    return -0.5 * (np.log(2*np.pi*var) + (x[:, None]-mean)**2/var).sum(axis=2)


def viterbi(x, mean, var, stay, alignment=False):
    obs = emissions(x, mean, var)
    n, states = obs.shape
    best = np.full(states, -np.inf)
    best[0] = obs[0,0]
    jumps = np.zeros((n,states),bool) if alignment else None
    loop, step = np.log(stay), np.log1p(-stay)
    for t in range(1,n):
        advance = np.r_[-np.inf, best[:-1]+step[:-1]]
        repeat = best+loop
        if alignment:
            jumps[t] = advance > repeat
        best = np.maximum(repeat,advance)+obs[t]
    score = best[-1]+step[-1]  # final state's exit
    if not alignment:
        return score
    if not np.isfinite(score):
        raise ValueError('Too few frames for word HMM')
    path = np.empty(n,int)
    path[-1] = states-1
    for t in range(n-1,0,-1):
        path[t-1] = path[t] - int(jumps[t,path[t]])
    return path


def predict(x, model):
    scores = [viterbi(x, m, v, s) for m,v,s in zip(model['mean'],model['var'],model['stay'])]
    if not np.isfinite(scores).any():
        raise ValueError('Too few speech frames')
    return str(model['words'][np.argmax(scores)])


def load_model(path=ROOT/'trained.npz'):
    with np.load(path,allow_pickle=False) as archive:
        return dict(archive)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wav', type=Path)
    parser.add_argument('--single', action='store_true', help='original one-word classifier')
    parser.add_argument('--model', type=Path, default=ROOT/'trained.npz')
    args = parser.parse_args()
    start = perf_counter()
    samples, duration = read_audio(args.wav)
    from sequence import recognize_sequence
    model = load_model(args.model)
    print(predict(features(samples), model) if args.single else recognize_sequence(samples, model))
    print(f'RTF={(perf_counter()-start)/duration:.3f}')


