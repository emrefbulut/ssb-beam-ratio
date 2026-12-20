# SSS eslesmis filtresi ile tam hucre kimligi (PCI = 3*NID1 + NID2).
#
# SSB yapisi (30 kHz, 3.84 MS/s, NFFT 128, normal CP = 9 ornek):
#   sembol 0: PSS   sembol 1: PBCH   sembol 2: SSS (+PBCH kenarlarda)   sembol 3: PBCH
# PSS korelasyon tepesi PSS'in yararli kisminin basini verir; SSS'in yararli kismi
# 2 sembol sonra: p + 2*(128+9) = p + 274.
# Kanal PSS uzerinden kestirilir (H = Y_pss / d_pss) ve SSS'e uygulanir; 336 NID1
# adayinin her biri icin  |sum_k Y_sss(k) H*(k) d_sss(k)|  hesaplanir.
#
#   python sss_detect.py capture_vf_20261218_232902.npy [vf]
import sys
import numpy as np
from scipy.signal import fftconvolve

FS, NFFT, CP = 3.84e6, 128, 9
KIDX = np.arange(127) - 64


def mseq(taps, init):
    x = list(init)
    for i in range(127 - 7):
        x.append(sum(x[i + t] for t in taps) % 2)
    return np.array(x)


X_PSS = mseq([4, 0], [0, 1, 1, 0, 1, 1, 1])
X0 = mseq([4, 0], [1, 0, 0, 0, 0, 0, 0])
X1 = mseq([1, 0], [1, 0, 0, 0, 0, 0, 0])
n127 = np.arange(127)


def pss(nid2):
    return 1 - 2*X_PSS[(n127 + 43*nid2) % 127]


def sss(nid1, nid2):
    m0 = 15*(nid1 // 112) + 5*nid2
    m1 = nid1 % 112
    return (1 - 2*X0[(n127 + m0) % 127]) * (1 - 2*X1[(n127 + m1) % 127])


def tmpl(seq):
    X = np.zeros(NFFT, complex)
    X[KIDX % NFFT] = seq
    t = np.fft.ifft(X)
    return t / np.linalg.norm(t)


def corr(x, t):
    return fftconvolve(x, np.conj(t)[::-1], mode="full")[NFFT - 1:]


def coarse(x):
    n = np.arange(len(x))
    en = fftconvolve(np.abs(x)**2, np.ones(NFFT), mode="full")[NFFT - 1:] + 1e-12
    best = (0, 0, 0)
    for nid2 in range(3):
        tm = tmpl(pss(nid2))
        for fo in np.arange(-120e3, 120e3 + 1, 2.5e3):
            c = np.abs(corr(x*np.exp(-2j*np.pi*fo*n/FS), tm))**2 / en
            if c.max() > best[0]:
                best = (c.max(), nid2, fo)
    return best


def peaks(c, thr, guard=200):
    idx = []
    order = np.argsort(c)[::-1]
    for i in order:
        if c[i] < thr:
            break
        if all(abs(i - j) > guard for j in idx):
            idx.append(i)
    return sorted(idx)


def fft_sym(y, p):
    return np.fft.fft(y[p:p + NFFT])[KIDX % NFFT] / np.sqrt(NFFT)


def main(fn, nid2_only=None):
    x = np.load(fn).astype(np.complex128)
    x = x[:2**18]
    n = np.arange(len(x))
    results = {}
    for nid2 in (range(3) if nid2_only is None else [nid2_only]):
        tm = tmpl(pss(nid2))
        # CFO bu NID2 icin
        en = fftconvolve(np.abs(x)**2, np.ones(NFFT), mode="full")[NFFT - 1:] + 1e-12
        bestc, bestfo = 0, 0
        for fo in np.arange(-120e3, 120e3 + 1, 1e3):
            c = np.abs(corr(x*np.exp(-2j*np.pi*fo*n/FS), tm))**2 / en
            if c.max() > bestc:
                bestc, bestfo = c.max(), fo
        y = x*np.exp(-2j*np.pi*bestfo*n/FS)
        c = np.abs(corr(y, tm))**2 / en
        pk = peaks(c, max(0.25*c.max(), 6*np.median(c), 0.12))
        pk = [p for p in pk if p + 274 + NFFT + 4 < len(y) and p > 4]
        votes = []
        for p in pk:
            Hp = fft_sym(y, p) / pss(nid2)
            best = None
            for dt in range(-2, 3):
                Ys = fft_sym(y, p + 2*(NFFT + CP) + dt)
                Z = Ys * np.conj(Hp)
                m = np.array([abs(np.sum(Z * sss(k, nid2))) for k in range(336)])
                m = m / (np.sqrt(np.sum(np.abs(Ys)**2) * np.sum(np.abs(Hp)**2)) + 1e-12)
                k1 = int(np.argmax(m)); s2 = np.sort(m)[-2]
                if best is None or m[k1] > best[1]:
                    best = (k1, m[k1], m[k1] / (s2 + 1e-12), dt)
            votes.append((p, *best, c[p]))
        results[nid2] = (bestfo, votes)
        print(f"\nNID2={nid2}  CFO~{bestfo/1e3:.1f} kHz  PSS tepeleri: {len(votes)}")
        print("  zaman(ms)  PSS_skor  NID1  SSS_metrik  1./2.  dt  ->  PCI")
        for p, k1, mv, ratio, dt, cp in votes:
            print(f"  {1e3*p/FS:8.3f}   {cp:6.3f}   {k1:4d}    {mv:6.3f}   {ratio:5.2f}  {dt:+d}  ->  {3*k1+nid2}")
        if votes:
            ks = [v[1] for v in votes if v[3] > 1.5]
            if ks:
                vals, cnt = np.unique(ks, return_counts=True)
                k = vals[np.argmax(cnt)]
                print(f"  Cogunluk (1./2. > 1.5 olanlar): NID1={k}, PCI={3*k+nid2}  "
                      f"({cnt.max()}/{len(votes)} tepe)")
            else:
                print("  Guvenilir SSS karari yok (1./2. orani dusuk)")
    return results


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
