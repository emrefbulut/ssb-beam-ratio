# PBCH DMRS ile SSB indeksi (oneri: "SSB index from PBCH DMRS").
#
# 38.211 7.4.1.4.1: DMRS dizisi QPSK, Gold dizisinden; baslangic degeri
#   c_init = 2^11 (i+1)(floor(PCI/4)+1) + 2^6 (i+1) + (PCI mod 4)
# i: SSB indeksinin 3 dusuk biti (L_max = 8, n78 Case C). DMRS alt tasiyicilari
# k = 4m + (PCI mod 4); siralama: sembol 1 (k = 0..239), sembol 2 (kenarlar), sembol 3.
#
# Sinir: 3.84 MS/s ile SSB'nin sadece ortadaki 128 alt tasiyicisini (k = 56..183)
# goruyoruz. Sembol 2'deki DMRS tamamen bant disinda; sembol 1 ve 3'te 144 DMRS
# ogesinin 64'u bandin icinde. Kanal PSS uzerinden kestirilip uygulanir.
#
#   python pbch_dmrs.py capture_vf_....npy NID2 PCI
import sys
import numpy as np
from sss_detect import (FS, NFFT, CP, pss, tmpl, corr, peaks, fftconvolve)

K128 = np.arange(128) - 64          # FFT bin -> SSB alt tasiyici k = bin + 120
SYM = NFFT + CP


def gold(cinit, length):
    Nc = 1600
    n = length + Nc
    x1 = np.zeros(n + 31, np.uint8); x1[0] = 1
    x2 = np.zeros(n + 31, np.uint8)
    for b in range(31):
        x2[b] = (cinit >> b) & 1
    for i in range(n):
        x1[i + 31] = (x1[i + 3] + x1[i]) & 1
        x2[i + 31] = (x2[i + 3] + x2[i + 2] + x2[i + 1] + x2[i]) & 1
    return (x1[Nc:Nc + length] + x2[Nc:Nc + length]) & 1


def dmrs(pci, i_ssb):
    cinit = (2**11)*(i_ssb + 1)*(pci // 4 + 1) + (2**6)*(i_ssb + 1) + (pci % 4)
    c = gold(cinit, 288)
    return ((1 - 2.0*c[0::2]) + 1j*(1 - 2.0*c[1::2])) / np.sqrt(2)   # 144


def re_map(pci):
    """Bandimizdaki (sembol, bin indeksi, m) uclusu."""
    v = pci % 4
    out = []
    for m in range(60):                    # sembol 1
        k = 4*m + v
        b = k - 120 + 64
        if 0 <= b < 128:
            out.append((1, b, m))
    for m in range(60):                    # sembol 3, m = 84..143
        k = 4*m + v
        b = k - 120 + 64
        if 0 <= b < 128:
            out.append((3, b, 84 + m))
    return out


def fft128(y, p):
    return np.fft.fft(y[p:p + NFFT])[K128 % NFFT] / np.sqrt(NFFT)


def main(fn, nid2, pci):
    x = np.load(fn).astype(np.complex128)[:2**18]
    n = np.arange(len(x))
    tm = tmpl(pss(nid2))
    en = fftconvolve(np.abs(x)**2, np.ones(NFFT), mode="full")[NFFT - 1:] + 1e-12
    bc, bf = 0, 0
    for fo in np.arange(-120e3, 120e3 + 1, 1e3):
        c = np.abs(corr(x*np.exp(-2j*np.pi*fo*n/FS), tm))**2 / en
        if c.max() > bc:
            bc, bf = c.max(), fo
    y = x*np.exp(-2j*np.pi*bf*n/FS)
    c = np.abs(corr(y, tm))**2 / en
    pk = [p for p in peaks(c, max(0.25*c.max(), 0.12)) if 4 < p < len(y) - 4*SYM]
    mp = re_map(pci)
    R = np.array([dmrs(pci, i) for i in range(8)])
    print(f"{fn.split('/')[-1]}  NID2={nid2} PCI={pci}  bandda DMRS ogesi: {len(mp)}/144")
    print(" zaman(ms)  PSS  SSB_indeksi  metrik  1./2.   burst ici konum (ms)")
    rows = []
    for p in pk:
        Yp = fft128(y, p)
        Hp = np.zeros(128, complex)
        Hp[:127] = Yp[:127] / pss(nid2)    # bin -64..62 = PSS (k = 56..182)
        Hp[127] = Hp[126]                  # k = 183 PSS disinda: komsudan
        Y1, Y3 = fft128(y, p + SYM), fft128(y, p + 3*SYM)
        z = np.array([(Y1 if s == 1 else Y3)[b] * np.conj(Hp[b]) for s, b, m in mp])
        ms = [m for s, b, m in mp]
        met = np.array([abs(np.sum(z * np.conj(R[i, ms]))) for i in range(8)])
        met /= np.sqrt(np.sum(np.abs(z)**2) * len(z)) + 1e-12
        i1 = int(np.argmax(met)); s2 = np.sort(met)[-2]
        t_ms = 1e3*p/FS
        rows.append((t_ms, c[p], i1, met[i1], met[i1]/(s2 + 1e-12)))
        print(f"  {t_ms:8.3f}  {c[p]:.2f}      {i1}       {met[i1]:.3f}   {met[i1]/(s2+1e-12):4.2f}   "
              f"{t_ms % 20:6.3f}")
    # Case C beklenen SSB baslangic sembolleri: {2, 8} + 14 n, sembol 35.7 us
    print(" Case C, 30 kHz: SSB i'nin yarim cerceve icindeki baslangici ~ "
          "(i//2)*0.5 + (0.0714 if i%2==0 else 0.2857) ms")
    return rows


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
