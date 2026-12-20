# 5G NR SSB arama (PSS korelasyonu ile isin sayma)
# Kullanim ornekleri:
#   python pss_scan.py tt            (Turk Telekom, 3489.6 MHz)
#   python pss_scan.py vf            (Vodafone,    3619.2 MHz)
#   python pss_scan.py tc            (Turkcell,    3764.64 MHz)
#   python pss_scan.py tt --gain 70
#   python pss_scan.py vf --uri usb:2.1.5
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve, find_peaks
import adi

OPS = {"tt": 3489.6e6, "vf": 3619.2e6, "tc": 3764.64e6}
ap = argparse.ArgumentParser()
ap.add_argument("op", choices=OPS.keys(), help="tt, vf veya tc")
ap.add_argument("--gain", type=int, default=65, help="manuel kazanc, dB (0-71)")
ap.add_argument("--uri", default="ip:192.168.2.1", help="Pluto adresi")
args = ap.parse_args()

FC = OPS[args.op]    # SSB merkez frekansi
FS = 3.84e6          # ornekleme hizi
GAIN = args.gain     # Kirpilma uyarisi gelirse dusur, sinyal zayifsa artir
NFFT = 128           # 30 kHz SCS icin 3.84 MS/s'de FFT boyu
N = 2**18            # yaklasik 68 ms, en az 3 SSB burst'u
print(f"Operator: {args.op}, frekans {FC/1e6:.2f} MHz, kazanc {GAIN} dB")

# ---------- 1) Kayit ----------
sdr = adi.Pluto(args.uri)
sdr.sample_rate = int(FS)
sdr.rx_rf_bandwidth = int(FS)
sdr.rx_lo = int(FC)
sdr.gain_control_mode_chan0 = "manual"
sdr.rx_hardwaregain_chan0 = GAIN
sdr.rx_buffer_size = N
for _ in range(3):           # ilk tamponlari at, ayarlar otursun
    sdr.rx()
time.sleep(0.1)
x = sdr.rx().astype(np.complex64)
np.save(f"capture_{args.op}_{time.strftime('%Y%m%d_%H%M%S')}.npy", x)

peak = np.max(np.abs(x))
print(f"Max genlik: {peak:.0f}  (2000 civari ise kirpilma var, GAIN'i dusur)")
print(f"Ortalama guc: {10*np.log10(np.mean(np.abs(x)**2)):.1f} dB")

# ---------- 2) PSS sablonu (38.211, 7.4.2.2.1) ----------
def pss_freq(nid2):
    xs = [0, 1, 1, 0, 1, 1, 1]
    for i in range(127 - 7):
        xs.append((xs[i + 4] + xs[i]) % 2)
    xs = np.array(xs)
    m = (np.arange(127) + 43 * nid2) % 127
    return 1 - 2 * xs[m]

def pss_time(nid2):
    # PSS, SSB'nin 56..182 alt tasiyicilarinda; SSB merkezi 120. alt tasiyici.
    # Merkeze gore -64..+62 kutulari.
    X = np.zeros(NFFT, complex)
    k = np.arange(127) - 64
    X[k % NFFT] = pss_freq(nid2)
    t = np.fft.ifft(X)
    return t / np.linalg.norm(t)

# ---------- 3) CFO ve NID2 aramasi ----------
n = np.arange(len(x))
energy = fftconvolve(np.abs(x)**2, np.ones(NFFT), mode="full")[NFFT-1:] + 1e-12
best = (0, None, None, None)
for nid2 in range(3):
    tmpl = np.conj(pss_time(nid2))[::-1]
    for fo in np.arange(-120e3, 120e3 + 1, 5e3):
        y = x * np.exp(-2j * np.pi * fo * n / FS)
        c = np.abs(fftconvolve(y, tmpl, mode="full")[NFFT-1:])**2 / energy
        if c.max() > best[0]:
            best = (c.max(), nid2, fo, c)
score, nid2, fo, c = best
print(f"En iyi: NID2={nid2} (beklenen: PCI mod 3), CFO~{fo/1e3:.0f} kHz, tepe skoru {score:.2f}")

# ---------- 4) Tepeleri say ----------
pk, _ = find_peaks(c, height=0.3 * score, distance=400)
t_ms = pk / FS * 1e3
print(f"\n{len(pk)} PSS tepesi bulundu. Zamanlar (ms):")
print(np.round(t_ms, 3))
if len(pk) > 1:
    print("Ardisik farklar (ms):", np.round(np.diff(t_ms), 3))
print("\nYorum: Bir burst icindeki tepeler 0.21-0.29 ms arali gelir, burst'ler 20 ms arali.")
print("Bir burst'te kac tepe varsa hucre o kadar SSB isini gonderiyor (zayif isinlar esigin altinda kalabilir).")

plt.figure(figsize=(11, 4))
plt.plot(np.arange(len(c)) / FS * 1e3, c)
plt.plot(t_ms, c[pk], "rx")
plt.xlabel("Zaman (ms)")
plt.ylabel("Normalize PSS korelasyonu")
plt.title(f"PSS NID2={nid2}, CFO~{fo/1e3:.0f} kHz")
plt.grid(True)
plt.tight_layout()
plt.show()
