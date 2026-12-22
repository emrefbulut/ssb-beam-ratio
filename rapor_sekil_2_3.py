"""Rapordaki Sekil 2 (IIR) ve Sekil 3 (isin deseni), Ingilizce etiketli, tek sutun."""
import glob, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dsp_chain as dc, beam_pattern as bp
D = os.path.join(os.environ.get("PLUTO_DATA", "."), "")
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6})
b, a, sos, z, p = dc.design_iir()
fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.4))
t = np.linspace(0, 2*np.pi, 300); ax[0].plot(np.cos(t), np.sin(t), "k", lw=0.6)
ax[0].plot(p.real, p.imag, "C0x", ms=5, label="poles"); ax[0].plot(z.real, z.imag, "C1o", mfc="none", ms=5, label="zeros")
ax[0].set_aspect("equal"); ax[0].legend(fontsize=5.5, frameon=False, loc="center"); ax[0].set_xlabel("Re(z)"); ax[0].set_ylabel("Im(z)")
w, h = signal.sosfreqz(sos, 4096, fs=dc.FS)
ax[1].plot(w, 20*np.log10(np.abs(h)+1e-9), label="one pass"); ax[1].plot(w, 40*np.log10(np.abs(h)+1e-9), "--", label="forward-backward")
for x in (0.1, 0.5): ax[1].axvline(x, color="0.5", ls=":", lw=0.6)
ax[1].set_xlim(0, 1.5); ax[1].set_ylim(-60, 3); ax[1].set_xlabel("frequency (Hz)"); ax[1].set_ylabel("|H| (dB)"); ax[1].legend(fontsize=5.5, frameon=False)
plt.tight_layout(pad=0.4); plt.savefig(os.path.join(HERE, "fig_iir.pdf")); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.3))
th = np.degrees(np.arcsin(bp.u))
for q in range(8): ax[0].plot(th, 20*np.log10(bp.af(bp.ub[q])+1e-6), lw=0.7)
ax[0].set_ylim(-30, 1); ax[0].set_xlim(-90, 90); ax[0].set_xticks([-90, 0, 90]); ax[0].set_xlabel("angle (deg)"); ax[0].set_ylabel("|AF| (dB)")
P = []
for fn in sorted(glob.glob(D + "ratio_vf_20261218_23*_H.npz")):
    P.append(10*np.log10(np.mean(np.abs(np.load(fn)["H"])**2, (0, 2))))
P = np.array(P); assert len(P) == 9; P -= P.max(1, keepdims=True)
ax[1].errorbar(range(8), P.mean(0), yerr=P.std(0), fmt="o-", ms=2.5, lw=0.8, capsize=2); ax[1].set_xticks(range(8))
ax[1].set_xlabel("SSB slot"); ax[1].set_ylabel("relative power (dB)")
plt.tight_layout(pad=0.4); plt.savefig(os.path.join(HERE, "fig_beam.pdf")); plt.close()
