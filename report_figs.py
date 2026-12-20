import re, glob, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
import dsp_chain as dc
from known_freq import spectra, stat
import os
U=os.path.join(os.environ.get('PLUTO_DATA', '.'), '')   # veri klasoru, varsayilan bu klasor
plt.rcParams.update({"font.size":8,"font.family":"serif","axes.linewidth":0.6})
W1=3.4  # IEEE tek sutun genisligi (inc)

def cstd(ph):
    R=np.abs(np.mean(np.exp(1j*ph))); return np.sqrt(-2*np.log(max(R,1e-12)))

# Sekil 1: faz iptali (bos oda, Vodafone 18 Ara 23:44)
d=np.load(U+'ratio_vf_20261218_234403_H.npz'); H=d['H']
h=np.mean(H[:,7,61:68],1)       # tek isin (orta alt tasiyicilar)
r=dc.pair_ratio(H,6,7)
fig,ax=plt.subplots(1,2,figsize=(W1,1.7),subplot_kw=dict(projection='polar'))
ax[0].scatter(np.angle(h),np.abs(h)/np.abs(h).mean(),s=1,alpha=0.4); ax[0].set_title(f"single beam\n$\\sigma_c$={cstd(np.angle(h)):.2f} rad",fontsize=7)
ax[1].scatter(np.angle(r),np.abs(r),s=1,alpha=0.4,color='C1'); ax[1].set_title(f"cross-beam ratio (6,7)\n$\\sigma_c$={cstd(np.angle(r)):.2f} rad",fontsize=7)
for a in ax: a.set_yticklabels([]); a.set_xticklabels([]); a.set_rmax(2)
plt.tight_layout(); plt.savefig('r_fig_phase.pdf'); plt.close()

# Sekil 2: gece sebeke yuku (max genlik ve oran std)
rows=[]
for i in range(1,96):
    fn=U+f'gece_vf_{i}.txt'
    try: b=open(fn,'rb').read()
    except: continue
    t=b.decode('utf-16') if b[:2]==b'\xff\xfe' else b.decode('utf-8','replace')
    hm=re.search(r'ratio_vf_2026\d{4}_(\d\d)(\d\d)\d\d_H',t); mg=re.search(r'max genlik (\d+)',t)
    st=[float(m.group(1)) for m in re.finditer(r'^ \d/\d\s+[\d.]+\s+([\d.]+)\s+[\d.]+',t,re.M)][:7]
    if hm and mg and st:
        hh=int(hm.group(1))+int(hm.group(2))/60; hh=hh if hh>12 else hh+24
        rows.append((hh,int(mg.group(1)),np.median(st)))
R=np.array(rows)
fig,ax=plt.subplots(figsize=(W1,1.8)); ax2=ax.twinx()
ax.plot(R[:,0],R[:,1],'.',ms=3,color='C0'); ax2.plot(R[:,0],R[:,2],'.',ms=3,color='C3')
ax.set_xlabel('local time (h, 24 = midnight)'); ax.set_ylabel('peak |IQ| (ADC units)',color='C0'); ax2.set_ylabel('median ratio $\\sigma_c$ (rad)',color='C3')
plt.tight_layout(); plt.savefig('r_fig_night.pdf'); plt.close()
np.save('night_rows.npy',R)

# Sekil 3: bilinen frekans testi, 10 nefes/dk kaydi ve null
neg=sorted(glob.glob(U+'ratio_vf_20261218_23*_H.npz'))+sorted(glob.glob(U+'ratio_vf_20261219_00[0-2]*_H.npz'))
fig,ax=plt.subplots(figsize=(W1,1.9))
NS=[]
for fn in neg:
    f,S=spectra(fn,(0.1,0.5)); NS.append(S.mean(0))
NS=np.array(NS)
ax.fill_between(60*f,NS.min(0),NS.max(0),color='gray',alpha=0.3,label='empty/sleep (19 rec.), min-max')
f,S=spectra(U+'ratio_vf_20261219_090025_H.npz',(0.1,0.5))
ax.plot(60*f,S.mean(0),'C1',lw=1.2,label='metronome 10 br/min')
ax.axvline(10,color='k',ls=':',lw=0.7)
ax.set_xlim(6,32); ax.set_xlabel('breaths/min'); ax.set_ylabel('mean normalized PSD'); ax.legend(fontsize=6)
plt.tight_layout(); plt.savefig('r_fig_detect.pdf'); plt.close()
print('ok', len(R))
