# Faz iptali ozeti: tek isin fazi vs isin orani fazi (dairesel std), en guclu 4 isin.
import sys, numpy as np
from dsp_chain import pair_ratio, NBEAM

def cstd(ph):
    R = np.abs(np.mean(np.exp(1j*ph))); return np.sqrt(-2*np.log(max(R, 1e-12)))

print("dosya                              NID2  burst  tek_isin_std  oran_std(min/medyan/maks)  kazanc")
rows=[]
for fn in sys.argv[1:]:
    d=np.load(fn); H=d["H"]
    pw=np.mean(np.abs(H)**2,axis=(0,2)); dif=np.mean(np.abs(np.diff(H,axis=2))**2,axis=(0,2))/2
    top=np.argsort(10*np.log10(pw/dif))[::-1][:NBEAM]
    h=np.mean(H[:,top[0],61:68],axis=1)
    s1=cstd(np.angle(h))
    rs=[cstd(np.angle(pair_ratio(H,a,b))) for i,a in enumerate(top) for b in top[i+1:]]
    rows.append((s1,np.median(rs)))
    print(f"{fn.split('/')[-1][:34]:34s} {int(d['nid2']):3d}  {len(H):5d}   {s1:6.2f}        {min(rs):.2f} / {np.median(rs):.2f} / {max(rs):.2f}        x{s1/np.median(rs):.1f}")
r=np.array(rows); print(f"ORTALAMA: tek isin {r[:,0].mean():.2f} rad, oran medyani {r[:,1].mean():.2f} rad, kazanc x{(r[:,0]/r[:,1]).mean():.1f}")
