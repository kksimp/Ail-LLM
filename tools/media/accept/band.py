# synthetic 4-part test song, stereo 44.1 kHz, float32 wav
import numpy as np, soundfile as sf, sys
sr=44100; dur=20.0; n=int(sr*dur)
rng=np.random.default_rng(1); t=np.arange(n)/sr
bpm=110; beat=60/bpm
out=np.zeros((n,2))
# drums
for k in range(int(dur/beat)+1):
    s=int(k*beat*sr)
    if s>=n: break
    L=min(n-s,int(0.25*sr)); tt=np.arange(L)/sr
    if k%2==0:
        kick=np.sin(2*np.pi*(50+80*np.exp(-tt*30))*tt)*np.exp(-tt*12)
        out[s:s+L]+=0.6*kick[:,None]
    else:
        sn=rng.standard_normal(L)*np.exp(-tt*25)*0.3+np.sin(2*np.pi*190*tt)*np.exp(-tt*20)*0.2
        out[s:s+L,0]+=sn; out[s:s+L,1]+=0.8*sn
    h=int((k+0.5)*beat*sr); Lh=min(n-h,int(0.05*sr))
    if Lh>0:
        hat=rng.standard_normal(Lh)*np.exp(-np.arange(Lh)/sr*80)*0.1
        out[h:h+Lh,0]+=0.7*hat; out[h:h+Lh,1]+=hat
# bass
notes=[41,41,44,39]
for i in range(int(dur/(4*beat))+1):
    s=int(i*4*beat*sr); L=min(n-s,int(4*beat*sr))
    if L<=0: break
    f=440*2**((notes[i%4]-69)/12); tt=np.arange(L)/sr
    b=np.sin(2*np.pi*f*tt)+0.3*np.sin(4*np.pi*f*tt); out[s:s+L]+=0.25*(b*np.minimum(1,tt*50))[:,None]
# chords (other)
ch=[[60,64,67],[60,63,68],[58,63,67],[58,62,65]]
for i in range(int(dur/(4*beat))+1):
    s=int(i*4*beat*sr); L=min(n-s,int(4*beat*sr))
    if L<=0: break
    tt=np.arange(L)/sr; c=sum(np.sign(np.sin(2*np.pi*440*2**((m-69)/12)*tt))*0.03 for m in ch[i%4])
    out[s:s+L,0]+=c*0.8; out[s:s+L,1]+=c*1.1
# "vocal": glottal pulse train through formants with vibrato
mel=[72,74,75,77,79,77,75,74]
f0=np.zeros(n)
for i in range(n):
    pass
seg=int(beat*sr)
for i in range(0,n,seg):
    f0[i:i+seg]=440*2**((mel[(i//seg)%8]-69)/12)
f0*=1+0.01*np.sin(2*np.pi*5.5*t)
ph=np.cumsum(f0/sr); saw=2*(ph%1)-1
from scipy.signal import lfilter
v=saw
for fc,bw in [(700,110),(1220,120),(2600,160)]:
    r=np.exp(-np.pi*bw/sr); th=2*np.pi*fc/sr
    v=lfilter([1-r],[1,-2*r*np.cos(th),r*r],v)
env=(np.sin(2*np.pi*t/(2*beat))>-0.3).astype(float)
v=v/np.max(np.abs(v))*0.25*env
out[:,0]+=v; out[:,1]+=v
out/=max(1,np.max(np.abs(out))/0.95)
sf.write(sys.argv[1], out.astype(np.float32), sr, subtype='FLOAT')
