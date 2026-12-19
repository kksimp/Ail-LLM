import numpy as np, sys, wave
sec=float(sys.argv[1]); out=sys.argv[2]
sr=48000; n=int(sec*sr); t=np.arange(n)/sr
rng=np.random.default_rng(0)
x=np.zeros((2,n))
notes=[220,277.18,329.63,440,392,349.23,293.66,261.63]
for i in range(int(sec*2)):
    f=notes[i%len(notes)]; s=int(i*sr/2); e=min(n,s+sr//2)
    tt=t[s:e]-t[s]; env=np.exp(-3*tt)
    for h in range(1,6):
        x[0,s:e]+=0.15/h*env*np.sin(2*np.pi*f*h*tt)
        x[1,s:e]+=0.15/h*env*np.sin(2*np.pi*f*h*1.003*tt+0.3)
    if i%2==0:
        b=min(e,s+4000); x[:,s:b]+=0.3*rng.standard_normal((2,b-s))*np.exp(-np.arange(b-s)/600)
x=np.clip(x,-1,1)
pcm=(x.T*32767).astype('<i2')
w=wave.open(out,'wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes()); w.close()
