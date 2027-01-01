"""falcon.py EXE FALCON.gguf QWEN15-Q4_K_M.gguf [LLAMA_BENCH] : writing speed of each run, settings in turn, 6 rounds.
Finds why Falcon-H1's writing on the M2 falls in two groups. Starts only EXE and LLAMA_BENCH, writes nothing."""
import os,re,subprocess,sys,json,statistics as st
exe,fal,qw=sys.argv[1:4]; lb=sys.argv[4] if len(sys.argv)>4 else None
P="Once upon a time there was a small town by the sea where the people"
S={'main thread as now':{'AIL_THREADS':'4','AIL_MAIN_QOS':'0'},'main thread raised':{'AIL_THREADS':'4','AIL_MAIN_QOS':'1'},
   'raised, step pool':{'AIL_THREADS':'4','AIL_MAIN_QOS':'1','AIL_POOL':'step'},'as now, no AIL_THREADS':{'AIL_MAIN_QOS':'0'}}
for m in (fal,qw):
    V={k:[] for k in S}; L=[]; T={k:set() for k in S}; ks=list(S)
    for r in range(6):
        for k in ks[r%4:]+ks[:r%4]:
            p=subprocess.run([exe,m,P,'-n','200','--act','8','--no-lookup','--gpu-token','off'],stdin=subprocess.DEVNULL,capture_output=True,env={**os.environ,'AIL_LLM_IGNORE_EOS':'1',**S[k]})
            o=p.stderr.decode(errors='replace')+p.stdout.decode(errors='replace'); g=re.search(r'generated \d+ tok in \d+ ms \(([\d.]+)',o)
            if p.returncode or not g: print('FAILED',k,p.returncode,o[-300:],flush=True); continue
            V[k].append(float(g[1])); T[k].add(p.stdout)
        if lb:
            o=subprocess.run([lb,'-m',m,'-t','4','-ngl','0','-p','0','-n','200','-r','1','-fa','1','-o','jsonl'],stdin=subprocess.DEVNULL,capture_output=True).stdout.decode()
            x=[json.loads(l) for l in o.split('\n') if l.startswith('{')]
            if x: L.append(x[0]['avg_ts'])
    print(os.path.basename(m))
    for k in S: print(f"  {k:24} median {st.median(V[k] or [0]):6.1f}  runs {' '.join('%.0f'%x for x in V[k])}",flush=True)
    if L: print(f"  {'llama.cpp':24} median {st.median(L):6.1f}  runs {' '.join('%.0f'%x for x in L)}",flush=True)
    print('  same text in every run:',len(set.union(*T.values()))==1,flush=True)
