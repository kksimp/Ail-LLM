"""mac0101: Ail-LLM against llama.cpp b13880 on the PROCESSOR of the M2, 8 model families, paired and alternating.

python3 mac0101.py --ail PATH/ail-llm --work DIR [--dirs DIR,DIR] [--rounds 5] [--threads 4] [--only granite-h-350m,...]

Book it quiet (macshare run --project ail-llm --quiet --cpu 4 --mem 2500 --minutes 45 -- ...). It looks for each model by name and
size in --dirs first and downloads only what is missing into DIR/models (checked by size), and llama.cpp's own macOS build
(18 MB) into DIR/llama. It deletes nothing: clean DIR with ~/mac-share/clean afterwards. Results: DIR/results.jsonl (starting it
again goes on where it stopped) and DIR/table.md. Downloads only with --fetch, so the timed run does no network work.
"""
import argparse, glob, json, os, re, statistics as st, subprocess, sys, tarfile, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument('--ail', required=True); ap.add_argument('--work', required=True); ap.add_argument('--dirs', default='')
ap.add_argument('--rounds', type=int, default=5); ap.add_argument('--threads', default='4'); ap.add_argument('--only', default='')
ap.add_argument('--fetch', action='store_true')
A = ap.parse_args(); W = os.path.abspath(A.work); os.makedirs(W + '/models', exist_ok=True)
LOG = W + '/results.jsonl'; HF = 'https://huggingface.co/'
MODELS = [
    ('gpt2', 'QuantFactory/gpt2-GGUF', 'gpt2.Q4_K_M.gguf', 112858624),
    ('granite-h-350m', 'ibm-granite/granite-4.0-h-350m-GGUF', 'granite-4.0-h-350m-Q4_K_M.gguf', 222662560),
    ('lfm2-350m', 'LiquidAI/LFM2-350M-GGUF', 'LFM2-350M-Q4_K_M.gguf', 229309376),
    ('falcon-h1-0.5b', 'tiiuae/Falcon-H1-0.5B-Instruct-GGUF', 'Falcon-H1-0.5B-Instruct-Q4_K_M.gguf', 314806560),
    ('llama-3.2-1b', 'bartowski/Llama-3.2-1B-Instruct-GGUF', 'Llama-3.2-1B-Instruct-Q4_K_M.gguf', 807694464),
    ('gemma-3-1b', 'ggml-org/gemma-3-1b-it-GGUF', 'gemma-3-1b-it-Q4_K_M.gguf', 806058240),
    ('qwen3.5-0.8b', 'ggml-org/Qwen3.5-0.8B-GGUF', 'Qwen3.5-0.8B-Q8_0.gguf', 833590240),
    ('rwkv7-1.5b', 'RemySkye/rwkv7-g1h-1.5b-GGUF', 'rwkv7-g1h-1.5b-20260710-ctx10240-Q4_K_M.gguf', 1089536064),
]
TEXT = ("The harbour town woke slowly that autumn. Fishing boats came in before dawn, their decks stacked with crates of "
        "mackerel and herring, and the gulls followed them past the breakwater in a loud white cloud. On the quay, the auction "
        "house opened its shutters at six, and buyers from the inland markets argued over prices while the ice machines hummed "
        "behind them. By eight the cafes were full of people reading the morning papers, which that week were mostly about the "
        "new railway line, the price of diesel and a dispute between the council and the ferry company over the timetable. ")


def find(name, size):
    for d in [W + '/models'] + [x for x in A.dirs.split(',') if x]:
        for f in glob.glob(os.path.expanduser(d) + '/**/' + glob.escape(name), recursive=True):
            if os.path.getsize(f) == size:
                return f


def get(url, to):
    with urllib.request.urlopen(url) as r, open(to + '.part', 'wb') as f:
        while b := r.read(1 << 22):
            f.write(b)
    os.rename(to + '.part', to)


def bench():
    return next(iter(glob.glob(W + '/llama/**/llama-bench', recursive=True)), None)


def fetch():
    if not bench():
        t = W + '/llama.tar.gz'
        get('https://github.com/ggml-org/llama.cpp/releases/download/b13880/llama-b13880-bin-macos-arm64.tar.gz', t)
        with tarfile.open(t) as z:
            z.extractall(W + '/llama', filter='data')
    for n, repo, f, size in MODELS:
        if (not A.only or n in A.only.split(',')) and not find(f, size):
            print('downloading', f, size // 1048576, 'MiB', flush=True)
            get(HF + repo + '/resolve/main/' + f, W + '/models/' + f)
            assert os.path.getsize(W + '/models/' + f) == size, f


def run(cmd, env={}):
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, env={**{k: v for k, v in os.environ.items() if not k.startswith('AIL_')}, **env})
    o = (p.stdout + p.stderr).decode(errors='replace')
    assert p.returncode == 0, o[-600:]
    return o


def ours(m, t):
    o = run([A.ail, m, '--prompt-file', W + '/prompt.txt', '-n', '65', '--act', '8', '--no-lookup', '--gpu-token', 'off'], {'AIL_THREADS': str(t), 'AIL_LLM_IGNORE_EOS': '1'})
    a = re.search(r'prompt (\d+) tok in \d+ ms \(([\d.]+)', o); g = re.search(r'generated \d+ tok in \d+ ms \(([\d.]+)', o)
    return int(a[1]), {'pp': float(a[2]), 'tg': float(g[1])}


def llama(m, t, n, k, fa):
    x = ['-p', str(n), '-n', '0'] if k == 'pp' else ['-p', '0', '-n', '64', '-d', str(n)]
    o = run([bench(), '-m', m, '-t', str(t), '-r', '1', '-o', 'jsonl', '-ngl', '0', '-dev', 'none', '-fa', fa] + x)
    return json.loads([l for l in o.split('\n') if l.startswith('{')][-1])['avg_ts']


def results():
    return [json.loads(l) for l in open(LOG)] if os.path.exists(LOG) else []


def put(r):
    with open(LOG, 'a') as f:
        f.write(json.dumps(r) + '\n')


def table():
    out = ['| model | threads | what | Ail-LLM | llama.cpp | ratio (min to max) | pairs |', '|---|---|---|---|---|---|---|']
    for n, *_ in MODELS:
        for t in A.threads.split(','):
            g = [r for r in results() if r['row'] == n and r['t'] == int(t) and 'round' in r]
            for k in ('pp', 'tg') if g else ():
                q = [r['ours'][k] / r['llama'][k] for r in g]
                out.append(f"| {n} | {t} | {'prompt' if k == 'pp' else 'writing'} ({g[0]['n']}) | {st.median(r['ours'][k] for r in g):.1f} | {st.median(r['llama'][k] for r in g):.1f} | {st.median(q):.3f} ({min(q):.2f} to {max(q):.2f}) | {len(g)} |")
    open(W + '/table.md', 'w').write('\n'.join(out) + '\n')


if A.fetch:
    fetch(); print('fetched'); sys.exit()
open(W + '/prompt.txt', 'w').write((TEXT * 5).strip() + '\n')
for n, repo, f, size in MODELS:
    if A.only and n not in A.only.split(','):
        continue
    m = find(f, size)
    if not m:
        print(n, 'has no file: run with --fetch first'); continue
    with open(m, 'rb', buffering=0) as h:
        while h.read(1 << 24): pass
    for t in map(int, A.threads.split(',')):
        cfg = [r for r in results() if r['row'] == n and r['t'] == t and 'fa' in r]
        if not cfg:
            c = ours(m, t)[0]
            v = {k: {fa: llama(m, t, c, k, fa) for fa in '01'} for k in ('pp', 'tg')}
            cfg = [{'row': n, 't': t, 'n': c, 'fa': {k: max(v[k], key=v[k].get) for k in v}, 'probe': v}]; put(cfg[0])
        c, fa = cfg[0]['n'], cfg[0]['fa']
        for i in range(len([r for r in results() if r['row'] == n and r['t'] == t and 'round' in r]), A.rounds):
            r = {'row': n, 't': t, 'n': c, 'round': i, 'time': time.time()}
            for w in ('ours', 'llama') if i % 2 == 0 else ('llama', 'ours'):
                r[w] = ours(m, t)[1] if w == 'ours' else {k: llama(m, t, c, k, fa[k]) for k in ('pp', 'tg')}
            put(r); table(); print(n, t, i, r['ours'], r['llama'], flush=True)
print(open(W + '/table.md').read())
