"""pcgpu: Ail-LLM's whole-token GPU plans for recurrent, hybrid and Gemma 4 models against llama.cpp b13880 on the RTX 3070
of Eva's PC, CUDA and Vulkan, paired and alternating.

python pcgpu.py [--work E:\\AIL\\pcgpu] [--rows falcon,lfm3,...] [--rounds 3] [--gpus cuda,vulkan] [--fetch] [--no-wait]

Needs --work\\nv.exe (the build under test) and llama.cpp's builds under --llama (a llama-bench.exe in a folder with cuda and one in
a folder with vulkan in its path). --fetch first gets the model files that are missing from Hugging Face into --models\\pcgpu
(no lock, no card). Runs only while nobody is at the PC (locked, signed out, or 15 minutes without keyboard or mouse), shows
nothing, stops its own program when someone comes back, holds the lock folder for 45 minutes at most. Results go line by line
to results.jsonl: start it again and it goes on where it stopped. Stops only its own programs, deletes only its own lock."""
import argparse, ctypes, glob, hashlib, json, os, re, statistics as st, subprocess, sys, time, urllib.request

WIN = os.name == 'nt'
ap = argparse.ArgumentParser()
ap.add_argument('--work', default=r'E:\AIL\pcgpu')
ap.add_argument('--models', default=r'E:\AIL\models')
ap.add_argument('--llama', default=r'E:\AIL\nvlm\llama-new')
ap.add_argument('--lock', default=r'E:\AIL\pc-jobs\lock')
ap.add_argument('--rows', default='')
ap.add_argument('--gpus', default='cuda,vulkan')
ap.add_argument('--rounds', type=int, default=3)
ap.add_argument('--hold', type=int, default=45)
ap.add_argument('--fetch', action='store_true')
ap.add_argument('--no-wait', action='store_true')
A = ap.parse_args()
W = A.work
EXE = os.path.join(W, 'nv.exe' if WIN else 'nv')
LOG = os.path.join(W, 'results.jsonl')
HF = 'https://huggingface.co/'
# name, label, plan, file, repo
ROWS = [
    ('falcon', 'Falcon-H1 1.5B', 'hyb', 'Falcon-H1-1.5B-Instruct-Q4_K_M.gguf', 'tiiuae/Falcon-H1-1.5B-Instruct-GGUF'),
    ('lfm3', 'LFM3 1.7B', 'hyb', 'LFM3-1.7B-Q4_K_M.gguf', 'LiquidAI/LFM3-1.7B-GGUF'),
    ('granite', 'Granite 4.0 H 1B', 'hyb', 'granite-4.0-h-1b-Q4_K_M.gguf', 'ibm-granite/granite-4.0-h-1b-GGUF'),
    ('gemma4', 'Gemma 4 E2B', 'gem', 'gemma-4-E2B-it-Q4_K_M.gguf', 'unsloth/gemma-4-E2B-it-GGUF'),
    ('gemma3n', 'Gemma 3n E2B', 'gem', 'gemma-3n-E2B-it-Q4_K_M.gguf', 'unsloth/gemma-3n-E2B-it-GGUF'),
    ('rwkv7', 'RWKV 7 1.5B', 'hyb', 'rwkv7-1.5B-world.Q4_K_M.gguf', 'mradermacher/rwkv7-1.5B-world-GGUF'),
    ('mamba', 'Mamba 1.4B', 'hyb', 'mamba-1.4b-hf.Q4_K_M.gguf', 'mradermacher/mamba-1.4b-hf-GGUF'),
]
S = ("The lighthouse keeper wrote down the weather, the ships and the tide every evening. At night the wind turned north and "
     "a small boat came in with its lamp broken, so he walked down to the harbour and helped the two fishermen ashore. ")
PROMPTS = {'short': S + S, 'long': ''.join(f'Day {i}. {S}' for i in range(1, 17))}


def say(s):
    print(time.strftime('%H:%M:%S ') + s, flush=True)
    with open(os.path.join(W, 'log.txt'), 'a', encoding='utf-8') as f:
        f.write(time.strftime('%m-%d %H:%M:%S ') + s + '\n')


def idle_seconds():
    """Seconds since the last keyboard or mouse use in this program's own Windows session; 0 when Windows can't say."""
    class LII(ctypes.Structure):
        _fields_ = [('size', ctypes.c_uint32), ('tick', ctypes.c_uint32)]
    v = LII(8, 0)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(v)) or v.tick == 0:
        return 0
    return ((ctypes.windll.kernel32.GetTickCount() - v.tick) & 0xFFFFFFFF) / 1000


def someone_here(need=900):
    """True when a Windows session has a user, is not locked and was used in the last `need` seconds (another session's
    use can't be read, so an unlocked one counts as in use)."""
    if not WIN:
        return False
    w = ctypes.WinDLL('wtsapi32', use_last_error=True)

    class SI(ctypes.Structure):
        _fields_ = [('id', ctypes.c_uint32), ('name', ctypes.c_wchar_p), ('state', ctypes.c_int)]
    w.WTSEnumerateSessionsW.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.POINTER(SI)), ctypes.POINTER(ctypes.c_uint32)]
    w.WTSQuerySessionInformationW.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32)]
    w.WTSFreeMemory.argtypes = [ctypes.c_void_p]
    p, n = ctypes.POINTER(SI)(), ctypes.c_uint32()
    if not w.WTSEnumerateSessionsW(None, 0, 1, ctypes.byref(p), ctypes.byref(n)):
        return True
    me = ctypes.c_uint32(0xFFFFFFFF)
    ctypes.windll.kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(me))
    here = False
    for i in range(n.value):
        b, c = ctypes.c_void_p(), ctypes.c_uint32()
        if not w.WTSQuerySessionInformationW(None, p[i].id, 5, ctypes.byref(b), ctypes.byref(c)):
            continue
        user = ctypes.wstring_at(b.value) if b.value else ''
        w.WTSFreeMemory(b)
        if not user:
            continue
        b = ctypes.c_void_p()
        # WTSSessionInfoEx: level, (padding), session id, state, flags (0 locked, 1 unlocked, -1 unknown)
        if not w.WTSQuerySessionInformationW(None, p[i].id, 25, ctypes.byref(b), ctypes.byref(c)):
            here = True
            continue
        v = (ctypes.c_int32 * 5).from_address(b.value)
        state, flags = v[3], v[4]
        w.WTSFreeMemory(b)
        # A session that is disconnected (4) shows nothing on the screen.
        if state != 4 and flags != 0 and not (p[i].id == me.value and idle_seconds() >= need):
            here = True
    w.WTSFreeMemory(p)
    return here


def busy():
    """The share of all cores in use over ten seconds (0 to 1)."""
    if not WIN:
        return 0.0

    def t():
        v = [ctypes.c_uint64() for _ in range(3)]
        ctypes.windll.kernel32.GetSystemTimes(*[ctypes.byref(x) for x in v])
        return v[0].value, v[1].value + v[2].value
    a = t()
    time.sleep(10)
    b = t()
    return 1 - (b[0] - a[0]) / max(1, b[1] - a[1])


def other_jobs():
    """Another project's compiler or benchmark at work (AIL's jobs go first)."""
    if not WIN:
        return False
    o = subprocess.run(['tasklist', '/fo', 'csv', '/nh'], stdin=subprocess.DEVNULL, capture_output=True, creationflags=0x08000000).stdout.decode(errors='replace').lower()
    return bool(re.search(r'"(ail[^"]*|cargo|clang|cl|link|llama-[a-z]+|selftest[^"]*)\.exe"', o))


class Away(Exception):
    pass


def run(cmd, env):
    """The program's output; stops it (ours only) and raises Away when someone unlocks the PC."""
    e = {k: v for k, v in os.environ.items() if not k.startswith('AIL_')}
    e.update(env)
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=e, creationflags=0x08000000 if WIN else 0)
    while True:
        try:
            out, _ = p.communicate(timeout=3)
            break
        except subprocess.TimeoutExpired:
            if someone_here() and not A.no_wait:
                p.kill()
                p.communicate()
                raise Away()
    if p.returncode:
        raise RuntimeError(f'{cmd[0]} exit {p.returncode}: {out[-300:]!r}')
    return out.decode(errors='replace')


def results():
    return [json.loads(l) for l in open(LOG, encoding='utf-8')] if os.path.exists(LOG) else []


def put(r):
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(json.dumps(r) + '\n')


def take_lock():
    while True:
        if A.no_wait or not (someone_here() or other_jobs() or busy() > 0.08):
            try:
                os.makedirs(os.path.dirname(A.lock), exist_ok=True)
                os.mkdir(A.lock)
                with open(os.path.join(A.lock, 'who.txt'), 'w') as f:
                    f.write(f'thread: Speed up more models on Mac GPU\njob: pcgpu\nstart: {time.ctime()}\nexpected end: {time.ctime(time.time() + A.hold * 60)}\n')
                say('lock taken')
                return time.time()
            except FileExistsError:
                pass
        time.sleep(60)


def drop_lock():
    try:
        os.remove(os.path.join(A.lock, 'who.txt'))
        os.rmdir(A.lock)
        say('lock given back')
    except OSError as e:
        say(f'lock: {e}')


def find(name):
    hit = glob.glob(os.path.join(A.models, '**', name), recursive=True)
    return min(hit, key=len) if hit else None


def fetch(name, repo):
    d = os.path.join(A.models, 'pcgpu')
    os.makedirs(d, exist_ok=True)
    with urllib.request.urlopen(f'{HF}api/models/{repo}/tree/main') as r:
        want = next(x for x in json.load(r) if x['path'].lower() == name.lower())
    part, h = os.path.join(d, name + '.part'), hashlib.sha256()
    with urllib.request.urlopen(f"{HF}{repo}/resolve/main/{want['path']}") as r, open(part, 'wb') as f:
        while b := r.read(1 << 22):
            h.update(b)
            f.write(b)
    if h.hexdigest() != want['lfs']['oid']:
        raise SystemExit(f'STOP: {part} has another sha256 than {repo} names')
    os.replace(part, os.path.join(d, name))
    say(f'fetched {name}')


def ours(model, form, gpu, pn, n, env=None):
    exact = ['--act', 'exact'] if form == 'off' else []
    o = run([EXE, model, '--prompt-file', os.path.join(W, pn + '.txt'), '-n', str(n), '--temp', '0', '--no-lookup', '--gpu-token', form, '--gpu-ctx', '4096', *exact],
            {'AIL_GPU': gpu, 'AIL_LLM_IGNORE_EOS': '1', **(env or {})})
    with open(os.path.join(W, 'runs.txt'), 'a', encoding='utf-8') as f:
        f.write(f'## {os.path.basename(model)} {form} {gpu} {pn} {n} {env or ""}\n{o[-12000:]}\n')
    m = re.search(r'load (\d+) ms.*?prompt (\d+) tok in \d+ ms \(([\d.]+).*?generated \d+ tok in \d+ ms \(([\d.]+)(.*)', o)
    if not m:
        raise RuntimeError('no times: ' + o[-400:])
    if form != 'off' and 'f32 token' not in m[5]:
        raise RuntimeError('ran on the CPU: ' + ' / '.join(l for l in o.split('\n') if 'gpu' in l.lower())[:400])
    ids = re.search(r'^ids ([0-9 ]+)', o, re.M)
    return dict(load=int(m[1]), n=int(m[2]), pp=float(m[3]), tg=float(m[4]), ids=ids[1].split() if ids else [], packed='packed' in o)


def bench(gpu):
    hit = [p for p in glob.glob(os.path.join(A.llama, '**', 'llama-bench' + ('.exe' if WIN else '')), recursive=True) if gpu in os.path.relpath(p, A.llama).lower()]
    return min(hit, key=len) if hit else None


def llama(model, gpu, n, kind, fa):
    x = ['-p', str(n), '-n', '0', '-b', '2048', '-ub', '512'] if kind == 'pp' else ['-p', '0', '-n', '128', '-d', str(n)]
    o = run([bench(gpu), '-m', model, '-r', '1', '-o', 'jsonl', '-ngl', '99', '-fa', fa] + x, {})
    return json.loads([l for l in o.split('\n') if l.startswith('{')][-1])['avg_ts']


def table():
    rs, out = results(), ['| model | card through | prompt tokens | reading, ours | llama.cpp | share | writing, ours | llama.cpp | share | same text as the CPU | pairs |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|']
    for name, label, *_ in ROWS:
        for gpu in A.gpus.split(','):
            for pn in PROMPTS:
                g = [r for r in rs if (r['row'], r['gpu'], r.get('pn')) == (name, gpu, pn) and 'round' in r]
                c = [r for r in rs if (r['row'], r['gpu'], r.get('pn')) == (name, gpu, pn) and 'same' in r]
                if g:
                    m = lambda v, k: st.median(r[v][k] for r in g)
                    a, b, x, y = m('ours', 'pp'), m('llama', 'pp'), m('ours', 'tg'), m('llama', 'tg')
                    out.append(f"| {label} | {gpu} | {g[0]['n']} | {a:.0f} | {b:.0f} | {100 * a / b:.0f}% | {x:.1f} | {y:.1f} | {100 * x / y:.0f}% | {c[0]['same'] if c else 'not checked'} | {len(g)} |")
            for r in [r for r in rs if r['row'] == name and r['gpu'] == gpu and 'error' in r]:
                out.append(f"\n{label}, {gpu}: {r['error'][:300]}\n")
    out.append('\nOlder products (AIL_LLM_NV=0), one run each:\n')
    for r in [r for r in rs if 'old' in r]:
        out.append(f"- {r['row']} {r['gpu']} {r['pn']}: reading {r['old']['pp']:.0f}, writing {r['old']['tg']:.1f}")
    with open(os.path.join(W, 'table.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')


def step(name, form, model, gpu, pn, rs):
    """One more piece of a row: first the check against the CPU, the stage times and the older products, then the rounds.
    False when it is finished."""
    mine = [r for r in rs if (r['row'], r['gpu'], r.get('pn')) == (name, gpu, pn)]
    key = {'row': name, 'gpu': gpu, 'pn': pn, 'time': time.time()}
    if not [r for r in mine if 'same' in r]:
        c, g = ours(model, 'off', gpu, pn, 32, {'AIL_LLM_NV': '0'}), ours(model, form, gpu, pn, 32)
        k = next((i for i in range(min(len(c['ids']), len(g['ids']))) if c['ids'][i] != g['ids'][i]), None)
        same = 'yes, 32 tokens' if k is None and len(c['ids']) == len(g['ids']) == 32 else f'parts after {k}'
        put({**key, 'same': same, 'packed': g['packed'], 'load': g['load'], 'n': g['n']})
        say(f"{name} {gpu} {pn}: same {same}, packed {g['packed']}, load {g['load']} ms")
    elif not [r for r in mine if 'old' in r]:
        ours(model, form, gpu, pn, 32, {'AIL_LLM_HYB_PROF': '1', 'AIL_LLM_GEM_PROF': '1'})  # stage times: see runs.txt
        put({**key, 'old': ours(model, form, gpu, pn, 128, {'AIL_LLM_NV': '0'})})
    elif not [r for r in mine if 'fa' in r]:
        n = [r for r in mine if 'same' in r][0]['n']
        v = {k: {} for k in ('pp', 'tg')}
        for k in v:
            for fa in '01':
                v[k][fa] = llama(model, gpu, n, k, fa)
        put({**key, 'fa': {k: max(v[k], key=v[k].get) for k in v}, 'probe': v})
    else:
        done = len([r for r in mine if 'round' in r])
        if done >= A.rounds:
            return False
        n, fa = [r for r in mine if 'same' in r][0]['n'], [r for r in mine if 'fa' in r][0]['fa']
        r = {**key, 'round': done, 'n': n}
        for v in ('ours', 'llama') if done % 2 == 0 else ('llama', 'ours'):
            r[v] = ours(model, form, gpu, pn, 128) if v == 'ours' else {k: llama(model, gpu, n, k, fa[k]) for k in ('pp', 'tg')}
        r['ours'].pop('ids')
        put(r)
        say(f"{name} {gpu} {pn} round {done}: reading {r['ours']['pp']:.0f} / {r['llama']['pp']:.0f}, writing {r['ours']['tg']:.1f} / {r['llama']['tg']:.1f}")
    table()
    return True


def main():
    os.makedirs(W, exist_ok=True)
    rows = [r for r in ROWS if not A.rows or r[0] in A.rows.split(',')]
    for pn, t in PROMPTS.items():
        with open(os.path.join(W, pn + '.txt'), 'w', encoding='utf-8', newline='\n') as f:
            f.write(t)
    if A.fetch:
        for *_, file, repo in rows:
            if not find(file):
                fetch(file, repo)
        return
    for gpu in A.gpus.split(','):
        if not bench(gpu):
            raise SystemExit(f'no llama-bench for {gpu} under {A.llama}')
    held, warm = 0, None
    try:
        for name, _, form, file, _ in rows:
            model = find(file)
            if not model:
                say(f'{name}: no file {file}')
                continue
            for gpu in A.gpus.split(','):
                more, pn = True, 'short'
                while True:
                    if [r for r in results() if (r['row'], r['gpu'], r.get('pn')) == (name, gpu, pn) and 'error' in r]:
                        more = False
                    if not more:
                        if pn == 'long':
                            break
                        more, pn = True, 'long'
                        continue
                    if held and time.time() - held > A.hold * 60 - 300:
                        drop_lock()
                        held = 0
                        time.sleep(90)
                    if not held:
                        held = take_lock()
                    try:
                        if not A.no_wait and (someone_here() or other_jobs()):
                            raise Away()
                        if warm != model:
                            with open(model, 'rb', buffering=0) as f:  # into memory: E: is a hard disk
                                while f.read(1 << 24):
                                    pass
                            warm = model
                        more = step(name, form, model, gpu, pn, results())
                    except Away:
                        say('someone is at the PC or another job started: stopped, waiting')
                        drop_lock()
                        held = 0
                        time.sleep(300)
                    except (RuntimeError, TypeError, IndexError) as e:
                        put({'row': name, 'gpu': gpu, 'pn': pn, 'error': str(e)})
                        say(f'{name} {gpu} {pn}: {e}')
                        table()
    finally:
        if held:
            drop_lock()
    say('done: ' + os.path.join(W, 'table.md'))


main()
