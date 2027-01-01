"""pc0101: Ail-LLM against llama.cpp b13880 on the processor of Eva's PC, paired and alternating.

python pc0101.py [--work E:\\AIL\\pc0101] [--rows granite,gpt2,...] [--rounds 5] [--threads 12,6] [--no-wait]

Everything stays under --work on E:. Needs there: new.exe (the build under test), rel.exe (release 0.1.0), llama\\llama-bench.exe
(win-cpu-x64 of b13880). Runs only while nobody is at the PC (Kaleb, 2027-01-01: locked or signed out, or unlocked with no
keyboard or mouse use for 15 minutes; stops when someone comes back; shows nothing on the screen), under the lock folder
E:\\AIL\\pc-jobs\\lock, at most 45 minutes a hold. Results go line by line to results.jsonl: start it again and it goes on where
it stopped. Starts nothing but these programs, stops only its own, deletes only the lock it made.
"""
import argparse, ctypes, glob, json, os, re, statistics as st, subprocess, sys, time

WIN = os.name == 'nt'
ap = argparse.ArgumentParser()
ap.add_argument('--work', default=r'E:\AIL\pc0101')
ap.add_argument('--models', default=r'E:\AIL\models')
ap.add_argument('--lock', default=r'E:\AIL\pc-jobs\lock')
ap.add_argument('--rows', default='')
ap.add_argument('--rounds', type=int, default=5)
ap.add_argument('--threads', default='12,6')
ap.add_argument('--hold', type=int, default=45)
ap.add_argument('--no-wait', action='store_true')
A = ap.parse_args()
W = A.work
EXT = '.exe' if WIN else ''
OURS = {n: os.path.join(W, n + EXT) for n in ('rel', 'new')}
LB = os.path.join(W, 'llama', 'llama-bench' + EXT)
LOG = os.path.join(W, 'results.jsonl')

# name, pattern of the file's name (the shortest match), what to time
ROWS = [
    ('granite-h-350m', r'granite-4\.0-h-350m.*q4_k_m', 'pp tg'),
    ('gpt2', r'gpt-?2.*q4_k_m', 'pp tg'),
    ('bloom-560m', r'bloom-560m', 'pp tg'),
    ('qwen-1.5b', r'qwen2\.5.*1\.5b.*q4_k_m|^q-q4_k_m', 'pp tg'),
    ('q4_1', r'^q-q4_1\b', 'pp tg'),
    ('q5_1', r'^q-q5_1\b', 'pp tg'),
    ('q4_0', r'^q-q4_0\b', 'pp tg'),
    ('q5_0', r'^q-q5_0\b', 'pp tg'),
    ('q8_0', r'^q-q8_0\b', 'pp tg'),
    ('iq4_xs', r'^q-iq4_xs\b', 'pp tg'),
    ('iq4_nl', r'^q-iq4_nl\b', 'pp tg'),
    ('iq2_xxs', r'^q-iq2_xxs\b', 'pp tg'),
    ('iq2_m', r'^q-iq2_m\b', 'pp tg'),
    ('f16', r'^q-f16\b', 'pp tg'),
    ('llama-3.2-1b', r'llama-3\.2-1b.*q4_k_m', 'pp tg'),
    ('gemma-2-2b', r'gemma-2-2b.*q4_k_m', 'pp tg'),
    ('gemma-4-e2b', r'gemma-4-e2b.*q4_k_m', 'pp tg'),
    ('olmoe', r'olmoe.*q4_k_m', 'pp tg'),
    ('deepseek-2-lite', r'deepseek-v2-lite.*q4_k_m', 'pp tg'),
]
TEXT = ("The harbour town woke slowly that autumn. Fishing boats came in before dawn, their decks stacked with crates of "
        "mackerel and herring, and the gulls followed them past the breakwater in a loud white cloud. On the quay, the auction "
        "house opened its shutters at six, and buyers from the inland markets argued over prices while the ice machines hummed "
        "behind them. By eight the cafes were full of people reading the morning papers, which that week were mostly about the "
        "new railway line, the price of diesel and a dispute between the council and the ferry company over the timetable. ")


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


def ours(exe, model, t, pf):
    o = run([exe, model, '--prompt-file', pf, '-n', '65', '--act', '8', '--no-lookup', '--gpu-token', 'off'], {'AIL_THREADS': str(t), 'AIL_LLM_IGNORE_EOS': '1'})
    a = re.search(r'prompt (\d+) tok in \d+ ms \(([\d.]+)', o)
    g = re.search(r'generated \d+ tok in \d+ ms \(([\d.]+)', o)
    return int(a[1]), float(a[2]), float(g[1])


def llama(model, t, n, kind, fa):
    x = ['-p', str(n), '-n', '0'] if kind == 'pp' else ['-p', '0', '-n', '64', '-d', str(n)]
    o = run([LB, '-m', model, '-t', str(t), '-r', '1', '-o', 'jsonl', '-ngl', '0', '-fa', fa] + x, {})
    return json.loads([l for l in o.split('\n') if l.startswith('{')][-1])['avg_ts']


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
                    f.write(f'thread: Beat llama.cpp on processors\njob: pc0101\nstart: {time.ctime()}\nexpected end: {time.ctime(time.time() + A.hold * 60)}\n')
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


def table():
    rs, out = results(), ['| model | threads | what | new | 0.1.0 | llama.cpp | new / llama (min to max) | 0.1.0 / llama | pairs |', '|---|---|---|---|---|---|---|---|---|']
    for name, _, _ in ROWS:
        for t in A.threads.split(','):
            g = [r for r in rs if r['row'] == name and r['t'] == int(t) and 'round' in r]
            for k in ('pp', 'tg'):
                if not g:
                    continue
                m = lambda v: st.median(r[v][k] for r in g)
                q = [r['new'][k] / r['llama'][k] for r in g]
                q0 = [r['rel'][k] / r['llama'][k] for r in g]
                out.append(f"| {name} | {t} | {'prompt' if k == 'pp' else 'writing'} ({g[0]['n']}) | {m('new'):.1f} | {m('rel'):.1f} | {m('llama'):.1f} | {st.median(q):.3f} ({min(q):.2f} to {max(q):.2f}) | {st.median(q0):.3f} | {len(g)} |")
    with open(os.path.join(W, 'table.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')


def main():
    pf = os.path.join(W, 'prompt.txt')
    with open(pf, 'w', encoding='utf-8', newline='\n') as f:
        f.write((TEXT * 5).strip() + '\n')
    files = glob.glob(os.path.join(A.models, '**', '*.gguf'), recursive=True)
    jobs = []
    for name, pat, _ in ROWS:
        if A.rows and name not in A.rows.split(','):
            continue
        hit = sorted((f for f in files if re.search(pat, os.path.basename(f), re.I)), key=len)
        if not hit:
            say(f'{name}: no file')
            continue
        for t in A.threads.split(','):
            jobs.append((name, hit[0], int(t)))
    say(f'{len(jobs)} rows; files: ' + ', '.join(sorted({os.path.basename(j[1]) for j in jobs})))
    held = 0
    try:
        for name, model, t in jobs:
            while True:
                rs = [r for r in results() if r['row'] == name and r['t'] == t]
                done = len([r for r in rs if 'round' in r])
                if done >= A.rounds or [r for r in rs if 'error' in r]:
                    break
                if held and time.time() - held > A.hold * 60 - 300:
                    drop_lock()
                    held = 0
                    time.sleep(90)
                if not held:
                    held = take_lock()
                try:
                    if not A.no_wait and (someone_here() or other_jobs()):
                        raise Away()
                    with open(model, 'rb', buffering=0) as f:  # into memory: E: is a hard disk
                        while f.read(1 << 24):
                            pass
                    cfg = [r for r in rs if 'fa' in r]
                    if not cfg:
                        n = ours(OURS['new'], model, t, pf)[0]
                        v = {k: {fa: llama(model, t, n, k, fa) for fa in '01'} for k in ('pp', 'tg')}
                        cfg = [{'row': name, 't': t, 'n': n, 'fa': {k: max(v[k], key=v[k].get) for k in v}, 'probe': v}]
                        put(cfg[0])
                    n, fa = cfg[0]['n'], cfg[0]['fa']
                    r = {'row': name, 't': t, 'n': n, 'round': done, 'time': time.time()}
                    order = ['rel', 'new', 'llama']
                    order = order[done % 3:] + order[:done % 3]
                    for v in order if done % 2 == 0 else order[::-1]:
                        if v == 'llama':
                            r[v] = {k: llama(model, t, n, k, fa[k]) for k in ('pp', 'tg')}
                        else:
                            x = ours(OURS[v], model, t, pf)
                            r[v] = {'pp': x[1], 'tg': x[2]}
                    put(r)
                    table()
                    say(f"{name} t{t} round {done}: new/llama pp {r['new']['pp'] / r['llama']['pp']:.3f} tg {r['new']['tg'] / r['llama']['tg']:.3f}")
                except Away:
                    say('someone is at the PC or another job started: stopped, waiting')
                    drop_lock()
                    held = 0
                    time.sleep(300)
                except (RuntimeError, TypeError, IndexError) as e:
                    put({'row': name, 't': t, 'error': str(e)})
                    say(f'{name} t{t}: {e}')
    finally:
        if held:
            drop_lock()
    say('done: ' + os.path.join(W, 'table.md'))


main()
