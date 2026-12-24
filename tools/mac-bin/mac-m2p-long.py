#!/usr/bin/env python3
"""Mac job (lane quant-cpu): prompt reading on the M2's GPU, GGUF weights on the kernel the MLX weights already use.

  python3 mac-m2p.py find     no GPU work: prints which files it would use, or what is missing
  python3 mac-m2p.py          the job (book: 2 cores, 4500 MB, 15 minutes, --gpu --quiet)

Needs beside it: SHA256SUMS and the files it names. Finds by itself, or takes from the environment: GGUF (the 1.5B coder
Q4_K_M file), MLX (the same model's MLX 4-bit directory), LLAMA_BENCH (a build with Metal), PY (a python with mlx_lm).
Without LLAMA_BENCH or PY their rows are left out. One program for old and new: AIL_GPU_GEMM_KQ=0 is the old kernel,
AIL_GPU_PREFILL_LAST=1 runs the last layer to its end, as before.
Writes results/ beside itself and nothing else, installs nothing, deletes nothing. Stops with Discord open, and starts
no new part after LIMIT minutes (14). Knobs: ROUNDS=5. Works with Python 3.9 and no packages."""
import csv
import glob
import hashlib
import os
import platform
import re
import statistics
import subprocess
import sys
import time

H = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser('~')
ROUNDS, LIMIT = int(os.environ.get('ROUNDS', '5')), float(os.environ.get('LIMIT', '14'))
T0 = time.time()
STAMP = time.strftime('%Y%m%dT%H%MZ', time.gmtime())
OUT = os.path.join(H, 'results', 'result-mac-m2p-' + STAMP + '.md')
LLM = os.path.join(H, 'ail-llm')
LAST = {'AIL_GPU_PREFILL_LAST': '1'}
OFF = dict(LAST, AIL_GPU_GEMM_KQ='0')
PLAIN = dict(LAST, AIL_GPU_MX_GLU='0', AIL_GPU_MX_RES='0')


def put(s=''):
    print(s, flush=True)
    with open(OUT, 'a') as f:
        f.write(s + '\n')


def stop(s):
    put('STOP: ' + s)
    sys.exit(1)


def first(env, patterns, good):
    if os.environ.get(env):
        return os.environ[env]
    for p in patterns:
        for f in sorted(glob.glob(os.path.join(HOME, p), recursive=False)):
            if good(f):
                return f
    return ''


def works(cmd):
    try:
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None


def metal_bench(f):
    r = works([f, '--list-devices'])
    return bool(r) and r.returncode == 0 and re.search(rb'MTL|Metal', r.stdout) is not None


def has_mlx(f):
    r = works([f, '-c', 'import mlx_lm.benchmark'])
    return bool(r) and r.returncode == 0


def deep(name):
    return ['/'.join(['*'] * n + [name]) for n in range(0, 6)]


def mlx_dir(f):
    c = os.path.join(f, 'config.json')
    return os.path.exists(c) and bool(glob.glob(os.path.join(f, '*.safetensors'))) and '"bits": 4' in open(c).read()


def find():
    gguf = first('GGUF', deep('[Qq]wen2.5-[Cc]oder-1.5[Bb]*[Qq]4_[Kk]_[Mm].gguf'), lambda f: os.path.getsize(f) > 9 * 10 ** 8)
    mlx = first('MLX', deep('[Qq]wen2.5-[Cc]oder-1.5[Bb]*4bit*') + ['ail-train-work/llm-gate/m*', 'm'], mlx_dir)
    lb = first('LLAMA_BENCH', deep('bin/llama-bench')[1:] + ['../../opt/homebrew/bin/llama-bench'], metal_bench)
    py = first('PY', ['ail-train-work/venv/bin/python', 'ail-train-work/*/.venv*/bin/python', 'ail-train-work/.venv*/bin/python',
                      'Documents/Projects/music/engine/.venv*/bin/python'], has_mlx)
    return gguf, mlx, lb, py


def ok():
    if subprocess.run(['pgrep', '-x', 'Discord'], stdout=subprocess.DEVNULL).returncode == 0:
        stop('Discord is open')


def late(part):
    if (time.time() - T0) / 60 < LIMIT:
        return False
    put('- left out, over {:.0f} minutes: {}'.format(LIMIT, part))
    return True


def run(exe, args, env, seconds=240, may_fail=False):
    ok()
    e = {k: v for k, v in os.environ.items() if not k.startswith('AIL_')}
    e.update(env)
    try:
        p = subprocess.run([exe] + args, env=e, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=seconds)
    except subprocess.TimeoutExpired:
        put('- TIMEOUT after {} s: {} {}'.format(seconds, os.path.basename(exe), ' '.join(args)))
        return None
    if p.returncode != 0 and not may_fail:
        put('- FAILED, exit {}: {} {}\n```\n{}\n```'.format(p.returncode, os.path.basename(exe), env, (p.stdout + p.stderr)[-1500:]))
        return None
    return p.stdout, p.stdout + p.stderr


def ours(model, prompt, n, env):
    e = {'AIL_LLM_IGNORE_EOS': '1'}
    e.update(env)
    r = run(LLM, [model, '--prompt-file', os.path.join(H, prompt), '-n', str(n), '--temp', '0', '--no-lookup',
                  '--gpu-token', 'stdh', '--gpu-ctx', '8192'], e)
    if not r:
        return None
    if 'gpu-token stdh: not run' in r[1]:
        put('- the GPU was NOT used: ' + [x for x in r[1].splitlines() if 'not run' in x][0][:300])
        return None
    m = re.search(r'prompt (\d+) tok in \d+ ms \(([\d.]+) tok/s\)', r[1])
    if not m:
        put('- no prompt line:\n```\n{}\n```'.format(r[1][-800:]))
        return None
    ids = re.search(r'^ids (.*)$', r[1], re.M)
    return int(m.group(1)), float(m.group(2)), (ids.group(1) if ids else r[0]), r[1]


def llama(lb, gguf, tokens):
    r = run(lb, ['-m', gguf, '-ngl', '99', '-fa', '1', '-p', str(tokens), '-n', '0', '-r', '1', '-o', 'csv'], {})
    rows = list(csv.DictReader([x for x in r[0].splitlines() if ',' in x])) if r else []
    return float(rows[0]['avg_ts']) if rows else None


def mlx_lm(py, mlx, tokens):
    r = run(py, ['-m', 'mlx_lm.benchmark', '--model', mlx, '-p', str(tokens), '-g', '1', '-n', '1'], {'HF_HUB_OFFLINE': '1'})
    m = re.search(r'Trial 1:.*prompt_tps=([\d.]+)', r[1]) if r else None
    return float(m.group(1)) if m else None


def race(title, prompt, runs, other, rounds):
    """`runs`: name, model, environment. `other`: name, function of the token count. The first round is not counted."""
    if late(title):
        return
    names = [r[0] for r in runs] + ([other[0]] if other else [])
    got = {n: [] for n in names}
    tokens = 0
    for i in range(rounds + 1):
        for n in names[i % len(names):] + names[:i % len(names)]:
            if other and n == other[0]:
                v = other[1](tokens or 800)
            else:
                _, model, env = [r for r in runs if r[0] == n][0]
                r = ours(model, prompt, 1, env)
                v = r[1] if r else None
                tokens = r[0] if r else tokens
            if i and v:
                got[n].append(v)
        print('round {} load {:.2f}'.format(i, os.getloadavg()[0]), flush=True)
    put()
    put('### {}, {} tokens, {} rounds (prompt tok/s)'.format(title, tokens, rounds))
    put('| run | median | best | against the first | rounds |')
    put('|---|---:|---:|---:|---|')
    base = statistics.median(got[names[0]]) if got[names[0]] else 0
    for n in names:
        if got[n]:
            m = statistics.median(got[n])
            put('| {} | {:.0f} | {:.0f} | {} | {} |'.format(n, m, max(got[n]), '%.3f' % (m / base) if base else '-',
                                                            ' '.join('%.0f' % x for x in got[n])))
        else:
            put('| {} | no result | | | |'.format(n))


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for line in open(os.path.join(H, 'SHA256SUMS')):
        want, name = line.split()
        f = os.path.join(H, name)
        if not os.path.exists(f) or hashlib.sha256(open(f, 'rb').read()).hexdigest() != want:
            stop('missing or changed beside the script: ' + name)
    for b in ('ail-llm', 'kxbench', 'gemmk', 'token_kq', 'token'):
        os.chmod(os.path.join(H, b), 0o755)
    gguf, mlx, lb, py = find()
    put('# Prompts on the GPU, {}, {}'.format(platform.platform(), STAMP))
    put('GGUF {}; MLX {}; llama-bench {}; python {}'.format(gguf or 'NOT FOUND', mlx or 'NOT FOUND', lb or 'NOT FOUND', py or 'NOT FOUND'))
    if len(sys.argv) > 1 and sys.argv[1] == 'find':
        return
    if not gguf:
        stop('no Q4_K_M file: set GGUF=')
    put('Load at the start {:.2f}.'.format(os.getloadavg()[0]))
    put()
    put('## Whole prompts')
    runs = [('old kernel', gguf, OFF), ('new kernel alone', gguf, PLAIN), ('and epilogues', gguf, LAST), ('new, all', gguf, {})]
    other = ('llama.cpp', lambda n: llama(lb, gguf, n)) if lb else None
    runs = [runs[0], runs[3]]
    race('Q4_K_M', 'p800.txt', runs, other, 7)
    race('Q4_K_M', 'p3000.txt', runs, other, 4)
    put()
    put('Took {:.1f} minutes, load at the end {:.2f}.'.format((time.time() - T0) / 60, os.getloadavg()[0]))


main()
