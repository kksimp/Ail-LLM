#!/usr/bin/env python3
"""Table of tools/gate/run.sh: the gate's repairs against re-prompt turns.

A step is one one-token pass over the weights. The gate's extra work is what it
did beyond one step for each token of its final output, in steps (a lane pass
of k forced tokens and a head alone are converted with the costs measured by
`ail-llm blocks`, see LANE and HEAD) and in milliseconds (its time less the
plain step time of the same session for each output token)."""
import glob
import os
import re
import sys

LANE = {1: 1.0, 2: 1.7, 3: 2.1, 4: 2.5, 5: 2.8}  # steps a pass of k tokens costs
HEAD = 0.13  # steps a head alone costs


def nums(line):
    return {k: int(v) for k, v in re.findall(r"(\w+) (\d+)", line)}


def read(path):
    r = {"rounds": [], "log": []}
    lines = open(path).read().split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith("mode "):
            m = re.search(r"prompt (\d+) tok in (\d+) ms \| generated (\d+) tok in (\d+) ms", ln)
            r.update(prompt=int(m[1]), pre_ms=int(m[2]), toks=int(m[3]), ms=int(m[4]))
        elif ln.startswith("verify: "):
            r["verify"] = ln.endswith(": equal")
        elif ln.startswith("ids "):
            r["ids"] = ln
        elif ln.startswith("work: "):
            r.update(nums(ln))
        elif ln.startswith("checks: "):
            m = re.search(r"checks: (\d+) in (\d+) ms, (\d+)", ln)
            r.update(checks=int(m[1]), check_ms=int(m[2]), unchecked=int(m[3]))
        elif ln.startswith("lines: "):
            r.update(nums(ln))
        elif ln.startswith("round "):
            m = re.search(
                r"fed (\d+) tok in (\d+) ms \| generated (\d+) tok in (\d+) ms \| passes (\d+) \| drafts (\d+) of (\d+) \| final_errors (\d+)",
                ln,
            )
            r["rounds"].append(dict(zip(["fed", "fed_ms", "toks", "ms", "passes", "acc", "drafted", "errors"], map(int, m.groups()))))
        elif ln.startswith(("splice", "ban ", "stands", "final")):
            r["log"].append(ln)
        elif ln == "text:":
            r["text"] = "\n".join(lines[i + 1 :])
            break
    return r


def main():
    d = sys.argv[1]
    rows = []
    tot = dict(tasks=0, bad=0, g_clean=0, r1_clean=0, r2_clean=0, p_clean=0, g_extra=0.0, g_extra_ms=0.0, repairs=0, bad_lines=0, r_ms=0, r_rounds=0, r_steps=0.0, checks=0, check_ms=0, toks=0, stood=0, quiet=0, quiet_same=0, verified=0, verify_ok=0)
    print("| task | plain errors | gate: bad lines, splices, bans, stood | gate errors left | gate extra steps | gate extra ms | re-prompt turns | re-prompt ms | re-prompt errors left |")
    print("|---|---|---|---|---|---|---|---|---|")
    for gp in sorted(glob.glob(os.path.join(d, "*.gate.txt"))):
        name = os.path.basename(gp)[: -len(".gate.txt")]
        g = read(gp)
        p = read(os.path.join(d, name + ".reprompt.txt"))
        step_ms = p["ms"] / max(1, p["steps"])
        # Lane passes: sizes are not logged one by one; a pass holds lane_tokens / lane_passes on average.
        lane = 0.0
        if g["lane_passes"]:
            avg = g["lane_tokens"] / g["lane_passes"]
            lo = int(avg)
            hi = min(5, lo + 1)
            cost = LANE[lo] + (LANE[hi] - LANE[lo]) * (avg - lo)
            lane = cost * g["lane_passes"]
        work = g["steps"] + lane + HEAD * g["heads"]
        extra = work - (g["toks"] - 1)  # the last token is not fed
        extra_ms = g["ms"] - step_ms * (g["toks"] - 1)
        rounds = p["rounds"]
        r_ms = sum(r["fed_ms"] + r["ms"] for r in rounds)
        left = rounds[-1]["errors"] if rounds else p["final_errors"]
        tot["tasks"] += 1
        if "verify" in g:
            tot["verified"] += 1
            tot["verify_ok"] += g["verify"]
        if g["bad"] == 0:
            tot["quiet"] += 1
            tot["quiet_same"] += g.get("ids") == p.get("ids")
        tot["checks"] += g["checks"]
        tot["check_ms"] += g["check_ms"]
        tot["toks"] += g["toks"]
        tot["p_clean"] += p["final_errors"] == 0
        tot["g_clean"] += g["final_errors"] == 0
        tot["r1_clean"] += p["final_errors"] == 0 or rounds[0]["errors"] == 0
        tot["r2_clean"] += left == 0
        if g["bad"]:
            tot["bad"] += 1
            tot["g_extra"] += extra
            tot["g_extra_ms"] += extra_ms
            tot["repairs"] += g["spliced"] + g["banned"]
            tot["bad_lines"] += g["bad"]
            tot["stood"] += g["stood"]
        tot["r_ms"] += r_ms
        tot["r_rounds"] += len(rounds)
        tot["r_steps"] += r_ms / step_ms
        print(
            f"| {name} | {p['final_errors']} | {g['bad']}, {g['spliced']}, {g['banned']}, {g['stood']} | {g['final_errors']} "
            f"| {extra:.1f} | {extra_ms:.0f} | {len(rounds)} | {r_ms} | {left} |"
        )
    t = tot
    print()
    print(f"tasks {t['tasks']} | check clean: plain {t['p_clean']}, gate {t['g_clean']}, re-prompt after 1 turn {t['r1_clean']}, after 2 turns {t['r2_clean']}")
    print(f"tasks with no bad line: {t['quiet']}, of which the gate's tokens equal plain decoding's: {t['quiet_same']}")
    print(f"gated cache against a fresh run of the final tokens, next logits equal: {t['verify_ok']} of {t['verified']}")
    if t["bad_lines"]:
        print(
            f"gate: {t['bad_lines']} bad lines in {t['bad']} tasks, {t['repairs']} repairs, {t['stood']} lines left standing | "
            f"extra work {t['g_extra']:.1f} steps, {t['g_extra_ms']:.0f} ms | per bad line {t['g_extra'] / t['bad_lines']:.1f} steps, {t['g_extra_ms'] / t['bad_lines']:.0f} ms"
        )
    if t["r_rounds"]:
        print(
            f"re-prompt: {t['r_rounds']} turns | {t['r_ms']} ms, {t['r_steps']:.0f} steps of that session | per turn {t['r_ms'] / t['r_rounds']:.0f} ms, {t['r_steps'] / t['r_rounds']:.1f} steps"
        )
    print(f"checks: {t['checks']} in {t['check_ms']} ms for {t['toks']} output tokens ({t['check_ms'] / max(1, t['checks']):.1f} ms each)")


main()
