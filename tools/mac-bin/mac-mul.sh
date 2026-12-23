#!/usr/bin/env bash
# Lane whisper-enc, round 1: how fast the M2 multiplies Whisper's matrices for 1 to 8 tokens and for a whole window, the kernels in
# use beside new ones. No model, no download, nothing installed; about 0.6 GB of memory and 2 to 3 minutes of GPU.
#   macshare run --project ail-llm --purpose "Whisper product kernels" --cpu 1 --mem 900 --minutes 8 --gpu --quiet -- bash mac-mul.sh
set -uo pipefail
cd "$(dirname "$0")"
[ "$(uname)" = Darwin ] || { echo "FAIL: this is for the Mac"; exit 1; }
[ -x mb-mac ] || chmod +x mb-mac
xattr -c mb-mac 2>/dev/null; codesign -v mb-mac 2>/dev/null || codesign -s - -f mb-mac 2>/dev/null
out="result-mac-mul-$(date -u +%Y%m%dT%H%MZ).txt"
{ echo "# Whisper product kernels, $(date -u +%FT%TZ), $(sysctl -n machdep.cpu.brand_string), load $(sysctl -n vm.loadavg)"
  echo "sha256 $(shasum -a 256 mb-mac | cut -c1-64)"
  for i in 1 2; do echo "## round $i"; ./mb-mac 2>&1; done; echo "load after $(sysctl -n vm.loadavg)"; } | tee "$out"
grep -q "failed:" "$out" && { echo "FAIL: see $out"; exit 1; }
echo "PASS: $out"
