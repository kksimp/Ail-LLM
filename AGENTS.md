# AGENTS.md

ail-llm runs local language models in AIL. Read [README.md](README.md) first; every option is in [docs/USAGE.md](docs/USAGE.md).

- AIL is pinned in `.ail-version` (a kksimp/ail commit). Build with that version; the
  AIL repository is read-only from here (issues and PRs only).
- Builds and tests may run in the Linux cloud container (Kaleb, 2026-11-28) and on
  Kaleb's Mac and Linux machines. Windows is last.
- Every change keeps `tools/check.sh MODEL_DIR` at "all match": identical tokenizer ids
  and greedy tokens to the NumPy reference.
- Never commit model weights or tokenizer files. No paid API or service.
- Anything Kaleb runs is `./run.sh ...` from the repository root.
- Git: `main` is the only long-lived branch. Work on a short-lived branch and merge
  through a pull request.
- Licence: AGPL-3.0. Ask Kaleb before anything public, paid, irreversible or
  licence-related.
