# OLMoE on the Mac CPU (arch-speed job)

From any folder on the Mac (copy this folder off the project mount first):

    bash run.sh            # or: bash run.sh <Ail-LLM commit>; MODEL=/path/olmoe.gguf if not found

Reuses ~/ail-scoreboard (Ail-LLM clone, llama.cpp CPU build, models). Waits for load under 3 and no
AIL gate. Times ours (--act 8) and llama.cpp at 1 thread and the P-core count, 2 interleaved rounds,
with peak RSS (/usr/bin/time -l), page faults and swap; A/B at the P-core count: exact mode,
AIL_LLM_MOE_BATCH=0, AIL_LLM_CPU_GLUE=0, AIL_HUGE_PAGES=0; AIL_LLM_TIME_PROMPT stage times; and two
`sample` profiles (prompt and decode). Result: ~/ail-scoreboard/results/olmoe-<host>-<time>.md
(printed at the end), raw log and full profiles beside it. About 25-40 minutes on an M2.
