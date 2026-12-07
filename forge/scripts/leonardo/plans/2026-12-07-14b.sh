#!/bin/bash
# Which 14B (PI, 2026-12-07: "an 8B, or a 14B if the 8B cannot, that knows
# the statutes by heart and reasons like a lawyer or a judge"). The
# candidates, untrained, sit the same exams as r2l and every round, so the
# choice is made on our questions and not on their model cards:
#
#   Ministral-3-14B-Instruct-2512  13.9B  Apache  r2l's family and tokenizer
#   gemma-4-12B-it                 12.0B  Apache  the sibling of our best teacher
#   Qwen3-14B                      14.8B  Apache  the latest 14B Qwen
#   phi-4                          14.7B  MIT     a non-European reference
#   Ministral-3-8B-Instruct-2512    8B    Apache  r2l's own base: 8B against 14B
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-07-14b.sh
#
# Each is converted to GGUF Q4_K_M and examined like a packaged round
# (lanes.sh baseline: devbig with and without the note, practical, traps,
# case law, closed book), labelled base-<short name>. Run from the login
# node: the models missing from $WORK/models are downloaded in the
# background and the plan runs again by itself when they are there.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type baseline >/dev/null && echo "lanes ok" || exit 1
MD=$WORK/models
dl=""
for v in "base-m14:mistralai/Ministral-3-14B-Instruct-2512" "base-g12:google/gemma-4-12B-it" \
         "base-q14:Qwen/Qwen3-14B" "base-phi4:microsoft/phi-4" "base-m8:mistralai/Ministral-3-8B-Instruct-2512"; do
    n=${v%%:*}; repo=${v#*:}; d=$MD/${repo#*/}
    if [ -f "$d/config.json" ] && [ -z "$(find "$d" -maxdepth 1 -name "*.incomplete" 2>/dev/null)" ]; then
        baseline "$n" "$d"
    else
        dl="$dl hf download $repo --local-dir $d &&"
    fi
done
if [ -n "$dl" ] && [ -z "${B14_NO_DL:-}" ]; then
    mkdir -p "$MD"
    nohup bash -c "cd $WORK/eullm &&$dl B14_NO_DL=1 bash $0" > "$MD/14b-download.log" 2>&1 &
    echo "== downloading the missing models in the background (pid $!); this plan runs again by itself after: $MD/14b-download.log"
fi
squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E "base-" | sort | uniq -c
