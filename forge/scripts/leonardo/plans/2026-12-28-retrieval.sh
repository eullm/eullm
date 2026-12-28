#!/bin/bash
# 28 December 2026: how much of the practical exam is lost to retrieval.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-28-retrieval.sh
#
# Every model answers 80-88 of the practical exam's 145, r2l and the 14B
# included, and the three texts retrieved held every article an answer needs
# for fewer than half the items (score_requirements.py, the column testi).
# Whether the rest is lost to retrieval or to the reading decides what comes
# next (more training on the practical answers, M2, or the retrieval). Four
# ways of giving the texts, asked the same day with the same code:
#   k3     the three texts retrieved, as the round exams ask: asked again, so
#          the others are compared with a run of today, and its difference
#          from the round's own answers is the noise of asking twice
#   k6     six texts retrieved: more of the same ranking, the control for
#          the conditions below, which also give more text
#   exp3   the three, and up to three more: the articles their texts refer
#          to, then the article after each (legal_eval.py --expand 3). The
#          practical exam's groups are built from those two ties, so its gain
#          here is an upper bound of its gain on the questions people ask
#   need6  the three, and the needed articles retrieval missed, up to six
#          records (--needed-texts 6): the ceiling, read from the answer key
# On four models: r2l, the 8B candidate, the 14B recipe's seeds 0 and 1.
# And the statute exam (devbig) with k3 and exp3: what the texts added cost
# where one article answers. Each exam on one GPU, behind it its own judge
# (rubric v3); a CPU job after every judge writes the summary
# ($E/retrieval-x/summary-<job>.out, retrieval_x_summary.sh).
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type rx_exam heldout_judge >/dev/null && echo "lanes ok" || exit 1
grep -q -- "--needed-texts" forge/scripts/legal_eval.py || { echo "!! legal_eval.py without --needed-texts: pull first"; exit 1; }
sinfo -p lrd_all_serial -h -o %t 2>/dev/null | grep -qE "^(idle|mix|alloc)-?$" || export SERIAL_LIMIT=0

T14=$WORK/eullm_runs/cpt/m14-k10/merged
RG=$WORK/playground-1147/eullm_runs/grpo/r2l-steps-8b-quote/gguf/r2l-steps-8b-quote-q4_k_m.gguf
gg() { echo "$G/$1/gguf/$1-q4_k_m.gguf"; }
# name|tokenizer|GGUF; the first is the one every model is compared with
MODELS="r2l-k850-g1-opd200|$R|$(gg r2l-k850-g1-opd200)
r2l-steps-8b-quote|$R|$RG
cpt-m14-k10-opd200|$T14|$(gg cpt-m14-k10-opd200)
cpt-m14-k10-opd200s1|$T14|$(gg cpt-m14-k10-opd200s1)"
ls "$WORK"/norms/legislazione_*.chunks.jsonl >/dev/null 2>&1 || { echo "!! no legislation in $WORK/norms"; exit 1; }
for f in "$E/practical-dev.jsonl" "$E/norm-exam-devbig.jsonl"; do
    [ -s "$f" ] || { echo "!! no exam at $f"; exit 1; }
done
while IFS="|" read -r n tok g; do
    [ -s "$g" ] || { echo "!! $n: no GGUF at $g"; exit 1; }
    [ -e "$tok/config.json" ] || { echo "!! $n: no tokenizer at $tok"; exit 1; }
done <<< "$MODELS"
echo "practical $(grep -c . "$E/practical-dev.jsonl") questions, devbig $(grep -c . "$E/norm-exam-devbig.jsonl"); 4 models"

judges=""
while IFS="|" read -r n tok g; do
    for spec in "p|k3|" "p|k6|--k 6" "p|exp3|--expand 3" "p|need6|--needed-texts 6" \
                "d|k3|" "d|exp3|--expand 3"; do
        IFS="|" read -r x tag args <<< "$spec"
        j=$(rx_exam "$n" "$tok" "$g" "$x" "$tag" "$args") || exit 1
        judges="$judges${j:+:$j}"
    done
done <<< "$MODELS"

if queued eullm-rx-summary; then
    echo "summary: queued already"
else
    names=$(cut -d"|" -f1 <<< "$MODELS" | tr "\n" " ")
    # shellcheck disable=SC2046
    echo "summary: job $(sbatch --parsable $(cpu_part) -t 00:15:00 ${judges:+-d afterany$judges} \
        -J eullm-rx-summary -o "$RXO/summary-%j.out" \
        --wrap "source $L/env.sh && bash $L/retrieval_x_summary.sh $RXO $E/practical-dev.jsonl $E/practical-answers $E/devbig-graded-v3 $names")"
fi

sleep 5
squeue --me -h -o "%j %T" | grep -E "rx-" | sed -E "s/-(r2l|cpt)-.* / /" | sort | uniq -c
