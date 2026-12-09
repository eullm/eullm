#!/bin/bash
# The knowledge last (2026-12-09): the knowledge adapter added AFTER GRPO and
# OPD, onto the candidates, instead of before them.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-09-knowledge-last.sh
#
# Why. The closed book scored by kind (score_closed_book.py, "memory": real
# articles recognised, number from heading, heading from number, terms,
# penalties) shows that the knowledge adapters do teach the statutes, and
# that the recipe then takes it away again:
#
#   r2l (the released 8B)                 memory  7%
#   r2l + k8 x0.5        (r2l-k850r256)          17%
#   + GRPO               (-g1)                   12%
#   + OPD 200, teacher r2l (the candidate)        7%   = r2l again
#   r2l + LoRA + replay + GRPO (r2l-replay-g1)   38%
#   4B jpn17 + k11 (cb-k11-jpn17-s10)            45%
#
# The OPD teacher is the student own starting model (r2l, or jpn17 for the
# 4B), which never learnt the knowledge: distilling toward it pulls the
# student back to its answers, the ones without the knowledge. So no lane
# of the recipe could beat r2l on what it knows by heart; the exams that
# decided (devbig, with the text given) could not see it either.
#
# The test, with no training: each candidate plus a knowledge adapter as a
# task vector, merged last, then the round exams (devbig with and without
# the note, practical, traps, case law) and the closed book:
#
#   kl-c8-k8s05    8B candidate r2l-k850-g1-opd200 + k8-r2l x0.5 (its own
#                  knowledge, put back after the steps that erased it)
#   kl-c8-k8s10    the same, whole
#   kl-c8-k11s05   the same with k11-r2l (5 epochs on the larger corpus) x0.5
#   kl-c4-k11s05   4B candidate jpn17-k1150-g1-opd300 + k11-jpn17 x0.5
#   kl-c4-k11s10   the same, whole
#
# Controls already examined: r2l-k850 and r2l-k1150 (the same adapters on
# r2l at 0.5), the candidates, r2l. The question: does the candidate keep
# its devbig, practical and traps with the knowledge on top, and does the
# memory column come back to 17-45%.
#
# And one training lane, the same knowledge trained ON the 8B candidate
# (kc8-k8: K8, 3 epochs, lr 1e-4, the k8-r2l settings, 1 GPU, 2-hour links),
# its closed book at 0.5 and 1.0 queued behind it. The candidate weights are
# copied to $WORK/models-keep first, since the scratch cleanup removes
# packaged rounds merged weights and every link reads them.
#
# Idempotent: run again, it queues only what is missing or what fell.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type scale_job >/dev/null && echo "lanes ok" || exit 1

C8=r2l-k850-g1-opd200
C4=jpn17-k1150-g1-opd300

# an adapter is used once its run wrote it and nothing of the run is queued
adapter_ok() { [ -e "$A/$1/adapter/adapter_config.json" ] && ! queued "eullm-$1"; }

# <name> = <candidate> + <adapter> x <scale>, packaged and examined
last() {  # name candidate adapter-run scale
    local n=$1 c=$2 k=$3 sc=$4 a s
    if grep -q "merge + GGUF" "$G/$n/round.txt" 2>/dev/null; then
        echo "$n: queued or done already"; return 0
    fi
    adapter_ok "$k" || { echo "!! $n: $A/$k has no adapter yet or is still training, skipped"; return 1; }
    [ -e "$G/$c/merged/config.json" ] || [ -s "$G/$c/gguf/$c-q4_k_m.gguf" ] ||
        { echo "!! $n: candidate $c not found, skipped"; return 1; }
    a=$(after_pkg "$c")
    s=$(scale_job "$n" "$A/$k/adapter" "$sc" "")
    [ -n "$s" ] || { echo "!! $n: the scaling job was not submitted"; return 1; }
    echo "$n: packaging $(package "$n" "$G/$c/merged" "$s${a:+:$a}")"
}

last kl-c8-k8s05 "$C8" k8-r2l 0.5
last kl-c8-k8s10 "$C8" k8-r2l 1.0
last kl-c8-k11s05 "$C8" k11-r2l 0.5
last kl-c4-k11s05 "$C4" k11-jpn17 0.5
last kl-c4-k11s10 "$C4" k11-jpn17 1.0

# the training lane on the 8B candidate
K8=$(python3 -c "import json,sys; print(\" \".join(json.load(open(sys.argv[1], encoding=\"utf-8\"))[\"data\"]))" \
    "$A/k8-r2l/rows-1024.json" 2>/dev/null)
KEEP=$WORK/models-keep/$C8
if [ -z "$K8" ]; then
    echo "!! kc8-k8: no k8 corpus list at $A/k8-r2l/rows-1024.json, not queued"
elif [ ! -e "$KEEP/config.json" ] && [ ! -e "$G/$C8/merged/config.json" ]; then
    echo "!! kc8-k8: the candidate merged weights are not on the scratch: run this plan again once kl-c8 packaging has merged them"
else
    if [ ! -e "$KEEP/config.json" ]; then
        echo "copying $C8 to $KEEP"
        mkdir -p "$KEEP.part" && cp -rL "$G/$C8/merged/." "$KEEP.part/" && mv "$KEEP.part" "$KEEP"
    fi
    # shellcheck disable=SC2086
    [ -e "$KEEP/config.json" ] && echo "kc8-k8: last link $(knowledge kc8-k8 "$KEEP" 30 "$K8" "--epochs 3 --lr 1e-4")"
fi

sleep 15; lanes_status | sed -n 4p
squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E "kl-c|kc8-" | sort | uniq -c
