#!/bin/bash
# The knowledge probe (2026-12-12): is the knowledge still in the weights
# after GRPO and OPD, or only no longer said?
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-12-probe.sh
#
# Read on 2026-12-12: asked with no text, the 8B candidate answers "nei testi
# a mia disposizione non compare l'art. N, e non mi risulta che esista" to
# real articles: the premise check it was trained on, applied where there is
# no text. Its 7% on the closed book's memory kinds therefore cannot say
# whether the OPD took the knowledge away (docs/legal-it-experiments.md,
# section 37) or only taught the model not to use it. The probe asks nothing:
# it compares the log-probability of each fact with three wrong ones
# (knowledge_probe.py), so the same number means the same thing for a base
# model, a knowledge adapter and a candidate.
#
# Two one-GPU jobs, each model of a chain step by step:
#   8B  Ministral-3-8B untrained, r2l, + k8 x0.5 (r2l-k850), + GRPO (-g1),
#       + OPD (the candidate), candidate + k8 x0.5 (kl-c8-k8s05), r2l-k1150,
#       LoRA + replay (lora-replay-merged), its GRPO (r2l-replay-g1), and the
#       untrained Ministral-3-14B
#   4B  jpn17, + k11 x0.5 (jpn17-k1150), + GRPO, + OPD (the 4B candidate),
#       4B candidate + k11 x0.5 (kl-c4-k11s05)
# Rounds whose merged weights the scratch cleanup removed are merged again
# first (lanes.sh remerge); the probe waits for them, and a model still
# missing is skipped with a line, the rest probed.
#
# Idempotent: a probe job already queued is not sent again.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type remerge >/dev/null && echo "lanes ok" || exit 1
[ -s "$E/closed-book.jsonl" ] || { echo "!! no closed-book suite at $E/closed-book.jsonl"; exit 1; }

# the models of a job into M, the remerge jobs they wait for into DEPS (not
# through $(...): a function run in a subshell would lose what it adds)
add() { M="$M $1=$2"; }
round() {  # label round
    local j
    if j=$(remerge "$2"); then
        [ -n "$j" ] && DEPS="$DEPS:$j"
    else
        echo "!! $2: cannot be merged again, it will be skipped" >&2
    fi
    add "$1" "$G/$2/merged"
}
submit() {  # size
    echo "$1 probe:$M"
    # shellcheck disable=SC2086
    KP_MODELS="$M" sbatch ${DEPS:+-d afterany$DEPS} -J "eullm-knowledge-probe-$1" \
        forge/scripts/leonardo/sbatch_knowledge_probe.slurm
}

CAND=$WORK/models-keep/r2l-k850-g1-opd200
[ -e "$CAND/config.json" ] || CAND=$G/r2l-k850-g1-opd200/merged

if queued eullm-knowledge-probe-8b; then
    echo "8B probe: queued already"
else
    M=""; DEPS=""
    add m8 "$WORK/models/Ministral-3-8B-Instruct-2512"; add r2l "$R"
    round k850 r2l-k850; round k850-g1 r2l-k850-g1; add cand "$CAND"
    round kl-c8 kl-c8-k8s05; round k1150 r2l-k1150
    add replay "$A/lora-replay-merged"; round replay-g1 r2l-replay-g1
    add m14 "$WORK/models/Ministral-3-14B-Instruct-2512"
    submit 8b
fi

if queued eullm-knowledge-probe-4b; then
    echo "4B probe: queued already"
else
    M=""; DEPS=""
    add j4 "$S4"; round j4-k1150 jpn17-k1150; round j4-k1150-g1 jpn17-k1150-g1
    round j4-cand jpn17-k1150-g1-opd300; round kl-c4 kl-c4-k11s05
    submit 4b
fi
sleep 5; squeue --me -h -o "%j %t %r" | grep -E "knowledge-probe|remerge"
