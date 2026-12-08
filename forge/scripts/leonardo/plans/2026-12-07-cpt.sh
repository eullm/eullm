#!/bin/bash
# The statutes by heart (PI, 2026-12-07): continued pretraining of every
# weight on the largest clean corpus (D10: the verified Qwen rows and all
# eight Gemma samples), four epochs, with 30% replay of the open-book pairs
# rendered as text, so the way of answering is not lost (cpt_full.py, FSDP).
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-07-cpt.sh
#
# 0  smoke test: ten steps of r2l on one node in the debug QOS, checkpoint
#    and final save included; the real runs start only after it succeeds
# 1  8B: r2l (Ministral 3 8B with its open-book training), three GPUs of a
#    node, 16 links (the whole-node chain of 12-07 had no planned start
#    after 14 hours, and is cancelled here with what waits on it)
# 2  14B: Ministral-3-14B-Instruct, three GPUs on each of two nodes (about
#    41 GiB a GPU; two whole nodes had no planned start either, 2026-12-08)
# Each is converted to GGUF and examined (lanes.sh baseline) when its chain
# ends: closed book first of all, the measure of "by heart".
#
# Idempotent: what is queued or done is not sent again.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type baseline >/dev/null && echo "lanes ok" || exit 1
D10="$CL/v3s/program.jsonl $CL/v3s/rewrites*.jsonl $CL/gemma-ok/rewrites-*.jsonl $CL/gemma2-ok/rewrites-*.jsonl $CL/gemma3-ok/rewrites-*.jsonl $CL/gemma4-ok/rewrites-*.jsonl"
# shellcheck disable=SC2086
D10=$(ls $D10 | tr "\n" " ")
RP=$WORK/eullm_runs/memory-replay/openbook-v06.text.jsonl
M14=$WORK/models/Ministral-3-14B-Instruct-2512
C=$WORK/eullm_runs/cpt; mkdir -p "$C"
[ -n "$D10" ] && [ -s "$RP" ] || { echo "!! corpus or replay file missing"; exit 1; }

# 0. la prova
s=""
if [ ! -e "$C/smoke-r2l/DONE" ]; then
    if queued eullm-cpt-smoke; then s=$(squeue --me -h -n eullm-cpt-smoke -o %i | tail -1)
    else
        s=$(CPT_MODEL=$R CPT_OUT=$C/smoke-r2l CPT_DATA="$D10" CPT_REPLAY=$RP \
            CPT_ARGS="--max-steps 10 --save-steps 5" \
            sbatch --parsable --qos=boost_qos_dbg -t 00:30:00 -J eullm-cpt-smoke "$L/sbatch_cpt_full.slurm")
    fi
    echo "smoke test: $s"
fi
# a chain queued in another shape than asked, cancelled with every job that
# waits on it (its packaging, its exams, the closed book), so that it is
# submitted again below in the new shape
reshape() {  # name gres
    local n=$1 want=$2 ids dep j
    squeue --me -h -n "eullm-cpt-$n" -o %b | grep -q . || return 0
    squeue --me -h -n "eullm-cpt-$n" -o %b | grep -qv "$want" || return 0
    ids=$(squeue --me -h -n "eullm-cpt-$n,eullm-package-cpt-$n,eullm-exam-cpt-$n" -o %i | tr "\n" " ")
    # and what waits on those, down to the judges of the exams
    for _ in 1 2 3; do
        for j in $ids; do
            dep=$(squeue --me -h -o "%i %E" | awk -v j="$j" 'index($2, j) {print $1}')
            ids="$ids $dep"
        done
        ids=$(echo $ids | tr " " "\n" | sort -u | tr "\n" " ")
    done
    # shellcheck disable=SC2086
    scancel $ids && echo "$n: chain in the old shape cancelled ($(echo $ids | wc -w) jobs)"
    for _ in $(seq 12); do queued "eullm-cpt-$n" || break; sleep 5; done
}
reshape r2l-k10 "gpu:3"
reshape m14-k10 "gpu:3"

run() {  # name model links sbatch-shape...
    local n=$1 m=$2 links=$3 last; shift 3
    if queued "eullm-cpt-$n"; then
        last=$(squeue --me -h -n "eullm-cpt-$n" -o %i | sort -n | tail -1)
    elif [ -e "$C/$n/DONE" ]; then
        last=""
    else
        last=$(CPT_MODEL=$m CPT_OUT=$C/$n CPT_DATA="$D10" CPT_REPLAY=$RP CPT_ARGS="--epochs 4 --lr 1e-5" \
            bash "$L/submit_chain.sh" ${s:+--after $s} "$L/sbatch_cpt_full.slurm" "$links" "$@" \
            -J "eullm-cpt-$n" | awk '/submitted/{id=$3} END{print id}')
    fi
    echo "$n: last link ${last:-done}"
    B_AFTER=$last PKG_SBATCH="-p boost_usr_prod --gres=gpu:1 -c 8 --mem=120G" \
    CB_SBATCH="--gres=gpu:2 --cpus-per-task=16 --mem=240G" baseline "cpt-$n" "$C/$n/merged"
}
run r2l-k10 "$R" 16
if [ -f "$M14/config.json" ]; then
    run m14-k10 "$M14" 16 -N 2
else echo "!! no Ministral-3-14B at $M14 yet"; fi
squeue --me -h -o "%j %D" | sed "s/-[0-9]* / /" | grep -E "cpt" | sort | uniq -c
