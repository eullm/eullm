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
# 1  8B: r2l (Ministral 3 8B with its open-book training), one node
# 2  14B: Ministral-3-14B-Instruct, two nodes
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
run() {  # name model nodes links
    local n=$1 m=$2 nodes=$3 links=$4 last
    if queued "eullm-cpt-$n"; then
        last=$(squeue --me -h -n "eullm-cpt-$n" -o %i | sort -n | tail -1)
    elif [ -e "$C/$n/DONE" ]; then
        last=""
    else
        last=$(CPT_MODEL=$m CPT_OUT=$C/$n CPT_DATA="$D10" CPT_REPLAY=$RP CPT_ARGS="--epochs 4 --lr 1e-5" \
            bash "$L/submit_chain.sh" ${s:+--after $s} "$L/sbatch_cpt_full.slurm" "$links" -N "$nodes" \
            -J "eullm-cpt-$n" | awk '/submitted/{id=$3} END{print id}')
    fi
    echo "$n: last link ${last:-done}"
    B_AFTER=$last PKG_SBATCH="-p boost_usr_prod --gres=gpu:1 -c 8 --mem=120G" \
    CB_SBATCH="--gres=gpu:2 --cpus-per-task=16 --mem=240G" baseline "cpt-$n" "$C/$n/merged"
}
run r2l-k10 "$R" 1 12
if [ -f "$M14/config.json" ]; then run m14-k10 "$M14" 2 16; else echo "!! no Ministral-3-14B at $M14 yet"; fi
squeue --me -h -o "%j %D" | sed "s/-[0-9]* / /" | grep -E "cpt" | sort | uniq -c
