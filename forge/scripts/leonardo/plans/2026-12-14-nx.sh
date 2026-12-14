#!/bin/bash
# 14 December 2026: the OPD from the CPT 8B with prompts about absent articles.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-14-nx.sh
#
# Read against the candidate on devbig (experiments log, section 41),
# cpt-r2l-k10-opd200 is level on content and deadlines, but the judge fails
# it on four absent articles the candidate gets right, and the answers say
# why: it opens as the candidate does, "non compare l'art. 182 del d.P.R. n.
# 1199/1971, quindi non posso dirti che cosa prevede:", and after the colon
# quotes text [1], which reads as the absent article's content. The OPD's
# prompts (P0) hold no absent-article question; make_nonexistent_prompts.py
# adds the exam's own (a number past the end of a code, retrieval's note in
# the prompt) with a teacher note: one or two sentences, no content for the
# article, no other article described. The same 200 steps from the CPT 8B,
# seeds 0 and 1, so the change is the prompts alone; then the knowledge probe.
#
# The prompts are built by a job (sbatch_nx_prompts.slurm: the statute index
# takes more than a login node's CPU time) that writes both lanes'
# prompts.jsonl; the lanes wait for it, and each holds an empty file until
# then, so opd() does not copy P0 into it and a lane never trains on P0 alone.
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type opd probe >/dev/null && echo "lanes ok" || exit 1
sinfo -p lrd_all_serial -h -o %t 2>/dev/null | grep -qE "^(idle|mix|alloc)-?$" || export SERIAL_LIMIT=0

CS=$WORK/eullm_runs/cpt/r2l-k10/merged
[ -e "$CS/config.json" ] || { echo "!! no CPT 8B at $CS"; exit 1; }
[ -s "$P0" ] || { echo "!! no OPD prompts at $P0"; exit 1; }
if grep -q "Nota riservata, che chi fa la domanda non vede" "$P0"; then
    echo "!! $P0 holds absent-article rows already: they are not what is missing"; exit 1
fi
M0=cpt-r2l-k10-opd200nx; M1=cpt-r2l-k10-opd200nxs1

nx=""
if queued eullm-nx-prompts; then
    nx=$(squeue --me -h -n eullm-nx-prompts -o %i | sort -n | tail -1)
    echo "prompts: job $nx queued already"
else
    outs=""
    for m in $M0 $M1; do
        mkdir -p "$G/$m"
        [ -s "$G/$m/prompts.jsonl" ] || outs="$outs $G/$m/prompts.jsonl"
    done
    if [ -n "$outs" ]; then
        for o in $outs; do : > "$o"; done
        nx=$(NX_MIX=$P0 NX_OUT="${outs# }" sbatch --parsable "$L/sbatch_nx_prompts.slurm") || exit 1
        echo "prompts: job $nx for$outs"
    else
        echo "prompts: written already"
    fi
fi

for n in "$M0|--steps 200" "$M1|--steps 200 --seed 1"; do
    IFS="|" read -r m args <<< "$n"
    echo "$m: packaging $(OPD_LINKS=2 opd "$m" "$CS" "$R" "$args" "$nx")"
done
probe eullm-knowledge-probe-nx cpt-k10-opd200nxs1 \
    cpt-k10-opd200nx=$M0 cpt-k10-opd200nxs1=$M1

sleep 5; squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E "nx" | sort | uniq -c
