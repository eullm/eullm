#!/bin/bash
# The 14B CPT saved again in BF16, and what trains on it started again (2026-12-13).
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-13-cpt14-resave.sh
#   cd $WORK/eullm && CONFIRM=1 bash forge/scripts/leonardo/plans/2026-12-13-cpt14-resave.sh
#
# cpt-m14-k10 ended (9 links) before the FP8 fix of 2026-12-13 (experiments
# log, section 40), so its merged weights were written back in FP8 under a
# config without quantization_config: its packaging failed at once
# (66774976), and rs-cpt-m14, the SFT on it, trains on FP8 values read as
# if they were BF16. Its last checkpoint is whole (the Trainer saves one at
# the last step and keeps it), so one more link of the chain, the run's
# DONE moved aside, resumes there with no step left and saves the weights
# again, in BF16 now.
#
# Without CONFIRM=1 it changes nothing and prints the evidence: the CPT's
# state, what its merged weights hold, the packaging's error, the first
# losses of rs-cpt-m14 next to rs-m14's (the same SFT on the untrained
# 14B), and the jobs it would cancel. With CONFIRM=1:
# 1  cancels the rs-cpt-m14 lane (its SFT links, packaging, exams, and what
#    waits on them: judges, closed book, case law);
# 2  moves aside, without removing: $G/rs-cpt-m14, the CPT's merged weights
#    and its DONE (suffix .fp8-1213);
# 3  queues the save (one link, two nodes of three GPUs, 90 minutes), then the
#    CPT's packaging and exams (lanes.sh baseline), its knowledge probe, and
#    rs-cpt-m14 again from step 0 (10 links of two GPUs, as before) with its
#    packaging and exams.
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
grep -q "def keep_dequantized_on_save" forge/eullm_forge/identity.py ||
    { echo "!! git pull first: identity.py does not keep FP8 models in BF16 on save"; exit 1; }
source forge/scripts/leonardo/lanes.sh && type baseline >/dev/null && echo "lanes ok" || exit 1
sinfo -p lrd_all_serial -h -o %t 2>/dev/null | grep -qE "^(idle|mix|alloc)-?$" || export SERIAL_LIMIT=0

M14=$WORK/models/Ministral-3-14B-Instruct-2512
C=$WORK/eullm_runs/cpt/m14-k10
N=rs-cpt-m14
RD=$WORK/eullm_runs/reasoning
SNAP=$RD/rsft-1209.jsonl
SP=$WORK/eullm/forge/model_cards/legal-it-8b/system-prompt.txt
G1="--gres=gpu:1 --cpus-per-task=8 --mem=120G"
G2="--gres=gpu:2 --cpus-per-task=16 --mem=240G"
D10="$CL/v3s/program.jsonl $CL/v3s/rewrites*.jsonl $CL/gemma-ok/rewrites-*.jsonl $CL/gemma2-ok/rewrites-*.jsonl $CL/gemma3-ok/rewrites-*.jsonl $CL/gemma4-ok/rewrites-*.jsonl"
# shellcheck disable=SC2086
D10=$(ls $D10 2>/dev/null | tr "\n" " ")
RP=$WORK/eullm_runs/memory-replay/openbook-v06.text.jsonl
if [ -z "${V06:-}" ]; then
    v=$(find "$WORK/eullm_runs" -maxdepth 3 -name "*openbook-v06*.jsonl" 2>/dev/null | grep -v -e rejects -e graded -e "\.text\.")
    [ "$(printf "%s\n" "$v" | grep -c .)" = 1 ] && V06=$v
fi
for f in "$M14/config.json" "$RP" "$SNAP" "$SP" "${V06:-/no-V06}"; do
    [ -s "$f" ] || { echo "!! missing: $f (V06=<openbook-v06 pairs> names it)"; exit 1; }
done
[ -n "$D10" ] || { echo "!! no corpus files under $CL"; exit 1; }

# the newest checkpoint with its trainer_state.json, and its step
ck=$(for d in "$C"/ckpt/checkpoint-*; do [ -f "$d/trainer_state.json" ] && echo "${d##*-} $d"; done |
     sort -n | tail -1 | cut -d" " -f2)

# the lane's jobs and what waits on them
lane_jobs() {
    local ids dep j
    ids=$(squeue --me -h -n "eullm-s3-$N,eullm-package-$N,eullm-exam-$N,eullm-ready-$N" -o %i | tr "\n" " ")
    for _ in 1 2 3; do
        for j in $ids; do
            dep=$(squeue --me -h -o "%i %E" | awk -v j="$j" 'index($2, j) {print $1}')
            ids="$ids $dep"
        done
        ids=$(echo $ids | tr " " "\n" | sort -u | tr "\n" " ")
    done
    echo $ids
}

echo "== the 14B CPT =="
echo "DONE: $(cat "$C/DONE" 2>/dev/null || echo none); newest whole checkpoint: ${ck:-none}"
python3 -c "import sys; sys.path.insert(0, 'forge'); from eullm_forge.identity import refuse_unmarked_fp8 as r; r(sys.argv[1]); print('merged: BF16, nothing to save again')" \
    "$C/merged" 2>&1 | tail -1
for f in "$G"/cpt-m14-k10/package-*.out; do
    [ -f "$f" ] && echo "packaging $(basename "$f"): $(grep -m1 -E "Error|error:" "$f" | cut -c1-160)"
done
echo "== first losses: rs-m14 (untrained 14B) and rs-cpt-m14 (on the CPT's merged weights) =="
for n in rs-m14 "$N"; do
    f=$(ls -t logs/eullm-s3-$n-*.out 2>/dev/null | tail -1)
    echo "$n ($f): $(grep -oE "'loss': '?[0-9.]+" "$f" 2>/dev/null | head -3 | tr "\n" " ")"
done
ids=$(lane_jobs)
echo "== jobs of the $N lane: $(echo $ids | wc -w) =="
# shellcheck disable=SC2086
[ -n "$ids" ] && squeue --me -h -j "$(echo $ids | tr " " ",")" -o "%i %j %T" | awk '{print "   " $0}'

if [ "${CONFIRM:-0}" != 1 ]; then
    echo "nothing changed: CONFIRM=1 cancels the jobs above, moves aside and queues"
    exit 0
fi

# 1-2. the lane cancelled, the FP8 files moved aside (only if they are FP8)
if python3 -c "import sys; sys.path.insert(0, 'forge'); from eullm_forge.identity import refuse_unmarked_fp8 as r; r(sys.argv[1])" "$C/merged" 2>/dev/null; then
    echo "$C/merged holds no undeclared FP8: nothing moved, nothing cancelled"
else
    [ -z "$ck" ] && { echo "!! no whole checkpoint in $C/ckpt: the weights cannot be saved again"; exit 1; }
    # shellcheck disable=SC2086
    [ -n "$ids" ] && scancel $ids && echo "$N: $(echo $ids | wc -w) jobs cancelled"
    for _ in $(seq 12); do queued "eullm-s3-$N" || break; sleep 5; done
    for p in "$G/$N" "$C/merged" "$C/DONE"; do
        [ -e "$p" ] && mv "$p" "$p.fp8-1213" && echo "moved aside: $p.fp8-1213"
    done
    for f in "$E"/closed-book-answers/answers-cb-cpt-m14-k10*.jsonl "$E"/closed-book-answers/answers-cb-$N*.jsonl; do
        [ -e "$f" ] && mv "$f" "$f.fp8-1213" && echo "moved aside: $f.fp8-1213"
    done
fi

# 3. the save, one link of the chain
if queued eullm-cpt-m14-k10; then
    s=$(squeue --me -h -n eullm-cpt-m14-k10 -o %i | sort -n | tail -1); echo "save queued already: $s"
elif [ -e "$C/DONE" ]; then
    s=""; echo "cpt-m14-k10: done"
else
    s=$(CPT_MODEL=$M14 CPT_OUT=$C CPT_DATA="$D10" CPT_REPLAY=$RP CPT_ARGS="--epochs 4 --lr 1e-5 --stop-after 5400" \
        sbatch --parsable -N 2 -t 01:30:00 -J eullm-cpt-m14-k10 "$L/sbatch_cpt_full.slurm")
    echo "save: $s"
fi
B_AFTER=$s PKG_SBATCH="-p boost_usr_prod $G1" CB_SBATCH="$G2" baseline cpt-m14-k10 "$C/merged"
if queued eullm-knowledge-probe-cpt14 || grep -q ",cpt-m14-k10," "$E/knowledge-probe.csv" 2>/dev/null; then
    echo "probe: queued or done already"
else
    echo "probe: $(KP_MODELS="cpt-m14-k10=$C/merged" sbatch --parsable ${s:+-d afterok:$s} \
        -J eullm-knowledge-probe-cpt14 "$L/sbatch_knowledge_probe.slurm")"
fi
# rs-cpt-m14 from step 0, as the rsft plan queued it (8 links + 2 more).
# Waiting or running links only: the link cancelled above stays listed while
# it completes, and on 2026-12-13 made this step say "queued already"
live() { squeue --me -h -n "$1" -t PD,R,CF,S -o %i 2>/dev/null | grep -q .; }
stale_round "$N"
if grep -q "merge + GGUF" "$G/$N/round.txt" 2>/dev/null || live "eullm-s3-$N"; then
    echo "$N: queued already"
else
    mkdir -p "$G/$N"
    # shellcheck disable=SC2086
    j=$(S3_BASE=$C/merged S3_PAIRS="$SNAP $V06" S3_OUT=$G/$N \
        S3_ARGS="--no-format-tokens --max-length 4096 --batch-size 2 --grad-accum 8 --default-system-file $SP" \
        bash "$L/submit_chain.sh" ${s:+--after $s} "$L/sbatch_stage3.slurm" 10 -J "eullm-s3-$N" $G2 |
        awk '/submitted/{id=$3} END{print id}')
    [ -n "$j" ] || { echo "!! $N: the SFT chain was not submitted"; exit 1; }
    echo "$N: SFT last link $j, packaging $(PKG_SBATCH="-p boost_usr_prod $G1" CB_SBATCH="$G2" package "$N" "$C/merged" "$j")"
fi
