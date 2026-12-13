#!/bin/bash
# The night of 13-14 December 2026: the OPD toward r2l on the two models that
# know the statutes but answer badly, and the knowledge probe on what was
# trained since.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-13-night.sh
#
# 1  The CPT 8B (cpt-r2l-k10) knows 74% of the probe (r2l 38, the replay
#    model 76) and refuses with the texts in hand (devbig 132 of 472). The
#    OPD toward r2l took the replay model from a practical exam of 41 to 72
#    while keeping its 76 (experiments log, section 40): the same 200 steps
#    from the CPT 8B, seeds 0 and 1. rs-cpt-r2l (the reasoning SFT on it,
#    queued already) is the other way back to the texts.
# 2  The replay OPD again from its seed 0 (r2l-replay-g1-opd200: devbig 444,
#    practical 72, probe 74), 200 more steps toward r2l: does the practical
#    come nearer to the candidate's 82 while the probe holds. Named opd400:
#    two runs of 200, the learning-rate schedule started again for the second.
# 3  The knowledge probe: one job on the SFT lanes once they are packaged
#    (rs-r2l, rs-m14, rs-cand-s, rs-cpt-r2l), one on the three OPDs above.
#
# 200 OPD steps fit one two-hour link (12-12: five of six links found
# nothing left to do, and each still waited in the queue): two links each.
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type opd >/dev/null && echo "lanes ok" || exit 1
sinfo -p lrd_all_serial -h -o %t 2>/dev/null | grep -qE "^(idle|mix|alloc)-?$" || export SERIAL_LIMIT=0

CS=$WORK/eullm_runs/cpt/r2l-k10/merged
[ -e "$CS/config.json" ] || { echo "!! no CPT 8B at $CS"; exit 1; }
RO=r2l-replay-g1-opd200
[ -e "$G/$RO/merged/config.json" ] || [ -s "$G/$RO/gguf/$RO-q4_k_m.gguf" ] ||
    { echo "!! $RO: no merged weights and no GGUF to merge them again from"; exit 1; }

# 1-2. the OPDs
for n in "cpt-r2l-k10-opd200|$CS|--steps 200" "cpt-r2l-k10-opd200s1|$CS|--steps 200 --seed 1" \
         "r2l-replay-g1-opd400|$G/$RO/merged|--steps 200"; do
    IFS="|" read -r m st args <<< "$n"
    echo "$m: packaging $(OPD_LINKS=2 opd "$m" "$st" "$R" "$args" "")"
done

# 3. the probes: one job a group, after the packagings it reads (or after
#    merging them again, when the scratch's cleanup removed them since)
probe() {  # job-name last-label label=round...
    local job=$1 last=$2 M="" DEPS="" x l n j; shift 2
    if queued "$job"; then echo "$job: queued already"; return 0; fi
    if grep -q ",$last," "$E/knowledge-probe.csv" 2>/dev/null; then echo "$job: done already"; return 0; fi
    for x in "$@"; do
        l=${x%%=*}; n=${x#*=}; j=""
        if [ -e "$G/$n/merged/config.json" ]; then :
        elif [ -s "$G/$n/gguf/$n-q4_k_m.gguf" ]; then j=$(remerge "$n")
        else j=$(pkg_id "$n"); fi
        if [ -z "$j" ] && [ ! -e "$G/$n/merged/config.json" ]; then
            echo "!! $job: $n neither merged nor queued: left out"; continue
        fi
        [ -n "$j" ] && DEPS="$DEPS:$j"
        M="$M $l=$G/$n/merged"
    done
    [ -n "$M" ] || return 0
    # shellcheck disable=SC2086
    echo "$job:$M, job $(KP_MODELS="$M" sbatch --parsable ${DEPS:+-d afterany$DEPS} -J "$job" \
        "$L/sbatch_knowledge_probe.slurm")"
}
probe eullm-knowledge-probe-rsft rs-cpt-r2l \
    rs-r2l=rs-r2l rs-m14=rs-m14 rs-cand-s=rs-cand-s rs-cpt-r2l=rs-cpt-r2l
probe eullm-knowledge-probe-opd-night replay-g1-opd400 \
    cpt-k10-opd200=cpt-r2l-k10-opd200 cpt-k10-opd200s1=cpt-r2l-k10-opd200s1 \
    replay-g1-opd400=r2l-replay-g1-opd400

sleep 5; squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E "opd|knowledge-probe" | sort | uniq -c
