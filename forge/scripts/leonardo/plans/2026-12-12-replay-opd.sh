#!/bin/bash
# The recipe's last step from the model that knows most (2026-12-12).
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-12-replay-opd.sh
#
# The knowledge probe (docs/legal-it-experiments.md, section 39) says that
# the OPD keeps most of what a knowledge stage teaches (8B: 52 -> 50 of 422
# probes, 4B: 51 -> 47), and that r2l + LoRA + replay and its GRPO round
# know far the most (76, against the candidate 50 and r2l 38) while they
# answer the practical exam worst (41 against r2l 87): with the text in hand
# they answer from memory. The OPD toward r2l is what brought the candidate
# back to r2l on the product exams (section 25); here it starts from
# r2l-replay-g1, the recipe's 200 steps with two seeds:
#
#   r2l-replay-g1-opd200     OPD toward r2l, 200 steps, seed 0
#   r2l-replay-g1-opd200s1   the same, seed 1
#
# Each is packaged and examined like every round (devbig with and without
# the note, practical, traps, case law, closed book), and one knowledge
# probe job reads both once they are packaged. The question: does the
# practical exam come back toward r2l 87 while the probe stays near 76.
#
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type opd >/dev/null && echo "lanes ok" || exit 1

# the serial partition nodes were down after the incident of 9 December:
# while none of them is up, every CPU step goes to one GPU
sinfo -p lrd_all_serial -h -o %t 2>/dev/null | grep -qE "^(idle|mix|alloc)-?$" || export SERIAL_LIMIT=0

ST=r2l-replay-g1
[ -e "$G/$ST/merged/config.json" ] || [ -s "$G/$ST/gguf/$ST-q4_k_m.gguf" ] ||
    { echo "!! $ST: no merged weights and no GGUF to merge them again from"; exit 1; }

# opd() merges the start again first when the scratch cleanup removed it
for n in "$ST-opd200:--steps 200" "$ST-opd200s1:--steps 200 --seed 1"; do
    echo "${n%%:*}: packaging $(opd "${n%%:*}" "$G/$ST/merged" "$R" "${n#*:}" "")"
done

# the probe, after both packagings (or after merging them again, when the
# cleanup removed them since)
if queued eullm-knowledge-probe-replay-opd; then
    echo "probe: queued already"
elif grep -q ",replay-g1-opd200s1," "$E/knowledge-probe.csv" 2>/dev/null; then
    echo "probe: done already"
else
    M=""; DEPS=""
    for n in "$ST-opd200" "$ST-opd200s1"; do
        j=""
        if [ -e "$G/$n/merged/config.json" ]; then :
        elif [ -s "$G/$n/gguf/$n-q4_k_m.gguf" ]; then j=$(remerge "$n")
        else j=$(pkg_id "$n"); fi
        [ -n "$j" ] && DEPS="$DEPS:$j"
        M="$M ${n#r2l-}=$G/$n/merged"
    done
    echo "probe:$M"
    # shellcheck disable=SC2086
    KP_MODELS="$M" sbatch ${DEPS:+-d afterany$DEPS} -J eullm-knowledge-probe-replay-opd \
        forge/scripts/leonardo/sbatch_knowledge_probe.slurm
fi

sleep 5; squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E "replay|knowledge-probe" | sort | uniq -c
