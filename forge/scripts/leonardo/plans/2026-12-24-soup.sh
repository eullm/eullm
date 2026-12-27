#!/bin/bash
# 24 December 2026: method M4 of docs/research/metodi-2026-12.md, the mean of
# two seeds' weights (a model soup).
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-24-soup.sh
#
# Two seeds of one recipe differ on the practical exam by as much as the
# recipes we compare: the CPT 8B after its OPD 80 and 69 of 145, the CPT 14B
# 88 and 85 (experiments log, section 45). The mean of the weights of models
# fine-tuned from one start is itself a model, often steadier than either.
# Both pairs here share their start: each OPD seed was trained from the same
# CPT model. average_models.py takes the mean on the CPU, one tensor at a
# time, and the soup is then sat like an untrained model (lanes.sh,
# baseline): its GGUF, the round's exams (devbig with and without the note,
# practical, traps, case law), the closed book, the practical exam with one
# duration changed, and the knowledge probe, all beside its two seeds.
#
#   cpt-m14-k10-opd200-soup   cpt-m14-k10-opd200 + cpt-m14-k10-opd200s1
#   cpt-r2l-k10-opd200-soup   cpt-r2l-k10-opd200 + cpt-r2l-k10-opd200s1
#
# A seed whose merged weights the scratch's cleanup removed is merged again
# first (remerge). The soups go to $WORK/eullm_runs/soup, not the scratch
# (87% full on 23-12). The 8B's averaging is serial work. The 14B's is not:
# on 23-12 it ran out of the serial partition's 30 GB (OUT_OF_MEMORY, with its
# packaging, exams and judges behind it; why is not established, the shard
# sizes or the files read through memory maps), so it takes a GPU node's
# 120 GB for two hours, as the 14B's merges and packaging do. Run again, the plan queues
# only what is missing: the 14B's soup and what follows it.
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type baseline remerge pcf_exam >/dev/null && echo "lanes ok" || exit 1

G1="--gres=gpu:1 --cpus-per-task=8 --mem=120G"
G2="--gres=gpu:2 --cpus-per-task=16 --mem=240G"
T14=$WORK/eullm_runs/cpt/m14-k10/merged
SOUP=$WORK/eullm_runs/soup
[ -e "$R/config.json" ] || { echo "!! no r2l at $R (the 8B's tokenizer)"; exit 1; }
[ -e "$T14/config.json" ] || { echo "!! no CPT 14B at $T14 (the 14B's tokenizer)"; exit 1; }
mkdir -p "$SOUP"
SOUP_JOBS=""

# soup <name> <tokenizer> <seed 0> <seed 1> [big]: the mean of the two, then
# its packaging and exams; "big" puts the merges and the packaging on a GPU
soup() {
    local n=$1 tok=$2 a=$3 b=$4 big=${5:-} out=$SOUP/$1 deps="" j x pq
    for x in "$a" "$b"; do
        [ -s "$G/$x/gguf/$x-q4_k_m.gguf" ] || { echo "!! $n: $x is not packaged"; return 1; }
        # the soup written, its seeds' weights are not needed again
        [ -e "$out/config.json" ] && continue
        # held until the averaging job has written the soup: the scratch's
        # cleanup (submit_grpo_round.sh) removes no weights with a hold-* beside
        # them. On 26-12 the night plan's rounds removed both seeds of the 14B
        # from under the queued averaging job ("no config.json").
        printf '%s\n' "$n" > "$G/$x/hold-$n"
        j=$(PKG_SBATCH=${big:+-p boost_usr_prod $G1} remerge "$x") || return 1
        [ -n "$j" ] && deps="$deps:$j" && echo "$n: $x merged again first (job $j)"
    done
    j=""
    if [ -e "$out/config.json" ]; then
        echo "$n: averaged already"
    elif queued "eullm-soup-$n"; then
        j=$(squeue --me -h -n "eullm-soup-$n" -o %i | tail -1)
        echo "$n: averaging queued already (job $j)"
    else
        local where t=01:00:00
        if [ -n "$big" ]; then where="-p boost_usr_prod $G1" t=02:00:00; else where=$(cpu_part); fi
        # shellcheck disable=SC2086
        j=$(sbatch --parsable $where -t $t ${deps:+-d afterok$deps} -J "eullm-soup-$n" \
            -o "$SOUP/$n-%j.out" \
            --wrap "source $L/env.sh && python $WORK/eullm/forge/scripts/average_models.py $out $G/$a/merged $G/$b/merged && rm -f $G/$a/hold-$n $G/$b/hold-$n") ||
            return 1
        echo "$n: averaging job $j"
    fi
    [ -n "$j" ] && SOUP_JOBS="$SOUP_JOBS:$j"
    if [ -n "$big" ]; then
        PKG_SBATCH="-p boost_usr_prod $G1" CB_SBATCH="$G2" B_AFTER=$j baseline "$n" "$out" || return 1
    else
        B_AFTER=$j baseline "$n" "$out" || return 1
    fi
    pq=$(awk "/exams only, after packaging job/{print \$NF}" "$G/$n/round.txt" 2>/dev/null | tail -1)
    pcf_exam "$n" "$tok" "$pq"
}

soup cpt-m14-k10-opd200-soup "$T14" cpt-m14-k10-opd200 cpt-m14-k10-opd200s1 big || exit 1
soup cpt-r2l-k10-opd200-soup "$R" cpt-r2l-k10-opd200 cpt-r2l-k10-opd200s1 || exit 1

# the knowledge probe of both soups, once their weights are written
if grep -q ",soup8-cpt," "$E/knowledge-probe.csv" 2>/dev/null; then
    echo "knowledge probe of the soups: done already"
elif queued eullm-knowledge-probe-soup; then
    echo "knowledge probe of the soups: queued already"
else
    echo "knowledge probe of the soups: job $(KP_MODELS="soup14-cpt=$SOUP/cpt-m14-k10-opd200-soup soup8-cpt=$SOUP/cpt-r2l-k10-opd200-soup" \
        sbatch --parsable ${SOUP_JOBS:+-d afterok$SOUP_JOBS} -J eullm-knowledge-probe-soup \
        "$L/sbatch_knowledge_probe.slurm")"
fi

sleep 5; squeue --me -h -o "%j %T" | grep -E -- "-soup|soup-" | sed "s/-[0-9]*$//" | sort | uniq -c
