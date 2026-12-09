#!/bin/bash
# The reasoning SFT (2026-12-09), step 2 of docs/cineca/stato-2026-12-09.md,
# tried now on the models we have instead of waiting for the CPT to end, so
# that by the time the CPT models are ready we know whether the step works,
# and with the GPUs at 6 of the 18-19 the pace asks for.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-09-rsft.sh
#
# The data, fixed once: every reasoning pair written so far (pratica-sft-a,
# -c, -d-s0..2, -e-s0..2: Gemma 4 31B solving practical questions, kept when
# the judge grades them right), snapshotted into rsft-1209.jsonl, plus the
# open-book pairs v06. The same file for every lane, so the lanes compare
# with each other: pairs written later go to a later round, not into these.
#
# The lanes (stage3_sft.py, LoRA rank 32, lr 2e-4, 2 epochs, the v06 recipe;
# --max-length 4096 because a practical prompt carries three texts of up to
# 3,000 characters, and at 2048 most pairs would be dropped as too long):
#   rs-cand-s    the 8B candidate r2l-k850-g1-opd200: does the step close its
#                gap on the practical exam (41 of 70 against r2l's 48)? A SHORT
#                SFT: the reasoning pairs and 2,500 rows of v06 drawn once
#                (v06-sample-2500.jsonl), about 600 steps. The long one first
#                queued (rs-cand, 23,000 rows, about 2,900 steps) is cancelled:
#                a long SFT on a model GRPO and OPD have shaped undoes them
#                (experiments log, section 6: 6,007 steps took devbig from 437
#                to 415), and a loss there would hide what the reasoning does
#   rs-r2l       r2l, the CPT's starting point: the control of rs-cpt-r2l
#   rs-m14       Ministral-3-14B-Instruct untrained: the control of rs-cpt-m14,
#                and whether the 14B's practical 46 of 145 moves
#   rs-cpt-r2l   behind the 8B CPT chain (cpt-r2l-k10), on its merged weights
#   rs-cpt-m14   behind the 14B CPT chain (cpt-m14-k10)
# Each is packaged and sits the round's exams and the closed book.
#
# Behind them, so that the GPUs have work while these train: the reasoning
# pairs of seeds 3 and 4 resumed if their chains ran out of links with
# questions left (counted by practical_sft.py itself, --count-only), and new
# questions from seeds 5 and 6 (lanes f and g), for the round after this one.
#
# Idempotent: what is queued or done is not sent again.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type package >/dev/null && echo "lanes ok" || exit 1
RD=$WORK/eullm_runs/reasoning
CP=$WORK/eullm_runs/cpt
GM=$F/models/gemma-4-31b-gguf/gemma-4-31B-it-Q8_0.gguf
M14=$WORK/models/Ministral-3-14B-Instruct-2512
CAND=r2l-k850-g1-opd200
SP=$WORK/eullm/forge/model_cards/legal-it-8b/system-prompt.txt
[ -s "$GM" ] || { echo "!! no Gemma 4 31B GGUF at $GM"; exit 1; }
[ -f "$M14/config.json" ] || { echo "!! no Ministral-3-14B at $M14"; exit 1; }
[ -s "$SP" ] || { echo "!! no system prompt at $SP"; exit 1; }
grep -q "count-only" forge/scripts/practical_sft.py || { echo "!! git pull first: practical_sft.py has no --count-only"; exit 1; }
grep -q "def combine_pairs" forge/scripts/stage3_sft.py || { echo "!! git pull first: stage3_sft.py has no combine_pairs"; exit 1; }

# the open-book pairs v06, as the A1 plan finds them
if [ -z "${V06:-}" ]; then
    c=$(find "$WORK/eullm_runs" -maxdepth 3 -name "*openbook-v06*.jsonl" 2>/dev/null | grep -v -e rejects -e graded -e "\.text\.")
    [ "$(printf "%s\n" "$c" | grep -c .)" = 1 ] && V06=$c
fi
if [ ! -s "${V06:-}" ]; then
    echo "!! V06=<the openbook-v06 pairs file> names them; files that may be it:"
    find "$WORK/eullm_runs" -maxdepth 3 -name "*v06*.jsonl" 2>/dev/null | grep -v -e rejects -e graded | head
    exit 1
fi

# 0. the snapshot of the reasoning pairs, once
SNAP=$RD/rsft-1209.jsonl
if [ ! -s "$SNAP" ]; then
    # shellcheck disable=SC2086
    python3 -c '
import json, sys
kept = bad = 0
with open(sys.argv[1], "w", encoding="utf-8") as out:
    for p in sys.argv[2:]:
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    bad += 1
                    continue
                if r.get("instruction") and r.get("output"):
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
                    kept += 1
print(f"snapshot: {kept} reasoning pairs from {len(sys.argv) - 2} files, {bad} unreadable lines left out")
' "$SNAP" $(ls "$RD"/pratica-sft-?.jsonl "$RD"/pratica-sft-?-s?.jsonl 2>/dev/null) || { rm -f "$SNAP"; exit 1; }
fi
echo "pairs: $(wc -l < "$SNAP") reasoning ($SNAP) + $(wc -l < "$V06") open-book ($V06)"

# one lane: the SFT chain on <base> after <after> (afterok; "any:<id>" for
# afterany), then its packaging, exams and closed book
lane() {  # name base after links sbatch-shape s3-args
    local n=$1 base=$2 after=$3 links=$4 shape=$5 args=$6 j dep
    stale_round "$n"
    grep -q "merge + GGUF" "$G/$n/round.txt" 2>/dev/null && { echo "$n: packaged or queued already"; return 0; }
    mkdir -p "$G/$n"
    if [ -e "$G/$n/adapter/adapter_config.json" ]; then
        j=$(sbatch --parsable -p boost_usr_prod --gres=gpu:1 -c 8 --mem=120G -t 00:01:00 -J "eullm-ready-$n" --wrap true)
    elif queued "eullm-s3-$n"; then
        j=$(squeue --me -h -n "eullm-s3-$n" -o %i | sort -n | tail -1)
    else
        case "$after" in any:*) dep="--after-any ${after#any:}" ;; "") dep="" ;; *) dep="--after $after" ;; esac
        # shellcheck disable=SC2086
        j=$(S3_BASE=$base S3_PAIRS="${LANE_PAIRS:-$SNAP $V06}" S3_OUT=$G/$n \
            S3_ARGS="--no-format-tokens --max-length 4096 --batch-size 2 --grad-accum 8 $args" \
            bash "$L/submit_chain.sh" $dep "$L/sbatch_stage3.slurm" "$links" -J "eullm-s3-$n" $shape |
            awk '/submitted/{id=$3} END{print id}')
        [ -n "$j" ] || { echo "!! $n: the SFT chain was not submitted"; return 1; }
    fi
    package "$n" "$base" "$j" | sed "s/^/$n: SFT last link $j, packaging /"
}
G1="--gres=gpu:1 --cpus-per-task=8 --mem=120G"
G2="--gres=gpu:2 --cpus-per-task=16 --mem=240G"

# 1. now: the candidate (merged again first if the cleanup removed it), r2l, the 14B
# the long SFT of the candidate, queued at first: cancelled with its packaging,
# its exams and what waits on them (the closed book, the judges), once
cancel_lane() {  # name
    local n=$1 ids dep j
    ids=$(squeue --me -h -n "eullm-s3-$n,eullm-package-$n,eullm-exam-$n,eullm-ready-$n" -o %i | tr "\n" " ")
    for _ in 1 2 3; do
        for j in $ids; do
            dep=$(squeue --me -h -o "%i %E" | awk -v j="$j" 'index($2, j) {print $1}')
            ids="$ids $dep"
        done
        ids=$(echo $ids | tr " " "\n" | sort -u | tr "\n" " ")
    done
    # shellcheck disable=SC2086
    [ -n "$(echo $ids)" ] && scancel $ids && echo "$n: cancelled ($(echo $ids | wc -w) jobs)"
    [ -f "$G/$n/round.txt" ] && mv "$G/$n/round.txt" "$G/$n/round.txt.cancelled"
    return 0
}
[ -e "$G/rs-cand/CANCELLED" ] || { cancel_lane rs-cand; mkdir -p "$G/rs-cand"; touch "$G/rs-cand/CANCELLED"; }
V06S=$RD/v06-sample-2500.jsonl
if [ ! -s "$V06S" ]; then
    python3 -c '
import random, sys
with open(sys.argv[1], encoding="utf-8") as f:
    rows = [x for x in f if x.strip()]
keep = random.Random(1209).sample(rows, 2500)
with open(sys.argv[2], "w", encoding="utf-8") as out:
    out.writelines(x if x.endswith("\n") else x + "\n" for x in keep)
print(f"v06 sample: 2500 of {len(rows)} rows")
' "$V06" "$V06S" || { rm -f "$V06S"; exit 1; }
fi
a=$(after_pkg "$CAND") || exit 1
LANE_PAIRS="$SNAP $V06S" lane rs-cand-s "$G/$CAND/merged" "$a" 3 "$G1" ""
lane rs-r2l "$R" "" 6 "$G1" ""
PKG_SBATCH="-p boost_usr_prod --gres=gpu:1 -c 8 --mem=120G" CB_SBATCH="$G2" \
    lane rs-m14 "$M14" "" 8 "$G2" "--default-system-file $SP"

# 2. behind the CPT chains, on their merged weights (afterany: the last link
#    may end on its wall time; the SFT stops at once if there is no model)
cpt_after() { squeue --me -h -n "eullm-cpt-$1" -o %i | sort -n | tail -1; }
for x in r2l-k10:rs-cpt-r2l m14-k10:rs-cpt-m14; do
    c=${x%%:*}; n=${x#*:}; l=$(cpt_after "$c")
    if [ -z "$l" ] && [ ! -e "$CP/$c/DONE" ]; then echo "!! $n: cpt-$c neither queued nor done: not queued"; continue; fi
    if [ "$n" = rs-cpt-m14 ]; then
        PKG_SBATCH="-p boost_usr_prod --gres=gpu:1 -c 8 --mem=120G" CB_SBATCH="$G2" \
            lane "$n" "$CP/$c/merged" "${l:+any:$l}" 8 "$G2" "--default-system-file $SP"
    else
        lane "$n" "$CP/$c/merged" "${l:+any:$l}" 6 "$G1" ""
    fi
done

# 3. the reasoning pairs: seeds 3 and 4 resumed where questions are left,
#    seeds 5 and 6 new (questions first, three shard chains behind each).
#    Their questions started on three GPUs before plans/2026-12-09-two-gpu.sh
#    could move them, so lanes f and g keep three shards: a second run with
#    six queued shards 3-5, which hold the same questions as shards 0-2
#    (crc32 % 6 in 3..5 is crc32 % 3 in 0..2); plans/2026-12-09-fg-fix.sh
#    cancelled them. A lane's shard count never changes once it is queued
psft() {  # lane seed [shards]
    local x=$1 seed=$2 n=${3:-3} p pp="" k o left have
    p=$RD/prompts-practical-g31-s$seed.jsonl
    # the shards already queued or written fix the lane's count
    have=$({ squeue --me -h -o %j | sed -n "s/^eullm-psft-$x-s\([0-9]*\)$/\1/p"
             find "$RD" -maxdepth 1 -name "pratica-sft-$x-s*.jsonl" | sed -n "s/.*-s\([0-9]*\)\.jsonl$/\1/p"
           } | sort -n | tail -1)
    if [ -n "$have" ] && [ "$((have + 1))" != "$n" ]; then
        echo "!! psft-$x: shards 0-$have queued or written, not $n: left as it is"; return 0
    fi
    if [ ! -s "$p" ]; then
        if queued "eullm-pp-g31-s$seed"; then
            pp=$(squeue --me -h -n "eullm-pp-g31-s$seed" -o %i | sort -n | tail -1)
        else
            pp=$(PP_TEACHER=$GM PP_OUT=$p PP_ARGS="--per-code 300 --seed $seed" \
                bash "$L/submit_chain.sh" "$L/sbatch_practical_prompts.slurm" 2 \
                -J "eullm-pp-g31-s$seed" | awk '/submitted/{id=$3} END{print id}')
        fi
        echo "psft-$x: new questions, seed $seed, last link $pp"
    fi
    for k in $(seq 0 $((n - 1))); do
        o=$RD/pratica-sft-$x-s$k.jsonl
        if queued "eullm-psft-$x-s$k"; then echo "psft-$x-s$k: queued already"; continue; fi
        if [ -z "$pp" ]; then
            left=$(python3 forge/scripts/practical_sft.py --prompts "$p" --out "$o" --shard "$k/$n" --count-only |
                sed -n "s/.*, \([0-9,]*\) to do.*/\1/p" | tr -d ,)
            echo "psft-$x-s$k: ${left:-?} questions left"
            [ "${left:-1}" = 0 ] && continue
        fi
        PS_PROMPTS=$p PS_OUT=$o PS_TEACHER=$GM PS_ARGS="--shard $k/$n" \
            bash "$L/submit_chain.sh" ${pp:+--after $pp} "$L/sbatch_practical_sft.slurm" 4 \
            -J "eullm-psft-$x-s$k" | tail -1
    done
}
psft d 3
psft e 4
psft f 5
psft g 6

sleep 10; lanes_status | sed -n 1,4p
squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E "s3-rs|rs-|psft|pp-g31|cpt" | sort | uniq -c
