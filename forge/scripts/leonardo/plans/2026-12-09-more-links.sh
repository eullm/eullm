#!/bin/bash
# More links for an SFT lane of the rsft plan (plans/2026-12-09-rsft.sh),
# and its packaging moved behind the new last link.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-09-more-links.sh rs-m14 2
#
# A lane's links were sized before its speed was known. rs-m14's first link
# (2026-12-09) ran 20.5 s a step for 2,912 steps: about 16.6 hours, and eight
# two-hour links give about 15 once each has loaded the 14B and resumed.
# The new links wait on the lane's last one (afterany) with the same base,
# pairs, output and options; a link that finds the adapter written stops at
# once (stage3_sft.py). The packaging waited on the old last link (afterany,
# submit_grpo_round.sh with LINKS=0): it is moved to the new last one, and
# read back.
#
# Once per lane and count: a marker $G/<lane>/more-links-<n> keeps a second
# run from adding them again.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type package >/dev/null && echo "lanes ok" || exit 1
n=${1:?lane name, e.g. rs-m14}
add=${2:?how many links to add}
RD=$WORK/eullm_runs/reasoning
CP=$WORK/eullm_runs/cpt
M14=$WORK/models/Ministral-3-14B-Instruct-2512
SP=$WORK/eullm/forge/model_cards/legal-it-8b/system-prompt.txt
SNAP=$RD/rsft-1209.jsonl
G1="--gres=gpu:1 --cpus-per-task=8 --mem=120G"
G2="--gres=gpu:2 --cpus-per-task=16 --mem=240G"
CAND=r2l-k850-g1-opd200
if [ -z "${V06:-}" ]; then
    c=$(find "$WORK/eullm_runs" -maxdepth 3 -name "*openbook-v06*.jsonl" 2>/dev/null | grep -v -e rejects -e graded -e "\.text\.")
    [ "$(printf "%s\n" "$c" | grep -c .)" = 1 ] && V06=$c
fi
[ -s "${V06:-}" ] || { echo "!! V06=<the openbook-v06 pairs file> names them"; exit 1; }

# the lane as the rsft plan queued it
pairs="$SNAP $V06"; args=""; shape=$G1
case $n in
    rs-cand-s)  base=$G/$CAND/merged; pairs="$SNAP $RD/v06-sample-2500.jsonl" ;;
    rs-r2l)     base=$R ;;
    rs-m14)     base=$M14; shape=$G2; args="--default-system-file $SP" ;;
    rs-cpt-r2l) base=$CP/r2l-k10/merged ;;
    rs-cpt-m14) base=$CP/m14-k10/merged; shape=$G2; args="--default-system-file $SP" ;;
    *) echo "!! $n: not a lane of the rsft plan"; exit 1 ;;
esac

m=$G/$n/more-links-$add
[ -e "$m" ] && { echo "$n: $add links added already ($m)"; exit 0; }
last=$(squeue --me -h -n "eullm-s3-$n" -o %i | sort -n | tail -1)
[ -n "$last" ] || { echo "!! $n: no link queued or running: nothing to extend"; exit 1; }
pkg=$(pkg_id "$n")
[ -n "$pkg" ] || { echo "!! $n: no packaging job in $G/$n/round.txt"; exit 1; }
squeue --me -h -j "$pkg" -t PD -o %i 2>/dev/null | grep -qx "$pkg" ||
    { echo "!! $n: packaging job $pkg is not waiting: not extended"; exit 1; }

# shellcheck disable=SC2086
new=$(S3_BASE=$base S3_PAIRS="$pairs" S3_OUT=$G/$n \
      S3_ARGS="--no-format-tokens --max-length 4096 --batch-size 2 --grad-accum 8 $args" \
      bash "$L/submit_chain.sh" --after-any "$last" "$L/sbatch_stage3.slurm" "$add" -J "eullm-s3-$n" $shape |
      awk '/submitted/{id=$3} END{print id}')
[ -n "$new" ] || { echo "!! $n: the links were not submitted"; exit 1; }
touch "$m"
echo "$n: $add more links after $last, the last $new"
scontrol update JobId="$pkg" Dependency="afterany:$new"
dep=$(squeue --me -h -j "$pkg" -o %E)
case "$dep" in
    *"$new"*) echo "$n: packaging $pkg now waits on $new ($dep)" ;;
    *) echo "!! $n: packaging $pkg still waits on $dep: send this output" ;;
esac
squeue --me -h -n "eullm-s3-$n" -o "%i %b %T %E"
