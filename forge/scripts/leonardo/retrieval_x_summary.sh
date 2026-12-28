#!/bin/bash
# The summary of the retrieval experiment (plans/2026-12-28-retrieval.sh),
# written by the CPU job queued behind its judges, so the morning reads one
# file:
#
#   bash retrieval_x_summary.sh <dir> <practical items> <practical answers dir> \
#       <devbig graded dir> <baseline model> <model>...
#
# 1. The practical answers' requirements checked by program
#    (score_requirements.py): the column testi says, for each condition, how
#    often the texts given held every article an answer needs.
# 2. Per model, every condition against the same model asked again today with
#    the three texts retrieved (k3), on the judge's grades; the round's own
#    answers of the same model come in as one more row, whose difference
#    from k3 is the noise of asking twice.
# 3. Per condition, every model against <baseline model>.
# 4. How many texts each exam added (the "[eval] texts added" lines).
# Counts only: these are development sets, but nothing here prints an answer.
set -u
D=$1 PX=$2 PA=$3 DG=$4 BASE=$5
shift 5
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
S=$REPO/forge/scripts
answers() { ls "$D"/answers-*-q4-"$1"-*.jsonl 2>/dev/null | grep -v "\.graded\.jsonl$"; }
graded() { ls "$D"/answers-"$1"-q4-"$2"-*.graded.jsonl 2>/dev/null; }

echo "== 1. practical: requirements checked by program (testi = all the needed texts given)"
mapfile -t files < <(answers p)
[ "${#files[@]}" -gt 0 ] && python "$S/score_requirements.py" "$PX" "${files[@]}"

for x in p d; do
    case $x in p) what=practical; old=$PA ;; d) what="statute (devbig)"; old=$DG ;; esac
    echo
    echo "== 2$x. $what, each model: every condition against k3 asked again"
    for n in "$BASE" "$@"; do
        mapfile -t files < <(graded "$n" "$x")
        [ "${#files[@]}" -gt 0 ] || { echo "   $n: no graded answers"; continue; }
        [ -s "$old/answers-$n-q4-hyb.graded.jsonl" ] && files+=("$old/answers-$n-q4-hyb.graded.jsonl")
        echo "-- $n"
        python "$S/compare_graded.py" "${files[@]}" --baseline "$n-q4-$x-k3"
    done
    echo
    echo "== 3$x. $what, each condition: every model against $BASE"
    for tag in $(ls "$D"/answers-*-q4-"$x"-*.graded.jsonl 2>/dev/null \
                 | sed -E "s/.*-q4-$x-(.*)\.graded\.jsonl/\1/" | sort -u); do
        files=()
        for n in "$BASE" "$@"; do
            f=$D/answers-$n-q4-$x-$tag.graded.jsonl
            [ -s "$f" ] && files+=("$f")
        done
        [ -s "$D/answers-$BASE-q4-$x-$tag.graded.jsonl" ] || { echo "   $tag: $BASE not graded"; continue; }
        echo "-- $tag"
        python "$S/compare_graded.py" "${files[@]}" --baseline "$BASE-q4-$x-$tag"
    done
done

echo
echo "== 4. texts added beside the retrieved ones, per exam"
grep -H -o "texts added .*" "$REPO"/logs/eullm-rx-*.out 2>/dev/null \
    | sed -E "s|.*/eullm-rx-||; s|-[0-9]+\.out:| |" | sort
