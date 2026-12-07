#!/bin/bash
# C3 of the Fast Lane (docs/cineca/fastlane-plan.md, "the student matrix"),
# started on 2026-12-07: the candidate's recipe, unchanged, on every student
# and on the knowledge adapter's size, so that the report can say which
# student and which setting the hours buy, all on one corpus and one exam set.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-07-c3.sh
#
# The recipe (r2l-k850-g1-opd200, the clean candidate): a knowledge LoRA on
# k8 (Gemma 4 31B's rows only, clean; its file list read from k8-r2l's own
# run), merged at scale 0.5; one GRPO round of 750 steps (judge reward);
# OPD of 200 steps with the student's own starting model as teacher, two
# seeds; every stage packaged and examined (devbig with and without the
# note, practical, traps, closed book).
#
#   students  4B  jpn17 (Qwen3.5-4B line)       on k8: is k8-jpn17 there? used whole
#             8B  r2l (Ministral 8B line)       r2l-k850 exists: the matrix's anchor
#             9B  jp2-q35-9b (Qwen3.5-9B line)  new
#   size      8B with LoRA rank 32 and 256 instead of the default sizing (about
#             150 for the 0.41B parameters of the n-gram table it matches)
#   (the 30B joins when A1 has answered whether it reads at all)
#
# Five lanes side by side, each a chain of its own: 1-3 GPUs each at a time,
# 10-15 GPUs together for two to three days. Idempotent: run again, it queues
# only what is missing or what fell.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type stale_round >/dev/null && echo "lanes ok" || exit 1
P7=$G/prompts-r2q-steps-8b-p7.jsonl; P4=$G/prompts-jpn19-q35-4b-p7.jsonl; [ -s "$P4" ] || P4=$P7
[ -s "$P7" ] || { echo "!! no GRPO prompts at $P7"; exit 1; }
K8=$(python3 -c "import json,sys; print(\" \".join(json.load(open(sys.argv[1], encoding=\"utf-8\"))[\"data\"]))" \
    "$A/k8-r2l/rows-1024.json" 2>/dev/null)
[ -n "$K8" ] || { echo "!! the k8 corpus list: no $A/k8-r2l/rows-1024.json"; exit 1; }
# shellcheck disable=SC2086
ls $K8 >/dev/null || { echo "!! a k8 file is missing"; exit 1; }
echo "k8: $(echo "$K8" | wc -w) files"

# 9B: knowledge on jp2-q35-9b (merged again first if the scratch removed it)
S9=$G/jp2-q35-9b/merged
a=$(after_pkg jp2-q35-9b)
# packaged under an older name, or never: merged again from its adapter and start
[ -e "$S9/config.json" ] || [ -n "$a" ] || a=$(remerge jp2-q35-9b)
# it also teaches the 9B's OPD, days later: a round with no GGUF whose start
# it is keeps the scratch's cleanup (prune_merged) off its merged weights
mkdir -p "$G/keep-jp2-q35-9b" && readlink -f "$S9" > "$G/keep-jp2-q35-9b/start"
if [ -e "$S9/config.json" ] || [ -n "$a" ]; then
    k=$(KN_AFTER=$a knowledge k8-q9 "$S9" 30 "$K8" "--epochs 3 --lr 1e-4")
    recipe q9-k850 "$A/k8-q9/adapter" "$S9" "$P7" "$S9" 200 "$k"
else
    echo "!! 9B: no jp2-q35-9b weights and nothing to merge them from"
fi

# 4B: jpn17 on the same corpus
if [ -d "$A/k8-jpn17" ]; then k=""; else k=$(knowledge k8-jpn17 "$S4" 30 "$K8" "--epochs 3 --lr 1e-4"); fi
recipe jpn17-k850 "$A/k8-jpn17/adapter" "$S4" "$P4" "$S4" 200 "$k"

# 8B: the adapter's size
for r in 32 256; do
    k=$(knowledge "k8-r2l-r$r" "$R" 30 "$K8" "--epochs 3 --lr 1e-4 --lora-rank $r")
    recipe "r2l-k850r$r" "$A/k8-r2l-r$r/adapter" "$R" "$P7" "$R" 200 "$k"
done

sleep 15; lanes_status | sed -n 4p
squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E "q9|k8-|k850" | sort | uniq -c
