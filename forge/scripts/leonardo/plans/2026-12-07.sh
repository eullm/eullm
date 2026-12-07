#!/bin/bash
# Monday 2026-12-07: the Qwen4-35B-A3B teacher pilot judged like the others.
# Its rows (200 articles a style, teacher-pilot/qwen4/) go through the same
# three checkers as Gemma's and Mistral Large 4's (verify_rewrites.py:
# Gemma 4 31B, Qwen3.8-Flash-Next, gpt-oss-120b, three GPUs each), and a last
# job writes the report itself, twice: judged by Flash-Next and gpt-oss only,
# the pair Gemma was judged by (7% and 6% of its rows flagged by both), and
# by all three.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-07.sh
#
# The report lands in teacher-pilot/qwen4-check/report.txt. Idempotent: a
# checker already queued or whose verdicts are written is not sent again.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && echo "lanes ok" || exit 1
P=$WORK/eullm_runs/teacher-pilot; D=$P/qwen4-check
GM=$F/models/gemma-4-31b-gguf/gemma-4-31B-it-Q8_0.gguf
GOSS=$F/models/gpt-oss-120b-gguf/gpt-oss-120b-MXFP4.gguf
FN=$F/models/qwen3.8-flash-next-ud-q4_k_xl/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
ls "$GM" "$GOSS" "$FN" >/dev/null || { echo "!! a checker GGUF is missing"; exit 1; }
for s in caso spiegazione; do
    [ -s "$P/qwen4/rewrites-$s.jsonl" ] || { echo "!! no Qwen4 rows for $s"; exit 1; }
done
mkdir -p "$D"
prep=""
if [ ! -s "$D/items.jsonl" ] && ! queued eullm-pilot-q4prep; then
    prep=$(sbatch --parsable -p boost_usr_prod --gres=gpu:1 -c 8 --mem=60G -t 00:30:00 -J eullm-pilot-q4prep \
        -o "$D/prep-%j.out" --wrap "cd $WORK/eullm && for s in caso spiegazione; do cp $P/qwen4/rewrites-\$s.jsonl $D/qwen4-\$s.jsonl; done && python forge/scripts/verify_rewrites.py prepare --all --norms $WORK/norms/legislazione_*.chunks.jsonl --rows $D/qwen4-*.jsonl --out $D/items.jsonl")
    echo "preparation: $prep"
fi
ends=""
for c in "gemma4-31b:$GM:0,1,2" "flashnext:$FN:0+1+2" "gpt-oss-120b:$GOSS:0+1+2"; do
    IFS=: read -r lab ck gp <<< "$c"
    if queued "eullm-pilot-q4chk-$lab"; then
        id=$(squeue --me -h -n "eullm-pilot-q4chk-$lab" -o %i | sort -n | tail -1)
    elif [ -s "$D/verdicts-$lab.jsonl" ]; then
        echo "$lab: verdicts written already"; continue
    else
        id=$(VR_ITEMS=$D/items.jsonl VR_CHECKER=$ck VR_LABEL=$lab VR_GPUS=$gp \
            bash "$L/submit_chain.sh" ${prep:+--after $prep} "$L/sbatch_verify_rewrites.slurm" 2 \
            -J "eullm-pilot-q4chk-$lab" | awk '/submitted/{id=$3} END{print id}')
    fi
    echo "$lab: last link $id"; ends="$ends${id:+:$id}"
done
if ! queued eullm-pilot-q4report; then
    sbatch -p boost_usr_prod --gres=gpu:1 -c 8 --mem=30G -t 00:15:00 -J eullm-pilot-q4report \
        -o "$D/report-%j.out" ${ends:+-d afterany$ends} --wrap "cd $WORK/eullm && { echo == judged by flashnext and gpt-oss, as Gemma; python forge/scripts/teacher_pilot.py report --items $D/items.jsonl $D/verdicts-flashnext.jsonl $D/verdicts-gpt-oss-120b.jsonl; echo; echo == judged by all three; python forge/scripts/teacher_pilot.py report --items $D/items.jsonl $D/verdicts-*.jsonl; } > $D/report.txt 2>&1; cat $D/report.txt"
fi
squeue --me -h -o "%j" | grep -E "pilot-q4" | sort | uniq -c
