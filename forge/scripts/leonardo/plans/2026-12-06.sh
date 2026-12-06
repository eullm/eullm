#!/bin/bash
# Sunday 2026-12-06: the 8B lanes have all ended; what is left in the queue is
# the 30B's knowledge (three variants, ~6-14 hours left; k11-q30 ~32 hours).
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-06.sh
#
# 1  the Qwen4-35B-A3B teacher pilot, which did not start: the download ended
#    after the llama.cpp build, and sbatch refused afterok on a job Slurm had
#    already forgotten ("Job dependency problem"); the build is there
#    (build-cuda sees the GPU), so it is submitted with no dependency
# 2  each 30B knowledge run packaged once its chain ends, like q30-k10: the
#    adapter at scale 0.5 merged and quantized on a GPU node, then the
#    round's exams from the GGUF and the closed book on two GPUs, so the
#    three variants and k11 are compared on the same exams as q30-k10
# 3  OPD on the 30B, two seeds, r2l teaching: q30-k10 after the knowledge
#    alone loses 7:37 on devbig, as the 8B stages before OPD do
#
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type stale_round >/dev/null && echo "lanes ok" || exit 1

# 1. il pilota di Qwen4 come teacher, come quello di Gemma: una corsa per
#    stile, i primi 200 articoli, in <teacher-pilot>/qwen4/rewrites-<stile>.jsonl
#    (la prima prova, con i due stili insieme, ne ha scritti 200 in tutto)
Q4=/leonardo_scratch/fast/AIFAC_F02_1400/gguf/qwen4-35b-a3b/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf
TP=${TP:-$(find "$WORK/eullm_runs" -maxdepth 3 -type d -name teacher-pilot 2>/dev/null | head -1)}
if [ -z "$TP" ] || [ ! -d "$TP/gemma" ]; then
    echo "!! no teacher-pilot directory with gemma/ in it under $WORK/eullm_runs: TP=<dir> names it"
elif [ ! -s "$Q4" ] || [ ! -x "$WORK/llama.cpp-latest/build-cuda/bin/llama-server" ]; then
    echo "!! pilot-qwen4: no GGUF at $Q4 or no llama-server in llama.cpp-latest"
else
    mkdir -p "$TP/qwen4"
    for st in caso spiegazione; do
        f=$TP/qwen4/rewrites-$st.jsonl
        if queued "eullm-pilot-qwen4-$st"; then echo "pilot-qwen4-$st: queued already"; continue; fi
        [ -s "$f" ] && [ "$(wc -l < "$f")" -ge 150 ] && { echo "pilot-qwen4-$st: $(wc -l < "$f") rows already"; continue; }
        LCPP_DIR=$WORK/llama.cpp-latest LR_TEACHER=$Q4 LR_OUT=$f \
        LR_ARGS="--styles $st --limit 200 --teacher qwen4-35b --parallel 16 --ctx 3072" \
            sbatch --gres=gpu:1 --cpus-per-task=8 --mem=120G -J "eullm-pilot-qwen4-$st" "$L/sbatch_law_rewrites.slurm"
    done
fi

# 2. ogni conoscenza del 30B impacchettata quando la sua catena finisce
M=$(find "$F/models" -maxdepth 5 -name config.json -ipath "*30b-a3b-instruct-2507*" 2>/dev/null |
    grep -v -e eullm_runs -e checkpoint | head -1)
M=${M%/config.json}
[ -f "$M/config.json" ] || { echo "!! no Qwen3-30B-A3B-Instruct-2507 weights"; exit 1; }
for k in k10-q30-r64 k10-q30-lr2 k10-q30-s1 k11-q30; do
    case $k in k11-q30) n=q30-k11 ;; *) n=q30-k10-${k#k10-q30-} ;; esac
    stale_round "$n"
    grep -q "merge + GGUF" "$G/$n/round.txt" 2>/dev/null && { echo "$n: packaged or queued already"; continue; }
    last=$(squeue --me -h -n "eullm-$k" -o %i | sort -n | tail -1)
    [ -n "$last" ] || [ -e "$A/$k/DONE" ] || { echo "!! $k: neither queued nor done, not packaged"; continue; }
    s=$(scale_job "$n" "$A/$k/adapter" 0.5 "$last")
    [ -n "$s" ] || { echo "!! $n: the scaling job was not submitted"; continue; }
    NO_CDS=1 PKG_SBATCH="-p boost_usr_prod --gres=gpu:1 -c 8 --mem=120G" \
    CB_SBATCH="--gres=gpu:2 --cpus-per-task=16 --mem=240G" package "$n" "$M" "$s" | sed "s/^/$n: packaging /"
done
# 3. l'OPD sul 30B, due semi: r2l insegna il suo modo di rispondere a libro
#    aperto a q30-k10, che dopo la sola conoscenza perde 7:37 su devbig come
#    gli 8B prima dell'OPD (r2l-k1150 5:24); lo studente su due GPU, r2l
#    sulla terza (opd_train.py --student-device 0,1)
P30="-p boost_usr_prod --gres=gpu:1 -c 8 --mem=120G"
if [ -s "$G/q30-k10/gguf/q30-k10-q4_k_m.gguf" ]; then
    a=$(PKG_SBATCH=$P30 after_pkg q30-k10)
    for sd in 0 1; do
        m=q30-k10-opd200; [ "$sd" = 0 ] || m=q30-k10-opd200s$sd
        OPD_SBATCH="--gres=gpu:3 --cpus-per-task=24 --mem=340G" OPD_STUDENT_GPUS=2 OPD_LINKS=10 \
        NO_CDS=1 PKG_SBATCH=$P30 CB_SBATCH="--gres=gpu:2 --cpus-per-task=16 --mem=240G" \
            opd "$m" "$G/q30-k10/merged" "$R" "--steps 200 --rank 16 --seed $sd" "$a" | sed "s/^/$m: packaging /"
    done
else
    echo "!! q30-k10 has no GGUF yet: its OPD waits for the next run of this plan"
fi
squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E "pilot|q30" | sort | uniq -c
