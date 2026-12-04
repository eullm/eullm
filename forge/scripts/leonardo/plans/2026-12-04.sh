#!/bin/bash
# The queue from the evening of 2026-12-04. On 12-03 it emptied: every lane
# of the 12-02 plan had ended, and k11-r2l's 30 links ran out at step 48,287
# of 53,915, so the r2l-k1150 recipe behind it fell. The 30B's knowledge
# (k10-q30, 3 epochs) ended, and B0 measured the network (InfiniBand with
# GPUDirect RDMA, ~48 GB/s bus bandwidth from 4 nodes up).
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-04.sh
#
# 1  the 12-02 plan once more: k11-r2l resumes for the steps it lacks, and the
#    r2l-k1150 recipe is submitted again behind it (lanes.sh: knowledge
#    resumes a run that stopped short, stale_round resubmits what fell)
# 2  the 30B packaged: its knowledge adapter at scale 0.5 merged into
#    Qwen3-30B-A3B-Instruct-2507 and quantized (on a GPU node: 61 GB in RAM
#    is more than the serial QOS gives), then the round's exams from the GGUF
#    (devbig with and without the note, practical, traps) and the closed
#    book on two GPUs; no case-law exam, which reads the bf16 weights on one
#    GPU
# 3  the 30B's k11: the same corpus for 5 epochs, as k11 for the 8B and the 4B
# 4  three variants of the 30B's knowledge side by side: rank 64, lr 2e-4,
#    seed 1 (nine GPUs; the 8B's settings are not known to suit a MoE)
#
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
bash forge/scripts/leonardo/plans/2026-12-02.sh 2>&1 | grep -v -e tmpfs -e "^ *[0-9]* eullm-" | tail -n 25
source forge/scripts/leonardo/lanes.sh && type stale_round >/dev/null && echo "lanes ok" || exit 1
M=${Q30:-}
[ -n "$M" ] || M=$(find "$F/models" "$WORK/models" -maxdepth 5 -name config.json \
    -ipath "*30b-a3b-instruct-2507*" 2>/dev/null | grep -v -e eullm_runs -e checkpoint | head -1)
M=${M%/config.json}
[ -f "$M/config.json" ] || { echo "!! no Qwen3-30B-A3B-Instruct-2507 weights found: Q30=<dir> names them"; exit 1; }
D10="$CL/v3s/program.jsonl $CL/v3s/rewrites*.jsonl $CL/gemma-ok/rewrites-*.jsonl $CL/gemma2-ok/rewrites-*.jsonl $CL/gemma3-ok/rewrites-*.jsonl $CL/gemma4-ok/rewrites-*.jsonl"

# 2. il 30B impacchettato: scala 0,5, unione e GGUF su un nodo GPU, esami dal GGUF
[ -e "$A/k10-q30/adapter/adapter_config.json" ] || { echo "!! no k10-q30 adapter"; exit 1; }
n=q30-k10
stale_round $n
if ! grep -q "merge + GGUF" "$G/$n/round.txt" 2>/dev/null; then
    s=$(scale_job $n "$A/k10-q30/adapter" 0.5 "")
    [ -n "$s" ] || { echo "!! $n: the scaling job was not submitted"; exit 1; }
    NO_CDS=1 PKG_SBATCH="-p boost_usr_prod --gres=gpu:1 -c 8 --mem=120G" \
    CB_SBATCH="--gres=gpu:2 --cpus-per-task=16 --mem=240G" package $n "$M" "$s" | sed "s/^/$n: packaging /"
fi

# 3. il k11 del 30B: lo stesso corpus per 5 epoche
KN_SBATCH="--gres=gpu:3 --cpus-per-task=24 --mem=340G" \
KN_EXAM_SBATCH="--gres=gpu:2 --cpus-per-task=16 --mem=240G" \
    knowledge k11-q30 "$M" 50 "$D10" "--epochs 5 --lr 1e-4 --lora-rank 16" | sed "s/^/k11-q30: last link /"

# 4. tre varianti della conoscenza sul 30B, in parallelo: il primo modello di
#    questa taglia, le impostazioni dell'8B non sono dette giuste per un MoE
#    (rango 64, lr 2e-4, secondo seme: la varianza fra semi era grande quanto
#    quella fra corpora sull'8B)
for v in "r64:--epochs 3 --lr 1e-4 --lora-rank 64" "lr2:--epochs 3 --lr 2e-4 --lora-rank 16" \
         "s1:--epochs 3 --lr 1e-4 --lora-rank 16 --seed 1"; do
    KN_SBATCH="--gres=gpu:3 --cpus-per-task=24 --mem=340G" \
    KN_EXAM_SBATCH="--gres=gpu:2 --cpus-per-task=16 --mem=240G" \
        knowledge "k10-q30-${v%%:*}" "$M" 30 "$D10" "${v#*:}" | sed "s/^/k10-q30-${v%%:*}: last link /"
done

sleep 20; lanes_status | sed -n 4p
squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | sort | uniq -c
