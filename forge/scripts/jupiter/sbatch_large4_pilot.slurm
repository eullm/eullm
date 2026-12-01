#!/bin/bash
# Mistral Large 4 (1T, 52B active; GGUF UD-Q4_K_XL, 14 parts, ~605 GB) as a
# teacher, on one GH200 node: Leonardo could not run it (llama.cpp's RPC over
# four nodes loaded it in 58 minutes and then wrote nothing, 2026-11).
#
#   1. Where the experts go: every layer on the GPUs, the experts of the
#      first N layers in the Grace memory (llama-server --n-cpu-moe N). N is
#      tried from the smallest share on the CPU upwards (L4_FRACTIONS of the
#      model's layers); the first that loads and answers is kept, so the four
#      GPUs are as full as they go without running out of memory.
#   2. The measure: load time, tokens a second with one request and with
#      eight at once, memory used (GPUs and host). Under 1 token a second
#      with eight requests the job stops there, as the brief says.
#   3. The pilot: law_rewrites.py, styles caso and spiegazione, the first
#      L4_LIMIT articles of the list (as Gemma's pilot on Leonardo), teacher
#      mistral-large-4, into $FORGE_DATA_DIR/teacher-pilot/large4/. The
#      checkers (verify_rewrites.py) and teacher_pilot.py report run on
#      Leonardo, beside the other teachers' pilot: the rows go there.
#
# llama-server is the one install_runtimes.sh builds from the engine's
# llama.cpp submodule (the pin knows the mistral-large4 architecture).
#
#     eullm && sbatch --account e-aif-2026pg01-1434 \
#         --output=$PROJECT/$USER/forge/runs/logs/large4-%j.out \
#         forge/scripts/jupiter/sbatch_large4_pilot.slurm
#
# Settable: L4_GGUF (first part), L4_LIMIT (default 200), L4_FRACTIONS
# (default "0.40 0.50 0.60 0.75"), L4_NORMS, L4_ARGS (more law_rewrites.py
# options). Counts only in the log, never a text.

#SBATCH --job-name=forge-large4
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --time=08:00:00

set -uo pipefail
EULLM_REPO="${EULLM_REPO:-$SLURM_SUBMIT_DIR}"
# shellcheck source=env.sh
source "$EULLM_REPO/forge/scripts/jupiter/env.sh"
R="$FORGE_RUN_DIR" D="$FORGE_DATA_DIR" JOB="${SLURM_JOB_ID:-local}" T0=$(date +%s)
SERVER="${LLAMA_SERVER_BIN:-$PROJECT/$USER/campaign/runtimes/llama-server}"
GGUF="${L4_GGUF:-$(ls "$FORGE_HOME"/hf_home/hub/models--unsloth--Mistral-Large-4-1T-A52B-GGUF/snapshots/*/UD-Q4_K_XL/*-00001-of-00014.gguf 2>/dev/null | head -1)}"
read -r -a NORMS <<<"${L4_NORMS:-$(ls "$D"/norms-src/legislazione_*.chunks.jsonl | grep -v eurlex | tr '\n' ' ')}"
OUT="$D/teacher-pilot/large4"
LOG="$R/large4"
PORT=$((18900 + ${SLURM_JOB_ID:-0} % 90))
URL="http://127.0.0.1:$PORT"
mkdir -p "$OUT" "$LOG" "$R/power"

echo "=== Mistral Large 4 on one node: job $JOB on $(hostname), $(date -Is) ==="
[ -s "$GGUF" ] || { echo "[!!] no GGUF (UD-Q4_K_XL part 1); download it on a login node"; exit 1; }
[ -x "$SERVER" ] || { echo "[!!] no llama-server at $SERVER: tools/jupiter/install_runtimes.sh"; exit 1; }
LAYERS=$(python - "$GGUF" <<'PY'
import sys
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
for k, f in r.fields.items():
    if k.endswith(".block_count"):
        print(int(f.parts[f.data[0]][0]))
        break
PY
)
[ -n "$LAYERS" ] || { echo "[!!] could not read the layer count"; exit 1; }
echo "  $GGUF ($LAYERS layers); $(free -g | awk '/Mem/{print $2}') GB of host memory"

POWER="$R/power/large4-$JOB.csv"
nvidia-smi --query-gpu=timestamp,index,power.draw,utilization.gpu,memory.used \
    --format=csv,noheader,nounits -l 5 >"$POWER" 2>/dev/null &
SAMPLER=$!
SRV=""
finish() { [ -n "$SRV" ] && kill "$SRV" 2>/dev/null; kill "$SAMPLER" 2>/dev/null; wait 2>/dev/null
           python "$EULLM_REPO/forge/scripts/jupiter/energy.py" "$POWER" --interval 5
           echo "=== done $(date -Is) (exit $1) ==="; exit "$1"; }

# 1. The fewest expert layers on the CPU that still load.
N=""
for f in ${L4_FRACTIONS:-0.40 0.50 0.60 0.75}; do
    n=$(python -c "import math,sys; print(math.ceil(float(sys.argv[1])*int(sys.argv[2])))" "$f" "$LAYERS")
    t1=$(date +%s)
    "$SERVER" -m "$GGUF" -ngl 999 --n-cpu-moe "$n" -c $((8 * 6144)) --parallel 8 \
        --host 127.0.0.1 --port "$PORT" >"$LOG/server-$JOB-n$n.log" 2>&1 &
    SRV=$!
    up=0
    for _ in $(seq 1 360); do
        kill -0 "$SRV" 2>/dev/null || break
        curl -sf "$URL/health" >/dev/null 2>&1 && { up=1; break; }
        sleep 10
    done
    if [ "$up" = 1 ]; then
        N=$n; LOAD=$(( $(date +%s) - t1 ))
        echo "  --n-cpu-moe $n: loaded in $LOAD s"
        break
    fi
    echo "  --n-cpu-moe $n: did not load ($(grep -m1 -iE 'out of memory|failed|error' "$LOG/server-$JOB-n$n.log" | cut -c1-120))"
    kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null; SRV=""
done
[ -n "$N" ] || { echo "[!!] no setting loaded"; finish 1; }
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | sed 's/^/  GPU /'
echo "  host memory used: $(free -g | awk '/Mem/{print $3}') GB"

# 2. Tokens a second, one request and eight.
ask() { curl -s -m 1800 "$URL/completion" -H 'Content-Type: application/json' \
          -d '{"prompt": "Spiega in italiano, in modo ordinato, che cosa sono le obbligazioni nel diritto civile.", "n_predict": 256, "temperature": 0}' \
        | python -c "import json,sys; t=json.load(sys.stdin).get('timings',{}); print(t.get('predicted_n',0), t.get('predicted_per_second',0))"; }
read -r n1 s1 < <(ask)
echo "  one request: $n1 tokens, $s1 tokens a second"
t1=$(date +%s.%N)
PIDS=()
for i in $(seq 1 8); do ask >"$LOG/par-$JOB-$i.txt" & PIDS+=($!); done
for p in "${PIDS[@]}"; do wait "$p"; done
dt=$(python -c "import sys,time; print(time.time()-float(sys.argv[1]))" "$t1")
tot=$(cat "$LOG"/par-"$JOB"-*.txt | awk '{s+=$1} END {print s+0}')
agg=$(python -c "import sys; print(round(float(sys.argv[1])/float(sys.argv[2]),2))" "$tot" "$dt")
echo "  eight requests: $tot tokens in $(printf %.0f "$dt") s, $agg tokens a second in all"
echo "$JOB,$N,$LAYERS,$LOAD,$s1,$agg" >>"$LOG/probe.csv"
python -c "import sys; sys.exit(0 if float(sys.argv[1]) >= 1 else 1)" "$agg" ||
    { echo "[!!] under 1 token a second with eight requests: no pilot (the brief's stop)"; finish 0; }

# 3. The pilot: cases and explanations of the first L4_LIMIT articles.
LIMIT_S=$(job_time_limit_s)
for style in caso spiegazione; do
    STOP=$(( ${LIMIT_S:-28800} - ($(date +%s) - T0) - 900 ))
    [ "$STOP" -gt 600 ] || { echo "[!!] no time left for $style"; break; }
    # shellcheck disable=SC2086
    python "$EULLM_REPO/forge/scripts/law_rewrites.py" --norms "${NORMS[@]}" \
        --out "$OUT/rewrites-$style.jsonl" --styles "$style" --limit "${L4_LIMIT:-200}" \
        --teacher mistral-large-4 --url "$URL" --parallel 8 --ctx 6144 \
        --stop-after "$STOP" ${L4_ARGS:-}
done
for f in "$OUT"/rewrites-*.jsonl; do [ -s "$f" ] && echo "  $(wc -l <"$f") rows in $f"; done
finish 0
