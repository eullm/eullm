# Functions to queue the legal-it recipe's steps, each idempotent: a step
# already queued or already done is not submitted again, so a block of them
# can be run twice, or again after a failure, and only what is missing goes
# into the queue.
#
#   cd $WORK/eullm && source forge/scripts/leonardo/lanes.sh
#   lanes_status                    # GPUs, queue, failures, end of each chain
#   opd r2l-x-opd200 $G/r2l-x/merged $R "--steps 200" "$(after_pkg r2l-x)"
#
# Written on 2026-12-01 for four days without a human at the keyboard: the
# queue emptied twice in a week because chains ended earlier than estimated
# and nothing stood behind them, and a step that failed took its dependents
# with it. Each lane of a plan is a separate chain, so one that breaks leaves
# the others running.
#
# Sourced into an interactive shell: no `set -e`, no `exit`.

L=$WORK/eullm/forge/scripts/leonardo
F=/leonardo_scratch/fast/AIFAC_F02_1400
G=$WORK/eullm_runs/grpo
A=$WORK/eullm_runs/lineA
CL=$WORK/eullm_runs/clean
E=$WORK/eval
C=$E/closed-book-answers
R=$F/grpo-merged/r2l-steps-8b-quote
S4=$F/grpo-merged/jpn17-q35-4b-p6deny
# the starting models, from the copy kept on $WORK when the scratch's is gone
# (copied on 2026-12-07; the scratch is not purged by Leonardo, but its
# merged weights are what our own cleanup removes)
[ -e "$R/config.json" ] || R=$WORK/models-keep/r2l-steps-8b-quote
[ -e "$S4/config.json" ] || S4=$WORK/models-keep/jpn17-q35-4b-p6deny
P0=$G/r2l-k50-g1-opd/prompts.jsonl
T=$F/gguf/qwen3-30b-a3b-instruct-2507/qwen3-30b-a3b-instruct-2507-q8_0.gguf

# queued (pending or running) under this exact job name?
queued() { squeue --me -h -o %j 2>/dev/null | grep -qx -- "$1"; }

# the packaging job of a round, from the round.txt submit_grpo_round.sh wrote
pkg_id() { awk '/merge \+ GGUF:/{print $NF}' "$G/$1/round.txt" 2>/dev/null | tail -1; }

# what a step behind round N waits for: nothing when N is packaged already
# (its job may be gone from Slurm's memory, and afterok on it would be
# refused), its packaging job otherwise
after_pkg() {
    [ -e "$G/$1/merged/config.json" ] && return 0
    if [ -s "$G/$1/gguf/$1-q4_k_m.gguf" ]; then remerge "$1"; else pkg_id "$1"; fi
}

# where a CPU job goes: the serial partition while it has room (10 queued
# jobs a user), one GPU of boost_usr_prod after (2026-12-01: a plan's remerge
# and scaling jobs were refused there with QOSMaxSubmitJobPerUserLimit)
cpu_part() {
    local n lim; n=$(squeue --me -h -p lrd_all_serial -o %i 2>/dev/null | wc -l)
    lim=${SERIAL_LIMIT:-$(sacctmgr -n -P show qos lrd_all_serial format=MaxSubmitPU 2>/dev/null | head -1)}
    case "$lim" in ""|*[!0-9]*) lim=10 ;; esac
    if [ "$n" -lt "$lim" ]; then echo "-p lrd_all_serial -c 4 --mem=30G"
    else echo "-p boost_usr_prod --gres=gpu:1 -c 8 --mem=120G"; fi
}

# closed-book exam of a packaged round, after its packaging when given;
# CB_SBATCH: more sbatch options (a 30B in bf16 needs two GPUs)
closed_book() {
    EXAM_ITEMS=$E/closed-book.jsonl EXAM_OUT=$C EXAM_MODELS="cb-$1=$G/$1/merged" \
        sbatch ${CB_SBATCH:-} ${2:+-d afterok:$2} -J eullm-exam-cb "$L/sbatch_norm_exam.slurm" >/dev/null
}

# the counterfactual exam of a round (make_counterfactual_prompts.py
# --exam-out): its GGUF through llama-server, as the round exams ask, after
# <after> when given and the GGUF is not there yet. <tok> is a directory with
# the round's tokenizer and chat template: any model of its family, since a
# round's merged weights may have been pruned. Scored by
# score_counterfactual.py from $CO.
CFX=$E/counterfactual.jsonl
CO=$E/cf-answers
cf_exam() {  # name tok [after]
    local n=$1 tok=$2 after=${3:-} g=$G/$1/gguf/$1-q4_k_m.gguf a
    a=$CO/answers-cf-$n.jsonl
    if [ -s "$a" ] && [ "$(wc -l < "$a")" -ge "$(wc -l < "$CFX")" ]; then
        echo "cf-$n: answered already"; return 0
    fi
    if queued "eullm-exam-cf-$n"; then echo "cf-$n: queued already"; return 0; fi
    [ -s "$CFX" ] || { echo "!! cf-$n: no exam at $CFX" >&2; return 1; }
    [ -e "$tok/config.json" ] || { echo "!! cf-$n: no tokenizer at $tok" >&2; return 1; }
    # a GGUF already written needs no dependency (its packaging may be gone
    # from Slurm's memory, and afterok on it would be refused)
    [ -s "$g" ] && after=""
    [ -s "$g" ] || [ -n "$after" ] || { echo "!! cf-$n: no GGUF at $g and nothing to wait for" >&2; return 1; }
    mkdir -p "$CO"
    echo "cf-$n: job $(EXAM_ITEMS=$CFX EXAM_OUT=$CO EXAM_MODELS="cf-$n=$tok" EXAM_GGUF="cf-$n=$g" \
        sbatch --parsable -t 01:00:00 ${after:+-d afterok:$after} -J "eullm-exam-cf-$n" \
        "$L/sbatch_norm_exam.slurm")"
}

# the practical exam with one duration changed in the texts retrieval returns
# (make_practical_cf.py; legal_eval.py changes them after retrieval): asked
# as the round exams ask the practical one, BM25 with the embedder and the
# reranker, the GGUF through llama-server. <gguf> for a model that is not a
# round of $G (r2l's is in the Playground's copy). A model over 20 GB in
# bf16 keeps two hours, as in submit_grpo_round.sh. Scored by
# score_counterfactual.py from $PCO.
PCFX=$E/practical-cf.jsonl
PCO=$E/pcf-answers
pcf_exam() {  # name tok [after] [gguf]
    local n=$1 tok=$2 after=${3:-} g=${4:-$G/$1/gguf/$1-q4_k_m.gguf} a t=01:00:00 size
    a=$PCO/answers-pcf-$n-hyb.jsonl
    if [ -s "$a" ] && [ "$(grep -c . "$a")" -ge "$(grep -c . "$PCFX")" ]; then
        echo "pcf-$n: answered already"; return 0
    fi
    if queued "eullm-exam-pcf-$n"; then echo "pcf-$n: queued already"; return 0; fi
    [ -s "$PCFX" ] || { echo "!! pcf-$n: no exam at $PCFX" >&2; return 1; }
    [ -e "$tok/config.json" ] || { echo "!! pcf-$n: no tokenizer at $tok" >&2; return 1; }
    [ -s "$g" ] && after=""
    [ -s "$g" ] || [ -n "$after" ] || { echo "!! pcf-$n: no GGUF at $g and nothing to wait for" >&2; return 1; }
    size=$(du -sLk --apparent-size "$tok" 2>/dev/null | cut -f1)
    [ "${size:-0}" -lt 20000000 ] || t=02:00:00
    mkdir -p "$PCO"
    echo "pcf-$n: job $(EXAM_ITEMS=$PCFX EXAM_OUT=$PCO EXAM_MODELS="pcf-$n=$tok" EXAM_GGUF="pcf-$n=$g" \
        EXAM_NORMS="$WORK/norms/legislazione_*.chunks.jsonl" EXAM_OPEN_ONLY=1 EXAM_OPEN_TAG=hyb \
        EXAM_EMBEDDER=Qwen/Qwen3-Embedding-0.6B EXAM_RERANKER=Qwen/Qwen3-Reranker-0.6B \
        sbatch --parsable -t "$t" ${after:+-d afterok:$after} -J "eullm-exam-pcf-$n" \
        "$L/sbatch_norm_exam.slurm")"
}

# the held-out exams of a candidate, asked once and read as totals only: the
# statute exam (make_norm_exam.py's norm-exam.jsonl, 233 questions) with the
# note and without it, into norm-exam-answers, the directory whose answers
# compare_graded.py refuses to print; and the practical held-out
# (practical-heldout.jsonl, 70 questions). Each is asked as the round exams
# ask the development sets (BM25 with the embedder and the reranker, the GGUF
# through llama-server) and graded by its own judge with rubric v3, quietly:
# the item ids name the articles asked. <tok> as for cf_exam.
HX=$E/norm-exam.jsonl
HO=$E/norm-exam-answers
PHX=$E/practical-heldout.jsonl
PHO=$E/practical-heldout-answers
heldout_exam() {  # name tok
    local n=$1 tok=$2 g=$G/$1/gguf/$1-q4_k_m.gguf t=01:00:00 size spec kind items out tag args a jn jj j
    [ -s "$g" ] || { echo "!! heldout-$n: no GGUF at $g" >&2; return 1; }
    [ -e "$tok/config.json" ] || { echo "!! heldout-$n: no tokenizer at $tok" >&2; return 1; }
    size=$(du -sLk --apparent-size "$tok" 2>/dev/null | cut -f1)
    [ "${size:-0}" -lt 20000000 ] || t=02:00:00
    for spec in "statute|$HX|$HO|hyb|" "statute|$HX|$HO|hybnn|--no-note" "practical|$PHX|$PHO|hyb|"; do
        IFS="|" read -r kind items out tag args <<< "$spec"
        [ -s "$items" ] || { echo "!! heldout-$n: no exam at $items" >&2; return 1; }
        a=$out/answers-$n-q4-$tag.jsonl
        jn=eullm-heldout-$kind-$tag-$n
        jj=eullm-judge-heldout-$kind-$tag-$n
        if [ -s "$a" ] && [ "$(grep -c . "$a")" -ge "$(grep -c . "$items")" ]; then
            # answered: graded too, or its judge queued, or a judge alone now
            # (the first one failed or was refused; judge_answers.py skips
            # grades already written)
            if [ "$(cat "${a%.jsonl}.graded.jsonl" 2>/dev/null | grep -c .)" -ge "$(grep -c . "$a")" ]; then
                echo "$jn: answered and graded already"
            elif queued "$jj"; then
                echo "$jn: answered, judge queued already"
            else
                echo "$jn: answered, not graded: judge $(heldout_judge "$jj" "$out" "$n-q4-$tag")"
            fi
            continue
        fi
        if queued "$jn"; then echo "$jn: queued already"; continue; fi
        mkdir -p "$out"
        j=$(EXAM_ITEMS=$items EXAM_OUT=$out EXAM_MODELS="$n-q4=$tok" EXAM_GGUF="$n-q4=$g" \
            EXAM_NORMS="$WORK/norms/legislazione_*.chunks.jsonl" EXAM_OPEN_ONLY=1 EXAM_OPEN_TAG=$tag \
            EXAM_OPEN_ARGS="$args" EXAM_EMBEDDER=Qwen/Qwen3-Embedding-0.6B \
            EXAM_RERANKER=Qwen/Qwen3-Reranker-0.6B \
            sbatch --parsable -t "$t" -J "$jn" "$L/sbatch_norm_exam.slurm") || return 1
        echo "$jn: job $j, judge $(heldout_judge "$jj" "$out" "$n-q4-$tag" "afterany:$j")"
    done
}
# The practical exam (p, practical-dev.jsonl) or the statute exam (d,
# norm-exam-devbig.jsonl) asked as the rounds ask them, with legal_eval.py
# options that change the texts given (--k, --expand, --needed-texts), into
# $RXO as answers-<name>-q4-<exam>-<tag>.jsonl, graded by its own judge.
# Prints the judge's job id (nothing when graded already), the rest to
# stderr, so a plan can queue its summary behind every judge.
RXO=$E/retrieval-x
rx_exam() {  # name tok gguf exam tag ["legal_eval options"]
    local n=$1 tok=$2 g=$3 x=$4 tag=$5 args=${6:-} items t=01:00:00 size a l jn jj j
    case $x in
        p) items=$E/practical-dev.jsonl ;;
        d) items=$E/norm-exam-devbig.jsonl; t=02:00:00 ;;
        *) echo "!! rx-$n: exam p or d, not $x" >&2; return 1 ;;
    esac
    l=$n-q4-$x-$tag; a=$RXO/answers-$l.jsonl
    jn=eullm-rx-$x-$tag-$n; jj=eullm-judge-rx-$x-$tag-$n
    if [ -s "$a" ] && [ "$(grep -c . "$a")" -ge "$(grep -c . "$items")" ]; then
        if [ "$(cat "${a%.jsonl}.graded.jsonl" 2>/dev/null | grep -c .)" -ge "$(grep -c . "$a")" ]; then
            echo "$jn: answered and graded already" >&2
        elif queued "$jj"; then
            echo "$jn: answered, judge queued already" >&2
            squeue --me -h -n "$jj" -o %i | head -1
        else
            j=$(heldout_judge "$jj" "$RXO" "$l") || return 1
            echo "$jn: answered, not graded: judge $j" >&2
            echo "$j"
        fi
        return 0
    fi
    if queued "$jn"; then
        echo "$jn: queued already" >&2
        squeue --me -h -n "$jj" -o %i | head -1
        return 0
    fi
    [ -s "$items" ] || { echo "!! $jn: no exam at $items" >&2; return 1; }
    [ -s "$g" ] || { echo "!! $jn: no GGUF at $g" >&2; return 1; }
    [ -e "$tok/config.json" ] || { echo "!! $jn: no tokenizer at $tok" >&2; return 1; }
    size=$(du -sLk --apparent-size "$tok" 2>/dev/null | cut -f1)
    [ "${size:-0}" -lt 20000000 ] || t=02:00:00
    mkdir -p "$RXO"
    j=$(EXAM_ITEMS=$items EXAM_OUT=$RXO EXAM_MODELS="$n-q4=$tok" EXAM_GGUF="$n-q4=$g" \
        EXAM_NORMS="$WORK/norms/legislazione_*.chunks.jsonl" EXAM_OPEN_ONLY=1 \
        EXAM_OPEN_TAG=$x-$tag EXAM_OPEN_ARGS="$args" EXAM_EMBEDDER=Qwen/Qwen3-Embedding-0.6B \
        EXAM_RERANKER=Qwen/Qwen3-Reranker-0.6B \
        sbatch --parsable -t "$t" -J "$jn" "$L/sbatch_norm_exam.slurm") || return 1
    jj=$(heldout_judge "$jj" "$RXO" "$l" "afterany:$j") || return 1
    echo "$jn: job $j, judge $jj" >&2
    echo "$jj"
}
heldout_judge() {  # job-name dir label [dependency]: a quiet judge, rubric v3
    sbatch --parsable -t 00:40:00 -J "$1" ${4:+-d "$4"} \
        --export="ALL,JUDGE_DIR=$2,JUDGE_QUIET=1,JUDGE_GLOB=answers-$3.jsonl,JUDGE_ARGS=--rubric v3" \
        "$L/sbatch_judge.slurm"
}

# a round whose packaging ended without a GGUF and has nothing queued any more
# (its start was missing, its training failed) is moved aside so that the
# functions below submit it again: on 2026-12-03 r2l-k1150 fell behind a
# knowledge chain that stopped short, and its round.txt files said "queued"
stale_round() {  # name
    local n=$1
    grep -q "merge + GGUF" "$G/$n/round.txt" 2>/dev/null || return 0
    [ -s "$G/$n/gguf/$n-q4_k_m.gguf" ] && return 0
    queued "eullm-package-$n" || queued "eullm-grpo-$n" || queued "eullm-opd-$n" && return 0
    mv "$G/$n/round.txt" "$G/$n/round.txt.failed-$(date +%m%d%H%M)"
    echo "!! $n: its packaging ended without a GGUF: submitted again" >&2
}

# the merged weights of a packaged round, made again from its adapter and
# its START when the scratch's cleanup removed them, and its START's own
# round first when that is gone too (submit_grpo_round.sh
# prunes packaged rounds' merged weights once the scratch is 80% full):
# prints the id of the job that writes them, nothing when they are there
remerge() {  # name
    local n=$1 st dst
    [ -e "$G/$n/merged/config.json" ] && return 0
    queued "eullm-remerge-$n" && { squeue --me -h -n "eullm-remerge-$n" -o %i | tail -1; return 0; }
    st=$(cat "$G/$n/start" 2>/dev/null)
    [ -n "$st" ] && [ -e "$G/$n/adapter/adapter_config.json" ] ||
        { echo "!! $n: no start or no adapter to merge again" >&2; return 1; }
    # its start removed too: merged again first, up the chain as far as needed
    # (every round since 2026-10-15 records its start, so the chain reaches a
    # base model or a kept copy); this merge waits for that one
    local up="" r
    if [ ! -e "$st/config.json" ]; then
        case "$st" in "$G"/*/merged) r=${st#"$G"/}; r=${r%/merged}
            up=$(remerge "$r") || return 1 ;;
        *) echo "!! $n: its start $st is gone and is not a round's: nothing to merge it from" >&2; return 1 ;;
        esac
    fi
    dst=$F/grpo-merged/$n; mkdir -p "$dst"; [ -e "$G/$n/merged" ] || ln -s "$dst" "$G/$n/merged"
    # one hour on the serial partition (an 8B); two on a GPU, where a 14B goes,
    # as its packaging does (rule 1)
    local t=01:00:00
    case " ${PKG_SBATCH:-} " in *" boost_usr_prod "*) t=02:00:00 ;; esac
    # shellcheck disable=SC2046
    sbatch --parsable ${PKG_SBATCH:-$(cpu_part)} ${up:+-d afterok:$up} -t $t -J "eullm-remerge-$n" -o "$G/$n/remerge-%j.out" \
        --wrap "source $WORK/eullm/forge/scripts/leonardo/env.sh && PYTHONPATH=$WORK/eullm/forge python -c 'import sys; from eullm_forge.identity import merge_identity_adapter as m; m(*sys.argv[1:])' $st $G/$n/adapter $dst"
}

# an untrained model sat like a packaged round, for a baseline: its GGUF
# Q4_K_M made from the HF weights (PKG_SBATCH for where), then the round's
# exams (devbig with and without the note, practical, traps, case law) and
# the closed book, all labelled <name> beside every round's
baseline() {  # name hf-dir
    local n=$1 hf=$2 q
    # B_AFTER: a job that writes the model first (a training chain's last link)
    [ -f "$hf/config.json" ] || [ -n "${B_AFTER:-}" ] || { echo "!! $n: no model at $hf" >&2; return 1; }
    # -L too: the link to a model still being trained points to nothing yet
    mkdir -p "$G/$n"; [ -e "$G/$n/merged" ] || [ -L "$G/$n/merged" ] || ln -s "$hf" "$G/$n/merged"
    # queued or done already; a round.txt whose jobs were cancelled (the
    # heartbeat cancels what waits on a failed link) is submitted again
    if grep -q "exams only" "$G/$n/round.txt" 2>/dev/null &&
       { [ -s "$G/$n/gguf/$n-q4_k_m.gguf" ] || queued "eullm-package-$n" || queued "eullm-exam-$n"; }; then
        echo "$n: examined or queued already"; return 0
    fi
    if [ -s "$G/$n/gguf/$n-q4_k_m.gguf" ]; then
        # shellcheck disable=SC2046
        q=$(sbatch --parsable $(cpu_part) -t 00:01:00 -J "eullm-ready-$n" --wrap true)
    else
        # four hours on the serial partition, two on a GPU (rule 1, as in
        # submit_grpo_round.sh)
        local where t=04:00:00; where=${PKG_SBATCH:-$(cpu_part)}
        case " $where " in *" boost_usr_prod "*) t=02:00:00 ;; esac
        # shellcheck disable=SC2086
        q=$(sbatch --parsable $where ${B_AFTER:+-d afterany:$B_AFTER} -t $t -J "eullm-package-$n" -o "$G/$n/package-%j.out" \
            --wrap "source $L/env.sh && GGUF_NAME=$n LCPP_SKIP_UPDATE=1 bash $WORK/eullm/forge/scripts/quantize_to_gguf.sh $hf $G/$n/gguf && rm -f $G/$n/gguf/$n-f16.gguf")
    fi
    [ -n "$q" ] || { echo "!! $n: the GGUF job was not submitted" >&2; return 1; }
    PACKAGED=$q GRPO_JUDGE_GGUF=$T bash "$L/submit_grpo_round.sh" "$n" "$hf" 0 0 > "$G/$n/round.txt"
    closed_book "$n" "$q"
    echo "$n: GGUF $q, exams queued"
}

# a serial job that writes $G/<name>/adapter scaled from <adapter> once
# <after> has ended; prints its id (nothing to do: a job that ends at once)
scale_job() {  # name adapter scale [after]
    local n=$1 ad=$2 s=$3 after=${4:-}
    mkdir -p "$G/$n"
    if [ -e "$G/$n/adapter/adapter_config.json" ]; then
        # shellcheck disable=SC2046
        sbatch --parsable $(cpu_part) -t 00:01:00 -J "eullm-ready-$n" --wrap true
    else
        # shellcheck disable=SC2046
        sbatch --parsable $(cpu_part) -t 00:20:00 -J "eullm-scale-$n" \
            -o "$G/$n/scale-%j.out" ${after:+-d afterany:$after} \
            --wrap "cd $WORK/eullm && python forge/scripts/scale_adapter.py --adapter $ad --out $G/$n/adapter --scale $s"
    fi
}

# package $G/<name>/adapter onto <base> (merge, GGUF and the exams of a
# round), after <after>; prints the packaging job id
package() {  # name base after
    local n=$1 base=$2 after=$3
    stale_round "$n"
    if ! grep -q "merge + GGUF" "$G/$n/round.txt" 2>/dev/null; then
        AFTER=$after GRPO_JUDGE_GGUF=$T bash "$L/submit_grpo_round.sh" "$n" "$base" 0 0 > "$G/$n/round.txt"
        [ -n "$(pkg_id "$n")" ] || { echo "!! $n: not packaged, see $G/$n/round.txt" >&2; return 1; }
        closed_book "$n" "$(pkg_id "$n")"
    fi
    pkg_id "$n"
}

# a GRPO round of <links> two-hour links on <start>, then its packaging and
# exams; prints the packaging job id
grpo() {  # name start links prompts [after] [extra grpo_train options]
    local n=$1 st=$2 links=$3 pr=$4 after=${5:-} extra=${6:-}
    stale_round "$n"
    mkdir -p "$G/$n"
    if ! queued "eullm-grpo-$n" && ! grep -q "merge + GGUF" "$G/$n/round.txt" 2>/dev/null; then
        AFTER=$after GRPO_PROMPTS=$pr GRPO_EXTRA=$extra GRPO_JUDGE_GGUF=$T \
            bash "$L/submit_grpo_round.sh" "$n" "$st" "$links" 750 > "$G/$n/round.txt"
        [ -n "$(pkg_id "$n")" ] || { echo "!! $n: round not submitted, see $G/$n/round.txt" >&2; return 1; }
        closed_book "$n" "$(pkg_id "$n")"
    fi
    pkg_id "$n"
}

# 6 links of on-policy distillation of <student> by <teacher>, then its
# packaging, exams and closed book; prints the packaging job id. OPD_SBATCH:
# the links' shape instead of two GPUs, OPD_LINKS their number (default 6) (a 30B student: three, with
# OPD_STUDENT_GPUS=2; and PKG_SBATCH, NO_CDS, CB_SBATCH for its packaging)
opd() {  # name student teacher opd-args [after]
    local m=$1 st=$2 te=$3 args=$4 after=${5:-} lo first
    stale_round "$m"
    # a chain queued with nothing to wait for and no student would start and
    # fail on "no student" (2026-12-01: the lanes whose GRPO round had been
    # refused): cancelled, with its packaging and exams, and queued again below
    first=$(squeue --me -h -n "eullm-opd-$m" -o "%i %t %E" 2>/dev/null | sort -n | head -1)
    if [ -n "$first" ] && [ ! -e "$st/config.json" ] && ! squeue --me -h -n "eullm-opd-$m" -t R -o %i | grep -q . &&
       case "$first" in *" PD (null)"|*" PD ") true ;; *) false ;; esac; then
        echo "!! $m: queued without a student and with nothing to wait for: cancelled, queued again" >&2
        scancel -u "$USER" -n "eullm-opd-$m"; scancel -u "$USER" -n "eullm-package-$m"; scancel -u "$USER" -n "eullm-exam-$m"
        rm -f "$G/$m/round.txt"; sleep 5
    elif queued "eullm-opd-$m" && ! grep -q "merge + GGUF" "$G/$m/round.txt" 2>/dev/null; then
        # the chain is there, its packaging was refused (the serial partition was full)
        lo=$(squeue --me -h -n "eullm-opd-$m" -o %i | sort -n | tail -1)
        AFTER=$lo GRPO_JUDGE_GGUF=$T bash "$L/submit_grpo_round.sh" "$m" "$st" 0 0 > "$G/$m/round.txt"
        [ -n "$(pkg_id "$m")" ] && closed_book "$m" "$(pkg_id "$m")"
        pkg_id "$m"; return
    elif queued "eullm-opd-$m" || [ -e "$G/$m/merged/config.json" ] || grep -q "merge + GGUF" "$G/$m/round.txt" 2>/dev/null; then
        pkg_id "$m"; return
    fi
    # a student that is a packaged round's merged weights, removed by the
    # scratch's cleanup, is merged again first (2026-12-01: an OPD seed
    # failed on "no student" with its six links, package and exams)
    local r rm
    case "$st" in "$G"/*/merged) r=${st#"$G"/}; r=${r%/merged}
        if [ ! -e "$st/config.json" ] && [ -s "$G/$r/gguf/$r-q4_k_m.gguf" ]; then
            rm=$(remerge "$r") || return 1; after="${after:+$after:}$rm"; fi ;; esac
    if [ -z "$after" ] && [ ! -e "$st/config.json" ]; then
        echo "!! $m: no student at $st and nothing to wait for: not queued" >&2; return 1
    fi
    mkdir -p "$G/$m"; [ -e "$G/$m/prompts.jsonl" ] || cp "$P0" "$G/$m/prompts.jsonl"
    lo=$(OPD_STUDENT=$st OPD_TEACHER=$te OPD_PROMPTS=$G/$m/prompts.jsonl OPD_OUT=$G/$m OPD_ARGS="$args" \
        bash "$L/submit_chain.sh" ${after:+--after $after} "$L/sbatch_opd.slurm" "${OPD_LINKS:-6}" -J "eullm-opd-$m" \
        ${OPD_SBATCH:---gres=gpu:2 --cpus-per-task=16 --mem=240G} | awk '/submitted/{id=$3} END{print id}')
    [ -n "$lo" ] || { echo "!! $m: the OPD chain was not submitted" >&2; return 1; }
    AFTER=$lo GRPO_JUDGE_GGUF=$T bash "$L/submit_grpo_round.sh" "$m" "$st" 0 0 > "$G/$m/round.txt"
    [ -n "$(pkg_id "$m")" ] || { echo "!! $m: OPD queued but not packaged, see $G/$m/round.txt" >&2; return 1; }
    closed_book "$m" "$(pkg_id "$m")"
    pkg_id "$m"
}

# a knowledge adapter (ngram_train.py, LoRA) of <links> links on <base>,
# with the closed book at scales 0.5 and 1.0 behind it; prints the last link.
# KN_AFTER: a job the first link waits for (the remerge of its base);
# KN_SBATCH: more sbatch options for the links (a larger base: "--gres=gpu:3
# --cpus-per-task=24 --mem=340G"), KN_EXAM_SBATCH the same for its exams
knowledge() {  # name base links "data files" [ngram args]
    local n=$1 base=$2 links=$3 data=$4 args=${5:---epochs 3 --lr 1e-4} j sc t
    if queued "eullm-$n"; then
        squeue --me -h -n "eullm-$n" -o %i | sort -n | tail -1; return
    fi
    # a run that ended (DONE) is left alone; one whose links ran out before
    # the end resumes from its last save with KN_MORE links (default 5):
    # k11-r2l stopped at step 48,287 of 53,915 on 2026-12-03
    if [ -d "$A/$n" ]; then
        [ -e "$A/$n/DONE" ] && return 0
        links=${KN_MORE:-5}
        echo "!! $n: its links ran out before the end, $links more" >&2
    fi
    j=$(NG_MODEL=$base NG_MODE=lora NG_OUT=$A/$n NG_DATA="$data" NG_ARGS="$args" \
        bash "$L/submit_chain.sh" ${KN_AFTER:+--after $KN_AFTER} "$L/sbatch_ngram_train.slurm" "$links" -J "eullm-$n" ${KN_SBATCH:-} | awk '/submitted/{id=$3} END{print id}')
    for sc in 0.5 1.0; do
        t=s${sc/./}
        EXAM_ITEMS=$E/closed-book.jsonl EXAM_OUT=$C EXAM_ARGS="--adapter-scale $sc" EXAM_MODELS="cb-$n-$t=$base" \
            EXAM_ADAPTER="cb-$n-$t=$A/$n/adapter" sbatch ${KN_EXAM_SBATCH:-} -d "afterany:$j" -J eullm-exam-cb "$L/sbatch_norm_exam.slurm" >/dev/null
    done
    echo "$j"
}

# the whole recipe on a knowledge adapter that may not exist yet: scaled
# once <after> ends, packaged onto <base>, one GRPO round, OPD with two seeds
recipe() {  # name adapter base grpo-prompts opd-teacher opd-steps [after]
    local n=$1 ad=$2 base=$3 pr=$4 te=$5 steps=$6 after=${7:-} s p1 p2
    stale_round "$n"
    if grep -q "merge + GGUF" "$G/$n/round.txt" 2>/dev/null; then p1=$(after_pkg "$n")
    else
        s=$(scale_job "$n" "$ad" 0.5 "$after")
        [ -n "$s" ] || { echo "!! $n: the scaling job was not submitted, nothing queued" >&2; return 1; }
        p1=$(package "$n" "$base" "$s")
    fi
    [ -n "$p1" ] || [ -e "$G/$n/merged/config.json" ] || { echo "!! $n: no packaging job, nothing more queued" >&2; return 1; }
    p2=$(grpo "$n-g1" "$G/$n/merged" 5 "$pr" "$p1")
    [ -e "$G/$n-g1/merged/config.json" ] && p2=""
    opd "$n-g1-opd$steps" "$G/$n-g1/merged" "$te" "--steps $steps" "$p2" >/dev/null
    opd "$n-g1-opd${steps}s1" "$G/$n-g1/merged" "$te" "--steps $steps --seed 1" "$p2" >/dev/null
    echo "== $n: package ${p1:-done}, g1 package ${p2:-done}, OPD two seeds queued"
}

# the knowledge probe (sbatch_knowledge_probe.slurm) on a group of rounds,
# one job after their packagings (or after merging them again, when the
# scratch's cleanup removed them since); done once <last-label> has its row
# in knowledge-probe.csv. Each label=round names a round under $G.
probe() {  # job-name last-label label=round...
    local job=$1 last=$2 M="" DEPS="" x l n j; shift 2
    if queued "$job"; then echo "$job: queued already"; return 0; fi
    if grep -q ",$last," "$E/knowledge-probe.csv" 2>/dev/null; then echo "$job: done already"; return 0; fi
    for x in "$@"; do
        l=${x%%=*}; n=${x#*=}; j=""
        if [ -e "$G/$n/merged/config.json" ]; then :
        elif [ -s "$G/$n/gguf/$n-q4_k_m.gguf" ]; then j=$(remerge "$n")
        else j=$(pkg_id "$n"); fi
        if [ -z "$j" ] && [ ! -e "$G/$n/merged/config.json" ]; then
            echo "!! $job: $n neither merged nor queued: left out"; continue
        fi
        [ -n "$j" ] && DEPS="$DEPS:$j"
        M="$M $l=$G/$n/merged"
    done
    [ -n "$M" ] || return 0
    # shellcheck disable=SC2086
    echo "$job:$M, job $(KP_MODELS="$M" sbatch --parsable ${DEPS:+-d afterany$DEPS} -J "$job" \
        "$L/sbatch_knowledge_probe.slurm")"
}

# what runs, what waits, what failed lately, and what each chain still has
lanes_status() {
    bash "$L/budget.sh" | grep -E "consumed|calendar"
    # %b is e.g. gres/gpu:2,gres/tmpfs:10G: the GPUs only, not the last number
    squeue --me -h -o "%t %b" | awk '{g=0; if (match($2, /gpu(:[A-Za-z0-9_]+)?:[0-9]+/)) {n=split(substr($2,RSTART,RLENGTH),a,":"); g=a[n]+0}
        if ($1=="R") r+=g; else p+=g}
        END {print "GPUs running:", r+0, " queued:", p+0}'
    squeue --me -h -o "%j %t" | sed 's/-[0-9]*$//' | sort | uniq -c
    sacct -X -S now-24hours -n -P -o JobID,JobName,State,Elapsed | grep -vE "RUNNING|PENDING|COMPLETED" |
        while IFS="|" read -r id n s e; do echo "== $n $s $e"; [ -f "logs/$n-$id.out" ] && grep -v "^\[hb\]" "logs/$n-$id.out" | tail -2; done | head -30
}
