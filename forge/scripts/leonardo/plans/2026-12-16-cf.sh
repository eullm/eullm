#!/bin/bash
# 16 December 2026: the text wins over memory, on the CPT 8B and the CPT 14B.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-16-cf.sh
#
# The CPT and the OPD toward r2l give the 8B and the 14B twice r2l's memory
# of the statutes (knowledge probe 74 against 38), and the 14B keeps r2l's
# practical exam (88 and 85 against 87), the 8B does not (80 and 69). Every
# model with more memory than r2l answers some practical questions from
# memory where the text in hand says otherwise (experiments log, sections
# 32, 38 and 39). The OPD toward r2l cannot teach the choice: r2l knew
# almost nothing and never had to make it. So it is trained directly
# (docs/research/context-faithfulness.md, item 1):
#
# 1  the prompts (login node, seconds): the deadline questions of the GRPO
#    prompts P7 copied with the deadline changed in the retrieved texts,
#    kind termine_cf, at most 30% of the file, the rest of P7 as it is; and
#    the counterfactual exam, each question changed and unchanged, on 15% of
#    the articles, which the round never sees (make_counterfactual_prompts.py);
# 2  the exam before training, on the two starts, on r2l and on the 8B
#    candidate: how often each gives the remembered deadline over the texts';
# 3  one GRPO round of 750 steps on each start, two seeds: the reward pays
#    the texts' deadline and nothing for the statute's (rewards.score_answer,
#    termine_cf), the judge grades the judged rows as in every round; then
#    the round exams, the closed book, the counterfactual exam and the
#    knowledge probe.
#
# Starts: cpt-r2l-k10-opd200 and cpt-m14-k10-opd200, seed 0 of the OPD of
# each CPT (sections 41 and 42). Three GPUs a GRPO link, five links for the
# 8B and nine for the 14B as on 15-12, packaging on one GPU and the closed
# book on two for the 14B; the counterfactual exams on one GPU, one hour.
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type grpo probe cf_exam >/dev/null && echo "lanes ok" || exit 1
sinfo -p lrd_all_serial -h -o %t 2>/dev/null | grep -qE "^(idle|mix|alloc)-?$" || export SERIAL_LIMIT=0
G1="--gres=gpu:1 --cpus-per-task=8 --mem=120G"
G2="--gres=gpu:2 --cpus-per-task=16 --mem=240G"

P7=$G/prompts-r2q-steps-8b-p7.jsonl
CF=$G/prompts-cf-p7.jsonl
S8=cpt-r2l-k10-opd200
S14=cpt-m14-k10-opd200
T14=$WORK/eullm_runs/cpt/m14-k10/merged
[ -s "$P7" ] || { echo "!! no GRPO prompts at $P7"; exit 1; }
[ -e "$R/config.json" ] || { echo "!! no r2l at $R (the 8B's tokenizer)"; exit 1; }
[ -e "$T14/config.json" ] || { echo "!! no CPT 14B at $T14 (the 14B's tokenizer)"; exit 1; }
for s in $S8 $S14; do
    [ -s "$G/$s/gguf/$s-q4_k_m.gguf" ] || { echo "!! $s is not packaged"; exit 1; }
done

# 1. the prompts and the exam, once
if [ ! -s "$CF" ] || [ ! -s "$CFX" ]; then
    python forge/scripts/make_counterfactual_prompts.py "$P7" --out "$CF" --exam-out "$CFX" || exit 1
fi
echo "prompts: $(grep -c '"termine_cf"' "$CF") changed of $(wc -l < "$CF"); exam: $(wc -l < "$CFX") items"

# 2. the exam before training
cf_exam r2l-steps-8b-quote "$R"
cf_exam r2l-k850-g1-opd200 "$R"
cf_exam "$S8" "$R"
cf_exam "$S14" "$T14"

# 3. the rounds, two seeds on each start
for s in "|" "s1|--seed 1"; do
    IFS="|" read -r sfx args <<< "$s"
    n=$S8-cf$sfx
    p=$(grpo "$n" "$G/$S8/merged" 5 "$CF" "$(after_pkg "$S8")" "$args") || exit 1
    echo "$n: GRPO round, packaging ${p:-done}"
    cf_exam "$n" "$R" "$p"
    n=$S14-cf$sfx
    p=$(PKG_SBATCH="-p boost_usr_prod $G1" CB_SBATCH="$G2" \
        grpo "$n" "$G/$S14/merged" 9 "$CF" "$(after_pkg "$S14")" "$args") || exit 1
    echo "$n: GRPO round, packaging ${p:-done}"
    cf_exam "$n" "$T14" "$p"
done
probe eullm-knowledge-probe-cf cpt14-cfs1 \
    cpt8-cf=$S8-cf cpt8-cfs1=$S8-cfs1 cpt14-cf=$S14-cf cpt14-cfs1=$S14-cfs1

sleep 5; squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E -- "-cf(s1)?$|exam-cf-|probe-cf" | sort | uniq -c
