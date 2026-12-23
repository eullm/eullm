#!/bin/bash
# 16 December 2026, afternoon: the practical exam with one duration changed.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-16-pcf.sh
#
# The deadline counterfactual of the morning (2026-12-16-cf.sh) asks "Quale
# termine prevede l'art. N", the article named and one deadline in it: the
# 8B candidate, the CPT 8B and the CPT 14B gave the texts' deadline 37 times
# in 37. The losses that started it are on the practical exam (experiments
# log, sections 32 and 38): no article named, several texts, a figure the
# model remembers. So the practical exam's development items whose reference
# answer gives a duration (a deadline, a penalty's bounds) that an article
# they need states are asked again with that duration changed in every text
# retrieved, and once unchanged as the control (make_practical_cf.py;
# legal_eval.py changes the texts after retrieval, so the retrieval and the
# prompt are the practical exam's own). One GPU an exam, two hours for a 14B:
#
#   r2l, the 8B candidate, the CPT 8B and 14B after their OPD (two seeds
#   each), the 14B's OPD on the absent-article prompts (nx, two seeds), the
#   14B's GRPO round then OPD (g1, two seeds) and the GRPO round after the
#   OPD of the 8B and of the 14B (the morning's cf rounds, two seeds each),
#   the last ones behind their packaging when it has not ended.
#
# 23 December: the plan waited a week for the login nodes (closed from the
# 16th at 20:21). The hold of the 14B's cf rounds had not been given before
# the closure, so both trained to the end and were packaged and examined:
# they sit this exam too.
#
# Scored by score_counterfactual.py, and the answers that followed memory
# are read before anything is decided from the counts.
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type pcf_exam pkg_id >/dev/null && echo "lanes ok" || exit 1

PD=$E/practical-dev.jsonl
T14=$WORK/eullm_runs/cpt/m14-k10/merged
RG=$WORK/playground-1147/eullm_runs/grpo/r2l-steps-8b-quote/gguf/r2l-steps-8b-quote-q4_k_m.gguf
[ -s "$PD" ] || { echo "!! no practical exam at $PD"; exit 1; }
ls "$WORK"/norms/legislazione_*.chunks.jsonl >/dev/null 2>&1 || { echo "!! no legislation in $WORK/norms"; exit 1; }
[ -e "$R/config.json" ] || { echo "!! no r2l at $R (the 8B's tokenizer)"; exit 1; }
[ -e "$T14/config.json" ] || { echo "!! no CPT 14B at $T14 (the 14B's tokenizer)"; exit 1; }

# 1. the exam, once (login node, seconds)
if [ ! -s "$PCFX" ]; then
    python forge/scripts/make_practical_cf.py "$PD" --norms "$WORK"/norms/legislazione_*.chunks.jsonl \
        --out "$PCFX" || exit 1
fi
echo "exam: $(grep -c '"pratica_cf"' "$PCFX") changed questions, each with its control"

# 2. the models
pcf_exam r2l-steps-8b-quote "$R" "" "$RG"
for n in r2l-k850-g1-opd200 cpt-r2l-k10-opd200 cpt-r2l-k10-opd200s1; do pcf_exam "$n" "$R"; done
for n in cpt-r2l-k10-opd200-cf cpt-r2l-k10-opd200-cfs1; do pcf_exam "$n" "$R" "$(pkg_id "$n")"; done
for n in cpt-m14-k10-opd200 cpt-m14-k10-opd200s1 cpt-m14-k10-opd200nx cpt-m14-k10-opd200nxs1; do
    pcf_exam "$n" "$T14"
done
for n in cpt-m14-k10-g1-opd200 cpt-m14-k10-g1-opd200s1 cpt-m14-k10-opd200-cf cpt-m14-k10-opd200-cfs1; do
    pcf_exam "$n" "$T14" "$(pkg_id "$n")"
done

sleep 5; squeue --me -h -o "%j %T" | grep "exam-pcf-" | sort | uniq -c
