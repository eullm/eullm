#!/bin/bash
# The queue for 2-6 December 2026, while nobody is at the keyboard: six
# separate lanes, each idempotent (lanes.sh), so running this again queues
# only what is missing or what a failure removed:
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-02.sh
#
# A  the clean candidate (r2l-k850-g1-opd200) with the corrected false
#    premises: GRPO then OPD, and the same with a second GRPO seed
# B  the recipe on k10 (Qwen and all eight Gemma samples, clean)
# C  the 4B: a GRPO round on jpn17-k10, then OPD with jpn17 teaching, two seeds
# E  GRPO's own seed variance: g1 with seed 1 on the candidate's knowledge
# F,H  the same on k950 and k1050, queued behind E and A's second seed
# D  knowledge for 5 epochs on the largest clean corpus, r2l and 4B, and the
#    whole recipe behind each (into the weekend)
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type remerge >/dev/null && echo "lanes ok" || exit 1
lanes_status
N=r2l-k850-g1-opd200; PP=$WORK/eullm_runs/premise-v2/grpo.jsonl; P7=$G/prompts-r2q-steps-8b-p7.jsonl
P4=$G/prompts-jpn19-q35-4b-p7.jsonl; [ -s $P4 ] || P4=$P7
D10="$CL/v3s/program.jsonl $CL/v3s/rewrites*.jsonl $CL/gemma-ok/rewrites-*.jsonl $CL/gemma2-ok/rewrites-*.jsonl $CL/gemma3-ok/rewrites-*.jsonl $CL/gemma4-ok/rewrites-*.jsonl"
# A. il candidato con le premesse corrette: GRPO (da ieri) poi OPD; e lo stesso con un secondo seme del GRPO
opd $N-gp-opd200 $G/$N-gp/merged $R "--steps 200" "$(after_pkg $N-gp)" >/dev/null
p=$(grpo $N-gps1 $G/$N/merged 5 $PP "$(after_pkg $N)" "--seed 1"); opd $N-gps1-opd200 $G/$N-gps1/merged $R "--steps 200" "$p" >/dev/null; pA2=$(pkg_id $N-gps1-opd200)
# B. k1050 (da ieri): se manca qualcosa lo rimette
recipe r2l-k1050 $A/k10-r2l/adapter $R $P7 $R 200
# C. il 4B: un GRPO sopra jpn17-k10, poi OPD con jpn17 insegnante, due semi
p=$(grpo jpn17-k10-g1 $G/jpn17-k10/merged 5 $P4 "$(after_pkg jpn17-k10)")
opd jpn17-k10-g1-opd300 $G/jpn17-k10-g1/merged $S4 "--steps 300" "$p" >/dev/null
opd jpn17-k10-g1-opd300s1 $G/jpn17-k10-g1/merged $S4 "--steps 300 --seed 1" "$p" >/dev/null
# E. la varianza del GRPO: g1 con un altro seme sulla conoscenza del candidato, poi OPD
p=$(grpo r2l-k850-g1s1 $G/r2l-k850/merged 5 $P7 "$(after_pkg r2l-k850)" "--seed 1"); opd r2l-k850-g1s1-opd200 $G/r2l-k850-g1s1/merged $R "--steps 200" "$p" >/dev/null; pE=$(pkg_id r2l-k850-g1s1-opd200)
# F e H, dietro E e A2 (giovedi-venerdi): lo stesso su k950 e su k1050
a=$(after_pkg r2l-k950); p=$(grpo r2l-k950-g1s1 $G/r2l-k950/merged 5 $P7 "$pE${a:+:$a}" "--seed 1"); opd r2l-k950-g1s1-opd200 $G/r2l-k950-g1s1/merged $R "--steps 200" "$p" >/dev/null
a=$(after_pkg r2l-k1050); p=$(grpo r2l-k1050-g1s1 $G/r2l-k1050/merged 5 $P7 "$pA2${a:+:$a}" "--seed 1"); opd r2l-k1050-g1s1-opd200 $G/r2l-k1050-g1s1/merged $R "--steps 200" "$p" >/dev/null
# D. conoscenza piu lunga (5 epoche) sul corpus pulito piu grande, r2l e 4B (~2,5 giorni), poi la ricetta intera da sola (sabato-domenica)
k=$(knowledge k11-r2l $R 30 "$D10" "--epochs 5 --lr 1e-4"); recipe r2l-k1150 $A/k11-r2l/adapter $R $P7 $R 200 $k
k=$(knowledge k11-jpn17 $S4 30 "$D10" "--epochs 5 --lr 1e-4"); recipe jpn17-k1150 $A/k11-jpn17/adapter $S4 $P4 $S4 300 $k
sleep 20; lanes_status | head -3; squeue --me -h -o "%j" | grep -c remerge | sed "s/^/ricostruzioni di pesi uniti in coda: /"
