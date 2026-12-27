#!/bin/bash
# 27 December 2026, night: the 14B's lines of 26-12, mended.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-27-night.sh
#
# 1  The soup of the 14B's two OPD seeds (plans/2026-12-24-soup.sh). On 26-12
#    the night plan's rounds ran the scratch's cleanup, which removed both
#    seeds' merged weights from under the queued averaging job ("no
#    config.json"). They are merged again first now, and held (hold-<soup>
#    beside each, which the cleanup respects) until the soup is written.
# 2  The second CPT of the 14B (cpt-m14-k10-s1): six of its first ten links
#    died at the save that ends a link, most likely because each rank read
#    --stop-after on its own clock; cpt_full.py now decides the stop on all of them together.
#    The run's total steps, its last complete checkpoint and the steps a good
#    link makes are read from its logs; when the links left cannot reach the
#    end, links are added behind the last one (two spare: a link that finds
#    the run done exits at once), and the OPD on it is moved behind the new
#    last link, read back.
# 3  The held-out exam of the OPD's third seed (cpt-m14-k10-opd200s2): seeds 0
#    and 1 answered 47 and 44 of the practical held-out's 70, 178 and 186 of
#    the statute's 233, the 8B candidate 41 and 183; a third seed tells how
#    far apart seeds fall on the held-out before the recipe is compared.
# 4  Closed-book answers written to $WORK/eullm_runs/cpt by the night plan of
#    26-12 as it was before #1695 (one exam still queued) are moved to the
#    closed-book directory once the exams queued now have ended.
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type opd heldout_exam remerge >/dev/null && echo "lanes ok" || exit 1
grep -q "def any_rank" forge/scripts/cpt_full.py || { echo "!! cpt_full.py without the shared stop: pull first"; exit 1; }
sinfo -p lrd_all_serial -h -o %t 2>/dev/null | grep -qE "^(idle|mix|alloc)-?$" || export SERIAL_LIMIT=0

CR=$WORK/eullm_runs/cpt
CS=$CR/m14-k10/merged
M14=$WORK/models/Ministral-3-14B-Instruct-2512
RP=$WORK/eullm_runs/memory-replay/openbook-v06.text.jsonl
# the corpus of plans/2026-12-26-night.sh, as its links were given it
D10="$CL/v3s/program.jsonl $CL/v3s/rewrites*.jsonl $CL/gemma-ok/rewrites-*.jsonl $CL/gemma2-ok/rewrites-*.jsonl $CL/gemma3-ok/rewrites-*.jsonl $CL/gemma4-ok/rewrites-*.jsonl"
# shellcheck disable=SC2086
D10=$(ls $D10 2>/dev/null | tr "\n" " ")
[ -n "$D10" ] && [ -s "$RP" ] || { echo "!! corpus D10 or replay file missing"; exit 1; }
[ -e "$CS/config.json" ] || { echo "!! no CPT 14B at $CS"; exit 1; }

# 1. the 14B's soup
bash forge/scripts/leonardo/plans/2026-12-24-soup.sh | grep -v "^lanes ok" || echo "!! the soup plan stopped: see above"

# 2. the second CPT of the 14B: enough links to reach its end
n=m14-k10-s1
if [ -e "$CR/$n/DONE" ]; then
    echo "cpt-$n: done"
else
    # total steps, last complete checkpoint, most steps a link has made
    read -r total cur per <<< "$(python3 - "$CR/$n/ckpt" logs/eullm-cpt-$n-*.out <<'EOF'
import re
import sys
from pathlib import Path

ckpt, logs = Path(sys.argv[1]), sys.argv[2:]
total = per = 0
for log in logs:
    p = Path(log)
    if not p.is_file():
        continue
    text = p.read_text(encoding="utf-8", errors="replace")
    total = max([total] + [int(m) for m in re.findall(r"\[cpt\] step \d+/(\d+)", text)])
    r = re.search(r"resume from (?:\S*checkpoint-(\d+)|the start)", text)
    saved = [int(s) for s in re.findall(r"\[cpt\] checkpoint-(\d+) saved in", text)]
    if r and saved:
        per = max(per, max(saved) - int(r[1] or 0))
done = [int(c.name.split("-")[-1]) for c in ckpt.glob("checkpoint-*")
        if (c / "trainer_state.json").is_file()]
print(total, max(done, default=0), per)
EOF
)"
    q=$(squeue --me -h -n "eullm-cpt-$n" -o %i | sort -n)
    avail=$(printf '%s\n' "$q" | grep -c .)
    last=$(printf '%s\n' "$q" | tail -1)
    if [ "${total:-0}" -le 0 ] || [ "${per:-0}" -le 0 ]; then
        echo "!! cpt-$n: total steps or steps a link not in its logs (total ${total:-?}, a link ${per:-?}): no links added"
    else
        need=$(( (total - cur + per - 1) / per + 2 ))
        echo "cpt-$n: checkpoint $cur of $total, up to $per steps a link: $need links wanted with two spare, $avail queued"
        if [ "$avail" -lt "$need" ] && [ -n "$last" ]; then
            new=$(CPT_MODEL=$M14 CPT_OUT=$CR/$n CPT_DATA="$D10" CPT_REPLAY=$RP \
                CPT_ARGS="--epochs 4 --lr 1e-5 --seed 1 --stop-after 5400" \
                bash "$L/submit_chain.sh" --after-any "$last" "$L/sbatch_cpt_full.slurm" $((need - avail)) \
                -N 2 -J "eullm-cpt-$n" | awk '/submitted/{id=$3} END{print id}')
            echo "cpt-$n: $((need - avail)) links added, last ${new:-?}"
            first=$(squeue --me -h -n "eullm-opd-cpt-$n-opd200" -o %i | sort -n | head -1)
            if [ -n "$new" ] && [ -n "$first" ]; then
                scontrol update JobId="$first" Dependency="afterok:$new"
                echo "cpt-$n-opd200: first link $first now $(scontrol show job "$first" | grep -o "Dependency=[^ ]*")"
            fi
        fi
    fi
fi

# 3. the held-out of the OPD's third seed
heldout_exam cpt-m14-k10-opd200s2 "$CS"

# 4. the closed-book answers in the CPT directory, moved once the exams end
if ls "$CR"/answers-cb-*.jsonl >/dev/null 2>&1 || queued eullm-exam-cb; then
    if queued eullm-cb-move; then
        echo "closed-book answers: move queued already"
    else
        ids=$(squeue --me -h -n eullm-exam-cb -o %i | tr "\n" ":")
        # shellcheck disable=SC2046
        echo "closed-book answers: moved by job $(sbatch --parsable $(cpu_part) -t 00:05:00 \
            ${ids:+-d afterany:${ids%:}} -J eullm-cb-move -o "$CR/cb-move-%j.out" \
            --wrap "find $CR -maxdepth 1 -name answers-cb-\*.jsonl -exec mv -nv {} $C/ \;")"
    fi
fi

sleep 5
squeue --me -h -o "%j %T %D" | sed "s/-[0-9]* / /" | sort | uniq -c
