# Allocation plan — EHPC-AIF-2026PG01-1147

> 1,250 node-hours on Leonardo Booster, 02/09/2026 → 02/11/2026.
> Operational runbook: [`leonardo-runbook.md`](leonardo-runbook.md).
> Architecture decisions: [`adr-001-offline-distillation.md`](adr-001-offline-distillation.md).

## The calendar

From 09/09 to the 02/11 deadline is 53.5 days, or 1,284 hours. The remaining
allocation is about 1,235 node-hours: about what one node running for the
whole period uses. The plan is set by the calendar, not by the hours.

### Work ready in the queue

An imperfect experiment sitting in the queue produces a measurement; an empty
queue produces a line missing from the final report. On 2026-09-09 the old
Phase 2 was set aside to save 170 node-hours as "the worse path"; the hours
are there, and as a genuine end-to-end A/B baseline it answers a question
the report asks — see the backlog below.

### The Final Report

The Final Report to EuroHPC (see below) records what the allocation was used
for, and why any part of it was not.

## What the current plan uses

| | node-hours |
|---|---:|
| Phase 1 — continued pre-training | ~83 |
| Pilot — designs, K, teacher topology | ~10 |
| Phase 2 — distillation, new pipeline | ~170 |
| Phase 3 — GGUF export (serial partition) | 0 |
| **committed to the critical path** | **~265** |
| **remaining** | **~970** |

Roughly a fifth. The backlog below holds the work worth doing with the
rest.

## Measured, 2026-09-11

Not projections. From `queue_stats.py` and `budget.sh`, nine days in.

| | |
|---|---:|
| node-hours consumed | 60.9 |
| calendar since 02/09 | 226.3 h |
| — at least one job running | 60.9 h (26.9 %) |
| — idle, cluster full | 7.2 h |
| — idle, queue empty | 158.2 h |
| mean nodes while busy | 1.00 |

**Waiting for Leonardo was the smaller part.** Seven hours waiting on a
full queue against a hundred and fifty-eight with nothing submitted, almost
all of it between 02/09 and 08/09 while the pipeline was still being debugged.

The single largest resource wait so far is dated and worth quoting: the
Phase-1 chain stalled **from 2026-09-10 21:07 to 2026-09-11 04:13**, 7h06m,
because no node was free when the second link timed out. The handover before
it took three minutes. A queued chain does not guarantee continuity.

So work that should run without gaps runs as more than one chain. The QoS
permits 256 nodes and 1,000 submitted jobs per user, and
`boost_usr_prod` has `OverSubscribe=NO`, so parallel jobs never share
hardware. Nothing in the scheduler limits us — only having work ready.

### In flight

- **Phase 1** — chain of four, `56803262 → 56818854 → 56818982 → 56912622`.
  Two links have timed out at 24 h as designed; epoch 0.6164 at the last
  reading, loss 1.652 → 1.269. Expected to finish 12-13/09 at ~85-95 node-h.
- **v1.1 pilot** — running beside it from a second checkout, `$WORK/eullm-v11`,
  so the frozen chain keeps its own tree. P6 (int8 teacher against bf16) is
  queued; P1, P2 and P3 follow. See
  [`paper/v11-pilot-preregistration.md`](paper/v11-pilot-preregistration.md).
- **Accounting** — `sbatch_queue_stats.slurm` re-submits itself daily until
  02/11 and freezes each snapshot to JSON, because `sacct` forgets.

## Backlog — ordered by what it gives the project

Each item is a candidate the moment a node frees up.

1. **Old Phase 2 as an A/B baseline** (~170). Two complete models produced by
   two pipelines, which is the comparison ADR-001 Part 11 replaces with
   paired short runs *on the grounds of cost*. Remove the cost and the
   stronger evidence becomes affordable.
2. **A larger student** (~200-300). Qwen3-8B-Base, or a full fine-tune of the
   4B — the latter needs FSDP or ZeRO on the student, which is where sharding
   is genuinely the right tool. "Ability to train a larger student" is
   already a success criterion in ADR-001.
3. **Several students from one teacher pass** (~100-200). This is what makes
   the offline cache pay: the break-even in ADR-001 Part 2 is a count of
   student runs per teacher version, so a plan with three or four students
   moves the architecture decision as well.
4. **The other two demo models** — `medical-de` and `finance-fr`, already in
   the project's Phase-1 deliverables. Corpus work is the blocker, not compute.
5. **Ablations that improve the report** — K at full scale, LoRA rank, the α
   schedule, teacher precision end to end.

Items 1-3 are also the experiments the report most needs: the allocation is
sized for a research programme.

## Final Report to EuroHPC — obligatory

The Principal Investigator must submit a **Final Report within three months
of the allocation completing**, on the EuroHPC JU template, covering the
results obtained and qualitative feedback on the use of the resources. It
goes to EuroHPC Peer-Review, and **failure to submit can disqualify future
proposals from any member of the research group**.

For this allocation: ends 02/11/2026, so the report is due by **02/02/2027**.

Two things follow.

**It is the same document we are already writing.**
[`paper/legal-it-4b-report-outline.md`](paper/legal-it-4b-report-outline.md)
is the technical report intended for Zenodo; the Final Report is its
obligatory sibling. Write once, submit twice.

**Two details still need confirming with CINECA or the EuroHPC portal**, and
were not extractable from the published call PDFs: the exact Final Report
template, and the required acknowledgement wording for publications. Ask
before the report is drafted, not after.

## Measurements this plan depends on

Every number above rests on one measurement — 4.86 s per optimizer step,
from ten hours of Phase 1. It replaced an earlier estimate of 3.6 s taken
from a fifteen-line sample, which produced a 60-hour epoch estimate against
81 measured. Re-derive the plan when Phase 1 finishes and the real total is
known, rather than carrying today's arithmetic forward as if it were fact.

`forge/scripts/leonardo/budget.sh` reports settled, in-flight and committed
node-hours; `saldo -b` alone lags by everything currently running.

**Submitted on 04/11/2026** through the EuroHPC portal (Final Report
upload), on the official template "AI Factories Playground Access Mode |
Final Report" (`EuroHPC_AIF_Playground_Access-Final_Report.docx`, from the
Playground access page of eurohpc-ju.europa.eu). The text as submitted, with
the source of every figure, is
[`cineca/final-report-1147.md`](cineca/final-report-1147.md).
