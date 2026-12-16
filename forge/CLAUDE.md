# CLAUDE.md — EULLM Forge (Python)

Loaded automatically when Claude Code works with files under `forge/`.
Project-wide rules (Git, license, architecture) live in the repo root
`.claude/CLAUDE.md` and always apply too.

## Verticalizzazione Strategy

The core value proposition: take a large generalist model and **verticalize** it for a specific domain + language, compressing it to run on consumer hardware.

### Pipeline

```
Base model (14B–72B)
  → 1. Structural pruning (remove MLP neurons/attention heads, minutes on 1-2x A100)
  → 2. Knowledge distillation (teacher→student recovery, days on 2-8x A100)
  → 3. Identity fine-tuning (LoRA: domain corpus + branding, 1-2h on 1x A100)
       ...then MERGED into the weights — an adapter directory is not a model
  → 4. HF-level quantization (AWQ/GPTQ) — SKIPPED for GGUF targets
  → 5. GGUF export: convert to F16, then llama-quantize → Q4_K_M (minutes, CPU only)
Output: 7B Q4 model (~4.5GB) that runs on any laptop with 8GB RAM
```

### A distillation run does not produce a model at the end. It produces one continuously.

Stage 2 writes a `checkpoint-N` every `save_steps`, and **each one is already
a shippable model**. It is a complete LoRA adapter over the student base:
merge it, convert it, quantize it, and you have a GGUF that loads and
generates exactly like the run's final output. Less trained. Nothing else
about it is different.

This is easy to miss because `distill.py` merges the adapter only when the
whole run finishes, which makes the deliverable *look* gated on an epoch that
takes weeks of chained 24 h jobs on a busy cluster. It never was, and treating
it as though it were costs three things that matter:

* **Evidence.** The pipeline can be proven end to end on day three instead of
  week four — and a pipeline nobody has run to the end is a pipeline with
  unknown bugs in its last stage, which is where they are most expensive.
* **Feedback.** Quality can be measured against a real baseline while there is
  still budget left to act on what it says. A loss curve is not a model; only
  a model tells you whether the thing is any good.
* **Risk.** If an allocation expires, a node dies, or a chain breaks mid-run,
  what survives is a *model* rather than a directory of optimizer state.

`forge/scripts/export_checkpoint.py` packages any checkpoint;
`forge/scripts/leonardo/sbatch_export_gguf.slurm` does it on a cadence without
being asked, on the **serial partition** — merging is elementwise arithmetic
and GGUF conversion is CPU-only, so neither belongs inside a GPU job, where it
would spend A100 time on addition and stall the training loop while it ran.

Corollary worth stating because it inverts the usual instinct: **`save_steps`
is not only a crash-recovery knob.** It is also the sampling rate of the
deliverable, and the interval at which a run can be evaluated at all.

### Packaging without measuring is half a loop

The export job also **evaluates** what it packages: after each GGUF it runs
`perplexity_compare.sh` against a fixed base model on a fixed held-out corpus
and appends a row to `exports/perplexity.csv`. The quality curve then builds
itself alongside the run.

This was added because the alternative had already happened. On 20 September
three perplexity measurements were run by hand, twenty minutes each, and the
results existed only in a terminal scrollback — not a record, and not
something a report can cite. Worse, nothing was watching: a run that had
stopped improving, or started getting worse, would have said so only whenever
somebody next remembered to check, which on a four-week chain is a lot of
allocation spent on a hypothesis nobody is testing.

Three properties, each of which is the reason it is safe to leave running:

* **The base is measured once.** For a fixed (base, corpus, chunks, ctx) its
  perplexity is a constant, and it costs as much as the student's. It is
  cached under a key that includes the corpus size, so regenerating the corpus
  invalidates the entry instead of silently producing a plausible delta
  against a corpus the base was never measured on.
* **Evaluation never fails the export.** The GGUF is the deliverable; the
  number is a comment on it. A lost measurement is a missing row, a failed
  export is a missing model.
* **The inputs are checked before the expensive part**, not after — same
  lesson as the quantizer pre-flight, which was added after a ten-minute merge
  died at conversion for want of a binary.

Build the two inputs once per project: the base GGUF via `quantize_to_gguf.sh`
on the untouched student base, and the corpus via `make_ppl_corpus.py` from
`val.jsonl`. Interpreting what comes out is a separate discipline — a held-out
in-domain corpus answers "did this help on this domain", not "is the model
correct", and the two get conflated exactly when the number is flattering.

**Two ordering rules, both found as real bugs in July 2026 and both easy to
reintroduce:**

1. **Identity comes before quantization, and its adapter must be merged.**
   `fine_tune_identity` returns a LoRA *adapter* path, not a model.
   `pipeline.py` used to assign it to a local variable, log it, and never wire
   it into `current_model_path` — so stage 5 exported the pre-LoRA weights and
   `eullm forge --identity "…"` produced a GGUF with no identity, after paying
   for the training. Any change to `run_pipeline` must keep the exported path
   descending from the identity stage; `test_pipeline.py` asserts exactly that.
2. **AWQ/GPTQ is not on the GGUF path.** llama.cpp's `convert_hf_to_gguf.py`
   reads fp16/bf16 safetensors and cannot process `qweight`/`qzeros`/`scales`
   tensors, so "AWQ then GGUF" fails at the last stage after the whole
   pipeline has run — and it is a redundant second quantization anyway, since
   `llama-quantize` is what produces Q4_K_M. The shipped profiles set
   `quantization.method: none`; `_validate_stage_combination` rejects the
   contradictory combination up front rather than letting it fail late.

### Demo Models (Phase 1)

| Model | Domain | Source | Target | Languages |
|-------|--------|--------|--------|----------|
| `eullm/legal-it-4b` | Italian law | Qwen3-30B-A3B-Base | 4B Q4 | IT, EN |
| `eullm/medical-de-7b` | German medicine | Qwen3-14B | 7B Q4 | DE, EN |
| `eullm/finance-fr-7b` | French finance | Qwen3-14B | 7B Q4 | FR, EN |

## Compute Infrastructure

### Leonardo: the shape of a job that starts. Check every submission against this.

Every rule here was learnt by losing hours to its opposite. Before giving the
user an `sbatch`, a chain or an `scontrol update`, check it against all of
them, and look for what the scripts' headers already measured before
proposing a new request shape.

**What the Fast Lane's queue does (AIFAC_F02_1400, `fastlane_probe.sh`, 3-11-2026):**
the shapes of rules 1-2 were Playground measurements of September, and on the
Fast Lane's first day they no longer held. 3-GPU jobs started in 13-20 s at
**every** wall time up to 24 h, `boost_qos_lprod` too; a whole node for 2 h in
7 min; 4 nodes for 2 h in 29 min; two 4-node jobs ran side by side (32 GPUs)
98 s after submission; whole nodes for 8-24 h, 2, 4 and 8 nodes all started
after 105-114 min. No limit of our own on GPUs, jobs or wall time; the
partition caps a job at 24 h and 64 nodes. One day's reading, so the rules
below are the starting point and the probe is run again when the queue
seems to change (`docs/cineca/fastlane-plan.md`, "Il primo giorno").

1. **Two-hour links by default; longer only on a day the queue says so.**
   On 4-11-2026, a day after the probe above, 7,025 jobs were pending in
   `boost_usr_prod` (3,688 on 2026-09-22), no node was idle, and our 3-GPU
   jobs of 24 h got no planned start at all, although our priority (144,400)
   was above the 90th percentile of the queue (143,054): the same backfill
   problem as in September, so priority is not the lever, the wall time is.
   Chains of 2 h links (`submit_chain.sh ... -t 02:00:00`, `save_steps` well
   inside a link, e.g. 50) start; a 24 h link starts only when the machine is
   quiet. Before giving the user a longer link, check that day's queue
   (`squeue --me --start`, or `fastlane_probe.sh` with `FLP_HOLD=1`): planned
   starts for long jobs, or the long probes started within minutes. Whole
   nodes and multi-node jobs follow the same rule and wait longer.
   The same afternoon a ladder of probes found the edge: **1-GPU jobs of
   30 min, 1, 2 and 4 h started in 16-24 s, while 2- and 3-GPU jobs, even of
   one hour, got no planned start.** On a day like that the work is cut into
   1-GPU jobs (one teacher `llama-server` per job, 4B-9B models in bf16,
   exams of small models), and the multi-GPU chains stay queued for the
   holes that open later.
   The evening after (probe of 4-11 20:37, after the storage outage): 3-GPU
   jobs started in 10 min (2 h), 30 min (4-8 h) and **50 min (24 h)**; whole
   nodes, from 1 to 8 and from 2 to 24 h, waited 9.5-10.3 h and all started
   between 06:05 and 06:54. So multi-node work submitted in the evening runs
   the next morning, and on a day like that 3-GPU links can be longer than
   2 h; `docs/cineca/fastlane-infrastruttura.md` keeps the series.
   On 7-8 December even the night was not enough: whole-node CPT chains
   (1 and 2 nodes, 2 h links) had no planned start after 14 hours while
   3-GPU jobs started in minutes. **A whole node is not a shape to plan
   on**: a job that needs more than three GPUs' memory spreads over three
   GPUs of two nodes (`sbatch_cpt_full.slurm -N 2`), or keeps its optimizer
   state on the node's memory, and asks for whole nodes only as an option.
   On 9-12-2026 (9,108 jobs waiting) 1- and 2-GPU jobs started within
   half an hour and no 3-GPU one did: **what can run on two GPUs asks for
   two** (the judge since that day), and waiting 3-GPU jobs that can are
   moved in place with `reshape_pending.sh` (`scontrol update`, read back).
2. **Three GPUs, 24 cores, 340 GB — all three numbers — for a part of a
   node.** Four GPUs or 32 cores make the job exclusive: ask for that only
   when the whole node is meant (rule 1), never by accident through the
   cores or the memory. One-GPU jobs: 8 cores, 120 GB.
3. **Changing a queued job:** `scontrol update` takes memory in MB
   (`MinMemoryNode=348160`, not `340G`), and one invalid field fails the
   whole update silently for the others. And a field can be taken while
   another that depends on it is not: `CPUsPerTask=16` left `MinCPUsNode` at
   24 until it was set as well (2026-12-09). Read the result back with
   `scontrol show job`; if a field cannot be changed, cancel and resubmit with
   explicit `--gres/--cpus-per-task/--mem/-t` (dependents first, so nothing
   behind them starts).
4. **The serial partition is small:** `lrd_all_serial` allows 10 queued and
   2 running jobs per user. Keep it for packaging only; evaluation and
   anything that can, go on `boost_usr_prod` with one GPU.
   Read from Slurm on 2026-12-01: the partition's QOS is `lrd_all_serial`
   (`MaxSubmitPU=10`, waiting dependents included; `MaxJobsPU=2`;
   `MaxTRESPU=cpu=8,mem=30800M,node=1` for all of a user's jobs together;
   4 h), so two packaging jobs of 30 GB each do not run side by side: one
   at a time. `qos_mserial` exists too (cpu=20, mem=77000M a user, 4 h, no
   submit limit, `OverPartQOS`), but our account does not have it
   (`Invalid qos specification`); asked of CINECA on 2026-12-01 (fastlane-plan, question 8): refused on
   12-03 (reserved to a CINECA service), MaxSubmitPU 20 offered instead.
   `submit_grpo_round.sh` and `lanes.sh` read the limit from the QOS
   (`sacctmgr`, 10 when unreadable); past it they send the packaging to one
   GPU of `boost_usr_prod`. Read again on 2026-12-12: still 10 and
   `mem=30800M`, the 20 and the 62 GB asked for on 12-04 not applied; and
   the partition's two nodes (login08, login13) down after the security
   incident. While they are, `export SERIAL_LIMIT=0` sends every CPU step to
   one GPU, and a serial job already queued moves there in place
   (`scontrol update Partition=boost_usr_prod Gres=gpu:1,tmpfs:10g`, then
   CPUs and memory, read back); `status.sh` flags a job waiting on nodes
   that are down.
5. **Never install into the shared venv** (`$WORK/eullm_venv`), not even
   from a script: no `pip install --upgrade`, never torch or transformers.
   Extra libraries go to a `--target` directory on PYTHONPATH for the jobs
   that need them (setup_grpo_libs.sh). The known-good state is
   `$WORK/eullm_venv-known-good-2026-10-01.txt`; restoring is
   `pip install -r` of it, not guessing versions.
6. **Space:** `$WORK` is 1 TB for everything we produce. A merged 8B is
   17 GB, a 14B 28 GB, plus the same again while converting to GGUF. Check
   `df -h $WORK` before adding models. **Downloaded base models go to the
   fast scratch** (`/leonardo_scratch/fast/<project>/models`), not to
   `$WORK`: they can be downloaded again, `$WORK` reached 96% on 2026-10-10
   with two downloads. Already on `$WORK`, they are moved with
   `move_to_scratch.sh`, which copies then swaps for a symlink and so stops
   no job. The scratch is purged: never put there what only we can produce.
   It has a 1 TB quota of its own, full on 2026-10-24 with merged GRPO
   rounds: check it too (`df -h`, never `cindata`, hours old).
   See the runbook's "Storage".
   **A round's merged weights are disposable; its adapter and its `start`
   are not.** Our cleanup (`prune_merged`) removes packaged rounds' merged
   weights from the scratch. `remerge` (lanes.sh) rebuilds them from the
   adapter and the recorded start, up the chain as far as needed, so no
   copy is kept per round. A round without `start` cannot be rebuilt: the
   trained 9B of October was lost that way (experiments log, section 33).
   The starting models every plan uses are kept on `$WORK/models-keep`.
7. **Every submission is idempotent and gated:** it checks the inputs exist
   and that the same chain is not already queued, and stops at the first
   failed check, so running it twice cannot duplicate jobs.

8. **Planned work does not wait on a person.** Each line of the plan has
   its next step queued behind the one before it (dependencies, chains, a
   job that submits its own follow-up). Every message that ends a piece of
   work says what is running and what each line does next; when a line has
   no next step queued, the same message proposes the one that answers the
   next question of the plan. Nothing is queued that answers none. On
   2026-10-04 a whole day went by with nothing queued, and it was the user
   who noticed. `status.sh` flags a queue with no GPU job in it with `[!!]`.
   **When the user leaves, the queue holds what each line does next, sized
   from when each chain ends, not from how much there is.** On 2026-11-05
   the user left for the day with "the day covered": a rewrite pass
   estimated at hours had 8,900 items left and ended in 26 minutes, the
   other chains ended by 08:40, nothing was queued behind them, and the next
   steps waited eleven hours for the user. Before saying a day is covered:
   write down when each queued chain ends (steps left × seconds a step, or
   items left ÷ items an hour, from its own log), and queue the next steps
   behind the earliest ends until the last one is past the next time the
   user is back. And a run that diverges stops: the trainers skip a
   non-finite loss and stop for good after a few in a row
   (`ngram_train.py --max-bad-steps`), since the LoRA control of that night
   trained on NaN for its last twenty hours.

Rules 1 and 2 are also enforced by the build: `tests/test_leonardo_job_shape.py`
fails CI for any `boost_usr_prod` script over 2 h, over three GPUs, or over
8 cores and 123 GB per GPU. Written down, the rules were still broken by the
next new script; checked, they cannot be. The whole-node scripts of the
finished phases are listed in that test with their reason.

- **EuroHPC Leonardo Booster (CINECA) — Fast Lane EHPC-AIF-2026FL01-1400**: 30,000 GPU-hours (7,500 node hours), 02/11/2026 → 02/02/2027, no extension; plan in `docs/cineca/fastlane-plan.md`. It follows the Playground EHPC-AIF-2026PG01-1147 (1,250 node hours, 02/09/2026 → 02/11/2026). Nodes have 4x A100 **64 GB** (not 96 GB — single-GPU memory budgets do not apply there), max walltime 24 h, no internet on compute nodes. Use the `leonardo/` training configs and `forge/scripts/leonardo/`; runbook in `docs/leonardo-runbook.md`.
- **EuroHPC JUPITER Booster (JSC) — awarded EHPC-AIF-2026PG01-1434**: 5,000 GPU-hours, two months, dates set by JSC. Nodes have 4x GH200: H100 **96 GB** HBM3 with a 72-core **aarch64** Grace each — every wheel must exist for aarch64, and the 30B-A3B teacher fits one GPU in BF16 (one run = 2 GPUs, two runs per node). The probe ran on 14-10-2026: the site's PyTorch module (torch 2.9.1, sm_90) with a venv on top for the rest (`forge/scripts/jupiter/setup_venv.sh`, `env.sh`), never a second torch from pip; nodes are exclusive, so a job is a whole node with two runs side by side. Plan, probe results and deliverables in `docs/jupiter/allocation-plan.md`.
- **EU Cloud (preferred)**: Seeweb (IT), Hetzner (DE), OVH/Scaleway (FR) — GPU servers with A100/H100/RTX PRO 6000
- **Fallback**: HuggingFace Inference Endpoints, dedicated GPU hosting (GPU-Mart and similar)
- **Single-GPU budget**: 94-96 GB VRAM hosts (H100 NVL, RTX PRO 6000 Blackwell) — fits LoRA distillation pipeline up to 32B teacher + 7B student
- **Key constraint**: distillation needs teacher + student in VRAM simultaneously; consumer GPUs (≤24 GB) handle only LoRA fine-tuning and quantization

## A change for Leonardo is done when it is ON Leonardo, not when it is merged

The user merges every PR and runs every command on Leonardo; nothing reaches
the cluster by itself. A fix merged on GitHub but not pulled there changes
nothing — and on 2026-09-25 that cost real runs: stage-3 jobs were submitted
before the chat-token fix had been pulled and had to be held and re-released,
and the user had to ask, more than once, why the pull was never mentioned.

So whenever a change that affects Leonardo is pushed, the to-do given to the
user always carries BOTH steps, together, in the same message:

1. merge the PR on GitHub;
2. the exact pull on the exact checkout(s) that run it, with a one-line check
   that the change arrived (e.g. `grep -c "<new function>" <file>` → `1`).

Which checkout runs what — find it rather than assume it:
`squeue --me -h -o "%j %o" | sort -u` prints each job's script path.
As of 2026-09-25: `$WORK/eullm` (main) runs export, generation, queue stats and
stage 3; the distillation chains run from pinned trees (`$WORK/eullm-v12` for
split and r32, `$WORK/eullm-8b` for 8B), updated file by file with
`git -C <tree> checkout origin/main -- <file>`, never a blanket pull.

Two traps worth stating each time they apply:
* `sbatch` stores a copy of the batch SCRIPT at submission. A pull changes the
  Python a queued job will import, but not its `.slurm` — a job queued before
  a `.slurm` change runs the old one.
* Never tell the user to submit jobs that depend on a change until the check
  above has printed the expected value.

## Automation is tested with the thing it waits for, and checked every morning

On 2026-09-27 the open-book generator wrote an EMPTY `.done` marker and
`submit_when_ready.sh` counts only non-empty files, so stage 3 waited all
night behind a watcher that said "not yet" every twenty minutes. Each half
had its own passing test; nobody had run one after the other. Rules:

* **A producer and its consumer are tested together.** Anything that waits
  for a file (watchers, `--need`, dependent jobs) gets a test that feeds it
  the file the real producer writes — see `tests/test_submit_when_ready.py`.
  A stub of the producer's output does not count: the stub is exactly where
  the two drift apart.
* **Messages to the user carry only commands to run NOW.** Commands for later
  go in a later message. Anything conditional ("when X is done, run Y") is a
  watcher or a dependency, never the user's job to time; the user runs what
  is sent, in order, as soon as it arrives.
* **Every morning starts with `bash forge/scripts/leonardo/status.sh`**: what
  is running, what died or ended suspiciously fast, what waits on what, and
  a `[!!]` line for each thing that needs a human. If it finds a problem
  whose shape it did not know, teach it that shape.

## The server that answers is part of the measurement

Since 2026-11-20 Forge's jobs on Leonardo serve teachers and checkers with
the EULLM Engine built from the checkout (`build_engine.sh`, `--engine`,
`VR_ENGINE`; `docs/cineca/leonardo.md`, "The engine from main"), not with
llama-server. It answers as llama-server does, but not word for word: of 198
answers at temperature 0, 55-65 were identical between the two, as between
two builds of llama-server. Rules:

* **An exam series keeps one server.** Models compared with each other are
  examined through the same server and the same build; moving a series to
  the engine re-examines its baselines through it, or the series stays on
  llama-server to its end. **PI, 2026-11-20: the exams stay on llama-server
  to the end of the legal-it series** (no baselines re-examined for a
  server change); a new series may start on the engine.
* **Training rows come from `$WORK/eullm_runs/clean/`** (`clean_corpus.py`):
  nothing on a held-out set's articles, no question-like row on a
  development set's. The corpora were written from every article until
  2026-11-20 (experiments log, section 28); a held-out exam is given only to
  a model trained on clean files, and a new corpus is cleaned before
  anything trains on it.
* **The corpus says who served it.** A row keeps its teacher; a pass
  through a new server or engine commit is named in the experiment log
  beside its results.
* **A speed is compared on the same settings.** Before saying one program
  is faster, read both servers' settings (batch, micro-batch, KV layout,
  context a slot, flash attention) from their logs or sources: on
  2026-11-20 the engine's quarter over llama-server was its shared KV pool,
  and llama-server matched it when told to (`--kv-unified`).

## A number decides nothing until the answers behind it are read

Every grader we have -- the GRPO rewards, the exam's abstention check, the
judge -- has scored right answers wrong, and each time the number alone
pointed at the wrong conclusion. Between 2026-10-20 and 10-23: the deadline
reward missed "60 giorni, non 30" (0.17 instead of 0.40); the procedibility
reward missed every correction (0.05 instead of 0.69); the ruling reward
stopped at the full stop of "Cass." and a round trained on it; the teachers'
practical exams had died at load time and were compared for three days as
if measured; and the judge failed five right abstentions in the three-step
format on devbig without the note, so every candidate seemed to "lose" a
skill it had. Five of these six were found by reading answers. Rules:

* **Before a comparison decides anything** (a promotion, a recipe dropped,
  a "saturated" or "cannot be learnt"), read at least five questions each
  way: `compare_graded.py --show 5` prints them with both answers and the
  judge's reasons. A loss nobody read is not a loss yet.
* **A grader is checked in both directions**: that it passes the right
  answers the model actually writes, and that it fails wrong ones. A reward
  too lenient looks like saturation; one too strict looks like a skill the
  model lacks.
* **When the answer format changes, every grader is checked again** on
  answers in the new format (the three-step format arrived on 10-20; the
  judge was not checked on it until 10-23).
* **A run that "finished" is opened** before its numbers are used: an exam
  that died writes no answers, and a table built without them still prints.
* What a check overturns goes into `docs/legal-it-experiments.md` beside the
  conclusion it replaces.

## Base Models

Only fully permissive licenses:
- **Qwen 3** — Apache 2.0 (primary choice, best multilingual)
- **Mistral** — Apache 2.0 (European company)
- **DeepSeek** — MIT
- **GPT-OSS** — Apache 2.0
- **Falcon 3** — Apache 2.0
- **Gemma 4** — Apache 2.0 since its release (2026-03), Base models included
  (E2B, E4B, 12B, 26B-A4B MoE, 31B). Earlier Gemma (2, 3) stays out: the
  Gemma Terms of Use carry use restrictions. Gemma 4 is a multimodal
  wrapper (`Gemma4ForConditionalGeneration`, text under `text_config`) and
  needs transformers 5.5+ (the 12B 5.10+): check the venv can load it
  before planning a run on it, and never upgrade the shared venv for it.

**One exception, decided by the PI on 2026-11-04: Qwen3.8-Flash-Next**
(`Qwen/Qwen3.8-Flash-Next`, 180B, 10 of 512 experts active, native hashed
3-gram tables), under the **Qwen Community License 1.0**, not Apache 2.0.
The licence allows use, fine-tuning, derivative works, distribution and sale,
and does not forbid training other models on it or on its outputs. Its
conditions: the copyright and licence notice travels with every copy and
derivative; a licensee that runs a *Model as a Service* (third parties
reach the model through an API or a hosted endpoint) or an *AI Work
Assistant* business (coding or office productivity) needs a separate licence
from Qwen for commercial use, derivatives included; internal use is exempt
as long as nothing of the model, its outputs or its capabilities reaches a
third party. So: allowed for research, as a teacher, and as the base of
models sold on-premises; **before any of its derivatives, or a student it
taught, is offered through an API, the separate licence is obtained first.**
Every model card of a derivative says so.
Read again on 2026-11-12, the licence text says less than this rule assumes,
and the rule stays the cautious reading: it does not define "derivative
works" and says nothing of training on outputs or of distillation; it has
no pass-through clause binding downstream recipients (only the copyright
notice travels with copies); and the separate licence is required of **the
licensee** (I3K) "before Using the Software" for commercial purposes **if
the licensee or an affiliate runs a Model as a Service** ("giving a third
party access to language model inference or fine-tuning") or AI Work
Assistant business, internal use exempt only if neither the Software nor
its outputs reach a third party. So the question to settle before a
Flash-Next-taught model ships is not only the customers' SaaS but whether
I3K itself runs a hosted inference business. **The PI's answer
(2026-11-17):** Flash-Next itself will never be served to third parties,
but the verticals may be, by I3K, one day. Read with the clause above, that
is the case it names: a licensee that runs a Model as a Service needs the
separate licence before using Flash-Next commercially, whatever model it
serves. So Flash-Next may teach, check and be measured now (the PI's
decision of 11-04 stands); **before a vertical it taught, or any model,
is served to third parties by I3K, the separate licence is obtained from
Qwen**, or that vertical is rebuilt from Apache 2.0 teachers alone. Every
corpus row and every pair keeps its teacher (`law_rewrites.py` writes
`teacher` in each row), so a corpus without Flash-Next's rows can be
rebuilt at any time; nothing taught by Flash-Next is mixed in without that
label. Every other Qwen model used so far
(Qwen3, 3.5, 3.6, 3.8-27B) is Apache 2.0; check each new one, the same family
does not mean the same licence.

Llama (Meta) is excluded from the default catalog due to "Built with Llama" branding requirement.
