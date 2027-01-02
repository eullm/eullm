# Calibration: the engine learns the machine it runs on

Status: approved 2 January 2027. Phases A and B measured on the RTX 5070 Ti;
C and D written.

The goal: install EuLLM, download a model, and get the best configuration
found for that hardware, without knowing a single technical parameter. Flags
given by hand always win, and what the engine does today stays as the
fallback.

## Rules

1. **One decision logic.** What chooses the drafts, the cache or the cards
   reads a table of costs and does not know the backend. A backend only
   declares what it can do: capture its graphs, copy asynchronously, share its
   memory with the CPU, hold an expert cache.
2. **No card is the reference.** The values measured on an RTX 5070 Ti are
   the starting values of the CUDA family and of nothing else. Each family has
   its own; hardware nobody measured starts in a cautious mode, which assumes
   that drafts cost more, starts from fewer and trusts its first measurements
   more.
3. **Measured while working.** No benchmark at the start. Only what use does
   not show (memory bandwidth, transfers between cards) is timed at the first
   load, in milliseconds.
4. **Technical data only, on this machine only.** Times, bytes, counts and
   names of devices and models. Never a prompt, an answer, a token, or the
   path of a file.
5. **One change at a time, each with its measurement.** A backend gets a
   strategy by default only after it was measured there: five runs or more,
   medians, and the same answers with the graphs kept and built again.

## Three profiles

What is learned is kept apart by what it depends on, so that a new model does
not start from nothing, nor does a new card.

| Profile | Depends on | Holds | Used again when |
|---|---|---|---|
| Hardware | device, its memory, driver, backend; the CPU and its threads | memory bandwidth, RAM to GPU bandwidth, transfers between cards | the model changes |
| Model | the weights and the draft model (a fingerprint of their metadata, not the file name) | how far the draft's sureness can be trusted, drafts kept, how the experts read grow with the drafts | the hardware changes |
| Execution | both, with the layers on each card, the cache's size, the KV types, the micro-batch, the engine and llama.cpp | time of a step for each number of drafts, time to draft, cost of a change, and the strategy chosen with its reason | the same model starts again the same way |

**What moves the times during use**, and is part of the execution profile:

- *the context in use*, not the one allocated: times are kept in bands (up to
  4K, 16K, 64K tokens, and beyond);
- *concurrency*: with more than one answer at a time a step is another step;
  it is timed apart or not at all;
- *memory pressure*: free VRAM and RAM at load and while writing. Graphs are
  not kept with less than 256 MiB free;
- *time*: a fast average against a slow one. A lasting gap (a hot card, a game
  on the same GPU) makes the engine measure again and is not written in the
  profile as the machine's speed.

**Invalidation.** Another key means another profile, started from the nearest
one with its values held as doubtful. A profile that cannot be read is
ignored.

**Fallback, in order:** the profile; a near one; the family's starting values;
the cautious mode; the choice measured while writing, as today; no drafts.

**As written in phase C.** The RAM is timed once per machine, about a tenth of a
second. The speed of the copies to the GPU comes from the steps that waited for
them. The times by band of the context are those of the choice by sureness; the
choice of one number of drafts keeps a single table, and its probes follow the
context. Drafts run with one answer at a time, so concurrency has no times of
its own yet. Free VRAM is recorded at load and not acted on. Transfers between
cards wait for phase G.

## Where each backend stands

"Measured" means a speed recorded on real hardware; "code" that it is there
and compiles but was never run by us; "off" that it is there and the engine
does not use it.

| | CUDA | ROCm/HIP | Vulkan | CPU only, ARM64 | Metal |
|---|---|---|---|---|---|
| Inference | measured | measured (MI250X) | measured (RX 6700 XT, beside a CUDA card) | measured (CIX P1) | works (testers) |
| MTP head, fixed drafts | measured | measured (MI250X) | code | code | code |
| `--mtp auto`, MTP head | measured | code | code | off: needs a GPU | code |
| DFlash2 drafts | measured | code | measured: +44% on none (RX 6700 XT) | code (run on x86) | code |
| Drafts chosen by sureness | measured: +5.6% with `--mtp auto` | code | measured: +14.4% with `--mtp auto` (RX 6700 XT) | code (run on x86) | code |
| Graph of each length kept | measured | code | measured: a change costs nothing | code (run on x86) | code |
| Commands captured and replayed | measured | off: VRAM grew 1.3-2.5 GiB an hour, no gain | code | not needed | missing |
| Expert cache | measured | measured (MI250X) | off | not needed | not needed |
| Cards given layers by speed | measured, with Vulkan | measured | measured | not needed | not needed |
| Costs kept on disk | code | code | code | code (run on x86) | code |

On a CPU drafts can lose: on the CIX P1, Qwen3.6-35B-A3B wrote 10.15 tokens/s
without and 6.32 with n-gram drafts. The calibration must be able to answer
"none".

**Wrong times cost.** Replayed on 5,039 steps recorded on the 5070 Ti, the
choice gains 9.5% on three drafts always with the right times, 9.0% with
slightly steeper ones, 5.7% with nearly flat ones and 5.0% with much steeper
ones.

With the table of phase B the start hardly matters. Replayed in the same way,
against three drafts always, the machine's real times on the left:

| Machine | Times of the 5070 Ti, never corrected (A) | B from CUDA's start | B from the cautious start | B from the CPU's start |
|---|---|---|---|---|
| RTX 5070 Ti | +9.9% | +9.7% | +9.8% | +9.5% |
| flatter times | +10.3% | +10.1% | +10.0% | +9.5% |
| steeper times | +9.1% | +9.3% | +7.3% | +9.0% |

These are simulations. **Measured on the RTX 5070 Ti** with phases A to C in
the engine and nothing learned before, `--mtp auto` against three drafts
always, 20 questions: +5.6% ±1.1, 19 of 20 faster (prose +4.5%, code +6.7%,
maths +5.7%, edit +5.6%), for 64 MiB more of VRAM. The steps taken without
drafts, to know whether drafting pays, were 64 of 5,346 and cost 0.4%; they
wrote 98 tokens/s against 189 with drafts. Not measured yet: the first answer
of a second start, which goes on from the profile.

## Phases

| | What | Measured on |
|---|---|---|
| A | Two or five drafts a step in `--mtp auto`, CUDA only, with the fallbacks | RTX 5070 Ti |
| B | One table of costs for every choice, starting values by family, cautious mode | RTX 5070 Ti: no loss against A |
| C | The three profiles on disk, invalidation, and a command that says what was learned, which strategies were chosen and why | RTX 5070 Ti: the first answer after a restart |
| D | The benchmark on every platform: memory counters that do not need `nvidia-smi`, and what it takes to reproduce a run (hardware, driver, versions, settings) | all of them |
| E | Vulkan | RX 6700 XT alone; RTX 5070 Ti through Vulkan |
| F | ROCm | Radeon AI PRO R9700 32 GB; MI250X on LUMI, with six hours of stability for the VRAM |
| G | Several GPUs of different makes: whether each pays, PCIe included, measured and not assumed | RTX 5070 Ti and RX 6700 XT |
| H | Metal, and ARM64 without a GPU | testers' machines (M1, M4 Pro, Raspberry Pi 3 to 5), once a release is out. `--mtp auto` stays off without a GPU |

**Phase E, first measures.** Qwen4-35B-A3B Q4_K_M with its DFlash2 draft model,
part of the experts computed by the CPU, 8 answers of 300 tokens:

| tokens/s | none | 3 always | 2 or 5 by sureness | `--mtp auto` before this phase |
|---|---|---|---|---|
| RX 6700 XT | 15.7 | 20.0 | 22.6 | 19.6 |
| RTX 5070 Ti through Vulkan | 50 | 47 | 56 | 52 |

Few answers, so the differences are good to some 6% on the second card. There
`--mtp auto` lost 23% on prose against no drafts: one number for a stretch of
text, changed slowly. A step takes 64 ms without drafts, 105 with two and 153
with five on the first card; 20, 41 and 62 on the second; having the drafts
takes 2 to 5. So "none" can be chosen after seeing how sure the drafts are,
step by step. Replayed on the 1,799 steps of these runs, choosing among none,
two and five gives +7.4% on three always on the first card and +12.7% on the
second, where two or five gives +4.9% and +7.8%, and never falls more than 2%
below no drafts. It is a simulation, and what a draft not checked would have
done is filled in from how sure the draft model was of it. On CUDA it changes
nothing, and there the choice stays the one measured.

**Then measured on the RX 6700 XT**, 12 answers of 300 tokens, nothing learned
before: `--mtp auto` +14.4% ±2.3 on three drafts always, 12 of 12 faster (prose
+12.8%, code +9.1%, maths +21.3%, edit +14.4%), twice what the simulation said.
It had drafts at 98% of the steps and checked none at 30% of them, two at 44%
and five at 24%; a change of length costs nothing. Through Vulkan on the RTX
5070 Ti the new choice was not measured.

D comes before the new platforms because they are all measured with it:

```bash
python3 bench/draft_compare.py EULLM MODEL.gguf --draft DRAFT.gguf --try 0 draft:3 draft:auto --out DIR
python3 bench/draft_compare.py --show DIR/result.json OTHER/result.json
```

RAM, VRAM, power and temperature come from the engine's own Monitor, so there
is nothing to install: NVIDIA's library, the `amdgpu` driver's files on Linux,
and llama.cpp's device list (VRAM only) for the rest. VRAM is the card's, other
programs included, with what was in use at the start beside it. `result.json`
holds the runs and what it takes to do them again: hardware, driver, build,
model, flags and questions; no host name, no folders, no answers. On a slow
machine, `--runs 2 --tokens 200`, the same for everything it is compared with.
