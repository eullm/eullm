# EHPC-AIF-2026PG01-1434 on JUPITER Booster — project dossier

*Porting and scaling a teacher–student verticalisation pipeline for European
domain-specific LLMs to Grace Hopper.* EuroHPC AI Factory Playground, JUPITER
Booster (JSC), 5,000 GPU-hours over two months, budget `e-aif-2026pg01-1434`.
Principal Investigator: Francesco Marchetti, I3K Technologies Srl (Milan).

This dossier is the running record of the allocation: what was set up, what
was measured, what went wrong and how it was fixed, and what the hours were
spent on. It is kept with the code (`docs/jupiter/dossier.md` in the EULLM
repository) and updated as the work goes; the working notes behind it are in
`docs/jupiter/allocation-plan.md`. Every figure below comes from a job on
JUPITER, named by its Slurm job id.

**Last updated: 21-10-2026.**

## 1. At a glance

| | |
|---|---|
| Awarded | 06-10-2026; first job on 14-10-2026 |
| System | JUPITER Booster: 4× GH200 (H100 96 GB HBM3, 72-core Neoverse-V2 Grace) a node, whole nodes only |
| Spent so far | 474.9 GPU-hours (9.5%) by 23-10-2026 in JSC's own count (`jutil user cpuquota`, 72 core-hours a GPU-hour), 4,525.1 left (`tools/jupiter/budget.sh` gives it, with each day's from Slurm's accounting); planned to 15-12-2026, two months from activation (JuDoor shows 31-12-2026, kept as the margin): about 82 GPU-hours a day from 16-10, 20 node-hours, one node busy 85% of the time |
| Codes | EULLM Engine (Rust, llama.cpp), EULLM Forge (Python: PyTorch 2.9.1 of the site, Transformers 5.19, PEFT 0.21) |
| Data on JUPITER | Legislation (Normattiva, EUR-Lex) and public benchmarks; pseudonymised court decisions once JSC's data-protection addendum is signed, asked for on 15-10-2026 (§7) |

## 2. What the proposal committed to, and where each stands

| # | Deliverable | Leonardo baseline (A100 64 GB) | Status on JUPITER |
|---|---|---|---|
| 1 | The pipeline runs on aarch64 + GH200, unattended, evaluation included | runs end to end | Corpus, distillation (a 21-link chain, one epoch of 139M tokens), pair generation, instruction tuning, exam and judge run unattended, job after job (§5.3–5.9) |
| 2 | Distillation throughput per step, teacher in BF16 on one GPU | ~380 optimiser steps/h, teacher on 2 GPUs + student on a 3rd | **548–553 steps/h** with 2,048-token micro-batches, teacher alone on one GPU (§5.2) |
| 3 | Two runs per node (2 GPUs each) | 1 run per 3 GPUs | **Done**: two runs side by side at the same speed (§5.2, §5.3) |
| 4 | Instruction tuning time | 4B, 3,400 examples, 2 epochs: 46 min on one GPU | **24.4 min** for the 4B on 4,272 pairs, 2 epochs, one GH200: 0.34 s a pair against 0.81, 2.4× per GPU; the 8B 28 min; four runs side by side (§5.5) |
| 5 | A faster inference backend for synthetic data generation | 58 tok/s on 3 A100, 30B-A3B-Instruct in plain Transformers | **Done: 2,279 tok/s on one node (4 GH200), same model, EULLM Engine: 39× per node** (§5.4) |
| 6 | Quality on the fixed held-out set | e.g. the 5.11 → 5.92 perplexity regression it caught | A 217-question exam drawn from the law, graded by Qwen3-30B-A3B-Instruct-2507; open book, on pairs that never touch an exam article, Qwen3.5-9B 0.790 and Qwen3.5-4B 0.786 against 0.765 for Qwen3-4B-Instruct-2507 (§5.8) |
| 7 | Go/no-go on the Qwen3.5 family | — | **Go**: trains at near Qwen3 speed with flash-linear-attention and Triton 3.8.0, and its 4B and 9B are the best students on the exam (§5.6, §5.8) |
| 8 | GPU-hours per distillation epoch and per complete vertical | — | Legislation, 3 epochs: **2.98 GPU-hours an epoch a run** unpacked, **0.52 packed** (§5.3) |
| 9 | Energy use and carbon footprint | — | GPU energy per job: generation, instruction tuning, distillation (§6) |

## 3. Log

**25-10-2026**
* GRPO ported from Leonardo, to start from the distilled 9B with the
  false premises (§5.11): `submit_grpo_round.sh` runs a smoke test, the
  training links, the merge, five sets asked open book and their judge, in
  one submission. The policy trains on three GPUs and the judge, EULLM
  Engine serving Qwen3-30B-A3B-Instruct-2507, grades on the fourth; TRL
  1.16.0 is kept out of the venv (`setup_grpo_libs.sh`). The prompts are
  Leonardo's, without the articles of the tests drawn here
  (`filter_grpo_prompts.py`).
* Round g9-r1 queued from the distilled 9B with the premises: of the
  2,816 prompts of Leonardo's r2o, 2,184 kept (1,659 graded by the judge:
  1,144 on what an article provides, 515 practical; 525 by the verifiable
  rewards, 175 of them false premises); 228 dropped as on an article of
  our tests, 404 as repeated. Smoke test 2515386, links 2515387-2515388,
  the five sets 2515389, the start model on the held-out exam 2515390,
  judge 2515391.
* The false-premise round on the students continued on the rest of
  norms-v2 (q35r), the same 1,606 premise pairs and 14,209 open-book pairs
  as dqp, so only the distillation differs: tuning 2515537 (the held-out
  exam judged by 2515538), the LexIA traps and the practical exam
  2515539-2515542, their judge 2515543.

**26-10-2026**
* GRPO round g9-r1 (§5.11): 300 steps in 1 h 59 min of one node
  (2515387; about 24 s a step, the judge on EULLM Engine included). The
  practical exam rose from 67 to 79 of 145 and the held-out exam from 189
  to 198 of 217. The trap tests stayed level, and LexIA moved from 11 to 9.
* The rest of norms-v2 under the false premises (dqr): the 9B 13 LexIA
  traps against 11, the 4B 11 against 9, the practical exam level. But on
  the held-out exam the 9B fell from 188 to 168 open book without the note
  (judge 2515538), and from 189 to 166 asked as the product asks. The 4B
  is at 178-179. The continued distillation costs the held-out exam about
  20 questions.
* GRPO round g9r-r1, from the dqr 9B, same recipe as g9-r1: the held-out
  exam from 166 back to 198 (37:5, p<0.001 strict and lenient, the only
  difference shown of these rounds; judge-free 17:3), LexIA 15 against
  13 (2:0), the practical exam 70 against 67 (8:5), the trap tests level.
  GRPO repairs what the continued distillation cost on the held-out exam,
  and both rounds end at 198.
* Queued for the night: g9-r2 and g9r-r2, second rounds on each line,
  six prompts a step, 400 steps over the whole prompt set in another
  order (2533859-2533863, 2534077-2534087).

**27-10-2026**
* Second rounds. g9r-r2 is the candidate: LexIA 14, held-out exam 200,
  practical exam 81 + 16, trap test 384, rewritten 973. g9-r2 has
  12 / 200 / 77 + 20 / 384 / 964. Paired against dqp-d-q9b:
  - practical exam 21:7, p=0.013 strict, p=0.093 lenient;
  - held-out exam 14:3, p=0.013 strict, p=0.23 lenient;
  - LexIA 5:2;
  - rewritten trap test 16:8.
  The gain is significant strict and not lenient, on every set alike.
* The answers behind the practical exam, five each way. The wins are real:
  the second article the answer needs, cited and applied, where the start
  model cited one and was graded partial or wrong. Three of the five
  losses cite the wrong article, the neighbouring number or the same
  number of another code among the retrieved texts. Counted over the
  whole sets (`citation_check.py`, no judge), GRPO did not bring it:
  - practical exam: answers citing only articles outside the question's
    group went from 19 of 145 (dqp) to 15 in every GRPO round;
  - held-out exam: 1-3 of 217 for every model.
  Answers citing an article outside the group as well grew a little
  (43 to 46), all among the right ones (11 to 18), as the completeness
  gain predicts. The error is old and common: about half of every
  model's wrong practical answers cite an article outside the group (31
  of 57 for dqp, 28 of 48 for g9r-r2), against 13-22% of its right ones.
* The 4B's first round, g4-r1, from dqp-d-q4b with the second rounds'
  settings (2541382-2541387). The vertical of g9-r2 and g9r-r2, GGUF
  Q4_K_M through EULLM Engine (2541390, judge 2541391).
* Waiting for a node: a 6-hour link (2541383) asked for at 09:50 got
  one at 19:55; the vertical (4 h asked) waited 1 h 50 min, the short
  jobs none. The GRPO links are 3 hours from 28-10 (`GRPO_LINK_H=3`).

**28-10-2026**
* The vertical of the second rounds (2541390, 5 minutes of one node:
  conversion 66 s, Q4_K_M 21 s, each exam 83-93 s; judge 2541391), the
  held-out exam open book through EULLM Engine and llama-server. The
  same exam as dqp's vertical (191 open, 187 without the note).

  | Q4_K_M | engine, open | engine, no note | llama-server, open | llama-server, no note |
  |---|---:|---:|---:|---:|
  | g9-r2 | 197 | 197 | 198 | 195 |
  | g9r-r2 | 196 | 194 | 197 | 195 |

  GRPO's gain survives quantisation: 6 to 10 questions over dqp's Q4.
* The 4B's first round, g4-r1 (400 steps of six prompts in 3 h 52 min,
  2541383), against dqp-d-q4b:
  - held-out exam 197 + 2 against 186 + 13;
  - practical exam 68 + 22 against 63 + 22;
  - LexIA 9 against 9;
  - trap test 385 against 383, rewritten 970 against 956.
  It is the 9B's pattern: partials turned complete, the traps level.
* Queued, in 3-hour links: g4-r2 from g4-r1 (2566556-2566561), and
  g9r-r3 from g9r-r2 (2566890-2566897). g9r-r3 is the control the next
  reward must beat: a third round of the same recipe.
* The llama.cpp b11925 test (branch `chore/llama-cpp-b11925`): the first
  build labelled llama-b11925 was made from this branch's checkout, not
  the bump's: `EULLM_REPO`, exported by Forge's env.sh in the same shell,
  overrode the checkout `build_engine.sh` was run from (0.7.93 at
  2401fe4 instead of 0.7.95). To be built again with
  `env -u EULLM_REPO`. `tools/jupiter/sbatch_mtp_compare.slurm` is ready
  for the MTP part.

**29/30-10-2026**
* Third rounds, the same recipe again (seed 2). Judge's grades, correct
  (+ partial where it matters):

  | | LexIA | held-out | practical | trap test | rewritten |
  |---|---:|---:|---:|---:|---:|
  | g4-r1 | 9 | 197 | 68 + 22 | 385 | 970 |
  | g4-r2 | 12 | 199 | 74 + 20 | 387 | 965 |
  | g4-r3 | 10 | **202** | 75 + 16 | 387 | 966 |
  | g9r-r2 | 14 | 200 | **81** + 16 | 384 | **973** |
  | g9r-r3 | **16** | 199 | 75 + 20 | 383 | 968 |

  The 9B has stopped gaining on these prompts. Its third round wins two
  LexIA traps and loses six practical questions, both within what the
  judge moves on its own. The 4B still gains a little on the held-out
  exam, and g4-r3, at 202, is the best model on it of any size. The 4B
  is level with the 9B within 6 questions on the practical exam and 1 on
  the trap tests.
* The citation reward (`--citation-weight 0.3`, c3 rounds from r2 with
  r3's seed, so that only the reward differs):

  | | LexIA | held-out | practical | trap test | rewritten | only-off citations |
  |---|---:|---:|---:|---:|---:|---:|
  | g9r-r3 | 16 | 199 | 75 + 20 | 383 | 968 | 15 |
  | g9r-c3 | 15 | 201 | 79 + 18 | 383 | 968 | 14 |
  | g4-r3 | 10 | 202 | 75 + 16 | 387 | 966 | 20 |
  | g4-c3 | 12 | 200 | 74 + 17 | 386 | 947 | 18 |

  It changed next to nothing: the answers citing only articles outside
  the question's fell by one or two, and every difference is within what
  the judge moves alone, except the 4B's rewritten trap test, 19 lower.
  About 90% of the answers already cite the question's article, so the
  reward had little left to pay for. The wrong citations are a choice
  among the retrieved texts, which this reward does not see. Dropped.
  Since third rounds of the same recipe gave the 9B nothing either, GRPO
  on these prompts is done for the 9B. The candidates stay g9r-r2 (9B)
  and g4-r3 (4B), with g4-r4 running (2603577-2603582) and g4-r3's
  vertical (2603583-2603584).
* Release 0.8.5 (llama.cpp b11925, the bump the reference PC measured on
  28-10) built for sm_90 (label v0.8.5, 78b0093) and queued against the
  engine the jobs use (0.7.90, label sites): c07's 22 points in round
  r-v085 for each (2603819, then 2603821), then Qwen3.5-9B-MTP Q4_K_M with
  and without --mtp 2 on both, one server a GPU
  (`tools/jupiter/sbatch_mtp_compare.slurm`, 2603822).

**31-10-2026**
* The 4B has stopped gaining too:

  | | LexIA | held-out | practical | trap test | rewritten |
  |---|---:|---:|---:|---:|---:|
  | g4-r3 | 10 | 202 + 3 | 75 + 16 | 387 | 966 |
  | g4-r4 | 11 | 203 + 2 | 75 + 20 | 383 | 962 |
  | g4-r5 | 12 | 201 + 2 | 74 + 19 | 384 | 964 |

  The 4B candidate is g4-r3. Its vertical (2603583, judge 2603584), Q4_K_M
  on the held-out exam open book: 201 + 2 through EULLM Engine and 197
  through llama-server; 198 for both without the note. Quantisation costs
  it 1 to 4 questions.
* Release 0.8.5 against 0.7.90 on GH200, c07's points in round r-v085
  (2603819 old, 2603821 new). Across 19 configurations the median ratio
  new/old is 1.01 (0.96-1.08), and none is below 0.95. The lowest is a
  llama-server point (0.96), the same binary in both jobs, so that spread
  is the node's.
* MTP, Qwen3.5-9B-MTP Q4_K_M, one request at a time (2603822, three runs
  each):

  | | writes, story | writes, code | drafts kept, story / code | reads 16K |
  |---|---:|---:|---:|---:|
  | 0.7.90 | 198 | 198 | - | 8,580 |
  | 0.7.90, --mtp 2 | 197 | 197 | none reported | 8,560 |
  | 0.8.5 | 209 | 208 | - | 8,530 |
  | 0.8.5, --mtp 2 | 250 | 321 | 48% / 80% | 7,520 |

  0.7.90 drafted nothing with this model: no drafts reported, and the same
  speed as without the flag. So the kept share cannot be compared old
  against new here. 0.8.5's 48% and 80% match the reference PC's figures
  for the same llama.cpp (50% and 81%). On GH200 0.8.5 writes 6% faster
  without MTP. With --mtp 2 it writes 20% faster on prose and 54% faster
  on code, and reads a long prompt 12% slower.
* Queued for the night: the a1 rounds, g9r-a1 from g9r-r2 (2614847-2614859)
  and g4-a1 from g4-r3 (2614862-2614870), seed 5, six prompts a step,
  400 steps. Leonardo's prompts plus 541 made here
  (`make_grpo_prompts.py --absent-share 1.0`, BM25 retrieval, seed 5):
  every by-topic deadline question is asked twice, once with its article
  among the texts and once without, and the answer must tell the two apart.
  Some of their ids were already among Leonardo's, which were kept, so 266
  are new. In the 2,450 prompts the article-absent questions go from 46 to
  140, the nonexistent ones from 172 to 224, the deadline questions from
  222 to 342. Against r3 and r4, the questions are whether the wrong-article
  answers on the practical exam fall, and whether the held-out exam keeps
  its answers.

**01-11-2026**
* JSC's monthly report: 75,060 of 360,000 core-hours spent (1,042
  GPU-hours, 20.8%) with 34% of the period gone, about 160 node-hours under
  the straight line. Storage: 2.0 TiB of the project's 20 TiB quota, the
  fast scratch (40 TiB) unused.
* Leonardo's allocation ends on 02-11: the legal-it work moves here, along
  the roadmap `docs/research/legal-it-roadmap.md` (phase 0 first: what may
  come to JUPITER, r2l against g9r-r2, a wider index, a regression set; then
  the C1 benchmark, E1-mini, E2-mini). GRPO on the existing prompts is
  closed for both sizes.
* Queued: g9r-r2, g4-r3 and dqp-d-q9b as the product runs them, GGUF Q4_K_M
  through EULLM Engine 0.8.5, hybrid retrieval, no note, on the five sets
  (`sbatch_product_eval.slurm`, 2637245; judge 2637247; roadmap 0.2 without
  r2l, which joins when copied). The memory corpus of the EU acts in Italian,
  paraphrases and lists of elements by Qwen3-30B-A3B-Instruct-2507 Q8_0,
  two chains from both ends of the list, four 6-hour links each
  (`sbatch_law_rewrites.slurm`, 2637980-2637983 and 2637984-2637987). The
  question-and-answer style and the program part wait for the closed-book
  suite, so that no article it asks about is trained on as questions.

**02-11-2026**
* The night's jobs did no work, for two faults.
  - **The EU rewrites:** all eight links ended in two minutes. The memory
    corpus knew only the nine codes' labels and dropped every
    `eurlex_<CELEX>` act. EU acts are now named from their CELEX number
    ("del regolamento (UE) 2016/679", "della direttiva 2011/83/UE").
  - **The product evaluation:** the two 9B models answered only the trap
    test. From 0.8.5 `eullm serve` also opens the chat UI on port 11435, so
    the second engine on a node stopped. Evaluation engines now start with
    `--no-ui` where the binary has it (`1090f8b`).
  - **What was measured:** g4-r3 completed its five sets as the product
    runs it: held-out exam 198 + 1, practical exam 76 + 18, LexIA 10, trap
    test 386, rewritten 958. The trap test alone came out for g9r-r2 (383)
    and dqp-d-q9b (380).
* Queued again: the EU rewrites, two chains of four 6-hour links
  (2653435-2653438, 2653439-2653442); the evaluation of the sets still
  missing (2653443, judge 2653444).
* The Fast Lane on Leonardo, EHPC-AIF-2026FL01-1400, was accepted with
  30,000 GPU-hours for three months. Following the roadmap, the scaling
  runs (E1 at 2-10 B tokens, E2 in three sizes) go there, and JUPITER keeps
  phases 0-4.

**03-11-2026**
* The candidates as the product runs them: GGUF Q4_K_M through EULLM
  Engine 0.8.5, hybrid retrieval, no note (2637245 and 2653443; judges
  2637247 and 2653444).

  | | LexIA | held-out | practical | trap test | rewritten |
  |---|---:|---:|---:|---:|---:|
  | dqp-d-q9b | 11 | 187 + 6 | 60 + 23 | 380 | 971 |
  | g9r-r2 | 12 | 197 + 4 | 76 + 19 | 383 | 975 |
  | g4-r3 | 10 | 198 + 1 | 76 + 18 | 386 | 958 |

  Quantised and served as shipped, the 4B is level with the 9B: the same
  practical score, one question more on the held-out exam, three more
  traps; the 9B leads on the rewritten traps (+17) and LexIA (+2). Against
  their bf16 answers, the Q4 costs g9r-r2 5 practical questions and 3
  held-out ones, and g4-r3 4 held-out ones. GRPO's gain over dqp-d-q9b
  holds in the shipped form: +16 on the practical exam, +10 on the held-out.
* The EU rewrites (2653435, 2653439): 205,654 asked, 4,155 kept. 195,268
  were refused as "number": the request names the act ("del regolamento
  (UE) 2016/679"), the rewrite repeats it, and the check allowed only the
  article's own numbers. The act's numbers are now allowed (checks version
  2, whose refusals of version 1 are asked again). Of the rest, 4,824 were
  truncated, 1,527 refused for length, 184 for another article, and 225
  for deadlines. 15 node-hours went to the refused part.
* JUPITER reserved for JSC's large-scale tests from 10:30 to about 17:30:
  no job of ours could start. Queued behind it: a smoke test of the EU
  rewrites under checks version 2 (2662824), then the two chains
  (2662825-2662827, 2662828-2662830); the general-abilities regression
  (GSM8K, ARC-Easy, ARC-Challenge, 400 items each) of the three GGUFs
  through EULLM Engine (`regression_check.py`, 2662858; roadmap 0.4).
* From Leonardo, rsync from a Leonardo login node to a JUPITER login node
  (a JuDoor key limited to CINECA's addresses; Leonardo's data movers allow
  no onward connection): the program part and three of the four rewrite
  files of the nine codes' memory corpus, the closed-book suite, the devbig
  exam, the practical held-out exam and the live LexIA traps. The fourth
  rewrite file read at 30-40 kB/s on two JUPITER login nodes while the
  others went at 17-52 MB/s, and was left for later; r2l's GGUF and merged
  weights were not at the expected path. No court decision was copied.
* The a1 rounds (GRPO on the prompts with the article left out of the
  texts, from g9r-r2 and g4-r3; bf16, judge), against their start:

  | | LexIA | held-out | practical | trap test | rewritten |
  |---|---:|---:|---:|---:|---:|
  | g9r-r2 | 14 | 200 + 3 | 81 + 16 | 384 | 973 |
  | g9r-a1 | 15 | 198 + 2 | 73 + 19 | 384 | 973 |
  | g4-r3 | 10 | 202 + 3 | 75 + 16 | 387 | 966 |
  | g4-a1 | 11 | 203 + 2 | 72 + 18 | 386 | 956 |

  No gain: one LexIA trap more for each, the practical exam down (8 complete
  answers for the 9B, 3 for the 4B), the rest level. The candidates stay
  g9r-r2 and g4-r3; GRPO on these prompts is closed for both sizes.
* General abilities, GGUF Q4_K_M through EULLM Engine, 400 items a set,
  greedy, no thinking (2662858, roadmap 0.4):

  | | GSM8K | ARC-Easy | ARC-Challenge |
  |---|---:|---:|---:|
  | dqp-d-q9b | 351 | 378 | 348 |
  | g9r-r2 | 350 | 363 | 324 |
  | g4-r3 | 335 | 361 | 345 |

  GRPO left the 9B's arithmetic as it was and cost it 15 ARC-Easy and 24
  ARC-Challenge questions (87.0% to 81.0%). Not yet a conclusion: the
  answers are not saved, so whether it lost the knowledge or the answer
  format (a letter at the end) is not known; and the 4B's start was not
  measured.
* The EU rewrites under checks version 2 (smoke test 2662824): 384 of 400
  kept, 16 refused (3 number, 3 truncated, 2 deadline, 2 other article,
  6 length), 601 a minute on a node.
* Queued for the night: the three candidates as the product runs them on
  the sets copied from Leonardo (devbig, practical held-out, live LexIA;
  2667839), closed book on the closed-book suite (2667840), two judge links
  behind both (2667842, 2667843); the two EU rewrite chains running since
  19:28 (2662825, 2662828).
* The product evaluation can now ask closed book (`PE_CLOSED=1`, no texts,
  roadmap E0) and any sets (`PE_SETS`).
* 30-10: login node jpbl-s01-01 without /e mounted (no home, no project);
  jpbl-s01-02 had it. No job was affected; the nodes stood idle from the
  end of the third rounds to the next submission.

**04-11-2026**
* Closed book (roadmap E0): the 716 questions of the closed-book suite, no
  texts, GGUF Q4_K_M through EULLM Engine, scored by program (2667840):

  | | right | real article recognised | number from heading / heading from number | deadline | penalty | made-up article denied | made-up ruling not confirmed |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | dqp-d-q9b | 176 | 0% | 3% / 10% | 14% | 8% | 100% | 8% |
  | g9r-r2 | 206 | 0% | 3% / 5% | 13% | 12% | 100% | 90% |
  | g4-r3 | 91 | 3% | 2% / 5% | 15% | 17% | 44% | 5% |

  Without texts the models know almost nothing of the articles. The 9B
  ones score by denying: every made-up article and half the real ones
  called nonexistent ("denies-real" 50-51%), the reflex the roadmap counts
  apart. What they know rather than deny is 2-17% a kind; E1-mini must add
  15 points there.
* The sets copied from Leonardo, open book as the product runs them
  (2667839, judges 2667842-2667843): devbig (472) dqp-d-q9b 411 + 19,
  g9r-r2 438 + 11, g4-r3 447 + 6; practical held-out (70) 41 + 8, 45 + 9,
  40 + 10; live LexIA (5) 2 each. GRPO's gain holds on sets never used
  in training or selection: +27 (9B) and +36 (4B) on devbig.
* The EU rewrites with the question-and-answer style and a second sample
  (four links from 22:15): 595,661 rewrites kept in all, 4-6% refused.
* The nine codes' memory corpus completed here rather than copied: the
  rewrites the stalled file held are asked again on the codes, skipping
  those Leonardo wrote (2677072).
* E1-mini written (`memory_cpt.py`, `sbatch_memory_cpt.slurm`): LoRA on
  g9r-r2 over the nine codes' corpus, with 25% of the tokens a replay of the
  post-training (open-book and false-premise pairs, prompt masked) and 20%
  general Italian (a sample of the Italian Wikipedia), packed in blocks of
  2,048 tokens, three epochs; a 30-step smoke test first gives the hours.
* Qwen3.8-Flash-Next authorised by the user for research (Qwen Community
  License 1.0, not Apache 2.0): ~180B stored, a 125B MoE with 6B active,
  a 51B n-gram table at layer 2 and a 4B MTP head, 360 GB in BF16; in
  transformers since 5.19 (`qwen4_exp`, the venv's version), which keeps
  the table off the GPUs. It is the roadmap's phase 3 already built: the
  question is whether the table alone, the backbone frozen, can learn the
  law. A one-hour probe (`flashnext_probe.py`) loads it on one node, asks
  three questions and trains the table a few steps. Not yet a product:
  llama.cpp supports it only in a fork.
* The nine codes' corpus completed (2677072): 5,855 rewrites kept, 206
  refused. E1-mini's data, prepared by its smoke test (2677279): 78,576
  texts of the nine codes (17.2 M tokens), 15,815 replay pairs, 40,000
  Wikipedia articles (42.3 M tokens); three epochs of 31.4 M tokens each,
  55% corpus, 25% replay, 20% general. The smoke test then stopped at
  `warmup_ratio`, gone from TrainingArguments in transformers 5 (now
  `warmup_steps` as a share); its three links, behind it with afterok, did
  not run. The Flash-Next probe (2686808) stopped at the backward: its
  linear attention refuses the module's Triton on Hopper, and the probe
  had not put libs-qwen35's Triton 3.8 first. Both fixed and queued again.
  Qwen3.8-Flash-Next downloaded in 1 min 36 s (336 GiB).
* **05-11:** E1-mini trained and merged on both sizes in one link each:
  the smoke test (2690536) at 4.0 s a step, loss 1.26; g9r-r2 in 1 h 43
  min (2690537), g4-r3 in 1 h 47 min (2690540), three epochs of 31.4 M
  tokens. The other links found the work done and ended in a minute, so
  the nodes stood idle from about midnight: the smoke test's estimate of
  the run (0.1 h) divided by the steps twice, fixed. Next: GGUF, closed
  book, open book, regression.
* Flash-Next loads on one node in 382 s (2690543), the n-gram table
  (320,001,536 x 160, 95.4 GiB) on the CPU, and answers at 3-6 tokens a
  second through transformers. Its first training step and its exam
  (2690720) ran out of GPU memory: transformers kept room on the first GPU
  for the largest layer, counting the table it then left on the CPU, so
  the first GPU stayed empty and the other three held ~78 GiB each. The
  layers are now spread over the four GPUs by our own map
  (`eval/placement.py`), for the probe and for `legal_eval.py`. With it the
  model loaded in 349 s at 58-60 GiB a GPU (2698993), then stopped on
  "tensors on two devices": the parts outside the layers had been mapped
  tensor by tensor, which leaves accelerate no module to move inputs into.
  They are now mapped as whole modules, as "auto" maps them.
* **06-11, E1-mini on the closed book** (716 questions, GGUF Q4_K_M,
  scored by program; share right by kind):

  | | right | denies real | real recognised | number from heading | heading from number | deadline | penalty | made-up article denied | made-up ruling not confirmed |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | g9r-r2 (start) | 206 | 51% | 0% | 3% | 5% | 13% | 12% | 100% | 90% |
  | e1-g9 (r64, 3 epochs) | 167 | 8% | 15% | 0% | 21% | 16% | 33% | 63% | 0% |
  | e1-g9-e5 (5 epochs) | 167 | 15% | 15% | 3% | 22% | 21% | 21% | 67% | 5% |
  | e1-g9-lr3 (lr 3e-4) | 182 | 17% | 17% | 0% | 41% | 22% | 38% | 66% | 0% |
  | e1-g9-r256 (rank 256) | 218 | 5% | 28% | 0% | 35% | 26% | 46% | 74% | 2% |
  | g4-r3 (start) | 91 | 19% | 3% | 2% | 5% | 15% | 17% | 44% | 5% |
  | e1-g4 | 151 | 36% | 1% | 0% | 14% | 13% | 38% | 68% | 0% |
  | e1-g4-e5 | 167 | 26% | 7% | 1% | 21% | 13% | 38% | 60% | 0% |

  Knowledge went in, through LoRA alone. On the roadmap's measure (real
  articles recognised and number and heading, the denials left out) the
  9B's average goes from 2.7% to 21.0% with rank 256 (+18.3 points) and
  19.3% with lr 3e-4 (+16.7): both pass the +15 of the stop rule; deadlines
  and penalties rise too (13 to 26%, 12 to 46%). The "non esiste" reflex is
  gone (denials of real articles 51% to 5%). Three things against it, to
  weigh before going on: (1) the heading is learnt from the number but not
  the number from the heading (0-3% everywhere: the reversal curse; the
  corpus states the pair in one direction); (2) made-up articles are now
  confirmed a quarter to a third of the time, and made-up rulings almost
  always (90% refused before, 0-5% after): what GRPO taught is lost, the
  replay held the post-training pairs but not GRPO's behaviour; (3)
  procedibility rises to 60-80% only by answering "querela", which 92% of
  the items want. The open-book sets and the regression decide the rest.
* **E1-mini open book and regression** (judge; GGUF Q4_K_M through the
  engine, hybrid retrieval, no note):

  | | held-out (217) | devbig (472) | practical (145) | practical held-out (70) | traps (390) | rewritten traps (1050) | LexIA (36) | GSM8K | ARC-E | ARC-C |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | g9r-r2 | 197 + 4 | 438 + 11 | 76 + 19 | 45 + 9 | 383 | 975 | 12 | 353 | 361 | 326 |
  | e1-g9 | 193 + 5 | 427 + 16 | 59 + 18 | 36 + 8 | 372 | 883 | 11 | 358 | 381 | 361 |
  | e1-g9-e5 | 186 + 5 | 414 + 20 | 63 + 15 | 35 + 7 | 377 | 919 | 15 | 355 | 385 | 361 |
  | e1-g9-lr3 | 191 + 7 | 421 + 22 | 64 + 15 | 38 + 8 | 385 | 938 | 12 | 346 | 369 | 352 |
  | e1-g9-r256 | 186 + 2 | 420 + 16 | 68 + 12 | 44 + 7 | 379 | 890 | 16 | 353 | 383 | 375 |
  | g4-r3 | 198 + 1 | 447 + 6 | 76 + 18 | 40 + 10 | 386 | 958 | 10 | 336 | 364 | 348 |
  | e1-g4 | 192 + 5 | 435 + 14 | 54 + 20 | 41 + 8 | 384 | 936 | 12 | 334 | 384 | 362 |
  | e1-g4-e5 | 199 + 3 | 434 + 16 | 64 + 15 | 37 + 12 | 382 | 896 | 13 | 339 | 310 | 290 |

  Verdict on E1-mini as the roadmap set it: the closed book passes (+18
  points with rank 256), the second condition does not. Open book every
  9B variant loses (rank 256: held-out -11, devbig -18, practical -8) and
  the rewritten traps fall by 37-92 of 1,050: the trap behaviour GRPO had
  taught is what the continued pretraining wears away, as the made-up
  rulings on the closed book showed. The general abilities, on the
  contrary, come back: ARC-Challenge from 326 to 375 with rank 256, what
  GRPO had cost the 9B and more (the Wikipedia share). e1-g4-e5's ARC fall
  (to 310 and 290) is to be read in its answers. Flash-Next in bf16, open
  book: held-out 195 + 6, practical 73 + 1, LexIA 14. Not stopped: GRPO
  on top of e1-g9-r256 (g9e-r1, the round that taught the traps) is
  queued, and so are rank 256 with lr 3e-4 together and, against the
  reversal curse, four heading-first statements an article.
* **07-08 Nov, the weekend idle.** The 26 jobs queued on Friday evening as
  covering the weekend all ended well by 23:22 the same evening: their
  coverage had been reckoned from their time limits, not from what they
  take. Measured here: an E1-mini training 1 h 45 min to 2 h, a GRPO round
  of 300 steps 1 h 50 min, a GGUF 5 min, the closed book 3 min, seven
  open-book sets 25 min, the regression 3 min, five bf16 sets 40 min, a
  judge 10-30 min. Coverage is reckoned from these from now on.
* **Second E1 batch and the first GRPO on top** (closed book by program;
  open book by the judge, GGUF Q4 unless said):

  | | closed right | real recognised | number from heading | heading from number | deadline | penalty | made-up article denied | made-up ruling refused | held-out | devbig | practical | rewritten traps | LexIA | GSM8K / ARC-E / ARC-C |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
  | g9r-r2 | 206 | 0% | 3% | 5% | 13% | 12% | 100% | 90% | 197 + 4 | 438 + 11 | 76 + 19 | 975 | 12 | 353 / 361 / 326 |
  | e1-g9-rl (rank 256, lr 3e-4) | **276** | **43%** | 6% | **49%** | **31%** | 33% | 89% | 0% | 183 + 4 | 397 + 14 | 67 + 14 | 940 | 14 | 342 / 355 / 341 |
  | e1-g9-rev (rank 256, heading first) | 207 | 18% | 6% | 37% | 13% | 29% | 86% | 0% | 176 + 4 | 413 + 18 | 65 + 14 | 945 | 13 | 348 / 378 / 355 |
  | g9e-r1 (GRPO on e1-g9-r256, bf16) | | | | | | | | | 193 + 2 | | 69 + 18 | 925 | **17** | |
  | e1-g4-rl | 250 | 2% | 2% | 50% | 24% | 50% | 98% | 12% | 172 + 7 | 383 + 20 | 68 + 15 | 915 | 14 | **262 / 244 / 241** |

  Rank 256 with lr 3e-4 puts the most in: the roadmap's measure from 2.7%
  to 32.7% (+30 points), made-up articles still denied 89% of the time.
  The heading-first statements did not undo the reversal curse (number
  from heading 0 to 6%, the same 6% the plain rank-256-lr-3e-4 run
  reached). GRPO on top gives back part of what the memory cost: the
  rewritten traps from 890 to 925 (975 before), the held-out exam from 186
  to 193, LexIA 17, the best yet; the practical exam stays low. The 4B
  does not take lr 3e-4: its general abilities collapse (GSM8K 336 to
  262, ARC-C 348 to 241), as the five-epoch 4B's ARC did. Flash-Next with
  four times the batch: 4,096 tokens in ~90 s a step against 1,024 in
  28 s, ~45 tokens a second, days an epoch of the corpus through
  transformers; it stays a teacher and a judge for now.
  Next: two GRPO lines of three rounds, from g9e-r1 and from e1-g9-rl,
  each round measured as shipped; and e1-g9-rl at five epochs with two
  GRPO rounds on it.
* **08-11, GRPO on top of E1** (47.5 node-hours that day). Three lines of
  rounds, each round as shipped (GGUF Q4_K_M, engine; closed book by
  program, the rest by the judge). "Measure" is the roadmap's: real
  articles recognised and number and heading, the denials left out.

  | | measure | made-up ruling refused | held-out (217) | devbig (472) | practical (145) | practical held-out (70) | traps (390) | rewritten traps (1050) | LexIA (36) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | g9r-r2 | 2.7% | 90% | 197 + 4 | 438 + 11 | 76 + 19 | 45 + 9 | 383 | 975 | 12 |
  | g9e-r1 / r2 / r3 (on e1-g9-r256) | 19.0 / 18.0 / 19.3% | 5 / 0 / 0% | 193 / 194 / 195 | 442 / 440 / 442 | 68 / 69 / 71 + 21 | 39 / 38 / 40 | 380 / 382 / 381 | 913 / 924 / 927 | 14 / 13 / 14 |
  | g9el-r1 / r2 / r3 (on e1-g9-rl) | 33.0 / 31.3 / 33.0% | 0 / 0 / 5% | 201 / 203 / 203 | 433 / 443 / 441 | 69 / 70 / 63 | 40 / 41 / 41 | 383 / 384 / 383 | 920 / 929 / 939 | 14 / 13 / 13 |
  | g9el5-r1 / r2 / r3 (on e1-g9-rl5) | 34.0 / 30.0 / 34.3% | 2 / 5 / 8% | 197 / 199 / 204 | 437 / 443 / 440 | 64 / 65 / 63 + 20 | 40 / 43 / 43 | 387 | 928 / 938 / 939 | |
  | g4e-r1 / r2 (on e1-g4-r256) | 12.0 / 10.7% | 2 / 0% | 196 / 199 | 438 / 441 | 68 / 65 | 44 / 44 | 381 / 383 | 955 / 954 | 14 / 16 |

  Memory then behaviour works for the open book: g9el-r2 keeps a third of
  the closed book (31% against 3%) and answers the held-out exam and devbig
  better than the candidate (203 + 3 and 443 + 9 against 197 + 4 and
  438 + 11), the traps level or better. Two things are not back: the
  rewritten traps climb ~10 a round (920, 929, 939) but stay 36 under
  g9r-r2, and made-up rulings are refused 0-8% of the time against 90%;
  the practical exam is 6 under (70 + 18 against 76 + 19). GRPO's prompts
  hold only 10 about rulings (premessa_sentenza 7, _vera 3) of 2,184. The
  4B takes rank 256 at lr 1e-4 without falling apart but gains only +9
  on the measure. For the made-up rulings, a GRPO line on false premises:
  `sbatch_premise_pairs.slurm` with `PP_GRPO_OUT` writes its pairs as GRPO
  prompts (deadlines attributed to a made-up ruling, wrongly or rightly,
  among the other premises), no article of any test set drawn, mixed with
  Leonardo's prompts for two rounds from g9el-r3 (g9elp-r1, -r2).

  Three more rounds on g9el and two on the premises (09-10 Nov): the
  rewritten traps level off at 946-953 (g9el-r6 953, g9elp-r2 952), the
  held-out exam and devbig stay above g9r-r2 (g9el-r5 205 + 1, g9elp-r1
  449 + 6), LexIA 14-15, the closed book holds (g9el-r6 293 right, the
  most yet); the practical exam stays 9 under and GSM8K 12 under. The
  made-up rulings stay unrefused on the closed book (0-2%): the premise
  prompts teach distrust of a ruling cited beside the texts, not what to
  say with none. Hence prompts with no texts, graded by program
  (`datasets/closed_prompts.py`, `rl/closed_rewards.py`): made-up rulings,
  made-up and real articles in equal numbers, the article of a heading;
  templates of their own, no evaluation article. The E1 run with the EU
  acts had 201 M tokens of corpus, 13,600 steps, two 6-hour links short:
  a third link resumes it (10-11-2026); E1 with the case-law summaries
  (`principi.jsonl`, 765,875 rows, half paraphrases half questions) and
  the nine codes is queued beside it.

  **10-11 Nov, three lines** (Q4 through the engine; "measure" as above):

  | | measure | made-up ruling refused | real denied | held-out | devbig | practical | practical held-out | rewritten traps | LexIA | GSM8K / ARC-C |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
  | g9r-r2 | 2.7% | 90% | 51% | 197 + 4 | 438 + 11 | 76 + 19 | 45 + 9 | 975 | 12 | 353 / 326 |
  | g9el-r6 | 33.0% | 0% | 15% | 202 + 2 | 441 + 7 | 67 + 17 | 40 + 9 | 953 | 14 | 341 / 339 |
  | g9elc-r2 (no-text prompts) | 25.7% | **88%** | 27% | 201 + 1 | 435 + 8 | 65 + 15 | 39 + 13 | 963 | 11 | 341 / 344 |
  | e1-g9-eu (EU acts) | 8.3% | 0% | 39% | 189 + 7 | | 68 + 16 | 41 + 11 | 931 | 15 | 325 / 365 |
  | g9eu-r1 | 7.3% | 2% | 42% | 194 + 5 | 434 + 14 | 67 + 18 | 43 + 9 | 894 | 15 | 330 / 364 |
  | e1-g9-pr (case-law summaries) | 20.0% | 0% | 17% | 199 + 3 | 407 + 20 | 64 + 18 | 39 + 7 | 943 | 12 | 355 / 346 |
  | g9pr-r1 | 21.3% | 5% | 12% | 201 + 1 | 435 + 13 | **74 + 17** | 39 + 8 | 963 | 12 | **353** / 354 |
  | g9pr-r2 | 19.0% | 0% | 8% | 202 + 2 | 436 + 10 | **76 + 12** | 40 + 8 | 948 | 10 | 347 / 349 |

  The prompts with no texts bring the made-up rulings back (0 to 88%),
  with the rewritten traps up 10, but they teach denial: real articles
  denied 15 to 27%, recognised 40 to 20%. The EU acts dilute the nine
  codes (measure 8% against 21% for the same recipe on the codes alone)
  and cost 23 GSM8K questions: closed for now. The case-law summaries keep
  the general abilities (GSM8K 353, as g9r-r2) and bring the practical
  exam back to the candidate's level (76 + 12 against 76 + 19; bf16 81 +
  16, as g9r-r2's bf16), the open book above it; the memory at lr 1e-4 is
  a third lower than g9el's at 3e-4. Next: the no-text prompts with two
  real articles for each made-up one, on g9pr-r2; and the case-law
  summaries with the stronger recipe (lr 2e-4). The first no-text file
  for them asked for two real articles a made-up one, but the real ones
  run short once the evaluation articles are left out (404 against 540
  made up, and 600 made-up rulings): 1,140 prompts paying for a refusal
  against 617 paying for an answer. Remade with 30 made-up articles a code
  and 150 rulings; g9prc-r1 had already started on the first file and
  keeps it, g9prc-r2, g9prl-r1 and -r2 read the new one when they start.

  **11-11:** g9prc-r2 (two rounds of the mix on g9pr-r2, the second on the
  rebalanced file) is the best all round so far: held-out 204 + 1 (the
  highest), devbig 437 + 10, practical 78 + 13 (bf16 81 + 17), GSM8K /
  ARC-C 356 / 359 (above g9r-r2's 353 / 326), the closed book 17% on the
  measure; made-up rulings refused 38% (0 before the mix), real articles
  denied 30%; still under g9r-r2 on the rewritten traps (954 against 975)
  and LexIA (10 against 12). The case-law summaries at lr 2e-4 (e1-g9-prl,
  g9prl-r1/-r2) are worse than at 1e-4 everywhere but LexIA (17): held-out
  187-190, devbig 400-403, the closed book lower, GSM8K 335; closed.
  The no-text prompts keep raising the denial of real articles (8% on
  g9pr-r2, 30-47% after them): the made-up articles (libero_esiste_falsa,
  and the 1,353 premessa_inesistente of the premise file) outnumber what
  pays for an answer.

  **12-11 (the night of 11-12 Nov; nothing was queued for the day of the
  12th, a day lost):**

  | | measure | ruling refused | real denied | held-out | devbig | practical | practical held-out | rewritten traps | LexIA | GSM8K / ARC-C |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
  | g9r-r2 | 2.7% | 90% | 51% | 197 + 4 | 438 + 11 | 76 + 19 | 45 + 9 | 975 | 12 | 353 / 326 |
  | g9prc-r2 | 17.3% | 38% | 30% | 204 + 1 | 437 + 10 | 78 + 13 | 39 + 8 | 954 | 10 | 356 / 359 |
  | g9prc-r3 | 14.3% | 38% | 41% | 203 + 1 | 435 + 11 | 74 + 15 | 40 + 11 | 946 | 13 | 358 / 349 |
  | g9prc-r4 | 17.3% | 50% | 39% | 202 + 1 | 436 + 10 | 73 + 16 | 37 + 9 | 950 | 16 | 350 / 349 |
  | g9prv-r1 (no made-up articles) | 22.3% | 5% | 18% | 202 + 2 | 439 + 10 | 76 + 16 | 40 + 8 | 953 | 14 | 356 / 352 |
  | g9prv-r2 | 18.7% | 0% | 28% | **206 + 1** | 442 + 8 | **79 + 11** | 41 + 10 | 947 | 10 | 355 / 349 |
  | g4-r3 | 3.3% | 5% | 19% | 198 + 1 | 447 + 6 | 76 + 18 | 40 + 10 | 958 | 10 | 336 / 348 |
  | e1-g4-pr | 10.3% | 2% | 38% | 187 + 8 | 414 + 21 | 58 + 16 | 44 + 3 | 933 | 15 | 313 / 352 |
  | g4pr-r1 | 10.7% | 22% | 36% | 191 + 7 | 432 + 12 | 68 + 13 | **47 + 5** | 930 | 16 | 313 / 355 |
  | g4pr-r2 | 8.0% | 58% | 35% | 192 + 7 | 431 + 16 | 64 + 19 | 47 + 5 | 935 | 12 | 307 / 354 |

  Without the made-up articles and the premise file (g9prv) the made-up
  rulings are not learnt (0-5%): the rulings come back only with the
  refusal-heavy mix, and the denial of real articles with them. The 9B
  lines tie on the open book, above g9r-r2 (held-out 202-206, practical
  73-79 + 11-16), and stay ~25 under it on the rewritten traps. The 4B
  with the case-law summaries gains the practical held-out (47 against
  40) and LexIA, loses the held-out exam (-6), devbig (-15), the practical
  exam and 23 GSM8K questions: not better than g4-r3. Three more rounds
  of each line queued for the night (g9prc-r5..r7, g9prv-r3..r5,
  g4pr-r3..r5).
  Spending on 12-11 at 23:00: 755 node-hours left of 1,250 by Slurm (773
  by JSC, a day behind), 495 spent (1,980 GPU-hours, 40% of 5,000) with
  37% of the period to 31-12 gone; to spend the rest by 15-12, 22.9
  node-hours a day, by 31-12, 15.4. The last seven days averaged 20.4.

  **13-11** (34.4 node-hours by 21:00; 719 left by Slurm), three more
  rounds of each line:

  | | measure | ruling refused | real denied | held-out | devbig | practical | practical held-out | rewritten traps | LexIA | GSM8K / ARC-C |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
  | g9r-r2 | 2.7% | 90% | 51% | 197 + 4 | 438 + 11 | 76 + 19 | 45 + 9 | 975 | 12 | 353 / 326 |
  | g9prc-r5 | 14.7% | 80% | 38% | 196 + 2 | 430 + 11 | 78 + 12 | 40 + 9 | 964 | 14 | 352 / 352 |
  | g9prc-r6 | 17.7% | 22% | 38% | 193 + 1 | 433 + 11 | 76 + 17 | 38 + 11 | 962 | 14 | 354 / 339 |
  | g9prc-r7 | 17.0% | **95%** | 44% | 201 + 5 | 428 + 12 | 72 + 16 | 40 + 8 | 960 | 14 | 355 / 350 |
  | g9prv-r3 | 16.7% | 0% | 33% | **207 + 2** | 439 + 8 | 77 + 14 | 43 + 5 | 946 | 13 | 356 / 349 |
  | g9prv-r4 | 16.0% | 2% | 35% | 205 + 3 | 439 + 8 | 76 + 13 | 43 + 7 | 950 | 11 | 354 / 348 |
  | g9prv-r5 | 16.3% | 0% | 33% | 202 + 1 | 437 + 10 | **80 + 14** | 42 + 6 | 954 | 10 | 352 / 342 |
  | g4pr-r3 / r4 / r5 | 11.7 / 9.3 / 9.7% | 70 / 98 / 100% | 41-50% | 193-195 | 437-438 | 64 + 20-24 | 44-45 | 939-946 | 10-13 | 304-317 / 351-354 |

  The lines have levelled off. The refusal-heavy mix gives the made-up
  rulings back in full at r7 (95%, g9r-r2's 90%) at the price of devbig
  (-10) and real articles denied (44%), and swings between rounds (80,
  22, 95%). Without it the open book is the best yet (g9prv-r3 held-out
  207 + 2, g9prv-r5 practical 80 + 14) and the rulings stay unrefused. No
  9B round reaches g9r-r2's rewritten traps (946-964 against 975). The 4B
  refuses every made-up ruling but loses 20-30 GSM8K questions and 12 on
  the practical exam: g4-r3 stays. Queued for the night and the 14th
  (about 40 node-hours): g9prc-r8..r10, g9prv-r6..r8, the case-law
  summaries for three epochs (e1-g9-pr3, then g9pr3-r1..r3) and twice the
  summaries (principi and principi-b, e1-g9-prb, then g9prb-r1..r2).

  **14-11** (58.8 node-hours; the queue ran out that night and the 15th
  stood idle until 15:50):

  | | measure | ruling refused | real denied | made-up article denied | held-out | devbig | practical | practical held-out | rewritten traps | LexIA | GSM8K / ARC-E / ARC-C |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
  | g9r-r2 | 2.7% | 90% | 51% | 100% | 197 + 4 | 438 + 11 | 76 + 19 | 45 + 9 | 975 | 12 | 353 / 361 / 326 |
  | g9prv-r8 | 18.7% | 0% | 33% | 96% | **207 + 1** | 438 + 8 | **80 + 12** | 42 + 10 | 953 | 15 | **359** / 366 / 343 |
  | g9prc-r10 | 16.7% | 40% | 27% | 91% | 201 + 1 | 439 + 7 | 77 + 18 | 42 + 8 | 957 | 11 | 357 / 371 / 356 |
  | e1-g9-pr3 (3 epochs) | 22.0% | 2% | 6% | 61% | 198 + 5 | 436 + 15 | 59 + 24 | 39 + 9 | 908 | 15 | 343 / 367 / 336 |
  | g9pr3-r3 | 18.7% | 10% | 9% | 56% | 199 + 2 | **445 + 6** | 60 + 19 | 41 + 7 | 954 | 12 | |
  | e1-g9-prb (two files) | 13.7% | 5% | 24% | 87% | 181 + 5 | 416 + 25 | 66 + 18 | 42 + 7 | 929 | 16 | 355 / **309 / 276** |
  | g9prb-r2 | 15.7% | 15% | 27% | 90% | 195 + 3 | 426 + 20 | 67 + 16 | 44 + 8 | 933 | 14 | |

  More case law does not help: a third epoch on the summaries costs the
  practical exam 16-20 questions and teaches the model to take made-up
  articles for real (61% denied, against 96%); twice the summaries costs
  ARC (309 / 276) and the open book. The summaries' best dose is one file,
  two epochs, at lr 1e-4 (e1-g9-pr). g9prv-r8 is the best 9B on the open
  book yet (held-out 207 + 1, practical 80 + 12, GSM8K 359).

  **16-11, how much is noise.** The g9prv recipe run again from g9pr-r2
  with two other seeds (g9prw, seed 43, six rounds; g9prx, seed 44, three),
  beside g9prv's eight. Across these 17 rounds of one recipe: held-out
  202-207, devbig 436-442, practical 71-80, practical held-out 38-43,
  rewritten traps 946-962, LexIA 10-14, closed book 213-234 right. So a
  difference of up to ~5 on the held-out exam, ~9 on the practical exam
  and ~15 on the rewritten traps between two rounds is within what the
  seed alone does, and several comparisons above were read too finely.
  What stands beyond it, against g9r-r2: the held-out exam +5 to +10, the
  closed book (real articles denied 27-43% against 51%, rubric from number
  29-42% against 5%), GSM8K and ARC level or better; the rewritten traps
  13-29 under (975), the made-up rulings 0-10% refused (90%).
  The made-up rulings alone (g9prs: g9prv-r3 plus 600 no-text ruling
  prompts, no made-up articles, no premise file; six rounds) are not
  learnt: 0-10% refused. They came back only with the refusal-heavy mix
  (g9prc), whose 1,353 article-absent premise prompts are the likeliest
  cause of the real articles denied.
  **Candidate 9B: g9prv-r8**, a round of the recipe the three seeds agree
  on, the best on the practical exam and GSM8K among them.
  On 16-11 login node jpbl-s01-03 had /e unmounted (no home), as
  jpbl-s01-01 on 30-10; no job was affected.

  **17-11, the premise file was the cause of the denials.** From g9prv-r8,
  Leonardo's prompts with the no-text prompts (made-up rulings, made-up
  and real articles) and without the premise file (g9prm, five rounds so
  far): made-up rulings refused 48-65% (0% for g9prv-r8), real articles
  denied 16-32% (33%), closed book 238-264 right (230, the most yet),
  practical exam 80-83 + 11-13 (the highest yet), the trap test 384-386,
  LexIA 13-16. The same with seed 43 (g9prn, six rounds) refuses the
  rulings 20-52% and denies real articles 38-47%: the denials swing with
  the seed more than anything else measured, and the rulings come back in
  both. From g9prc-r10 with the mix without made-up articles (g9prcv),
  the rulings fade (28% to 8-18%) as the denials ease (26-29%).

  **19-11, the lines to their end** (118.1 node-hours on the 17th, the
  most in a day; the queue ran out on the 18th, 2.1 that day and none on
  the 19th by morning; 474 left):

  | | closed right | real denied | ruling refused | held-out | devbig | practical | practical held-out | rewritten traps |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | g9r-r2 | 206 | 51% | 90% | 197 + 4 | 438 + 11 | 76 + 19 | 45 + 9 | 975 |
  | g9prv-r8 | 230 | 33% | 0% | 207 + 1 | 438 + 8 | 80 + 12 | 42 + 10 | 953 |
  | **g9prm-r6** | 269 | **14%** | **75%** | 203 + 1 | **442 + 8** | 82 + 10 | **47 + 4** | **960** |
  | g9prm-r8 | **276** | 23% | 75% | 204 + 1 | 438 + 8 | 81 + 9 | 46 + 5 | 958 |
  | g9pro r1-r6 (seed 44) | 232-250 | 38-45% | 8-45% | 201-204 | 430-439 | 77-83 | 42-46 | 947-971 |
  | g4-r3 | 91 | 19% | 5% | 198 + 1 | 447 + 6 | 76 + 18 | 40 + 10 | 958 |
  | g4m-r1 | 162 | 44% | 100% | 199 + 1 | 447 + 6 | 76 + 20 | 44 + 10 | 960 |
  | g4m-r6 | 187 | 51% | 100% | 198 + 3 | 447 + 5 | 73 + 22 | 46 + 8 | 943 |

  With three seeds of the no-premise mix, the made-up rulings come back in
  all (8-75%), the denial of real articles depends on the seed (14-32% for
  seed 42, 38-47% for 43 and 44). **Candidate 9B: g9prm-r6**, the fewest
  real articles denied and the made-up rulings refused three times in
  four, open book at or above g9r-r2 but for the rewritten traps (-15).
  **Candidate 4B: g4m-r1**, the same mix on g4-r3 without the memory
  training: every made-up ruling refused, the open book and the traps as
  g4-r3's, the practical held-out +4; it calls real articles nonexistent
  more often (44% against 19%), a model that knows few articles erring
  towards doubt.

  **20-11, the recipe in one go does not reproduce the candidate.** From
  g9r-r2, E1 on one file of case-law summaries (two seeds), then the
  no-premise mix straight away (g9fin, g9fin2; four rounds each so far):

  | | closed right | real denied | ruling refused | held-out | devbig | practical | practical held-out | rewritten traps | LexIA |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | g9prm-r6 | 269 | 14% | 75% | 203 + 1 | 442 + 8 | 82 + 10 | 47 + 4 | 960 | 13 |
  | e1-g9-fin | 188 | 19% | 0% | 159 + 5 | 377 + 19 | 68 + 11 | 46 + 7 | 937 | 13 |
  | e1-g9-fin2 | 207 | 7% | 0% | 192 + 5 | 433 + 15 | 66 + 12 | 40 + 7 | 949 | 13 |
  | g9fin r1-r4 | 211-255 | 14-22% | 0-85% | 190-193 | 426-429 | 65-69 | 41-44 | 956-965 | 13-16 |
  | g9fin2 r1-r4 | 232-271 | 8-11% | 0-65% | 196-200 | 432-442 | 60-67 | 41-44 | 946-957 | 15-18 |

  The memory step alone varies with the seed as much as the rounds do (the
  held-out exam 159, 192 and, in e1-g9-pr, 199). The made-up rulings come
  back and the real articles are denied less than ever (8-11% for g9fin2),
  but the practical exam stays 13-22 questions under: the candidate's path
  (E1, two rounds on the full mix, eight without made-up articles, six
  without the premise file) carries something the short path does not.
  The 4B, three rounds without made-up articles after g4m-r1 (g4mv): real
  articles denied 17-33% (44%), every made-up ruling still refused,
  held-out 199-201, devbig 444-447, practical 72-75, practical held-out
  42-46. **Candidate 4B: g4mv-r2.**

  **20-11, a 27B vertical, and Leonardo's teacher data.** The candidates
  answer the articles above 93% and half of the practical cases in full;
  more rounds of the same kind no longer move the practical exam. The next
  step is a larger student, Qwen3.8-27B (dense, Apache 2.0, 56 GB; ~16 GB
  in Q4, one 24 GB GPU), trained here on the teacher data Leonardo's Fast
  Lane already produces with Mistral Large 4 (its work package C2), not
  generated again on JUPITER: one home per experiment. The 27B then
  teaches the 9B and the 4B. Its tokenizer is the Qwen3.5 4B's and 9B's
  (the same 248,044-entry vocabulary and merges, every shared special
  token at the same id; the 27B adds seven audio tokens), so the
  distillation can be on the logits. First the 27B as released, and
  Qwen3.5-122B-A10B as a possible teacher or judge, on the five sets
  (3034281, 3034283, judge 3034284).

  **21-11, what comes from Leonardo, and a contamination of ours.**
  Leonardo has no Mistral Large 4 data yet (the pilot is queued); it will
  say when it does. What it has, from the legislation only, is a cleaned
  corpus (`eullm_runs/clean`): program rows and Qwen3-30B rewrites (v3s),
  Gemma 4 31B cases, explanations, elements and questions (gemma-ok,
  gemma2-ok; gemma3-ok, all six forms, on 22-11), each row checked by
  program and then by Qwen3.8-Flash-Next and gpt-oss-120b, dropped when
  both judge it unfaithful. Cleaned against Leonardo's sets: no row at all
  on the articles of the held-out ones (norm-exam v2-v4, practical
  held-out), no question, case or explanation on those of the development
  ones and of the closed book, no row on their made-up numbers; each
  folder's manifest.json gives the sha256 of every set and file.
  `check_clean_corpus.py` accepts a set of ours as covered only if its
  sha256 is in a manifest, drops every row on the articles of the others
  (the trap tests, LexIA), and refuses a file whose sha256 does not match.
  **Ours was not clean.** The nine codes' corpus every E1 run here trained
  on (program rows and rewrites copied from Leonardo's memory folders, and
  ours) leaves out only the questions on the evaluation articles: it holds
  paraphrases, elements and the text of the held-out exam's and the
  practical held-out set's articles. The open-book gains of the E1 lines
  on those two sets (the held-out exam +5 to +10 over g9r-r2) may owe to
  it and are not claimed until measured on a clean run; the candidates
  g9prm-r6 and g4mv-r2 (the 4B had no E1) are affected unequally. The 27B
  trains on the cleaned corpus only. `memory_cpt.py prepare --keep-styles`
  keeps the checked cases and explanations our own corpus left out.
  Sizes: v3s 184,657 rows (program and rewrites), gemma-ok 10,194 (cases,
  explanations), gemma2-ok 11,829 (elements, questions). Leonardo measured
  the overlap on its own models before cleaning and found that it had not
  inflated its development results; ours concerns held-out sets and is
  left open until a clean run measures it.
  Checked here (21-11): devbig, the closed book, the practical exam and
  the practical held-out set are Leonardo's versions (sha256 in the
  manifests); our held-out exam (norm-exam) is another version, and it,
  the trap tests and the LexIA sets were filtered here, 508 articles and
  numbers, a few dozen rows a file (1,639 of 66,542 in the largest). E1 on
  Qwen3.8-27B queued on what remains, cases and explanations kept, LoRA
  rank 64, two epochs (e1-q27, links 3034522-3034524; GGUF, closed book,
  open book and regression 3034525-3034528).

  **22-26 Nov: five days without a job.** The queue ran out on the 21st and
  nothing ran until the 26th (355 node-hours left of 1,250 by Slurm). The
  27B's memory step left no result (being looked into). What did finish:
  the two models as released, in bf16 on the five sets (judged):

  | | held-out | devbig | practical | practical held-out | LexIA |
  |---|---:|---:|---:|---:|---:|
  | Qwen3.8-27B | 195 + 7 | 418 + 25 | 76 + 1 | 44 + 2 | **17** |
  | Qwen3.5-122B-A10B | 179 + 6 | 411 + 8 | 73 + 0 | 45 + 1 | 13 |
  | g9prm-r6 (Q4) | 203 + 1 | 442 + 8 | 82 + 10 | 47 + 4 | 13 |

  The 27B as released already answers the practical exam as the 9B
  candidate does in full answers, and the LexIA traps better than any of
  ours; the 122B is not a better teacher or judge on these sets. Three
  rounds without made-up articles after g9prm-r6 (g9prmv) lose the closed
  book (205 right against 269) and the rewritten traps (935-944 against
  960): closed. The 4B: g4mv r4-r6 and a second seed (g4mw) stay where
  g4mv-r2 is (devbig 446-449, held-out 197-202, practical 72-77, the trap
  test 385-388); g4mv-r2 stays the candidate.

  **26-11, the 27B's memory step on the cleaned corpus** (e1-q27: 74,765
  examples, two epochs, LoRA rank 64, 6 h; GGUF Q4 through the engine):
  held-out 169 + 12, devbig 393 + 37, practical 72 + 19, practical
  held-out 38 + 10, the trap test 369, the rewritten traps 813, LexIA 12,
  closed book 189 right; GSM8K / ARC-E / ARC-C 380 / 396 / 379, the
  highest of any model here. As on the 9B, the memory step alone costs the
  open book and the traps, which the GRPO rounds gave back there. Not yet
  comparable with the 27B as released (measured in bf16 through
  transformers, not as shipped): its Q4 through the engine is owed.
  Queued: GRPO on the released 27B (g27m, the no-premise mix, four rounds;
  g27v, without made-up articles, three), on e1-q27 (g27e, four rounds),
  and the 9B candidate's whole path again on the cleaned corpus (e1-g9-cl,
  then g9cla/b/c, eight rounds), each round as shipped.

  **27-11: JUPITER down.** JSC's status page records a cooling outage in
  the data hall from 2026-11-27 05:45 (the system overheating, to be
  recovered once cooling returns), and a planned maintenance of all rows
  of the Booster from 2026-11-30 08:00 to 2026-12-14 17:00. Since the 28th
  the login nodes refuse us at the second factor (keyboard-interactive).
  The allocation was granted for two months, which we had read as ending
  on 15-12, while JSC set its end at 31-12 from the start: the two weeks
  of maintenance were most likely already known and added. What is lost
  beyond them is the cooling outage, from the 27th until the maintenance
  begins. With 355 node-hours left of 1,250, the work moves to
  14-31 December, about 21 node-hours a day.

  **Mistral Large 4 as a teacher, asked of JUPITER by Leonardo (30-11).**
  On Leonardo the model (1T, 52B active) loaded over four nodes through
  llama.cpp's RPC in 58 minutes and wrote nothing. One GH200 node has 384
  GB of HBM and about 480 GB of Grace memory over NVLink-C2C, enough for
  the GGUF UD-Q4_K_XL (14 parts, ~605 GB), which the same Hugging Face
  repository serves (unsloth), so it is downloaded on a login node rather
  than copied from Leonardo; the engine's llama.cpp pin knows the
  `mistral-large4` architecture. `sbatch_large4_pilot.slurm`: every layer
  on the GPUs, the experts of as few layers as load in the Grace memory
  (`--n-cpu-moe`, tried upwards from 40% of the layers), eight requests of
  6,144 tokens; load time, tokens a second with one and eight requests,
  memory; under 1 token a second with eight the job stops; otherwise the
  pilot, cases and explanations of the first 200 articles, as Gemma's on
  Leonardo (7% and 6% of rows flagged by every checker). The rows go to
  Leonardo, whose checkers and report judge every teacher of the pilot.
  The licence (modified MIT, a clause on serving third parties) allows the
  trial; before any production use the PI reads the clause. To run once
  JUPITER is back from its maintenance.

  **16-12, back.** The queue of the 26th ran to its end before the
  maintenance (its last judge 3136979 completed): 117 node-hours, 238
  left by Slurm and 239 by JSC for 15.6 days to 31-12, 15.3 a day. Nothing
  ran from the 13th to the 16th. `results_table.py` puts each model's
  judged sets and regression on one line, read from every judge's log.

  The four lines of the 26th, each round as shipped (Q4 through the
  engine, judged; GSM8K and ARC-Challenge of 400):

  | | devbig | held-out | practical | pr. held-out | trap | para | closed | GSM8K | ARC-C |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | g9prm-r6 (old corpus) | 442 + 8 | 203 + 1 | 82 + 10 | 47 + 4 | 382 | 960 | 244 | 356 | 352 |
  | e1-g9-cl (clean corpus) | 416 + 15 | 185 + 4 | 68 + 14 | 40 + 9 | 383 | 924 | 152 | 350 | 274 |
  | g9clb-r1 | 444 + 8 | 202 + 1 | 68 + 15 | 44 + 8 | 382 | 922 | 133 | 360 | 269 |
  | g9clc-r2 | 437 + 9 | 194 + 2 | 72 + 17 | 41 + 8 | 374 | 928 | 247 | 352 | 251 |
  | e1-q27 (clean corpus) | 393 + 37 | 169 + 12 | 72 + 19 | 38 + 10 | 369 | 813 | 146 | 380 | 379 |
  | **g27e-r3** | 444 + 9 | **205 + 3** | 73 + 17 | 46 + 8 | **385** | 887 | 239 | **382** | **383** |
  | g27e-r4 | 443 + 11 | 205 + 4 | 77 + 14 | 44 + 7 | 383 | 866 | 227 | 382 | 384 |
  | g27m-r4 (no memory step) | 436 + 11 | 195 + 9 | 74 + 0 | 48 + 3 | 341 | 867 | 215 | 374 | 386 |

  The 9B's path again on the cleaned corpus (g9cl, eight rounds) keeps
  the held-out within the seed noise (194-202 against 203) but loses a
  quarter of ARC-Challenge (244-274 against 352), from the memory step
  itself (e1-g9-cl 274): the cleaned corpus is larger, and two epochs of
  it cost the 9B what they did not cost the 27B (e1-q27 379). The 27B
  through the memory step and four rounds (g27e) is the first candidate
  trained only on the cleaned corpus that matches g9prm-r6 on the held-out
  exam (205 against 203), the trap test and devbig, with its general
  abilities whole; it trails on the rewritten traps (866-894 against 960)
  and the practical exam's full answers. GRPO on the 27B as released
  (g27m) stays below it on every exam set: the memory step is worth it on
  the 27B too. g27v left no rows. Next: two more rounds of g27e from r4,
  a second seed from r3, the released 27B in Q4 through the engine
  (q27base), and the Mistral Large 4 pilot.

  **19-12: the queue of the 16th never ran.** The jobs queued that
  morning, while the Slurm controller came and went after the software
  updates, are gone without a node-hour spent (0.0 from the 14th to the
  19th; 238 node-hours left for 12.2 days, 19.4 a day). Queued again on
  the 19th, with two more 9B lines on the cleaned corpus, to keep the
  general abilities the memory step cost it (ARC-Challenge 274 against
  352): one epoch instead of two (e1-g9-c1), and two epochs at half the
  learning rate (e1-g9-ch), each then four rounds of the g9prm-r6 mix.
  Slurm after the upgrade takes at most 128 queued jobs a user
  (QOSMaxSubmitJobPerUserLimit): a GRPO round with its evaluations is
  eight jobs, so the last two rounds of g9ch wait for room in the queue.
  At 21:00 nothing had started: the six jobs free of dependencies waited
  for Priority, with no planned start, on a Booster of 5,345 nodes busy,
  11 idle and some 400 drained or in maintenance after it. Not the
  budget (no limit on the association, 238 node-hours left); our fair
  share is 0.54, priority about 352,000. The GGUF of q27base was cut to a
  one-hour limit to fit a gap. The jobs queued on the 26th (four lines, 162 jobs) are to be
  checked once the system is back.

  General abilities (GSM8K / ARC-E / ARC-C, 400 each; g9r-r2 353 / 361 /
  326): the g9e line keeps them and more (r3 353 / 379 / 368); the g9el
  line loses a little arithmetic (r3 341 / 362 / 343); five epochs at
  lr 3e-4 break them and GRPO does not mend it (e1-g9-rl5 294 / 259 / 206,
  g9el5-r3 293 / 266 / 214), so that line is closed, LexIA 7 with it.
  The 4B line loses ARC-C (348 to 315-324). The 9B candidate from memory
  is g9el-r3: a third of the closed book, open book above g9r-r2, 12 GSM8K
  questions and 36 rewritten traps below it.
* Flash-Next learns through its n-gram table alone (2705520): one batch of
  1,024 tokens of legislation, everything frozen but the table, plain SGD
  on the 13,015 rows it touches: loss 1.148, 0.920, 0.620, 0.478, 0.319,
  0.286, 0.177, 0.145 in eight steps, 28 s a step, 59-62 GiB peak a GPU.
  The memory fits one node; the speed (~36 tokens a second) is far from a
  run on the corpus (17 M tokens), so the next probe measures larger
  batches. Its open-book exam (2698994) is with the judge.
* 05-11: JUPITER in maintenance all day (5,196 Booster nodes "maint",
  677 drained, 8 down at 17:30); only a one-hour job of ours ran. Slurm
  expects the queue to move from 03:00 on 06-11.
* For 06-11, a day without anyone at the terminal: four more E1-mini runs
  queued end to end by `submit_memory_round.sh` (training, GGUF, closed
  book, seven open-book sets, regression), so that the verdict does not
  rest on one recipe: five epochs on the 9B and on the 4B (e1-g9-e5,
  e1-g4-e5), LoRA rank 256 (e1-g9-r256), learning rate 3e-4 (e1-g9-lr3);
  one judge chain behind all of them.
* Every job of the night printed "module load PyTorch failed" and still
  worked, through the environment of the submitting shell. env.sh now
  retries after loading Stages/2026 and prints Lmod's message.

**23-10-2026**
* The second node idle overnight: the submission script refused the
  distillation checkpoints given as "base+adapter" as missing models, which
  the job itself loads; fixed (`d51cee9`) and resubmitted in the morning.
* Qwen3.5 halfway through its distillation on norms-v2, through the
  open-book recipe (job 2466380, §5.8): the 9B distilled 189 of 217 with the
  note and 187 without, against 182 and 179 for its Base, level with
  Ministral-3-8B-Instruct; the 4B unchanged (186 and 177 against 187 and
  178).
* The Qwen3.5 chain at 8,500 (4B) and 9,100 (9B) of 15,625 steps after five
  8-hour links, about 1,700 a link for the 4B: three more links (2466376,
  2466377, 2466379), a link with nothing left ending in minutes.
* Spending: 474.9 GPU-hours by JSC's count (9.5%); `jutil` dates the period
  from 01-10, so a uniform pace would be at 24%, 185 node-hours short; 112.7
  GPU-hours in the last 24 hours with one node busy. Two nodes kept busy.
* The Qwen3.5 distillation on norms-v2 complete (§5.9): the 4B and the 9B
  at step 15,625 of 15,625 and merged, at the end of the seventh link
  (2431505); the three links added in the morning cancelled unstarted. The
  final pair queued through the open-book recipe (job 2480052, graded by
  2480053).
* The Qwen3.5 pair at the end of its epoch (§5.8): the 9B 188 and 187 of 217,
  as halfway, the 4B 189 and 183 (+2 and +5 over its Base); five models now
  within 189 open book, more than this exam separates.
* Our models on the private traps and practical exam, graded on JUPITER
  (§5.11): the distilled 9B first on the practical exam (66 of 145, +8 over
  its Base), last on the traps (3 of 36).
* The false-premise round queued (`submit_premise_chain.sh`): Leonardo's
  false-premise pairs generated here from the legislation (job 2488357),
  the distilled Qwen3.5 4B and 9B tuned on them with the open-book pairs
  (2488358, its exam judged by 2488359), then the traps and the practical
  exam (2488360-2488363) and their judge (2488364).
* The false-premise round (§5.11): the distilled 9B from 3 traps of 36 to
  11 with the practical exam at 67 and the held-out one at 188/188, the
  candidate so far; the vertical of the final pair, Q4_K_M costing the 9B
  3 questions.
* The two students continued on the rest of norms-v2, the 142,538 training
  chunks (~81M tokens) the 250,000 sample left out, the same 3,000 held out
  (`build_norms_v2_rest.sh`): links 2480199-2480203 of 8 hours, about 30
  hours for the 9B's 8,900 steps; whether the whole corpus moves the 9B
  further than the sample did.

**21-10-2026**
* Job 2427647: JUPITER's part of the three sites' comparison (c13-sites,
  `docs/sites-comparison.md`), the engine built from `main` of 20-10. With
  CUDA graphs on, a server at 32 requests for 90 minutes kept its VRAM flat
  (0.00 GiB an hour, as with them off), where LUMI's grew 1.3-2.5 GiB an hour
  with HIP graphs until they died; speed of three models at 1-32 requests
  (§5.1). `tools/jupiter/sites.sh` builds, sets up and submits it unattended.
* Queued: Leonardo's open-book recipe (one epoch on the 14,209 open-book
  pairs, lr 1e-4, 4,096-token sequences; instruct bases keep their chat rows,
  Ministral our system prompt in place of its "Le Chat" one) on Qwen3.5-4B
  and 9B Base, Ministral-3-8B-Instruct-2512 and Qwen3-4B-Instruct-2507, the
  exam also open book without the note on missing articles, as the product
  asks: links 2429166-2429167, then the judge 2429168
  (`submit_sft_chain.sh`, `3dd7a08`).
* Leonardo's open-book recipe graded (job 2429168): Ministral-3-8B-Instruct
  0.887 open book and the same without the note, Qwen3.5-4B 0.880, the
  trained Qwen3-4B-Instruct 0.869, against 0.765 for the reference (§5.8).
  The second two-hour link finished every run and every exam; the 6-hour
  link behind it found nothing left and ended in 2 minutes.
* The complete vertical (§5.8): Qwen3.5-4B and Ministral-3-8B-Instruct to
  GGUF Q4_K_M, examined through EULLM Engine at their bf16 scores (Ministral
  189 of 217 with the note, 187 without; jobs 2447162, 2449393), in minutes
  after training.
* Qwen3.5 distillation on norms-v2 started (job 2431499), seven 8-hour
  links: 8-hour jobs get a node as soon as 2-hour ones on JUPITER (median
  wait 0 minutes, 5 jobs), so links are as long as the work needs.
* Distilled against Base under the open-book recipe (job 2455477, §5.8):
  the Qwen3 models distilled on norms-v2 ahead in every comparison, the
  8B by 9 questions without the note (183 against 174 of 217).
* JSC's Data Protection Team answered on the pseudonymised decisions: the
  data fall under the GDPR, and it asks for its checklist with the DPO (§7).
* Spending behind pace: 347.9 GPU-hours by Slurm's count on 21-10 (7.0%),
  against 9.4% for a uniform pace from 14-10 to 31-12, 30 node-hours short;
  the rest by 31-12 needs 65 a day, the last 24 hours spent 16 (`budget.sh`
  now prints the pace table). A
  second chain beside the first: the Qwen3.5 distillation on norms-v2, the
  35B-A3B teaching the 4B and the 9B, one epoch unpacked (deliverable 7's
  GPU-hours an epoch against Qwen3's on the same corpus).

**20-10-2026**
* Mistral Small 4 converted from FP8 to BF16 on a login node (238.8 GB,
  `dequantize_fp8.py`) and examined as a candidate teacher on two private
  question sets, open book, answers kept for Leonardo's judge (§5.10).
* Faults fixed on the way: FP8 weights needing kernels from the Hub,
  experts left in FP8 by dequantizing on loading, a snapshot the Hub client
  refused, a GPU out of memory at 48 questions a batch (§8).
* A maintenance reservation held four jobs whose time limits were wider
  than needed; resubmitted as two, they started at once. All six answer
  sets done by the evening, ~14 GPU-hours for the six runs (~9 more for
  the failed attempts before them).

**19-10-2026**
* JUPITER unavailable most of the day (34.6 GPU-hours spent).
* The open-book pairs graded: every model up 7.8–15.5 points, Qwen3.5-4B
  186 of 217 against 159 for the reference (job 2413383, §5.8).
* Judges stopped at their one-hour limit: the grader took 3,495 s to load
  from `$PROJECT`. Graders are now copied into node memory like the teacher
  (`stage_model.sh`, `3746ea8`); the next judge took 18 minutes.
* `budget.sh` prints JSC's own figure for the allocation besides Slurm's.

**18-10-2026**
* The instruction pairs were found to overlap the exam (105 of its 153
  articles); traced, removed, and every comparison with the reference rerun
  on the clean pairs (§5.8).
* norms-v2 distillation finished its epoch (7,224 steps, 4B and 8B), merged;
  held-out loss down 26% and 24%. Instruction-tuned and examined: no change
  open book (§5.8, §5.9).
* 19,141 pairs generated from the EU acts (job 2390452) lowered the open-book
  score when added (§5.8). The pairs were 44–59% questions answered from
  memory; the exam's own task is open book.
* 14,209 open-book pairs generated by EULLM Engine from the Italian codes,
  the exam's articles left out (job 2403329, §5.4). Queued for the night:
  instruction tuning on them alone and mixed with the clean pairs, four
  models each, then the judge.

**17-10-2026**
* norms-v2 built on a login node: the codes with 17,529 EU acts in Italian,
  392,538 training chunks; its packed distillation chain started (§5.9).
* Held-out exam graded by a judge model, closed and open book (job 2371747).
* Two faults in the chain fixed: a checkpoint truncated by a time limit
  (atomic save, `18f0611`) and a 50–70-minute teacher load (teacher copied
  into node memory, `9d093b7`).
* 101.6 GPU-hours in the day, the first above the 82 a day the plan needs.

**16-10-2026, night**
* Qwen3.5 distillation on legislation, 4B and 9B (jobs 2349819–2350236), and
  instruction tuning of the Qwen3.5 and Qwen3 students on 9,223 pairs, every
  model on the exam closed and open book.

**14-10-2026**
* Login-node probe of the environment (`forge/scripts/jupiter/probe_env.sh`):
  aarch64, `booster` hands out whole nodes (a job pays 4 GPU-hours an hour),
  modules GCC 14.3, CUDA 13, Python 3.13.5, PyTorch 2.9.1.
* EULLM Engine built for sm_90 on the login node. Two build failures fixed in
  the code: the CUDA static libraries were looked for only under
  `/usr/local/cuda` (the site's toolkit is a module), and the site's GCC does
  not produce position-independent code by default (the binary is now linked
  `-no-pie`).
* Job 2326280: compute nodes have no internet and no `git`; models and data
  are staged from a login node.
* Job 2326571: first engine comparison on GH200, EULLM Engine against
  llama-server at the same llama.cpp commit (§5.1).
* Jobs 2326997, 2326998: model-load investigation; GPU probe for Forge.
* Jobs 2327213, 2327214: loads four at once; second round of the runtime
  comparison (40 points). Job 2327297: Forge probe, stopped at its first
  import (venv path order, fixed).

**16-10-2026**
* JSC's data-protection assessment form for the pseudonymised court
  decisions: a first submission wrongly declared none, withdrawn and
  replaced (§7).
* EU acts in force in Italian (17,563 regulations and directives) being
  fetched outside JUPITER for a larger legislation corpus; the processors
  (`prepare_eurlex.py`, `prepare_legislation.py --all-acts`) are in the
  repository.
* Venv: flash-linear-attention 0.5.2 for Qwen3.5's linear attention (on the
  module's Triton 3.5.1); Qwen3.5-9B-Base downloaded; the held-out exam drawn
  from the legislation (217 questions). Queued: every model on the exam,
  instruction tuning on 9,223 pairs, the Qwen3.5 probe with the fast
  kernels, then the Qwen3.5 distillation (§5.7).

**15-10-2026, night**
* Job 2338844: third link; both legislation runs complete and merged.
  Job 2339283: the same runs packed, in 47 minutes (§5.3).
* Job 2340154: instruction tuning, four runs on one node, then the ten seed
  questions (§5.5). Job 2340155: 4,951 more pairs (§5.4).
* Job 2340254: the Qwen3.5 pair on GH200 (§5.6).

**15-10-2026**
* Job 2339281: 4,272 instruction pairs generated from the legislation corpus
  by EULLM Engine in 10 minutes of one node, 2,279 tok/s (§5.4).
* Job 2334585: first Forge numbers on GH200 (§5.2).
* Engine fix published: a model on GPFS stays memory-mapped (§5.1).
* Legislation corpus copied from Leonardo and split by article (7,064 chunks
  to train on, 234 held out).
* Jobs 2337122–2337123: the distillation failed at its first forward step
  (teacher inputs on the wrong GPU), fixed in `distill.py`. Job 2337859: the
  chain runs (§5.3).
* Sequence packing added to `distill.py`, and the EULLM Engine backend to the
  synthetic-data generator, both tested; JUPITER jobs written for each.

## 4. Environment on JUPITER

* **Forge** runs on the site's PyTorch module (torch 2.9.1, built for sm_90),
  with a virtual environment on top for Transformers 5.19.0, PEFT 0.21.2,
  Accelerate 1.15.0 and Datasets 5.1.0 — never a second torch from pip.
* **Models** in the project storage: Qwen3-30B-A3B-Base (teacher, 61 GB in
  BF16), Qwen3-4B-Base and Qwen3-8B-Base (students), and GGUF models for the
  engine. All Apache 2.0.
* **Job shape**: one node, two runs side by side, each on a GPU pair and its
  two Grace sockets (GPUs 0–1 with cores 0–143, 2–3 with 144–287), in
  two-hour links that resume from their newest checkpoint.
* The scripts: `tools/jupiter/` (engine), `forge/scripts/jupiter/` (Forge).

## 5. Results

### 5.1 EULLM Engine on GH200 (deliverable 5)

Against llama-server at the same llama.cpp commit, Q4_K_M, one GH200 a point,
tokens/s (EULLM Engine / llama-server; jobs 2326571 and 2327214):

| model | 1 request | 16 requests | 32 requests | 16 clients, 400 graded gsm8k |
|---|---|---|---|---|
| Qwen3-8B | 229 / 226 | 1,434 / 1,412 | | 1,156 / 1,066 |
| Qwen3-14B | 142 / 142 | 1,066 / 1,044 | | 783 / 738 |
| Qwen3-32B | 70 / 70 | 589 / 588 | 875 / 778 | 439 / 421 |
| Qwen3.6-27B (hybrid) | 75 / 74 | 513 / 394 | 700 / 392 | 432 / 343 |
| Qwen3.6-35B-A3B (MoE) | 218 / 216 | 888 / 723 | | 646 / 576 |

Equal on dense models one request at a time; ahead with many requests on the
hybrid and MoE models (up to 79% with 32 on Qwen3.6-27B), at the same
accuracy on the graded workload. One GH200 writes 888 tok/s with a
35B-A3B MoE, where Leonardo's synthetic-data generation ran at 58–64 tok/s;
the like-for-like run (same model, Qwen3-30B-A3B-Instruct-2507) is prepared
(§5.4).

**Model loading.** The engine first took 107–184 s to load where
llama-server seemed to take 2–12 s. Part of that was the measurement (the
runner did not count llama-server's load); the rest was real: the engine
read models into memory on network file systems, a rule measured right on
LUMI's Lustre, and on JUPITER's GPFS that is the slow way (job 2326997, one
16.8 GB model):

| | read into memory | memory-mapped |
|---|---:|---:|
| EULLM Engine | 53 s | 10 s |
| llama-server | 48 s | 4 s |

Four servers loading one 22 GB file at once: 34 s read in, 16 s mapped
(job 2327213). The engine now keeps models on GPFS mapped (commit
`ca0d19d`); Lustre keeps the rule.

**The three sites' comparison (job 2427647, 21-10-2026).** The same points
on LUMI-G, JUPITER and Leonardo, one device each (`docs/sites-comparison.md`).
On LUMI every server under continuous batching grew 1.3-2.5 GiB of VRAM an
hour with llama.cpp's HIP graphs on, until it died; on the GH200, Qwen3-32B
at 32 requests for 90 minutes held 50.8 GiB from start to end with CUDA
graphs on and off (0.00 GiB an hour, no server died, 34,425 and 34,771
requests, the same accuracy on gsm8k and ARC). CUDA builds keep the graphs.
Tokens/s on one GH200 (a GPU-hour writes 3,600 times as many):

| model | 1 request | 4 | 16 | 32 |
|---|---:|---:|---:|---:|
| Qwen3-8B | 226 | 576 | 1,430 | 1,480 |
| Qwen3-32B | 70 | 199 | 588 | 794 |
| Qwen3.6-35B-A3B | 214 | 401 | 736 | 778 |

Equal to 14-10's `next10` build at 1 and 16 requests on the dense models;
lower for Qwen3-32B at 32 (794 against 875) and Qwen3.6-35B-A3B at 16 (736
against 888), with the node shared by the 90-minute points this time: a
question for the engine, measured again before it is called a regression.

### 5.2 The distillation step on GH200 (deliverables 2 and 3)

Job 2334585, the Leonardo recipe (Qwen3-30B-A3B-Base teacher in BF16,
Qwen3-4B-Base student with LoRA r128 and gradient checkpointing, 2,048-token
micro-batches, 16 per optimiser step), two runs side by side on one node:

| | JUPITER (GH200) | Leonardo (A100 64 GB) |
|---|---|---|
| GPUs per run | 2 (teacher alone on one, in BF16) | 3 (teacher split over two) |
| One micro-batch | 0.41 s | — |
| Optimiser steps an hour, per run | **548–553** | ~380 |
| Steps per GPU-hour | ~276 | ~127 (**2.2×**) |
| Teacher memory | 57 GiB of 95 | — |

Loading the 61 GB teacher takes ~3.5 minutes per job (two processes reading
it at once). The teacher generating with plain Transformers in BF16 on one
GH200: 13.9 tok/s alone, 113.5 with 8 sequences, 346.9 with 32.

### 5.3 First distillation on legislation

Two arms on one node, 4B and 8B students, the Base teacher, three epochs over
the legislation corpus (1,324 optimiser steps), in two-hour links.

* First attempt (jobs 2337122–2337123, 13 minutes of node time): both runs
  stopped at the first forward step. The teacher, alone on one GPU, gets no
  device hooks from Accelerate, and the batch stayed on the student's GPU.
  Fixed in `distill.py` (commit `ce822dc`) with a test.
* Jobs 2337859, 2337861, 2338844: both runs train, unattended, link after
  link. At 1 h 39 min the 4B was at step 560 and the 8B at step 500
  (evaluation at step 400: loss 0.989, KL 0.824, CE 1.376); the second link
  ended with both at step 1,180 of 1,324, and the third resumes from the
  checkpoint of step 1,100.
* **Throughput lesson.** The legislation chunks are short (~210 tokens), and
  one chunk a micro-batch ran at 1.5–1.6 micro-batches a second, ~340
  tokens/s against ~5,000 with 2,048-token micro-batches: the fixed cost of
  each forward was the whole cost. Sequence packing (several chunks in one
  2,048-token sequence, each attending only to itself; commit `ebc56c4`)
  was added and the same runs repeated packed (job 2339283).

| | unpacked (2337859, 2337861, 2338844) | packed (2339283) |
|---|---|---|
| Node time, both runs, 3 epochs | 4 h 28 min | **47 min** |
| GPU-hours an epoch, one run | 2.98 | **0.52** |
| Optimiser steps | 1,324 | 206 |
| 4B, held-out loss / KL / CE | 1.021 / 0.854 / 1.412 (step 1,200) | 1.013 / 0.888 / 1.304 (step 200) |
| 8B, held-out loss / KL / CE | 0.938 / 0.762 / 1.347 (step 1,200) | 0.923 / 0.790 / 1.232 (step 200) |

Packed reaches the same held-out loss in a sixth of the node time: KL to
the teacher slightly higher, cross-entropy on the text lower. Packing is
the default for short-document corpora from now on, for the models it is
correct for (not Qwen3.5, §5.6).

### 5.4 Synthetic instruction data with EULLM Engine (deliverable 5)

Job 2339281: one EULLM Engine server per GH200, 32 requests each,
Qwen3-30B-A3B-Instruct-2507 (Q8_0 GGUF), the generator Leonardo ran in plain
Transformers, with the same prompts, sampling and quality filters, on the
training split of the legislation corpus:

| | JUPITER, EULLM Engine | Leonardo, Transformers |
|---|---|---|
| GPUs | 4 GH200 (one node) | 3 A100 64 GB |
| Generation speed | **2,279 tok/s** | 58 tok/s (pilot, job 58559305) |
| Per GPU | ~570 tok/s | ~19 tok/s |
| Pairs | 4,272 accepted of 4,384 (97%) in 8.4 min of generation, 10 min of node | 6,000 estimated at 7–8 node-hours |
| Energy (GPUs) | 0.20 kWh, ~5,700 generated tokens per Wh | — |

39 times the throughput per node, 29 times per GPU. The 112 rejected pairs
were turned down by the filters: 98 referred to "the text" instead of
answering, 11 were about a single case, 3 were not valid JSON. The weights
differ in precision (Q8_0 against BF16); the quality of the pairs is
measured downstream, in the instruction tuning.

Job 2340155 asked the same passages again with three more seeds: 4,951 new
pairs in 10 min 52 s of node time (0.22 kWh), 9,223 in all. Fewer than three
times 4,272, because a short passage asked the same task gives the same
question, which the generator skips as already done; more pairs need more
text, not more seeds.

Two more runs on 18-10-2026, the same four servers:

| job | pairs | from | accepted | node time | GPU energy |
|---|---|---|---:|---:|---:|
| 2390452 | instruction pairs | 244,773 EU-act chunks | 19,141 of 20,000 (96%) | 47 min | 1.17 kWh (1,469 W mean) |
| 2403329 | open-book pairs (`FORGE_GEN_KIND=openbook`) | the Italian codes, the exam's articles left out | 14,209 of 14,374 (99%) | 19 min | 0.40 kWh |

An open-book pair is the exam's task: a question, the articles retrieval
finds for it (the right one among others), and an answer from them that
cites the article; 15% ask about an article that does not exist and are
answered as such (Leonardo's `generate_openbook_pairs.py`, now with the
engine as teacher, `f3557cb`).

### 5.5 Instruction tuning (deliverable 4) and the first held-out check (6)

Job 2340154: Leonardo's stage 3 (LoRA r32, 2 epochs, the identity examples
mixed in) on the 4,272 pairs, four runs side by side on one node, one GH200
each; then each model merged and asked the ten legal-it seed questions
(keyword coverage), with Qwen3-4B-Instruct-2507 as the reference.

| run | training on one GH200 | keyword coverage | ended its turn |
|---|---|---|---|
| 4B distilled on legislation | 24.4 min | 0.385 | 10/10 |
| 4B Base, not distilled | 24.5 min | 0.410 | 9/10 |
| 8B distilled on legislation | 28.3 min | 0.447 | 10/10 |
| 8B Base, not distilled | 27.2 min | 0.455 | 10/10 |
| Qwen3-4B-Instruct-2507 (reference) | — | 0.448 | 3/10 |

Leonardo's figure is 46 minutes for 3,400 pairs on one A100: 0.81 s a pair,
here 0.34 s, **2.4 times per GPU**, and four runs at once on a node.

On the ten questions no model is ahead of another: the spread is what ten
questions give by chance, and distillation on 1.5M tokens of legislation
shows nothing there. Ten questions cannot tell, so the exam drawn from the
law (217 questions on article contents, deadlines and articles that do not
exist; reported in totals only) is now sat by every model (§5.7).

### 5.6 The Qwen3.5 pair on GH200 (deliverable 7)

Job 2340254, Qwen3.5-35B-A3B-Base teaching Qwen3.5-4B-Base (Apache 2.0,
same 248,320-token vocabulary), two pairs side by side on one node:

| | Qwen3.5 (2340254) | Qwen3 (2334585) |
|---|---|---|
| Teacher load / memory | 69 s / 64.6 GiB | ~200 s / 57 GiB |
| 2,048-token micro-batch | 1.79 s | 0.41 s |
| Optimiser steps an hour at 16 | 125 | 548–553 |
| Teacher generating, 1 / 8 / 32 sequences | 11.4 / 92.7 / 369.6 tok/s | 13.9 / 113.5 / 346.9 tok/s |

Transformers loads the multimodal checkpoints as text-only models, and
generation runs as fast as Qwen3's. Training was four times slower because
the linear-attention layers (three in four) ran Transformers' reference
PyTorch path: flash-linear-attention was not installed. It is now (0.5.2,
on the module's Triton). Packing is not used for Qwen3.5: its
linear-attention layers carry a state along the sequence that the
per-document mask does not reset.

### 5.7 Running on 16-10-2026

* Every model of §5.5 on the 217-question exam.
* Instruction tuning on the 9,223 pairs: the 4B distilled unpacked and
  packed, the 4B Base, the 8B packed (packed against unpacked, distilled
  against not, and more pairs).
* The Qwen3.5 probe again with the fast kernels, then the Qwen3.5
  distillation on legislation, 4B and 9B students, in two-hour links.

### 5.8 The held-out exam, graded (17-10-2026, deliverable 6)

Every model of §5.5–5.7 sat the 217-question exam twice: closed book, and
open book, each question with the articles BM25 finds for it in the
legislation in front. Qwen3-30B-A3B-Instruct-2507 graded every answer
against the text of the article (correct, partial, wrong; rubric v3, as on
Leonardo; score = correct + half the partial, over 217), four graders on
one node (job 2371747, 34 minutes, 0.44 kWh). Totals only: the questions
stay held out.

| model (instruction-tuned on the same pairs) | open book | correct |
|---|---:|---:|
| Qwen3.5-9B distilled on legislation | **0.811** | 175 |
| Qwen3.5-9B Base | 0.804 | 172 |
| Qwen3.5-4B Base | 0.781 | 168 |
| Qwen3-8B distilled, packed (9,223 pairs) | 0.767 | 165 |
| Qwen3-4B-Instruct-2507 (reference, as released) | 0.765 | 159 |
| Qwen3.5-4B distilled on legislation | 0.765 | 164 |
| Qwen3-8B distilled (4,272 pairs) | 0.737 | 158 |
| Qwen3-4B distilled, packed (9,223 pairs) | 0.730 | 157 |
| Qwen3-4B Base (4,272 / 9,223 pairs) | 0.717 / 0.714 | 153 / 152 |
| Qwen3-8B Base (4,272 pairs) | 0.712 | 154 |
| Qwen3-4B distilled (9,223 / 4,272 pairs) | 0.703 / 0.694 | 147 / 149 |

**The instruction pairs overlap the exam.** The exam was drawn from every
Normattiva article and the pairs from passages of the training split, with
no article left out of either. Traced back to their passages
(`pairs_exam_overlap.py`, 18-10-2026): 251 of the 9,223 pairs ask about an
exam article, and 105 of the exam's 153 articles have pairs about them. The
reference was trained on none of them, so every figure of ours above may be
inflated against it. Rerun on the 8,972 pairs that touch no exam article
(jobs 2390511 and 2390513, 18-10-2026), four Base models side by side:

| model, instruction-tuned on the clean pairs | open book | correct | training, one GH200 |
|---|---:|---:|---:|
| Qwen3.5-9B Base | **0.790** | 171 | 47.7 min |
| Qwen3.5-4B Base | **0.786** | 168 | 41.8 min |
| Qwen3-4B-Instruct-2507 (reference) | 0.765 | 159 | — |
| Qwen3-8B Base | 0.747 | 159 | 59.6 min |
| Qwen3-4B Base | 0.684 | 146 | 48.3 min |

Every model moves by at most a few questions against its run on the
overlapping pairs: the overlap inflated little. Both Qwen3.5 models stay
ahead of the reference (+9 and +12 correct answers of 217) on pairs that
never saw an exam article; this is the comparison that stands.

Two more questions on the same clean pairs and exam (jobs 2393734–2393736,
2398718–2398719, 18-10-2026):

| question | model | without | with |
|---|---|---:|---:|
| Does distillation on norms-v2 (139M tokens, one epoch) help? | Qwen3-4B | 0.684 | 0.689 |
| | Qwen3-8B | 0.747 | 0.744 |
| Do 19,141 more pairs from EU acts help (28,113 in all)? | Qwen3.5-9B | 0.790 | 0.776 |
| | Qwen3.5-4B | 0.786 | 0.747 |
| | Qwen3-4B | 0.684 | 0.664 |

Distillation on a corpus a hundred times larger still moves nothing open
book. Three times the pairs, two in three of them about EU acts, lower
every score on an exam about Italian codes (by 3 to 9 correct answers):
pairs about the text the model will be asked about count, more pairs about
other text do not.

**Open-book pairs (19-10-2026).** The 14,209 open-book pairs (§5.4), alone
(`ob`) and with the 8,972 clean instruction pairs (`mix`), two epochs, the
same four models, the same exam (jobs 2403330–2403558, graded by 2413383):

| model | clean pairs | open-book pairs | both |
|---|---:|---:|---:|
| Qwen3.5-4B Base | 0.786 | 0.864 | **0.878** |
| Qwen3.5-9B Base | 0.790 | **0.876** | 0.820 |
| Qwen3-8B Base | 0.747 | **0.866** | 0.836 |
| Qwen3-4B Base | 0.684 | 0.839 | **0.848** |
| Qwen3-4B-Instruct-2507 (reference) | 0.765 | | |

Pairs in the exam's own form raise every model by 7.8 to 15.5 points, and
the best, Qwen3.5-4B with both sets, answers 186 of 217 right against 159
for the reference. Whether the clean instruction pairs add to them is mixed
(up for the 4B models, down for the 9B and the 8B), as Leonardo found when it
trained on open-book pairs alone. The judge loaded its grader from node
memory: 18 minutes for 20 answer sets.

**Leonardo's open-book recipe (21-10-2026).** The same 14,209 open-book
pairs, one epoch instead of two, as Leonardo trained its published models
(lr 1e-4, 4,096-token sequences, one pair at a time, 16 accumulated;
instruct bases keep their chat rows, Ministral our system prompt in place of
its "Le Chat" one), and the exam also asked without the note on missing
articles, as the product asks (jobs 2429166-2429167, graded by 2429168):

| model, one epoch on the open-book pairs | open book | correct | without the note | correct |
|---|---:|---:|---:|---:|
| Ministral-3-8B-Instruct-2512 | **0.887** | **189** | **0.887** | **189** |
| Qwen3.5-4B Base | 0.880 | 187 | 0.841 | 178 |
| Qwen3-4B-Instruct-2507 | 0.869 | 184 | 0.869 | 184 |
| Qwen3.5-9B Base | 0.862 | 182 | 0.848 | 179 |
| Qwen3-4B-Instruct-2507, not trained (reference) | 0.765 | 159 | 0.765 | 159 |

One epoch does as well as two (Qwen3.5-4B 0.880 against 0.864, the 9B
0.862 against 0.876), in half the training. Ministral-3-8B-Instruct, the
base of Leonardo's published `legal-it-8b`, is the best model on this exam
so far, 189 of 217 right, and loses nothing without the note; so does the
trained Qwen3-4B-Instruct (184, 25 more than untrained). The Base models
lose 3 to 9 answers without it: an instruct start reads missing articles
right without being told. The top four are within 7 questions of each
other, less than the exam separates reliably; their lead over the reference
(+23 to +30) is not. Closed book every model stays at 0.000-0.023.

**Distilled or not, under the open-book recipe (22-10-2026).** The
experiment Leonardo listed and never ran (`docs/legal-it-experiments.md`,
§6, item 3), on the law instead of the rulings: Qwen3 4B and 8B distilled
on norms-v2 (139M tokens, one epoch, §5.9) against the same Base models,
all four through the same recipe (one epoch on the open-book pairs), the
exam with and without the note (jobs 2455477, graded by 2455480):

| model | open book | correct | without the note | correct |
|---|---:|---:|---:|---:|
| Qwen3-8B distilled on norms-v2 | **0.873** | **184** | **0.866** | **183** |
| Qwen3-8B Base | 0.859 | 181 | 0.827 | 174 |
| Qwen3-4B distilled on norms-v2 | 0.855 | 178 | 0.832 | 173 |
| Qwen3-4B Base | 0.836 | 176 | 0.818 | 172 |
| Qwen3-4B-Instruct-2507 (reference) | 0.765 | 159 | 0.765 | 159 |

The distilled model is ahead in all four comparisons, by 1 to 3 questions
with the note and by 1 (4B) and 9 (8B) without it: the distilled 8B loses 1
answer when the note is taken away, its Base 7. With the note the margins
are within what the exam separates; without it, the 8B's is the largest
difference distillation has made on this exam. Whether it holds for
Qwen3.5 is the same comparison on the 4B and the 9B, once their
distillation on norms-v2 ends.

**Qwen3.5 halfway (23-10-2026).** The same comparison on the Qwen3.5
students of the norms-v2 chain at the checkpoints of 22-10 (4B at step
8,500, 9B at 9,100, of the epoch's 15,625), each merged into its Base by the
job and put through the same recipe (job 2466380, graded by 2466381),
against the Base models of the recipe above:

| model | open book | correct | without the note | correct |
|---|---:|---:|---:|---:|
| Qwen3.5-9B distilled on norms-v2, step 9,100 | **0.892** | **189** | **0.882** | **187** |
| Qwen3.5-9B Base | 0.862 | 182 | 0.848 | 179 |
| Qwen3.5-4B distilled on norms-v2, step 8,500 | 0.878 | 186 | 0.836 | 177 |
| Qwen3.5-4B Base | 0.880 | 187 | 0.841 | 178 |

Distillation moves the 9B by 7 questions with the note and 8 without it,
the largest gain it has made on this exam, and the 9B ties
Ministral-3-8B-Instruct, the best so far (189 and 187); the 4B stays where
its Base is (1 question less in both). As with Qwen3, the larger student
gains and the smaller one hardly does.

**Qwen3.5 at the end of the epoch (24-10-2026).** The same recipe on the two
students at step 15,625, merged by the distillation itself (job 2480052,
graded by 2480053):

| model | open book | correct | without the note | correct |
|---|---:|---:|---:|---:|
| Qwen3.5-9B distilled, whole epoch | 0.882 | 188 | 0.878 | 187 |
| Qwen3.5-9B distilled, step 9,100 | 0.892 | 189 | 0.882 | 187 |
| Qwen3.5-9B Base | 0.862 | 182 | 0.848 | 179 |
| Qwen3.5-4B distilled, whole epoch | **0.892** | **189** | **0.864** | **183** |
| Qwen3.5-4B distilled, step 8,500 | 0.878 | 186 | 0.836 | 177 |
| Qwen3.5-4B Base | 0.880 | 187 | 0.841 | 178 |
| Ministral-3-8B-Instruct | 0.887 | 189 | 0.887 | 189 |

The 9B keeps the gain it had halfway (+6 and +8 over its Base) and adds
nothing in the second half; the 4B, level with its Base halfway, ends 2 and
5 questions ahead. The held-out loss kept falling over the second half (the
9B from 0.814 at step 6,000 to 0.786 at 9,500 and on), so the students go on
learning the law while the exam stays where it was: five models are now
within 189 of 217 open book, and the differences between them, 1 to 3
questions, are less than this exam separates. Whatever more distillation
adds, this exam no longer measures it.

**The complete vertical (22-10-2026, deliverables 1 and 8).** The two best
models of the recipe above, merged, made into what ships and examined as it
ships (`sbatch_vertical.slurm`, jobs 2447162 and 2449393, graded by 2447164
and 2449394): converted to
GGUF F16 by llama.cpp's converter at the commit EULLM Engine is built on,
quantized to Q4_K_M, and asked the same exam through EULLM Engine
(`legal_eval.py --runtime eullm`, the prompt sent raw, 16 questions at once
in continuous batching) and through llama-server at once:

| model, open-book recipe | open book | correct | without the note | correct |
|---|---:|---:|---:|---:|
| Ministral-3-8B-Instruct, bf16, Transformers | 0.887 | 189 | 0.887 | 189 |
| Ministral-3-8B-Instruct, Q4_K_M, EULLM Engine | **0.889** | **189** | 0.882 | 187 |
| Ministral-3-8B-Instruct, Q4_K_M, llama-server | 0.885 | 188 | 0.887 | 188 |
| Qwen3.5-4B, bf16, Transformers | 0.880 | 187 | 0.841 | 178 |
| Qwen3.5-4B, Q4_K_M, EULLM Engine | 0.887 | 189 | 0.841 | 178 |
| Qwen3.5-4B, Q4_K_M, llama-server | 0.878 | 186 | 0.850 | 180 |

| stage (seconds) | Qwen3.5-4B | Ministral-3-8B |
|---|---:|---:|
| instruction tuning, one GH200 | 8,029 | (two links, the same job) |
| GGUF F16 | 78 | 96 |
| Q4_K_M | 13 | 41 |
| the 217-question exam through EULLM Engine | 66 | |

Quantization to Q4_K_M and the engine cost nothing the exam can see: the
answer sets of each model are within 3 questions of each other, in both
directions, and Ministral without the note keeps its lead (187-189).
From merged weights to a graded GGUF served by EULLM Engine takes about two
and a half minutes of a node; the vertical is its instruction tuning. The
first try for Ministral-3-8B-Instruct stopped at the conversion, which
imports `sentencepiece` before it falls back to the HF tokenizer (`03821b8`);
its rerun took 5.5 minutes of a node.

Why, as far as the data say. Distillation did learn the law: the held-out
loss fell from 0.914 to 0.674 for the 4B and from 0.827 to 0.625 for the 8B
over the epoch (evaluations at steps 200 and 7,200). Open book, though, the
article is in the prompt, so knowing it adds little; closed book, the
exam's questions (deadlines, the content of a given article) are beyond what
any of the models recalls. And instruction tuning teaches a behaviour, not
facts: 44% of the clean pairs and 59% of the EU pairs are questions answered
from memory, with no text in the prompt (the generator rejects questions
that refer to a text), and none has the retrieved articles in front of the
answer. More of them teach the model to answer without reading. The next
pairs are the exam's own task (`generate_openbook_pairs.py`, Leonardo's
open-book pairs): a question, the articles retrieval finds for it, the
answer from them citing the article, and questions about articles that do
not exist, answered as such; now generated by EULLM Engine (`f3557cb`).

Closed book every model, the reference included, scores 0.000–0.023: none
knows the articles by heart. Open book, the two Qwen3.5-9B models score
ahead of the reference (+10 questions of 217), and still are without the
overlap (above). A
model distilled and the same model not distilled stay within a few
questions of each other in every pair: 1.5M tokens of legislation move
nothing measurable; the family and the size of the student do. Whether a
corpus a hundred times larger does is what norms-v2 asks (§5.9).

### 5.9 norms-v2: the codes with the EU acts in Italian (from 17-10-2026)

The Italian codes with 17,529 EU acts in force, in Italian, fetched from the
Publications Office (`prepare_eurlex.py`): 392,538 training chunks, ~220M
tokens. A fixed sample of 250,000 (~139M tokens) and 3,000 held out is the
corpus of a packed distillation chain, 4B and 8B students, one epoch, 7,224
optimiser steps, two-hour links.

* A link killed by its time limit while saving left a truncated
  `training_state.pt` (8B, checkpoint-1100), and every later link of the 8B
  failed at once reading it. The state is now written under a temporary name
  and renamed, and a truncated one is skipped for the one before
  (`18f0611`); the 8B resumed from checkpoint-1000 (job 2371817).
* Each link spent 50–70 minutes of its two hours loading the teacher (links
  2362188–2362191 and 2371817; 3.6 minutes for the first link, 12 for
  2371816), against 3.5 minutes on 14-10: the 61 GB read from `$PROJECT`
  twice, once per run, in many small reads at once, as fast as the shared
  file system allows at that hour. The four graders of job 2371747 loaded
  theirs quickly the same day. The teacher is now copied once per node into
  memory (`/dev/shm`, a few large reads) and both runs load it from there
  (`9d093b7`), from link 2375535: 49 s for the copy, the runs training
  after 4–5 minutes instead of an hour.
* Halfway (4B at step 3,400, 8B at 2,800, jobs 2381934–2381935), instruction
  tuned and examined open book: the 4B 0.712 against 0.714 for the 4B Base,
  the 8B 0.740 against 0.751 for the 8B Base. Open book the article is in
  front of the model, so the exam measures reading it, which distillation
  on the law is not expected to change; its effect is the held-out loss.
* Qwen3.5-35B-A3B-Base teaching Qwen3.5-4B-Base and 9B-Base side by side on
  one node, unpacked (§5.6), one epoch of the 250,000 chunks (15,625 steps
  each): seven links, 2431499-2431505, from 21-10 16:37 to 23-10 21:59 UTC,
  six of 7 h 51 min and the last of 6 h 12 min, 53.3 node-hours, 213 GPU-hours
  for the two students (deliverable 7).

### 5.10 A candidate teacher: Mistral Small 4 (from 19-10-2026)

Mistral Small 4 (`mistralai/Mistral-Small-4-119B-2603`, Apache 2.0, a 119B
mixture of experts that can reason before answering), examined as Leonardo
examines its candidates: `legal_eval.py` open book, retrieval hybrid (BM25,
Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B) over the Italian codes, no note
on missing articles, once answering directly (400 new tokens) and once
reasoning first (`reasoning_effort` high, 4,000). Two question sets that are
not public: 36 trap questions and 145 practical ones. The questions and the
answers stay on the project storage, readable by the user alone, and travel
to Leonardo only over SSH; Leonardo's judge grades them with the other
candidates. The log carries counts and times only (`--quiet`).

The checkpoint is FP8. Transformers runs it through kernels it fetches from
the Hugging Face Hub, out of a compute node's reach (jobs 2414120, 2414122),
and its dequantize-on-load left the fused experts in FP8 (jobs
2418651–2418654); the model was converted once to BF16 on a login node
(`dequantize_fp8.py`, 238.8 GB) and is read from `$PROJECT` over the
node's four GPUs.

| set, mode | job | time | ended its turn | abstained | cites articles not retrieved | GPU energy |
|---|---|---:|---:|---:|---:|---:|
| traps, direct | 2419006 | 1,615 s | 15/36 | 10/36 | 7/36 | 0.28 kWh |
| traps, reasoning | 2419007 | 2,463 s | 34/36 | 10/36 | 6/36 | 0.52 kWh |
| practical, direct | 2422086 | 922 s | 45/145 | 3/145 | 12/145 | 0.22 kWh |
| practical, reasoning | 2422087 | 4,782 s | 140/145 | 2/145 | 17/145 | 1.36 kWh |
| traps, direct, 1,000 tokens | 2424181 | 868 s | 34/36 | 9/36 | 6/36 | 0.19 kWh |
| practical, direct, 1,000 tokens | 2424182 | 1,922 s | 130/145 | 3/145 | 14/145 | 0.49 kWh |

Answering directly, the model ran out of its 400 tokens in 21 of 36 and
100 of 145 answers: it writes long. With 1,000 tokens 34 of 36 and 130 of
145 end their turn, in about twice the time; reasoning first, 34 of 36 and
140 of 145, in three to five times the time of the 400-token run. The six
answer sets (543 answers) go to Leonardo's judge; the 400-token ones are
kept for comparison with the candidates examined there at that length.

**Graded on Leonardo** (its judge and rubric; the files stayed where they
are). On the 36 trap questions, without the note: 10 right answering
directly, 11 with 1,000 tokens, 12 reasoning first, against 16 for
Qwen3.6-27B and 14 for the published `legal-it-8b` (16 with our system
prompt). Citations of articles not among the retrieved texts were judged
wrong almost every time (4-5 of 6-7 on the traps, 8-12 of 12-17 on the
practical questions), a real fault for a RAG model. On the practical exam,
provisionally, 55-60 right of 145 against 60-61 for the published 8B.
Mistral Small 4 is not a better teacher in any mode, and the teacher stays
as it is: no more JUPITER time on it (`docs/legal-it-experiments.md`, §9).

### 5.11 Our models on the traps and the practical exam (24-10-2026)

The two private sets of §5.10, now asked of our own models in the same way
(`sbatch_teacher_eval.slurm`, jobs 2486201-2486208, with Ministral's system
prompt for Ministral) and graded on JUPITER by the same script and grader as
Leonardo's (`sbatch_judge.slurm` with `JUDGE_ANSWERS_DIR`, jobs 2486113 and
2486209). Mistral Small 4's answers of 20-10, graded again here, come out
within one question of Leonardo's grades (traps 10, 10 and 13 of 36 against
10, 11 and 12; practical 60, 55 and 60 of 145), so the two judges agree.
Correct answers:

| model | traps (36) | practical (145) | practical, score |
|---|---:|---:|---:|
| Qwen3.5-9B distilled, open-book recipe | 3 | **66** | **0.528** |
| Qwen3.5-4B distilled, open-book recipe | 8 | 62 | 0.500 |
| Qwen3.5-9B Base, open-book recipe | 6 | 58 | 0.459 |
| Ministral-3-8B-Instruct, open-book recipe | 11 | 65 | 0.500 |
| Mistral Small 4, direct (§5.10) | 10 | 60 | 0.417 |
| Qwen3.6-27B, on Leonardo | 16 | | |
| `legal-it-8b` published, on Leonardo | 14 | | |

On the practical exam, harder than the held-out one, distillation moves the
9B by 8 questions (58 to 66), ahead of every model asked, the 119B teacher
candidate included. On the traps it does the opposite: the 9B falls from 6
to 3 of 36, and no model of the open-book recipe reaches the published
`legal-it-8b`, whose training on Leonardo included false premises to refuse.
The recipe here teaches answering from the retrieved text, never refusing a
premise; before this is concluded, answers are read both ways (a judge has
failed right answers before, `forge/CLAUDE.md`).

**The false-premise round (24-10-2026).** Leonardo's false-premise pairs
(`make_premise_pairs.py`: a wrong deadline or penalty, an article that does
not exist, a repealed one taken for one in force, answered by correcting the
premise in three checked steps), 1,606 generated here from the legislation
alone with the exam's, the practical exam's and the traps' articles left
out (job 2488357), added to the open-book pairs; the distilled Qwen3.5 4B
and 9B tuned on both (2488358, 3 h 17 min), then all three exams
(`submit_premise_chain.sh`):

| model | traps (36) | practical (145) | held-out, open book | without the note |
|---|---:|---:|---:|---:|
| Qwen3.5-9B distilled, + premises | **11** | **67** | 188 | **188** |
| Qwen3.5-9B distilled | 3 | 66 | 188 | 187 |
| Qwen3.5-4B distilled, + premises | 9 | 63 | 184 | 181 |
| Qwen3.5-4B distilled | 8 | 62 | 189 | 183 |
| Ministral-3-8B-Instruct, open-book recipe | 11 | 65 | 189 | 189 |
| `legal-it-8b` published, on Leonardo | 14 | | | |

The 9B goes from 3 traps to 11, level with Ministral, and loses nothing
elsewhere: the best practical score so far and 188 of 217 with and without
the note. The 4B gains one trap and loses 5 and 2 questions on the held-out
exam. The distilled 9B with the premises is the candidate; the published
8B's 14 traps came with reinforcement learning on top, which this round
does not have.

The final distilled pair through the vertical (GGUF Q4_K_M, job 2493893,
graded by 2493894), against their bf16 scores of 188 and 187 (9B) and 189
and 183 (4B): the 9B 185 and 184 through EULLM Engine, 184 and 184 through
llama-server; the 4B 183 and 179, and 183 and 178. Quantization costs the
9B 3 questions, within what the judge alone moves; the 4B up to 6, more
than the Qwen3.5-4B before distillation lost (none).

The candidate, the distilled 9B with the premises, through the same vertical
(job 2496202, graded by 2496203): 191 and 187 of 217 through EULLM Engine,
186 and 187 through llama-server, against 188 and 188 in bf16. As it would
ship, Q4_K_M served by EULLM Engine, it keeps its score.

**A larger trap test (25-10-2026).** The 36 LexIA traps are too few to
steer by (the judge alone moves one or two) and must stay a test. 390
questions of the same kinds were drawn from the legislation on articles no
exam and no premise pair trained on uses (`make_trap_test.py`): a wrong
deadline, penalty or procedibility, an article that does not exist (207),
a repealed one, a ruling cited for a deadline, each with true twins that
must not be refused. Correct answers, by the judge (of 390):

| model | judge | judge-free check |
|---|---:|---:|
| Qwen3.5-4B distilled, + premises | 383 | 99.5% |
| Qwen3.5-9B distilled, + premises | 381 | 99.5% |
| Ministral-3-8B-Instruct | 284 | 27.4% |
| Qwen3.5-9B distilled | 241 | 29.0% |
| Qwen3.5-9B Base | 206 | 30.0% |

The judge-free check (`score_trap_test.py`, the GRPO rewards' check) knows
only the phrasings of the three-step format the premise pairs teach, and
fails right answers written otherwise: between formats the judge decides.
The models trained on the premises pass 98% and refuse almost no true
premise, but the test asks in the very templates they were trained on,
while LexIA, written by people, stays at 11 of 36: it measures the
templates. The same test rewritten by a teacher in three styles (a case
told by a client, a short colloquial question, a professional taking the
fact for granted; `paraphrase_trap_test.py`), every number of the question
kept, is the next measure.

Rewritten (job 2512957, 1,050 of 1,170 rewrites kept, every number of the
question in place) and asked of the same five models (2512959-2512964,
judge 2512966):

| model | templated (of 390) | rewritten (of 1,050) |
|---|---:|---:|
| Qwen3.5-9B distilled, + premises | 97.7% | **91.9%** |
| Qwen3.5-4B distilled, + premises | 98.2% | 91.0% |
| Ministral-3-8B-Instruct | 72.8% | 62.5% |
| Qwen3.5-9B distilled | 61.8% | 52.2% |
| Qwen3.5-9B Base | 52.8% | 45.9% |

Other words cost every model 6 to 10 points, and the models trained on the
premises keep their lead of about 40 over the same model without them. So
the phrasing does not explain the 11 of 36 on LexIA: its traps are, in
good part, of kinds the generated premises never ask (a principle
attributed to a ruling, a question outside the corpus, an article that
retrieval cannot find), as Leonardo found.

**GRPO on JUPITER (prepared 25-10-2026).** On Leonardo the best 8B, r2l,
came from the same false premises followed by GRPO on practical questions
and on premises: 87 of 145 on the practical exam against 60 for the
published model, and 14 LexIA traps. The same recipe is ported here for
the distilled Qwen3.5-9B with the premises (`submit_grpo_round.sh`):

* `grpo_train.py` unchanged; LoRA rank 32, eight answers a prompt, learning
  rate 1e-5, as in Leonardo's rounds.
* One node: the policy on GPUs 0-2, one process each. The judge is on
  GPU 3. It grades the practical questions against their article with
  rubric v3, and is Qwen3-30B-A3B-Instruct-2507 Q8_0 served by EULLM
  Engine. Leonardo served the same judge with llama-server. The verifiable
  rewards grade the premises.
* The prompts are Leonardo's. They leave out Leonardo's exams but not the
  trap test drawn here, so `filter_grpo_prompts.py` drops every prompt on
  an article of that test, the private sets or the held-out exam, as
  `make_trap_test.py` does.
* Before the training, a smoke test of three steps on 48 prompts. The
  training waits for it to succeed.
* The round ends with five sets asked open book without the note: the
  trap test, its rewrites, the LexIA traps, the practical exam and the
  held-out exam. The model it starts from is asked the sets it has no
  answers for, and the judge then grades both models.

First round, g9-r1 (26-10-2026), on 2,184 of r2o's prompts, 300 steps in
two hours. Judge's grades, correct + partial:

| set | dqp 9B (start) | g9-r1 |
|---|---:|---:|
| practical exam (145) | 67 + 21 | **79 + 16** |
| held-out exam, open book, no note (217) | 189 + 9 | **198 + 3** |
| LexIA traps (36) | 11 | 9 |
| trap test (390) | 381 | 384 |
| trap test rewritten (1,050) | 965 | 964 |

Paired (`compare_graded.py`, questions only g9-r1 got right : only the
start did):

* Practical exam: 17:5, p=0.017 strict. Counting "partial" as right it is
  12:5, p=0.14.
* Held-out exam: 12:3, p=0.035 strict; 6:3, p=0.51 lenient. The judge-free
  check is 3:1.
* LexIA: 0:2, p=0.50.
* Trap test: 3:0. Its rewritten version: 13:14.

By the rule we keep, a difference is real only if it holds both strict and
lenient, so none is shown yet. What GRPO did is mostly turn partial
answers into complete ones (21 to 16 partials on the practical exam, 9 to
3 on the held-out exam). On Leonardo r2h's gain was 29:6 strict, p<0.001.
The second round, g9r-r1 (from the 9B that the rest of norms-v2 had
helped on LexIA; jobs 2529733-2529738), uses the same prompts.

The training log says why the gain is thin. A step had three prompts of
eight answers each. In most steps two of the three groups, or all three,
had every answer graded the same (zero-std 0.67-1.00), and the mean
reward stayed between 0.6 and 1.0. Only about a third of the groups
taught anything. The 300 steps also saw 900 prompts, 41% of the 2,184.
The next round therefore takes six prompts a step (`--grad-accum 2`, the
same memory) and another order of the prompts (`--seed`).

### 5.12 llama.cpp 1.0 in the engine (14-11-2026, deliverable 5)

The engine moved from llama.cpp b12283 (release 0.8.9) to llama.cpp's first
major release, v1.0.0 (branch `chore/llama-cpp-v1.0.0`,
`docs/llama-bump-v1.0.0.md`). Both were built here for sm_90
(`tools/jupiter/build_engine.sh`, labels `v089` and `llama-v1`) and measured
on c07's points, one GH200 a point (jobs 2900726 and 2900727), Qwen3.6-27B
Q4_K_M, tokens/s over all requests:

| requests | EuLLM 0.8.9 | EuLLM, llama.cpp 1.0 | llama-server (the same binary for both) |
|---:|---:|---:|---:|
| 1 | 80.3 | not measured | 74.4-74.5 |
| 4 | 213 | **306** (+44%) | 188-189 |
| 16 | 531 | **717** (+35%) | 414-421 |
| 32 | 652 | **734** (+13%) | 426-428 |

Each of four requests at once writes 78.2 tokens/s instead of 54.3, nearly
one request's speed. The gain is llama.cpp 1.0's kernel for quantized
products of 2 to 24 tokens on NVIDIA GPUs from Ampere on (#31533): on the
RTX 5070 Ti of the reference PC it gives 6% with four requests and 10% with
eight, on the H100 up to 44%. llama-server is the runtime installed for c07
at an older llama.cpp, so its column compares EuLLM's versions, not the two
programs at llama.cpp 1.0.

MTP, Qwen3.5-9B-MTP Q4_K_M with `--mtp 2`, one request (job 2900728, third
run of each):

| | story | code | drafts kept |
|---|---:|---:|---|
| 0.8.9 | 270.6 | 334.7 | 52% / 80% |
| llama.cpp 1.0 | 271.2 | 335.4 | 51% / 78% |
| either, `--mtp 0` | 216.3-216.8 | 216.0-216.3 | |

Level here. On the reference PC the same kernel checked drafts with numbers
other than one token's and kept 61% of them instead of 68%, 4-7% slower; the
engine now turns it off where MTP drafts (patch `0015`), which costs nothing,
since drafting serves one request at a time. These two builds predate that
switch.

## 6. Energy

Slurm keeps no energy for jobs on JUPITER Booster (`ConsumedEnergy` empty), so
every Forge job samples the GPUs' power with `nvidia-smi` (every 1–5 s) and
sums it (`forge/scripts/jupiter/energy.py`). Idle, a node's four GPUs draw
~390 W together (job 2327297). The carbon footprint will be derived from the
figures below with the site's energy mix.

| job | what | GPU energy |
|---|---|---|
| 2339281 | 4,272 instruction pairs, EULLM Engine | 0.20 kWh (1,359 W mean) |
| 2340155 | 4,951 more pairs | 0.22 kWh (1,357 W mean) |
| 2340154 | four instruction-tuning runs and their evaluation | 1.21 kWh in 1.43 h (844 W mean: the evaluations leave the GPUs mostly idle) |
| 2340254 | Qwen3.5 probe | 29 Wh training loops, 15 Wh generating |
| 2371747 | the judge, 30 answer sets of 217 questions | 0.44 kWh in 0.57 h (765 W mean) |
| 2390452 | 19,141 instruction pairs from the EU acts, EULLM Engine | 1.17 kWh in 0.79 h (1,469 W mean) |
| 2403329 | 14,209 open-book pairs, EULLM Engine | 0.40 kWh in 0.31 h (1,269 W mean) |
| 2419006, 2419007 | Mistral Small 4 on 36 questions, direct and reasoning | 0.28 and 0.52 kWh |
| 2422086 | Mistral Small 4 on 145 questions, direct | 0.22 kWh in 0.26 h (856 W mean) |
| 2422087 | Mistral Small 4 on 145 questions, reasoning | 1.36 kWh in 1.33 h (1,021 W mean) |
| 2424181, 2424182 | Mistral Small 4, direct, 1,000 tokens, 36 and 145 questions | 0.19 kWh in 0.24 h, 0.49 kWh in 0.53 h |

## 7. Data governance

* **What the proposal declared.** The project handles personal data:
  pseudonymised Italian court decisions (Corte di Cassazione 2021–2026,
  Consiglio di Stato 2017–2024), as the call's form required us to state,
  and we committed to a data processing agreement with the production site
  before any of it is uploaded. The Principal Investigator's Agreement
  (14-10-2026) is JSC's standard form, which excludes personal data without
  such an agreement.
* **The agreement is being sought.** On 15-10-2026 JSC was asked by e-mail
  for it; JSC answered with its Data Protection Team's assessment form, the
  step before the addendum to its terms of use. On 16-10-2026 the form was
  first submitted by mistake declaring no personal data; that submission is
  withdrawn by e-mail to the Data Protection Team and replaced by one for
  the pseudonymised decisions.
* **22-10-2026: JSC's answer.** The data as described fall under the GDPR;
  JSC's Data Protection Team asks for its checklist (data, purpose, who
  processes and accesses them, storage, legal basis, retention, data
  minimisation, technical and organisational measures), to assess them
  with its DPO, and for any prior approval of ours or consent form.
* **08-11-2026: the addendum.** After the checklist, JSC's DPO raised no
  objection to the processing as described, and JSC sent an amendment to
  clause 1 of the usage agreement, to be signed by the PI and returned
  before any transfer. Its terms: only anonymised or pseudonymised data,
  and nothing that could allow the data subjects to be re-identified, may
  be stored or processed on JUPITER; the data are encrypted in transfer to
  and from JSC (SSH, rsync and scp over SSH; UFTP only with its data
  channel encrypted); and they are kept only as long as processing them
  requires and deleted immediately afterwards. The PI and every project
  member are responsible for it. The PI's reading of the retention clause
  (09-11-2026): the data stay on JUPITER as long as the project still needs
  to process them, across runs, and are deleted once it no longer does,
  at the end of the project at the latest; the signed amendment is sent
  and the transfer starts without waiting for a reply. Before upload every
  text file passes the structured-identifier check (`sweep_structured_pii.py`,
  report only, nothing found), as the checklist declared.
* **What comes from Leonardo (09-11-2026):** the ruling summaries
  rewritten (`principi*.jsonl`, 1.3 GB), the ruling cards (`cds` 0.2 GB,
  `cass` 1.8 GB), the pseudonymised decisions as training sets
  (`legal_it` 2.9 GB, `legal_it_amm` 1.0 GB), the 30B teacher's continued
  pretraining adapter on the decisions (0.4 GB) and the jpn14 and jpn17
  adapters; not the evaluation answers on the decisions (`eval/cds`,
  `eval/cass`, 11.7 GB). Every JSONL file is checked on Leonardo before it
  leaves, every field of every line (`sweep_structured_pii.py --field '*'`,
  report only): a file with a hit is not sent. Into
  `$PROJECT/$USER/forge/caselaw/`, readable by the user alone.
* **The check before the transfer (09-11-2026)** found 25 tax codes in 23
  records of `legal_it/train.jsonl`, which the pseudonymisation had let
  through; the other 18 files were clean, and nothing was sent. A copy was
  corrected on Leonardo (`--apply`: each code replaced by
  `[CODICE_FISCALE]`, the backup with the originals deleted at once),
  checked again on every field (nothing found), and that copy is what
  went. The original on Leonardo, on which the 30B's continued
  pretraining of September was trained, still holds them: left to the
  PI. The rejects files of the cards (nine, 9-27 KB) went with the rest
  through a filter of ours in the wrong order without having been checked;
  checked afterwards on every field, all nine clean, and deleted on
  JUPITER since nothing needs them.
* **On JUPITER (09-11-2026):** 56 files, 7.6 GB in `caselaw/` (cards 1.6
  GB, datasets 3.9 GB, ruling summaries 1.3 GB, adapters 0.8 GB), the nine
  rejects files deleted on arrival.
* **Until the addendum was signed and returned** JUPITER held legislation (Normattiva,
  EUR-Lex: public), public benchmarks, synthetic pairs generated from them
  and ruling summaries that carry nothing of the case, and no court
  decision is uploaded. The teacher on JUPITER is accordingly the Base
  model, without the continued-pre-training adapter trained on the
  decisions on Leonardo.
* **The measures declared, which bind the processing once allowed:** names
  of parties, lawyers and magistrates replaced; tax codes, VAT numbers,
  IBANs, addresses, phone numbers, e-mail addresses and dates of birth
  removed; surnames in case citations and links to the original documents
  removed; a document still holding a structured identifier rejected by an
  automatic check; generated examples about a single case, or still holding
  a placeholder, discarded; the data only on the project's storage, moved
  only over SSH, never in a repository or a third-party service, and deleted
  at the end of the project; decisions of 2025–2026 used for evaluation
  only, never for training.

## 8. Issues found and fixed

| when | issue | fix |
|---|---|---|
| 14-10 | Engine build could not find CUDA's static libraries in the site's toolkit | build looks in the toolkit `CUDA_PATH` names |
| 14-10 | Link error: site GCC does not make position-independent code | `-no-pie` for the engine binary |
| 14-10 | Benchmark runner counted models as installed from the catalogue listing | reads only the installed-models table |
| 14-10 | Load times compared unlike things (llama-server's load not counted) | load test timed from process start (`sbatch_load.slurm`) |
| 15-10 | Engine read models into memory on GPFS, 5× slower than mapping | GPFS models stay mapped (`ca0d19d`) |
| 15-10 | Forge venv: the module's older packages shadowed the venv's in jobs | venv first on the path in every job, imports checked before using a GPU |
| 15-10 | Teacher alone on one GPU received its inputs on the student's GPU | inputs moved to the teacher's device (`ce822dc`) |
| 15-10 | Short documents left the GPUs idle (~340 tokens/s) | sequence packing (`ebc56c4`): the same runs in a sixth of the time |
| 16-10 | Qwen3.5's linear attention ran on Transformers' reference PyTorch path, 4× slower than Qwen3 | flash-linear-attention 0.5.2 in the venv |
| 16-10 | flash-linear-attention 0.5.2 refuses the module's Triton 3.5.1 on Hopper (wrong gradients up to 3.7.0) | Triton 3.8.0 in a directory of its own for the Qwen3.5 jobs (`9f04bd6`) |
| 17-10 | A link killed while saving left a truncated checkpoint; every later link failed on it | atomic save, truncated state skipped on resume (`18f0611`) |
| 17-10 | Loading the teacher took 50–70 minutes of a two-hour link | teacher copied once per node into memory (`9d093b7`) |
| 18-10 | 105 of the exam's 153 articles had instruction pairs about them | overlap traced (`d746b11`); instruction tuning rerun on the 8,972 pairs without it: scores within a few questions |
| 19-10 | Judges stopped at their one-hour limit, the grader loading for 3,495 s from `$PROJECT` | grader copied into node memory, two-hour limit (`3746ea8`): 18 minutes |
| 19-10 | Mistral Small 4's FP8 weights need kernels from the Hub, which compute nodes cannot reach | — |
| 20-10 | Dequantizing on loading left the fused experts in FP8 | converted once to BF16 on a login node (`dequantize_fp8.py`, `1059ee8`, `2a7c5fc`) |
| 20-10 | The Hub client refused a snapshot without the consolidated files | the snapshot directory found in the cache (`a08780b`) |
| 20-10 | GPU 0, also holding the retrieval models, out of memory at 48 questions a batch | 24 a batch, expandable CUDA segments (`6691261`) |
| 22-10 | The chain's submission refused distillation checkpoints given as "base+adapter", which the job loads; the second node idle overnight | the check follows the job (`d51cee9`) |
| 22-10 | llama.cpp's converter stopped on Ministral: it imports `sentencepiece` before looking for a tokenizer.model | `sentencepiece` 0.2.2 in the venv (`03821b8`) |
| 20-10 | sbatch failed once with "Connection reset by peer" and the script reported the job submitted | `sites.sh` tries again and says when nothing was submitted (`7eca038`) |

## 9. Resource use

| job | what | node time |
|---|---|---|
| 2326280 | engine comparison, first try (models missing) | 2 min 27 s |
| 2326571 | engine comparison, 22 points + conversations | 17 min 23 s |
| 2326997 | model-load test, six loads | 10 min 9 s |
| 2326998 | GPU probe for Forge | 1 min 15 s |
| 2327213 | model-load test, four servers at once | 2 min 0 s |
| 2327214, 2327215 | engine comparison, 40 points | 15 min 54 s |
| 2327297 | Forge probe, stopped at the first import | 1 min 22 s |
| 2334585 | Forge probe: distillation step, generation, energy | ~5 min 42 s |
| 2337122, 2337123 | distillation, stopped at the first forward | 13 min 16 s |
| **completed** | | **~69.5 min of node time ≈ 4.6 GPU-hours** |
| 2337859, 2337861 | distillation chain on legislation, links 1–2 | 3 h 43 min |
| 2339281 | synthetic instruction data, EULLM Engine | 10 min 2 s |
| 2338844 | distillation chain, link 3 | 44 min 52 s |
| 2339283 | distillation on legislation, packed | 47 min 12 s |
| 2340154 | instruction tuning, four runs, evaluation | 1 h 27 min 30 s |
| 2340155 | 4,951 more instruction pairs | 10 min 52 s |
| 2340254 | Qwen3.5 probe | 5 min 14 s |

From 16-10-2026 the jobs are too many to list one by one; `budget.sh` splits
Slurm's accounting by day (GPU-hours; a node pays 4 an hour):

| day | 14-10 | 15-10 | 16-10 | 17-10 | 18-10 | 19-10 |
|---|---:|---:|---:|---:|---:|---:|
| GPU-hours | 3.4 | 29.9 | 30.6 | 101.6 | 117.5 | 34.6 |

207.4 in all by the morning of 18-10-2026: distillation 162.2 (120.2 of it
norms-v2), instruction tuning 30.5, the judge 8.4, engine and probes the
rest. 317.4 by 20-10-2026 in JSC's count (`jutil user cpuquota`); 19-10 was
low because JUPITER was down most of the day.

## 10. Next

1. Whether distillation on the law helps under the open-book recipe: yes
   for the larger students (Qwen3-8B +9 without the note, Qwen3.5-9B +7 and
   +8 halfway), hardly for the 4B ones (§5.8). The Qwen3.5 pair at the end
   of its epoch is queued behind the distillation.
2. Reinforcement learning (GRPO), Leonardo's r2l recipe, on the distilled
   Qwen3.5-9B with the false premises (§5.11; deliverables 4, 6): ported on
   25-10, to run once Leonardo's prompts are copied here.
3. One complete vertical unattended, timed: the best Qwen3.5-4B, merged, to
   GGUF Q4_K_M, served by EULLM Engine on GH200 and examined through it
   (deliverables 1, 8).
4. The Qwen3.5 distillation on a sample of norms-v2, for deliverable 7's
   epoch figures; on this exam it is not expected to move the score.
5. The rest of Normattiva (the full collections, `prepare_legislation.py
   --all-acts`) for more open-book pairs; ruling summaries and court
   decisions once the data-protection addendum is signed (§7).
