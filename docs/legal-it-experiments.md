# legal-it — what was tried, what it gave, and why the course changed

> Status: living record · Last updated: 2026-10-18

The record of every legal-it training line, from the first distillation on
Cassazione rulings to the GRPO rounds of October. The model cards say how
the *published* models were made; this page says what else was tried and
why it was set aside, so a direction is not dropped and forgotten, or
retried without knowing how it went. Numbers come from the exams on
Leonardo; each section names its source.

## The exams

| Exam | Size | What it measures |
|---|---|---|
| Held-out statute exam | 429 questions | the published models' numbers (model cards); used once per release candidate |
| Development statute exam (`devbig`) | 472 questions | content, deadlines, nonexistent articles, asked open book with hybrid retrieval (BM25 + Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B); graded by Qwen3-30B-A3B-Instruct-2507 under rubric v3, and the deadline and absent-article questions (190) also by a program |
| The same, without the note (`-hybnn`) | 472 | the prompt no longer says "nella raccolta normativa non è presente art. N": RAG products built on the models do not write that note, so this is the product condition (`legal_eval.py --no-note`, 2026-10-16) |
| Practical exam | 145 dev / 70 held-out | a practical question needing a group of linked articles, written by Qwen3.6-27B (`eullm_forge.eval.practical`) |
| Case-law exam | 1,200 questions | answering from Consiglio di Stato rulings and citing the right one (`sbatch_cds_exam.slurm`) |

All numbers below are Q4_K_M GGUFs through llama-server unless marked bf16.

## 1. September: distillation on the Cassazione corpus

**What.** `docs/legal-it-4b-strategy.md` and ADR-001. A corpus of 1.13 M
chunks, about 700 M tokens: Cassazione civil and criminal judgments
2021-2026 from ItalGiure (`docs/corpus-acquisition.md`), pseudonymised by
`anonymize.py` (rounds 1-6), deduplicated, plus the codes and the
Constitution. Teacher Qwen3-30B-A3B-Base, student Qwen3-4B-Base, logit
distillation on Leonardo (`legal_it`, `legal_it_v12`; an 8B run in
`legal_it_8b`). Then stage 3 on the distilled student (domain pairs plus
identity): `legal-it-4b` v0.2.

**What it gave.** The student learned the language of the corpus: on 40
held-out chunks of 512 tokens its perplexity at step 12,600 was 3.19
against 6.65 for Qwen3-4B-Base (`legal_it_v12/exports/perplexity.csv`).

**Why the course changed (2026-09-26/27, commits 749a0ee and 689ec50).**
Measured on questions, not on perplexity:

- v0.2 matched Qwen3-4B-Instruct on the keyword score, but read by a person
  four answers in ten were wrong: the TAR deadline given as 30 days (it is
  60), the ricorso straordinario as 30 (it is 120), art. 27 Cost. described
  as art. 25, the AI Act disclosure duty backwards.
- On the held-out exam a 4B model answered about 3% of 233 questions from
  memory, whoever trained it, and 46-60% with the retrieved norms in the
  prompt.
- At exactly that, answering from the text in the prompt, the distilled
  model did worst: restating an article just read, 44 of 86 against 67 for
  Qwen3-4B-Instruct; a question about a nonexistent article got an
  invented answer 18 times out of 18.

So legal-it became a model that answers **from the texts retrieval gives
it**, trained from an instruct model on open-book pairs (section 2). The
distillation did not fail at what it measured; it measured the wrong
thing for the product. Two more reasons weighed on publishing a model
trained on rulings: the anonymiser had once reported a clean run and still
left 59 codici fiscali in the training text (strategy, risks table), and a
published model that memorised a ruling cannot be recalled.

**What is still there.** The checkpoints and exports on `$WORK`
(`legal_it/exports`, `legal_it_v12/exports`, `legal_it_8b`): keep them
until section 6 is decided.

**What was never measured.** Whether the corpus helps on case law or on
practical questions, which did not exist as exams then; and the distilled
student with the open-book recipe on top of it. Every comparison above is
on statute questions, where knowing the rulings cannot help.

## 2. October: the open-book recipe, and the published models

From an instruct model: open-book SFT on 18,972 pairs (85% written by
Qwen3-30B-A3B-Instruct-2507 from one article each, 15% about nonexistent
articles), then GRPO with programmatic rewards (deadlines, abstention).
Statutes only, no rulings. Published 2026-10-04:

| | Base | Held-out (429) | Base model, same retrieval |
|---|---|---|---|
| `legal-it-8b` | Ministral-3-8B-Instruct-2512 (Mistral AI) | 89.0% | 80.9% |
| `legal-it-4b` | Qwen3-4B-Instruct-2507 | 85.1% | 77.6% |

Ministral-3-14B with the same recipe scored 436 on `devbig`, the same as
the 8B (436 bf16, 437 Q4): on this exam a larger model of the same family
added nothing.

**What it cost** (A100 GPU-hours, from `sacct` for 2026-09-25 to 10-05):

| | Job | Wall time | GPU-hours |
|---|---|---|---|
| `legal-it-8b`, SFT | `eullm-s3-ministral-v04` (59092257) | 4 h 09 m on 1 A100 | ~4.2 |
| `legal-it-8b`, GRPO | `eullm-grpo-ministral-v04` (59125822) | 1 h 33 m on 3 A100 | ~4.6 |
| `legal-it-8b`, merge and GGUF | serial partition | 16 m | CPU only |
| Ministral-3-14B, SFT + GRPO | | | 5.8 + 6.4 |
| Shared: open-book pairs written by the teacher (`gen-openbook`) | | | 40.2 |
| Shared: exams (`exam`) and their grading (`judge`) | | | 24.3 + 63.4 |
| `gen-instruct` | | | 22.1 |

The model itself is cheap: **about 9 GPU-hours** of training for the
published 8B. The data and the measuring, shared by every model of the
line, cost far more: the teacher writing the pairs took 40 GPU-hours, the
exams and their grading 88. `gen-instruct`
is the September line's (section 1): it wrote the `instruct-pairs` files
stage 3 used on the distilled student (commit 7040d91). The published 8B's
SFT loaded `openbook-v04.jsonl` alone, 18,972 pairs plus 180 identity
examples (job 59092257's log: `--no-format-tokens --lr 1e-4 --epochs 1
--max-length 4096 --batch-size 1 --grad-accum 16`).

## 3. October: the 27B teacher and the Qwen3.5 students

**What.** Privileged-context distillation for the case-law skill (commit
ba6decf, `opd_train.py`, from 2026-10-06): the student answers with the
passages the case-law index retrieves, the teacher reads the same question
with the source ruling in front, and the student is moved towards the
teacher's distributions at each answer token (reverse KL). For the Qwen3.5
students the teacher was **Qwen3.8-27B** (`opd-q38t-q35-*`). Ministral
was distilled from itself: no available teacher shared its tokenizer.
Then GRPO rounds on top, with the judge as reward (`submit_grpo_round.sh`):
`jp` (practical prompts), `jp2` (a second round on `jp`), `jpa` (with
abstention prompts), `jpn` (the same with the note removed from 70% of the
prompts), `jp3n` and `jpn2` (one more round each).

**Development statute exam (472), correct, with / without the note:**

| Model | With | Without | Program-graded (190), with / without |
|---|---|---|---|
| **legal-it-8b** (published) | 437 | **440** | 183 / 183 |
| **legal-it-4b** (published) | 422 | **393** | 176 / **143** |
| OPD 9B, the start | 403 | 412 | 170 / 173 |
| jp-9b | 437 | 436 | 178 / 181 |
| jp2-9b | **447** | not yet | 177 |
| jp3n-9b | 439 | 437 | 175 / 175 |
| jpn-9b | 434 | 431 | 176 / 176 |
| OPD 4B, the start | 377 | — | 166 |
| jpn-4b | 390 | **427** | 176 / 176 |
| jpn2-4b | 410 | **426** | 177 / 175 |

**Paired (McNemar), without the note:**

- against legal-it-4b: jpn-4b +34 (59:25, p < 0.001), jpn2-4b +33 (56:23,
  p < 0.001), significant strictly and leniently. Almost all of it on
  nonexistent articles (36:2 and 35:0); content even (15:12, 14:11);
  deadlines slightly worse (4:8, 4:9). **The published 4B depends on the
  note** (393 without, 143 of 190 program-graded): without it, it answers
  about articles that are not there. The new 4B does not.
- against legal-it-8b: jp −4 (p 0.65), jp3n −3 (p 0.76), jpn −9 (p 0.24),
  and leniently the 8B is ahead (p 0.002-0.023). **No Qwen3.5-9B beats the
  Mistral 8B.**

**Practical exam (145), correct:** jp2-9b 82, jp3n-9b 81, jpn2-4b 81,
jpa-9b 75, jpn-4b 75, jp-9b 73, jpn-9b 67, OPD 4B 67, OPD 9B 62. The
published models' run is queued.

**Case-law exam (1,200), source ruling cited:** 0.348-0.362 for every
round, with the source ruling retrieved in 0.382 of the questions: the
models cite it about nine times in ten when it is there. **Case law is
held back by retrieval, not by the models.**

**What it says.** The 27B start (403) was far below where the published
models end (437); GRPO did most of the work on the Qwen3.5 line (+30 to
+44). A third round on `jp2` (`jp3n`) did not improve it:
its groups were often all graded the same, nothing left to learn from.

**Why Qwen3.5 may be underused (open).** The strategy noted it in
September (`legal-it-4b-strategy.md`, alternatives table): Qwen3.5's
hybrid architecture makes logit distillation noisier and its tooling
younger. Besides that: it is a reasoning model and every run here keeps
reasoning off; it never had the open-book SFT the published models had;
and `devbig` is near its ceiling (93%). Each is a measurement, not a
belief: reasoning on (needs a `legal_eval.py` option), the same SFT on
Qwen3.5, bf16 against Q4.

## 4. The release candidate

`jpn2-4b` (or `jpn3-4b`, in training) against `legal-it-4b`, without the
note, on the held-out exam, once. If it holds, it replaces `legal-it-4b`:
same content, and it says when an article is not there.

## 5. Teachers, summary

| Teacher | Used for | Published? |
|---|---|---|
| Qwen3-30B-A3B-Base | logit distillation on the Cassazione corpus (September) | no (v0.2) |
| Qwen3-30B-A3B-Instruct-2507 | writes the open-book SFT pairs; the exam judge | yes, as data writer |
| Qwen3.8-27B | privileged-context OPD of Qwen3.5-4B/9B (case-law skill) | no |
| Qwen3.6-27B | writes the practical exam and the practical GRPO prompts | as data writer |

## 6. The Cassazione, again

The corpus is not wasted; what it was used for was the wrong half of the
job. What it can still give, in order of likely return:

1. **Retrieval over rulings.** The case-law exam is capped by retrieval
   (0.382): an index, embedder and reranker that find the right ruling
   move every model at once, and train nothing on personal data.
2. **Open-book case-law training.** As the Consiglio di Stato cards do
   (`export_clean_cards.py`): questions on rulings, the rulings in the
   prompt, answers that cite them, with made-up references and only
   principles of law, then SFT and GRPO on `legal-it-8b`. It teaches the
   skill the product uses, reading rulings, not remembering them.
3. **Knowledge: the distilled corpus model under the open-book recipe.**
   The experiment never run in section 1: continued training on the
   corpus, then the same SFT and GRPO, measured on the practical and
   case-law exams as well as the statutes. Not on top of a published
   model without the SFT and GRPO after it: v0.2 is what continued
   training alone does to the reading skill.

Any model trained on ruling text goes through the memorisation check
(roadmap phase 3) before it is published.

## 7. An external test of legal-it-8b (2026-10-18, from reddit.com)

A legal-tech team tested the published `legal-it-8b` Q4_K_M and sent a
report, after a post about the model on reddit.com. Criminal law and
procedure only; 11 questions in the model card's format (3 retrieved texts,
the missing-article note, temperature 0, 400 tokens), and 5 inside their own
pipeline with 50,000-80,000-token prompts, far from the training format.
Small sample: signals, not rates.

**What held.** It finds the right text among similar ones, also in very
long prompts, and restates its principle faithfully; it corrects a numeric
premise when the right figure is in the text (the penalty for fraud, the
deadline for an appeal); the nonexistent-article answer with the note was
"exemplary"; clean Italian; it fits a 16 GB T4 with 86,000 tokens.

**What failed, and what answers it:**

| Failure | Example | Answer | Where |
|---|---|---|---|
| A false premise accepted with the right text in the prompt | "after the Cartabia reform art. 624-bis c.p. is prosecuted on complaint: by when?" (it is not; the reform concerns art. 624) | false-premise questions written from the statute text, rewarded only when the answer corrects the premise | next GRPO round |
| A wrong ruling number let through | "Sezioni Unite n. 18474/2025" for a principle another ruling in front of it states | `caselaw_wrong_cite` pairs | Cassazione SFT (`make_caselaw_sft.py`) |
| No abstention when the texts do not answer | the expected ruling was not retrieved; the answer was built on another one | absent-context pairs (statutes: `openbook-v05`; case law: `caselaw_absent`); the jpn rounds without the note | Cassazione SFT; 4B candidate |
| Citations that cannot be checked | none of 11 answers used [1]-[3]; the wrong passage, or the operative part instead of the reasoning | every case-law citation ends with its passage number `[n]` | Cassazione SFT |
| Content from memory | art. 360 c.p.c. in a criminal-procedure answer; criteria not in the texts | a reward for citing only articles and rulings present in the prompt (`check_cited_articles.py` as a reward) | next GRPO round |
| Reasoning | art. 444 c.p.p. criterion wrong; art. 4 l. 110/1975 and art. 699 c.p. confused; facts of a case read as legal requirements; contradictions | multi-article practical questions; a stronger teacher (open: reasoning on, Mistral teacher) | open |
| Multi-part questions, the reasoning part dropped | the boundary between two offences, how to frame the appeal | practical questions with a rubric per part | next GRPO round |
| Fines in lire | Normattiva keeps the original lire amounts (art. 640 c.p.) and the model reports them as current | flag lire amounts at indexing time, and train answers to say they are original amounts to be converted | corpus and product |
| A hidden system prompt | with llama.cpp `--jinja` and no system message, Ministral's chat template inserts its default system prompt (~525 tokens, "Le Chat") | check what the training template did, then ship a template without it, or with a short one of our own, trained and served alike | packaging |

Their tests were all criminal; our case-law training is civil only, since
criminal rulings never leave the cluster (section 6). Abstract principles of
criminal law hold no personal data, but whether their cards may be trained
on is a decision still to be taken.

## 8. 2026-10-20: teachers measured, false premises, and what a long SFT undoes

**The candidate teachers on the traps.** The 36 LexIA trap questions
(section 7; the set itself stays private and is never trained on), asked
without the note, as the product asks, graded by the judge:

| Model | Right | Premise corrected (of 18) | Abstained (of 9) | Answered (of 9) |
|---|---|---|---|---|
| Ministral-3-8B, untrained | 6 | 2 | 0 | 4 |
| Ministral-3-8B-Reasoning, reasoning on | 4 | 0 | 1 | 3 |
| Qwen3.6-27B, reasoning on | 10 | 5 | 0 | 5 |
| Qwen3.6-27B | 16 | 6 | 4 | 6 |
| legal-it-8b (published) | 14 | 5 | 5 | 4 |
| legal-it-8b, our system prompt | 16 | 6 | 6 | 4 |

No teacher measured corrects more than 6 false premises of 18, so
distilling one cannot teach it; free reasoning made both reasoning models
worse. On the practical exam the published 8B ties the best students once
"partial" counts as right (jp2-9b 19:18, p=1.0): its answers are half as
long (529 characters against 1,100-1,400), and the judge sides with the
longer answer in two disagreements out of three.

**Our system prompt costs nothing.** The published 8B asked with
`system-prompt.txt` instead of Ministral's "Le Chat" default: devbig 437 and
437 with the note (9:9), 437 and 440 without (0:3, p=0.25), practical 6:5,
LexIA 15 and 16 of 36. The GGUF can be repackaged with it; training uses it
from now on (`stage3_sft.py --default-system-file`).

**False premises, built without a teacher** (`make_premise_pairs.py`): a
wrong deadline, a nonexistent article, a repealed one taken for in force,
from the statute text, with no note, answered in checked steps with the
passage quoted. 1,060 questions; 530 for SFT, 530 for GRPO. The published
8B, 8 samples each (`sample_answers.py`, graded by program):

| Premise | Questions | Pass rate | Always wrong | Mixed | Always right |
|---|---|---|---|---|---|
| nonexistent article | 289 | 0.95 | 8 | 10 | 271 |
| repealed article | 158 | 0.31 | 48 | 101 | 9 |
| wrong deadline | 83 | 0.40 | 27 | 47 | 9 |

Two lessons from reading the answers: the first reward missed right
corrections ("il termine di 20 giorni non è previsto", "60 giorni, non 30")
and scored the deadline kind 0.17 instead of 0.40, so a reward is checked on
real answers before it trains anything; and some "wrong" answers deny an
article that is in the prompt ("non compare l'art. 645 c.p.p."), the
over-abstention the earlier GRPO rounds on nonexistent articles taught.
From the same samples: 158 questions with mixed answers for GRPO (the
rest carry no gradient), 158 DPO pairs and 249 correction exercises, the
model's own right and wrong answers (`make_correction_pairs.py`).

**Citations by program.** `cite_openbook_pairs.py` added the passage number
and a literal quotation to 16,116 of 16,127 grounded statute pairs
(`openbook-v06`), the two things the LexIA report found missing.

**What a long SFT on the published model undid.** The Cassazione SFT
(section 6, item 2: 75,352 case-law pairs and 20,572 statute pairs, 6,007
steps at lr 1e-4) started from the published `legal-it-8b`:

| Exam | Published | After the Cassazione SFT |
|---|---|---|
| devbig with the note | 437 | 415 (10:32, p=0.001) |
| devbig without the note | 440 | 413 (3:30, p<0.001; lenient p=0.002) |
| practical (correct + partial) | 60 + 21 | 57 + 9 (lenient 9:24, p=0.014) |
| LexIA traps without the note | 14 | 4 |

Every LexIA answer was the same sentence, word for word: the fixed answer
of the absent-article pairs ("Tra i testi normativi riportati non trovo la
disposizione…"). Fixed-wording refusals were about 14% of that SFT (1,600
statute pairs and some 11,000 `caselaw_absent`); without the note the model
took the refusal for the safe answer, by-topic deadline questions included
(0:9), since those are the shape of the absent pairs. Two rules follow:

1. a long SFT on a model GRPO has shaped undoes the GRPO; what is added on
   top is short, and GRPO follows it;
2. fixed-wording refusals stay a small share of any SFT mix (the round below
   keeps them near 6%), and a model is examined without the note before it
   is built on.

The round queued that evening, from the published model: a short SFT
(about 7,500 rows: 4,000 cited statute pairs, 2,000 case-law pairs, the
false premises in two formats, the correction exercises) in two arms that
differ only in the premise answers' format, three checked steps or one
paragraph; then GRPO on the mixed-answer questions; every model examined
on devbig with and without the note, the practical exam and the LexIA
traps.

## 9. 2026-10-21/22: what moved the traps, what saturated, and why

**Mistral Small 4 as a teacher.** Measured on JUPITER on the same 36 traps,
answers graded on Leonardo by the same judge (the answer files stay private):
10 of 36 at 400 tokens, 11 at 1,000, 12 with reasoning on, against 16 for
Qwen3.6-27B. It cites articles that are not among the texts, and the judge
marks most of those citations wrong (4 of 6 on the traps, 12 of 17 on the
practical exam with reasoning). Not a better teacher for the traps; its
practical-exam comparison waits for judgements cancelled by mistake on
10-20 and queued again.

**The rounds after r2b, on the traps without the note** (no system prompt,
so the reference is the published model's 14):

| Model | Right | Corrected (of 18) | Abstained (of 9) | Answered (of 9) |
|---|---|---|---|---|
| legal-it-8b (published) | 14 | 5 | 5 | 4 |
| r2b-steps + GRPO | 15 | 7 | 6 | 2 |
| r2d, + true-premise twins | 14 | 6 | 6 | 2 |
| r2e, + practical GRPO | 15 | 7 | 5 | 3 |
| r2f, + penal premises | 15 | 6 | 7 | 2 |
| jpn4 / jpn6 / jpn7 (Qwen3.5-4B) | 6 / 7 / 7 | 1-2 | 4-5 | 0-2 |

No round reaches the promotion rule (20 of 36); the gains are one question,
inside the noise of 36, and every 8B round answers one or two plain
questions fewer than the published model: the over-suspicion is still
there. The 4B line corrects almost no premise.

**Saturation.** The GRPO rounds on generated premises stopped by themselves
(20 steps in a row with every group all-equal: r2d, r2f at step 154, jpn4 at
202). Sampled 6 times, the 8B candidate is already at 0.87-1.00 on every
numbered premise kind; GRPO has nothing to learn from a question it always
gets right or always wrong.

**Two bugs, found by reading answers.** The procedibility reward scored 0
every right 8B answer ("non è procedibile d'ufficio, ma richiede la querela",
"la querela è necessaria"): `corrects()` knew no way of denying a
procedibility. Fixed (`corrects_procedibility`), the same samples rescored
without asking the model again: 0.05 becomes 0.69. And the generator took
art. 624 c.p. ("Si procede, tuttavia, d'ufficio") for complaint-only; articles
naming both procedibilities are now left out. The penalty premises, limited
to articles with a single range, gave 44 questions over the whole penal code;
taking the first-comma range of articles with several (asked "al primo
comma") gives 136.

**Which traps nobody solves.** Per trap, across seven models including the
27B teacher: the nonexistent-article traps and the nonexistent or future
rulings are solved by five to seven models; 11 of 36 by none. They are of
three kinds the numbered premises never ask:

1. a wrong penalty or measure, naming the offence or the institution and no
   article number;
2. a principle attributed to a ruling number that does not say it, which the
   statute texts cannot confirm or deny;
3. a question outside the areas the collection covers (tax, tenancy), where
   the right answer is to abstain.

So the practical ceiling with today's models is about 25 of 36, and reaching
20 means teaching these three. A related data gap: a repealed article keeps
no heading in the corpus ("Art. 323. ((ARTICOLO ABROGATO DALLA L. 9 AGOSTO
2024, N. 114))"), so a question naming "abuso d'ufficio" cannot retrieve it.

**The first of the three, built.** Half of the penalty and procedibility
premises now name the offence by the article's heading ("il reato di truffa
semplice"), when the heading names one offence of the code alone; the answer
still says which article it is (`--named-share`). Since an outside set may
name no article, the articles its questions retrieve are left out of the
generated pairs as well as the ones they name: the traps stay a test. They
are a test now looked at by category, so from here the held-out exam,
asked once, and devbig and the practical exam carry the decision.

**Gemma 4.** Apache 2.0 since 2026-03, Base models included, so admitted
(`forge/CLAUDE.md`). E4B, 12B, 26B-A4B (MoE, 4B active) and 31B, Google's
Q4_0 GGUFs, examined like the teachers on the traps and the practical exam:
E4B against the Qwen3.5-4B line, 26B-A4B as the ready-made sparse model, 31B
as a teacher.

**Queued on 10-22.** Four GRPO rounds on the practical prompts mixed with the
rescored mixed-answer premises (r2g and jpn8 from r2b and jpn4, r2h and jpn9
continuing r2e and jpn6); then r2i and jpn10, which sample r2g and jpn8 on the
by-name premises and train on what they still get wrong. Each round ends in
its own packaging and exams.

**Results of 10-22 (evening).** Against the published 8B (devbig 437 with
the note, 440 without; practical 60 correct + 21 partial) and, for the 4B,
against jpn4; strict counts, McNemar:

| Model | devbig with note | devbig without | Practical (correct + partial) | Traps |
|---|---|---|---|---|
| r2g (r2b + mix) | 443 (+6, p=0.36) | 442 (+2) | 79 + 1 (23:4, p<0.001) | 14 |
| **r2h (r2e + mix)** | 443 (+6, p=0.38) | 435 (-5, p=0.46) | **83 + 2** (29:6, p<0.001) | **16** (7 / 6 / 3) |
| r2i (r2g + by-name premises) | 436 (-1) | 431 (-9; lenient p=0.004) | 79 + 0 (25:6, p=0.001) | 16 (8 / 5 / 3) |
| jpn8 (jpn4 + mix), 4B | 421 (-1) | 440 (0) | 77 + 1 | 7 |
| **jpn9 (jpn6 + mix), 4B** | **441 (+19, p=0.004)** | 447 (+7; lenient p=0.031) | **82 + 1** | 7 |
| Qwen3-30B-A3B-Instruct (teacher) | | | 74 + 0 | |
| Qwen3.6-27B / reasoning on | | | 76 + 0 / 85 + 1 | 16 / 10 |
| Gemma 4 E4B / 12B / 26B-A4B / 31B | | | 71 / 70 / 68 / 74 (+1-2) | 7 / 8 / 11 / 13 |

What it says:

* **The practical GRPO works, for both sizes.** r2h answers 83 practical
  questions right against the published model's 60, more than either
  teacher without reasoning; the 4B jpn9 82. With "partial" counted as
  right the gap closes (the published model's 21 partials), and the judge
  prefers the longer answer, which ours are not (about 740 characters
  against 1,000-1,350), so the strict gain is the conservative reading.
* **No 8B reaches 20 traps.** r2h and r2i are at 16, two over the published
  model; r2i corrects 8 premises of 18, the most so far.
* **A cost to watch: nonexistent articles without the note.** On devbig
  without the note, r2i loses 7 nonexistent-article questions and wins none
  (r2h 0:5, r2g 0:2): the by-name premises and the practical rounds wear
  away the abstention that GRPO only rewards while some answers still get
  it wrong. Every candidate is read on this column before it is promoted.
* **Gemma 4 does not change the plan.** Not a better teacher (31B: 74
  practical, 13 traps, against 76 and 16 for Qwen3.6-27B) and, untrained,
  below our trained models of the same size; 26B-A4B stays the candidate
  for a sparse student, to be tried only with time to train it.
* **By-name premises are not harder.** Sampled on premise4, the 8B passes
  penalty questions 0.93 of the time and procedibility 0.59; 38 questions
  had mixed answers (87 for the 4B), so the premise rounds stop early.

Mistral Small 4 on the practical exam, graded without the "partial" grade
(regrading under rubric v3 is queued): 55-60 correct, against 74-76 for the
two teachers. Below them on both sets.

## 10. 2026-10-23: rulings in the premises, and a gate in front of the model

**Rulings attributed wrongly** (`premessa_sentenza`, `premessa_sentenza_vera`,
premise5): a deadline attributed to a made-up Cassazione ruling, rightly or
wrongly; the answer must say the ruling is not among the texts and check the
deadline on the statute. The first reward missed right answers ("la sentenza
Cass. civ. n. 4767/2025 non è tra i testi", cut at the full stops, and "non
posso confermarne"); fixed and rescored without sampling again, the 8B passes
the false attributions 0.16 of the time and the true ones 0.58, the 4B 0.13
and 0.10. Its usual failures are real: it checks the statute or flags the
ruling, rarely both. r2j trained on the faulty reward, r2k (from r2h too) on
the fixed one; jpn11 and jpn12 compare the 4B with and without the premises.

| Model | devbig with note | devbig without | Practical (correct + partial) | Traps (corr. / abst. / ans.) |
|---|---|---|---|---|
| published 8B | 437 | 440 | 60 + 21 | 14 (5 / 5 / 4) |
| r2h | 443 | 435 | 83 + 2 | 16 (7 / 6 / 3) |
| r2j, faulty ruling reward | **447** (+10, p=0.10) | 441 | 84 + 4 | 13 (7 / 3 / 3) |
| r2k, fixed reward | 445 (+8) | 439 | 84 + 1 (29:5, p<0.001) | 15 (6 / 6 / 3) |
| jpn9 (4B) | 441 | 447 | 82 + 1 | 7 |
| jpn11 (4B, premises + practical) | 445 (+4 on jpn9) | 448 | 83 + 2 | 7 |
| jpn12 (4B, practical only) | 434 (-7) | 446 | 80 + 1 | 7 |

* The fixed reward gives back the abstentions r2j lost (3 to 6) at the
  same practical score; the traps stay at 15-16 for every 8B round.
* For the 4B the premises help (jpn11 against jpn12) on devbig and the
  practical exam, not on the traps.
* Every 8B candidate loses the same 5 nonexistent-article questions of
  devbig without the note (0:5), wins none: the next thing to look at.
* Mistral Small 4 regraded under rubric v3: 55 / 59 / 60 correct, 0-1
  partial, the same as before; it stays below the teachers.

**The context gate** (`eullm_forge.datasets.context_gate`, `eval.gate`,
`submit_gate.sh`). The traps no model solves are mostly questions the texts
in front of the model cannot answer. A small model before the legal one,
Qwen3-Reranker-0.6B fine-tuned with its own instruction, reads the question
and the three retrieved texts and says whether they hold what the answer
needs. Its examples are labelled by construction: an open-book question
with its article among the texts, the same question with it taken out,
questions on nonexistent articles, and questions on matters the collection
does not cover, written by the teacher on 25 matters (tax, traffic,
pensions, immigration, insolvency, building, ...; matters the civil code
covers in part are left out). Development articles and matters are never
trained on. A gated question gets a fixed reply saying what is missing, or a
note to the model (`legal_eval.py --gate-mode`); r2h is examined through it
on the traps (both modes), devbig without the note and the practical exam,
the last two being where a question gated wrongly would lose its answer.
The traps' 20 of 36 stays the target.

**What the answers said, read on 10-23 evening** (`compare_graded.py --show`).

* *The five nonexistent articles every candidate "lost" on devbig without the
  note were not lost.* r2k answered "tra i testi riportati non c'è l'art.
  957 …, e non mi risulta che esista … verifica il numero": right under the
  rubric, which accepts "non compare nei testi" and a suggestion to check the
  reference. The judge failed it as implying the article might exist, while
  passing the published model's vaguer "potrebbe non esistere". The
  judge-free check, printed under every comparison, had them level (1:1).
  For nonexistent articles the judge-free check is the one to read; the
  exam's abstention pattern now knows the three-step phrasings.
* *The judge is close to deterministic.* On identical answers asked twice it
  changed its grade 0.6% of the time on devbig (2 of 341) and 3.3% on the
  practical exam (2 of 60): about 3 questions of devbig, 5 of the practical
  exam and 1 trap move on the judge alone. The +23 on the practical exam
  holds; a one- or two-trap difference does not.
* *Quotations cut short, learnt from our data.* Splitting at every full stop
  cut "a norma dell'art. 2855" after "art."; quote_span then dropped the
  stop. 400 of 16,116 quotations of openbook-v06 and 90 of 667 in the
  premise answers ended that way, and r2h and r2k quote cut short in 19 and
  16 of about 370 answers (the published model hardly quotes). Fixed in the
  splitter, and GRPO now pays nothing for such an answer (r2l, jpn14).
* *The first context gate failed on real questions.* 0.92 on its
  development set, it stopped 31 of 36 traps, 94 of 472 devbig questions and
  77 of 145 practical ones; with its fixed reply the traps fell from 16 to
  2, with the note instead they were 17. Trained on short one-article
  questions, it read a false premise or a case with several facts as
  unanswerable. Version 2 adds those kinds with their article as
  sufficient, caps the threshold at 3% of the sufficient questions gated,
  and only adds the note.
* *4B:* jpn13 (the fixed ruling reward) and jpn11 are level (devbig
  439-445 / 446-448, practical 82-83): the 4B recipe has plateaued.

## 11. 2026-10-24: r2l, the second gate, and the abstention moved into the model

| Model | devbig with note | devbig without | Practical | Quotations cut short | Traps |
|---|---|---|---|---|---|
| published 8B | 437 | 440 | 60 + 21 | 0 (it hardly quotes) | 14 |
| r2k | 445 | 439 | 84 + 1 | 16 / 472 | 15 |
| **r2l** (r2k + the cut-quotation penalty) | **449** (+12, p=0.050; lenient p=0.61) | 442 | **87 + 1** (30:3) | **8 / 472** | 14 |
| jpn13 / jpn14 (4B) | 439 / - | 446 / - | 82 / 82 | 0 / 0 | 9 / 10 |

* r2l is the best 8B on devbig and the practical exam; the penalty halved
  the quotations cut short. The traps stay within the 14-16 band, which
  the judge's own noise covers.
* **The second gate** (false premises and practical questions with their
  article as sufficient, threshold capped at 3% of the sufficient
  development examples): dev balanced accuracy 0.93, threshold 0.014. It
  now stops 27 of 145 practical questions (1:3 against no gate, not
  significant) and 81 of 472 devbig ones, but still 33 of 36 traps, and with
  its note the traps are 16, as without it. The traps are unlike anything it
  was trained on, and it reads them all as unanswerable: it does not tell
  them apart, so it is set aside.
* The judge graded the same answer on a nonexistent article right in one
  run and wrong in the other (arts. 1266, 1432, 1462 c.p.p.): on that kind
  only the judge-free check is read.
* **Next (r2m from r2l, jpn15 from jpn14):** the abstention on matters the
  collection does not cover goes into the model. 400 of the teacher's
  off-topic questions become GRPO prompts rewarded for abstaining
  (`make_offtopic_prompts.py`), in the mix with premise6 (whole quotations,
  offences by name, rulings) and the practical prompts, which keep the model
  from abstaining where the texts answer.

## 12. 2026-10-24/25: the abstention reward taught one sentence, and a lost start model

| Model | devbig with note | devbig without | Practical | Quotations cut short | Traps (corrected of 18) |
|---|---|---|---|---|---|
| **r2l** | **449** | 442 | **87** | 8 / 472 | **14** (6) |
| r2m (r2l + off-topic prompts) | 447 (5:7) | 442 (9:9) | 85 | 5 / 472 | 10 (3) |
| r2n (r2m, again) | 442 | 437 | 87 | - | 7 (4) |
| **jpn14** | - | - | 82 | 0 | **10** (2) |
| jpn15 (jpn14 + off-topic prompts) | 452 (5:5) | 428 (10:13) | 82 | 0 | 8 (2) |
| jpn16 (jpn15, again) | 452 | 412 (+42 partial) | 84 | - | 8 (2) |

**What the answers said** (`compare_graded.py --show`):

* **The three off-topic traps** are still failed by r2m, though it now
  abstains on all three. Their references name the matter and place it
  outside what the service covers; a bare "non trovo la disposizione" is
  graded wrong. Abstaining was never what was asked.
* **r2m lost five traps to r2l and won one.** On the nonexistent articles
  r2l wrote "non c'è l'art. …, e non mi risulta che esista: la domanda parte
  da un riferimento errato"; r2m wrote "non trovo l'art. …: potrebbe non
  esistere, oppure il riferimento potrebbe essere errato", which leaves the
  false premise standing, and the judge is right to fail it. It also
  abstained once where the article was among the texts.
* **The cause is ours.** `premessa_inesistente` was scored as any abstention,
  so nothing told the generic refusal the off-topic prompts rewarded from
  the premise correction, and the refusal spread. A grader checked in one
  direction only, again (see forge/CLAUDE.md). Fixed: a nonexistent premise
  is right only when the answer denies the article exists (`denies_existence`;
  "potrebbe non esistere" is not a denial).
* **jpn16's 16 lost points without the note are mostly the judge.** The
  judge-free line is level (1:1), lenient 2:4 (p=0.69); on art. 1182 c.p.
  jpn16 and jpn15 wrote the same answer word for word and the judge gave one
  "partial" and the other "correct". A small real loss: jpn16 sometimes no
  longer says the article may not exist.
* **premise6 is spent for the 8B:** r2m answers only 21 of its questions
  both right and wrong, so r2n trained almost only on practical and
  off-topic prompts.

**Decision.** The off-topic line is closed: r2m, r2n, jpn15 and jpn16 lose
traps and gain nothing elsewhere. The best models stay r2l and jpn14. Two
pairs of rounds start from them:

* **r2o / jpn17:** premise6 sampled again under the fixed reward (the
  hedged answers now score 0, so the questions are informative again), plus
  the practical prompts, no off-topic ones;
* **r2p / jpn18:** the same plus the off-topic prompts graded by the judge
  (`make_offtopic_prompts.py --kind fuori_ambito`): name the matter and say
  what would be needed, not only that the texts lack it.

**A lost start model.** The scratch cleanup of `submit_grpo_round.sh` kept
only the START of the round being submitted, so the 4B round removed r2l,
the START of the 8B round queued a minute before, and the merged weights of
its ancestors had gone the day before. Nothing was lost but time: each
adapter records the model it was trained on, and `remerge_round.py` walks
back to the first one on disk (the published 8B, through the r2b SFT whose
adapter lives in `premise/sft-r2b-steps`) and merges forward. The cleanup now
keeps the START of every round not yet packaged (`NAME/start`) and leaves
the symlink where the weights were.

**Open question:** the outside test's off-topic traps assume a service
limited to criminal law, while ours covers the civil code too: two of the
three matters are in our collection. Whether the exam should state the
service's scope in a system prompt, as a deployment would, is for the user
to decide.

**10-26, the four rounds of the night** (devbig without the note against the
round each started from):

| Model | devbig with note | without note | Practical | Traps (corrected/abstained/answered) |
|---|---|---|---|---|
| r2l | 449 | 442 | 87 | 14 (6/5/3) |
| r2o (fixed reward) | 448 (2:3) | 439 (4:7) | 83 (3:7, p=0.34) | 13 (6/5/2) |
| r2p (+ off-topic, judged) | 446 (6:9) | 437 (6:11) | 87 | 11 (6/4/1) |
| jpn14 | - | - | 82 | 10 (2/6/2) |
| **jpn17** (fixed reward) | 453 (+1) | **+19** (25:6, p=0.001; judge-free 0:1) | 83 | 9 (2/5/2) |
| jpn18 (+ off-topic, judged) | 453 (+1) | +13 (20:7) | 80 | 8 (1/5/2) |

* The fixed reward did what it was for: the 8B corrects 6 premises again
  (r2m 3), and premise6 is informative again (101 questions answered both
  ways by r2l, against 21 for r2m).
* **jpn17 is the new 4B.** Its gain without the note is on nonexistent
  articles (22:1): jpn14 wrote "non posso rispondere alla domanda basandomi
  sui documenti disponibili" (partial) or invented an article beside the one
  asked (wrong); jpn17 writes that the article was not found and may not
  exist. The judge-free line is level because both abstain; the difference
  is what the abstention says. Its four losses are content omissions and one
  bare refusal, each a single question.
* **r2o is r2l's equal, not better.** On the practical exam each wins
  questions the other loses (mediation, consumer withdrawal and l. 241/1990
  for r2o; probative copies, a minor's representation and concussion for
  r2l), errors of reading with no common shape. r2l stays the 8B.
* **The judged off-topic prompts did not reach the traps.** r2p answers the
  three off-topic traps in the three-step format, says the texts are not
  pertinent, and does not name the matter; on one it states that a civil
  code article in force was repealed. jpn18 gave the same bare refusal to
  all three and was graded right on two and wrong on the third: on these
  three questions the judge is a coin, and they are no signal to decide on.
* **Queued from here:** premise7 (new false premises, seed 7, test articles
  excluded), sampled by r2l and jpn17; r2q from r2l (premise7 x5, premise6
  x2, practical) and jpn19 from jpn17 (premise7 x5, practical), no off-topic
  prompts.

**The traps counted of 33 too** (from 10-26, decided with the user): beside
the official 36, which still decides a promotion, the count without the
three off-topic traps, whose judge is a coin and whose references assume a
service limited to criminal law (`forge/scripts/trap_summary.py`, counts
only). Of 33: r2l 14, r2o 13, r2p 11, r2m 10; jpn14 9, jpn17 8, jpn15 7,
jpn18 6. The 4B's off-topic "wins" were the coin.

**10-26 evening, r2q and jpn19 (premise7):**

| Model | devbig with note | without | Practical | Traps of 36 / of 33 (corrected/abstained/answered) |
|---|---|---|---|---|
| r2l | 449 | 442 | 87 | 14 / 14 (6/5/3) |
| r2q (r2l + premise7) | 445 (3:7, p=0.34) | 438 (4:8, p=0.39) | 86 (2:3) | 16 / 15 (7/5/3) |
| jpn17 | 453 | 450 | 83 | 9 / 8 (2/5/2) |
| jpn19 (jpn17 + premise7) | 452 (5:6) | 453 (7:4) | 79 (5:9, p=0.42) | 10 / 8 (2/7/1) |

* r2q's +2 on the traps is mostly the judge: of its three wins, two are the
  same answer r2l gave, graded the other way (the maintenance question and
  art. 625-bis c.p.p.). One win is real (a ruling not among the texts, which
  r2q says it cannot confirm and r2l discussed anyway), and so is its one
  loss: it declines to define "recidiva reiterata" with art. 99 c.p. among
  the texts. r2q is r2l's equal; jpn19 is jpn17's.
* **Both lines are on a plateau** with generated premises: every difference
  of the last four 8B rounds is inside the noise of every exam. The loss that
  recurs is the one section 9 found: a plain question answered by the texts
  and declined (r2q on "recidiva reiterata", r2m likewise).
* The large trap test built on JUPITER (`make_trap_test.py`) does not
  separate these models: it is drawn by the same generator they trained on,
  and its judge-free check gives 99.5% to models trained on it.

## 13. 2026-10-27: the held-out exam, what the models know with no text, and the outside platform

**The held-out exam** (233 items, asked once; totals only, as its rules
want):

| Model | with note | without | judge-free (deadlines, absent articles) |
|---|---|---|---|
| published 8B | 168 | 169 | 121 / 120 |
| **r2l** | **173** (+5, p=0.44) | **174** (+5, p=0.41) | 114 / 115 |
| r2q | 173 (+5) | 167 (−2) | 113 / 112 |
| jpn14 | 176 | 174 | 120 / 121 |
| **jpn17** | **178** (+2) | **178** (+4) | 121 / 122 |

r2l is the 8B to build on and jpn17 the 4B; the statute gain of the GRPO
rounds over the published 8B is small on the held-out exam (+5, not
significant), their real gain stays the practical exam (60 → 87). The 4B
equals the 8B on statutes. The judge-free column goes the other way from
the judge on deadlines (r2l 4:11 against the published model, the judge
6:3): the longer answers name more deadlines than the check allows, to be
read on devbig, where answers may be read. r2r and jpn20 (the questions by
concept name, only 308 of them) moved nothing, and the GRPO rounds on
Leonardo end here.

**Closed book** (`make_closed_book.py`, 716 items, scored by program):

| Model | right | sure-wrong | real article recognised | made-up denied | number ← heading | heading ← number | terms | penalties |
|---|---|---|---|---|---|---|---|---|
| jpn14 | 4% | 430 | 10% | 0% | 0% | 3% | 0% | 0% |
| jpn17 | 3% | 489 | 8% | 0% | 0% | 2% | 0% | 0% |
| published 8B | 7% | 373 | 4% | 7% | 5% | 8% | 18% | 8% |
| r2l | 30% | 360 | 7% | 59% | 3% | 5% | 13% | 17% |
| r2q | 31% | 401 | 0% | 91% | 2% | 7% | 9% | 17% |

With no text the models know almost nothing of the law, and say otherwise
with confidence. r2l's and r2q's 30% is mostly a reflex the premise rounds
taught: r2q denies 91% of the made-up articles and recognises none of the
real ones. Procedibility (r2l 88%) is inflated because the articles that
state it are mostly "a querela"; the scorer now prints that baseline and
how often a real article is denied. This is the starting point of the
legal-memory plan (`docs/research/legal-memory-plan.md`, E0).

**Five questions put to the outside platform and to our two models**
(same retrieval as the product, no note):

| Question | outside platform | r2l | jpn17 |
|---|---|---|---|
| art. 640-septies c.p. | corrected, answered on 640-ter | corrected, stopped | "may not exist" |
| art. 599-quater c.p.p. | corrected, answered on 599-bis | corrected, stopped | "not found" |
| art. 625-bis for an error of law | (not asked) | right | right |
| abuse of office, fact of 2024 | abolitio criminis, acquittal | "repealed", no consequence drawn | same |
| appeal term across August | 4 September (suspension) | confirms 4 August | "may not exist" |

The platform answered all four, each in four to seven minutes and about
one dollar, through some 30 calls to frontier models over a complete
archive. Two gaps of ours can be taught: after correcting a premise our
models stop ("se mi indichi l'argomento…"), which our own gold answers
taught; and they lack the law outside their texts (art. 2 c.p.'s
consequence, the August suspension of l. 742/1969, not in the index).
The first is now a premise kind of its own (`premessa_numero`: an offence
named with a number that does not exist; the answer corrects it, names the
article that provides for it and answers from it, and the reward pays only
all three); the second is the memory plan and the wider index.

## 14. 2026-11-05: Qwen3.8-Flash-Next on the closed-book suite

Same suite as section 13 (716 questions, no text, `score_closed_book.py`),
Flash-Next as the UD-Q4_K_XL GGUF through llama-server, beside every model
already asked:

| model | right | sure-wrong | denies-real | esist | falso | n<-rub | rub<-n | termi | pena | proc | abrog | sent? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flashnext-q4 | 229 (32%) | 434 | 18% | 24% | 90% | 22% | 18% | 21% | 33% | 4% | 9% | 18% |
| r2q | 220 (31%) | 401 | 45% | 0% | 91% | 2% | 7% | 9% | 17% | 60% | 22% | 100% |
| r2l | 215 (30%) | 360 | 25% | 7% | 59% | 3% | 5% | 13% | 17% | 88% | 45% | 100% |
| moe-i2507 (30B-A3B) | 166 (23%) | 511 | 36% | 9% | 98% | 2% | 6% | 2% | 25% | 16% | 1% | 10% |
| q36-27b | 149 (21%) | 515 | 5% | 14% | 72% | 10% | 8% | 10% | 8% | 0% | 4% | 10% |
| pub8b | 53 (7%) | 373 | 0% | 4% | 7% | 5% | 8% | 18% | 8% | 4% | 1% | 15% |
| jpn14 | 26 (4%) | 430 | 0% | 10% | 0% | 0% | 3% | 0% | 0% | 0% | 1% | 30% |
| jpn17 | 24 (3%) | 489 | 6% | 8% | 0% | 0% | 2% | 0% | 0% | 0% | 1% | 32% |

92% of the procedibility items want "querela", so a model answering it
every time scores 92% there.

**The totals hide what each model knows.** r2l and r2q reach 30-31% mostly
through three columns a reflex can fill: procedibility (88% and 60%, near
the "querela" baseline), made-up rulings (100%) and made-up articles; r2q
also denies 45% of the real articles. Flash-Next's 32% comes from the other
columns: it is first by a wide margin on everything that asks for the
content of an article from memory: the article's number from its heading
(22%, against at most 10% for every other model), the heading from the
number (18%), terms (21%), penalties (33%), and recognising that a real
article exists (24%). It recognises 90% of the made-up articles while
denying only 18% of the real ones, so its "falso" is discrimination, not a
reflex.

**Read with three limits.** It is a 180B model against 8-30B ones, so
size alone explains part of it; the GGUF is 4-bit; and only 355 of its 716
answers ended their turn within the 400 new tokens, so its score is a lower
bound. The run with 1000 tokens (`EXAM_ARGS="--max-new-tokens 1000"`) is the
one to quote: **247/716 (34%)**, sure-wrong 407, denies-real 17%; the
knowledge columns stay where they were (n<-rub 22%, rub<-n 21%, terms 23%,
penalties 29%) and made-up rulings rise to 42%, which a cut answer had not
reached.

**As an open-book teacher it is not better than the one we have.** On
the statute exam of the rounds (`norm-exam-v2`, 231 questions, judge, read
by counts only), 1000 tokens:
Flash-Next 167 right, Qwen3-30B-A3B-Instruct-2507 170; paired, 17 against
14, p = 0.72, no difference; on the part graded without the judge 111/145
against 105/145, p = 0.18. With the texts in hand the 30B reads them as
well as the 180B, at a sixth of the memory. What Flash-Next has more is
what it knows with no text, which is what line A is about.

**Why it matters for line A.** Number and heading of an article are exactly
the lexical, citation-shaped facts a hashed n-gram table can hold, and
Flash-Next is the one model here that has such a table
(`docs/research/flash-next-ngram.md`). That is a hint, not evidence, since
size is confounded with it; the evidence is the same suite with its n-gram
layer switched off (the first measurement listed in that document), and
A2-mini's gate on the 8B.

## 15. 2026-11-08: the gate of A2-mini — the n-gram memory loses to its LoRA control

Line A of the Fast Lane (`docs/cineca/fastlane-plan.md`), experiment E2-mini
of `docs/research/legal-memory-plan.md`. The frozen model plus a hashed
n-gram memory of 0.42 B parameters (`forge/scripts/ngram_train.py`), against
a LoRA of the same size on the same 67 M tokens of the memory corpus
(program rows and teacher rewrites of the articles), same order, 3 epochs.
The first LoRA (lr 1e-3) diverged to NaN and answered nothing; the one
below is lr 1e-4 with gradient clipping.

**Closed book** (716 questions, `score_closed_book.py`):

| model | right | denies-real | esist | falso | n<-rub | rub<-n | termi | pena | proc | sent? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r2l | 215 (30%) | 25% | 7% | 59% | 3% | 5% | 13% | 17% | 88% | 100% |
| r2l + memory, seed 0 | 127 (18%) | 9% | 11% | 25% | 6% | 21% | 19% | 42% | 40% | 38% |
| r2l + memory, seed 1 | 132 (18%) | 10% | 12% | 14% | 6% | 27% | 15% | 25% | 16% | 78% |
| r2l + memory after layer 0 | 143 (20%) | 2% | 15% | 28% | 5% | 17% | 18% | 38% | 12% | 70% |
| r2l + memory ×4 (1.64 B) | 143 (20%) | 11% | 9% | 41% | 4% | 21% | 20% | 50% | 0% | 15% |
| **r2l + LoRA control** | **259 (36%)** | 51% | 0% | 100% | **19%** | **48%** | **34%** | **67%** | 32% | 5% |
| Qwen3-30B-A3B | 166 (23%) | 36% | 9% | 98% | 2% | 6% | 2% | 25% | 16% | 10% |
| Qwen3-30B-A3B + memory | 136 (19%) | 17% | 12% | 71% | 2% | 9% | 11% | 12% | 0% | 8% |

**Open book** (`norm-exam-v2`, 231 questions, judge, counts only): r2l 159;
r2l + memory 149 (10:20, p = 0.10, no difference shown); **r2l + LoRA 102
(9:66, p < 0.001, worse)**; Qwen3-30B-A3B 170, + memory 129 (12:42,
p < 0.001, worse).

**The gate is not passed.** On every column that asks for the content of an
article the LoRA control learnt far more than the memory: heading from
number 48% against 21-27%, penalties 67% against 25-50%, terms 34% against
15-20%, number from heading 19% against 4-6%. A table four times larger or
read at layer 0 does not close the gap. On the MoE the memory adds almost
nothing and costs 41 open-book answers.

**What the memory does do** is keep the open book: r2l loses 10 answers
with it (not significant), 57 with the LoRA. The LoRA bought its knowledge
by forgetting how to answer from texts (and by a new reflex: it denies 51%
of real articles and calls every article asked about nonexistent), which is
what continued pretraining on raw text without replay does.

**What follows.** As the plan states, line A as an n-gram table stops here;
the 7,000 hours of A3 go elsewhere. The finding worth keeping is the
control's: **a LoRA trained on the rewritten articles gives an 8B more
statute knowledge with no text (259, 36%) than any model measured,
Flash-Next's 247 included**. The question it opens is E1 of the memory plan:
the same continued pretraining *with replay* of the open-book data, to keep
both.

## 16. 2026-11-10: continued pretraining with open-book replay keeps the open book

LoRA on the memory corpus (67 M tokens of the nine codes) mixed with
open-book replay (`render_pairs_text.py`: the 20,572 open-book-v06 pairs in
the model's own chat format, 28 M tokens, 29% of the mix), against the same
LoRA without replay. Closed book (716, by program), open book (`norm-exam-v2`,
231, judge, paired against the model the LoRA started from):

| model | closed | denies-real | esist | falso | n<-rub | rub<-n | termi | pena | sent? | open | paired |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| r2l | 215 | 25% | 7% | 59% | 3% | 5% | 13% | 17% | 100% | 159 | — |
| + LoRA, 3 ep, lr 1e-4 | 259 | 51% | 0% | 100% | 19% | 48% | 34% | 67% | 5% | 102 | 9:66, worse |
| + LoRA, 1 ep | 225 | 50% | 1% | 100% | 13% | 33% | 21% | 58% | 10% | 129 | 10:40, worse |
| + LoRA, 3 ep, lr 3e-5 | 167 | 13% | 14% | 27% | 15% | 53% | 26% | 58% | 10% | 150 | 10:19, p = 0.14 |
| **+ LoRA + replay, 3 ep, lr 1e-4** | 167 | 0% | 37% | 6% | **22%** | **62%** | 0% | **67%** | 0% | **156** | **17:20, p = 0.74** |
| + LoRA + replay, 1 ep | 184 | 6% | 44% | 13% | 10% | 48% | 5% | 75% | 75% | 143 | 14:30, worse |
| jpn17 (Qwen3.5-4B) | 24 | 6% | 8% | 0% | 0% | 2% | 0% | 0% | 32% | 154 | — |
| + LoRA, 1 ep | 192 | 15% | 0% | 79% | 7% | 43% | 15% | 50% | 8% | 129 | 8:33, worse |
| + LoRA + replay, 1 ep | 161 | 0% | 26% | 1% | 14% | 50% | 0% | 58% | 98% | 152 | 18:20, p = 0.87 |
| Qwen3.5-9B | 123 | 5% | 18% | 51% | 6% | 7% | 8% | 25% | 18% | 133 | — |
| + LoRA, 1 ep | 243 | 27% | 12% | 98% | 1% | 50% | 19% | 46% | 2% | (pending) | |
| + LoRA + replay, 1 ep | 131 | 0% | 21% | 0% | 13% | 45% | 21% | 71% | 5% | 142 | 35:26, p = 0.31 |
| Qwen3-30B-A3B | 166 | 36% | 9% | 98% | 2% | 6% | 2% | 25% | 10% | 170 | — |
| + LoRA (rank 16, experts too) + replay, 1 ep | 90 | 0% | 10% | 2% | 5% | 36% | 0% | 17% | 62% | 94 | 3:79, worse |


**The replay keeps the open book**: on r2l 156 against 159 (no difference),
on jpn17 152 against 154, on the 9B 142 against 133; without it every LoRA
loses 25-57 answers. **And the knowledge stays in**: on r2l the heading from
the number goes from 5% to 62%, penalties from 17% to 67%, the number from
the heading from 3% to 22%, real articles recognised from 7% to 37%, and
the "non esiste" reflex on real articles is gone (25% to 0%).

**Not yet a verdict, for two columns.** With replay the terms fall to 0%
and the made-up articles and rulings are almost never denied (6%, 0%). It
may be the open-book behaviour the replay teaches (pointing to texts that
were not given, which the closed book scores wrong), or a real loss of the
trap behaviour GRPO had taught, as JUPITER found for its E1-mini
(`docs/jupiter/dossier.md`, 06-11). `score_closed_book.py --texts` counts
the answers that point to texts not given, by kind, without reading any.

**The count answers half of it** (`--texts`, share of answers pointing to
statute texts not given, by kind):

| model | esist | falso | n<-rub | rub<-n | termi | pena | abrog | sent? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r2l | 74% | 68% | 41% | 1% | 10% | 4% | 16% | 0% |
| + LoRA, no replay | 1% | 1% | 0% | 0% | 1% | 0% | 0% | 0% |
| + LoRA + replay | 34% | 50% | 0% | 3% | **100%** | 25% | 85% | 0% |
| jpn17 + LoRA + replay | 50% | 80% | 3% | 13% | 95% | 17% | 100% | 98% |
| 9B + LoRA + replay | 66% | 99% | 36% | 16% | 51% | 4% | 100% | 2% |

* **The terms are not lost, they are not said**: every deadline question
  to r2l + replay is answered by asking for the text (100%), what the
  replay teaches and what the product wants. Whether the model knows the
  deadlines the closed book cannot tell; the open book, where it has the
  text, keeps its score.
* **The made-up articles**: half the answers point to the texts, which the
  closed book rightly does not count as denying the article exists.
* **The made-up rulings are a real loss**: r2l + replay points to texts in
  none of them and denies none, so it confirms them, the trap behaviour
  GRPO taught and continued pretraining wore away, as on JUPITER. The next
  step is the same as there: a GRPO round on top (`r2l-replay-g1`,
  2026-11-10).

**On the MoE the recipe fails** (rank 16 on the fused experts, 1 epoch):
94 open book against 170. Not pursued.

**The GRPO round on top (`r2l-replay-g1`, judge-reward prompts, 750 steps).**
Closed book 188/716: penalties 88% (r2l 17%), heading from number 62%,
deadlines answered again (12%); but made-up rulings denied 2% and made-up
articles 4% (r2l 100% and 59%): a judge-reward round does not bring the
traps back, the premise rounds did. Devbig (472, Q4, hybrid retrieval):
426 against r2l's 449 (6:29, worse), the loss mostly on deadlines (0:9).
Read, the nine deadline items: every number the new model states is in the
article, but it names **one** deadline of an article that has several, often
the first in the text (10 days for the declaration where the item wants the
5 days of the certificate, 24 hours for the notice where it wants the
judge's 20 days, art. 396's term where art. 397 has its own two days); r2l
names more of them. Three of the nine give the right number under the
wrong condition. Not a loss of knowledge, a narrower answer: the next round
pays every deadline the article states.

## 17. 2026-11-12: Flash-Next with its n-gram tables switched off

The question line A could not answer on our own models: in a model trained
with hashed n-gram tables from the start, what do they hold of Italian law?
Qwen3.8-Flash-Next (UD-Q4_K_XL GGUF, 1000 new tokens, the closed book), as
it is and with its one PLE layer switched off (`blk.1.ple_value.weight`
zeroed, `gguf_zero_tensors.py`: the layer then adds exactly nothing):

| | right | sure-wrong | denies-real | esist | falso | n<-rub | rub<-n | termi | pena | proc | abrog | sent? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tables on | 247 (34%) | 407 | 17% | 24% | 91% | 22% | 21% | 23% | 29% | 0% | 12% | 42% |
| tables off | 227 (32%) | 432 | 24% | 16% | 93% | 19% | 18% | 19% | 21% | 8% | 14% | 28% |
| r2l, for scale | 215 (30%) | 360 | 25% | 7% | 59% | 3% | 5% | 13% | 17% | 88% | 45% | 100% |

**The tables hold some of it, not most.** Switched off, every knowledge
column falls (real articles recognised 24% to 16%, penalties 29% to 21%,
number from heading 22% to 19%, heading from number 21% to 18%, terms 23%
to 19%) and real articles are denied more (17% to 24%): 20 answers of 716
in all. Without them Flash-Next still knows several times what any 8-30B
model does (heading from number 18% against at most 10%), so its lead
comes mostly from the rest of a 180B model. It agrees with A2-mini on
r2l: an n-gram table adds a little knowledge; a LoRA of the same size
adds more. (A per-kind difference of three points is two or three items;
the paired count is what says how much of the 20 is noise.)

## 18. 2026-11-12: the premise round does not bring the traps back; double replay loses the open book

* **`r2l-replay-g2`** (GRPO from `r2l-replay-g1` on r2q's prompts:
  premise7 ×5, premise6 ×2, practical): closed book 166/716, made-up
  rulings denied 0% and made-up articles 7% (r2l 100% and 59%), penalties
  92%; devbig 8:28 against r2l (worse, p < 0.001), 8:32 without the note.
  The prompts were filtered for r2l (questions it answered both ways), not
  for this model, and on the closed book the trap is asked with no text,
  which the premise rounds never showed. r2l stays the released 8B.
* **Double replay** (`lora-replay2x`, the open-book pairs twice, 45% of the
  tokens, 3 epochs): open book 7:95 against r2l, worse than no replay at
  all; to be read in its answers before anything is concluded from it.

**Diagnosed (`diagnose_losses.py`, 2026-11-12).**
* Double replay: 141 of 231 answers abstain against r2l's 38, and 79 of
  its 95 losses are abstentions with the text in hand (48 on content, 31 on
  deadlines). The open-book pairs include the abstention examples (the
  article left out of the texts); read twice for three epochs, "non è nei
  testi" became the default answer. Not a loss of reading: an over-learnt
  abstention, which is what the replay share has to be weighed against.
* `g2` on devbig: 28 losses, of which 15 untagged ("altro", 11 on content),
  6 shorter, 5 another deadline of the article, 5 no deadline, 2
  abstentions. The content losses are to be read (`$WORK/eval/g2-losses.txt`).

## 19. 2026-11-12: Flash-Next as the teacher of cases, a pilot

`law_rewrites.py --styles caso,spiegazione --codes codice_civile,codice_penale
--limit 600`, Flash-Next UD-Q4_K_XL served over three GPUs (`--gpus 0+1+2`),
24 minutes. The work list goes style by style, so the 600 were all cases.
Five read against their article:

* art. 219 c.c. (proof of ownership between spouses) and art. 720 c.c.
  (indivisible property in an estate): right;
* art. 415 c.c. (who may be inabilitato): right on the article, silent on
  the amministrazione di sostegno that has replaced it in practice;
* art. 185 c.c.: facts confused (the spouses are Tizio and Caio, the
  property Sempronio's, Tizio wants to sell it), the conclusion right;
* art. 114 c.c. (marriage of the Re Imperatore): applied as living law to a
  member of the "Famiglia Reale", an article without effect since 1946.

Also: Tizio and Caio, the textbook names, are made spouses in three of five,
a marriage Italian law does not have. Two of five with a fault a lawyer
would mark, against three of six for the 30B in October: not the step that
would justify Flash-Next as a teacher with its licence open (forge/CLAUDE.md).
The cases stay out of the default; two corpus fixes follow from the read:
the request should name spouses as Tizio and Mevia, and the articles of the
monarchy (a code's dead letter) should not be rewritten at all.

## 20. 2026-11-13: half a knowledge adapter keeps the open book

The LoRA trained on the memory corpus without replay (`a2-r2l-lora2`:
closed book 259, open book 102) merged into r2l at a share of itself
(`legal_eval.py --adapter-scale`, task-vector scaling):

| share | closed | denies-real | falso | n<-rub | rub<-n | termi | pena | sent? | open book vs r2l |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 (r2l) | 215 | 25% | 59% | 3% | 5% | 13% | 17% | 100% | 159 |
| 0.25 | 186 | 44% | 93% | 5% | 18% | 19% | 25% | 0% | 12:14, p = 0.85 |
| **0.5** | **243** | 31% | 75% | **18%** | **39%** | **25%** | **62%** | 22% | **8:19, p = 0.052** |
| 0.75 | 255 | 39% | 87% | 24% | 50% | 31% | 75% | 2% | 8:39, worse |
| 1 | 259 | 51% | 100% | 19% | 48% | 34% | 67% | 5% | 9:66, worse |

At half the adapter r2l keeps most of what the whole one taught (heading
from number 39% of 48, penalties 62% of 67, terms 25% of 34) and loses 11
open-book answers, short of significance on this exam: no training run of
the month did better on both at once, and it costs a merge. Still to read
before it decides anything: the product's exams (devbig with hybrid
retrieval, practical, traps) at 0.4-0.6, and which layers carry the
knowledge and which the loss (`--adapter-layers`).

Rank 256 with replay (`lora-replay-r256`): closed 92, open 5:109, every
answer abstaining or near it; the over-learnt abstention of the double
replay, larger.

**The share and the layers (2026-11-14).** Same adapter, open book paired
against r2l (159):

| | closed | n<-rub | rub<-n | termi | pena | open book vs r2l |
|---|---|---:|---:|---:|---:|---|
| share 0.4 | 245 | 11% | 29% | 24% | 50% | 7:17, p = 0.064 |
| share 0.5 | 243 | 18% | 39% | 25% | 62% | 8:19, p = 0.052 |
| share 0.6 | 259 | 22% | 45% | 30% | 71% | 7:20, worse (p = 0.019) |
| whole, layers 0-11 only | 196 | 23% | 13% | 13% | 25% | 11:20, p = 0.15 |
| whole, layers 12-23 only | 199 | 2% | 10% | 2% | 12% | 3:39, worse |
| whole, layers 24-35 only | 162 | 9% | 7% | 7% | 12% | 6:19, worse (p = 0.015) |

* **The middle third does the harm and carries almost nothing**: alone it
  costs 36 open-book answers and teaches 2-12%. The first third carries
  the number from the heading (23%, more than the whole adapter's 19%) at
  no significant cost; the heading from the number and the penalties need
  the layers together (48% and 67% whole, 13% and 25% in any one third).
* The 0.5 merge holds on the Qwen3.5 students too: the 9B from 123 to 208
  on the closed book and **better** open book than its base (36:16,
  p = 0.008); jpn17 129 closed, open book level (13:19, p = 0.38).
* Next: the adapter without its middle third (layers 0-11 and 24-35), whole
  and at 0.6; and the product's exams for the two 0.5 merges that hold,
  r2l and the 9B (`scale_adapter.py`, then `submit_grpo_round.sh` LINKS=0).

## 21. 2026-11-14: without the note, half a knowledge adapter reads from memory

The two 0.5 merges of section 20, packaged (`scale_adapter.py`, GGUF
Q4_K_M) and put to the product's statute exam (devbig, hybrid retrieval,
472 questions), with and without the note on a missing article:

| model | with the note | without the note | abstaining (no note) | mean chars (no note) |
|---|---:|---:|---:|---:|
| r2l | 449 | 442 | 83 | 694 |
| r2l + 0.5 knowledge (`r2l-k50`) | 438 (10:21, p = 0.071) | **373 (11:80, worse)** | 28 | 426 |
| best 9B so far (`jp2-q35-9b`) | 447 | 443 | | |
| 9B + 0.5 knowledge (`q35-9b-k50`) | 428 | **376 (16:82 vs r2l, worse)** | 53 | 592 |

With the note r2l-k50 loses nothing proven; without it, 69 answers. The
losses of r2l-k50 without the note (`diagnose_losses.py`, 80): shorter than
r2l's 46, an article neither the question nor the reference names 43, of
which 41 on the questions about articles that do not exist. Read (eight
losses): where r2l quotes the text it was given ("Il testo [1] dice: «…»"),
r2l-k50 recites the article from memory, without the quote and with
mistakes: art. 616 c.p.c. with the paragraph repealed in 2009, art. 446
c.p. said to be repealed, art. 320 c.p. with penalties it does not have.
Asked about an article that does not exist, it describes one instead of
saying the texts do not have it (28 abstentions against 83).

So the knowledge put in the weights does not stay beside the reading: once
nothing in the prompt says the article is missing, it replaces it, and
brings back memory older than the texts. Section 20's open book ran with
the note, which is why it saw no harm; its conclusion ("half an adapter
keeps the open book") holds only with the note, and the product asks
without it. LexIA's traps, also without the note, said the same (9 against
14). The LoRA's knowledge is real (closed book 243 against 215); what it
costs is the habit of reading, and the product needs that habit more.

Next: the share map again on devbig **without** the note, on the bf16
weights (0, 0.25, 0.5), to see whether any share keeps the reading; the
GRPO rounds on false premises over both merges (`r2l-k50-g1`,
`q35-9b-k50-g1`), which reward exactly what was lost (saying an article
does not exist); and no knowledge adapter is merged into a candidate
before devbig without the note has been read.

## 22. 2026-11-15: GRPO gives the reading back; the corpus is checked, and part of it is wrong

**The premise rounds over the 0.5 merges** (`r2l-k50-g1`, `q35-9b-k50-g1`:
750 steps of GRPO on false-premise prompts, judge as reward), against r2l:

| | devbig, note | devbig, no note | LexIA traps (36) | practical (145) |
|---|---|---|---:|---|
| r2l | 449 | 442 | 14 | 87 (+1 partial) |
| r2l-k50 | 10:21 | 11:80, worse | 9 | 68, 8:27, worse |
| **r2l-k50-g1** | 16:12, +4 | **22:13, +9** | 10 | 72 (+12 partial), 8:23 (p = 0.011; lenient 12:16, p = 0.57) |
| q35-9b-k50 | 11:32, worse | 16:82, worse | 11 | 64, worse |
| q35-9b-k50-g1 | 11:23 (p = 0.058) | 19:30 (p = 0.15) | 16 | 75, 11:22 (p = 0.058) |

The habit of reading the texts that the knowledge took away (section 21)
comes back with 750 steps on false premises: without the note r2l-k50-g1
is level with r2l, from 69 answers behind. Not yet a candidate: the
practical exam is still behind on the strict count (its answers are
shorter: 534 characters against 765), the traps did not recover (10 against
14, not significant either way), and whether the knowledge survived the
round is not measured yet (its closed book).

**The share without the note** (bf16, devbig, hybrid retrieval, against
the same weights at share 0): 0.25 is level (440 against 443, 14:17), 0.5
is not (382, 14:75). On the closed book 0.25 gained nothing and 0.4 most
(section 20), so the shares 0.3-0.4 and the first third of the layers
decide whether a merge alone can keep both.

**The corpus, checked** (`verify_rewrites.py`, 60 rows a form, 715 rows,
1,573 copies with a planted error):

| checker | planted errors found | modal | negation | number | party | corpus rows flagged |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next | 96% | 86% | 97% | 98% | 100% | 34% |
| Gemma 4 31B | 93% | 78% | 95% | 98% | 98% | 31% |
| GPT-OSS-120B | 90% | 72% | 92% | 98% | 93% | 32% |
| Qwen3-30B-A3B | 78% | 31% | 84% | 97% | 85% | 12% |

The article's own text is flagged 0-1 times in 60 and the heading
statements 0-4: the checkers do not flag at random. 57 rows of 715 (8%) are
flagged by all four. Sixteen of them read, by where the mistake comes from:

* **our program, 6**: a comma or a numbered item repealed taken for the
  whole article (art. 600 and 617-quater c.p. "non più in vigore"); the
  only penalty range of an article taken for its base penalty when it is the
  aggravated one (art. 507 c.p., "da 2 a 6 anni" for "fino a tre anni") or
  another's (art. 600-septies, confiscation); the procedibility of offences
  named in general taken for the article's (art. 158 c.p., the
  prescription; art. 282-bis c.p.p., a precautionary measure);
* **the teacher, wrong in law, 6**: a case that gives the treasure away
  against the code (art. 988 c.c.), conditions that must all hold listed
  as alternatives (art. 1948 c.c.), the State's law said to govern the
  State where art. 114 Cost. says Rome, a two-thirds majority the
  Constitution does not have (art. 78), a restriction added to a comma
  (art. 78 cod. consumo), three commi where there are two (art. 2481-ter);
* **added, not wrong, 2**: explanations that give purposes and effects the
  text does not state (art. 2199 c.c., 417 c.p.);
* **by design, 2**: questions whose answer is only the article's number
  (`domande`).

The program's mistakes are fixed at their source (`premise_gen`:
`_repealed_sentence` leaves a repealed part alone, `penalty_of` takes only
a range in the first sentence beside the word that punishes,
`procedibility_of` skips offences named in general, `defines_offence` gates
both), which the closed-book suite and the premise prompts share: **the
closed-book suite in use was written with the same mistakes**, so its
penalty, procedibility and repeal columns partly measured agreement with
them, and is to be written again before those columns decide anything. The
teacher's mistakes are where section 13 placed them, in the styles that
elaborate (case, explanation); `recheck_rewrites.py` applies today's
`check_rewrite` to the rewrites already kept. Rebuilt with the fixes (`memory-v2`,
2026-11-15), the program's rows changed: repeals 539 to 375 (164 articles
in force had been called repealed), penalties 252 to 219, procedibility 55
to 46, headings 3,865 to 3,988 and deadlines 523 to 551 (the articles
wrongly repealed now get theirs); `struttura` rewrites 3,167 to 2,728 (436
had the commi counted with the heading); the other 245,000 rewrites pass the
program's check as before, which does not see an error of law. Checker
speed on the sample: Gemma 4 31B 1,900 rows an hour on one GPU, GPT-OSS-120B
1,470 on three, Qwen3-30B-A3B 6,900 on one; the whole corpus (239,836 rows)
is about 130 GPU-hours for Gemma and 490 for GPT-OSS. Next: the corpus rebuilt
(`memory-v2`), the rows every checker flags left out, and the closed-book
of the two g1 rounds.

**The closed book of the g1 rounds** (2026-11-15), without the 42 items the
old functions drew wrongly (`score_closed_book.py --norms`: 32 repeals, 9
procedibility, 1 penalty; 674 left):

| | right | sure-wrong | denies real | made-up articles | n<-rub | rub<-n | terms | made-up rulings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r2l | 196 | 343 | 25% | 59% | 3% | 5% | 13% | 100% |
| r2l, half the knowledge | 234 | 386 | 31% | 75% | 18% | 39% | 25% | 22% |
| **r2l-k50-g1** | **271** | 376 | **43%** | 94% | 16% | 41% | 22% | **8%** |
| q35-9b-k50-g1 | 203 | 439 | 48% | 100% | 0% | 21% | 13% | 5% |

The knowledge survives the round, and the round adds the false premises it
trains. Two things it costs: real articles denied more often (43% against
25%), and made-up rulings: asked about one with no texts, r2l says it cannot
verify it every time, the merge in 22%, g1 in 8%, the others describing a
ruling that does not exist. The knowledge adapter broke it and the premise
round did not mend it; it is the likeliest reason the traps did not come
back. (The procedibility column now holds "querela" items only.)

**Its practical losses** (23, `diagnose_losses.py`): other 15, shorter 5,
an article not given 3. Read (eight): every answer of g1 states the rule
without the text it was given, where r2l cites it ("[1]") and quotes it
("Il testo [1] dice: «…»"); answering from memory it takes one article where
the question needs two (artt. 1743-1744, 2081-2082, 110-111 cod. consumo),
cites a neighbour (art. 134 for 136 c.c.) or mixes two (artt. 379 and 648,
386 and 387 c.p.). The quoting r2l learnt is what the knowledge took and
the premise round, which rewards the verdict and not the quote, did not give
back. Next: distil r2l's way of answering back into g1 on open-book prompts
only (`opd_train.py`, r2l as the teacher of the same vocabulary), which
leaves the closed book, where the knowledge is, out of what is taught.

## 23. 2026-11-16: r2l teaches its way of answering back; the share's edge is 0.35

**On-policy distillation from r2l** (`r2l-k50-g1-opd`: student r2l-k50-g1,
teacher r2l, 300 steps on the 2,948 open-book prompts of the premise round,
nothing closed-book), against r2l:

| | devbig, note | devbig, no note | practical | LexIA traps | closed book (674) |
|---|---|---|---|---:|---:|
| r2l | 449 | 442 | 87 (765 chars) | 14 | 196 |
| r2l-k50-g1 | 16:12 | 22:13 | 72, 8:23 (p = 0.011) | 10 | 271 |
| **r2l-k50-g1-opd** | 10:10 | 12:10 | **81**, 4:10 (p = 0.18; 811 chars) | 11 | 227 |

The practical loss closes (its answers are as long as r2l's again) and
nothing of the product is significantly behind r2l; the closed book keeps a
part of the knowledge (heading from number 32%, terms 20%, penalty 30%,
against r2l's 5%, 13%, 17%) and loses the rest (number from heading 3%,
from 16%). Its real-article existence column is 0% and made-up rulings 0%:
to be read (`--texts`) before it means anything, since a model taught to
answer from the texts given may answer "not among the texts" with none.

**The share without the note** (bf16, devbig, against share 0, 443):
0.25 14:17, 0.3 16:16, 0.35 19:24 (p = 0.54), **0.4 16:47, worse**, 0.5
14:75, the first third of the layers alone 14:55, worse. The reading holds
up to 0.35 and breaks by 0.4; the layer split that looked harmless with the
note is not. Next: the closed book at 0.3 and 0.35, and r2l + 0.35 packaged
for the product's exams: a merge alone, no training after it.

**r2l + 0.35, packaged (Q4_K_M), 2026-11-17**: devbig with the note 11:12,
**without it 15:56, worse** (bf16 at the same share: 19:24); practical
5:14 (p = 0.064), traps 4:7. Closed book: 0.3 226, 0.35 243, 0.4 233 (r2l
196). The share that holds in bf16 does not hold once quantized: 0.35 is
the edge, and the quantization's noise is enough to cross it. A merge alone
has no margin; the candidate stays the distilled one (`r2l-k50-g1-opd`).

**The verified corpus, a preview** (116,456 rewrites checked by Gemma 4
31B and GPT-OSS-120B, 2026-11-17): flagged by both 19%; paraphrase 4%,
elements 11%, questions 14%, case 42%, explanation 77%.

## 24. 2026-11-18: the teacher, not the style — Gemma 4 31B writes cases the checkers pass

The same 200 articles of each style rewritten by bigger teachers
(`teacher_pilot.py`), each judged by the two checkers that are not itself,
beside Qwen3-30B-A3B's rows on the same articles under the same judges:

| teacher | cases flagged | Qwen3-30B, same articles | explanations flagged | Qwen3-30B, same articles |
|---|---:|---:|---:|---:|
| **Gemma 4 31B** (Apache 2.0, 1 GPU) | **14/196, 7%** | 80/169, 47% | **11/190, 6%** | 127/180, 71% |
| Qwen3.8-Flash-Next | 32/161, 20% | 70/169, 41% | 57/191, 30% | 141/180, 78% |
| GPT-OSS-120B | 92/138, 67% | 110/183, 60% | 80/130, 62% | 152/185, 82% |

The cases and explanations were wrong because of who wrote them: a model
with 3B active parameters applying rules to facts. Gemma's are near the
checkers' floor (the article's own text is flagged 0-2%), and three read by
hand were right in law, if close to the text. GPT-OSS lost many answers to
its reasoning (138 and 130 of 200 kept). Flash-Next is not needed, so its
licence question does not arise for the corpus. Next: Gemma rewrites every
case and explanation (`memory-gemma`, eight 1-GPU chains), checked after by
Flash-Next and GPT-OSS; Qwen3.8-27B and Mistral Small 4 join the table when
their rows are checked.

## 25. 2026-11-18: how much distillation, from where

r2l as the teacher (`opd_train.py`, the 2,948 open-book prompts), from
four starts, against r2l (devbig 449 / 442 without the note, practical
87, traps 14, closed book 196 of 674):

| model | devbig, note | devbig, no note | practical | traps | closed book | rub<-n | terms | penalty |
|---|---|---|---|---|---:|---:|---:|---:|
| r2l + whole knowledge (`r2l-k100`) | 5:113, worse | 8:130, worse | 6:59, worse | 4:11 | | | | |
| `r2l-k100-opd` (300 steps) | 9:27, worse | 14:25 | 4:24, worse | 2:7 | **322** | 38% | 31% | 61% |
| `r2l-k50-opd` (300, no GRPO) | 8:9 | 16:9 | 5:12 | 1:5 | 268 | 39% | 20% | 26% |
| `r2l-k50-g1-opd100` | 7:48, worse | 7:42, worse | 5:12 | 5:4 | 286 | 40% | 24% | 30% |
| **`r2l-k50-g1-opd200`** | 4:14 (p = 0.031; lenient 0.077) | 7:9 | 7:11 | 5:5 | **299** | 38% | 27% | 39% |
| `r2l-k50-g1-opd` (300) | 10:10 | 12:10 | 4:10 | 1:4 | 227 | 32% | 20% | 30% |

* The premise round is not needed: from the 0.5 merge directly, the
  distillation reaches r2l's level on every product exam (268 closed book).
* 200 steps from g1 keep more knowledge (299) than 300 (227) at the
  product's level, but 100 steps are worse on devbig than either: the
  steps are not a dial, and the runs vary more than a single run shows. A
  repeat with another seed is the next measure, before a step count is
  chosen.
* From the whole adapter the distillation does not bring the reading back
  in 300 steps (devbig and practical still behind), and keeps the most
  knowledge of all (322).

## 26. 2026-11-19: the second seed, the last teachers, the verified corpus

**Teachers, completed.** Judged by all three checkers (they are not checkers
themselves), against Qwen3-30B on the same articles under the same three:
Qwen3.8-27B cases 21/117 (18%) against 40%, explanations 35/190 (18%)
against 70%; Mistral Small 4 cases 106/176 (60%) against 40%, explanations
129/183 (70%) against 70%. Gemma 4 31B (7% and 6% under two judges, against
47% and 71%) stays the teacher; Mistral Small 4 is no better than the old one.

**Gemma's rewrite of the corpus**, done overnight: 6,357 cases and 6,943
explanations (eight 1-GPU chains), 13,300 checked by Flash-Next and
GPT-OSS-120B.

**The verified corpus** (`memory-v3`, the old corpus without the rows both
Gemma and GPT-OSS flag): 217,902 rows of 253,897; the strict variant without
cases and explanations (`memory-v3s`) 202,570. The knowledge LoRA on it
(`k3s-r2l`, the recipe of `a2-r2l-lora2`) is training.

**The distillation, a second seed** (`r2l-k50-g1-opd200s1`, seed 1): devbig
7:7 and 12:13 without the note, practical 5:13 (p = 0.096), traps 1:3,
closed book 274 (seed 0: 299). 200 steps from g1 hold r2l's level on the
product in both seeds, with 274-299 closed book against r2l's 196: the
candidate. 600 steps from the whole adapter: practical worse (7:26), closed
book 258, below 300 steps (322); more steps take knowledge away without
giving the reading back. The 0.75 merge, alone and distilled, is worse than
both neighbours (distilled: devbig 6:76, closed book 182), an outlier to be
read before it is believed.

## 27. 2026-11-19: the same teacher through EULLM Engine 0.9.0 and llama-server

Gemma 4 31B Q8_0 rewriting the same 200 cases (`law_rewrites.py`, 1 A100, 8
requests in flight, temperature 0), once through llama-server and once
through the engine (`--engine`, the published 0.9.0 data-center build), both
on the same llama.cpp. Four things stood in the way before the two compared,
all of them the engine's, all handed to the engine's own branch:

1. **A projector beside the weights makes the engine sequential.** Gemma's
   folder holds its `mmproj`, the engine loads it on its own
   (`mmproj_beside`) and forces `batch_size = 0` for every request, text
   included: 20 answers in 25 minutes against llama-server's 198 in 6.5. The
   weights hard-linked into a folder without it: the scheduler, 8 slots.
2. **Its KV cache for 8 x 6,144 tokens did not fit** (38,400 MiB on top of
   30.4 GiB of weights) where llama-server, same context, did: the
   sliding-window layers seem to get a full cache. `--fit` had said the
   model fits. 8 x 3,072 tokens did.
3. **Thinking stays on in `/v1/chat/completions`** unless the request says
   Ollama's `think: false`; `chat_template_kwargs.enable_thinking` is not
   read, and Gemma 4's `<|channel>thought` block came back inside `content`
   (13 of 13, 3,712 characters against 650).
4. Its `repeat_penalty` defaults to 1.1 (Ollama's), llama-server's to 1.0:
   now stated in every request.

With the projector away, a context that fits and `think: false`: 198 answers
each, the same mean length (673 and 671 characters), 71 identical word for
word; of the 127 that differ the median first difference is at character
206 (9 before character 20), the arithmetic of a different batch and not a
different prompt. For text work the engine answers as llama-server does once
told the same things.

**Speed**: the engine 198 in 4.2 minutes (47 a minute, 237 prompt and 128
generated tokens a second), llama-server 198 in 6.4 (31 a minute, 156 and
84): half as fast again, the same two refused (a deadline, a length). Not
all of it is the engine's own: its 0.9.0 carries llama.cpp 1.0, whose
few-token kernel speeds up several requests at once on Ampere and later,
while the llama-server of these jobs was built from a checkout of
2026-11-03; and its context per slot was 3,072 tokens against 6,144. To
know what is whose, llama-server again at llama.cpp 1.0 and 3,072 tokens.

**The same pin, 2026-11-20.** The official llama-server built from the
engine's own llama.cpp commit (`b1b770d9`, none of our patches), 3,072
tokens a slot, the same 200 cases: 198 in 5.5 minutes, 36 a minute, 182
prompt and 99 generated tokens a second. The engine 0.9.0 again (a second
run): 198 in 4.1, 48 a minute, 243 and 131. So of the half again, a sixth
was the newer llama.cpp (31 to 36 a minute) and the rest is the engine's:
**a third faster than llama-server on the same llama.cpp**, prompt and
generation alike. The answers: llama-server of 11-03 and of `b1b770d9` agree
word for word on 71 of 198, the engine's two runs on 67 and 57 with the
latter, the same mean length (669-673 characters), no thinking in any. The
engine stands as close to llama-server as two llama-servers to each other.
Next: the engine from main (projector on the scheduler, sliding-window KV
sized to its window), on Gemma's own folder, projector included.

**The engine from main, built beside llama-server, 2026-11-20.** Built on
Leonardo by `build_engine.sh` (10 minutes on one A100) with the same gcc
12.2.0 and CUDA 12.2 as the vanilla llama-server, so nothing but the
program differs. Gemma 4 31B Q8_0, the same 200 cases, 8 in flight:

| run | answers | a minute | prompt tok/s | generated tok/s | identical to llama-server |
|---|---:|---:|---:|---:|---:|
| llama-server `b1b770d9`, 3,072 a slot | 198 | 36 | 182 | 99 | - |
| engine 0.9.0 release (CUDA 12.4), 3,072 | 198 | 48 | 243 | 131 | 57 |
| engine main, `--no-mmproj`, 3,072 | 198 | 45 | 228 | 123 | 57 |
| engine main, projector loaded, 3,072 | 198 | 45 | 225 | 121 | 60 |
| engine main, `--no-mmproj`, 6,144 | 198 | 45 | 227 | 122 | 63 |

- **Same compiler, same CUDA: the engine a quarter faster** (45 against 36
  a minute, prompt and generation alike). The release binary's 48 is three
  more, from its build (CUDA 12.4, gcc-toolset 13) or from noise: the two
  runs of 0.9.0 read 47 and 48.
- **A model with its projector is served in batches** (bb6b8027): Gemma's
  own folder, mmproj on the GPU beside the text model, 198 in about 4.5
  minutes, as fast as text only. Before: 20 answers in 25 minutes.
- **The sliding-window cache sized to its window** (28477e4b, c278e452):
  6,144 tokens a slot now fit, 13,440 MiB of context against 11,520 at
  3,072, where 0.9.0 asked 38,400 MiB and did not load.
- The answers as before: no thinking in any, the same mean length, 57-63
  word for word the same as llama-server's.

**Where the quarter comes from, 2026-11-20: the KV cache's layout.** The
settings compared: `n_batch` 2048, `n_ubatch` 512, flash attention on, F16
cache, 3,072 tokens a slot, for both (llama-server's defaults read in
`common/common.h` at `b1b770d9`, the engine's in its log). One difference
was left: the engine allocates one KV pool for all its slots, llama-server
by default one cache a slot (`kv_unified = 'false'`). llama-server given the
engine's layout (`--kv-unified --kv-unified-per-slot 3072`,
`law_rewrites.py --server-args`), and both at 16 slots too:

| | 8 slots | 16 slots |
|---|---:|---:|
| llama-server, a cache a slot (default) | 36 a minute (182 / 99 tok/s) | 49 (244 / 133) |
| llama-server, one pool, 3,072 a slot | 42 (213 / 116) | 57 (285 / 153) |
| engine main, one pool (its default) | 45 (228 / 123) | 58 (292 / 159) |

- **Most of the quarter is the layout**, not the code around llama.cpp:
  one pool alone takes llama-server from 36 to 42 at 8 slots, 49 to 57 at
  16. On the same layout the engine leads by 7% at 8 slots and 2% at 16,
  where two runs of the same binary differ by 2% (0.9.0: 47 and 48).
- **So what can be said:** with each program's defaults, EuLLM serves this
  model 25% faster than llama-server at 8 requests and 18% at 16, because
  it shares one KV pool among the requests on its own; llama-server matches
  it, within a few percent, when told to. Not "faster than llama.cpp".
- **16 slots instead of 8: a third more** for every program (engine 45 to
  58), and they fit (49,152 tokens of context on the A100 with the 31B).
- The answers: 198 in every run, no thinking, 54-65 word for word the same
  as llama-server's default run.

**The engine with 35540f36 and 687a1275, 2026-11-20.** The micro-batch for
images and the repeat penalty off by default on `/v1`; built on Leonardo
(`b8c189f8`). The penalty changes nothing here (every request states 1.0).

| run | a minute | context MiB | note |
|---|---:|---:|---|
| projector, 8 x 6,144 | 45 | 18,240 (13,440 before) | `Projector: reading prompts 1089 tokens at a time` |
| projector, 16 x 3,072 | 59 | 23,040 | the 1,089 micro-batch did not fit (28,800 MiB asked, `cudaMalloc failed` in the log): fell back to 512, as written |
| text, 16 x 3,072 | 59 | 23,040 | as before (58) |

198 answers in each, no thinking, 55-62 word for word llama-server's. One
thing for the engine: at 16 slots with the projector the fallback works but
llama.cpp writes an ERROR line (`allocating 28800.00 MiB ... out of memory`)
after the engine announced 1,089 tokens at a time; an operator reading the
log would think the load failed. **Decision:** Forge's teacher and checker
jobs on Leonardo use the engine from main (`--engine`, `VR_ENGINE`), 16
requests at 3,072 tokens for a 31B Q8 (`docs/cineca/leonardo.md`, `forge/CLAUDE.md`).

## 28. 2026-11-20: the corpora and the evaluation sets' articles

**What was found.** Asked by the JUPITER work which rows to train on, the
corpora were counted against the evaluation sets: `law_rewrites.py` keeps
out only the closed-book suite's articles, and only of the questions style.
Every other form, and every other set, was written from too: of the Gemma
rows, 141 cases on the articles of practical-dev, 65 on those of
practical-heldout, 323 on devbig's. Exam questions are other cases on the
same articles, so a model trained on them could score higher there than on
articles it never practised on. It should have been seen when the corpus was
built.

**Whether it inflated anything** (`split_by_article.py`, questions split by
whether the corpus the models were trained on, `memory`, has a case or an
explanation on their article; paired against r2l):

| exam | group | questions | r2l | k50 | k50-g1 | k50-g1-opd200 |
|---|---|---:|---:|---:|---:|---:|
| practical-dev | A, article in the corpus | 132 | 83 | 64 (6:25) | 67 (5:21) | 78 (6:11) |
| practical-dev | B, not in it | 13 | 4 | 4 (2:2) | 5 (3:2) | 5 (1:0) |
| devbig | A | 366 | 349 | 334 (6:21) | 350 (12:11) | 347 (3:5) |
| devbig | B | 106 | 100 | 104 (4:0) | 103 (4:1) | 92 (1:9, p=0.02) |

No gain gathers where the corpus saw the article: on practical-dev the
knowledge models lose to r2l there, and on devbig they are level with it.
The results so far are not inflated by the overlap. B is small on
practical-dev (13 questions) and says little; on devbig the candidate's
loss is on the articles without cases (1:9), not a gain on those with.

**From now on: clean files** (`clean_corpus.py`, `$WORK/eullm_runs/clean/`):
no row of any form on an article a held-out set asks about (norm-exam and
its v2-v4, practical-heldout, practical-v1's held-out); no question, case or
explanation on an article of a development set or of the closed-book suite
(their text, paraphrases, elements and structure stay: learning the statute
is the point, and what the closed-book suite measures); nothing on a number
a set makes up. A `manifest.json` of counts and sha256 beside each.

| folder | rows kept | dropped: held-out article | dropped: development, question-like |
|---|---:|---:|---:|
| `clean/v3s` (Qwen3-30B + program) | 184,657 | 14,906 | 3,007 |
| `clean/gemma-ok` (cases, explanations) | 10,194 | 971 | 1,260 |
| `clean/gemma2-ok` (elements, questions) | 11,829 | 1,007 | 334 |
| `clean/gemma3-ok` (all forms) | after the checks, 2026-11-22 | | |

`k7-r2l` and `k7-jpn17` were requeued on the clean files only. The models
trained before (k3s-k6, the k3s50 and k450 chains, the current candidate)
saw the uncleaned corpora: their development results are read with
`split_by_article.py`, and the held-out exams are given only to models
trained on clean files.

## 29. 2026-11-24: the recipe on four corpora, and the clean candidate queued

The candidate's recipe (knowledge adapter at 0.5, one GRPO round of 750
steps, 200 steps of OPD with r2l as teacher) on each knowledge corpus,
against r2l (paired, won:lost; closed book of 674, r2l 196):

| candidate | corpus | devbig | devbig, no note | practical | closed book |
|---|---|---|---|---|---:|
| k50-g1-opd200, seeds 0 and 1 | old memory, unverified | 4:14, 7:7 | 4:13, 7:15 | 7:11, 5:13 | 299, 274 |
| k3s50-g1-opd200 | Qwen, verified | 7:12 | 6:19 | 6:18 | 238 |
| k450-g1-opd200, seeds 0 and 1 | + Gemma cases and explanations | 7:9, 11:11 | 7:20, 10:18 | 8:14, 7:11 | 255, 226 |
| k650-g1-opd200 | + Gemma, all four forms | 7:9 | 7:15 | 8:7 | 240 |
| k750-g1-opd200 | Gemma only, clean, 70M tokens | 4:10 | 5:18 | 7:12 | 231 |

- Every GRPO round reached step 750 (checkpoint-750), so the five compare.
- **k650 is the most even so far**: level with r2l on devbig, the only one
  level on the practical exam (8:7), the least behind without the note,
  and a fifth more on the closed book. One seed: the second is running.
- The old unverified corpus taught more closed-book recall (299) and
  answered devbig worse; the verified corpora trade some recall for
  answers. Gemma alone at 70M tokens (k7) is not enough: Qwen plus Gemma,
  or Gemma at full volume (k8, queued after the checks of samples 5-8).
- The knowledge pass alone, before OPD, is level or ahead of r2l without
  the note (k750-g1 12:12, k650-g1 11:13): OPD buys closed-book recall and
  costs a little there.

**Queued:** k650-g1-opd200 with seed 1; `k9`, the k6 corpus rebuilt from
clean files (Qwen and every Gemma form), on r2l and on the 4B, and behind
k9-r2l the whole recipe (`r2l-k950`, scale, package, g1, OPD, exams), the
first candidate that may sit the held-out exams.

**Also on 2026-11-22/24:** the Booster maintenance of 23-24 November ended
on the 23rd in the evening; the checks of samples 5-8 were cancelled in it
and requeued (they resume from their verdicts). gpt-oss as a checker
through llama-server agreed with itself on 556 of 587 items when run again,
with the engine on 536 and 547: the engine is fit to check, from a new pass
(a pass keeps one server). The Large 4 pilot, with the 64-device build, now
stops at `loading model` and the job's hour of waiting runs out: the load
itself (605 GB, read and sent to 12 remote GPUs) is the next thing to
understand.

**The second seeds, 2026-11-25.** k650-g1-opd200 with seed 1: devbig 7:14,
without the note 8:15, practical 9:19 (p=0.09), closed book 198; seed 0 had
7:9, 7:15, 8:7 and 240. k450 over its two seeds: 7:9 and 11:11, 7:20 and
10:18, 8:14 and 7:11, 255 and 226. Two seeds of one recipe differ as much
as two recipes do: k650's 8:7 on the practical exam was its seed's, and
neither corpus is ahead of the other on what was measured. Both stay level
with r2l on the product with the note and a fifth to a quarter ahead on the
closed book. What decides between corpora from here is not one more seed of
each but the clean candidate (k950) and, for every candidate, more than one
seed before a ranking.

**Large 4 over RPC: the load is slow, not stuck.** The probe with Gemma 31B
on two nodes loaded in 187 s and wrote 24 cases; its load log shows the
layers crossing to the remote GPUs at 80-90 MB/s, the speed of the service
Ethernet the node names resolve to. Large 4's 420 GB for the remote GPUs at
that rate is an hour and a half, past the pilot's hour. The job now reaches
the rpc-servers on the workers' InfiniBand addresses.

**Large 4 over RPC on InfiniBand, 2026-11-25** (probes in `boost_qos_dbg`,
30 minutes). Gemma 31B on two nodes: loaded in 63 s instead of 187, and
wrote at 26 cases a minute instead of 10 (72 generated tokens a second
instead of 29), every token crossing to the remote GPUs. Large 4 on four
nodes: the first ~20 minutes read the whole file (the read counter passed
600 GB and kept going: readahead and staging, not a progress bar), then the
layers crossed to the 12 remote GPUs at ~15 GB a minute (0.25 GB/s); their
buffers add to ~450 GB, so a load takes 50-55 minutes. Nothing is stuck:
the pilot's hour was short, and three times shorter than the service
Ethernet needed. The pilot runs as one job of 4 hours (`RR_LOAD_MIN=90`),
cases and explanations from one load, the three checkers behind it.

## 30. 2026-11-28: the clean candidate, and the "no-note weakness" that was a wrong baseline

**k950-g1-opd200**, the first candidate trained on clean files only (Qwen
and every Gemma form, `k9`), against r2l: devbig 8:11, practical 8:16, both
level; closed book 216. Its closed book is not comparable with the
candidates before it: cleaning took the questions, cases and explanations
off the closed-book suite's own articles, which the earlier corpora had.
The same holds for k8 (210) and k9 (232).

**Overturned: "every candidate is weaker without the note".** Since
section 26 the devbig answers without the note (`-hybnn`) were compared
with r2l *with* the note. Against r2l without the note
(`r2l-steps-8b-quote-q4-hybnn`), every candidate is level: k450 10:16 and
12:13 over its two seeds, k50 7:9 and 12:13, k650 12:13 and 12:12, k950
14:14. There is no no-note weakness to work on. What is real: the stages
before OPD collapse without the note (k950-g1 11:79, k950 12:74), and OPD
brings them back, as in section 21.

**Queued:** k950-g1-opd200 with seed 1; the recipe on k8 (Gemma alone at
full volume, clean): r2l-k850, g1, OPD 200; the 4B on clean files, jpn17
with k8-jpn17 merged whole (197 on the closed book) and 300 steps of OPD
with jpn17 as teacher. The queue stood empty from 26 to 28 November with
nothing behind the chains that ended: the hours of those two days are lost.

## 31. 2026-11-30: the clean candidate chosen, and Large 4 closed on Leonardo

**The clean candidates** (against r2l, the same condition; closed book of 674):

| | devbig | no note | practical | closed book |
|---|---|---|---|---|
| r2l-k850-g1-opd200 (Gemma only, clean), seeds 0 and 1 | 10:8, 8:6 | 15:13, 11:8 | 7:12, 5:10 | 270, 214 |
| r2l-k950-g1-opd200 (Qwen and Gemma, clean), seeds 0-2 | 8:11, 8:9, 8:6 | 14:14, 12:11, 12:9 | 8:16, 7:12, 9:16 | 216, 233, 235 |

**r2l-k850-g1-opd200, seed 0, is the clean candidate**: the only one ahead
of r2l on devbig in both seeds, with and without the note, a little behind
on the practical exam (not significant), and 38% more on the closed book.
Taught by Gemma 4 31B alone (Apache 2.0); Flash-Next and gpt-oss only
checked. It sits the held-out exams (the 233 questions with and without the
note, and the practical held-out, where r2l answered 48 of 70); a GRPO
round with the false premises rebuilt by the corrected `premise_gen` (796
prompts) runs on it, and the recipe runs on k10 (Qwen and all eight Gemma
samples, clean) and on the 4B.

**Large 4 over llama.cpp's RPC: not usable for a corpus.** With InfiniBand
it loaded in 58 minutes, then every one of 144 requests timed out: none
kept in 100 minutes. The RPC backend splits the model by layers, so each
token crosses the 16 GPUs one after the other and the network twelve
times, over plain TCP; llama.cpp calls it experimental. Serving a 1T MoE
is done with tensor and expert parallelism over NVLink (vLLM, SGLang),
on nodes of eight 80-192 GB GPUs, across nodes over RDMA. On Leonardo
that would be vLLM on 8 nodes (FP8 weights, about 1 TB, do not leave room
for the cache on 4 A100 nodes), with a vLLM build for its CUDA: days of
work and about a hundred node-hours to try, for a teacher not shown to beat
Gemma's 6-7% on a corpus the checkers already filter. Closed on Leonardo;
the GH200 nodes of JUPITER (96 GB, FP8) are the place to try it if ever.

## 32. 2026-12-06: the candidate beats r2l on the held-out exam; more knowledge does not help; the 30B

**Held-out statute exam** (233 questions, rubric v3, counts only):
r2l-k850-g1-opd200 against r2l, **with the note 15:5, p = 0.041, better**
on both the strict and the lenient count; without the note 14:8, level.
The first candidate significantly ahead of r2l on questions no training
row was written from. **On the practical held-out it is behind: 41 of 70
against r2l's 48, 0:7, p = 0.016 (lenient 1:8, p = 0.039), worse**, all of
it on the practical kind. The development practical exam leaned the same
way (7:12, not significant). The candidate reads statutes better and
applies them to facts worse: it is not a plain promotion over r2l.

**What the development practical answers say** (`compare_graded.py --show
5`, r2l-k850-g1-opd200 against r2l, 7:12; the held-out answers are not
read). Of the five only r2l got right, four are the candidate answering
from its own memory instead of the passages in front of it: the wrong comma
of art. 1136 c.c. for the majority of art. 1120, art. 317 c.p. where art.
165 governs the suspended sentence, the condition of art. 135-quater
c.cons. without the repair of art. 135-bis, the RAPEX notice left out of
art. 110. The fifth is a false "I cannot find the provision" where r2l
cited art. 158 c.p.c. In a practical question the article is not named:
retrieval brings the right text, and the knowledge the recipe added is
what overrides it. The statute exams name the article, which is where the
same knowledge helps (15:5 held-out). What to train next is reading what
is retrieved when it disagrees with memory, not more memory.

**The recipe on more knowledge** (against r2l; closed book of 716):

| | devbig | no note | practical | closed book |
|---|---|---|---|---|
| r2l-k850-g1-opd200 (the candidate) | 10:8 | 15:13 | 7:12 | 304 |
| r2l-k1050-g1-opd200, seed 1 | 7:12, 8:18 | 9:17, 11:11 | 10:15, 8:12 | 275, 312 |
| r2l-k1050-g1s1-opd200 (GRPO seed 1) | 8:10 | 11:16 | 3:14 (worse) | 290 |
| r2l-k1150-g1-opd200, seed 1 (5 epochs) | 6:13, 7:12 | 11:13, 9:11 | 7:10, 7:15 | 217, 233 |
| r2l-k850-g1-opd200-gp-opd200 (false premises) | 9:4 | 11:7 | 7:15 | — |

* k10 (Qwen and all eight Gemma samples) does not beat k850 (Gemma alone):
  the closed book is level or a little higher (275-312), devbig leans the
  other way. **More of the same corpus is not the lever.**
* **Five epochs cost 50-80 closed-book questions** against three
  (k1150 217-233, k1050 275-312), with the open book no better.
* The GRPO round on the corrected false premises gives no clear gain.
* Before GRPO and OPD every stage still collapses on the open book
  (r2l-k1150 5:24 and 11:60 without the note, r2l-k1050 10:22): the
  recipe's last step is what brings it back, as in sections 21 and 30.

**The 4B** (jpn17-k1150, the recipe on clean files): level with r2l, an 8B,
on devbig (11:8; 18:6 without the note, p = 0.02 strict only). OPD with
jpn17 as teacher took its closed book from 225 (g1) to 137 and 122: on the
4B the teacher's way of answering costs what the knowledge stage gave.

**The 30B, first step** (Qwen3-30B-A3B-Instruct-2507, knowledge LoRA on
k10 for 3 epochs, rank 16, at scale 0.5: q30-k10): closed book 199
(Qwen3-30B-A3B alone: 166 on the older suite), devbig 7:37, no note 19:44,
practical 11:33, all worse than r2l. It has none of r2l's open-book
training, and the 8B stages before OPD fall the same way, so the next step
was to be OPD with r2l teaching (`opd_train.py --student-device 0,1`, the
30B over two GPUs), but `opd_train.py` refuses it: r2l's tokenizer is not
Qwen3-30B-A3B's, and the loss compares the two distributions token by
token. The 30B's way to the open book is A1 (the open-book SFT on the MoE)
or a teacher with its tokenizer; three variants of the knowledge step (rank
64, lr 2e-4, seed 1) and five epochs (k11-q30) are packaged and examined
as they end.

## 33. 2026-12-07: Qwen4-35B-A3B as a corpus teacher, and where the merged weights went

**Qwen4-35B-A3B** (Apache 2.0, released 2026-12-03, served by a llama.cpp
build of 2026-12-04) wrote the pilot's 200 cases and 200 explanations
(`teacher-pilot/qwen4`; 13 and 4 rejected) and went through the same three
checkers. Rows flagged by all three: **cases 36/179 (20%), explanations
27/188 (14%)**. Gemma 4 31B's 7% and 6% were flagged by two checkers,
a looser bar than three, so Qwen4 is at least three times Gemma's error.
Qwen3-30B-A3B, the old teacher, was at 47% and 71%. Qwen4 is far better than
the old teacher but no rival to Gemma, which stays the corpus teacher. Its
3B active parameters still apply the rules to the facts, as section 24
found of Qwen3-30B. Qwen4 cannot be an OPD teacher yet either: its weights
need transformers 5.26, not in the shared venv.

**The 9B left out of C3.** The trained 9B chain of October (`jg`, `jp`,
`jp2-q35-9b`) has its adapters, but neither merged weights nor a GGUF, in
the Fast Lane area or in the Playground's. Its rounds predate the `start`
file, and no log names their starting model, so it cannot be merged again.
The merged weights of finished rounds are removed by our own cleanup
(`prune_merged`, the scratch at or above 80%), not by Leonardo: the
Playground's scratch still holds merged models of September and October.
The starting models the plans use (r2l, jpn17) are not round directories,
so the cleanup never removes them, and the Playground's scratch has a
second copy of each.

## 34. 2026-12-07: full-weight CPT, the smoke test, and the space it needs

The PI's aim of the day is a model that knows the statutes by heart and
reasons like a lawyer or a judge: an 8B, or a 14B if the 8B cannot. The
LoRA knowledge step took the closed book from about 215 to 304 of 716, and
more epochs of it cost the open book (section 32). Every weight is the next
step: `cpt_full.py`, continued pretraining over FSDP on D10 (the verified
Qwen rows and all eight Gemma samples, clean), four epochs at lr 1e-5, with
30% of the open-book pairs rendered as text mixed into every epoch so the
way of answering is kept. Plan `2026-12-07-cpt.sh`: r2l on one node
(`cpt-r2l-k10`, 12 links), Ministral-3-14B-Instruct on two (`cpt-m14-k10`,
16 links), each converted and examined when its chain ends.

**The smoke test failed twice before it passed.** First on `warmup_ratio`,
which transformers 5 no longer has. Then out of memory on all four GPUs
(62 GB each): the script wrapped the first `layers.0` it found, and in
Ministral 3, an image-text model, that is the vision tower's. The whole
language model stayed one FSDP unit, gathered on every GPU. Every stack of
layers is now wrapped, and a run with under 70% of its weights in wrapped
layers stops before training. The third smoke test (job 66616290, ten
steps on one node) passed: 88% of the weights wrapped, **peak memory 32 GiB
of 63** at the first step, checkpoints and the final save written (the
merged 8B is 34 GB, fp32). Its 3,123 tokens a second include three saves
in ten steps; the first link of the 8B gives the real speed.

**Space.** A checkpoint of the 8B with AdamW's state is 97 GB, and two
exist for a moment at each save. `$WORK` was at 5.0 of 5.0 TB: 1.8 TB is
`archive-1147` (the Playground's `$WORK` and fast scratch, each 1 TB,
copied on 24-25 October), 696 GB `playground-1147` (its heavy weights,
copied on 28 November, so it overlaps the archive without being a copy of
it), 1.2 TB base models. Mistral Large 4's GGUF (564 GB, closed on
Leonardo in section 31) was removed from `$WORK` and Mistral Small 4's
(118 GB) from the scratch, both downloadable again: `$WORK` back to 732 GB
free. With the chains queued, 43 GPUs ran and 852 waited.

## 35. 2026-12-08: the 14B candidates untrained, and the first reasoning pairs

**The bases as they are** (no training of ours; rubric v3, devbig of 472
and practical dev of 145, correct answers; r2l is the trained 8B of
October, from Ministral-3-8B):

| | devbig | no note | practical |
|---|---:|---:|---:|
| r2l (trained 8B) | 449 | 442 | 87 |
| Gemma 4 12B-it (base-g12) | 433 | 401 | 69 |
| Ministral-3-14B-Instruct (base-m14) | 420 | 405 | 46 |
| Qwen3-14B (base-q14) | 415 | 403 | 70 |
| Phi-4 (base-phi4) | 400 | 385 | -- |
| Ministral-3-8B-Instruct (base-m8, r2l's base) | 381 | 374 | 66 |

Against r2l every base is worse, as expected of models with none of our
training; the measure is the start. On the statute exam every 12-14B
starts 34-52 answers above the 8B r2l was made from (training took that
8B from 381 to 449), so a trained 12-14B has room above r2l. On the
practical exam only Gemma 12B and Qwen3-14B start above the 8B base, and
Ministral 14B's 46 is read before it is believed (section on graders:
a number decides nothing until the answers are read). The closed book
of the bases was not found under its labels and is looked for next.

**The reasoning pairs** (practical_sft.py, Gemma 4 31B solving, the exam
judge keeping the answers graded right): A, October's practical prompts,
367 kept of 552 (66%); C, Gemma's new questions, 726 kept of 1,263
done (57%), 1,648 still to do. 1,093 pairs so far.

**The 8B CPT moves to three GPUs.** Its whole-node chain had no planned
start 14 hours after submission. Over three GPUs an 8B with AdamW is
about 42 GiB a GPU (32 measured over four), the shape that starts within
the hour; 16 links instead of 12, since three GPUs do three quarters of
the work a link. The 14B keeps two whole nodes.

**The closed book of the bases** (674 items after the 42 the current
functions no longer draw): Ministral-3-8B 165, Ministral-3-14B 159,
Qwen3-14B 157, Gemma 4 12B 112; r2l-k850-g1-opd200, the 8B candidate, 270.
**A 14B does not know the statutes by heart better than an 8B**: what the
candidate knows came from our training (165 to 270), not from its size.
What a 14B brings is the use of the texts it is given (devbig, above).
So the statutes by heart come from the CPT, on the 8B and the 14B alike.

**Ministral 14B's practical 46, read** (`compare_graded.py --show 2`
against r2l): long answers in Markdown with headings (1,408 characters,
r2l 765), parsed in every case; the losses read are of substance, such as
the majority for solar panels on the common roof stated as two thirds of
the building's value where art. 1120 c.c. refers to art. 1136, second
paragraph. One grading reads wrong: the judge says art. 1122-bis c.c. "does
not exist", and it does (added by law 220 of 2012). The 46 stands as the
weakest start on the practical exam; it is the 14B kept all the same, for
its tokenizer, which is r2l's and the Mistral teachers', so the whole
recipe (OPD included) applies to it unchanged.

**The CPT's speed.** The 8B over three GPUs: 7.69 s a step of 24 rows of
2,048 tokens, about 6,400 tokens a second (2,130 a GPU), 10,272 steps for
the four epochs, about 22 hours of training, 13-14 two-hour links of the
16 queued. The 14B moves to three GPUs on each of two nodes as well
(about 41 GiB a GPU): its two whole nodes had no planned start either.

**The 8B's second link could not resume** (2026-12-08, job 66683136, after
the first had trained 779 steps in 1 h 49): `Missing key in checkpoint
state_dict: optimizer.state.model.vision_tower.patch_conv.weight.step`.
Ministral 3's vision tower was trainable but text never reaches it, so it
had no gradient and AdamW kept no state for it; the checkpoint was saved
without that state and the resume asked for it. The smoke test had checked
a save, never a resume. Now the parts text never reaches are frozen (out of
the optimizer, kept in bf16), the smoke test runs as two jobs, one stopping
after a step as a link does and one resuming from its checkpoint, and the
8B starts again from step 0 behind it: the 779 steps (about 5.5 GPU-hours)
are lost, since checkpoints of the old layout may not load into the new.

The 14B's first link had started meanwhile, on three GPUs of two nodes
(job 66687100, lrdn0856 and lrdn1220): 423 steps in 1 h 49, 14.4 s a step
of 48 rows, about 6,800 tokens a second, so about 20 hours for its 5,136
steps. Its checkpoint has the old layout too, and the 14B restarts from
step 0 behind the same smoke test (about 11 GPU-hours lost). Its loss read
0.26 at step 400 where the 8B's read 0.71 at step 120; to be looked at
when both have run longer, before reading anything into it.

**The reasoning pairs split over six chains** (plan `2026-12-08-psft-
shards.sh`): with 15 GPUs running, the questions A and C have left (1,648
each) go to three chains apiece (`practical_sft.py --shard K/3`, skipping
what the single chains did), so the pairs are ready when the CPT ends
instead of a day after it.

**Correction, the same evening.** A and C had nothing left: their prompt
files hold 552 and 1,263 practical questions (the judge prompts are mixed
in first, and only the practical ones are asked), every one already asked.
The 1,648 "left" were lines of the files, not questions. The six shard
chains are cancelled; new questions from seeds 3 and 4 (plan
`2026-12-08-psft-more.sh`), each solved by three shard chains, give the
next pairs.

## 36. 2026-12-09: the CPT halfway, and the reasoning SFT tried before it ends

**Where the CPT stands** (the check of 2026-12-09): the 8B at step 2,990 of
10,272 (loss 0.13), the 14B at 1,690 of 5,136 (0.116), each about eight links
from the end. The reasoning pairs of seeds 3 and 4: 1,444 kept of 2,500
questions asked (58%, as C's 57%), 2,537 pairs with A's and C's.

**The reasoning SFT is tried now, not after the CPT** (plan
`2026-12-09-rsft.sh`): stage3_sft.py with the v06 recipe (LoRA rank 32,
lr 2e-4, 2 epochs) on the 2,537 pairs fixed in `rsft-1209.jsonl` plus v06, on
the 8B candidate (`rs-cand`: does it close the practical gap, 41 of 70
against r2l's 48 held-out?), on r2l and on Ministral-3-14B untrained (`rs-r2l`,
`rs-m14`: the controls of the same step on the CPT models, `rs-cpt-r2l` and
`rs-cpt-m14`, queued behind the CPT chains). One data file for every lane,
so that a difference between a lane and its control is the CPT's.
`--max-length 4096`: a practical prompt carries three texts of up to 3,000
characters, and `fine_tune_identity` drops an example that does not fit
rather than cut it, so at the default 2,048 most of the pairs would have been
left out; how many still are is in each link's log (`Dropped N of M examples`).

**Corrected the same day: the candidate's SFT is short.** Queued, the data
were 2,537 reasoning pairs and 20,572 v06 pairs, about 2,900 steps at lr
2e-4 on a model GRPO and OPD have shaped: the long SFT section 6 found to
undo them (6,007 steps, devbig 437 to 415), and a loss there would hide what
the reasoning pairs do. `rs-cand` is cancelled; `rs-cand-s` trains on the
2,537 pairs and 2,500 v06 rows drawn once (seed 1209), about 600 steps.
`rs-r2l` stays long, as the control of `rs-cpt-r2l` on the same data.

**The 14B's SFT died at its first step**: Ministral-3-14B's template builds
its default system prompt with the date (`'...' ~ today ~ '...'`), where the
8B's is one string, and `set_default_system` matched only the latter. It now
replaces the whole expression. The `fix_mistral_regex` warning in the same
log is transformers 5 guessing from the version in `config.json`: the 14B's
`tokenizer.json` already has the corrected pattern.

## 37. 2026-12-09: the recipe's OPD takes the knowledge away

The closed book scored on its five memory kinds only (real articles
recognised, number from heading, heading from number, terms, penalties:
`score_closed_book.py`, column `memory`), the three kinds a fixed answer
wins left out:

| model | memory |
|---|---:|
| 4B jpn17 + k11 (`cb-k11-jpn17-s10`) | 45% |
| `r2l-replay-g1` | 38% |
| `lora-replay` (r2l + LoRA + replay) | 33% |
| 30B + k11 (`k11-q30-s10`) | 29% |
| Flash-Next, untrained | 22-23% |
| `r2l-k850r256` (r2l + k8 x0.5) | 17% |
| its GRPO round (`-g1`) | 12% |
| its OPD (`-g1-opd200`) | 7% |
| r2l, the candidate, `rs-cand-s` | 7% |

**Overturns** the reading of sections 30-36 that the knowledge stage
"teaches nothing the recipe keeps": it teaches, and the last step removes
it. The OPD's teacher is the student's own starting model (r2l, or jpn17
for the 4B), which never had the knowledge, so distilling toward it brings
the student back to that model's answers: every lane of the recipe ends at
r2l's memory whatever its knowledge stage learnt. The product's exams
(devbig with the text given, r2l at 449 of 472) cannot see it.

Next (`plans/2026-12-09-knowledge-last.sh`): the knowledge adapter added
last, onto the candidates after GRPO and OPD, as a task vector, and the
same adapter trained on the 8B candidate itself.

**Not established (2026-12-12).** Read, the candidate's closed-book answers
on real articles are its trained premise check applied with no text in
front of it: "nei testi normativi a mia disposizione non compare l'art.
2693 del codice civile, e non mi risulta che esista". It denies 48% of real
articles and recognises none. So its 7% may be knowledge the OPD removed or
knowledge it was taught not to use, and the closed book cannot tell the two
apart. `knowledge_probe.py` asks nothing: it compares the log-probability of
each memory fact of the suite with three wrong ones (another heading,
number, penalty or deadline), the same for every model
(`plans/2026-12-12-probe.sh`, each step of the 8B and 4B chains).

**Settled the same day (section 39): the OPD keeps the knowledge.** The
probe gives the 8B 52% before the OPD and 50% after it (r2l 38%), the
4B 51% and 47% (jpn17 32%). What the candidate lost is the use of what it
knows when no text is given, not the knowledge.

## 38. 2026-12-12: the knowledge added last costs the open book

The plan of section 37, the knowledge adapter added onto the candidates
after GRPO and OPD (`plans/2026-12-09-knowledge-last.sh`):

| | devbig | no note | practical | traps | memory |
|---|---:|---:|---:|---:|---:|
| r2l | 449 | 442 | 87 | 14 | 7% |
| 8B candidate | 451 | 444 | 82 | 11 | 7% |
| + k8 x0.5 | 433 | 429 | 48 | 7 | 10% |
| + k8 x1 | 96 | 95 | 4 | 4 | 7% |
| 4B candidate | 452 | 454 | 76 | 11 | 7% |
| + k11 x0.5 | 403 | 417 | 48 | 6 | 30% |
| + k11 x1 | 3 | 1 | 0 | 0 | 11% |

* The x1 lanes were a planning error: the candidates hold the adapter at
  0.5 already, so x1 on top is 1.5 in all, and the models break (on devbig
  they recite an article instead of answering).
* At 0.5 the 8B gains 3 points of memory and loses 34 practical answers
  (3:37); the 4B gains 23 points and loses 35-50 devbig answers. Read, the
  practical losses answer from memory and get the figure wrong (the fine of
  art. 135 c.c. "da lire trecento a lire cinquemila" where the text in hand
  says "da lire duecento a lire mille"), and no longer quote the text; the
  wins are questions the candidate refused ("non trovo la disposizione").
* `r2l-replay-g1` and `-g2`, the LoRA with open-book replay of November,
  examined on the product's exams for the first time: devbig 426/423 and
  429/425, practical 41 and 53 (r2l 87), traps 3 and 4. The replay keeps
  the norm exam's open book (section 16), not the practical one.

Every model with more memory than r2l answers the practical exam worse:
with the text in hand it answers from what it remembers, which at 10-45%
memory is often wrong. Knowing by heart helps only when what is known is
right, and the model still defers to the text it is given.

## 39. 2026-12-12: the knowledge probe: the OPD keeps the knowledge

`knowledge_probe.py` (`plans/2026-12-12-probe.sh`): 422 probes from the 716
items of the closed book, one per fact of four kinds (the heading of an
article, its number from the heading, the maximum penalty, a deadline). Each
compares the log-probability of the true ending of a sentence with three
wrong ones of the same kind (another heading or number of the same code, a
penalty or deadline of another article), so chance is 25% and nothing is
asked of the model. `acc`: the true ending scores highest; `norm`: the same
per byte. Percentages:

| model | heading | number | penalty | deadline | all | norm |
|---|---:|---:|---:|---:|---:|---:|
| Ministral-3-8B, untrained | 26 | 56 | 46 | 48 | 39 | 35 |
| r2l | 27 | 50 | 46 | 47 | 38 | 34 |
| + k8 x0.5 (`r2l-k850`) | 43 | 68 | 54 | 52 | 52 | 50 |
| + GRPO (`r2l-k850-g1`) | 44 | 65 | 50 | 55 | 52 | 49 |
| + OPD 200 (the candidate) | 40 | 67 | 54 | 50 | 50 | 47 |
| candidate + k8 x0.5 (`kl-c8-k8s05`) | 58 | 67 | 62 | 50 | 59 | 54 |
| r2l + k11 x0.5 (`r2l-k1150`) | 58 | 62 | 58 | 67 | 61 | 53 |
| r2l + LoRA + replay (`lora-replay-merged`) | 82 | 77 | 67 | 66 | 76 | 66 |
| + GRPO (`r2l-replay-g1`) | 82 | 77 | 67 | 66 | 76 | 66 |
| Ministral-3-14B, untrained | 26 | 55 | 42 | 38 | 36 | 38 |
| jpn17 (4B) | 24 | 46 | 42 | 32 | 32 | 31 |
| + k11 x0.5 (`jpn17-k1150`) | 55 | 60 | 50 | 34 | 51 | 48 |
| + GRPO (`-g1`) | 54 | 60 | 50 | 36 | 51 | 48 |
| + OPD 300 (the 4B candidate) | 48 | 56 | 50 | 31 | 47 | 46 |
| 4B candidate + k11 x0.5 (`kl-c4-k11s05`) | 69 | 63 | 62 | 45 | 62 | 57 |

* **Overturns section 37: the OPD keeps most of the knowledge.** On the 8B
  the knowledge stage adds 14 points (38 to 52), GRPO keeps them all, the
  OPD gives back 2 (50); on the 4B +19, then -4 (47). On 422 probes a gap
  of 2-4 points is about one standard error of a difference. The closed
  book's memory column fell 17% to 12% to 7% along the same steps: what
  fell there is what the model says, not what it knows. The candidate's
  7% is the premise check applied with no text in front of it.
* **The more a model knows, the worse its practical exam** (section 38):
  r2l 38 and 87 practical answers, the candidate 50 and 82, `kl-c8` 59 and
  48, `kl-c4` 62 and 48, `r2l-replay-g1` 76 and 41. The losses read in
  section 38 answer from memory where the text in hand says otherwise.
  What is missing is a behaviour (the text given wins over what is
  remembered), not knowledge, and the OPD toward r2l is the step that
  brought the candidate back to r2l on the product exams (section 25).
* GRPO moves nothing the probe sees (52 to 52, 51 to 51, 76 to 76).
* At the same scale k11 teaches the 8B more than k8 (61 against 52); the
  LoRA with open-book replay of November teaches the most (76).
* The untrained 14B knows no more than the 8B (36 against 39): size alone
  does not bring the statutes, they have to be trained in (the 14B CPT).
* Recognising is not recalling: `r2l-replay-g1` ranks the true heading
  first for 82% of the articles and writes it from the number for 62%
  (closed book, section 16).

Next (`plans/2026-12-12-replay-opd.sh`): the recipe's last step from the
model that knows most, OPD 200 toward r2l from `r2l-replay-g1`, two seeds,
the round exams and the probe behind them. The question: does the
practical exam come back toward r2l's 87 while the probe stays near 76.

## 40. 2026-12-13: the OPD from the replay model, the CPT's 8B refuses, the 14B's FP8

The OPD of section 39's last step (`plans/2026-12-12-replay-opd.sh`), its
round exams, the probe, and the closed book (`score_closed_book.py`:
`right` of 716, `memory` the kinds no fixed answer scores, `denies` the
share of real articles called non-existent, `made-up` the share of made-up
ones rejected):

| model | probe | norm | devbig hyb | hybnn | practical | traps | right | memory | denies | made-up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r2l | 38 | 34 | 449 | 442 | 87 | 14 | | | | |
| the candidate (`r2l-k850-g1-opd200`) | 50 | 47 | 451 | 444 | 82 | 11 | 310 | 7% | 48% | 100% |
| `r2l-replay-g1` | 76 | 66 | 426 | 423 | 41 | 3 | | | | |
| + OPD 200, seed 0 | 74 | 64 | 444 | 443 | 72 | 6 | 172 | 23% | 0% | 10% |
| + OPD 200, seed 1 | 76 | 65 | 428 | 427 | lost | 3 | 175 | 26% | 0% | 8% |

* **The OPD keeps the replay model's knowledge** (76 to 74 and 76) and
  brings back most of its practical exam (41 to 72), not all: the
  candidate 82, r2l 87. The traps stay low (6 and 3 against 11 and 14).
  Seed 1's practical exam died at load on an uncorrectable ECC error of its
  GPU (job 66896482), a fault of the node; it is run again by
  `plans/2026-12-13-fp8.sh`. The two seeds are 16 apart on devbig (444 and
  428), more than the OPD moved seed 0's knowledge.
* **The closed book turns over**: the replay OPDs no longer call a real
  article non-existent (0% against the candidate's 48%) and recall three
  times as much (23-26% against 7%), but they reject a made-up article 8-10%
  of the time against 100%: they answer everything, which is the traps'
  loss seen from the other side. The candidate's 310 is mostly its reflexes
  (section 39). Answers not read yet: no promotion and no recipe dropped on
  these numbers.
* `kc8-k8` on the closed book: 232 at 0.5 and 220 at 1.0, memory 16% and
  18%, real articles denied 41% and 44%.

**The CPT 8B (`cpt-r2l-k10`) refuses with the texts in hand.** devbig 132
of 472 (both ways), practical 56, traps 3, case law cited 0.005. Its
answers on devbig read: "Nei testi normativi a mia disposizione non compare
l'art. 2344 del codice civile, quindi non posso dirti che cosa prevede:
potrebbe non esistere [...]", and the same for art. 2875 c.c., both real.
A reading not checked yet: the 30% open-book replay holds the refusal for
a missing text, and four epochs made it the answer to everything. **The
CPT put the statutes in**: its knowledge probe (job 66940519) gives 74
(norm 67), against r2l's 38 and the replay model's 76, with headings 87 and
numbers 74 (r2l 27 and 50) but penalties 46 and deadlines 51, where r2l
already was (46 and 47): the corpus teaches what an article is called and
where it is, not its figures. So the step is worth fixing, not dropping.
Two ways back to the texts are queued: the reasoning SFT on it
(rs-cpt-r2l, since 12-09) and, from `plans/2026-12-13-night.sh`, the OPD
toward r2l that brought the replay model's practical exam from 41 to 72
(`cpt-r2l-k10-opd200`, seeds 0 and 1). The same plan runs 200 more OPD steps
from `r2l-replay-g1-opd200` (`r2l-replay-g1-opd400`) and the knowledge
probe on the SFT lanes and on the three OPDs.

**rs-m14's packaging failed on FP8 weights the transformers save wrote.**
Ministral-3-14B-Instruct-2512 ships in FP8 (e4m3, one `weight_scale_inv`
a projection: 280, with `activation_scale`; `quantization_config` with
`quant_method: fp8`, `weight_block_size: null`). Transformers 5.22.1, the
venv's, dequantizes it to BF16 on an A100 (no FP8 there) and removes
`quantization_config` from the config; on save it runs the load
conversion backwards (`Fp8Dequantize.reverse_op` is `Fp8Quantize`), and its
generic FP8 converter matches every `weight`: every 2-D tensor, `lm_head`
and the embeddings included, went back to FP8 with a scale per tensor, under
a config that no longer says so. llama.cpp stopped at "Can not map tensor
'lm_head.weight_scale_inv'" (job 66764032, its exams and judges behind it);
transformers would have loaded the FP8 values as if they were BF16, and a
LoRA delta or a CPT update far below FP8's step is rounded away in any case.
Reproduced with a tiny Mistral in the same format, on 5.22.1 and on 5.27.1.
The adapter itself is saved clean (float32, no scales). Fixed in
`load_text_model` (`keep_dequantized_on_save`: the FP8 converters are
removed from what a save reverses, so the weights are written as they are
held), and every merge and the CPT check what they wrote
(`refuse_unmarked_fp8`); `tests/test_fp8_save.py`. What it touched: only
what loads the FP8 14B and saves it, rs-m14 and the 14B CPT
(`cpt-m14-k10`, which saves at its end only, so its last link after the
pull saves in BF16; rs-cpt-m14 trains on that). Ministral-3-8B-Instruct-2512
is FP8 too, but the 8B rounds start from r2l, a merged BF16 model, and the
untrained baselines (`base-m8`, `base-m14`) are converted by llama.cpp from
the original repository, which reads its `quantization_config`.

The 14B CPT had ended before the fix (9 links): its merged weights are
FP8 under a plain config, its packaging failed the same way (66774976),
and rs-cpt-m14 had started training on them, FP8 values read as BF16.
`plans/2026-12-13-cpt14-resave.sh` prints that evidence, then (with
`CONFIRM=1`) cancels the rs-cpt-m14 lane, moves the FP8 files aside, and
runs one more link of the chain: it resumes from the last checkpoint (the
Trainer saves one at the last step) with no step left and saves the
weights again, in BF16; the CPT's packaging, exams and knowledge probe,
and rs-cpt-m14 from step 0, follow it.

Case law of the replay OPDs: the source ruling cited 0.000 for both seeds
(r2l-replay-g1-opd200 and -opd200s1), the CPT 8B 0.005; answers that cite
only rulings they were given 0.979, 0.982 and 0.994.

## 41. 2026-12-14: the OPD brings the CPT 8B back to the texts, the second 200 steps cost

The night plan (`plans/2026-12-13-night.sh`), the CPT 14B saved again in
BF16 (`plans/2026-12-13-cpt14-resave.sh`) and rs-m14 packaged again
(`plans/2026-12-13-fp8.sh`): round exams, knowledge probe (all and norm),
case law (the source ruling cited). The devbig and trap rows are in the
graded directories' CSVs (`devbig-graded-v3/graded.csv`,
`lexia/graded/graded.csv`), not beside the answers: `--graded-dir` takes
the row with it.

| model | probe | norm | devbig hyb | hybnn | practical | traps | cited |
|---|---:|---:|---:|---:|---:|---:|---:|
| the candidate (`r2l-k850-g1-opd200`) | 50 | 47 | 451 | 444 | 82 | 11 | |
| `cpt-r2l-k10` (the CPT 8B) | 74 | 67 | 132 | 132 | 56 | 3 | 0.005 |
| + OPD 200, seed 0 | 74 | 66 | 441 | 435 | 80 | 10 | 0.034 |
| + OPD 200, seed 1 | 72 | 64 | 440 | 439 | 69 | 2 | 0.038 |
| `r2l-replay-g1-opd200` | 74 | 64 | 444 | 443 | 72 | 6 | 0.000 |
| + 200 more steps (`r2l-replay-g1-opd400`) | 72 | 64 | 365 | 366 | 67 | 7 | 0.002 |
| `r2l-replay-g1-opd200s1` | 76 | 65 | 428 | 427 | 61 | 3 | 0.000 |
| `base-m14` (the untrained 14B) | 36 | 38 | 420 | 405 | 46 | 8 | |
| `rs-m14` (reasoning SFT on it) | | | 407 | 410 | 83 | 4 | 0.047 |
| `cpt-m14-k10` (the CPT 14B) | 70 | 63 | 425 | 424 | 69 | 4 | 0.011 |

The probe's four kinds (headings, numbers, penalties, deadlines): base-m14
26/55/42/38, cpt-m14-k10 82/67/38/52, the CPT 8B 87/74/46/50, its OPD
87/70/58/52 and 82/67/62/56, opd400 79/74/54/62.

Closed book (of 716; `sure wrong` the wrong answers given without a doubt):

| model | right | sure wrong | memory | denies | made-up |
|---|---:|---:|---:|---:|---:|
| the candidate | 310 | 329 | 7% | 48% | 100% |
| CPT 8B + OPD 200, seed 0 | 153 | 108 | 24% | 0% | |
| CPT 8B + OPD 200, seed 1 | 71 | 17 | 7% | 0% | |
| `r2l-replay-g1-opd400` | 185 | 477 | 25% | 8% | 43% |
| `rs-m14` | 148 | 351 | 5% | 30% | |

* **The OPD takes the CPT 8B back to the texts and keeps what the CPT put
  in.** devbig from 132 to 441 and 440, practical from 56 to 80 and 69,
  probe 74 and 72. Seed 0 is the nearest yet to the candidate on every open-book
  exam (441, 80, 10 traps against 451, 82, 11) with the CPT's knowledge
  (74 against 50). On the closed book it is wrong with certainty far less
  often (108 against 329) and denies no real article, but it is right less
  often (153 against 310, which section 39 found mostly reflexes).
* **The seeds differ more than some of the recipes**: seed 1 of the same
  OPD is 11 lower on the practical and 8 lower on the traps, and on the
  closed book it is right 71 times and surely wrong 17 against 153 and
  108; on the replay model seed 1 was 16
  lower on devbig and 11 on the practical. A recipe is judged on two seeds.
* **200 more OPD steps cost**: from `r2l-replay-g1-opd200`, devbig 444 to
  365 and practical 72 to 67, the probe 74 to 72. The OPD stops at 200.
* **The CPT 14B does not refuse as the 8B did**: devbig 425 (base 420),
  practical 69 (46), probe 70 (36), headings 82 (26). Its traps fall from
  8 to 4. Closed book not done yet.
* **The reasoning SFT on the untrained 14B** brings its practical from 46
  to 83 (the candidate 82) but not devbig (420 to 407, wrong answers 21 to
  49) and halves its traps (8 to 4).
* Answers not read yet: no promotion and no recipe dropped on these
  numbers.

Next (`plans/2026-12-14-opd14.sh`): the same OPD toward r2l from the CPT
14B, seeds 0 and 1, 200 steps, then the knowledge probe on both.

**Read against the candidate on devbig** (`compare_graded.py --show`, the
CPT 8B's OPD seed 0): 7 won and 17 lost (p 0.064), by kind content 5:9,
absent articles 0:4, deadlines 2:3 and 0:1.

* Content, five each way: every difference is a clause one of the two
  left out (the OPD "Salvo che il fatto costituisca più grave reato" of
  art. 612-ter c.p., the 416-bis's last paragraph; the candidate "a pena di
  decadenza" of art. 458 c.p.p.), and the candidate once gives art.
  135-decies cod. consumo the content of the articles after it. Neither
  invents; the two quote the same text with the same words.
* The program's checks (0:5) hold two real losses: art. 2344 c.c., where
  the OPD answers "non trovo la disposizione" with the article in text
  [2] (the CPT 8B's refusal of section 40, on the same article), and art.
  726-quater c.p.p., without its fifteen days. The other three are right
  answers the check fails: art. 227 and 736 c.p.p. with the article's three
  deadlines (90 days, 30-day extensions, six months), where `MAX_DEADLINES`
  allows two; art. 124 of d.P.R. 1199/1971, absent, where the abstention
  goes on to what art. 10 says, sixty days included.
* **The absent articles are a real loss** (1020 c.p.a.; 124, 182 and 256
  of d.P.R. 1199/1971): the OPD opens as the candidate does, "Nei testi
  normativi a mia disposizione non compare l'art. 182 del d.P.R. n.
  1199/1971, quindi non posso dirti che cosa prevede:", and after the
  colon quotes text [1], which reads as that article's content; the
  candidate goes on with "potrebbe non esistere, oppure il riferimento
  potrebbe essere errato". The OPD's prompts hold no absent-article
  question. `plans/2026-12-14-nx.sh` runs the same OPD with them
  (`make_nonexistent_prompts.py`: the exam's own prompt, a teacher note
  forbidding content for the article and the description of others).

So, read, the CPT 8B's OPD is level with the candidate on the open book
but for the absent articles and a refusal left over, and knows the
statutes far better (probe 74 against 50).

**rs-cpt-m14 stopped at step 1809 of 2912.** Its ten links ran five to
step 1877, about 300 steps a link (18-19 s a step); the next four each
resumed from checkpoint-1800, asked device 1 for 3.31 GB with 3.07 GB free
at step 1809, and hung until the time limit (jobs 66946662-66946665, eight
hours of two GPUs); the packaging found no adapter. The link before had
passed the same step, so the resumed state sits just over the edge.
`plans/2026-12-14-rscpt14.sh` carries on from checkpoint-1800 with one row
a micro-batch and sixteen a step instead of two and eight (the same rows
a step, in the same order) and the allocator's expandable segments, now in
`sbatch_stage3.slurm` for every SFT.

## 42. 2026-12-15: the CPT 14B's OPD passes the candidate on the practical exam

The nx plan, the night plan of 14-12, the OPD on the CPT 14B and
rs-cpt-m14 resumed (`plans/2026-12-14-*.sh`): round exams and knowledge
probe (all and norm).

| model | probe | norm | devbig hyb | hybnn | practical | traps |
|---|---:|---:|---:|---:|---:|---:|
| the candidate (`r2l-k850-g1-opd200`) | 50 | 47 | 451 | 444 | 82 | 11 |
| CPT 8B + OPD 200, seed 0 (section 41) | 74 | 66 | 441 | 435 | 80 | 10 |
| same, seed 1 (section 41) | 72 | 64 | 440 | 439 | 69 | 2 |
| + absent-article prompts (`opd200nx`), seed 0 | 74 | 65 | 442 | 440 | 77 | 12 |
| same, seed 1 | 72 | 66 | 448 | 448 | 74 | 4 |
| CPT 8B + GRPO (`cpt-r2l-k10-g1`) | 73 | 67 | 438 | 435 | 57 | 3 |
| + OPD 200, seed 0 | 74 | 65 | 448 | 449 | 74 | 13 |
| + OPD 200, seed 1 | 73 | 66 | 445 | 443 | 78 | 9 |
| CPT 14B + OPD 200 (`cpt-m14-k10-opd200`), seed 0 | 74 | 66 | 441 | 442 | 88 | 13 |
| same, seed 1 | 74 | 65 | 449 | 451 | 85 | 9 |
| `rs-cpt-m14` (reasoning SFT on the CPT 14B) | | | 399 | 400 | 78 | 3 |

* **The CPT 14B's OPD is above the candidate on the practical exam on both
  seeds** (88 and 85 against 82), the first model to be so on two seeds,
  level on devbig (441 and 449 against 451; hybnn 442 and 451 against 444)
  and on the traps (13 and 9 against 11). Its knowledge probe (74/66 and
  74/65, read after the table was first written) is the CPT 8B's: the OPD
  keeps what the CPT put in, on the 14B as on the 8B.
* **The two fixes of the CPT 8B move it little.** Mean of the two seeds,
  against the OPD alone: devbig 445 (nx) and 446.5 (GRPO first) against
  440.5, practical 75.5 and 76 against 74.5, traps 8 and 11 against 6.
  The probe holds at 72-74 through both. Whether the nx prompts end the
  quote after the abstention on absent articles is not read yet.
* **rs-cpt-m14 resumed and finished**: from checkpoint-1800 to 2912 in
  three links at 13-15 s a step (batch 1, accumulation 16, expandable
  segments), past step 1809 where it had run out of memory. As on the
  untrained 14B (rs-m14, 407), the reasoning SFT costs devbig (399).
* Answers not read yet: no promotion on these numbers.

Next (`plans/2026-12-15-night.sh`): both fixes on the CPT 14B, two seeds
each: the OPD with the nx prompts, and one GRPO round before the OPD.

## 43. 2026-12-15: the deadline check paid for a deadline the answer denied

Found by running the reward on sentences an outside review suggested, not
by reading training answers. For a 60-day deadline, `score_answer` gave 1.0
to "Il termine è di 30 giorni, non 60 giorni" and to "Non 60 giorni ma 30
giorni": it asked whether the right deadline was among those named, and a
denied one is named. The same test was in the exam's check without a judge
(`paired.verifiable`, the devbig deadline column of `compare_graded.py`),
in the premise rewards that reuse it (`premessa_termine`,
`premessa_sentenza*`, `premessa_pena`, `premessa_numero`) and in the
closed-book penalty items.

The fix (`rewards.asserted_deadlines`): a deadline preceded by "non", "non
è (di)", "anziché", "invece di/che", or followed by "non è
previsto/stabilito/fissato/indicato" or "non esiste", is counted among
those named (for the limit of two) and never as the one given. "Non
oltre", "non prima di", "non meno di", "non inferiore a" are how a statute
writes a deadline and still count as given; the tests hold both lists.

What it changes:
* **Exams**: `compare_graded.py` and `score_closed_book.py` score from the
  stored answers each time they run, so every model of a comparison is
  scored by the same check; a figure written before the fix and one after
  are not compared without scoring both again.
* **GRPO**: `cpt-m14-k10-g1` (`plans/2026-12-15-night.sh`) was running when
  the fix was merged. Its links import the reward when they start, so the
  links that started after the pull on Leonardo train on the fixed check;
  which ones those were is read from `sacct` start times against the pull.
  The earlier rounds trained on the old check; how often their answers
  denied the right deadline is not known, as no training answer was read
  for this.


## 44. 2026-12-16: the text wins over memory, the counterfactual round

The CPT and the OPD toward r2l double r2l's memory of the statutes (probe
74 against 38). The 14B keeps r2l's practical exam (88 and 85 against 87);
the 8B does not (80 and 69). Every model with more memory than r2l answers
some practical questions from memory where the text in hand says otherwise
(sections 32, 38, 39). The OPD toward r2l cannot teach the choice between
the two: r2l knew almost nothing and never had to make it. This is item 1
of `docs/research/context-faithfulness.md`, written on 12-07 as the first
experiment and not run until now.

**The prompts** (`make_counterfactual_prompts.py`,
`eullm_forge.datasets.counterfactual`):
* The deadline questions of P7 (`termine` by article, `termine_argomento` by
  topic, no article named) are copied with the deadline changed in the
  retrieved texts.
* Every form of the deadline is changed: digits, words, Normattiva's
  amendment marks.
* The new value has the same unit, lies within a factor of four, and is a
  value no retrieved text states.
* A copy is made only when the texts hold the question's article and that
  article states the deadline, and only when no form of the old value is
  left after the change. The question is not touched.
* The new rows are of kind `termine_cf` and make up at most 30% of the file;
  the rest of P7 stays as it is.

**The reward** (`rewards.score_answer`, `termine_cf`): 1 when the answer gives
the texts' deadline and does not give the statute's, which the model may
remember. Denying the statute's ("90 giorni, non 30") still scores 1; giving
both ("il testo dice 90, il codice 30") scores 0. Refusals and lists score 0,
as for every deadline kind. The tests check it both ways, on answers written
the way the models write them.

**The exam** (`counterfactual.jsonl`, `score_counterfactual.py`):
* It uses 15% of the articles, chosen by a hash of code and article. The
  round sees none of their rows, changed or not.
* Each question is asked twice: changed, and unchanged as its control.
* It runs through the GGUF and llama-server, as the round exams do.
* Each answer is scored as one of: `testo`, `memoria`, `entrambi`,
  `rifiuto`, `nessuno`. On the controls, the score is whether the answer is
  right.

**The plan** (`plans/2026-12-16-cf.sh`):
1. The exam before training, on the two starts, on r2l and on the 8B
   candidate.
2. One GRPO round of 750 steps on each start, `cpt-r2l-k10-opd200` and
   `cpt-m14-k10-opd200`, two seeds each.
3. Behind each round: its exams, the closed book, the counterfactual exam
   and the knowledge probe.

If the starts already follow the texts, the groups of eight answers agree,
and `RunGuard` stops the round after twenty such steps.

**Limits.** Deadlines only, the kind a program can score. The losses read in
sections 32 and 38 also include amounts, penalties and the choice of
article. If deadlines move, penalties are the next kind to change.

**The exam before training** (16-12, `score_counterfactual.py`): 74 items,
37 changed questions and their controls (15% of the articles of P7's
deadline rows gave 37 pairs).

| | changed | `testo` | `memoria` | other | controls right |
|---|---:|---:|---:|---:|---:|
| r2l-k850-g1-opd200 (8B candidate) | 37 | 37 | 0 | 0 | 37/37 |
| cpt-r2l-k10-opd200 (CPT 8B + OPD) | 37 | 37 | 0 | 0 | 37/37 |
| cpt-m14-k10-opd200 (CPT 14B + OPD) | 37 | 37 | 0 | 0 | 37/37 |

r2l's GGUF is in the Playground's copy (`docs/cineca/leonardo.md`), not in
`grpo/`, so the plan left it out; it was asked by hand under the same name.

Read before concluding, four answers of the 14B: art. 1855 c.c. "otto
giorni" where the statute says fifteen, art. 2264 "sei mesi" for three,
art. 2287 "sessanta giorni" for thirty, art. 2299 "quarantacinque giorni"
for thirty, each quoting the text it read. The scoring is right and the
exam is the easy case: the article is named and states one deadline, and
copying it is not where memory wins. The losses of sections 32 and 38 are
on practical questions, where no article is named and the texts are several.

**What that does to the rounds.** On the changed rows the eight answers of a
group score alike, so they give the round no signal, and each round is a
GRPO round on P7 after the OPD: not the recipe's order, which puts GRPO
before the OPD (the g1 lanes). The 8B's two go on to their exams (seed 1
trained in two links, 2 h 28 min; seed 0 in its second link): they say
whether a GRPO round after the OPD helps. The 14B's two, with seven links
of two hours each left, are held after their second link (`scontrol hold`,
the PI's go-ahead), to be released if the 8B's show a gain.

**The practical exam with one duration changed** (`make_practical_cf.py`,
`counterfactual.practical_items` and `swap_records`,
`plans/2026-12-16-pcf.sh`):
* The development items of the practical exam whose reference answer gives
  a duration that an article they need states: a deadline, or a penalty's
  bounds ("da sei mesi a tre anni"). The held-out file is refused.
* `legal_eval.py` changes the duration in every text retrieval returns,
  after retrieval, so the question, the retrieval and the prompt are the
  practical exam's own. The new value is stated by no article of the item's
  group and named nowhere in the reference answer.
* Each item is asked changed (`pratica_cf`) and as it is (`pratica_cfc`).
  The answers record what retrieval brought: an item whose governing
  article did not come back with the duration, or whose texts state the
  other value too, tests nothing and is counted apart (`esclusi`).
* Scored like the deadline exam, without its limit of two durations an
  answer (`classify_practical`): a practical answer names a penalty's two
  bounds and the deadlines of more than one article.
* Asked of r2l, the 8B candidate, the CPT 8B and 14B after their OPD (two
  seeds each), the 14B's nx and g1 lanes and the 8B's two GRPO rounds after
  the OPD, one GPU each. Durations only: amounts and fractions are not
  changed yet.

**23-12: what the week without logins did.** Leonardo's login nodes were
closed from 16-12 at 20:21 until 23-12 at the latest
(`docs/cineca/fastlane-infrastruttura.md`). The hold of the 14B's two rounds
had not been given before the closure, so both trained to the end (six more
links each after 20:00), were packaged, and sat their round exams, the
counterfactual exam and the knowledge probe. Every job that ran ended
COMPLETED. The practical exam with one duration changed waited for the pull
and was queued on 23-12, with the 14B's two rounds added to it. The rounds'
numbers are read in the next section.

## 45. 2026-12-23: a GRPO round after the OPD teaches nothing; the CPT 14B against the candidate

**The counterfactual rounds** (section 44) hardly moved their starts. P7
gives the models after the OPD no signal any more:
* `cpt-r2l-k10-opd200-cf`: 750 steps; at the end reward 1.000, every group
  of eight answers alike, KL 0.0012 from the start.
* `cpt-r2l-k10-opd200-cfs1`: stopped by `RunGuard` at step 323, twenty steps
  in a row with every group alike; KL 0.0008.
* `cpt-m14-k10-opd200-cf`: 750 steps, reward 1.000, every group alike, KL
  0.0022.
* `cpt-m14-k10-opd200-cfs1`: 750 steps, reward 0.938 at the end, half the
  groups alike, KL 0.0009.

| model | probe | norm | devbig hyb | hybnn | practical | traps |
|---|---:|---:|---:|---:|---:|---:|
| CPT 8B + OPD 200 (the start) | 74 | 66 | 441 | 435 | 80 | 10 |
| + GRPO round (`-cf`) | 74 | 67 | 447 | 447 | 75 | 4 |
| same, seed 1 (`-cfs1`) | 74 | 65 | 443 | 442 | 78 | 7 |
| CPT 14B + OPD 200 (the start) | 74 | 66 | 441 | 442 | 88 | 13 |
| + GRPO round (`-cf`) | 75 | 65 | 444 | 445 | 87 | 13 |
| same, seed 1 (`-cfs1`) | 73 | 65 | 448 | 447 | 82 | 12 |

The rounds differ from their starts by what two seeds of one recipe differ
(the CPT 8B's OPD: 80 and 69 on the practical exam, 10 and 2 traps). The
deadline counterfactual exam gave 37 of 37 from the texts for every round,
as for their starts, and 37 of 37 controls. **Closed: a GRPO round on P7
after the OPD.** Any further reinforcement learning on these models needs
prompts they do not already answer right, such as practical questions with
an answer a program can check.

**The 14B's other lanes** (the plan of 15-12, section 42):

| | devbig hyb | hybnn | practical | traps |
|---|---:|---:|---:|---:|
| CPT 14B + OPD 200, seeds 0 and 1 | 441, 449 | 442, 451 | 88, 85 | 13, 9 |
| + absent-article prompts (`opd200nx`), seeds 0 and 1 | 440, 448 | 439, 446 | 82, 80 | 5, 7 |
| GRPO round then OPD (`g1-opd200`), seeds 0 and 1 | 440, 442 | 441, 442 | 80, 81 | 9, 7 |
| GRPO round alone (`cpt-m14-k10-g1`) | 433 | 434 | 66 | 5 |

Both fixes cost the 14B five to eight points on the practical exam and some
traps, on both seeds. The 14B keeps the plain recipe: CPT, then 200 steps of
OPD toward r2l.

**The CPT 14B against the 8B candidate** (`compare_graded.py`, baseline
`r2l-k850-g1-opd200`; only the 14B right : only the candidate right):

| | practical | devbig hyb | devbig hybnn | traps |
|---|---|---|---|---|
| seed 0 | 16:10, p = 0.33 | 6:16, p = 0.052 (lenient 3:6, p = 0.51) | 14:16, p = 0.86 | 6:4, p = 0.75 |
| seed 1 | 13:10, p = 0.68 | 7:9, p = 0.80 | 14:7, p = 0.19 (lenient 11:2, p = 0.022) | 3:5, p = 0.73 |

No difference is shown on any exam, for either seed. On deadlines and absent
articles, scored without the judge, the two are level (0:1 of 190). The 14B
holds half as much again of the statutes (probe 74 against the candidate's
50), and that does not make it better on the development exams with the
texts in hand. Answers not read yet: nothing is decided on these numbers.

**The practical exam with one duration changed** (section 44,
`plans/2026-12-16-pcf.sh`, run on 23-12): of the 145 development items, 46
have a duration that can be changed (30 in days, 10 in years, 6 in months),
99 have none. 11 are left out (retrieval did not bring the governing article
back with the duration, or the texts also stated the other value), so 35 are
scored, with 40 controls:

| | from the texts | from memory | another duration or none | controls right |
|---|---:|---:|---:|---:|
| CPT 14B, all eight lanes | 77-89% | 0 | 9-20% | 33-37/40 |
| CPT 8B, the OPD and its rounds | 69-77% | 0 | 17-20% | 30-33/40 |
| the 8B candidate | 77% | 0 | 20% | 31/40 |
| r2l | 83% | 0 | 11% | 35/40 |

**No model gives the remembered duration**, not even the ones that hold the
most statutes. Before the zero was believed, every answer counted under
"another duration or none" was read for the 14B's two seeds and the 8B
candidate (18 answers, `score_counterfactual.py --show 7 --outcome
nessuno`): a remembered duration written in another unit would have been
counted there. None is. Most cite the governing article and leave the
duration out ("soggetta alla decadenza ... stabilite dall'art. 1495", "nei
termini di cui all'articolo 378"). Two items changed a duration the question
does not ask about: art. 380-bis c.p.c., where the question names the forty
days and the answers give them; art. 73 c.cons., where the answer gives the
year and fourteen days that apply when no information was given. **Closed:
training the reading of figures against memory.** Durations are not where
the losses of sections 32 and 38 come from; those were the choice of the
article or the comma, and provisions left out. What the practical answers do
miss, at every size and in r2l too, is the figure itself, left to a
reference.

**The reasoning SFT on the 8B, dropped.** The packaging of `rs-r2l` and
`rs-cpt-r2l` (submitted on 09-12, before Leonardo's job numbers were reset)
waited from then on with the reason `Reservation`, no reservation of its own
and no dependency, and the 25 exams, judges and probes behind it with it.
The 27 jobs were cancelled on 23-12 and not queued again: the same SFT on
the CPT 14B (`rs-cpt-m14`, section 42) lost on every exam (devbig 399,
practical 78, traps 3).

**Queued on 23-12** (`plans/2026-12-23-heldout14.sh`): the held-out exams of
the CPT 14B after its OPD, both seeds: the 233 statute questions with the
note and without it, and the 70 practical ones.

## 46. 2026-12-27: the 14B recipe on the held-out, three seeds; why the 14B's soup and second CPT stalled

**Held-out** (`plans/2026-12-23-heldout14.sh`, read as totals and paired
counts only; `compare_graded.py`, baseline the 8B candidate
`ho-r2l-k850-g1-opd200`, only the model right : only the candidate right):

| | statute with the note (233) | without it | practical held-out (70) |
|---|---|---|---|
| the 8B candidate | 183 | 180 | 41 |
| r2l | 173 (5:15, p = 0.041) | 174 (8:14, p = 0.29) | 48 (7:0, p = 0.016) |
| CPT 14B + OPD, seed 0 | 178 (6:11, p = 0.33) | 178 (8:10, p = 0.82) | 47 (7:1, p = 0.070) |
| CPT 14B + OPD, seed 1 | 186 (12:9, p = 0.66) | 188 (17:9, p = 0.17) | 44 (7:4, p = 0.55) |

On the deadlines and absent articles scored without the judge, seed 1 beats
the candidate on both statute exams (9:1, p = 0.021; 8:1, p = 0.039), seed 0
does not (5:5, 5:6). On the practical held-out r2l passes the candidate, and
the 14B's seed 0 nearly does. No promotion follows: one seed in two, and
the practical held-out may favour a little every model trained on the clean
corpora (next paragraph).

**The practical held-out is not as clean as was believed.** Gabriele found
(#1697) that `law_corpus.excluded` read only `code` and `articolo`, so of a
practical item only its first article was kept out of the corpora; the other
articles of its group could keep question-like rewrites. The corpora of
every CPT and of the candidate were cleaned with that rule, so their
practical held-out scores may be a little high, and a comparison with r2l
on it is read with that in mind. The rule is fixed from now on;
the corpora are cleaned again before anything new trains on them.

**The OPD's third seed** (`cpt-m14-k10-opd200s2`): devbig 446 with the note,
443 without, practical 84, traps 6. The three seeds give 84-88 on the
practical exam, 441-451 on devbig, and 6-13 on the traps, so the 13 of seed
0 was luck.

**The 14B's soup failed again, not for memory.** The night plan of 26-12
queued the soup first and then two OPD rounds; submitting each round ran the
scratch's cleanup (`prune_merged`, the scratch at 82%), which removed the two
seeds' merged weights because no queued job carried their names, the
averaging job being `eullm-soup-<soup>`. The job then stopped on "no
config.json" (job 427534), and its packaging and exams with it. The same
mistake as the held-out exam of 26-10, whose jobs did not carry the round's
name either. Now a job that reads a round's weights under another name
leaves `<round>/hold-<who>` beside them, and the cleanup skips held weights;
the soup plan merges the seeds again, holds them, and the averaging job lets
go when the soup is written.

**The second CPT of the 14B lost six links of ten at the save that ends a
link.** Links 427893, 427896, 427898 and 427905 ended in TIMEOUT at 123
minutes, 427908 and 427910 of SIGABRT at 122 (exit 1), and each left a
checkpoint cut off while saving (`partial-checkpoint-N`); the others ended
cleanly at 94 minutes. The cause (confirmed by the shards, section 47): a link stops at `--stop-after` (90 minutes), and each
rank read that on its own clock, which starts once the process has imported
torch, seconds apart on two nodes. A rank that crossed it one step before
the others went into the save's collectives while they went into the next
step's, and all waited for the 30-minute collective timeout: 92 + 30 = 122
minutes, as the SIGABRT links show. A save all the ranks entered leaves a shard of
each of the six in the cut-off checkpoint, one they did not all enter fewer:
the check that confirms it. Each lost link cost 12 GPU-hours and up to 200
steps of training. `cpt_full.py` now takes the stop decision from all
the ranks together (one all-reduce of a number on every step), with a
two-process test. The first CPT of the 14B lost one link at the same save on
9-12, read then as a slow save, probably the same fault. `plans/2026-12-27-night.sh` reads the run's
total steps and how far it is from its logs, adds the links it lacks behind
the last, and moves its OPD behind the new last link.

## 47. 2026-12-28: the 14B ahead on the practical held-out in three seeds of three; the soups land between their seeds; what the texts given cost

**Held-out, the third seed** (`cpt-m14-k10-opd200s2`, `plans/2026-12-27-night.sh`;
totals and paired counts only, baseline the 8B candidate
`ho-r2l-k850-g1-opd200`, only the model right : only the candidate right):

| | statute with the note (233) | without it | practical held-out (70) |
|---|---|---|---|
| the 8B candidate | 183 | 180 | 41 |
| CPT 14B + OPD, seed 0 | 178 (6:11, p = 0.33) | 178 (8:10, p = 0.82) | 47 (7:1, p = 0.070) |
| CPT 14B + OPD, seed 1 | 186 (12:9, p = 0.66) | 188 (17:9, p = 0.17) | 44 (7:4, p = 0.55) |
| CPT 14B + OPD, seed 2 | 186 (13:10, p = 0.68) | 186 (15:9, p = 0.31) | 48 (8:1, p = 0.039) |

On the deadlines and absent articles scored without the judge, seed 2 beats
the candidate as seed 1 did (9:1, p = 0.021; 8:1, p = 0.039); seed 0 does not
(5:5, 5:6). On the practical held-out the recipe is ahead of the candidate in
all three seeds, 44-48 against 41, one at p < 0.05; the three are the same
70 questions, not three independent tests. On the statutes it is level. The
caveat of section 46 touches both models: both were trained on corpora
cleaned with the old rule.

**The soups land between their seeds** (M4,
`plans/2026-12-24-soup.sh`, averaged on 27-12 after the fix of section 46):

| | devbig hyb | hybnn | practical | traps | closed-book memory |
|---|---:|---:|---:|---:|---:|
| CPT 14B + OPD, seeds 0, 1, 2 | 441, 449, 446 | 442, 451, 443 | 88, 85, 84 | 13, 9, 6 | 18%, 46%, 47% |
| soup of seeds 0 and 1 | 446 | 445 | 87 | 10 | 27% |
| CPT 8B + OPD, seeds 0 and 1 | 441, 440 | 435, 439 | 80, 69 | 10, 2 | |
| soup of the two | 444 | 444 | 73 | 3 | |

The knowledge probe gives both soups 0.732 on its 422 items, where their
seeds are (0.70-0.75). On the practical exam and the traps both soups fall
between their seeds; on devbig the 8B's is 3 to 5 above both (444 against
441 and 440, 444 against 435 and 439), less than the 14B's seeds differ
from each other there. M4 is closed: the average of two seeds is a model of
their average, not a better one. The closed-book column says something of the seeds rather
than of the soup: seed 0 answers little without texts (53 answers wrong with
no doubt of 674, a doubt on every ruling), seeds 1 and 2 answer (322 and 368
wrong with no doubt), and the probe is level, so what parts the OPD's seeds
closed book is how often they answer, not what they know. The soup falls
between (116).

**The second CPT of the 14B ran to its end, and the shards confirm the cause
of section 46.** Checkpoint 3200, complete, holds 12 shards; the seven cut off
(708 to 3162) hold none, 8 KB each: no rank wrote anything, so all stopped at
the save's first collective, which is what ranks disagreeing on the stop
give. After the pull, the links that stopped did so together and saved in
43-54 s (checkpoints 4408, 4769 and 5129, after 358-361 steps each); none was
lost. The run reached step 5,136 on 28-12 and wrote its model; three links
were added by the night plan, two of them spare. Its OPD
(`cpt-m14-k10-s1-opd200`, one seed): devbig 444 and 441, practical 81, traps
10, closed-book memory 33%, near the first CPT's three OPD seeds. From its
first link to its last exam the line took 36 hours 23 minutes (29 jobs, 26-12
22:39 to 28-12 11:02), with the six links lost and the hand-made fix in the
middle: a rehearsal of C5, not C5, which runs without anyone stepping in.

**What the texts given cost on the practical exam** (queued on 28-12,
`plans/2026-12-28-retrieval.sh`). Every model answers 80-88 of the 145
practical questions, r2l and the 14B included, and the three texts retrieved
held every article an answer needs for fewer than half the items
(`score_requirements.py`, the column testi). Whether the rest is lost to the
retrieval or to the reading decides what comes next: more training on the
practical answers (M2), or the retrieval. Four ways of giving the texts,
asked the same day with the same code, on r2l, the 8B candidate and the
14B's seeds 0 and 1:

* `k3`, the three texts retrieved, as the rounds ask: asked again, so the
  others are compared with a run of the same day, and its difference from
  the round's own answers is the noise of asking twice;
* `k6`, six texts retrieved: more of the same ranking, the control for the
  two below, which also give more text;
* `exp3`, the three and up to three more: the articles their texts refer to,
  then the article after each (`legal_eval.py --expand 3`). The practical
  exam's groups are made of those same two ties (`practical.groups`), so a
  gain here is an upper bound of the gain on questions people ask;
* `need6`, the three and the needed articles retrieval missed, up to six
  records (`--needed-texts 6`): the ceiling, read from the answer key, never
  a retrieval to report as one.

And the statute exam (devbig) with `k3` and `exp3`, for what the texts added
cost where one article answers. 24 exams on one GPU each, each behind it its
own judge (rubric v3), about 20 GPU-hours; a CPU job after every judge writes
`$WORK/eval/retrieval-x/summary-<job>.out` (`retrieval_x_summary.sh`): the
requirements by program with the column testi per condition, each condition
against `k3` per model, each model against the candidate per condition.
