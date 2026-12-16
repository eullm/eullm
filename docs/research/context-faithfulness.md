# Reading the retrieved text over memory: heretic and the training techniques (2026-12-07)

**The failure.** After the knowledge stage, on practical questions (facts
given, no article named) the candidate answers from its parametric memory
and overrides the right passage that retrieval put in front of it. Examples:
art. 317 c.p. cited where art. 165 governs, the wrong comma of art. 1136 c.c.
This is section 32 of `docs/legal-it-experiments.md`: 0:7 on the practical
held-out. On statute questions, where the article is named, the same
knowledge helps (15:5).

## Heretic (p-e-w/heretic)

* **What it does.** It edits weights without training. Version 1.x finds a
  residual-stream direction from the difference of means between two prompt
  sets and orthogonalizes the attention out-projection and the MLP
  down-projection against it. An Optuna search trades the target behaviour
  against KL to the original model. Version 2.x (November 2026) instead
  optimizes each weight matrix directly ("arbitrary-rank ablation"), with
  pluggable scorers.
* **Licence: AGPL-3.0-or-later** (LICENSE file; PyPI `heretic-llm` 2.1.0,
  checked 2026-12-07).
* **The repository was archived on 2026-11-28.** It gets no further fixes.
* **MoE:** support for fused-expert MoE such as Qwen3-30B-A3B is not
  confirmed.
* **Our dependency rule.** Running it by hand as a separate program on a
  copy of the weights does not make the weights AGPL: a program's output
  is not covered by the program's licence (FSF GPL FAQ). Importing it from
  Forge, vendoring it or listing it in our requirements would break the
  rule. Archived, it has no upside as a dependency anyway.
* **The idea behind it** does apply to our failure. Context-versus-memory
  behaviour has a linear handle in the residual stream:
  - Minder et al., ICLR 2025, arXiv 2411.07404: a 1-D "knob" between the
    context and prior knowledge;
  - arXiv 2610.20067: a single difference-of-means direction that
    transfers across tasks;
  - ParamMute, NeurIPS 2025, arXiv 2502.15543: suppresses the FFN layers
    tied to unfaithful answers.
  If we try it, we reimplement difference-of-means ablation ourselves (about
  50 lines, Arditi et al., arXiv 2406.11717) or use MIT libraries (repeng,
  steering-vectors). An ablation baked into the weights survives GGUF; a
  steering vector at inference needs engine support. It is fragile across
  later GRPO and OPD stages, and it is to be judged on our exams, not on KL.

## Techniques, by how directly they address the failure

1. **Counterfactual passages in training.**
   - Context-DPO (ACL Findings 2025, arXiv 2412.15280): +35% to +280%
     context faithfulness on 7B models.
   - CANOE / Dual-GRPO (AAAI 2026, arXiv 2505.16483): rule-based rewards,
     and removing the counterfactual contexts cost 5 points.
   - Knowledgeable-R1 (ICLR 2026, arXiv 2506.05154, MIT): rollouts paired
     with and without retrieval.

   For us: retrieved passages with the article, comma or penalty changed,
   and the answer required to follow the passage. We would add exact
   citation and abstention rewards to the GRPO we already run, with a term
   against copying spans verbatim, which CANOE saw the model learn.
2. **OPD aimed at repairing context following.** Thinking Machines'
   on-policy distillation report: knowledge mid-training dropped IFEval
   from 85% to 45%, and OPD from the pre-training model on chat prompts
   brought it back to 83%, keeping the new knowledge. For us: the student's
   own pre-knowledge start, or a teacher given the gold passage, on
   open-book practical prompts. TRL (Apache-2.0) has GKD and related
   trainers.
3. **Trust-Align** (ICLR 2025, arXiv 2409.11242): grounded citation and
   correct refusal. Its repository shows no licence: reimplement, do not
   copy.
4. **The knowledge stage itself.**
   - Context-parametric inversion (ICLR 2025, arXiv 2410.10796):
     fine-tuning on examples answerable from memory lowers reliance on the
     context.
   - What to test: scales below 0.5, open-book examples mixed into the
     knowledge stage, a TIES/DARE merge of the knowledge and open-book
     adapters with PEFT (Apache-2.0; mergekit is LGPL again, so not it).
5. **Decoding** (AdaCAD, NAACL 2025): no training, about twice the decode
   cost, and it must be written into our engine. Useful as a measure of how
   much decoding alone recovers.
6. **RAFT with distractors** (arXiv 2403.10131). Its share of examples
   without the oracle passage teaches memorizing, the opposite of what we
   need: oracle always present, or no-oracle examples that abstain.

## What follows for us

The first experiment is item 1: counterfactual legal passages and
conflict-aware rewards in our own GRPO. It targets the diagnosed failure,
fits the stack and the 1-3 A100 jobs we run, and keeps the licences clean
because we write it. Item 2 is the second, cheaper still, on the OPD we
already run.

**Queued on 2026-12-16** (`plans/2026-12-16-cf.sh`, experiments log
section 44). Item 1 covers deadlines only. The changed prompts are written by
`make_counterfactual_prompts.py` and scored by the `termine_cf` reward. The
GRPO round runs on the CPT 8B and the CPT 14B after their OPD. A
counterfactual exam, on articles the round never sees, measures each model
before and after.

**What it measured, the same day.** Before any training the 8B candidate,
the CPT 8B and the CPT 14B gave the texts' deadline 37 times in 37: asked
"Quale termine prevede l'art. N", with the article named and one deadline
in it, the models copy the text. The deadline rows give the round no
signal. The failure is on practical questions, where no article is named,
so the change moved there: the practical exam's own retrieval, one
duration changed in the texts it returns (`make_practical_cf.py`,
experiments log section 44).
