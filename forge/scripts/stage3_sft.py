#!/usr/bin/env python3
"""Stage 3 on a distilled student: domain instruction pairs + identity, as LoRA.

Stage 2 leaves a continuation model — it writes Italian legal text, it does
not answer. This trains it on the pairs `generate_instructions.py` wrote from
the corpus, mixed with the identity examples, through the same code path the
pipeline uses (`eullm_forge.identity.fine_tune_identity`): prompt and padding
masked out of the loss, the chat template installed on the tokenizer and
carried into the adapter, so what the GGUF is prompted with at inference is
what it was trained on.

The adapter it writes is NOT the model. Merging it into the weights, the GGUF
and the measurement are CPU work and run on the serial partition afterwards
(leonardo/sbatch_stage3_package.slurm), not on this GPU.

    python forge/scripts/stage3_sft.py \\
        --model  $RUN/exports/merged/legal-it-4b-step12600 \\
        --pairs  $WORK/eullm_runs/stage3/instruct-pairs-v2.jsonl \\
        --out    $WORK/eullm_runs/stage3/sft-step12600

Resumable: a rerun with the same --out continues from its last checkpoint.
A rerun whose --out already holds the adapter stops at once: training
finished, and the chain's spare links must not load the model only to write
the same adapter again — perhaps while the package job is reading it.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eullm_forge.identity import IdentityConfig, fine_tune_identity  # noqa: E402


def finished_adapter(out: str | Path) -> Path | None:
    """The adapter a finished run left in ``out``, or None while training is
    still owed. `fine_tune_identity` writes it only after the last step."""
    config = Path(out) / "adapter" / "adapter_config.json"
    return config if config.is_file() and config.stat().st_size > 0 else None


def combine_pairs(sources: list[str], combined: Path) -> Path:
    """The pairs of several files in one, written by the run's first link only.

    A link that resumes trains on the file the first one wrote, not on the
    sources as they are now: a source still being appended to (the reasoning
    pairs of practical_sft.py) would otherwise give each link other data under
    the same checkpoint, and the step count would no longer match the epochs.
    Lines that do not parse (one half-written by a producer still running) are
    left out, with their count printed."""
    if combined.is_file() and combined.stat().st_size > 0:
        print(f"[stage3] pairs fixed by the first link: {combined}", flush=True)
        return combined
    combined.parent.mkdir(parents=True, exist_ok=True)
    kept = bad = 0
    tmp = combined.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for src in sources:
            with open(src, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        json.loads(line)
                    except json.JSONDecodeError:
                        bad += 1
                        continue
                    out.write(line.rstrip("\n") + "\n")
                    kept += 1
    tmp.replace(combined)
    print(f"[stage3] pairs: {kept:,} from {len(sources)} files"
          + (f", {bad} unreadable lines left out" if bad else ""), flush=True)
    return combined


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="merged HF directory of the distilled student")
    ap.add_argument("--pairs", required=True, nargs="+",
                    help="instruction pairs, JSONL; several files are trained on together")
    ap.add_argument("--out", required=True, help="checkpoints and adapter go here")
    ap.add_argument("--identity-name", default="EULLM Legal IT")
    ap.add_argument("--languages", default="it,en")
    # One pass over a few thousand pairs teaches the format; a second makes
    # it stick. More starts memorising synthetic answers word for word.
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    # Context tasks carry the passage (up to ~5,000 characters) in the prompt.
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--identity-repeat", type=int, default=20)
    ap.add_argument("--save-steps", type=int, default=100)
    # On an instruct model the chat-format rows are trained already; training
    # them again only moves what already works. On a base model they are not,
    # and without them it never learns to stop (legal-it v0.1).
    ap.add_argument("--default-system", default="",
                    help="replace the system prompt the chat template inserts when a request "
                         "has none (Ministral's is ~525 tokens of Le Chat); kept in the "
                         "adapter, the merge and the GGUF")
    ap.add_argument("--default-system-file", type=Path,
                    help="the same, read from a file")
    ap.add_argument("--no-format-tokens", action="store_true",
                    help="do not train the chat-format token rows (instruct bases)")
    args = ap.parse_args(argv)

    # A chain has spare links in case training needs them. When it did not,
    # the next link used to resume from the final checkpoint, train zero
    # steps and save the adapter again: three GPU minutes, a rewrite under a
    # package job that may be merging it, and a "link that short did no
    # work" alarm in status.sh (2026-09-30).
    done = finished_adapter(args.out)
    if done:
        print(f"[stage3] adapter already at {done.parent}: training finished, "
              "nothing left to do (move it away to train again)", flush=True)
        return 0

    pairs = args.pairs[0]
    if len(args.pairs) > 1:
        pairs = str(combine_pairs(args.pairs, Path(args.out) / "pairs-combined.jsonl"))

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = IdentityConfig(
        model_path=args.model,
        identity_name=args.identity_name,
        languages=[x.strip() for x in args.languages.split(",") if x.strip()],
        lora_rank=args.rank,
        lora_alpha=2 * args.rank,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        max_length=args.max_length,
        instruction_path=pairs,
        identity_repeat=args.identity_repeat,
        output_dir=args.out,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        save_steps=args.save_steps,
        train_format_tokens=not args.no_format_tokens,
        default_system=(args.default_system_file.read_text(encoding="utf-8").strip()
                        if args.default_system_file else args.default_system),
    )
    adapter = fine_tune_identity(config)
    print(f"[stage3] adapter {adapter}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
