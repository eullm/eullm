"""Knowledge distillation module — transfers knowledge from teacher to student.

Implements the distillation phase of the Minitron compression pipeline.
The teacher (original large model) guides the student (pruned model)
to recover quality lost during pruning.

This is the most compute-intensive phase: requires both teacher and student
in VRAM simultaneously, plus activations. Typically needs multi-GPU setup
and runs for days with billions of tokens.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# The dataset `run_distillation` falls back to when none is requested, and the
# config it needs. Kept together because the name alone does not load.
WIKITEXT_DEFAULT = "wikitext"
WIKITEXT_DEFAULT_CONFIG = "wikitext-2-raw-v1"


@dataclass
class DistillConfig:
    """Configuration for knowledge distillation.

    Attributes:
        teacher_model: Path or HF ID of the teacher (large) model.
        student_model: Path to the student (pruned) model.
        output_dir: Directory to save the distilled student.
        temperature: Softmax temperature for KD loss (higher = softer distributions).
        alpha: Weight for KD loss vs task loss (1.0 = pure KD, 0.0 = pure task).
        num_epochs: Training epochs.
        batch_size: Per-device batch size.
        learning_rate: Learning rate for the student.
        dataset: Domain-specific dataset name or path for distillation.
        max_tokens: Maximum tokens to train on (budget).
        gradient_accumulation_steps: Gradient accumulation for effective batch size.
    """

    teacher_model: str = ""
    student_model: str = ""
    output_dir: str = ""
    temperature: float = 2.0
    alpha: float = 0.5
    num_epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 1e-4
    dataset: str = ""
    max_tokens: int = 50_000_000_000  # 50B tokens default
    gradient_accumulation_steps: int = 8


def estimate_distillation_cost(
    teacher_params_b: float,
    student_params_b: float,
    num_tokens_b: float,
    gpu_cost_per_hour: float = 2.50,
) -> dict[str, float]:
    """Estimate GPU hours and cost for distillation.

    Rule of thumb: ~6 tokens/second per A100 for a 14B teacher + 7B student.
    Scales roughly linearly with total parameters and token count.

    Args:
        teacher_params_b: Teacher model parameters in billions.
        student_params_b: Student model parameters in billions.
        num_tokens_b: Training tokens in billions.
        gpu_cost_per_hour: Cost per GPU-hour (default: $2.50 for A100).

    Returns:
        Dict with 'gpu_hours', 'num_gpus', 'wall_hours', 'estimated_cost'.
    """
    total_params = teacher_params_b + student_params_b
    # Rough estimate: tokens per second per GPU decreases with model size
    tokens_per_second_per_gpu = max(1.0, 20.0 / total_params)
    total_tokens = num_tokens_b * 1e9

    total_gpu_seconds = total_tokens / tokens_per_second_per_gpu
    total_gpu_hours = total_gpu_seconds / 3600

    # Estimate required GPUs based on VRAM needs
    # ~2GB per billion params for FP16, need both teacher and student
    vram_needed_gb = total_params * 2.0 * 1.3  # 1.3x overhead for activations
    num_gpus = max(1, int(vram_needed_gb / 80) + 1)  # A100 80GB

    wall_hours = total_gpu_hours / num_gpus
    estimated_cost = total_gpu_hours * gpu_cost_per_hour

    return {
        "gpu_hours": round(total_gpu_hours, 1),
        "num_gpus": num_gpus,
        "wall_hours": round(wall_hours, 1),
        "estimated_cost": round(estimated_cost, 2),
    }


def _check_dependencies() -> None:
    """Check that required dependencies are available."""
    try:
        import torch
    except ImportError as e:
        raise RuntimeError("PyTorch is required. Install with: pip install torch") from e
    try:
        import transformers  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "transformers is required. Install with: pip install transformers") from e
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for distillation. No CUDA device found. "
            "Distillation needs teacher + student in VRAM simultaneously."
        )


def _load_distillation_dataset(
    dataset_name: str,
    tokenizer: object,
    max_length: int = 2048,
    max_samples: int | None = None,
) -> object:
    """Load and tokenize dataset for distillation.

    Args:
        dataset_name: HuggingFace dataset name or local path.
        tokenizer: HuggingFace tokenizer.
        max_length: Maximum sequence length.
        max_samples: Maximum number of samples (None = all).

    Returns:
        Tokenized dataset ready for training.
    """
    from datasets import load_dataset

    if Path(dataset_name).exists():
        ext = Path(dataset_name).suffix.lower()
        loader = "json" if ext in (".jsonl", ".json") else "text"
        ds = load_dataset(loader, data_files=dataset_name, split="train")
    elif dataset_name == WIKITEXT_DEFAULT:
        # The project default, and it cannot load from the bare name: wikitext
        # declares four configs (wikitext-2/103, raw and not) and marks none of
        # them default, so load_dataset("wikitext") raises asking which one.
        #
        # It used to work only by accident. The fallback removed alongside this
        # branch caught that error and reloaded with the config name, so the
        # default path never went through the line above — it went through the
        # rescue. Removing the rescue without naming the config here left
        # `run_distillation` unable to start without an explicit --dataset,
        # since it passes `config.dataset or "wikitext"`.
        ds = load_dataset(WIKITEXT_DEFAULT, WIKITEXT_DEFAULT_CONFIG, split="train")
    else:
        try:
            ds = load_dataset(dataset_name, split="train")
        except Exception as exc:
            raise RuntimeError(
                f"Could not load distillation dataset '{dataset_name}': {exc}. "
                "Check the name/path, `huggingface-cli login`, and that compute "
                "nodes can reach the network (Leonardo compute nodes cannot). "
                "Refusing to train on a fallback dataset silently."
            ) from exc

    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt",
        )

    ds = ds.filter(lambda x: len(x.get("text", "").strip()) > 0)
    ds = ds.map(tokenize_fn, batched=True, remove_columns=ds.column_names)
    ds.set_format("torch")

    return ds


class DistillationTrainer:
    """Knowledge distillation trainer.

    Handles the training loop with KD loss: combining teacher soft targets
    with hard label cross-entropy loss.
    """

    def __init__(
        self,
        teacher,
        student,
        tokenizer,
        config: DistillConfig,
    ):
        import torch

        self.teacher = teacher
        self.student = student
        self.tokenizer = tokenizer
        self.config = config
        self.device = next(student.parameters()).device

        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False

        self.optimizer = torch.optim.AdamW(
            student.parameters(),
            lr=config.learning_rate,
            weight_decay=0.01,
        )

    def kd_loss(self, student_logits, teacher_logits, labels):
        """Compute knowledge distillation loss.

        Combines KL divergence (soft targets) with cross-entropy (hard
        targets), both over the positions `labels` does not mark -100, so the
        padding the loader adds is not part of either.
        """
        import torch.nn.functional as F

        T = self.config.temperature
        alpha = self.config.alpha

        keep = labels != -100
        n = int(keep.sum())
        if n == 0:
            return student_logits.sum() * 0.0        # a zero with the graph

        # Soft target loss (KL divergence)
        student_soft = F.log_softmax(student_logits / T, dim=-1)
        teacher_soft = F.softmax(teacher_logits / T, dim=-1)
        # batchmean over every position, so scale back to the kept ones
        kd_loss = F.kl_div(student_soft, teacher_soft, reduction="none").sum(-1)
        kd_loss = (kd_loss * keep).sum() / n * (T * T)

        # Hard target loss (cross-entropy)
        ce_loss = F.cross_entropy(
            student_logits.view(-1, student_logits.size(-1)),
            labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        ) / n

        return alpha * kd_loss + (1 - alpha) * ce_loss

    def train_step(self, batch: dict) -> float:
        """Run a single training step.

        Returns:
            Loss value.
        """
        import torch

        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)

        # Teacher forward pass (no grad)
        with torch.no_grad():
            teacher_outputs = self.teacher(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            teacher_logits = teacher_outputs.logits

        # Student forward pass
        student_outputs = self.student(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        student_logits = student_outputs.logits

        # Labels are shifted input_ids, and the padding is masked out of them.
        #
        # The loader pads every sample to max_length, so without this the
        # loss was computed over mostly padding: measured on a batch of an
        # 8-token and a 40-token document at length 64, 63.5% of the labels
        # were PAD and ignore_index=-100 fired on none of them, because
        # nothing ever set one. A token changed at a position attention_mask
        # says to ignore moved the loss, which is the definition of a loss
        # reading the padding. scripts/distill.py, the stage-2 trainer that
        # actually runs, masks the same way.
        labels = input_ids[:, 1:].contiguous()
        keep = attention_mask[:, 1:].bool()
        labels = labels.masked_fill(~keep, -100)
        student_logits = student_logits[:, :-1, :].contiguous()
        teacher_logits = teacher_logits[:, :-1, :].contiguous()

        loss = self.kd_loss(student_logits, teacher_logits, labels)

        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()

        return loss.item()


def distill(config: DistillConfig) -> str:
    """Run knowledge distillation from teacher to student model.

    Pipeline:
    1. Load teacher model (frozen, FP16/BF16)
    2. Load student model (trainable)
    3. For each batch of domain tokens:
       a. Forward pass through teacher -> soft logits
       b. Forward pass through student -> student logits
       c. Compute KD loss: alpha * KL_div(student, teacher/T) + (1-alpha) * CE_loss
       d. Backprop and update student weights
    4. Save distilled student checkpoint

    GPU requirements:
    - Teacher (14B FP16): ~28GB VRAM
    - Student (7B FP16):  ~14GB VRAM
    - Activations + optimizer: ~20-40GB
    - Total: ~62-82GB -> needs 1-2x A100 80GB for 14B->7B
    - For 70B->14B: needs 4-8x A100 80GB

    Args:
        config: Distillation configuration.

    Returns:
        Path to the distilled student model.
    """
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _check_dependencies()

    if not config.teacher_model:
        raise ValueError("teacher_model is required for distillation")
    if not config.student_model:
        raise ValueError("student_model is required for distillation")

    logger.info("Starting knowledge distillation")
    logger.info("  Teacher: %s", config.teacher_model)
    logger.info("  Student: %s", config.student_model)
    logger.info("  Dataset: %s", config.dataset)
    logger.info("  Temperature: %.1f, Alpha: %.1f", config.temperature, config.alpha)
    logger.info("  Max tokens: %s", f"{config.max_tokens:,}")

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.teacher_model, trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load teacher (frozen)
    logger.info("Loading teacher model...")
    teacher = AutoModelForCausalLM.from_pretrained(
        config.teacher_model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    # Load student (trainable)
    logger.info("Loading student model...")
    student = AutoModelForCausalLM.from_pretrained(
        config.student_model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    # Load dataset
    logger.info("Loading distillation dataset: %s", config.dataset or WIKITEXT_DEFAULT)
    dataset = _load_distillation_dataset(
        config.dataset or WIKITEXT_DEFAULT,
        tokenizer,
    )
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)

    # Train
    trainer = DistillationTrainer(teacher, student, tokenizer, config)
    global_step = 0
    tokens_seen = 0

    for epoch in range(config.num_epochs):
        logger.info("Epoch %d/%d", epoch + 1, config.num_epochs)
        epoch_loss = 0.0
        num_steps = 0

        for batch in dataloader:
            loss = trainer.train_step(batch)
            epoch_loss += loss
            num_steps += 1
            global_step += 1
            tokens_seen += config.batch_size * batch["input_ids"].shape[1]

            if global_step % 100 == 0:
                avg_loss = epoch_loss / num_steps
                logger.info(
                    "  Step %d | Loss: %.4f | Tokens: %s",
                    global_step, avg_loss, f"{tokens_seen:,}",
                )

            if tokens_seen >= config.max_tokens:
                logger.info("Reached max_tokens budget (%s)", f"{config.max_tokens:,}")
                break

        avg_loss = epoch_loss / max(num_steps, 1)
        logger.info("  Epoch %d complete. Avg loss: %.4f", epoch + 1, avg_loss)

        if tokens_seen >= config.max_tokens:
            break

    # Save distilled student
    logger.info("Saving distilled student to: %s", output_dir)
    student.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    logger.info("Knowledge distillation complete.")
    return str(output_dir)


def build_teacher_max_memory(
    num_gpus: int,
    student_gpu_index: int = 0,
    teacher_gib_per_gpu: int = 58,
    teacher_gib_on_student_gpu: int = 8,
) -> dict[int, str]:
    """Build the accelerate ``max_memory`` map for a sharded frozen teacher.

    When teacher and student run in the same process on a multi-GPU node
    (e.g. Leonardo Booster: 4x A100 64 GB, where no single GPU fits a
    32B BF16 teacher), the teacher is sharded with ``device_map="auto"``
    and this map caps how much of each GPU it may occupy — leaving the
    student's GPU almost entirely to the student, its optimizer state,
    and activations.

    Args:
        num_gpus: Number of visible CUDA devices (must be >= 2 — on a
            single GPU there is nothing to shard).
        student_gpu_index: Index of the GPU that hosts the student.
        teacher_gib_per_gpu: Teacher budget (GiB) on every other GPU.
        teacher_gib_on_student_gpu: Teacher budget (GiB) on the
            student's GPU.

    Returns:
        ``{gpu_index: "NGiB"}`` suitable for
        ``AutoModelForCausalLM.from_pretrained(..., max_memory=...)``.
    """
    if num_gpus < 2:
        raise ValueError(f"sharding needs >= 2 GPUs, got {num_gpus}")
    if not 0 <= student_gpu_index < num_gpus:
        raise ValueError(
            f"student_gpu_index {student_gpu_index} out of range for {num_gpus} GPUs"
        )
    return {
        i: (
            f"{teacher_gib_on_student_gpu}GiB"
            if i == student_gpu_index
            else f"{teacher_gib_per_gpu}GiB"
        )
        for i in range(num_gpus)
    }


def build_teacher_split_memory(
    num_gpus: int,
    teacher_gpus,
    teacher_gib_per_gpu: int = 58,
) -> dict[int, str]:
    """Build the ``max_memory`` map for a split node — ADR-001 design B.

    Where :func:`build_teacher_max_memory` lets the teacher spill a shard onto
    the student's GPU, this one draws a hard line: the teacher gets whole GPUs
    and the rest of the node is untouched by it. That is the point of design
    B. Co-hosting is what forced the teacher to 8-bit in v1.0 — a shard and a
    student and its optimizer state and its activations all had to fit in one
    64 GB card — and giving the teacher two cards to itself is what buys BF16
    back without ZeRO-3 and without a cache.

    A GPU the teacher may not touch is given ``"0GiB"`` rather than being left
    out of the map: accelerate treats an absent device as unconstrained, so an
    omission would silently hand the teacher the whole node and reproduce the
    problem this exists to remove.

    Args:
        num_gpus: Number of visible CUDA devices.
        teacher_gpus: Indices the teacher may occupy, e.g. ``[0, 1]``.
        teacher_gib_per_gpu: Budget (GiB) on each of those.

    Returns:
        ``{gpu_index: "NGiB"}`` for ``from_pretrained(..., max_memory=...)``.

    Raises:
        ValueError: if the split leaves the student no GPU, names a device
            that does not exist, or repeats one.
    """
    if num_gpus < 2:
        raise ValueError(f"a split node needs >= 2 GPUs, got {num_gpus}")
    wanted = list(teacher_gpus)
    if not wanted:
        raise ValueError("teacher_gpus is empty — the teacher needs a GPU")
    if len(set(wanted)) != len(wanted):
        raise ValueError(f"teacher_gpus repeats a device: {wanted}")
    for i in wanted:
        if not 0 <= i < num_gpus:
            raise ValueError(
                f"teacher_gpus {i} out of range for {num_gpus} GPUs"
            )
    if len(wanted) >= num_gpus:
        raise ValueError(
            f"teacher_gpus {wanted} takes every GPU of {num_gpus} — "
            "design B needs at least one left for the student"
        )
    return {
        i: (f"{teacher_gib_per_gpu}GiB" if i in wanted else "0GiB")
        for i in range(num_gpus)
    }
