"""What a model knows of the statutes, read off its probabilities, not its answers.

The closed book (`closed_book`) asks a question and scores the answer, so it
measures knowledge and behaviour together: on 2026-12-12 the 8B candidate,
trained to check every premise against the texts it is given, answered
"non mi risulta che esista" to almost every real article asked with no text,
and its 7% on the memory kinds could not say whether the knowledge was gone
or only never used. This probe asks nothing. For each memory item of the
closed-book suite it writes the fact as a sentence and compares the
log-probability the model gives the true ending with that of three endings
taken from other items of the same kind (another article's heading, number,
penalty or deadline): the item is known when the true ending is the most
probable. Chance is one in four. The same items and the same distractors for
every model, so base, tuned and continued-pretrained models compare directly.

Four kinds, from the suite's own items:

* ``rubrica``: the heading of art. N (``rubrica_da_numero`` and the real
  articles of ``esiste_vera``); distractors from the same code;
* ``numero``: the article that carries a heading (``numero_da_rubrica``);
  distractors from the same code;
* ``pena``: the maximum penalty of an offence; ``termine``: the deadline an
  article states; distractors from every code.

Two readings, as in common use: ``acc`` compares the summed log-probability
of each ending, ``acc_norm`` the log-probability per byte, which does not
favour the shorter ending. The prompts here are the probe's own and, like
the suite's, must not be used to write training data.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass, field

from .norm_exam import CODE_LABELS

PROBE_KINDS = ("rubrica", "numero", "pena", "termine")
_QUOTED = re.compile(r"«(.+?)»")


@dataclass
class Probe:
    """One fact as a prompt and its possible endings, the true one first."""

    id: str
    kind: str
    code: str
    prompt: str
    options: list[str] = field(default_factory=list)


def _art_ref(question: str, lead: str) -> str | None:
    """"l'art. N del codice ..." out of a suite question that starts with ``lead``."""
    if not question.startswith(lead):
        return None
    ref = question[len(lead):].rstrip(" ?")
    return ref if ref.startswith("l'art.") else None


def _facts(items: list[dict]) -> list[tuple[str, str, str, str, str]]:
    """(id, kind, code, prompt, true ending) of every item the probe can ask."""
    out = []
    for it in items:
        meta = it.get("metadata") or {}
        tipo, code, n = meta.get("tipo"), meta.get("code", ""), str(meta.get("articolo", ""))
        kw = (it.get("keywords") or [""])[0]
        q = it.get("question", "")
        if code not in CODE_LABELS or not kw:
            continue
        of, in_ = CODE_LABELS[code]
        if tipo in ("rubrica_da_numero", "esiste_vera"):
            out.append((it["id"], "rubrica", code,
                        f"L'art. {n} {of} ha per rubrica «", f"{kw}»"))
        elif tipo == "numero_da_rubrica":
            m = _QUOTED.search(q)
            if m:
                out.append((it["id"], "numero", code,
                            f"La materia «{m.group(1)}» è disciplinata {in_} dall'art.", f" {kw}."))
        elif tipo == "pena":
            ref = _art_ref(q, "Quale pena prevede ")
            if ref:
                out.append((it["id"], "pena", code,
                            f"Il reato previsto dall{ref[1:]} è punito con una pena massima di",
                            f" {kw}."))
        elif tipo == "termine":
            ref = _art_ref(q, "Quale termine prevede ")
            if ref:
                out.append((it["id"], "termine", code,
                            f"Il termine previsto dall{ref[1:]} è di", f" {kw}."))
    return out


def build_probes(items: list[dict], n_distractors: int = 3, seed: int = 0) -> list[Probe]:
    """The probes of a closed-book suite (its items as dicts), distractors drawn once.

    The draw depends only on the item's id and ``seed``, so a model probed
    alone sees the same distractors as one probed with the whole suite.
    An item with no ending left to compare with is left out.
    """
    facts = _facts(items)
    pool: dict[tuple[str, str], list[str]] = defaultdict(list)
    for _, kind, code, _, true in facts:
        key = (kind, code if kind in ("rubrica", "numero") else "")
        if true.lower() not in {p.lower() for p in pool[key]}:
            pool[key].append(true)
    probes = []
    for pid, kind, code, prompt, true in facts:
        key = (kind, code if kind in ("rubrica", "numero") else "")
        others = sorted(p for p in pool[key] if p.lower() != true.lower())
        if not others:
            continue
        rng = random.Random(f"{seed}:{pid}")
        picked = rng.sample(others, min(n_distractors, len(others)))
        probes.append(Probe(pid, kind, code, prompt, [true, *picked]))
    return probes


def verdicts(sums: list[float], nbytes: list[int]) -> tuple[bool, bool]:
    """(acc, acc_norm) of one probe: whether the true ending (index 0) is
    strictly the most probable, summed and per byte; a tie is not knowing."""
    norm = [s / max(b, 1) for s, b in zip(sums, nbytes, strict=True)]
    return (all(sums[0] > s for s in sums[1:]), all(norm[0] > s for s in norm[1:]))


def summarize(probes: list[Probe], results: dict[str, tuple[bool, bool]]) -> list[dict]:
    """One row per kind and one for all of them: n, acc, acc_norm, chance."""
    rows = []
    for kind in (*PROBE_KINDS, "all"):
        ps = [p for p in probes if p.id in results and (kind == "all" or p.kind == kind)]
        if not ps:
            continue
        n = len(ps)
        rows.append({"kind": kind, "n": n,
                     "acc": sum(results[p.id][0] for p in ps) / n,
                     "acc_norm": sum(results[p.id][1] for p in ps) / n,
                     "chance": sum(1 / len(p.options) for p in ps) / n})
    return rows
