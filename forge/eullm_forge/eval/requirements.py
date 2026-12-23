"""The requirements of a practical answer that a program can check.

Method M1 of docs/research/metodi-2026-12.md. The judge gives a practical
answer one grade, and on 145 questions the seed noise is as large as the
effects we look for. The errors read in the answers are of a few kinds, and
three of them are a matter of record, not of judgement: each practical item
(`eullm_forge.eval.practical`) names the articles a correct answer needs
(``metadata.articoli``), the group they come from (``metadata.gruppo``), and
carries their texts at the end of its reference answer. So, for every
answer:

* ``articoli``: it cites every article the item says a correct answer needs;
* ``nel_gruppo``: it cites no article outside the item's group. About half of
  every model's wrong practical answers cite one: the neighbouring number,
  or the same number of another code among the retrieved texts
  (citation_check.py, 27-10-2026);
* ``cifre``: it gives every duration (a deadline, a penalty's bounds) that the
  reference answer gives and a needed article states, instead of leaving it
  to a reference ("nei termini di cui all'articolo 378"). Found on 23-12 in
  every model's practical answers, r2l's too (experiments log, section 45).
  An item whose reference gives no such duration has no ``cifre``
  requirement (None).

Citations are read with their code as `eullm_forge.rl.citation` reads them
(the code named after the article, else the last one named, else the
item's). An article of an act the codes do not include can be read as the
item's code and counted outside the group: the checks are read on real
answers in both directions before a count decides anything.
"""

from __future__ import annotations

REQUIREMENTS = ("articoli", "nel_gruppo", "cifre")
TEXTS = "\n\nTesti degli articoli necessari:"


def _refs(values) -> set[tuple[str, str]]:
    """``{"codice_civile:1120", ...}`` as (code, article) pairs."""
    out = set()
    for ref in values or []:
        code, _, art = str(ref).partition(":")
        if code and art:
            out.add((code, art))
    return out


def requirements(item: dict) -> dict:
    """What a practical item asks of an answer: the articles it needs, its
    group, and the durations the reference gives that a needed article states."""
    from ..rl.rewards import asserted_deadlines
    from .norm_exam import all_deadlines

    meta = item.get("metadata") or {}
    needed = _refs(meta.get("articoli"))
    group = _refs(meta.get("gruppo")) | needed
    if meta.get("code") and meta.get("articolo"):
        group.add((meta["code"], str(meta["articolo"])))
    answer, _, texts = (item.get("reference") or "").partition(TEXTS)
    return {"code": meta.get("code"), "needed": needed, "group": group,
            "figures": asserted_deadlines(answer) & all_deadlines(texts) if texts else set()}


def check(answer: str, req: dict) -> dict[str, bool | None]:
    """Each requirement met (True), missed (False), or not asked (None)."""
    from ..rl.citation import citations
    from ..rl.rewards import asserted_deadlines

    cited = {(c, a) for c, a in citations(answer or "", req["code"])}
    return {
        "articoli": (req["needed"] <= cited) if req["needed"] else None,
        "nel_gruppo": not (cited - req["group"]),
        "cifre": (req["figures"] <= asserted_deadlines(answer or ""))
        if req["figures"] else None,
    }
