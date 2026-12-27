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
* ``nel_gruppo``: it cites no article outside the item's group and the
  articles the needed articles' own texts refer to. About half of every
  model's wrong practical answers cite one: the neighbouring number, or the
  same number of another code among the retrieved texts (citation_check.py,
  27-10-2026). An article the governing text names is not one of them: art.
  135 c.c. punishes a breach "di cui all'art. 96", and an answer that says so
  cites art. 96 from the text, not from outside it (read on 24-12, where the
  first version counted those as outside the group);
* ``cifre``: it gives every duration (a deadline, a penalty's bounds) that the
  reference answer gives and a needed article states, instead of leaving it
  to a reference ("nei termini di cui all'articolo 378"). Found on 23-12 in
  every model's practical answers, r2l's too (experiments log, section 45).
  An item whose reference gives no such duration has no ``cifre``
  requirement (None).

And, as a property of the retrieval rather than of the answer, ``testi``:
whether the texts the model was given held every needed article. A model
that abstains, or cites one article of two, because retrieval brought only
one is not the model's error; the scorer counts ``articoli`` among the
answers that had their texts in hand as well. Since 24-12 legal_eval.py
records the articles given (``given_articles``, a continuation chunk under
the article it continues); for older answers they are read from the labels
in ``context``, where a continuation chunk is labelled with its code alone:
then an article not found among the labels may still have been given, and
``testi`` is unknown (None) rather than missed. An open-book answer whose
retrieval found nothing (``context`` an empty list) missed it; a closed-book
one (no ``context``) has no ``testi``.

Citations are read with their code as `eullm_forge.rl.citation` reads them
(the code named after the article, else the last one named, else the
item's). An article of an act the codes do not include can be read as the
item's code and counted outside the group: the checks are read on real
answers in both directions before a count decides anything.
"""

from __future__ import annotations

import re

REQUIREMENTS = ("articoli", "nel_gruppo", "cifre")
TEXTS = "\n\nTesti degli articoli necessari:"
_LABEL = re.compile(r"^(?P<code>[^,]+), artt?\. (?P<arts>.+)$")
_CODE_ONLY = re.compile(r"^[a-z' ]+$")
_KEY = re.compile(r"\d+(?:-[a-z]+)?")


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
    from ..rl.citation import citations
    from ..rl.rewards import asserted_deadlines
    from .norm_exam import all_deadlines

    meta = item.get("metadata") or {}
    needed = _refs(meta.get("articoli"))
    group = _refs(meta.get("gruppo")) | needed
    if meta.get("code") and meta.get("articolo"):
        group.add((meta["code"], str(meta["articolo"])))
    answer, _, texts = (item.get("reference") or "").partition(TEXTS)
    referred = set(citations(texts, meta.get("code"))) if texts else set()
    return {"code": meta.get("code"), "needed": needed, "group": group,
            "allowed": group | referred,
            "figures": asserted_deadlines(answer) & all_deadlines(texts) if texts else set()}


def context_articles(context) -> tuple[set[tuple[str, str]], bool] | None:
    """The articles of the texts a model was given, from the labels
    legal_eval.py stores (``"codice civile, art. 135"``, ``"codice civile,
    artt. 1120-1122"``), and whether some text was labelled with its code
    alone (a continuation chunk, whose article the label does not say); None
    when the row has no context (a closed-book answer)."""
    if context is None:
        return None
    out, partial = set(), False
    for lab in context:
        m = _LABEL.match(str(lab).strip())
        if not m:
            partial = partial or bool(_CODE_ONLY.match(str(lab).strip()))
            continue
        code = m["code"].strip().replace(" ", "_")
        keys = _KEY.findall(m["arts"])
        if len(keys) == 2 and keys[0].isdigit() and keys[1].isdigit() \
                and int(keys[1]) > int(keys[0]):
            if int(keys[1]) - int(keys[0]) <= 30:
                keys = [str(n) for n in range(int(keys[0]), int(keys[1]) + 1)]
            else:
                # a chunk of at most ~3,000 characters does not hold the texts of
                # more than a few dozen articles: a wider range is a list or an
                # index, and which of its articles were given is not known
                partial = True
        out.update((code, k) for k in keys)
    return out, partial


def check(answer: str, req: dict, context=None, given=None) -> dict[str, bool | None]:
    """Each requirement met (True), missed (False), or not asked (None).

    ``testi`` from ``given`` (the row's ``given_articles``, "code:article")
    when there is one, else from its ``context`` labels; None for a
    closed-book answer, and when a label without an article leaves it open.
    """
    from ..rl.citation import citations
    from ..rl.rewards import asserted_deadlines

    cited = {(c, a) for c, a in citations(answer or "", req["code"])}
    testi = None
    if req["needed"]:
        if given is not None:
            testi = req["needed"] <= _refs(given)
        elif (read := context_articles(context)) is not None:
            arts, partial = read
            testi = True if req["needed"] <= arts else (None if partial else False)
    return {
        "articoli": (req["needed"] <= cited) if req["needed"] else None,
        "nel_gruppo": not (cited - req["allowed"]),
        "cifre": (req["figures"] <= asserted_deadlines(answer or ""))
        if req["figures"] else None,
        "testi": testi,
    }
