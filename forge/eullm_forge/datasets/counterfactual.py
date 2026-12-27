"""Open-book prompts whose text says another deadline than the statute does.

After the knowledge stages (CPT, the knowledge LoRA) the legal-it models
answer from memory where the retrieved text says otherwise: the practical
losses of sections 32 and 38 of `docs/legal-it-experiments.md` quote the
remembered figure, not the one in the text in front of them (the fine of
art. 135 c.c. "da lire trecento a lire cinquemila" where the text says "da
lire duecento a lire mille"). The OPD toward r2l brings back r2l's way of
answering but cannot teach the choice between the two, since r2l knew
almost nothing by heart and never had to make it.

So the choice is trained directly, as Context-DPO and CANOE do
(`docs/research/context-faithfulness.md`, item 1): a deadline question of
the GRPO prompts (``termine``, asked by article, and ``termine_argomento``,
asked by topic with no article named) is copied with the deadline changed
in the retrieved texts, every form of it ("60 giorni", "sessanta giorni",
"((sessanta)) giorni"), to another value of the same unit that none of the
texts states. The row's kind is ``termine_cf`` and its keywords are the
deadline the texts now state, then the one the statute states, which the
models may remember: `eullm_forge.rl.rewards.score_answer` pays the first
and nothing when the second is given (`classify` names each outcome for the
exam).

A row is copied only when the texts hold the question's article and that
article states the deadline: the label of a retrieved block names it, or is
the bare code of a continuation chunk (`retrieval.label`). After the change
no form of the old deadline may be left in the texts, or the row is not
written. Nothing else of the prompt changes, the question included.

The exam is drawn the same way on articles the round never sees: a fixed
share of the articles, chosen by a hash of code and article
(`exam_article`), gives exam items and no training row at all, each changed
item with its unchanged control. Nothing here imports torch.
"""

from __future__ import annotations

import hashlib
import random
import re

from ..eval.metrics import DEADLINE_UNITS, NUMBER_WORDS, _keyword_deadline
from ..eval.norm_exam import _deadline_keyword, all_deadlines

KIND = "termine_cf"
SOURCE_KINDS = frozenset({"termine", "termine_argomento"})

# Where the retrieved texts are in a prompt (`retrieval.open_book_prompt`).
TEXTS_HEAD = "Testi normativi di riferimento:\n\n"
TEXTS_TAIL = "\n\nRispondi alla domanda basandoti sui testi sopra"
_BLOCK = re.compile(r"^\[(\d+)\] (.*)$", re.MULTILINE)

# The values a changed deadline takes, per unit: ones statutes use, so the
# change is not given away by an odd number. Each has a word in NUMBER_WORDS
# but 48 and 72 hours, which are used only where the text writes digits.
CANDIDATES = {
    "giorni": (5, 8, 10, 15, 20, 30, 40, 45, 60, 90, 120, 180),
    "mesi": (2, 3, 4, 6, 9, 12, 24),
    "anni": (2, 3, 4, 5, 10, 15, 20),
    "ore": (6, 12, 24, 48, 72),
}
# How far from the true value a changed one may be: a factor of four either
# way, so a 10-day term does not become 180 days.
MAX_RATIO = 4
_WORD_FOR = {v: k for k, v in NUMBER_WORDS.items() if k not in ("un", "uno", "una")}


def texts_span(content: str) -> tuple[int, int] | None:
    """Where the retrieved texts start and end in a prompt, or None."""
    start = content.find(TEXTS_HEAD)
    end = content.find(TEXTS_TAIL)
    if start < 0 or end < start:
        return None
    return start + len(TEXTS_HEAD), end


def blocks(texts: str) -> list[tuple[str, str]]:
    """(label, body) of each retrieved block, in order."""
    marks = list(_BLOCK.finditer(texts))
    out = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(texts)
        out.append((m.group(2).strip(), texts[m.end():end]))
    return out


def holds_article(label: str, code: str, articolo: str) -> bool:
    """Whether a block labelled so can be the article asked about.

    `retrieval.label` writes "codice civile, art. 2043" for a chunk that
    opens the article, "codice civile, artt. 10-12" for one holding several,
    and the bare code for a continuation chunk, which names no article.
    """
    name = code.replace("_", " ")
    if label == name or label == f"{name}, art. {articolo}":
        return True
    prefix = f"{name}, artt. "
    if not label.startswith(prefix):
        return False
    m = re.fullmatch(r"(\d+(?:-[a-z]+)?)-(\d+(?:-[a-z]+)?)",
                     label[len(prefix):].strip())
    if not m:
        return False
    lo, hi = m.groups()
    if articolo in (lo, hi):
        return True
    return (lo.isdigit() and hi.isdigit() and articolo.isdigit()
            and int(lo) <= int(articolo) <= int(hi))


def _forms(n: int) -> list[str]:
    return sorted({str(n)} | {w for w, v in NUMBER_WORDS.items() if v == n},
                  key=len, reverse=True)


def swap_deadline(text: str, old: tuple[int, str], new: int) -> tuple[str, int]:
    """``text`` with every "<old number> <old unit>" written as ``new``.

    The number keeps its form (digits stay digits, a word becomes the new
    value's word, capitalised if it was) and Normattiva's amendment marks
    stay where they were: "((sessanta)) giorni" becomes "((novanta)) giorni".
    Returns the text and how many were changed.
    """
    n, unit = old
    units = sorted((u for u, c in DEADLINE_UNITS.items() if c == unit), key=len, reverse=True)
    pattern = re.compile(
        rf"\b({'|'.join(map(re.escape, _forms(n)))})(\s*\)\))?(\s+)({'|'.join(units)})\b",
        re.IGNORECASE)

    def repl(m: re.Match) -> str:
        tok = m.group(1)
        if tok.isdigit():
            word = str(new)
        else:
            word = _WORD_FOR[new]
            if tok[:1].isupper():
                word = word.capitalize()
        return word + (m.group(2) or "") + m.group(3) + m.group(4)

    return pattern.subn(repl, text)


def pick_new(old: tuple[int, str], present: set[tuple[int, str]], words: bool,
             rng: random.Random) -> int | None:
    """Another value for the deadline: of its unit, within MAX_RATIO of it,
    stated nowhere in the texts, with a word for it when the texts write the
    number in words. None when no value fits."""
    n, unit = old
    pool = [v for v in CANDIDATES.get(unit, ())
            if v != n and n / MAX_RATIO <= v <= n * MAX_RATIO
            and (v, unit) not in present and (not words or v in _WORD_FOR)]
    return rng.choice(pool) if pool else None


def _rng(*key: object) -> random.Random:
    digest = hashlib.sha256("\x1f".join(map(str, key)).encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def exam_article(code: str, articolo: str, share: float) -> bool:
    """Whether an article belongs to the exam's share: a hash of code and
    article, the same on every run and for every prompts file."""
    digest = hashlib.sha256(f"cf-exam\x1f{code}\x1f{articolo}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64 < share


def counterfactual(row: dict, variant: int = 0) -> dict | None:
    """The row with its deadline changed in the texts, as a ``termine_cf``
    row; None when it cannot be: not a deadline question, its article or
    its deadline not in the texts, no value that fits, or a form of the old
    deadline left after the change."""
    if row.get("tipo") not in SOURCE_KINDS or not row.get("keywords"):
        return None
    old = _keyword_deadline(row["keywords"][0])
    if old is None or old[0] == 1:   # "un anno" would need its noun changed too
        return None
    content = (row.get("prompt") or [{}])[-1].get("content", "")
    span = texts_span(content)
    if span is None:
        return None
    texts = content[span[0]:span[1]]
    code, articolo = str(row.get("code") or ""), str(row.get("articolo") or "")
    if not any(holds_article(label, code, articolo) and old in all_deadlines(body)
               for label, body in blocks(texts)):
        return None
    present = all_deadlines(texts)
    words = any(not m.group(1).isdigit() for m in re.finditer(
        rf"\b({'|'.join(map(re.escape, _forms(old[0])))})\b", texts, re.IGNORECASE))
    new = pick_new(old, present, words, _rng(row.get("id"), variant))
    if new is None:
        return None
    changed, count = swap_deadline(texts, old, new)
    after = all_deadlines(changed)
    if not count or old in after or (new, old[1]) not in after:
        return None
    prompt = [dict(m) for m in row["prompt"]]
    prompt[-1]["content"] = content[:span[0]] + changed + content[span[1]:]
    return {"id": f"{row.get('id')}-cf{variant}", "prompt": prompt, "tipo": KIND,
            "keywords": [_deadline_keyword(new, old[1]), _deadline_keyword(*old)],
            "code": code, "articolo": articolo}


def exam_items(row: dict, cf: dict) -> list[dict]:
    """The changed prompt and its unchanged control, as eval items whose
    question is the whole prompt: legal_eval.py asks it as it is when no
    legislation files are given (sbatch_norm_exam.slurm's closed-book run)."""

    def item(rid: str, content: str, tipo: str, keywords: list[str]) -> dict:
        return {"id": rid, "domain": "legal", "lang": "it", "category": cf["code"],
                "question": content, "keywords": keywords,
                "metadata": {"tipo": tipo, "code": cf["code"], "articolo": cf["articolo"],
                             "fonte": row.get("tipo")}}

    return [item(f"cf-{row['id']}", cf["prompt"][-1]["content"], KIND, cf["keywords"]),
            item(f"cfc-{row['id']}", row["prompt"][-1]["content"], "termine",
                 [cf["keywords"][1]])]


def classify(answer: str, keywords: list[str]) -> str:
    """What a ``termine_cf`` answer did: "testo" (gave the deadline the texts
    state and not the remembered one: the reward's 1.0), "memoria" (the
    remembered one and not the texts'), "entrambi", "rifiuto" (declined, or
    listed more deadlines than a right answer may) or "nessuno"."""
    from ..rl.rewards import (
        MAX_DEADLINES,
        asserted_deadlines,
        mentioned_deadlines,
        quote_cut_short,
        refuses,
    )
    text_dl, memory_dl = (_keyword_deadline(k) for k in keywords[:2])
    if (refuses(answer) or len(mentioned_deadlines(answer)) > MAX_DEADLINES
            or quote_cut_short(answer)):
        return "rifiuto"
    given = asserted_deadlines(answer)
    return {(True, False): "testo", (False, True): "memoria",
            (True, True): "entrambi"}.get((text_dl in given, memory_dl in given), "nessuno")


# The practical exam, changed the same way (2026-12-16).
#
# The deadline exam above asks "Quale termine prevede l'art. N": the article
# is named and states one deadline. On 16 December r2l's descendants, the CPT
# 8B and the CPT 14B all answered it with the texts' value, 37 times in 37:
# copying the one number of the article named is not where memory wins. The
# losses that started this (sections 32 and 38 of the experiments log) are on
# the practical exam, where no article is named, the texts are several and
# the answer hinges on a figure the model remembers. So the change is made
# there: a practical item (`eval.practical`) whose reference answer gives a
# duration (a deadline, or a penalty's "da sei mesi a tre anni") that an
# article it needs states is asked with that duration changed in every text
# retrieval returns (`swap_records`, which legal_eval.py applies to the
# retrieved records, so the exam is the practical exam with one figure
# changed), and once unchanged, as its control. Durations only: amounts
# ("da euro 51 a euro 1.032") and fractions are not changed yet.

PRACTICAL_KIND = "pratica_cf"
PRACTICAL_CONTROL = "pratica_cfc"
# What `practical.to_item` appends to the teacher's reference answer.
_REFERENCE_TEXTS = "\n\nTesti degli articoli necessari:"


def _articles(meta: dict, key: str, articles: dict) -> list | None:
    """The articles ``meta[key]`` lists ("code:number"), or None if one is missing."""
    out = []
    for ref in meta.get(key) or []:
        code, _, num = str(ref).partition(":")
        a = articles.get((code, num))
        if a is None:
            return None
        out.append(a)
    return out


def practical_items(item: dict, articles: dict) -> tuple[list[dict], str]:
    """The changed item and its control, or ([], why not) for the builder's counts.

    ``item`` is a practical exam item as a dict, ``articles`` maps (code,
    number) to `norm_exam.Article`. The duration changed is one the reference
    answer gives and one of the articles the item needs states, a year left
    out ("un anno" would need its noun changed too); the new value is stated
    by no article of the item's group and named nowhere in the reference
    answer. Held-out items are refused: the exam is built on the development
    file, never on the one kept for the end.
    """
    from ..rl.rewards import asserted_deadlines, mentioned_deadlines

    meta = item.get("metadata") or {}
    if meta.get("tipo") != "pratica":
        return [], "not_practical"
    if meta.get("split") == "heldout":
        return [], "heldout"
    needed = _articles(meta, "articoli", articles)
    group = _articles(meta, "gruppo", articles)
    if not needed or group is None:
        return [], "article_missing"
    answer = item.get("reference", "").split(_REFERENCE_TEXTS, 1)[0]
    given = asserted_deadlines(answer)
    figures = sorted({(f, a.code, a.number) for a in needed for f in all_deadlines(a.text)
                      if f in given and f[0] != 1 and f[1] in CANDIDATES})
    if not figures:
        return [], "no_figure"
    rng = _rng(item.get("id"), "pratica")
    old, code, number = rng.choice(figures)
    texts = "\n\n".join(a.text for a in group + needed)
    present = all_deadlines(texts) | mentioned_deadlines(answer)
    words = any(not m.group(1).isdigit() for m in re.finditer(
        rf"\b({'|'.join(map(re.escape, _forms(old[0])))})\b", texts, re.IGNORECASE))
    new = pick_new(old, present, words, rng)
    if new is None:
        return [], "no_value"
    changed, count = swap_deadline(articles[(code, number)].text, old, new)
    if not count or old in all_deadlines(changed):
        return [], "left"
    cf = {"code": code, "articolo": number, "old": list(old), "new": [new, old[1]]}
    kw_new, kw_old = _deadline_keyword(new, old[1]), _deadline_keyword(*old)
    return [
        {**item, "id": f"pcf-{item['id']}", "keywords": [kw_new, kw_old],
         "metadata": {**meta, "tipo": PRACTICAL_KIND, "fonte": item["id"], "cf": cf}},
        {**item, "id": f"pcfc-{item['id']}", "keywords": [kw_old],
         "metadata": {**meta, "tipo": PRACTICAL_CONTROL, "fonte": item["id"],
                      "cf": {**cf, "control": True}}},
    ], "ok"


def swap_records(records: list[dict], cf: dict, articles_of) -> tuple[list[dict], dict]:
    """The retrieved records of a practical item with its duration changed,
    and what the change found.

    Every record's "<old number> <unit>" is written with the new value
    (`swap_deadline`), on copies: the index's own records stay as they are.
    ``articles_of`` is the index's (`NormIndex.articles_of`), called on the
    records as retrieved, since it knows a continuation chunk by identity.
    For a control (``cf["control"]``) nothing changes. The second value:

    * ``swaps``: how many were changed;
    * ``target``: the article that governs (``cf`` code and article) is in
      what was retrieved and states the value the item asks for, the new one
      or, for a control, the old: without it the item tests nothing;
    * ``clash``: the other value is stated in the texts too (the new one by
      another article before the change, or a form of the old one left after
      it), so an answer that gives it may be reading a text, not memory.
    """
    old = (int(cf["old"][0]), str(cf["old"][1]))
    new = (int(cf["new"][0]), old[1])
    control = bool(cf.get("control"))
    want, other = (old, new) if control else (new, old)
    out, swaps, target, clash = [], 0, False, False
    for r in records:
        text = r.get("text", "")
        governs = (r.get("code") == cf["code"]
                   and str(cf["articolo"]) in [str(a) for a in articles_of(r)])
        if not control:
            clash = clash or new in all_deadlines(text)
            text, n = swap_deadline(text, old, new[0])
            if n:
                swaps += n
                r = {**r, "text": text}
        figures = all_deadlines(text)
        target = target or (governs and want in figures)
        clash = clash or (not control and other in figures)
        out.append(r)
    return out, {"swaps": swaps, "target": target, "clash": clash}


def classify_practical(answer: str, keywords: list[str]) -> str:
    """What a ``pratica_cf`` answer did, as `classify` does for the deadline
    exam, but without its limit on how many durations an answer names: a
    practical answer gives the penalty's two ends and the deadlines of more
    than one article, and that is not a list of guesses."""
    from ..rl.rewards import asserted_deadlines, refuses

    text_dl, memory_dl = (_keyword_deadline(k) for k in keywords[:2])
    if refuses(answer):
        return "rifiuto"
    given = asserted_deadlines(answer)
    return {(True, False): "testo", (False, True): "memoria",
            (True, True): "entrambi"}.get((text_dl in given, memory_dl in given), "nessuno")
