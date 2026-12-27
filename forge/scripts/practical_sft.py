#!/usr/bin/env python3
"""Practical cases solved step by step by a large teacher, kept when a judge passes them.

    python forge/scripts/practical_sft.py \\
        --prompts $WORK/eullm_runs/grpo/prompts-practical.jsonl \\
        --serve $F/models/gemma-4-31b-gguf/gemma-4-31B-it-Q8_0.gguf --gpus 0,1 \\
        --judge-serve $T --judge-gpus 2 --n 2 --out $WORK/eullm_runs/reasoning/pratica-sft.jsonl

What the student lacks (experiments log, section 32) is applying the law to
facts: on the practical held-out it answers from memory and overrides the
passage retrieval put in front of it. The data it has never seen is the
reasoning itself. Each practical question (make_practical_prompts.py rows:
the open-book prompt with the retrieved texts, a reference answer and a
rubric) is put to the teacher with a jurist's directive: relevant facts,
the applicable provisions cited exactly as the texts give them, the
application of each element to the facts, the conclusion, and an honest
"the texts do not contain it" when they do not. ``--n`` answers are drawn;
the judge (the one GRPO and the exams use, `JudgeReward`) grades each
against the reference and rubric, and the best answer graded correct
becomes a pair. The pair's instruction is the open-book prompt as the exams
ask it, without the directive, so the student learns the reasoning from
the answers rather than from an instruction it will never be given.

Output: ``{"instruction", "output"}`` pairs for stage3_sft.py, with the id,
the teacher and the grade beside them. Every attempt's grades (no text) go
to ``<out>.log.jsonl``, which is also how a rerun skips what is done.
Prints counts only, never a question or an answer.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eullm_forge.sharding import parse_shard  # noqa: E402

DIRECTIVE = (
    "Sei un giurista italiano esperto (avvocato o giudice). Rispondi alla domanda usando "
    "soltanto i testi normativi riportati, con questo ragionamento in quattro passi:\n"
    "1. Fatti rilevanti: i fatti del caso che contano per la risposta.\n"
    "2. Norme applicabili: gli articoli e i commi che si applicano, citati esattamente come "
    "compaiono nei testi riportati, con il numero del testo tra parentesi quadre.\n"
    "3. Applicazione ai fatti: per ciascun elemento della norma, se ricorre nel caso e perché.\n"
    "4. Conclusione: la risposta chiara alla domanda.\n"
    "Se i testi riportati non contengono la norma che risolve la questione, dillo "
    "chiaramente e non citare articoli a memoria. Non inventare numeri di articolo, commi, "
    "termini o pene."
)
JUDGED = frozenset({"pratica"})


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def in_shard(row_id: str, shard: str) -> bool:
    """Whether ``row_id`` falls in ``shard`` ("K/N", K from 0): the same row in
    the same shard on every machine and every run, so N chains split the
    questions without overlapping. An empty shard keeps every row."""
    spec = parse_shard(shard)
    if spec is None:
        return True
    k, n = spec
    return zlib.crc32(str(row_id).encode("utf-8")) % n == k


def visible_gpus() -> int | None:
    """How many GPUs the job was given (CUDA_VISIBLE_DEVICES, as Slurm sets
    it), None when nothing says."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not vis or vis == "NoDevFiles":
        return None
    return len([g for g in vis.split(",") if g.strip()])


def fit_gpus(teacher: str, judge: str, n: int | None) -> tuple[str, str]:
    """The teacher's and the judge's GPUs within the ``n`` the job has.

    The chains ask for three GPUs, two teachers and the judge (0,1 and 2).
    A link moved to two GPUs while it waited in the queue (2026-12-09: on a
    full Leonardo, two-GPU jobs started in minutes and three-GPU ones not at
    all) still carries the three-GPU command, because Slurm keeps the batch
    script of the submission: here it becomes one teacher on 0 and the judge
    on 1. The same models on the same settings, one GPU each as before, so
    every pair is what it would have been; there are half as many an hour."""
    idx = [int(g) for g in teacher.split(",") if g.strip()] + [int(judge)]
    if n is None or max(idx) < n:
        return teacher, judge
    if n < 2:
        raise SystemExit(f"[psft] {n} GPU visible: the teacher and the judge need one each")
    return ",".join(str(i) for i in range(n - 1)), str(n - 1)


def user_text(row: dict) -> str:
    """The open-book prompt of a GRPO row (its last user message)."""
    msgs = [m for m in row.get("prompt") or [] if m.get("role") == "user"]
    return msgs[-1]["content"] if msgs else ""


def best_correct(answers: list[str], grades: list[float | None]) -> tuple[str, float] | None:
    """The answer to keep: graded correct (1.0); among those, the shortest,
    since a longer answer is not a better one and the judge leans to length."""
    ok = [(len(a), a, g) for a, g in zip(answers, grades) if g == 1.0 and a.strip()]
    if not ok:
        return None
    _, a, g = min(ok)
    return a, g


def process(row: dict, ask: Callable[[list[dict]], str],
            grade: Callable[[str, str, str, str], float | None], n: int) -> dict:
    """Ask the teacher ``n`` times, grade each answer, return the pair and the log row."""
    prompt = user_text(row)
    msgs = [{"role": "system", "content": DIRECTIVE}, {"role": "user", "content": prompt}]
    answers, grades = [], []
    for _ in range(n):
        try:
            a = ask(msgs)
        except Exception:  # noqa: BLE001 - a teacher error is a missing answer, not a crash
            a = ""
        answers.append(a)
        grades.append(grade(row.get("question", ""), row.get("reference", ""), a,
                            row.get("rubric", "")) if a.strip() else None)
    best = best_correct(answers, grades)
    log = {"id": row.get("id"), "grades": grades, "kept": best is not None,
           "chars": [len(a) for a in answers]}
    pair = None
    if best is not None:
        pair = {"instruction": prompt, "output": best[0], "id": row.get("id"),
                "tipo": row.get("tipo"), "code": row.get("code"), "articolo": row.get("articolo"),
                "grade": best[1]}
    return {"pair": pair, "log": log}


def chat(url: str, msgs: list[dict], max_tokens: int, temperature: float,
         timeout: float = 900.0) -> str:
    body = {"messages": msgs, "temperature": temperature, "max_tokens": max_tokens,
            "repeat_penalty": 1.0, "think": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        reply = json.loads(r.read())
    return ((reply.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prompts", nargs="+", type=Path, required=True,
                    help="GRPO rows (make_practical_prompts.py); only kind 'pratica' is used")
    ap.add_argument("--out", type=Path, required=True, help="pairs JSONL (appended)")
    ap.add_argument("--url", action="append", default=[], help="teacher server(s) already up")
    ap.add_argument("--serve", help="teacher GGUF: one llama-server per --gpus entry")
    ap.add_argument("--gpus", default="0", help="with --serve: e.g. 0,1 (one server each)")
    ap.add_argument("--judge-url", help="judge server already up")
    ap.add_argument("--judge-serve", help="judge GGUF, started on --judge-gpus")
    ap.add_argument("--judge-gpus", default="2")
    ap.add_argument("--llama-server", help="llama-server binary (default as in legal_eval.py)")
    ap.add_argument("--parallel", type=int, default=8, help="requests in flight per server")
    ap.add_argument("--ctx", type=int, default=8192, help="context per request (tokens)")
    ap.add_argument("--n", type=int, default=2, help="answers drawn per question")
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--teacher", default="", help="name recorded in every pair")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stop-after", type=float, default=0, help="seconds, then stop cleanly")
    ap.add_argument("--shard", default="", help="K/N: only the questions of shard K of N, "
                    "so N chains share the work without overlap")
    ap.add_argument("--done-from", nargs="*", type=Path, default=[],
                    help="other attempt logs whose questions are done (a run split later)")
    ap.add_argument("--count-only", action="store_true",
                    help="print the count line and stop: what a plan reads before it queues "
                         "a chain (2026-12-08: lines of a file were taken for questions left)")
    a = ap.parse_args(argv)
    try:
        parse_shard(a.shard)
    except ValueError as exc:
        ap.error(str(exc))

    rows = [r for p in a.prompts for r in read_jsonl(p)
            if r.get("tipo") in JUDGED and in_shard(r.get("id"), a.shard)]
    log_path = a.out.with_suffix(".log.jsonl")
    done = {r.get("id") for lp in [log_path, *a.done_from] for r in read_jsonl(lp)}
    todo = [r for r in rows if r.get("id") not in done]
    if a.limit:
        todo = todo[:max(0, a.limit - len(done))]
    print(f"[psft] {len(rows):,} practical prompts, {len(done):,} done already, "
          f"{len(todo):,} to do", flush=True)
    # The words status.sh reads as a link that found its shard finished
    # (2026-12-09: the spare links of the seed 3 and 4 chains, 24 of them,
    # were flagged as links that did no work). Not when the shard has no
    # questions at all: that is a wrong file, and stays flagged.
    if rows and not todo and not a.count_only:
        print("[psft] every question of this shard answered: nothing left to do", flush=True)
    if not todo or a.count_only:
        return 0

    from eullm_forge.eval.gguf import LlamaServer
    from eullm_forge.rl.judge_reward import JudgeReward

    if a.serve and a.judge_serve:
        gpus, judge_gpus = fit_gpus(a.gpus, a.judge_gpus, visible_gpus())
        if (gpus, judge_gpus) != (a.gpus, a.judge_gpus):
            print(f"[psft] {visible_gpus()} GPUs: teacher on {gpus}, judge on {judge_gpus} "
                  f"(asked {a.gpus} and {a.judge_gpus})", flush=True)
        a.gpus, a.judge_gpus = gpus, judge_gpus

    t0 = time.monotonic()
    with contextlib.ExitStack() as stack:
        urls = list(a.url)
        if a.serve:
            for g in a.gpus.split(","):
                srv = stack.enter_context(LlamaServer(
                    a.serve, binary=a.llama_server, parallel=a.parallel, ctx_per_slot=a.ctx,
                    devices=g, log_path=a.out.parent / f"teacher-gpu{g}.log"))
                urls.append(srv.url)
        judge_url = a.judge_url
        if a.judge_serve:
            jsrv = stack.enter_context(LlamaServer(
                a.judge_serve, binary=a.llama_server, parallel=a.parallel, ctx_per_slot=a.ctx,
                devices=a.judge_gpus, log_path=a.out.parent / "judge.log"))
            judge_url = jsrv.url
        if not urls or not judge_url:
            raise SystemExit("[psft] a teacher (--url/--serve) and a judge "
                             "(--judge-url/--judge-serve) are both needed")
        print(f"[psft] {len(urls)} teacher server(s), judge up after "
              f"{time.monotonic() - t0:.0f} s", flush=True)
        judge = JudgeReward(judge_url, parallel=a.parallel)
        a.out.parent.mkdir(parents=True, exist_ok=True)

        def one(i_row):
            i, row = i_row
            url = urls[i % len(urls)]
            return process(row, lambda m: chat(url, m, a.max_tokens, a.temperature),
                           judge.grade, a.n)

        kept = asked = 0
        with ThreadPoolExecutor(max_workers=a.parallel * len(urls)) as pool, \
                a.out.open("a", encoding="utf-8") as fo, log_path.open("a", encoding="utf-8") as fl:
            for res in pool.map(one, enumerate(todo)):
                asked += 1
                fl.write(json.dumps(res["log"]) + "\n")
                if res["pair"]:
                    res["pair"]["teacher"] = a.teacher
                    fo.write(json.dumps(res["pair"], ensure_ascii=False) + "\n")
                    kept += 1
                if asked % 50 == 0:
                    fo.flush()
                    fl.flush()
                    mins = (time.monotonic() - t0) / 60
                    print(f"[psft] {asked:,} asked, {kept:,} kept in {mins:.1f} min "
                          f"(judge unscored {judge.unscored})", flush=True)
                if a.stop_after and time.monotonic() - t0 > a.stop_after:
                    pool.shutdown(wait=False, cancel_futures=True)
                    break
    print(f"[psft] {asked:,} asked, {kept:,} kept ({kept / max(1, asked):.0%}) -> {a.out}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
