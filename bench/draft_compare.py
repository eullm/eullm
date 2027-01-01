#!/usr/bin/env python3
"""How fast one model writes with each way of drafting, by kind of text.

    bench/draft_compare.py EULLM MODEL.gguf [--draft FILE.gguf] [--try 0 2 draft:3 ...]
                           [-- MORE SERVE FLAGS...]

Starts `eullm serve` once per entry of --try: N is `--mtp N` with the model's
own head, draft:N is `--mtp N --mtp-model FILE`. Each answers the same four
questions at temperature 0 (prose, code, maths, and a piece of code to write
again with a small change, where most of the answer is in the prompt), --runs
times each, after a first one that is not counted.

Prints the medians: tokens/s with the lowest and the highest run, tokens per
step, the time of a step, the tokens one drafts, and, where the model reads
its experts through a cache in VRAM, the distinct experts a step reads, the
share of them the cache held and the MiB copied from RAM. A draft pays when
the tokens of a step grow more than its time. Every run is in --out as JSON,
with the servers' logs.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

CODE = '''class Queue:
    def __init__(self):
        self.items = []

    def push(self, value, priority=0):
        self.items.append((priority, value))
        self.items.sort(key=lambda e: -e[0])

    def pop(self):
        if not self.items:
            raise IndexError("empty queue")
        return self.items.pop(0)[1]

    def peek(self):
        if not self.items:
            raise IndexError("empty queue")
        return self.items[0][1]

    def clear(self):
        self.items = []

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        for priority, value in self.items:
            yield value
'''
QUESTIONS = {
    "prose": "parlami dei frattali",
    "code": "scrivi in Python una coda con priorità e i suoi test",
    "maths": "Un treno parte alle 8:40 a 90 km/h, un altro alle 9:10 dalla stessa stazione a "
    "130 km/h. Quando e dove lo raggiunge? Spiega i passaggi.",
    "edit": "Riscrivi tutto questo codice aggiungendo solo i tipi ai parametri e ai valori di "
    "ritorno, senza cambiare altro:\n\n" + CODE,
}


def call(url, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        return json.load(answer)


def wait_ready(base, server, log):
    while server.poll() is None:
        try:
            call(base + "/api/version", timeout=5)
            return
        except OSError:
            pass
        time.sleep(1)
    sys.exit(f"the server stopped while loading: see {log}")


def measure(base, question, tokens):
    options = {"temperature": 0, "num_predict": tokens}
    message = {"role": "user", "content": question}
    r = call(
        base + "/api/chat",
        {"stream": False, "options": options, "messages": [message]},
    )
    written, drafted = r["eval_count"], r.get("draft_n") or 0
    steps = max(written - (r.get("draft_n_accepted") or 0), 1)
    seconds = r["eval_duration"] / 1e9
    run = {
        "tokens": written,
        "tok_s": written / seconds,
        "tok_step": written / steps,
        "ms_step": 1000 * seconds / steps,
        "drafts": drafted / steps,
    }
    cache = r.get("moe_cache")
    if cache and cache["steps"]:
        read = cache["hits"] + cache["misses"]
        run["experts"] = read / cache["steps"]
        run["hit"] = 100 * cache["hits"] / max(read, 1)
        run["mib"] = cache["bytes"] / cache["steps"] / 2**20
    return run


COLUMNS = {
    "tok_step": ("tok/step", 9, 2),
    "ms_step": ("ms/step", 8, 1),
    "drafts": ("drafts", 7, 1),
    "experts": ("experts", 8, 0),
    "hit": ("hit %", 7, 1),
    "mib": ("MiB/step", 9, 1),
}


def report(results, entries):
    """The medians, a table for each kind of text."""
    for kind in QUESTIONS:
        titles = "".join(f"{title:>{width}}" for title, width, _ in COLUMNS.values())
        print(f"\n{kind:10}{'tok/s':>7}{'min-max':>13}{titles}")
        for entry in entries:
            runs = results[entry][kind]
            if not runs:
                continue
            speeds = [run["tok_s"] for run in runs]
            line = f"{entry:10}{statistics.median(speeds):7.1f}"
            line += f"{f'{min(speeds):.0f}-{max(speeds):.0f}':>13}"
            for key, (_, width, digits) in COLUMNS.items():
                values = [run[key] for run in runs if key in run]
                text = f"{statistics.median(values):.{digits}f}" if values else "-"
                line += f"{text:>{width}}"
            print(line)
    print(flush=True)


def main():
    args = sys.argv[1:]
    more = []
    if "--" in args:
        at = args.index("--")
        args, more = args[:at], args[at + 1 :]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("--draft", help="the draft model of the draft:N entries")
    parser.add_argument("--try", dest="entries", nargs="+", default=["0", "2"])
    parser.add_argument("--runs", type=int, default=5, help="of every question, per entry")
    parser.add_argument("--tokens", type=int, default=800, help="at most, per answer")
    parser.add_argument("--port", type=int, default=11511)
    parser.add_argument("--out", type=Path, default=Path.home() / "work" / "draft-compare")
    a = parser.parse_args(args)
    if any(e.startswith("draft:") for e in a.entries) and not a.draft:
        parser.error("draft:N needs --draft FILE")
    a.out.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{a.port}"
    # What a step reads from the expert cache is counted only when asked for.
    env = {**os.environ, "EULLM_MOE_CACHE_COUNTS": "1"}
    results = {entry: {kind: [] for kind in QUESTIONS} for entry in a.entries}
    try:
        for entry in a.entries:
            flags = ["--mtp", entry.removeprefix("draft:")]
            if entry.startswith("draft:"):
                flags += ["--mtp-model", a.draft]
            log = a.out / f"serve-{entry.replace(':', '-')}.log"
            command = [a.binary, "serve", "--default-model", a.model, "--port", str(a.port)]
            with open(log, "w", encoding="utf-8") as out:
                server = subprocess.Popen(
                    command + flags + more,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=out,
                    env=env,
                )
            try:
                wait_ready(base, server, log)
                measure(base, "Conta da 1 a 50.", 100)
                for run in range(a.runs):
                    print(f"{entry:10} run {run + 1} of {a.runs}  ", end="", flush=True)
                    for kind, question in QUESTIONS.items():
                        measured = measure(base, question, a.tokens)
                        results[entry][kind].append(measured)
                        print(f"{kind} {measured['tok_s']:.1f}  ", end="", flush=True)
                    print(flush=True)
            finally:
                server.terminate()
                server.wait()
            (a.out / "runs.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    except KeyboardInterrupt:
        print("\nstopped: the medians of the runs done so far")
    report(results, a.entries)

if __name__ == "__main__":
    main()
