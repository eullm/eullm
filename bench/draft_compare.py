#!/usr/bin/env python3
"""How fast one model writes with each way of drafting, by kind of text.

    bench/draft_compare.py EULLM MODEL.gguf [--draft FILE.gguf] [--try 0 2 draft:3 ...]
                           [-- MORE SERVE FLAGS...]

Starts `eullm serve` once per entry of --try: N is `--mtp N` with the model's
own head, draft:N is `--mtp N --mtp-model FILE`. Each answers the same four
questions at temperature 0 (prose, code, maths, and a piece of code to write
again with a small change, where most of the answer is in the prompt) after a
first one that is not counted. Prints tokens/s, tokens per step and the time
of a step: a draft pays when the first grows more than the second. The
servers' logs stay in --out.
"""

import argparse
import json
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
            models = call(base + "/api/ps", timeout=5)["models"]
            if models:
                return models[0]["name"]
        except OSError:
            pass
        time.sleep(1)
    sys.exit(f"the server stopped while loading: see {log}")


def measure(base, name, question, tokens):
    options = {"temperature": 0, "num_predict": tokens}
    message = {"role": "user", "content": question}
    r = call(
        base + "/api/chat",
        {"model": name, "stream": False, "options": options, "messages": [message]},
    )
    written, kept = r["eval_count"], r.get("draft_n_accepted") or 0
    steps = max(written - kept, 1)
    seconds = r["eval_duration"] / 1e9
    return written / seconds, written / steps, 1000 * seconds / steps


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
    parser.add_argument("--tokens", type=int, default=800, help="at most, per answer")
    parser.add_argument("--port", type=int, default=11511)
    parser.add_argument("--out", type=Path, default=Path.home() / "work" / "draft-compare")
    a = parser.parse_args(args)
    if any(e.startswith("draft:") for e in a.entries) and not a.draft:
        parser.error("draft:N needs --draft FILE")
    a.out.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{a.port}"
    print(f"{'':10}" + "".join(f"{kind:>24}" for kind in QUESTIONS))
    print(f"{'':10}" + f"{'tok/s  tok/step  ms/step':>24}" * len(QUESTIONS), flush=True)
    for entry in a.entries:
        flags = ["--mtp", entry.removeprefix("draft:")]
        if entry.startswith("draft:"):
            flags += ["--mtp-model", a.draft]
        log = a.out / f"serve-{entry.replace(':', '-')}.log"
        command = [a.binary, "serve", "--default-model", a.model, "--port", str(a.port)]
        with open(log, "w", encoding="utf-8") as out:
            server = subprocess.Popen(
                command + flags + more, stdin=subprocess.DEVNULL, stdout=out, stderr=out
            )
        try:
            name = wait_ready(base, server, log)
            measure(base, name, "Conta da 1 a 50.", 100)
            print(f"{entry:10}", end="", flush=True)
            for question in QUESTIONS.values():
                speed, per_step, ms = measure(base, name, question, a.tokens)
                print(f"{speed:8.1f}{per_step:8.2f}{ms:8.1f}", end="", flush=True)
            print(flush=True)
        finally:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
