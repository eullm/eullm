#!/usr/bin/env python3
"""How fast one model writes with each way of drafting, by kind of text.

    bench/draft_compare.py EULLM MODEL.gguf [--draft FILE.gguf] [--try 0 2 draft:3 ...]
                           [-- MORE SERVE FLAGS...]

Starts `eullm serve` once per entry of --try: N is `--mtp N` with the model's
own head, draft:N is `--mtp N --mtp-model FILE`. draft:2,5 checks 2 or 5 at
each step, by how sure the draft is, with the graph of each length kept ready;
draft:2,5:rebuild the same without keeping them, as it is without the setting:
the two must write the same answers, and whether they did is printed. The time
of a step that follows one of another length is the cost of the change.
Each answers the same
questions at temperature 0 (prose, code, maths, and a piece of code to write
again with a small change, where most of the answer is in the prompt), --runs
different ones of each, after a first one that is not counted.

Prints the medians: tokens/s with the lowest and the highest run, tokens per
step, the time of a step, the tokens one drafts, and, where the model reads
its experts through a cache in VRAM, the distinct experts a step reads, the
share of them the cache held and the MiB copied from RAM. A draft pays when
the tokens of a step grow more than its time. Then what each server took, from
the engine's own Monitor, so the same on every platform: the most RAM, and of
each GPU the most VRAM with what was in use at the start, the power and the
temperature, where its driver says them.

Everything is in --out, in one file to send, result.json: the runs, the
memory, and what it takes to do the same again (hardware, driver, build, model,
flags, questions). No host name, no folders, no text of the answers. --show
FILE... prints such files side by side, one machine after the other. The
servers' logs are beside it; --steps adds every step of every answer, steps.csv.
--shuffle N asks the questions in another order, the same for every entry (N
picks it): what one answer leaves behind changes how the next one goes.

Each question is asked of every entry, so the entries are also compared
question by question with the first of them, which tells smaller differences
than the medians do.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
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
EDIT = "Riscrivi tutto questo codice {}, senza cambiare altro:\n\n" + CODE
# A question a run: at temperature 0 the same one has the same answer.
QUESTIONS = {
    "prose": [
        "parlami dei frattali",
        "parlami della storia del caffè in Europa",
        "spiega a un ragazzo come si formano le montagne",
        "parlami dei vantaggi e dei limiti dell'energia eolica",
        "racconta una breve storia ambientata in un faro",
    ],
    "code": [
        "scrivi in Python una coda con priorità e i suoi test",
        "scrivi in Python una funzione che legge un CSV e stampa le medie per colonna, con i test",
        "scrivi in Rust una cache LRU con i suoi test",
        "scrivi in JavaScript una funzione che valida un codice fiscale italiano, con esempi",
        "scrivi uno script bash che fa il backup di una cartella e tiene gli ultimi 7",
    ],
    "maths": [
        "Un treno parte alle 8:40 a 90 km/h, un altro alle 9:10 dalla stessa stazione a 130 km/h. "
        "Quando e dove lo raggiunge? Spiega i passaggi.",
        "Risolvi x^2 - 7x + 10 = 0 con due metodi diversi, passo per passo.",
        "In quanti modi si possono scegliere 3 persone su 12? E se due non vogliono stare insieme?",
        "Calcola l'integrale di x*e^x tra 0 e 1, passo per passo.",
        "Un capitale di 5000 euro rende il 3% annuo composto. Quanto vale dopo 1, 2, 5 e 10 anni?",
    ],
    "edit": [
        EDIT.format("aggiungendo solo i tipi ai parametri e ai valori di ritorno"),
        EDIT.format("aggiungendo solo una docstring a ogni metodo"),
        EDIT.format("traducendo in italiano solo i nomi dei metodi"),
        EDIT.format("aggiungendo solo un metodo is_empty"),
        EDIT.format("rinominando solo la classe in PriorityQueue e items in entries"),
    ],
}
# The fields of a step in the server's log (`mtp_step` in the scheduler).
STEP = "asked,checked,kept,us_drafted,us_sent,us_picked,us_step,hits,misses,bytes,sure"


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
    answer = r["message"].get("thinking", "") + r["message"]["content"]
    steps = max(written - (r.get("draft_n_accepted") or 0), 1)
    seconds = r["eval_duration"] / 1e9
    run = {
        "tokens": written,
        "tok_s": written / seconds,
        "tok_step": written / steps,
        "ms_step": 1000 * seconds / steps,
        "drafts": drafted / steps,
        "answer": hashlib.sha256(answer.encode("utf-8")).hexdigest()[:16],
    }
    cache = r.get("moe_cache")
    if cache and cache["steps"]:
        read = cache["hits"] + cache["misses"]
        run["experts"] = read / cache["steps"]
        run["hit"] = 100 * cache["hits"] / max(read, 1)
        run["mib"] = cache["bytes"] / cache["steps"] / 2**20
    return run


def nvidia_smi(query):
    """The rows nvidia-smi answers, none where it cannot."""
    command = ["nvidia-smi", query, "--format=csv,noheader,nounits"]
    try:
        answer = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [[cell.strip() for cell in line.split(",")] for line in answer.stdout.splitlines()]


def vram(pid):
    """The VRAM of the process alone on the NVIDIA cards, where nvidia-smi tells
    it by process."""
    rows = nvidia_smi("--query-compute-apps=pid,used_memory")
    mine = [row[1] for row in rows if len(row) == 2 and row[0] == str(pid)]
    used = [int(mib) for mib in mine if mib.isdigit()]
    if used:
        return f"{sum(used)} MiB of VRAM at the end, its own"
    return None


def took(base, started_ms):
    """What the server took since it started, from its Monitor: the most RAM,
    and for each GPU what its driver says, every program included."""
    samples = call(f"{base}/api/monitor?since={started_ms}", timeout=30)["system"]
    cards = {}
    for sample in samples:
        for at, gpu in enumerate(sample["gpus"]):
            cards.setdefault(at, []).append((gpu, sample["active"] > 0))
    gpus = []
    for seen in cards.values():

        def every(key, writing=False, seen=seen):
            return [g[key] for g, busy in seen if g[key] is not None and (busy or not writing)]

        used, watts, degrees = every("vram_used"), every("power_w", True), every("temp_c")
        gpu = {"name": seen[0][0]["name"], "source": seen[0][0]["source"]}
        if used:
            gpu["vram_start_mib"] = used[0] >> 20
            gpu["vram_most_mib"] = max(used) >> 20
        if watts:
            gpu["power_w"] = round(statistics.mean(watts), 1)
        if degrees:
            gpu["temp_most_c"] = max(degrees)
        gpus.append(gpu)
    ram = max((sample["process_ram"] for sample in samples), default=0)
    # What a GPU's driver keeps in RAM for the process is not counted as its.
    machine = [sample["ram_used"] for sample in samples] or [0]
    more = max(machine) - machine[0]
    return {"ram_most_mib": ram >> 20, "machine_ram_more_mib": more >> 20, "gpus": gpus}


def took_lines(entry, memory):
    """What `took` and nvidia-smi found, in words."""
    line = f"{entry:10} {memory['ram_most_mib']} MiB of RAM at most"
    if "machine_ram_more_mib" in memory:
        line += f"; the whole machine {memory['machine_ram_more_mib']} more than at the start"
    yield line
    for gpu in memory["gpus"]:
        words = []
        if "vram_most_mib" in gpu:
            words.append(
                f"{gpu['vram_most_mib']} MiB of VRAM at most, {gpu['vram_start_mib']} at the start"
            )
        if "power_w" in gpu:
            words.append(f"{gpu['power_w']:.0f} W while writing")
        if "temp_most_c" in gpu:
            words.append(f"{gpu['temp_most_c']:.0f} C at most")
        if words:
            yield f"{entry:10} {gpu['name']}: {', '.join(words)}"
    if memory.get("nvidia_smi"):
        yield f"{entry:10} {memory['nvidia_smi']}"


def weights(path):
    """What tells a model file from another without reading it whole."""
    path = Path(path)
    parts = [path]
    if "-00001-of-" in path.name:
        head, tail = path.name.split("-00001-of-")
        parts = sorted(path.parent.glob(f"{head}-*-of-{tail}"))
    with open(path, "rb") as file:
        start = hashlib.sha256(file.read(1 << 20)).hexdigest()
    return {
        "file": path.name,
        "files": len(parts),
        "bytes": sum(part.stat().st_size for part in parts),
        "sha256_of_first_mib": start,
    }


def setting(words):
    """Flags as given, without the folders of the files among them."""
    return [word.replace("\\", "/").rsplit("/", 1)[-1] for word in words]


def conditions(base, a, more):
    """What it takes to do the same again."""
    about = call(base + "/api/about", timeout=30)
    machine = {k: v for k, v in about["machine"].items() if k not in ("host", "started_ms")}
    kept = ("version", "commit", "backend", "llama_cpp", "release_asset", "cpu_features")
    return {
        "engine": {key: about.get(key) for key in kept},
        "machine": machine,
        "model": weights(a.model),
        "draft": weights(a.draft) if a.draft else None,
        "flags": setting(more),
        # Only those that change how fast it goes: others may be secrets.
        "environment": {
            key: setting([value])[0]
            for key, value in sorted(os.environ.items())
            if key.startswith(("LLAMA_", "GGML_", "OMP_", "CUDA_VISIBLE", "HIP_VISIBLE"))
            or key in ("EULLM_DRAFT_BY_SURE", "ROCR_VISIBLE_DEVICES")
        },
        "entries": a.entries,
        "runs": a.runs,
        "tokens": a.tokens,
        "shuffle": a.shuffle,
        "learned": a.learned,
        "questions": hashlib.sha256(json.dumps(QUESTIONS).encode("utf-8")).hexdigest()[:16],
        "python": platform.python_version(),
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
    }


def show(paths):
    """The results of several machines, one after the other."""
    asked = set()
    for path in paths:
        result = json.loads(Path(path).read_text(encoding="utf-8"))
        how = result["conditions"]
        machine, engine = how["machine"], how["engine"]
        gpus = [d["description"] for d in machine["devices"] if d["kind"] != "cpu"]
        asked.add((how["model"]["sha256_of_first_mib"], how["questions"], how["tokens"]))
        print(f"\n=== {', '.join(gpus) or machine['cpu']} ({how['date']})")
        print(f"{machine['cpu']}, {machine['cores']} threads, {machine['ram_total'] >> 30} GiB")
        print(f"{machine['os']}, driver {machine.get('driver') or '-'}")
        print(f"eullm {engine['version']} ({engine['backend']}) [{engine['commit']}]")
        print(f"{how['model']['file']} {' '.join(how['flags'])}")
        report(result["runs"], how["entries"])
        for entry, memory in result["memory"].items():
            print(*took_lines(entry, memory), sep="\n")
    if len(asked) > 1:
        print("\nNOT the same test: the model, the questions or the tokens differ")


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
        print(f"\n{kind:18}{'tok/s':>7}{'min-max':>13}{titles}")
        for entry in entries:
            runs = results[entry][kind]
            if not runs:
                continue
            speeds = [run["tok_s"] for run in runs]
            line = f"{entry:18}{statistics.median(speeds):7.1f}"
            line += f"{f'{min(speeds):.0f}-{max(speeds):.0f}':>13}"
            for key, (_, width, digits) in COLUMNS.items():
                values = [run[key] for run in runs if key in run]
                text = f"{statistics.median(values):.{digits}f}" if values else "-"
                line += f"{text:>{width}}"
            print(line)
    against(results, entries)
    print(flush=True)


def against(results, entries):
    """Each entry against the first, question by question: the mean of the
    differences and, of all of them, its standard error."""
    first = entries[0]
    for entry in entries[1:]:
        every = []
        line = f"\n{entry} against {first}, same questions:"
        for kind in QUESTIONS:
            base = {run["question"]: run["tok_s"] for run in results[first][kind]}
            ratios = [
                math.log(run["tok_s"] / base[run["question"]])
                for run in results[entry][kind]
                if run["question"] in base
            ]
            if ratios:
                line += f" {kind} {100 * statistics.mean(ratios):+.1f}%"
            every += ratios
        if len(every) > 1:
            error = statistics.stdev(every) / math.sqrt(len(every))
            line += f"; all {100 * statistics.mean(every):+.1f}% +- {100 * error:.1f}"
        print(line)


def setup(entry, draft):
    """The flags and the environment an entry adds."""
    lengths, _, how = entry.removeprefix("draft:").partition(":")
    flags, env = ["--mtp", lengths], {}
    if "," in lengths:
        flags[1] = str(max(int(n) for n in lengths.split(",")))
        env["EULLM_DRAFT_BY_SURE"] = lengths
        env["LLAMA_KEEP_GRAPHS"] = "0" if how == "rebuild" else "6"
    if entry.startswith("draft:"):
        flags += ["--mtp-model", draft]
    return flags, env


def same_answers(results, entries):
    """Keeping the graphs must not change a word."""
    for entry in entries:
        other = entry + ":rebuild"
        if other in entries:
            pairs = [
                (kind, run["question"] + 1, run["answer"] == again["answer"])
                for kind in QUESTIONS
                for run, again in zip(results[entry][kind], results[other][kind])
            ]
            wrong = [f"{kind} {question}" for kind, question, same in pairs if not same]
            print(f"{entry} and {other}: {len(pairs) - len(wrong)} answers of {len(pairs)} equal")
            if wrong:
                print(f"  NOT equal: {', '.join(wrong)}")


def changes(path, entries):
    """The median time of a step, and the experts it copied from RAM, by whether
    the step before was as long."""
    times = {}
    before = None
    with open(path, encoding="utf-8") as rows:
        for row in csv.DictReader(rows):
            answer = (row["entry"], row["kind"], row["run"])
            checked = int(row["checked"])
            if before and before[0] == answer:
                key = (row["entry"], checked, checked != before[1])
                times.setdefault(key, []).append((int(row["us_step"]), int(row["bytes"]) / 2**20))
            before = (answer, checked)
    for entry in entries:
        for length in sorted({n for e, n, _ in times if e == entry}):
            same, new = (times.get((entry, length, changed), []) for changed in (False, True))
            if len(same) >= 20 and len(new) >= 20:
                same, new = ([statistics.median(x) for x in zip(*rows)] for rows in (same, new))
                print(
                    f"{entry:18} {length} drafts: {same[0] / 1000:.1f} ms and {same[1]:.0f} MiB "
                    f"copied after a step of the same length, {new[0] / 1000:.1f} ms and "
                    f"{new[1]:.0f} MiB after another"
                )


def main():
    args = sys.argv[1:]
    more = []
    if "--" in args:
        at = args.index("--")
        args, more = args[:at], args[at + 1 :]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    if "--show" in args[:1]:
        return show(args[1:])
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("--draft", help="the draft model of the draft:N entries")
    parser.add_argument("--try", dest="entries", nargs="+", default=["0", "2"])
    parser.add_argument("--runs", type=int, default=5, help="of every question, per entry")
    parser.add_argument("--tokens", type=int, default=800, help="at most, per answer")
    parser.add_argument("--steps", action="store_true", help="write every step to steps.csv")
    parser.add_argument(
        "--learned",
        action="store_true",
        help="each entry starts from what its last run taught (eullm tuning), kept in --out",
    )
    parser.add_argument("--shuffle", type=int, help="another order of the questions")
    parser.add_argument("--port", type=int, default=11511)
    parser.add_argument("--out", type=Path, default=Path.home() / "work" / "draft-compare")
    a = parser.parse_args(args)
    if any(e.startswith("draft:") for e in a.entries) and not a.draft:
        parser.error("draft:N needs --draft FILE")
    a.out.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{a.port}"
    # What a step reads from the expert cache is counted only when asked for.
    env = {**os.environ, "EULLM_MOE_CACHE_COUNTS": "1"}
    steps = None
    if a.steps:
        env["RUST_LOG"] = "info,eullm_engine::draft_steps=trace"
        steps = open(a.out / "steps.csv", "w", encoding="utf-8")
        print(f"entry,kind,run,{STEP}", file=steps)
    held = {}
    how = None
    results = {entry: {kind: [] for kind in QUESTIONS} for entry in a.entries}
    todo = [(run, kind) for run in range(a.runs) for kind in QUESTIONS]
    if a.shuffle is not None:
        random.Random(a.shuffle).shuffle(todo)
    try:
        for entry in a.entries:
            flags, extra = setup(entry, a.draft)
            name = entry.replace(":", "-")
            # Else an entry would start from what the one before it taught.
            extra["EULLM_PROFILE_DIR"] = str(a.out / f"learned-{name}") if a.learned else "off"
            log = a.out / f"serve-{name}.log"
            command = [a.binary, "serve", "--default-model", a.model, "--port", str(a.port)]
            started_ms = int(time.time() * 1000)
            with open(log, "w", encoding="utf-8") as out:
                server = subprocess.Popen(
                    command + flags + more,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=out,
                    env={**env, **extra},
                )
            try:
                wait_ready(base, server, log)
                how = how or conditions(base, a, more)
                measure(base, "Conta da 1 a 50.", 100)
                for at, (run, kind) in enumerate(todo):
                    if at % len(QUESTIONS) == 0:
                        part = f"{at // len(QUESTIONS) + 1} of {a.runs}"
                        print(f"{entry:10} run {part}  ", end="", flush=True)
                    questions = QUESTIONS[kind]
                    seen = log.stat().st_size
                    measured = measure(base, questions[run % len(questions)], a.tokens)
                    measured["question"] = run
                    if steps:
                        time.sleep(0.2)
                        with open(log, encoding="utf-8", errors="replace") as text:
                            text.seek(seen)
                            for line in text:
                                if " step," in line:
                                    step = line.rstrip().split(" step,")[1]
                                    print(f'"{entry}",{kind},{run + 1},{step}', file=steps)
                    results[entry][kind].append(measured)
                    last = at % len(QUESTIONS) == len(QUESTIONS) - 1
                    print(f"{kind} {measured['tok_s']:.1f}  ", end="\n" if last else "", flush=True)
                held[entry] = {**took(base, started_ms), "nvidia_smi": vram(server.pid)}
            finally:
                server.terminate()
                server.wait()
            result = {"conditions": how, "memory": held, "runs": results}
            (a.out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    except KeyboardInterrupt:
        print("\nstopped: the medians of the runs done so far")
    if steps:
        steps.close()
        print(f"every step: {a.out / 'steps.csv'}")
    report(results, a.entries)
    same_answers(results, a.entries)
    if steps:
        changes(a.out / "steps.csv", a.entries)
    for entry, memory in held.items():
        print(*took_lines(entry, memory), sep="\n")
        # What the kept graphs take, as the engine logs it.
        log = a.out / f"serve-{entry.replace(':', '-')}.log"
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if "kept the graph" in line:
                print(f"{entry:10} {line[line.index('kept the graph'):]}")
    if held:
        print(f"to send: {a.out / 'result.json'}")


if __name__ == "__main__":
    main()
