<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="eullm-logo-github-dark.png" />
    <img src="eullm-logo-github.png" alt="EuLLM — Data Sovereignty" width="560" />
  </picture>
</p>

<h3 align="center">A local runtime for GGUF models: one binary for Linux, macOS and Windows, with OpenAI- and Ollama-compatible APIs.</h3>

<p align="center">Any GGUF model on CPU or GPU, from an ARM board to a supercomputer · no telemetry, no external API · an audit trail designed for the EU AI Act</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#three-things-to-know">Three things to know</a> ·
  <a href="#decisions-in-milliseconds-all-local">Decisions</a> ·
  <a href="#runs-everywhere-from-an-arm-board-to-a-supercomputer">Runs everywhere</a> ·
  <a href="#features">Features</a> ·
  <a href="#models-trained-for-your-needs">Your own models</a> ·
  <a href="#documentation">Docs</a> ·
  <a href="https://eullm.eu">Website</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-blue" alt="License" />
  <img src="https://img.shields.io/badge/EU%20AI%20Act-Designed%20for%20compliance-gold" alt="EU AI Act" />
  <img src="https://img.shields.io/badge/Engine-v0.10.40-2ea44f" alt="Engine status" />
  <img src="https://img.shields.io/badge/Forge%20%2B%20Hub-Early%20development-orange" alt="Forge/Hub status" />
  <a href="https://github.com/eullm/eullm/actions/workflows/ci.yml"><img src="https://github.com/eullm/eullm/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://doi.org/10.5281/zenodo.20412979"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.20412979.svg" alt="DOI" /></a>
</p>

> [!NOTE]
> **EuLLM Forge has moved to [eullm/forge](https://github.com/eullm/forge).**
> For training, fine-tuning, distillation and domain specialization, use the new repository for code, issues and pull requests. Engine and Forge now have independent release cycles. The [commit map](https://github.com/eullm/forge/blob/main/docs/migration/commit-map.txt) links the original contributions to their new history.

| Project | Purpose |
| --- | --- |
| [EuLLM Engine](https://github.com/eullm/eullm) | Run and deploy AI models on your own infrastructure. |
| [EuLLM Forge](https://github.com/eullm/forge) | Train, fine-tune and specialize AI models. |

<p align="center">
  🔒 Local-first and sovereign by design &nbsp;·&nbsp; 🇪🇺 Tested on EuroHPC supercomputers &nbsp;·&nbsp; 🇮🇹 Developed in Italy
</p>

<p align="center">
  <sub><strong>AGPL-3.0-or-later.</strong> Copyright held by <strong>I3K Technologies Srl</strong>, which also offers EuLLM under a separate <a href="#license">commercial licence</a>. Contributions require the <a href="CLA.md">CLA</a>.</sub>
</p>

---

<a id="try-it-now"></a>

## Quick start

From nothing to a chat in three steps. No Python, no Docker, no account.

**1. Install** one binary:

```bash
# Linux / macOS: detects the OS and an NVIDIA GPU, checks the release checksums
curl -fsSL https://raw.githubusercontent.com/eullm/eullm/main/installer/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/eullm/eullm/main/installer/install.ps1 | iex
```

**2. Run a model**, any GGUF (Qwen, Mistral, DeepSeek, Gemma, …):

```bash
eullm run hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M
```

**3. Open the chat** on `http://localhost:11435/`, or talk to it with the tools you already use:

```bash
# The same API your existing tooling already speaks
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3", "messages": [{"role": "user", "content": "Ciao!"}]}'
```

The chat UI comes with `eullm run` and with
`eullm serve` alike (`--no-ui` turns it off). Attach documents (PDF, Word,
Excel, PowerPoint, LibreOffice, text) and images, and ask for a file: the
model writes it and the chat hands you an Excel sheet, a Word document, a
PowerPoint deck or a PDF to download. Its sidebar keeps your recent chats (in
the browser only: searched, exported and imported there) and opens the
**Model hub** (the models on this machine, and Hugging Face's GGUF models to
download, each judged against your VRAM and RAM). Beside the chat: the
**Parameters** panel (system prompt, reasoning, temperature, top P/K, min P,
repeat penalty, seed), the **Monitor** (requests, speed, CPU, memory, and each
GPU's load, VRAM, temperature, power and PCIe traffic over the last two
minutes) and **About** (the build, the hardware llama.cpp sees, where models
and the audit trail are kept, who may use the server). Every download, for every platform: [platforms](docs/platforms.md).

`eullm --help` shows the ways to start, the options used most with their
defaults, and every setting read from the environment or `.env`; `eullm run
--help` has every option, grouped. The [quick start](docs/quickstart.md) says
which to use, with startup scripts to copy.

## Three things to know

| | |
|---|---|
| 🚀 **It starts with one command** | One binary and `eullm run`: the chat UI and the Ollama, OpenAI and Anthropic APIs on port 11434 come up together, so Open WebUI, LangChain, n8n, any OpenAI client and [Claude Code](docs/engine-guide.md#claude-code-and-anthropics-api-v1messages-new-in-01020) work unchanged. Your LM Studio or Hugging Face folders run as they are (`EULLM_MODEL_LIBRARIES`). |
| 🌍 **From the edge to HPC** | The same engine on a Raspberry Pi, a 35B MoE at 10.8 tokens/s on an ARM board's CPU alone, Qwen3-8B at 1,065 tokens/s across 16 requests on a desktop RTX 5070 Ti, and the EuroHPC supercomputers Leonardo, LUMI and JUPITER: CUDA, ROCm, Vulkan, Metal and CPU builds. [Where it runs](#runs-everywhere-from-an-arm-board-to-a-supercomputer) |
| ⚡ **A decision mode: `/v1/systemone`** | The model gives the probability of every option and generates nothing: 64 questions about a page in 0.66 s on one RTX 5070 Ti, the same answer bit for bit, and every decision in the local audit trail. [Decisions in milliseconds](#decisions-in-milliseconds-all-local) |

Every feature, in a line each and with a link to its details, is in [Features](#features).

## Decisions in milliseconds, all local

<p align="center">
  <a href="https://github.com/user-attachments/assets/fa7c94c0-56a3-4329-a106-9ec2c1b643ef">
    <img width="720" height="405" alt="Jev-Style 2B plays Snake through EuLLM on an RTX 5070 Ti, every move decided locally" src="https://github.com/user-attachments/assets/fb3baf16-47db-48a0-bb77-0050f2d42a25" />
  </a>
  <br>
  <sub>▶ <a href="https://github.com/user-attachments/assets/fa7c94c0-56a3-4329-a106-9ec2c1b643ef">The whole game, one minute</a></sub>
</p>

A small model decides every move of this game of Snake on one RTX 5070 Ti,
**fast enough for the game to run in real time**. Nothing is
generated: EuLLM's [`/v1/systemone`](docs/engine-guide.md#decisions-without-generation-v1systemone-new-in-v0720)
reads, straight from the model, the probability of every option, and writes
each decision to the audit trail. No cloud, no external API.

Snake is only the part you can watch. The same call turns any state into a
structured decision:

| The state | The decision |
|---|---|
| a support ticket | route, escalate or close |
| an incoming email | which team, how urgent, legitimate or phishing |
| a document | accept, reject or send to review |
| an agent's state | its next tool or action |

Up to 64 questions about the same document go in one request: 64 questions
about a one-page document take 0.66 s with the Jev-Style 2B on the same GPU.
Try the [Snake and email triage examples](examples/README.md).

## Runs everywhere: from an ARM board to a supercomputer

| Where | Measured |
|---|---|
| A desktop GPU, RTX 5070 Ti | 64 decisions in 0.66 s; qwen3-8b at 132 tok/s, 1,065 tok/s across 16 concurrent requests; a 125B MoE at 69 tok/s |
| An ARM board, no GPU: Radxa Orion O6 | a 35B MoE model (`qwen3.6-35b-a3b`) at 9–11 tok/s, on CPU alone |
| The same board with an RTX 3060 | qwen3-14b at 33 tok/s; qwen3.6-35b-a3b at 35.6 tok/s |
| EuroHPC **Leonardo**, NVIDIA A100 64 GB | a 27B model (Q8) at 32.4 tok/s on one GPU; the 125B MoE at 39 tok/s on one GPU |
| EuroHPC **LUMI-G**, AMD MI250X | qwen3-8b at 114 tok/s on one GCD, 958 tok/s across 32 requests; gpt-oss-120b at 1,181 tok/s on one node |
| EuroHPC **JUPITER**, NVIDIA GH200 (ARM) | qwen3-8b at 229 tok/s on one GPU, 1,434 tok/s across 16 requests; qwen3-32b at 875 tok/s across 32 |

Also on Apple Silicon (Metal), Intel Macs, Windows, and AMD and Intel GPUs
through Vulkan, with an experimental ROCm build for recent Radeons on Windows.
Details, and who tested what:
[platforms](docs/platforms.md) · [ARM](docs/platforms.md#arm) ·
[EuroHPC](docs/platforms.md#data-centre-gpus-and-eurohpc) ·
[benchmarks](docs/benchmarks.md) · [LUMI](docs/lumi/allocation-plan.md) ·
[JUPITER](docs/jupiter/dossier.md#51-eullm-engine-on-gh200-deliverable-5).

## Features

Each line says what a feature does; the link goes to the details and to
where each number was measured.

### Run models

| | | |
|---|---|---|
| 📦 **One binary, any GGUF model** | `eullm run` starts a model and the chat; `eullm serve` a server that loads models on request. A local file, a Hugging Face name or the catalog; Qwen, Mistral, Gemma, DeepSeek and every other architecture llama.cpp reads, Qwen4 included | [Quick start](docs/quickstart.md) |
| 📂 **Your model folders, as they are** | `EULLM_MODEL_LIBRARIES` points at LM Studio's folder or a Hugging Face cache: every GGUF in it runs by name, and nothing in it is moved | [Model libraries](docs/engine.md#model-libraries-and-eullm-import) |
| 🧠 **Several models, one server** | Chat models, an embedder and a decision model loaded side by side, each sized to the VRAM the others leave; `model: "auto"` lets a decision model pick the one for each request | [Several models](docs/engine.md#several-models-at-once) · [auto](docs/engine.md#model-auto-the-decision-model-chooses-the-model) |
| 🖼️ **Images and audio as input** | Vision models read and describe images; audio is experimental upstream | [Multimodal](docs/engine-guide.md#multimodal-vision--audio-new-in-v060) |
| 🔎 **Embeddings for RAG** | An embedding model beside the chat model, on `/api/embed` and `/v1/embeddings` | [Embeddings](docs/engine.md#text-embeddings-and-the-embedding-slot) |
| 🎛️ **Fine-tuning on your own text** | `eullm finetune` trains a small model's weights on a text file, on the GPU or CPU the engine runs on, and writes a new GGUF | [Fine-tuning](docs/engine-guide.md#fine-tuning-on-your-own-text-eullm-finetune) |

### Speed and memory

| | | |
|---|---|---|
| 📈 **Sixteen users, one GPU** | Continuous batching: Qwen3-8B writes 1,065 tokens/s across 16 requests on one RTX 5070 Ti, 8× one request alone, and 1,434 on one GH200 | [Benchmarks](docs/benchmarks.md#data-centre-gpus-october-2026) |
| 👥 **A long prompt never freezes the others** | With two slots, an 8,000-token prompt is read in 1.5 s while another answer keeps streaming; its longest pause is 108 ms | [Engine roadmap](docs/roadmap-engine-0.7-1.0.md) |
| 🐘 **A 125B MoE model on a 16 GB GPU** | The expert cache keeps the experts used most in VRAM: Qwen3.8-Flash-Next (125B, IQ2_XS) writes 69 tokens/s on an RTX 5070 Ti, about 3× the usual split. Experimental, one CUDA or ROCm GPU | [Expert cache](docs/engine-guide.md#writing-faster-the-expert-cache---moe-cache-experimental) |
| 📏 **Sized to your VRAM** | The engine measures the free VRAM and places the layers, the experts and the context itself; `--fit-strict` refuses rather than offload | [Options](docs/engine.md#eullm-run-model-options) |
| 🚀 **Up to 62% faster answers** | `--mtp` lets the model draft its own next tokens: +62% on code, +27% on prose with Qwen3.5-9B | [MTP](docs/engine-guide.md#speculative-decoding-with-the-models-mtp-head---mtp-n) |
| 🗜️ **Longer contexts in the same memory** | Quantized KV cache (q8_0, q5_0, q4_0), with a key cache that would break answers raised to one that holds | [KV cache](docs/engine.md#kv-cache-quantization) |
| ♻️ **The next turn starts where the last ended** | The KV cache of a conversation is reused across turns, hybrid models included | [KV-cache reuse](docs/engine-guide.md#kv-cache-reuse) |
| 🔀 **Two cards of different vendors** | An NVIDIA and an AMD or Intel card in one machine, through CUDA and Vulkan together | [Two vendors](docs/engine-guide.md#two-cards-of-different-vendors-cudavulkan) |

### Work with the tools you have

| | | |
|---|---|---|
| 🔌 **Ollama, OpenAI and Anthropic APIs** | The same API on port 11434: Open WebUI, LangChain, n8n and any OpenAI client work unchanged | [Clients](docs/engine-guide.md#works-with-the-clients-you-already-have) |
| 💻 **Coding agents: Claude Code, OpenCode** | `/v1/messages` speaks Anthropic's API, so Claude Code runs on a local model; OpenCode works on `/v1/chat/completions` | [Claude Code](docs/engine-guide.md#claude-code-and-anthropics-api-v1messages-new-in-01020) |
| 🛠️ **Tool calls** | `tools` on the OpenAI, Ollama and Anthropic endpoints; each model's calls read in its own format | [Tools](docs/engine.md#tools) |
| 🧩 **JSON answers** | `format: "json"` constrains the answer to valid JSON | [JSON](docs/engine.md#constrained-json-decoding-format-json) |
| 🌐 **Links read for the model** | With `--web`, a page linked in a message is fetched and given to the model, on that turn and the ones after; by default only https pages on public addresses | [Web](docs/engine-guide.md#web-tool-hardening-new-in-v0636) |

### Decisions

| | | |
|---|---|---|
| ⚡ **Decisions in milliseconds** | `/v1/systemone`: the model gives the probability of every option and generates nothing; 64 questions about a page in 0.66 s on one RTX 5070 Ti | [Decisions](docs/engine-guide.md#decisions-without-generation-v1systemone-new-in-v0720) |
| 🔁 **The same question, the same answer** | A decision does not move with the other questions asked beside it: bit for bit, on CPU and GPU | [Decisions](docs/engine.md#decisions-v1systemone-and-the-decision-slot) |
| 🎯 **A RAG gate that knows when to stop** | On Italian law it tells whether the retrieved text can answer: AUROC 0.90 against 0.79 for embeddings (Jev-Style 2B) | [RAG gate](docs/reflex-roadmap.md#rag-gate-italian-legal-set--rtx-5070-ti-jev-style-2b) |
| 🧾 **Decisions you can audit and correct** | Every decision has an id in the audit trail; mark it right or wrong, keep a private trace, set rules on the server, and train your own decision model with Forge | [Feedback](docs/engine.md#feedback-post-v1systemonefeedback) · [Policy](docs/engine.md#a-server-side-decision-policy-eullm_decision_policy) |

### The chat in the browser

| | | |
|---|---|---|
| 🖥️ **A chat, built in** | `http://localhost:11435/`: every sampling setting, the model's reasoning, each answer's speed; edit a message, regenerate an answer; chats kept in your browser, searched, exported and imported | [Quick start](docs/quickstart.md) |
| 📎 **Documents in the chat** | PDF, Word, Excel, PowerPoint, LibreOffice and text files attached to a message, read on the server, nothing kept | [Documents](docs/engine.md#documents-in-a-conversation) |
| 📄 **Files made by the model** | Ask for an Excel sheet, a Word document, a PowerPoint deck, a PDF or their LibreOffice twins: the model writes the content and picks the look and each slide's layout (cover, columns, a big figure, a quote, a bar chart), the engine makes the file. Any model, no tool call, no code run | [Files](docs/engine-guide.md#files-from-the-chat-excel-word-csv-and-more-new-in-01040) |
| 🗂️ **A Model hub** | The models on this machine and Hugging Face's GGUF models, each judged against your VRAM and RAM, downloaded and managed from the page | [Hugging Face search](docs/engine.md#get-apihfsearch) |
| 📊 **A live Monitor with history** | Every request, GPU load, VRAM, temperature and power as they happen, and minute by minute for 30 days; `/metrics` for Prometheus | [Monitor](docs/engine.md#get-apimonitorhistory) · [metrics](docs/engine.md#get-metrics) |

### Security and records

| | | |
|---|---|---|
| 🔒 **Nothing leaves your machine** | No telemetry, no external API | [Privacy](docs/privacy.md) |
| 📜 **An audit trail** | Every answer and every decision recorded locally: model, tokens, timing, the key used, never the text; designed for the EU AI Act's record-keeping | [Audit trail](docs/engine.md#audit-trail) |
| 🔑 **Who may use it** | API keys with quotas, allowed networks, allowed browser origins | [Security](docs/engine-guide.md#security) |
| 🛡️ **Models only the administrator changes** | With `EULLM_ADMIN_KEY`, downloading, deleting and unloading models need the admin key | [Managed server](docs/engine.md#a-managed-server-eullm_admin_key) |

### Everywhere it runs

| | | |
|---|---|---|
| 🌍 **From an ARM board to a supercomputer** | Linux, macOS and Windows; CUDA, ROCm, Vulkan, Metal and CPU builds; a 35B MoE at 10.8 tokens/s on an ARM board's CPU alone; tested on EuroHPC Leonardo, LUMI and JUPITER | [Platforms](docs/platforms.md) |
| 🔄 **Updates itself** | `eullm update` downloads the release for your build and checks its checksum | [Update](docs/engine.md#eullm-update---check) |
| 🌙 **A background service** | `--daemon`, or a systemd unit from the quick start | [Daemon](docs/engine-guide.md#run-it-as-a-daemon-background-service) |
| 🧱 **A library to build on** | Programs can compile their own binary on the engine and add to its routes and its chat | [Library](docs/engine.md#building-on-the-engine-the-eullm_engine-library) |

## Why EuLLM

- **100% local.** Prompts, documents and decisions never leave your
  machine: no telemetry, no external API, and every answer and decision
  written to a local audit trail (model, tokens, timing, never the text),
  designed for the EU AI Act's record-keeping.
- **A drop-in replacement.** The Ollama, OpenAI and Anthropic APIs on port
  11434: Open WebUI, LangChain, n8n, Claude Code, OpenCode and any OpenAI
  client work unchanged.
- **Fast where it counts.** Continuous batching serves 16 users at once at
  1,065 tok/s on a desktop RTX 5070 Ti and 1,434 tok/s on one GH200; quantized
  KV cache for long contexts; images and audio as input; large MoE models on
  small GPUs.
- **Runs everywhere.** From a Raspberry Pi to a GH200 node, with CUDA, ROCm,
  Vulkan, Metal and CPU builds of the same engine.
- **Models trained for your needs.** EuLLM Forge turns a general open model
  into a small specialist for your domain, your language and your brand,
  trained on European infrastructure and delivered as a file you own.

## Models trained for your needs

A general model knows a little about everything. **[EuLLM Forge](https://github.com/eullm/forge)** makes a
small one that knows your field: it prunes a large open model, distils it
into a smaller student, teaches it your domain, your language and your name,
and quantizes it into a GGUF that runs on a laptop with 8 GB of RAM. Your
brand is in the weights, not in a system prompt anyone can remove.

The first are for Italian law: **[`legal-it-8b`](https://huggingface.co/EuLLM/legal-it-8b)**
and **[`legal-it-4b`](https://huggingface.co/EuLLM/legal-it-4b)**, published on
Hugging Face. **`legal-it-8b` is European end to end**: it starts from
Ministral-3-8B by Mistral AI (Paris, Apache 2.0) and was trained in Italy on
the EuroHPC supercomputer Leonardo, on public Italian legislation only.
`legal-it-4b` starts from Qwen3-4B-Instruct-2507; both were trained with
supervised fine-tuning, then GRPO. They
answer from the legal texts a retrieval system puts in the prompt and cite
them: 89.0% and 85.1% on 429 held-out questions, against 80.9% and 77.6% for
the models they start from. Use them behind retrieval (as
[I3K RAG Engine](https://rag.i3k.eu) does), not in a plain chat: without the
texts they are not meant to answer. The next generation, stronger on case
law, is in training on EuroHPC Leonardo; Forge is in development,
and [the roadmap](docs/roadmap.md) says what is ready and what is next. **Want one for your domain?** We build them as a service:
[dev@eullm.eu](mailto:dev@eullm.eu).

## What's ready today

| | Status |
|---|---|
| **Engine**: inference, Ollama, OpenAI and Anthropic APIs, continuous batching, quantized KV cache, audit trail, chat UI; llama.cpp b13001 (Qwen4) | ✅ Ready, v0.10.40 |
| **Files from the chat**: Excel, Word, PowerPoint, PDF and LibreOffice files made by the model, with the look and slide layouts it chooses | ✅ New in v0.10.40 |
| **Claude Code and Anthropic's API** (`/v1/messages`), tool calls streamed | ✅ Since v0.10.20 |
| **Chat UI**: documents in a message, edit and regenerate, search, export and import; Monitor history and `/metrics` | ✅ Since v0.9.20 and v0.9.10 |
| **Chat UI**: Monitor (requests, GPU, CPU, memory), Parameters panel; on `eullm serve` too | ✅ Since v0.8.5 |
| **Chat UI**: sidebar with the chats kept in the browser, Model hub (models on this machine, Hugging Face downloads), About | ✅ New in v0.8.6 |
| **Model libraries** (`EULLM_MODEL_LIBRARIES`): other programs' model folders, read only | ✅ Since v0.8.0 |
| **Decisions** (`/v1/systemone`) | ✅ Since v0.7.20 |
| **Large MoE models on small GPUs** (`--moe-cache`), **MTP drafts** (`--mtp`), **several models at once**, **`model: "auto"`** | ✅ New in v0.7.30; the expert cache is experimental and needs one CUDA GPU |
| **Multimodal**: images and audio as input | ✅ Vision ready; audio experimental upstream |
| **Forge**: pruning, distillation, identity, quantization | 🧪 In development |
| **Hub**: EU-hosted model registry with AI Act cards | 🧪 Prototype |
| **Domain models**: `legal-it-8b` and `legal-it-4b` for Italian law, used behind retrieval | ✅ On Hugging Face |
| **Next domain models**: Italian case law, then medicine and finance | 🚧 In training |

The engine works today, on its own, with any GGUF model: you do not need to
wait for Forge or the Hub.

## EuLLM and EuLLM Pro

The engine is complete on its own, and stays free software. **EuLLM Pro** is
the same engine with what an organisation adds once many people use one
server:

| | EuLLM Engine (this repository) | EuLLM Pro |
|---|---|---|
| Inference, Ollama and OpenAI APIs, continuous batching, the models, the chat, Model hub and Monitor | ✅ | ✅ the same engine |
| Who may use the server | API keys from one shared list (`EULLM_API_KEYS`) and the networks admitted without one | a login for each person: local accounts, LDAP or Active Directory, single sign-on with OpenID Connect |
| Who changes the models | whoever holds the one admin key (`EULLM_ADMIN_KEY`) | administrators by account; roles for administrators, auditors and users |
| Which models a person may use | one list for everyone (`EULLM_ALLOWED_MODELS`) | a list for each group, filled by hand or from the directory |
| Chats | kept in each browser | on the server, for each person, the same from any computer |
| Records | an audit trail on the machine, one line per answer, naming the key used | also a request log for each person, exported as a file chained with SHA-256 and signed with Ed25519 |
| AI Act | – | a register of the AI systems, rules of use each person accepts, a draft notice for workers |
| Prepared assistants | each person's own system prompt | assistants for groups: a model, instructions and reference documents |
| Budgets and alerts | the Monitor and `/metrics` | monthly tokens for each group; alerts by webhook or email |
| Licence | AGPL-3.0-or-later, free | commercial |

In the released binaries and Docker images, the chat's administrator menu
lists the Pro pages, each saying what it does, with a link to
[eullm.eu/pro](https://www.eullm.eu/pro); none of them pretends to work.
`EULLM_NO_PRO_HINTS=1` turns them off; a build from source does not show them
unless `EULLM_NO_PRO_HINTS=0` ([details](docs/engine.md#eullm-and-eullm-pro)).
What the open engine does never moves to Pro: see
[CONTRIBUTING.md](CONTRIBUTING.md#the-open-engine-and-eullm-pro).

## Documentation

| | |
|---|---|
| [Quick start](docs/quickstart.md) | **start here**: how to start it, the options worth knowing with what each does, startup scripts, common problems |
| [Engine guide](docs/engine-guide.md) | in depth, with the measurements: using it with your tools, decisions, security, GPU memory, MoE, KV-cache reuse, daemon mode, multimodal, building from source |
| [Engine reference](docs/engine.md) | every command, flag and endpoint |
| [Platforms](docs/platforms.md) | every download, ARM, data-centre GPUs, community testers |
| [Examples](examples/README.md) | Snake and email triage with `/v1/systemone` |
| [Benchmarks](docs/benchmarks.md) | throughput and latency, with the method |
| [Why EuLLM](docs/why-eullm.md) | the problem, the comparison with Ollama, models and licenses |
| [Roadmap](docs/roadmap.md) | Forge, the Hub and the first domain models |
| [Research](docs/research.md) | what we tested and shipped, and what we set aside |
| [Architecture](docs/architecture.md) | how the pieces fit together |
| [Changelog](CHANGELOG.md) | what changed in each release |

## Build from source

```bash
# --recursive is required: llama.cpp is a submodule
git clone --recursive https://github.com/eullm/eullm.git && cd eullm
cargo build --release                     # CPU
cargo build --release --features cuda     # or rocm, vulkan, metal
./target/release/eullm run ./your-model.gguf
```

Prerequisites, Docker and the Forge and Hub setups are in the
[engine guide](docs/engine-guide.md#install-and-build).

## Contributing

Ideas, bug reports, model requests, code, documentation and hardware
reports are all welcome: open an [issue](https://github.com/eullm/eullm/issues),
or read [CONTRIBUTING.md](CONTRIBUTING.md) to send code. If you run EuLLM on
hardware we have not covered, [your report helps](docs/platforms.md#validation-and-testers).
We follow the [Contributor Covenant](https://www.contributor-covenant.org/).

**Thank you to the testers** who run EuLLM on hardware we cannot reach, and
in particular to **[Peter Hickman](https://github.com/PeterHickman)**, who
has tested every release since July 2026 on eight machines, from a
Raspberry Pi 3B to a Mac mini M4 Pro, and whose reports found the bugs that
macOS Intel and the quantized KV cache no longer have. What each tester
found: [community testers](docs/platforms.md#validation-and-testers).

## Who's behind this

EuLLM is built by **[I3K Technologies](https://i3k.eu)**, a Milan-based
deep-tech studio working on EU-sovereign AI for regulated sectors: legal,
healthcare, finance and public administration.

- **[Francesco Marchetti](https://www.linkedin.com/in/francesco-marchetti-4a7b8149/)**:
  founder, CEO and lead engineer, 27+ years in EU IT and telecommunications
  infrastructure
- Also building [I3K RAG Engine](https://rag.i3k.eu): questions on your own
  documents, answered with their sources, on your own server, built on EuLLM
  (open source, AGPL-3.0: [code](https://github.com/I3K-IT/RAG-Enterprise))
- EIC Accelerator 2026 applicant (Proposal ID 101335975)

Adjacent products operated by I3K Technologies: [CRM81](https://crm81.it)
(workplace safety vertical SaaS), [LetsAI](https://letsai.it) (multi-provider
generative AI platform).

To cite EuLLM in research, use the concept DOI
[`10.5281/zenodo.20412979`](https://doi.org/10.5281/zenodo.20412979), which
always resolves to the latest release; version-pinned DOIs and BibTeX are in
[docs/citing.md](docs/citing.md).

## License

EULLM is licensed under [AGPL-3.0-or-later](LICENSE). Use it, fork it, modify
it, run it commercially — the one condition is copyleft: if you modify EULLM
and let others use it over a network (including as a hosted service), you
must offer them the Corresponding Source of your modified version. Versions
published before the 2026-08 relicense remain available to everyone under
their original Apache 2.0 terms; this only governs new work going forward.

**I3K Technologies Srl holds the copyright** and also offers this software
under a separate commercial licence, for organisations that cannot accept the
AGPL's terms. Enquiries: **info@i3k.eu**

Because the project is licensed both ways, contributions need a Contributor
Licence Agreement — a one-line statement in your pull request. You keep the
copyright in your own work; [CLA.md](CLA.md) explains exactly what it grants
and why it is necessary.

The models we build on (Qwen 3, Mistral, Falcon 3, etc.) keep their own,
separate licenses — see [models and licenses](docs/why-eullm.md#models-and-licenses)
and each model's card.

## Support the project

- **Star this repo** — it helps more than you think
- **[Join the waitlist](https://eullm.eu)** — get notified at launch
- **Open issues** — tell us what you need
- **Share** — tell your network about local-first AI sovereignty

---

<p align="center">
  <strong>Built in Europe. Yours to run anywhere.</strong>
  <br><br>
  <a href="https://eullm.eu">eullm.eu</a>
</p>
