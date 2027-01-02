# Changelog
All notable changes to the EULLM Engine, newest first.

Entries are the user-facing changes from each release: what was added, what was
fixed, and what got faster. Documentation, CI and internal refactors are left
out on purpose, because a changelog is for deciding whether to upgrade, not for
reading the repository history. The full history is in the commit log.

Versions are the `EuLLM-v*` release tags. Binaries for every version are on the
[releases page](https://github.com/eullm/eullm/releases).

Entries for **0.6.36 and later** are written by hand. Everything below that is
derived from the commit history and reads like it: useful for tracing when
something changed, less so for understanding what it means.

## 0.10.90 — 2027-01-02

### Added
- **Export an answer as a document.** Under each answer in the chat, *Export* saves it as Word (`.docx`), LibreOffice (`.odt`), PDF or Markdown, word for word and at once. Asking the model for "the same in a Word file" has it write the text again, which takes as long as the answer did and changes words on the way.
- **Models with an MTP head write faster by themselves.** `--mtp` is now `auto`: Qwen3.5, 3.6, 3.8 and Qwen4 draft with their head without being asked, on a GPU and with one request at a time, when the head fits beside the model without taking layers from it. How many tokens ahead is measured while the model writes, and where drafts do not pay it stops. Until now it took `--mtp 2`, which on an RTX 5070 Ti brought Qwen4-35B-A3B from about 130 to 156 tokens/s. `--mtp 0` turns it off; `--mtp N` always drafts N, as before.
- **A head published in a file of its own is downloaded by itself**, once: by `eullm pull` with the model, and by `eullm run` when it is missing, also for a model file started from any folder. Only when it fits; the size is shown, and offline the model starts without it. `eullm serve` and the chat's menu use the heads already on the disk.
- **Experimental: `--mtp-model` takes a DFlash2 draft model too**, which proposes up to 7 tokens in one pass where an MTP head makes one pass per token. Only when named; nothing is downloaded or chosen by itself. On an NVIDIA card `--mtp auto` checks two or five of them at each step, by how sure the draft model is: 5.6% faster than three always with Qwen4-35B-A3B on an RTX 5070 Ti. On Vulkan, where drafts cost more, it can also choose none at each step: 14.4% faster than three always on a Radeon RX 6700 XT. Elsewhere it picks from none to 5, measured while the model writes.
- **What `--mtp auto` learns of your machine is kept for the next start.** It times its steps while it writes, and until now it began again each time. The times, and how far the drafts can be trusted, are kept in `~/.eullm/profiles`, apart for the hardware, the model and the way it is loaded: technical data only, no prompts and no answers. `eullm tuning` shows what was learned, what was chosen and why, and `--forget` deletes it; `EULLM_PROFILE_DIR=off` keeps nothing.

### Changed
- **A model that reads images drafts too**, in conversations of text alone. Until now a model loaded with its projector never did.
- **llama.cpp moves to b13876** (31 December). On NVIDIA cards it has faster kernels for reading prompts with MoE models, Qwen4 among them; on Vulkan a faster one for hybrid models such as Qwen3.5, and the fix of a rare crash with several threads. New models: GLM-5.4 (text) and Microsoft's BitNet b1.58 2B4T.
- **Tables in Word, LibreOffice and PDF files are laid out by what they hold.** Each column is as wide as its text needs, where all had the same width and an ID took as much room as a paragraph, and a report full of tables takes fewer pages. The header is repeated on every page a table goes on to, and a row is no longer broken across two pages unless it is very long. Bold, italic and code inside a cell are kept.

### Fixed
- **Numbered lists keep their numbers** when text or bullets come between their items: each item started again from 1, in the chat and in the files made from it.
- **A PDF no longer loses the end of a very long table row**, which went past the foot of the page, nor leaves a heading at the foot of a page with its table on the next.
- **Asterisks between spaces stay.** `2 * 3 * 4` lost them, read as italic, in the chat and in the files made from it.
- **A table written without the outer `|`** is a table in Word, LibreOffice and PDF files too, as it already was in the chat.

## 0.10.80 — 2026-12-31

### Changed
- **`--mtp` with a MoE model that does not fit in VRAM needs no other option.** The expert cache now comes on by itself with `--mtp` too, by the rule it follows without it; until now `--mtp` turned it off unless `--moe-cache auto` was given. The head's experts, for a head in the model's own GGUF, stay on the GPU instead of going to RAM with the others, where the CPU computed them at every draft. The cache is then sized by measuring the VRAM left beside the model and the head, as it is without drafts, instead of staying at the first estimate. On an RTX 5070 Ti at `--ctx-size 32768`, Qwen4-35B-A3B UD-Q4_K_M with `--mtp 2` goes from 142 to 156 tokens/s on a text and from 146 to 168 on Python, without the separate head file it needed for the first figures; it writes about 130 without drafts. `--moe-cache off`, a size in MiB, `--cpu-moe` and `--n-cpu-moe` still decide where they are given. Without `--mtp` nothing changes.

### Fixed
- **The head of `--mtp-model` loads on the model's GPU.** With an expert cache on an NVIDIA card beside a card of another make, the model went to the first and the head to the one with the most free memory: on a PC with an RTX 5070 Ti and a Radeon RX 6700 XT, Qwen4-35B-A3B wrote 18 tokens/s, and 144 with the head on the 5070 Ti.
- **`eullm serve` counts the file of `--mtp-model` when it sizes a model**, as `eullm run` already did: the head could find no VRAM left, and the model then ran without drafts.
- **Qwen4 no longer waits for the disk at every token.** Qwen4-35B-A3B has a lookup table of 10.73 GiB, and llama.cpp leaves a table above 4 GiB in the model file even when the rest is read into memory: each token read 16 rows scattered over it, and from a USB hard disk a PC with an RTX 5070 Ti wrote 4 to 11 tokens/s with the CPU and the GPU idle. The table is now read into memory with the rest when the free RAM holds it, together with the experts kept there and at least 4 GiB to spare (Linux, outside a cgroup memory limit). The load takes longer by the time it takes to read the table. Where it does not fit it stays in the file as before, and a line at the start says so. `--mmap` leaves it in the file. The other models whose table llama.cpp leaves in the file follow the same rule (Gemma 4, DeepSeek 4.1 and Hy V4 Flash, when it is above 4 GiB); nothing changes for the rest.
- **A document attached with tracked changes is read as it is now.** In a LibreOffice text (`.odt`) the model also read what had been deleted, as if it were still there, and each comment in the middle of the sentence it was about. Deleted text is now left out, and a comment is on a line of its own after its paragraph, as `[Comment by <author>: …]`. In a Word document text that had been moved was read twice, where it was and where it is. A document already in a chat keeps the text it was read with: attach it again.
- **A table in the chat keeps its columns when a cell holds a pipe.** A pipe written `\|`, in text or in code, started a new column and pushed the rest of the row to the right.

## 0.10.71 — 2026-12-25

### Fixed
- **The ROCm builds for consumer Radeon cards are back.** 0.10.70 came out without `eullm-linux-x64-rocm-consumer` and `eullm-windows-x64-rocm.zip`: a function new in llama.cpp b13685 needs a compiler library those two builds do not link. Nothing changes on the other builds: from 0.10.70 there is no need to update them.

## 0.10.70 — 2026-12-24

### Added
- **Mistral 5 (NemoChonk).** Mistral 5 Nano and Flash load instead of failing with `unknown model architecture: 'nemochonk'`.
- **A MoE model whose experts nearly fill the RAM is read into memory by itself when the free RAM holds them.** Until now it was, without `--no-mmap`, only if a quarter of the whole RAM was left over: Mistral 5 Nano on a 60.7 GiB PC missed that by 0.7 GiB, stayed mapped, and wrote 4.4 tokens/s from the hard disk instead of 66. Now 4 GiB of the RAM free at that moment, or a sixteenth of it, are enough to leave (Linux). Models that were read into memory before still are. When the RAM is short, the load says it will be slow and how much to free.
- **A long load says how far it is.** After 3 seconds a line in the terminal shows the GB read, the total, the time taken and about how long is left; in a log file a line every 30 seconds. Where the system does not say how much of the file has been read (macOS and Windows, before llama.cpp starts placing the model), it shows the time alone.

### Changed
- **llama.cpp b13685.** On NVIDIA cards the MoE expert cache (`--moe-cache`) finds and uploads the experts of a decode step without going back to the CPU at every layer, where the experts of a step fit in the cache; where they do not, it works as before. Fixed upstream: word splitting in the GPT-4o and Tekken tokenizers, an out-of-bounds write in MoE products on CUDA, several jinja filters. A request with tools and `tool_choice: "none"` now tells the model in the prompt not to call them.
- **The first answer on a Vulkan card takes longer.** The shaders are now compiled when the card first needs them, at every start, instead of being built into the binary.
- **Building with Vulkan** no longer needs `glslc` or the SPIR-V headers; it needs Python 3 and downloads the sources of the shader compiler (Shaderc).

## 0.10.60 — 2026-12-22

### Fixed
- **The macOS binaries are back.** 0.10.50 came out without `eullm-macos-arm64` and `eullm-macos-x64`: a system header the MoE expert cache needs is no longer included on macOS since llama.cpp b13119, and the engine did not compile there. Nothing changes on Linux and Windows.

## 0.10.50 — 2026-12-21

### Added
- **The Model hub finds an account's own models first.** A search for one word that is an account's name (`domyn`, say) lists that account's GGUF repos before other people's copies and conversions, whatever the case typed. A repo with no GGUF file in it now says so and lists the GGUF conversions of it that Hugging Face links to the original (its model tree), or, where there are none, those found by its name; each opens like a search result.

### Changed
- **llama.cpp b13119.** Qwen4 (`qwen4exp`): GGUFs with fused QKV projections, MTP drafts normalized as vLLM and SGLang do (more drafts kept, the same answer), control vectors, and decoding with a q8_0 KV cache that no longer slows down as the conversation grows. Vulkan decodes faster (each block dequantized once per row, Flash Attention split_k). Fixed upstream: argmax returning -1 on rows of only -inf on CUDA, an int32 overflow in detokenization, a jinja comparison that ignored its operator.

### Fixed
- **A large model on several GPUs of the same kind loads on all of them again.** Since 0.10.0 the engine measures each GPU's speed and fills the fastest first, for two cards of different makes in one machine; on identical GPUs, whose speeds differ by a few GB/s, that order piled the layers onto the first few and left the others empty. GLM-5.3-Flash (200 GB) on the eight GPUs of a LUMI-G node got 16, 14, 0, 0, 15, 0, 0 and 2 layers, and the fifth GPU ran out of memory at load, where every engine before 0.10.0 loaded it whole. GPUs within a tenth of each other's speed now share the layers across all of them, in proportion to the memory each can give (what stays free on the first for a projector or a companion model included); cards of different speeds still fill the faster first.
- **Muse Glimmer, Muse Spark and GPT-OSS answers reach the chat.** Their messages open with `<|message|>` (`to=self<|message|>` the reasoning, `to=user<|message|>` the answer), and the engine took that marker out of every answer, as a stray one other models leak, before llama.cpp's reader of their format could find it. Muse-Glimmer-1.5-30B's answers came to the browser chat empty and to the terminal chat whole, reasoning and markers in it. The marker is now left to the reader wherever the model's format is read, and still taken out where it is not.
- **Models pulled from Hugging Face are checked against their SHA-256.** A `hf.co/…` pull (from the Model hub too) was saved unverified, with the warning "No integrity digest recorded … downloaded without SHA-256 verification", although Hugging Face publishes the SHA-256 of every GGUF. Each file and shard, and the projector, is now checked against it before it is put in place; a file that does not match is deleted and the pull fails. When the Hub cannot be asked, the download goes on as before, unverified, and the log says why.

## 0.10.40 — 2026-12-05

### Added
- **Files from the chat: Excel, Word, CSV, JSON, HTML and more.** Ask for a file and the answer carries it as a card with a Download button and a menu to save it as another format: the model writes the content as text in a `file:<name>` block, the engine makes Excel and LibreOffice Calc sheets (`.xlsx`, `.ods`: a sheet per Markdown table, numbers as numbers, the header bold), Word and Writer documents and PDFs (`.docx`, `.odt`, `.pdf`: headings, lists, tables, bold and italic) and PowerPoint and Impress presentations (`.pptx`, `.odp`: a slide per heading; a blue cover, a title band, real tables and slide numbers in PowerPoint) from it, and text formats download as written. PDFs use the standard fonts, which cover the Latin alphabets and `€` but not Greek, Cyrillic or Chinese. Works with any model, small ones included, since no tool call is needed. The chat tells the model how only on turns that ask for a file; **Make files** in the parameters turns it off. Also for other clients: `POST /api/files/render?name=<file name>`.
- **The model chooses how a file looks.** A front matter at the top of the file's block (`theme: dark`, `color: #0B6E4F`, `font: Georgia`) sets the accent and the font of Excel, Word, PowerPoint, OpenDocument files and PDFs (a dark theme or a background colour for presentations), and a `layout:` line under a slide's heading draws it as a cover, a section divider, columns, a large figure, a quote or a bar chart of its table. The engine draws them, so nothing the model writes is run; without them the look is EuLLM's. Each line of text on a slide is a line of its own. The `layout:` line is read however the model writes it, as a heading (`## layout: cover`), in bold or in a comment, and left out of documents; a `number` slide whose title is the figure (`# 68%`), and a `quote` slide whose title is the quote, are drawn with it, without a title band. In a PDF a heading stays on the page of the lines under it, a heading of two lines too, and what models put in titles no longer comes out as `?`: emoji are left out, and arrows, `≥`, narrow spaces and bars drawn in `█` get a stand-in the standard fonts have.

### Fixed
- **With `--web`, a page linked in the chat stays read on the turns after it**: only the links of the last message were fetched, so on the next turn the page was gone. Qwen4-35B-A3B, asked for a presentation after summarising eullm.eu, saw its own summary with no page behind it, told the user it had been made up and that it could not browse. The links of the latest message that has any are read on every turn now, a page kept in memory for ten minutes so that it is not fetched each time.
- **The chat no longer keeps an old version of itself after an update**: its script was cached for five minutes, so a browser could talk to an updated engine with the instructions of the version before. The page is now asked for again on every load.

## 0.10.30 — 2026-12-04

### Added
- **llama.cpp b13001: Qwen4.** Qwen4-35B-A3B loads and answers: 0.10.20 stopped at "unknown pre-tokenizer type: 'qwen4'". Its chat template and tool calls come with it. Three more architectures: Clef-Omni (`clef-omni`), Ergo (`ergo`) and MiniCPM5 MoE (`minicpm5_moe`). Upstream also tuned Vulkan's Flash Attention for RDNA3/4 cards.

## 0.10.20 — 2026-11-28

### Added
- **llama.cpp b12767** (llama.cpp 1.1.0): Inkling 2's graph does fewer operations per token (part of what Unsloth's own build gained), and two new architectures, Hunyuan V4 Flash (`hy_v4_flash`) and RAON-1 (`raon1`).
- **Anthropic's Messages API, `/v1/messages`: EuLLM in Claude Code.** Point Claude Code at EuLLM with `ANTHROPIC_BASE_URL=http://localhost:11434`, `ANTHROPIC_MODEL=<a model of yours>` and `CLAUDE_CODE_MAX_CONTEXT_TOKENS=<the server's -c>`, and it runs on a local model: tried with Claude Code 2.1.332 on Qwen3.8-27B, listing a folder, reading and editing a file. Tool calls, thinking when asked for, and streaming in Anthropic's events, the reasoning and the text as the model writes them; errors in Anthropic's shape. Also tried with OpenCode, on `/v1/chat/completions`. Images in a message are not read yet. Setup and limits in the engine guide.

### Fixed
- **`--cpu-moe` and `--n-cpu-moe` given by hand put whole layers in RAM too**: the sizing counted the experts those flags keep in RAM as if the GPU had to hold them, found the model too large for the card and moved whole layers to the CPU besides. Qwen3.8-Flash-Next IQ2_XS with `--cpu-moe` loaded 10 of its 48 layers on a 16 GB GPU and wrote 6.3 tokens/s; Inkling 2 Mini with `--n-cpu-moe 7` wrote 35.5 tokens/s against llama-server's 42.8 with the same flag. Now only what stays on the GPU is sized, in `eullm run` and in the models `serve` loads. The engine's own choice of experts in RAM, without those flags, was not affected.
- **Inkling 2 Mini UD-Q4_K_XL ran out of VRAM on a 16 GB GPU** (`-c 16000`, RTX 5070 Ti alone): with some experts in RAM, reading a prompt runs their layers on the GPU on copies of them, and Inkling's loop keeps those copies until its last pass, so sending more experts to RAM freed nothing and the sizing loaded a split it had measured not to fit. Where no split fits, the engine now runs the experts in RAM on the CPU while reading prompts (llama.cpp's `op_offload` off): prompts are read more slowly, the model loads, and the log says so.
- **A MoE model on two GPUs lost the expert cache**: with a second card the cache was turned off, a rule of the llama.cpp before b12767, whose cache took one GPU. Qwen3.8-Flash-Next IQ2_XS on an RTX 5070 Ti and a Radeon RX 6700 XT wrote 23.6 tokens/s with the experts of 28 layers read from RAM uncached, against 74.4 on the 5070 Ti alone with the cache. Now a MoE model with the cache goes to the NVIDIA card alone, with the cache and the prompt prefetch, where the other card is on Vulkan: on Vulkan a MoE layer costs more than the cache saves (35.3 tokens/s with 10 layers on the Radeon). A dense model still uses both cards. With two cards of the CUDA backend the first caches and the other holds the last layers whole, as many as llama.cpp measures to fit. The summary at start shows the cache the load really made, not the plan's figure.
- **Answers to requests with tools stream again**: with tools in a request (Claude Code and OpenCode always send them), `/v1/chat/completions` generated the whole answer and sent it in one piece, so a coding agent showed nothing for as long as the model wrote, 17 minutes for a small game on Qwen3.8-27B. The reasoning and the text now go out as they are written, and each tool call whole once the answer is complete.
- **Tool calls the model wrote out of place are no longer lost**: a call written before the model closed its reasoning, or in a form the model's template parser refused, was dropped, and the client ended its turn with nothing to do. Qwen3.8-Flash-Next IQ2_XS in OpenCode stopped every few turns after "Let me read the file". Such calls are now read from the whole answer, in the XML or the JSON form Qwen models write, and an answer left entirely inside the reasoning is given as the answer's text. The log says when either happens.
- **q4_1 keys are raised to q8_0 without flash attention too**: over 5,390 runs on qwen3-0.6b (every key and value type, flash attention on and off, temperature 0.0 to 1.0), the 22 answers that never ended and ran to the token limit all had `--cache-type-k q4_1` with `--no-flash-attn`, one in 18 of those runs. Four-bit keys are now raised whatever flash attention does; q5_0 and q5_1 are the smallest key caches that hold.
- **A MoE model with the expert cache crashed without flash attention**: with `--no-flash-attn`, Qwen3.8-Flash-Next at `-c 65536` on a 16 GB card kept the expert cache sized for flash attention, and the first long prompt ran CUDA out of memory and aborted the server. The cache is now sized beside the context really made and the room attention without flash attention takes (heads × micro-batch × context × 2 bytes); the larger micro-batch for experts in RAM is not tried without flash attention, which also ends the out-of-memory lines the load logged.

### Performance
- **A dense model on two cards writes faster**: Qwen3.8-27B UD-Q4_K_M on an RTX 5070 Ti and a Radeon RX 6700 XT at `-c 32768` writes 29.6 tokens/s, against 22.0 with 0.10.10 on the same machine; more of the model stays on the faster card. A MoE model that uses the expert cache next to a Vulkan card goes from 23.6 to 76.0 tokens/s (Qwen3.8-Flash-Next IQ2_XS, see Fixed).

## 0.10.10 — 2026-11-25

### Added
- **The Windows CUDA download uses a card of another vendor too.** `eullm-windows-x64-cuda-13.1.zip` now carries Vulkan beside CUDA, as the Linux CUDA binary has since 0.10.0: an AMD or Intel Arc card next to the NVIDIA one computes its own layers, the faster card filled first, without building the engine yourself. On Windows the Vulkan library comes with every vendor's graphics driver, so there is nothing to install; on a PC with an NVIDIA card alone the ZIP runs as before. The Microsoft Store package, which carries the same CUDA build, gets it too. Built and checked by CI, not yet run on a Windows PC with two cards: reports welcome.

### Fixed
- **`--cache-type-k q4_0` with `--no-flash-attn` wrote gibberish**, from 0.9.50: the answer ran on to the token limit, several times slower, on every machine tested (CPU, Metal, Jetson, Raspberry Pi). Before 0.9.50 that combination silently used f16 keys; since 0.9.50 the keys were really q4_0, which llama.cpp does not handle without flash attention either. A q4_0 key cache is now raised to q8_0 with or without flash attention, as it already was with it, and a line says so. Without flash attention, q4_1 and q5_0 keys work, if you need keys smaller than q8_0. Found by [@PeterHickman](https://github.com/PeterHickman), whose tests on seven machines at every release caught it (#140): thank you, Peter.

## 0.10.0 — 2026-11-24

### Added
- **The Linux CUDA binary uses a card of another vendor too.** `eullm-linux-x64-cuda-13.1` now carries Vulkan beside CUDA: an AMD or Intel Arc card next to the NVIDIA one computes its own layers, the faster card filled first, without building the engine yourself (Qwen3.8-27B on an RTX 5070 Ti and a Radeon RX 6700 XT: 25.6 tokens/s, against 7.4 on the 5070 Ti alone). The datacenter and Windows CUDA binaries stay CUDA only.
- **A build with Vulkan starts where Vulkan is not installed.** The Vulkan library (`libvulkan.so.1`, `vulkan-1.dll`) is opened when the engine starts instead of being required to start it, so the same binary can carry Vulkan beside CUDA for a card of another vendor and still run in a CUDA container or on a server that has no Vulkan.
- **Where a missing Vulkan costs speed, the engine says so in plain sight**, not in a log line: with an AMD or Intel Arc card in the machine that only Vulkan can use, a box on the terminal and a banner at the top of the chat name the idle card and the command that installs Vulkan (`sudo apt install libvulkan1 mesa-vulkan-drivers`, or the Fedora and Arch equivalents). A build whose only GPU backend is Vulkan stops instead, with the same command, unless the CPU is asked for with `--gpu-layers 0`: before, it did not start at all, with the system's own "cannot open shared object file". On a machine with NVIDIA cards only, nothing is shown.

## 0.9.60 — 2026-11-24

### Added
- **Every answer is read in its model's own format**, as llama.cpp knows each family's (the parser llama-server reads answers with): the reasoning apart from the answer, and the model's markers out of both, for Qwen3, DeepSeek-R1, Gemma 4, GPT-OSS, Inkling 2 and the families a llama.cpp update brings, on the API, the chat and the terminal alike. Until now EuLLM knew three formats by hand, and a new family showed its markers until it was taught a fourth. A model whose GGUF has no template is read as before.

- **Two cards of different vendors in one machine**, such as an NVIDIA and an AMD one: an engine built with `--features cuda,vulkan` puts the model on both, each card computing its own layers: the faster card, measured at load, takes as many layers as fit on it, the other the rest. QwQ-32B Q4_K_M on an RTX 5070 Ti and a Radeon RX 6700 XT writes 20.5 tokens/s, against 4.6 on the 5070 Ti alone with a third of its layers on the CPU (see "Two cards of different vendors" in `docs/engine-guide.md`). Until now such a build did not compile, and the sizing would have counted the NVIDIA card twice, once for each backend that sees it.

### Fixed
- **A MoE model whose compute buffer outgrew its reserve failed to load** (Inkling 2 Mini with `-c 16000` on a 16 GB GPU: 7 GiB for prompts read 2048 tokens at a time with experts in RAM, where the sizing had kept 1.4 GiB, and still 1.8 GiB at 512, where it had kept 320 MiB). Where `--fit` keeps the experts of some layers in RAM on one GPU, the engine now asks llama.cpp, before loading, what the model, its context and its compute buffer will take on the GPU, and moves the experts of whole layers between RAM and VRAM until that fits beside what has to stay free, and stops where moving them frees nothing (Inkling 2 reads its weights more than once a pass, and the GPU keeps the copies of the experts in RAM until the last read: each layer sent to RAM costs its weight again in compute buffer); the larger micro-batch it picks by itself for experts in RAM goes back to 512 where it would cost more than a few layers of experts on the GPU. The log says what was measured and what changed, and the startup summary shows the split the model was loaded with (on `serve` too, which showed the flags). A micro-batch that still does not fit falls back to 512 at load; when even that does not fit, the message names the compute buffer and `--n-cpu-moe` besides the context, and the engine exits with it instead of crashing on CUDA's "driver shutting down".
- **Tool calls with Gemma 4, Inkling 2 and the other models whose markers are special tokens** (0.9.50): no call came back, and the answer held the raw markers, `<|turn>model` and `<|channel>thought` among them. The llama.cpp of 0.9.50 matches those markers by token id, and the engine reads text; it matches them as text again.
- **The terminal chat (`eullm run`) showed Inkling 2's block markers** and every model's reasoning as raw text: it prints the reasoning dimmed, then the answer, and keeps only the answer in the conversation.
- On the Ollama endpoints without `think`, the reasoning left in the answer is between `<think>` tags for every model; Gemma 4's came in its own channel markers.
- **Inkling 2 read the whole conversation again at every turn**: the check that a slot's sliding window still holds what the next token sees read, on a model that is also recurrent, the position of the recurrent state (the last token), failed every time, and the engine fell back to reading the prompt from the start, with a warning in the log. On those models the recurrent state decides how far a slot can go back, and a saved state keeps the window with it, so the check is skipped there.
- **Gemma 4 takes a quantized KV cache** (`--cache-type-k q8_0 --cache-type-v q8_0`): the engine held it to f16, for a llama.cpp that could not use one with its 512-wide global layers; the current one can. Gemma 4 E4B at 512k tokens of context then fits whole on an RTX 5070 Ti and writes 118.9 tokens/s, where at f16 two layers went to a second card and it wrote 67. Where a backend still refuses it, the load falls back to f16 by itself.
- **The projector of a model with sliding-window layers went to RAM with VRAM to spare** (`eullm run`): deciding where it goes, the sizing charged each window layer of Gemma the whole context, more than 15 GiB of KV cache for Gemma 4 E4B at 256k tokens where llama.cpp allocates 4, so images were encoded on the CPU beside 5.4 GiB of free VRAM. It now reads the model as every other sizing step does.
- **The terminal chat** (`eullm run`): `exit` or `quit` typed on their own end it, as `/bye` does, instead of going to the model; and once the chat is in use the log shows only warnings and errors, so how each prompt was read no longer appears between the question and the answer (`RUST_LOG` still shows it).

## 0.9.50 — 2026-11-23

### Added
- **Inkling 2 models** run: llama.cpp is updated to b12632 (23 November), which adds their looped architecture (`inkling2_loop`), as published by ggml-org and in the `Mainline_Support` folder of Unsloth's repository (the files at the root of Unsloth's repository are for its own fork). Until now they failed to load with "unknown model architecture". Their reasoning and answer, which Inkling writes as blocks between special markers, reach the chat apart and without the markers.

## 0.9.40 — 2026-11-23

### Added
- **Tools on `/api/chat`**, as on `/v1/chat/completions`: the request's `tools` reach the model's own template, and the calls come back in Ollama's shape, `message.tool_calls[].function.{name, arguments}` with the arguments an object, streamed or not. They also work in a conversation with images or audio, which only `/api/chat` reads. Until now `/api/chat` ignored `tools` and never returned a call. With `"stream": true` the answer arrives whole, since a call exists only once it is complete.

- **A build from source no longer shows the EuLLM Pro pages** in the chat's administrator menu, unless `EULLM_NO_PRO_HINTS=0`: whoever builds the engine is most often working on its code. The released binaries and the Docker images still show them, and `EULLM_NO_PRO_HINTS=1` still turns them off there.

### Fixed
- **`--no-flash-attn` with a quantized value cache** (`--cache-type-v q4_0`, `q8_0`…): llama.cpp refuses that combination, and the engine found out only when the context failed, then fell back to f16 for the key cache too and still showed the quantized types and their memory in the startup summary. Now the value cache is f16 from the start, the key cache keeps the type asked for, and a line says so; the summary shows the types the context really uses, also after a fallback because the GPU would not allocate a quantized cache. It also says `off (--no-flash-attn)` instead of `disabled (auto-detect)`.

## 0.9.30 — 2026-11-22

### Added
- **EuLLM Pro in the administrator's menu.** The sidebar lists the pages the Pro edition adds (People and access, AI Act compliance, Assistants for groups, Budgets and alerts), each saying what it does and what this engine does instead, with an example and a link to eullm.eu; and a line, which can be closed for good, where the engine meets a real limit: an API key everyone shares, requests that do not say who sent them. Only the administrator sees them: on a server with `EULLM_ADMIN_KEY`, only once the page holds the key. Nothing changes in the chat. `EULLM_NO_PRO_HINTS=1` turns all of it off, for whoever redistributes the engine.

### Fixed
- **The chat opens in a browser when API keys are on** (`EULLM_API_KEYS`): `http://<host>:11435/?api_key=<secret>`. Until 0.9.20 the page's scripts and styles were refused for lack of a key (a browser sends none when it fetches them), and the page stopped as soon as it read the key from the address, so the chat could not be used on a server with keys. The page's own files are now served without a key on the chat's port; everything the page reads, and the API port, still needs one.
- `url` 2.5.9, for RUSTSEC-2026-0592 (a crafted `blob:` address could crash a program reading its origin).

## 0.9.20 — 2026-11-21

0.9.10 was tagged but never published: its release stopped before building
anything, on a test of the Forge that a new transformers release had broken.
0.9.20 is the first build with everything listed under 0.9.10, and adds what
follows.

### Added
- **Documents in the chat.** The 📎 button (or dropping files on the chat) attaches PDF, Word (`.docx`), LibreOffice (`.odt`, `.odp`, `.ods`), PowerPoint (`.pptx`), Excel (`.xlsx`, `.xls`) and text files (`.txt`, `.md`, `.csv`, `.json`, `.html`, source code), several at once and beside an image or audio clip. The text stays with the message it came with and goes again with every later turn, so a follow-up question still has the document. When the documents do not fit the model's context, each long one keeps the passages that best match the newest question, marked as cut, and the model is told so: a 16-page regulation asked about one article in an 8k context keeps that article. Spreadsheets arrive as Markdown tables, which small models read far better than tab-separated rows. A scanned PDF has no text and says so (attach its pages as images); the old `.doc` and `.ppt` are refused with the same advice. Nothing is kept on the server. Other clients can do the same: `POST /api/documents/extract` returns a file's text, and a chat message carries it in `documents` (see "Documents in a conversation" in `docs/engine.md`).
- **Edit a message, regenerate an answer.** A message of yours can be changed and answered again (what came after it is replaced), and the last answer regenerated, also after an error or a stop.
- **Search, export and import chats.** The sidebar searches chats by title and text; a chat downloads as Markdown or as JSON, and a JSON one opens again with Import.
- For programs that build their own binary on the engine: the chat page can keep its conversations somewhere other than the browser (`window.eullm.setChatStore`), for example on their server for the person logged in.

## 0.9.10 — 2026-11-21

### Added
- **The Monitor keeps a history, and runs whether anyone watches or not.** It used to sample the machine only while its page was open, stop when the tab lost focus, and forget everything after two minutes, so a remote or central watch could not say when last night's peak was. The sampler now starts with the server and keeps an hour of seconds in memory, and every minute it writes a row with the minimum, the mean and the maximum of each figure (CPU, memory, disk reads, each GPU's load, VRAM, temperature and power, answer tokens per second, requests running), beside the events (server started, model loaded or unloaded, a request the engine failed, images scaled down to fit). One file a day in `EULLM_METRICS_DIR` (`~/.eullm/metrics`, `/data/metrics` in the Docker images), about 1 MB a day with one GPU, kept 30 days by default and up to a year (`EULLM_METRICS_RETENTION_DAYS`). New endpoints: `GET /api/monitor/history` (any range, merged into steps that keep the peaks), `GET`/`PUT /api/monitor/storage` (the space each day takes, and the retention, saved so a restart keeps it), `DELETE /api/monitor/history?before=` (delete the old days). `GET /api/monitor?since=` returns only the samples a page does not have yet.
- **The Monitor page shows that history**: 15 minutes, an hour, 24 hours, 7 or 30 days, each figure with its lowest-highest band and its peak marked with the time, the events on the charts and in a list, and a panel with the space the history takes, day by day. It no longer stops and starts over when the tab is hidden: it reads the seconds it missed.
- **Changing the history's retention or deleting it needs an admin key** (`EULLM_ADMIN_KEY`, sent as `X-Admin-Key`; the page asks for it and keeps it in memory only). Without it, neither is possible over the network, whoever opens the chat. Five wrong keys from one address lock it out for 15 minutes, and every change is logged with the address.
- **A server whose models only the administrator changes.** With `EULLM_ADMIN_KEY` set, downloading, deleting and unloading models need the key (the chat's Model hub asks for it), and a request's `keep_alive` is honoured from an administrator only, so nobody who opens the chat unloads the model the office uses. `EULLM_ALLOWED_MODELS` limits the models a request may name: another is refused before it loads, and the model lists show only the allowed ones.
- **Programs can build their own binary on the engine.** The engine is a Rust library too (`eullm_engine`): a distribution calls `run_with_extensions` and adds routes and middleware in front of both listeners, names the caller for the audit trail, and adds a script to the chat page, with the command line and everything else unchanged. `eullm` itself is unchanged. See "Building on the engine" in `docs/engine.md`.
- **`GET /metrics`** in Prometheus's format, on the API port, for a central Prometheus or Grafana: served only with `EULLM_METRICS_TOKEN` set, sent as a bearer token. The token is read-only and apart from the admin key.

### Fixed
- **A vision model whose larger micro-batch does not fit loads without an out-of-memory error in its log.** With its projector, a model like Gemma 4 raises its micro-batch so that images keep their full resolution; where that did not fit (Gemma 4 31B with 16 slots on an A100), llama.cpp logged `ERROR … out of memory` before the engine fell back to the usual micro-batch, and the load looked failed though the model ran. The engine now checks first whether it fits, and where it does not says so in one line and reads images scaled down to fit, as llama-server does.

## 0.9.1 — 2026-11-20

### Added
- **A model with a projector (Gemma 4, Gemma 3, Qwen-VL and the other vision models) answers several requests at once.** It was served one request at a time whatever `--batch-size` said, text requests included: on Leonardo, Gemma 4 31B with `--batch-size 8` answered 20 of 200 text requests in 25 minutes, where llama-server answered 198 in 6.5. It now runs in batches like any other model; a request with images reads them into its own slot, as llama-server does, and the requests already answering wait for that one step and then go on beside it. On an RTX 5070 Ti, Gemma 4 12B with its projector writes 291 tokens/s with four requests at once against 93 with one, and a chat with photos goes on while other requests are answered. Images keep the resolution 0.9.0 read them at: on Gemma and the other models that need an image whole in one micro-batch, the micro-batch is raised to the largest image (1089 tokens on Gemma 4 12B), which costs some VRAM (on that model with 4 slots at `-c 32768`, KV 2.4 to 3.4 GB and 150 MiB of compute); `EULLM_IMAGE_MAX_TOKENS=512` scales images down to fit instead, as llama-server does. A conversation with an image is read whole on every turn. `--batch-size 0` still serves such a model one request at a time, and `--mtp` does not draft for it.
- **`--no-mmproj`**, on `run` and `serve`: every model loads without its projector, for a multimodal model used for text alone (RAG, rewriting, grading). The projector's memory and the larger micro-batch go to the context, and a request with images or audio is refused with an error that names the flag.

### Fixed
- **Gemma models take much less memory for their context.** The layers that see only the last 1,024 tokens (50 of Gemma 4 31B's 60, 40 of the 12B's 48; Gemma 2 and 3 and gpt-oss have them too) kept the whole context, as llama.cpp does unless told otherwise; llama-server keeps only their window. Gemma 4 31B at `-c 49152` with 8 slots asked for 38.4 GB for those layers alone and failed to load on a 64 GB A100 where llama-server ran; they now take 9.6 GB. On Gemma 4 12B with 4 slots at `-c 32768` the context's KV is 2.4 GB instead of 10.7. Conversations still reuse what the previous turn read: when the window has moved past where the next prompt parts from it, the window kept at that point is restored, or the prompt is read again, rather than answering without the tokens it no longer holds.
- **Sizing counts the KV cache of Gemma 4 as it is.** Its KV heads are given per layer, which sizing could not read: it charged about 0.4 GB where 13 GB were needed, said the model "fits fully", and the load then failed for lack of memory. Each layer is now counted with its own heads and its window, and the startup banner shows the KV cache llama.cpp allocates.
- **`/v1/chat/completions` returns the reasoning apart, in `reasoning_content`** (`delta.reasoning_content` as it streams), as llama-server does, and `content` holds only the answer. Gemma 4's `<|channel>thought…` came at the head of `content`, and was there even when the request asked for no reasoning. Whether the model reasons now follows the first of `think`, `chat_template_kwargs.enable_thinking` (llama-server's, which many OpenAI clients send) and `reasoning_effort` (`"none"` turns it off) a request carries; with none of them it reasons, as before.
- **The chat stops following the answer at the first turn of the wheel upward.** Stopping it took several energetic turns, some of them undone as the next token brought the page back down. A click in the messages, Page Up and a finger on a touch screen stop it too; it follows again when you scroll back to the bottom, send a message or click "Jump to latest".
- **A large MoE model with its experts in RAM loads where the expert cache left too little VRAM for the rest of the context.** `--moe-cache auto`, and the cache EuLLM turns on by itself, sized the cache before counting all that the context needs beside it: with several requests (`--batch-size` 8 or 32) and a wide model, the context then failed to load with "out of memory" and the server stopped. The cache now gives way: it shrinks to the largest size with which the context loads, still leaving room for the first request, and the log says by how much. Found with GLM-5.3-Flash on one 64 GB GPU of LUMI-G, where a 52 GiB cache left no room for the 2.7 GB the context asked; a cache size given in MiB is still used as given.
- **A MoE model too large for its GPUs loads across several of them where it used to overflow one.** When the experts of the first layers have to stay in RAM, `--fit` counted the room on all the GPUs together, and llama.cpp then gave each GPU the same number of layers: the first GPU got the light layers whose experts are in RAM, the last one only whole layers, more than it holds. GLM-5.3-Flash and DeepSeek-V4-Flash on two 64 GB GPUs of LUMI-G stopped at load, the second GPU asked for 90 GB. Now the layers are weighed and the first GPUs get more of them, so that each GPU holds what it can (`--tensor-split`, chosen for that load and printed in the log); if that is not enough, the experts of one more layer go to RAM. A `--split-mode` or `--tensor-split` of your own is used as given.

### Changed
- **The repeat penalty is off by default on `/v1/chat/completions` and in the chat**, as llama-server has it; Gemma and Qwen3 recommend none. Ollama's 1.1 over the last 64 tokens counted the newlines, `###` and `**` a Markdown answer repeats all the time, and pushed Gemma 4 into joins like "anal### Il problema". `/api/chat` and `/api/generate` keep 1.1 for Ollama's clients, and a request that sends `repeat_penalty` gets it. A 1.1 the chat's Parameters panel kept from before gives way to the new default; a value chosen since is kept.

## 0.9.0 — 2026-11-14

### Changed
- **llama.cpp moves to its 1.0 release** (v1.0.0, 76 commits after 0.8.9's b12283). On NVIDIA GPUs from Ampere on, products of 2 to 24 tokens at once, the case of several requests answered together and of the drafts `--mtp` checks, have a kernel of their own; BF16 projections with few rows run faster at small batches; MoE matrix products skip empty tiles; ROCm 7 and newer (the RDNA and Windows ROCm builds) keep one BLAS workspace instead of allocating one per call. Several requests at once are answered faster: on JUPITER's H100, Qwen3.6-27B writes 44% faster with four requests, 35% with sixteen and 13% with thirty-two; on an RTX 5070 Ti, Qwen3-14B writes 6% faster with four and 10% with eight. One request at a time, and AMD GPUs, run as fast as on 0.8.9. With `--mtp` that kernel is turned off, since it checks drafts with numbers other than those of one token and Qwen3.5-9B kept fewer of its drafts (61% instead of 68%); the drafts and speed of 0.8.9 stay. `GGML_CUDA_MMQ_FEW=0` turns it off everywhere, `=1` keeps it with `--mtp`. Nothing else changes in how EuLLM is used: llama.cpp 1.0 removed functions it had marked deprecated, and EuLLM calls their replacements.

## 0.8.9 — 2026-11-11

### Changed
- **llama.cpp moves to b12283**, 251 commits newer. The expert cache (`--moe-cache`) is upstream's rewritten one: its new eviction (ClassLRU) ranks experts by how often and how recently they are used, and EuLLM adds to it the rule it had: when a step wants more experts than the cache holds, the experts the next layers are about to use stay. Replayed on routing measured on LUMI, the same hits where a step fits and up to 22 points more where it does not (Qwen3-Coder-480B with 32 requests: 21.8% of the experts found in VRAM instead of 0%); `LLAMA_MOE_CACHE_EVICT=classlru` uses upstream's eviction alone. Also from upstream: Gemma 4 E2B/E4B read prompts faster, a unified KV cache (`--kv-unified`) reads only each request's own cells, and five more architectures load: Kimi-K3.1-Pro, Metis-1.6, Clover, Ripple and Xing4. On an RTX 5070 Ti against 0.8.8: prompts read 5-20% faster (DeepSeek-Coder-V2-Lite, held whole in VRAM, +10.6%; Qwen3.6-35B-A3B with its expert cache +20%), answers written 1-8% faster, and Qwen3.5-9B with `--mtp 2` keeps 68% of its drafts instead of 61% and writes 6% faster.

### Fixed
- **The chat's reasoning box can be scrolled while a model is still thinking.** Each new token rebuilt the box, which then started again at its top: once a long reasoning overflowed it, scrolling inside it was thrown back several times a second, the mouse wheel over it seemed to do nothing, and it never showed the newest lines. It is now updated in place, keeps where the reader left it, and follows the newest line while left at its end. Reported on Windows with a 122B model; any model with a long reasoning had it.

## 0.8.8 — 2026-11-05

### Added
- **`eullm --help` says how to start and what can be set.** Besides the commands it shows the ways to start a model (a catalog id, a Hugging Face repo, a file, `serve`), the options of `run` and `serve` used most with their defaults, and every setting read from the environment or `.env`. `eullm run --help` and `eullm serve --help` group their options (GPU and memory, MoE models, several GPUs, MTP, hybrid models, images and audio, more than one model, in the background), with one line each under `-h` and the whole explanation under `--help`, wrapped to the terminal's width, then examples and the same settings.

### Fixed
- **Settings written in `.env` are read**, as `.env.example` and the quick start show them. `EULLM_WEB_ALLOWED_DOMAINS`, `EULLM_WEB_ALLOW_HTTP`, `EULLM_WEB_ALLOW_PRIVATE_HOSTS`, `EULLM_ALLOW_MODEL_PATHS`, `HF_TOKEN`, `EULLM_DOWNLOAD_CONNECTIONS`, `EULLM_IMAGE_MAX_TOKENS`, `EULLM_IMAGE_MIN_TOKENS` and `RUST_LOG` were read from the environment only, so a line for them in `.env` was ignored without a word: a domain allowlist there left `--web` fetching from any public host, and a token there left a gated download anonymous. The environment still wins over `.env`, and the startup log says where the web settings, the model-path switch and the token came from.
- **The help and the guides say what the commands do.** `eullm pull` takes a Hugging Face repo or a URL as well as a catalog id (its help sent you to an `eullm catalog` command that does not exist); `--threads` defaults to one thread per physical core, not to every CPU; the KV cache takes `q4_1`, `q5_0`, `q5_1` and `f32` too; `--keep-alive` applies to the decision model as well. The examples in the help of `rm`, `unload`, `update`, `finetune` and `forge` come one per line instead of run together. `--replace`, which the guides gave for a port already in use, is not implemented (it stops with an error that says so), and is out of the help and the guides until it is.

### Changed
- **`eullm import-ollama` is gone.** Models come from the catalog, from Hugging Face (`hf.co/OWNER/REPO`), from a URL, or from any folder of GGUF files (`EULLM_MODEL_LIBRARIES`, which uses an LM Studio or Hugging Face folder where it is). Models imported with it before keep working.

### Performance
- **A model loaded without mmap is read from its file in one pass**, the tensors in the order they lie on disk, instead of the order llama.cpp creates them (0.8.5 and earlier) or largest first (0.8.6 and 0.8.7). It matters where the engine reads a model whole rather than mapping it, as it does from a network file system: on LUMI-G's Lustre, read cold, Qwen3.8-27B Q8 loaded on one GPU in 44 s instead of 95-130, Qwen3-32B split by tensor over four in 31 s instead of 101-107, and Qwen3-235B Q8_0 over eight in 261 s instead of 650-690; Qwen3-235B Q4_K_M loaded no faster.

## 0.8.7 — 2026-11-02

### Fixed
- **`eullm serve` starts when the chat UI's port is taken**, as 0.8.5 said it would: the UI is left off, the log says so, and the API is served. 0.8.5 and 0.8.6 exited instead ("port 11435 is already in use"), so on a machine running more than one server only the first started; `--no-ui` avoided it. `eullm run` still stops when its chat port is taken, and now names the option that moves it (`--ui-port`, not `--port`).

## 0.8.6 — 2026-11-01

### Added
- **The chat UI has a sidebar and a Model hub.** The sidebar holds New chat, the pages (Chat, Model hub, Monitor, About) and the recent chats. **Chats are kept in this browser** and reopen as they were, with each answer's figures; attachments are not kept, and the model is told so. The **Model hub** lists the models on this machine (in memory, in the models folder, used where they are, and the EuLLM catalog not yet downloaded) with what each is, and buttons to chat with it, unload it, delete it from the models folder or download it; its **Discover** tab browses Hugging Face's GGUF repos by downloads, trend, date or likes, or by search, with each repo's quantizations, their size and whether they fit this machine. The download window it replaces is gone. On a phone the sidebar slides in from a menu button.
- **`DELETE /api/delete`**, Ollama's endpoint: removes a model from the models folder; refuses a model in memory or a file used where it is. `/api/tags` says which models are which (`details.source`), and `/api/hf/search` takes a `sort`.
- **An About page in the chat UI** (About, in the sidebar): the version, the backend and the llama.cpp it is built on, the commit, the machine (system, processor, memory, how long the engine has been running), every device llama.cpp can use with its memory, where models, model libraries and the audit trail are kept, and who may use the server (API keys required or not, the networks admitted without one). **Copy details** puts the version, build and hardware on the clipboard for a bug report. The same is `GET /api/about`.

### Fixed
- `/api/tags` said `Q4_K_M` for every model loaded from a file, whatever its quantization, and size 0; it now gives what the models folder or library knows of it, and no quantization rather than a wrong one.

### Changed
- **llama.cpp moves to b12032**, 107 commits newer. A MoE model held whole in VRAM reads prompts faster on NVIDIA GPUs, as the gate and up expert products and the step between them now run as one kernel: DeepSeek-Coder-V2-Lite reads 3% faster on an RTX 5070 Ti. A MoE whose experts do not all fit (the expert cache) waits on the bus rather than on that kernel and gains nothing: Qwen3.6-35B-A3B and Qwen3-Next-80B read and write as fast as on 0.8.5, to the same answers. Gemma 3n and Gemma 4 on the CPU take less memory (216 MiB less for gemma-4-E2B), loading reuses one buffer instead of one per weight, and three more architectures load: LiquidAI's LFM3 family (text, vision, audio), Limite and Mistral Large 4. FP8 (E4M3) GGUF files load too.

## 0.8.5 — 2026-10-29

### Added
- **A Monitor page in the chat UI** (the pulse icon in the top bar): the models in memory and what each is doing, the speed of the answers being written and of the last prompt read, every request running and the last 50 answered (prompt and answer tokens, reading and writing speed, time to the first token, MTP drafts kept, how it ended), and the machine over the last two minutes: CPU, memory, the engine's disk reads, and for each GPU its load, VRAM, temperature, power and PCIe traffic (NVIDIA; AMD without PCIe traffic; other GPUs VRAM only). It is all kept in memory on the machine, nothing is saved or sent, and the machine is sampled only while the page is open. The same figures are `GET /api/monitor`. An AMD card is named from the system's PCI ID list, since consumer cards do not report their name to the driver.
- **The chat shows the engine's own figures under each answer**: writing speed and answer tokens, the prompt tokens read and how fast, time to the first token, MTP drafts kept, the total time, and a warning when the answer was cut at the length limit, with a button that copies the answer without its reasoning. It counted the pieces the browser received before.
- **The reasoning folds once the answer begins**, and says how long the model thought ("Thought for 12 s"); a click opens it again.
- **A Parameters panel in the chat replaces the Settings window**: system prompt, reasoning, longest answer, and now Top P, Top K, Min P, repeat penalty and seed beside the temperature, applied from the next message and kept in the browser.
- **The chat UI has the EuLLM icon** in the browser tab (`/favicon.ico`).

### Changed
- **`eullm serve` serves the chat UI too, as `eullm run` does**, on `--ui-port` (11435), behind the same API keys, IP allowlist and origins as the API; `--no-ui` turns it off. A UI port already taken does not stop the server: it is logged and the API is served anyway. `--ui`, which turned it on until now, is still accepted and does nothing. Docker images and compose start it the same way: publish port 11435 to reach it, or add `--no-ui`.

## 0.8.0 — 2026-10-28

### Added
- **Model libraries: other programs' model folders used as they are.** `EULLM_MODEL_LIBRARIES` (in the environment or in `.env`, folders separated by `;`) names folders such as LM Studio's models folder or a Hugging Face cache. Every `.gguf` in them, through every subfolder, is listed by `eullm list`, `/api/tags` and `/v1/models` and runs by its name, and nothing in them is moved, renamed, added or deleted, so the program that made the folder keeps using it. `eullm rm` refuses such a model. A projector (`mmproj`) goes with the model in its folder instead of being offered as a model; a model split in parts is one model.

### Changed
- **llama.cpp moves to b11925**, 443 commits newer than the one 0.7.95 runs on. Eight more model architectures load: `beam`, `deepseek41`, `flint`, `kolibri1`, `maion-coder`, `muse-spark`, `sensenova_u1` and `vllm-decision2`. The expert cache (`--moe-cache`) keeps EuLLM's own eviction rather than the one llama.cpp moved to: replayed on routing modelled on LUMI's measurements, it finds no expert in VRAM once a step needs more experts than the cache holds (Qwen3-Coder-480B with 8 requests at once, Qwen3-235B with 32), where EuLLM's finds 60% and 73%.

### Fixed
- **`eullm import` no longer moves files, and the models folder is read at any depth.** In 0.7.95 it moved a `.gguf` lying in the models folder into a folder of its own, read one level of subfolders only, and listed projectors as models. Every `.gguf` in the models folder, at any depth, is now listed and runs where it is, with no command; `eullm import` only shows what was found and what was left out, and why. The model picker (`eullm` with no arguments) no longer offers projectors as models either.

## 0.7.95 — 2026-10-27

### Added
- **`eullm import` registers models whose files are already in the models folder.** A GGUF copied in by hand, or a folder of models moved without their `manifest.json`, ran by name but did not appear in `eullm list` or `/api/tags`, so a client such as Open WebUI did not offer it, and the only way to get a manifest was to download the model again. `eullm import` writes the missing manifests of every model in the folder, or `eullm import NAME` of one; a `.gguf` lying directly in the folder is first moved into a directory of its own, and a split model counts as one model. Nothing is downloaded or copied, and models that already have a manifest are left as they are. `eullm list` now also names the loose `.gguf` files it does not list.

### Fixed
- **`EULLM_MODELS_DIR` and `EULLM_AUDIT_DIR` are read from `.env` too.** They were read only from the environment, although the quick-start guide listed them among the `.env` settings, so a line `EULLM_MODELS_DIR=/data/models` in `.env` was ignored and the models stayed in `~/.eullm/models`, with nothing saying so. The environment still wins over the file. `eullm list` and the server's startup log say where each folder was set.

## 0.7.94 — 2026-10-27

### Fixed
- **`/v1/systemone` loads a Jev-Style model a request names.** Every model name starting with "jev" was taken for a System One client's alias (`jev-latest`, `jev-1.13.0`), which means the decision model already loaded, so a request naming `jev-style-2b-decision-v3-gguf-q4_k_m` to a server started without `--decision-model` was refused with `model_not_loaded` instead of loading it. Only `jev`, `jev-latest` and `jev-` followed by a release number are the alias now.
- **`--mtp` drafts on a model that comes with a projector, and says when it cannot.** Only the single-slot scheduler drafts, and a model with a projector was loaded on the sequential engine, since the scheduler does not take images. So `--mtp` did nothing on such a model, without a word, while the banner said "MTP drafts". Qwen3.5 and Qwen3.6 from unsloth's MTP repositories are such models: the repositories ship `mmproj-*.gguf` and a pull fetches it with the weights. On LUMI-G's MI250X they wrote no draft in any measurement, and tokens/s were the same with and without the flag. With `--mtp`, a projector found for the model (in the store or beside its weights) now gives way: the model loads text only and drafts, and one log line says so. A projector passed with `--mmproj` stays, and the line says `--mtp` does nothing for that model. The banner shows MTP only where the load drafts. Measured so on one GCD of LUMI's MI250X, on six of those models as pulled (Qwen3.5-9B, Qwen3.6-27B and Qwen3.6-35B-A3B, Q4 and Q8_0), `--mtp 1` writes 29-49% faster at the default sampling, and `--mtp 2` or `3` 56-106% faster at temperature 0 (Qwen3.5-9B Q4_K_M 150 tokens/s against 96.4, Qwen3.6-27B Q8_0 59.0 against 28.7); the guide has the table.

### Changed
- **The expert cache comes on by itself only where it gains, on CUDA and ROCm alike.** 0.7.93 turned it on for every MoE model whose experts do not fit, but on one GCD of LUMI's MI250X it lost in two cases: a model that nearly fits, where the usual split already keeps nearly every expert on the GPU and the cache adds copies (gpt-oss-120b at 16 requests, 110 against 184 tokens/s), and one so large that the cache holds a tenth of the experts or less, where the CPU computes them faster than they are copied (DeepSeek-V3.1 at 4 and 16 requests, 3.2-3.7 against 4.1-5.3). In between it won on the same GCD (Qwen3-235B 1.6 to 3.2 times, Qwen3-Coder-480B 2.2 times at one request), as it does on a 16 GB card (Qwen3.6-35B-A3B 55 to 133). Without a flag the cache is now used when 25% to 85% of the experts do not fit, and the log says how many do not and which way the load went; `--moe-cache auto` or a size asks for it whatever the share, and `--moe-cache off` is no cache at all, without a word where the machine could not have run one. `--fit-strict` does not turn the cache off and does not refuse a MoE model whose experts do not fit: it loads with them in RAM. Measured without a flag on one GCD at 1 and 16 requests, the default took the faster way each time: the split for gpt-oss-120b (all of it on the GPU at one request, 2% of the experts out at 16: 105 and 184 tokens/s) and DeepSeek-V3.1 (86% and 88% out: 3.4 and 5.5), the cache for Qwen3-235B (55% and 64%: 20.9 and 25.4) and Qwen3-Coder-480B (79% and 85%: 7.3 and 8.7). The bounds were measured with a 64-core host and may move once a desktop is measured near them.

## 0.7.93 — 2026-10-24

### Performance
- **A MoE model that does not fit the card writes more than twice as fast by default, because the expert cache is on without `--moe-cache`.** Until now a model like Qwen3.6-35B-A3B (22 GB of experts on a 16 GB card) was split by `--fit` with the experts of its first 20 layers computed on the CPU, and the cache needed `--moe-cache auto` to be asked for. On an RTX 5070 Ti, Qwen3.6-35B-A3B UD-Q4_K_M with no flag went from 54-58 to 115-132 tokens/s writing and from 3,200-3,800 to 4,100-4,900 reading a prompt (4,840, 19,900 and 38,700 tokens), at 14.8 GB of VRAM instead of 14.3. The cache stays off where you placed the experts yourself (`--cpu-moe`, `--n-cpu-moe`), with `--no-fit` and with `--mtp`, and where the machine cannot run one (more than one GPU, or no CUDA or ROCm), without a word; a dense model, or one whose experts all fit, is as before. `--moe-cache off` turns it off, and a size in MiB or `auto` still asks for it.

### Fixed
- **The engine runs on tokio 1.54.1**, past RUSTSEC-2026-0386: tokio's `AsyncFd` let safe code register a file descriptor it did not own, which could end in a use-after-free when the descriptor was closed and its number reused. Neither EuLLM nor the HTTP libraries it uses create an `AsyncFd`, so no released binary was exposed; the update keeps a dependency audit of the binaries clean.

## 0.7.92 — 2026-10-23

### Fixed
- **`eullm update` installs the Windows ROCm build.** It refused `eullm-windows-x64-rocm.zip` and said to extract the ZIP by hand, because that build keeps ROCm's own layout: `eullm.exe` and its DLLs in `bin\`, rocBLAS's and hipBLASLt's GPU kernels in folders under it, and kernel packs in `.kpack\` beside it. The update now replaces the folder that holds `bin\`: the files in `bin\` one by one, the kernel folders and `.kpack\` whole, so no kernel of the old version stays beside the new ones. If anything fails, the previous version is put back. A running `eullm serve` holds its kernels open, and Windows will not move a folder with a file open in it: the update then says to stop the server and run it again. 0.7.91 and earlier still refuse, since the update runs the installed version's code: install 0.7.92 by hand once, over the folder that holds `bin\`, and later versions update themselves. The CPU, Vulkan and CUDA ZIPs for Windows, and every Linux and macOS binary, updated already and are unchanged.

## 0.7.91 — 2026-10-23

### Performance
- **A model split with `--split-mode tensor` loads about as fast as split by layer, where it was 10 to 50 times slower.** Each weight split along its rows' length (the attention output and the feed-forward down projections, experts included) gives every GPU part of every row, and was copied to each as one strided copy from pageable memory: on LUMI-G's MI250X such loads ran at 100-230 MB/s (Qwen3-235B Q4_K_M over four GCDs in 943-1,269 s against 19-145 s split by layer, Qwen3-Coder-480B over eight in 1,679 s against 113). And a tensor-split model gets none of the loader's async uploads from pinned memory, so each weight was read with one read, then copied to one GPU after the other, into buffers allocated for it. Now each GPU's part is gathered in memory and copied whole (llama.cpp patch 0010), and each weight is read by 16 threads at once into buffers reused from weight to weight, the next one read while the last is copied to every GPU at once (patch 0012; `load_all_data` logs how long reading and copying took). Measured cold on LUMI-G in one job against layer split: Qwen3-235B as two servers of four GCDs loads in 140 s (124 by layer), Qwen3-Coder-480B over eight in 121 s (162), gpt-oss-120b as four servers of two in 59 s (69). Measured on AMD GPUs; CUDA builds load through the same code. Each part can be turned off: `GGML_META_GATHER_ROWS=0`, `LLAMA_LOAD_READ_THREADS=1`, `LLAMA_LOAD_OVERLAP=0`, `GGML_META_SET_THREADS=0`.

### Fixed
- **Model downloads and `eullm update` no longer trust certificates issued through emSign's distrusted intermediates.** The root certificates bundled with the HTTPS client still held `emSign ECC Root CA - G3`, and the certificate check accepted paths through emSign intermediates whose private keys are now publicly known (RUSTSEC-2026-0381, RUSTSEC-2026-0382): whoever holds those keys could pass for a host the engine downloads from. `webpki-roots` 1.0.10 drops the root and `rustls-webpki` 0.103.16 rejects those intermediates.
- **A server on AMD GPUs no longer runs out of VRAM after hours of answering.** ROCm builds now leave out llama.cpp's HIP graphs (`GGML_HIP_GRAPHS=OFF` unless the build's environment sets it). With them, under many requests at once, whose steps change shape all the time, every server on LUMI-G's MI250X grew by 1.3 to 2.5 GiB of VRAM an hour until the GPU was full (Qwen3-32B from 52 to 63.9 GiB in about eight hours), and then its answers turned to NaN, or it aborted with "ROCm error: out of memory" at `hipGraphInstantiate`, or with a GPU memory fault: soaks of Qwen3-32B at 32 requests died 6 to 11.5 hours in. Without them the same servers ran 16 hours, none died and their VRAM did not move (Qwen3-32B with an f16 or a q8_0 cache, its Q8_0, Qwen3-30B-A3B Q8_0), and the graphs were worth nothing: Qwen3-8B and Qwen3-32B wrote within 2% either way at 1 to 32 requests (the 32B alone 37.7 tokens/s against 37.5), and 1-3% more without them at 32 (Qwen3-32B 175 against 172, Qwen3-30B-A3B 232 against 226). Separately, when llama.cpp's memory pool frees the buffers it keeps after a failed allocation, the GPU graphs captured before, which point into them, are now captured again instead of replayed, and the pool frees them before it would leave less than 512 MiB free (`GGML_CUDA_POOL_KEEP_FREE_MB`; llama.cpp patch 0011), for builds that keep graphs.
- **The catalog lists Gemma 4 E4B and Gemma 4 12B under Apache 2.0**, the licence Google publishes them under, instead of the Gemma Terms of Use of earlier Gemma models. `eullm list` and the chat UI's model browser showed use restrictions these models do not have.

## 0.7.90 — 2026-10-19

### Fixed
- **`format: "json"` no longer slows writing down, by up to 7 times with a large vocabulary.** The JSON grammar checked every token of the vocabulary at every step, on one CPU thread, while the GPU waited: with Gemma 4 E4B on an RTX 5070 Ti short JSON answers took 13 to 78 s with the GPU at 17-24%. It now checks only the token drawn, as llama.cpp does, and goes over the whole vocabulary only when the grammar rejects that token, so the answer is JSON as before. On gemma-3-270m on the CPU (a 262,144-token vocabulary) the same 212-token JSON answer was written at 54 tokens/s instead of 7.7, as fast as without `format`. It applies to every path, `/api/chat`, `/api/generate` and `/v1/chat/completions`.
- **`eullm serve` stops cleanly on SIGTERM or Ctrl+C.** It returned with each model still held by its scheduler thread, so the process's exit handlers (ggml's and the GPU runtime's own) freed the device under a live model: on LUMI-G nearly every server stopped by the campaign runner aborted on the way out, with "double free or corruption", "corrupted size vs. prev_size" or a ggml abort, on every build from 13 to 16 October, leaving core dumps of up to 9 GB. The server now unloads every model and waits for its threads before it returns, as an unload over the API does, then leaves without running those handlers; stdout and stderr are flushed, and the audit log writes each line as it goes. On the CPU a stopped server exits with 0 and logs the models it unloaded. The crash banner, which called every abort a llama.cpp assertion and suggested `--no-flash-attn` first, now says the cause is in the lines just above, an assertion or a GPU fault.
- **`eullm run` stops on SIGTERM too**, not only on Ctrl+C. Without the terminal chat it waited for Ctrl+C alone: a SIGTERM (from `timeout`, systemd, `docker stop`) stopped its API server and left the process running. It now ends when its server does, with 0, the way `eullm serve` does.
- **llama.cpp's errors are in the log.** The engine dropped llama.cpp's own log unless `RUST_LOG` named it, error lines included, so what llama.cpp says before it aborts was lost: the servers that crashed on LUMI-G after 8 to 11 hours of answering left only `ggml-cuda.cu:109: ROCm error`, and a corrupted model file only "null result from llama cpp". Its error lines are now always logged ("error loading model: tensor 'blk.0.attn_k.weight' data is not within the file bounds, model is corrupted or incomplete"), and nothing else of it unless `RUST_LOG` asks (`RUST_LOG=eullm=info,llama-cpp-2=info`).

## 0.7.80 — 2026-10-17

### Performance
- **The VRAM left free after a load is a fixed 1 GiB, not 12% of the card, and a model that fitted by two layers now fits.** The fit and the loader kept 12% of the card's memory free (and the fit a further 3% of the free memory), which is 1.9 GB on a 16 GB card, 7.7 GB on a 64 GB one and 11.5 GB on a 96 GB one, for scratch that does not grow with the card: while generating, Qwen3-8B with 16 requests took 40 MiB more than at load. On an RTX 5070 Ti, Qwen3-8B Q4_K_M with a 65,536-token window and 16 slots was cut to 34 of its 36 layers, 52 tokens/s on one request and 300 with 16; with every layer on the GPU (`--no-fit`) it writes 145 and 977-1,065. It now loads whole by itself, at 144.6 tokens/s for one request and 1,054.9 with 16, and the card peaks at the same 14,069 MiB as with `--no-fit`. QwQ-32B at 4,096 tokens goes from 42 to 45 layers on the GPU (4.0 to 4.5 tokens/s), the peak from 13.2 to 14.1 GB. Qwen3.8-Flash-Next (125B, 6B active) with `--moe-cache auto` is as before: the cache ends at 7.75 GiB, 67-70 tokens/s writing and 1,570 reading a 31,000-token prompt, no out-of-memory. On cards of 8 GB or less the change is small, and on a card with a display on it the reserve is smaller than it was: if the desktop shares the card, raise it with `--vram-reserve`.

- **A conversation on Qwen3.5 or Qwen3.6 no longer reads its whole history again every turn.** These hybrid models keep one recurrent state per sequence, which cannot be cut back to an earlier token, and over the API the chat template writes the next prompt slightly differently from the last: Qwen3's puts the empty thinking block after the assistant's header and leaves it out of the turn once it is history. The next prompt shared all of the slot but the previous prompt's last 4 tokens, and the whole conversation was read again. The engine now keeps each slot's recurrent state 4 tokens before the end of every prompt it reads, and a micro-batch before that, as llama.cpp's server does, and the next turn starts from there. On one MI250X GCD, five turns over a 6,000-token document (5,400 tokens of prompt): from the second turn Qwen3.6-27B reads each prompt in 0.17-0.45 s instead of 6.7 s, and Qwen3.6-35B-A3B in 0.10-0.13 s instead of 2.0 s, where llama-server takes 0.31-0.38 s and 0.16-0.43 s. On four CPU cores with Qwen3.5-0.8B over 2,800 tokens, 0.4-0.7 s instead of 16-18 s. A test checks that the answer is the one the prompt read from the start gets, with one slot and with several. The first turn of a conversation costs a few percent more (about 5% on the CPU); the first one after loading, measured cold on the GCD, 20-29% more. It costs a copy of the recurrent state per checkpoint, two per slot (20 MiB each on Qwen3.5-0.8B, more on larger models, but not more with a longer context), and one more pass of the model per prompt. A request with `cache_prompt: false` keeps none. Models with attention only are not affected.
- **Qwen3.5, Qwen3.6 and Qwen3-Next read the output projection of their linear-attention layers once per step, not once per sequence.** llama.cpp shaped its input one matrix per sequence, so with several requests answering at once each layer's `ssm_out` weights were read again for every one of them. On one MI250X GCD with Qwen3.6-27B and 32 sequences answering, that product took 0.71 ms a call against 0.05 ms with one sequence, 22% of the GPU's time (rocprof). It is now one product over all the step's tokens (llama.cpp patch 0007). On the GCD, Qwen3.6-27B goes from 162 to 186 tokens/s with 16 requests at once and from 198 to 240 with 32, and with 16 clients over 400 gsm8k questions from 141 to 165 (llama-server: 132, 111 and 126); one request and attention-only models are not affected (Qwen3-32B, the control: 261 and 378, as before).

### Added
- **`--vram-reserve <MiB>`: how much VRAM must stay free after a load**, 1024 by default, 256 at the least. The fit sizes the load to leave it, the loader refuses a context that would leave less, and `--moe-cache auto` stops growing before it. Lower it on a card nothing else uses; raise it on one that also drives a display or is shared with other programs. When a model is only a few layers short of fitting whole, the line that reports the partial split now says which `--vram-reserve`, `--ctx-size` or q8_0 KV cache would put them all on the GPU, each worked out with the fit itself. `--fit-target` is accepted as the same flag, the name llama-server gives its 1 GiB margin.
- **`--ctx-size auto`: the largest window that keeps every layer on the GPU.** Instead of a number, `--ctx-size auto` (or `0`) takes the most tokens the model was trained for, up to 131072, that fit on the card with the reserve left free, and never fewer than 4096. The window gives way before a layer does, as it does in llama.cpp's `--fit`. It sizes dense models; a MoE model, `--mtp` and `--no-fit` take 4096 and print why. It sizes the model `eullm run` loads; `serve` loads its models with 4096 unless a request sets `num_ctx`. With `--batch-size` the window is shared by the slots as before. A number still means exactly that number, and the default is still 4096.
- **`--split-mode layer|tensor` and `--tensor-split`: how a model goes across several GPUs**, llama.cpp's own controls (llama-server's `-sm` and `-ts`), which the engine left at their defaults. `layer`, the default and the only way until now, puts whole layers on each GPU and runs them one after another, which adds memory but no speed: on LUMI's MI250X a model over four GCDs as layers wrote no faster than on one. `tensor` (experimental in llama.cpp, not for every architecture) cuts weights and KV cache and runs every layer on all GPUs at once, which can make one request faster; the `c03-split-modes` campaign measures it on 2, 4 and 8 GCDs. No `none`: one GPU of several is chosen by making only it visible. No `row` either, nor `--main-gpu`, which only `row` and `none` use: llama.cpp's CUDA backend, which also builds its ROCm one, no longer has the split buffers `row` needs, and its own llama-bench fails to load with it ("device ROCm0 does not support split buffers", on LUMI).
- **A ROCm build can link RCCL** (`GGML_HIP_RCCL=ON` in the environment of the build; on LUMI `EULLM_RCCL=1 tools/lumi/build_engine.sh`, which checks that the binary links `librccl`). With `--split-mode tensor` the GPUs sum their partial results after every cut layer, through RCCL when it is built in; without it ggml has an all-reduce of its own for two GPUs only, and beyond two a generic exchange. On LUMI's MI250X, without RCCL, tensor on two GCDs made one request on Qwen3-32B faster than layer (43.3 tokens/s against 38; 324 against 265 with sixteen), and on eight one request was 4 to 8 times slower than with layer on every model measured. With RCCL, Qwen3-32B on four GCDs answers one request at 52.7 tokens/s (18.2 without RCCL, 36.1 with layer split, about 38 on one GCD alone) and writes 384 with sixteen (layer 260); Qwen3-235B with sixteen writes 110 on four GCDs and 107 on eight, where layer split writes 77 and 76; with 32 and 64 requests on four GCDs Qwen3-32B writes 565 and 810 (layer 380 and 521) and the 235B 192 and 264 (layer 116 and 144), and Qwen3-Coder-480B on eight writes 192 with 32 (layer 82). LUMI builds link it by default (`EULLM_RCCL=0` to leave it out); the published binaries are built without it.

### Changed
- **A model that goes to the GPUs whole is read into memory, not mapped, when its file is on a network file system** (Lustre, NFS, BeeGFS, CephFS, SMB, 9p; not GPFS, below), whatever its size; until now only one larger than half the memory was. Mapped, the file is copied to the GPUs a page at a time as it is read, and on Lustre servers that map one file at once read it far slower than one alone. On LUMI-G two servers of Qwen3-235B Q4_K_M (132 GiB) starting together took 11 to 32 minutes to load, and once failed after an hour; four servers of gpt-oss-120b (59 GiB) failed after an hour, and took 13 minutes on the next try; one server of the 233 GiB Q8_0 failed after an hour too, and took 19 minutes on the next. Measured again cold, alone on a node, mapped against as the engine now chooses: two servers of the 235B Q4 took 2,448 s against 121, four of gpt-oss-120b 1,789 against 63, eight of Qwen3-14B (9 GiB, one GCD each) 343 against 16, the same as `--no-mmap` (113, 53 and 14). One server of the 233 GiB Q8_0 alone loaded in 204 s mapped and 209 read in. Once loaded, the read-in servers wrote as fast as the mapped ones or faster (the two 235B servers 70 tokens/s against 55, the four gpt-oss-120b 414 against 350). For one server alone reading in costs little either way: 108 s against 110 mapped for the 132 GiB model, 51 against 46 for a 29 GiB one. Models on a local disk stay mapped, as before. `--mmap` keeps the file mapped anyway; the log says when the model is read in, and why. On GPFS (IBM Storage Scale) reading in is the slow way, and its files stay mapped: on JUPITER's GH200 nodes Qwen3.6-27B Q4_K_M (16.8 GB) loaded in 53 s read in, cold and again warm, against 10 s mapped, and four servers of Qwen3.6-35B-A3B (22.1 GB) loading at once in 34 s each read in against 16 s mapped, cold.
- **`--moe-cache` and `--moe-prefetch` run on one ROCm GPU too**, not only on CUDA: the expert cache, the pinning of the experts in RAM and the copies ahead on a second stream are ggml's CUDA backend, which ggml also builds for AMD GPUs. Not measured on ROCm yet: the `c10-moe-ram` campaign on LUMI's MI250X serves Qwen3-235B, Qwen3-Coder-480B, DeepSeek-V3.1 and gpt-oss-120b from one GCD with the experts in the node's RAM, against the same models split over the GCDs whole. Other GPUs and more than one still load without the cache, and say why.
- **`--moe-cache` keeps what it holds when a step wants more experts than it can.** The cache's slots are shared by all the layers, which come in the same order every step; when a step chose more experts than there are slots, the least recently used slot was always an expert of one of the next layers, so every expert of the step was copied again. On LUMI's MI250X, Qwen3-235B with 32 requests found 0.85% of its experts in VRAM and copied 50 GiB a step, and wrote 12.2 tokens/s against 15.1 without the cache; Qwen3-Coder-480B found 17% with 8 requests. A slot is now taken by least recent use only while its expert went unused for a whole pass over the layers, otherwise the most recently used one outside the current layer goes, and the slots filled early in a step stay for the next (llama.cpp patch 0008). Replayed through `bench/moe_cache_sim` on routing calibrated to those measurements, 72% of the 235B's experts stay in VRAM at 32 requests and 57% of the 480B's at 8, and where a step fits nothing changes. Measured on the GCD: the 235B at 32 requests writes 22.3 tokens/s instead of 11.9, above the 15.1 that `--fit`'s split wrote on the earlier build's SSE2 CPU kernels, and the 480B at 8 writes 7.3 instead of 3.8; with one request, and the 235B with 8, the two evictions are level within the noise of one repeat. Which slot goes is then decided by a count kept for every expert, raised by each selection and halved every four steps (llama.cpp patch 0009): replayed on the routing recorded on LUMI, it finds 1-4 more points of the experts in VRAM, 59.9% instead of 56.2% for the 235B at 32 requests, and on the GCD writes 3-6% faster wherever it copies less (the 235B at 32 requests 23.6 tokens/s instead of 22.6, the 480B with one 7.0 instead of 6.6), never slower. `LLAMA_MOE_CACHE_EVICT=pass` gives the eviction without the counts and `LLAMA_MOE_CACHE_EVICT=lru` the old one.

### Fixed
- **Building the engine with CUDA from source finds the toolkit `CUDA_PATH` names.** cudart and cuBLAS are linked statically, and the build looked for their libraries only under `/usr/local/cuda` and `/opt/cuda` (and for x86_64 only): a toolkit from a site's module stopped the build at "could not find native static library `cudart_static`", on Leonardo's Spack CUDA 12.2 and on JUPITER's GH200 nodes (aarch64, CUDA 13). It now looks first in the toolkit named by `CUDA_PATH`, `CUDA_HOME`, `CUDA_ROOT`, `CUDA_TOOLKIT_ROOT_DIR` or the nvcc of `CUDACXX`, in `lib64`, `lib` and `targets/<arch>/lib`, and says where it looked when the library is in none of them. The published binaries are built as before.

## 0.7.70 — 2026-10-12

### Performance
- **`--moe-cache auto` grows the cache further, down to what the prefetch asks for.** 0.7.60 left 3.4 GiB free beside the cache: the loader's 12% floor, 512 MiB and the prefetch's slots, counted one on top of the other. llama.cpp's prefetch asks for 1,817 MiB free (its 4 slots and 800 MiB for their compute), so the cache now takes what is left beyond the slots, 800 MiB and 256 MiB spare (8% of the card plus the spare when the prefetch is off). On an RTX 5070 Ti with Qwen3.8-Flash-Next IQ2_XS, no drafts, temperature 0: at 8,192 tokens of context the cache goes from 7.0 to 8.75 GiB (7.5 in 0.7.60) and answers from 66 to 69-70 tokens/s, with the same text; at 36,000 tokens writing goes from 60.7 to 67.0 and reading a 30,000-token prompt stays at 1,570 tokens/s (1,538 before), the prefetch still on, three such prompts in a row without an error. At 131,072 tokens the key-value cache takes 12 GiB, the cache stays at the planned 4.25 GiB and answers come at 52 tokens/s. With several slots nothing is left over and the cache stays as planned. A size given in MiB is used as given, which is also how to turn this off. Not tried with `--mtp`.

## 0.7.60 — 2026-10-12

### Performance
- **`--moe-cache auto` uses the VRAM the plan left over.** The plan sizes the cache against a flat allowance for the larger micro-batch's buffer that is generous at short contexts. Once the context exists the load now measures what is really free and grows the cache into it, leaving what the prefetch's slots need at the first long prompt (the slots, 800 MiB for their compute, 256 MiB spare; 8% of the card, plus the spare, when the prefetch is off). On an RTX 5070 Ti with Qwen3.8-Flash-Next IQ2_XS, no drafts, temperature 0: at 8,192 tokens of context the cache goes from 7.0 to 8.75 GiB and answers from 65 to 69-70 tokens/s, with the same text; at 36,000 tokens, writing goes from 60.7 to 67.0 and reading a 30,000-token prompt stays at 1,570 tokens/s (1,538 before), the prefetch still on, three such prompts in a row without an error. Where nothing is left over, with several slots or a longer context, the cache stays as planned. A size given in MiB is used as given, which is also how to turn this off. Not tried with `--mtp`.
- **Qwen3.8-Flash-Next writes about 7% faster on a card that keeps its experts in RAM.** The hyper-connections of the model project 320 numbers up to 10,240 twice in every layer, and the generic kernel spent a block of threads and a synchronisation on each of the 10,240 rows; a kernel with a warp per row does it in 9 µs instead of 17. On an RTX 5070 Ti (IQ2_XS, `--moe-cache auto`, no drafts, temperature 0) 256 tokens go from 61.1 to 65.3 tokens/s. The sum is made in another order, so a long answer at temperature 0 can drift from the old one after a few dozen tokens to an equally good text; `GGML_CUDA_MMVF_SHORT_ROWS=0` restores the old kernel.
- **`batched` decisions on a hybrid model take fewer passes of the model.** On a recurrent or hybrid decision model, such as the Jev-Style 0.8B, a `batched` request's questions go through the model sixteen at a time, and llama.cpp runs such a model once for every length the questions of a group stop at: sixteen questions of sixteen lengths were sixteen passes. The questions now go in groups of neighbouring lengths, shortest first: for 64 questions of three kinds, each topic its own length, as in the c08 campaign, 24 passes instead of 64, and requests that arrive together asking the same questions put the questions of one length together. An answer still moves only by the model's rounding, as in `batched` before: on an F32 model by 1.5·10⁻⁵ in log-probability. On four CPU cores, where a pass costs its tokens, 64 questions took 7% less. On LUMI-G (one MI250X GCD), a 64-question request alone decodes in 10-13% less time (546 ms instead of 623 with a 256-token state), and with 4 to 64 clients asking at once `batched` answers 20-50% more 64-question requests a second (2.0 instead of 1.6 with a 256-token state, 1.8 instead of 1.2 with 1,024 tokens) and 7-14% more 8-question ones.
- **Requests that arrive together start answering together.** With more than one slot, the prompts waiting to be read were read one per step, after the answers' tokens: sixteen requests arriving at once started over sixteen steps, each one a pass of the model for the answers and another for a prompt. They are now read in the step itself, beside the answers' tokens, oldest first, as many as fit in a micro-batch (`--n-ubatch`) less those tokens; with nothing answering, up to a batch (`--n-batch`), but no further than the micro-batch in which the first prompt ends, so that it does not wait for the ones behind it. With `--kv-unified` the answers and the prompt are one pass of the model; with a KV cache per slot, the default, a prompt's slot fills the gap it leaves among the answering slots. Answers do not change: a test reads prompts of 1 to 229 tokens together, beside an answer already going, and each answer is the one its prompt gets read whole. A step that fails with prompts in it is decoded again without them, and those prompts are read on their own, as before, so that a prompt's failure stays its own. On LUMI-G, with Qwen3-14B on one MI250X GCD and sixteen requests at once, EuLLM writes 480 tokens/s instead of 447, with every step carrying all sixteen from the first, and llama-server 462 with the same sampling: EuLLM was 3% behind it and is now 4% ahead. The longest wait for an answer's first token went from 0.65-0.84 s to 0.035 s once the prompts are in the slots, and from 0.94 to 0.30 s with sixteen clients sending requests one after another. Across the models of the runtime comparison (one GCD each, answers of 150 tokens), sixteen requests at once went from 613 to 695 tokens/s on Qwen3-8B, from 423 to 474 on Qwen3-14B and from 234 to 263 on Qwen3-32B, 5-8% ahead of llama-server, with the median first token after 33 to 192 ms instead of 205 to 600; Qwen3.6-35B-A3B, a mixture of experts, gained 1%. With sixteen clients working through 400 gsm8k questions, EuLLM is now 7-10% ahead of llama-server on all four.

### Added
- **`--mtp-model FILE`: speculative decoding for a model whose GGUF has no MTP head, when the head exists as a file of its own.** Qwen3.8-Flash-Next IQ2_XS on an RTX 5070 Ti, with the head from a separate GGUF: answers at temperature 0.7 go from 54 to 59 tokens/s on prose with `--mtp 1` and from 48 to 65 on code with `--mtp 2`; `--mtp 3` is slower than no drafts on prose. Needs `--mtp`; `--fit` counts the file and its context.

### Fixed
- **A MoE model too big for the card reads long prompts at the speed of the card, not of the copies.** When `--fit` keeps the experts of some layers in RAM (`--n-cpu-moe` chosen for you), the prompt was read 512 tokens at a time and every pass moved those experts again, and the model file stayed memory-mapped, which on a network filesystem rereads it. On an A100 with Qwen3.8-Flash-Next UD-Q4_K_XL (104 GiB) that was 2 tokens/s writing and 40 reading; the same model read into memory writes 39 and reads 379, and reads 1,876 with an 8,192-token micro-batch. The fit now does what `--moe-cache` already did: when you give no `--n-ubatch` it reads 2,048 tokens at a time (keeping the split that still fits beside the larger buffer) and reads the model into memory when the RAM can spare the experts. `--n-ubatch`, `--no-mmap` and `--mmap` still decide if you pass them.
- **`--fit` plans the experts of a model whose first GGUF part holds only metadata.** Unsloth's UD-* quantizations (`…-UD-Q4_K_XL-00001-of-00004.gguf`) put the tokenizer and hyperparameters alone in part 1, with no weights. That part made the whole model unreadable to the MoE planner, so `--fit` took a 104 GiB Qwen3.8-Flash-Next for a dense one and offloaded 25 of 48 layers on a 64 GB A100 (about 1 tok/s) instead of keeping the attention on the GPU and the experts in a cache. The experts of every part are now counted; models in one file or in parts that all carry weights are planned as before.

## 0.7.50 — 2026-10-10

### Changed
- **A model that goes to the GPUs whole and is larger than half the memory is read into memory instead of mapped.** Mapped, such a model was read into the page cache and then copied to the GPUs a page at a time by one thread: on LUMI-G, Qwen3-Coder-480B Q4_K_M (270 GiB, 8 GCDs, a 480 GiB job) never finished loading in an hour, six times out of six, and DeepSeek-V3.1 three out of three. Read in, they loaded in 160 to 208 s and 226 s, writing as fast as before. "Memory" is the RAM, or a Slurm job's `--mem` when that is lower; the log says when it happens. Smaller models stay mapped, where reading them in gained nothing (Qwen3-235B, 132 GiB: 110 s mapped, 108 s read in) or lost a little (a 29 GiB model: 46 s mapped, 51 s read in). `--mmap` keeps the file mapped anyway, and `--no-mmap` still reads in any model.
- **llama.cpp moves to the version that carries the MoE expert cache as merged upstream (PR #29887, 7 October), and the cache comes from there.** Same `--moe-cache`, `--moe-prefetch` and pinned experts; the cache itself is now llama.cpp's own. On an RTX 5070 Ti, Qwen3.8-Flash-Next IQ2_XS with `--moe-cache auto` writes answers 10% faster (56.1 tokens/s against 51.1) and reads a 33,200-token prompt at 1,516 tokens/s with the prefetch (987 without) against 1,527 before: the prefetch still copies the experts the cache holds from VRAM and not over the bus (patch `0004`, ported to the cache's new code; 17% of the bytes), which `LLAMA_MOE_PREFETCH_FROM_CACHE=0` turns off to compare (1,387 tokens/s).

### Performance
- **Answers written side by side take one pass of the model per token again, not several.** With more than one slot, llama.cpp keeps a KV cache per slot and runs the model once for every run of consecutive slot numbers in the order a step lists the answers; EuLLM listed them in whatever order answers had ended and slots been taken again, so slots 3, 0, 1, 2 took two passes and 3, 2, 1, 0 four, each reading all of the model. A step now lists them in slot order. On four CPU cores with Qwen3-0.6B, eight clients sending requests one after another with answers of 32 to 256 tokens: 3.5 to 4 passes per step before, 1.0 to 1.4 after, and 60 to 71 tokens/s instead of 41 to 43. On LUMI-G with Qwen3-14B on one MI250X GCD and sixteen clients sending requests one after another, EuLLM now writes 377 tokens/s and llama-server 340.
- **The repeat penalty no longer slows down every token of every answer.** With the penalty on (`repeat_penalty` 1.1, Ollama's default and EuLLM's), llama.cpp looked up each token of the vocabulary in its table of recent tokens before choosing the next one: on Qwen3.5's 248,320 tokens that took 1.2 ms per token, repeated for each answer being written, one after the other, so 19 ms of every step with 16 at once. It now changes only the recent tokens, where they are: 2 µs, to the same logits. On four CPU cores, choosing a token went from 2.7 ms to 1.1 ms, as fast as with the penalty off. On LUMI-G, with Qwen3-8B on one MI250X GCD and 16 requests at once, EuLLM now writes 630 tokens/s with the penalty and 631 without; llama-server writes 476 with it and 666 without, its default. With each server's defaults EuLLM was up to 36% behind llama-server at 16 requests, and is now 8% behind (621 against 676 tokens/s).

### Added
- **`/v1/systemone` requests in `batched` mode that arrive together are answered together.** The decision model answers one request at a time, so with several clients requests waited for each other. `batched` requests that reach it while it is busy are now evaluated in shared decode calls: each request's state side by side, then their questions across requests, up to 16 requests and no more context than one request may use (`--decision-ctx`). Each answer then moves with the other requests' questions by the model's rounding, as it already moved with the other questions of its own request: with the Jev-Style 0.8B on a CPU by up to 0.14 in log-probability, where the same request alone already differs from `separate` by 0.08 to 0.13; with an F32 model and an F32 cache, by 2·10⁻⁶. `shared_prefix`, the default, and `separate` are never grouped and stay bit for bit what they are alone. The response's `eullm` extension says when a request was evaluated with others (`requests_together`). A Jev-Style 2B reads in blocks, one per decode call, and its requests stay one at a time.
- **`--kv-unified` (experimental): one KV cache for every slot,** llama.cpp's flag of the same name, for `run` and `serve`. Any slots then go through the model in one pass, and each answer's attention reads all the slots' cells, masked. Off by default while it is measured on long contexts.
- **Where a busy server's time goes, on request.** Started with `RUST_LOG=eullm=info,eullm::steps=debug`, `eullm serve` logs a line every ten seconds while it answers: how much of the time went to the GPU's forward pass, to choosing each answer's next token, to sending it, to reading prompts and to waiting, with the time per step and per token. Nothing is timed otherwise. The engine guide shows how to read it. The line also says how many passes of the model a step took.
- **An experimental Windows build for AMD Radeon through ROCm: `eullm-windows-x64-rocm.zip`.** For the Radeon RX 7900 XTX and XT (gfx1100), RX 9070 XT and 9070, and Radeon AI PRO R9700 (gfx1201), through ROCm 10.1, for whoever finds the Vulkan build slower on those cards. It needs the AMD Software: Adrenalin Edition for ROCm 10.1 driver (26.10.41.05) or newer, and carries everything else: the HIP runtime, rocBLAS and hipBLASLt with the kernels of those cards, and the Visual C++ runtime. Since ROCm 10 those libraries look for their GPU code in a `.kpack` folder beside the one they are in, so the ZIP keeps ROCm's layout: run `bin\eullm.exe`, and keep `.kpack\` beside `bin\`. It has been built and started, but not yet run on a Radeon: reports are welcome. `install.ps1` and `eullm update` do not install it yet, and say so; other Radeons, and the Instinct MI50 and MI60, which ROCm on Windows does not support, keep the Vulkan build.
- **`--load-threads N`: read the model file ahead of its load with N threads (experimental, off by default).** The threads bring the file, every part of a split model, into the page cache in order while llama.cpp loads it; `--load-threads auto` uses 16 on a network file system (Lustre, NFS, SMB, GPFS, BeeGFS, CephFS, 9p) and none on a local disk. It is off because on Lustre it made loads slower: on LUMI-G, loading cold (the model dropped from the page cache first), Qwen3.8-27B Q8 took 45.9 s without readers, 102.7 s with 4, 49.5 s with 16 and 40.9 s with 32, and Qwen3-235B Q4_K_M 110.3 s without and 128.3 s with 16; llama.cpp alone read the file at 0.7 to 1.3 GB/s there. It stays for file systems where it has not been measured. A model larger than the memory free for the page cache (the RAM, or a Slurm job's `--mem`) is never read ahead, and the log says how many threads read how much, at what rate.
- **`eullm update`: install the latest release in place of this one.** `eullm update --check` says whether a newer release exists; `eullm update` downloads the same build as the one running (CPU, CUDA, Vulkan or ROCm, for the same system), checks it against the release's checksums, makes sure the new binary starts, and puts it in place of the old one, which is put back if any step fails. It keeps the binary's file name and folder, so it updates an install made by the installers as well as an unpacked ZIP. EuLLM asks github.com only when the command is typed: it never checks for updates by itself. A build from source, a Docker image and the Microsoft Store package are not replaced, and the command says so. 0.7.40 and earlier do not have it: update those once more with the installer.

### Fixed
- **A request for JSON no longer brings the server down.** `format: "json"` made llama.cpp abort the whole process at the first token of the answer, taking every other request with it (`GGML_ASSERT(!stacks.empty())` in the log). Each token the model chose was handed to the sampling chain twice, and the JSON grammar, moved on twice past the opening `{`, had nowhere left to go. The same mistake made the repeat penalty (`repeat_penalty`, 1.1 by default) look back over the last 32 tokens instead of the 64 of `repeat_last_n`. It now covers the 64, so answers sampled with it can differ slightly from before.
- **`--moe-cache auto` finds its room again for a model with a per-layer embedding table.** Qwen3.8-Flash-Next IQ2_XS keeps 28.8 GB of embeddings in its second file, a table llama.cpp reads from RAM a row at a time whatever is offloaded. Since 0.7.40 sizes a model from every file, `--fit` counted it as VRAM, found none left for the cache, and offloaded a reduced layer split instead: 181 tokens/s reading and 6.4 writing, against 987 and 56. The table is no VRAM cost now.
- **A model whose chat template opens the reasoning block reasons again, and clients still get the whole block.** Some chat templates end the prompt with the reasoning block already open, on `<think>` (Spark-X2.5's, Qwen3.6's, DeepSeek-R1's), for the model to reason from there. EuLLM cut that tag from the prompt for the model to write it, so that the reasoning would reach clients between its tags. Qwen3.6 writes it; Spark-X2.5 does not (not once in 12 answers), and without it mostly skips its reasoning or loses its way: at temperature 0, "What is 2 + 3?" got `2 + 3 = 5` with no reasoning; over six seeds, "What is the capital of Italy?" was reasoned about before 2 answers, and "ciao come ti chiami?" got 4 answers in Chinese. With the tag kept, all six English answers came after their reasoning, and none of the answers was in Chinese. The prompt now ends as the template wrote it, and the answer is sent starting with the tag the template opened, so the reasoning still arrives between `<think>` and `</think>` (in `thinking`, with `think: true`) on `/api/chat`, on `/v1/chat/completions` and in `eullm run`.
- **The catalog lists Spark-X2.5 1.7B and 4B for English and Chinese, the languages their model cards name.** It listed Italian, German, French, Spanish, Portuguese and Dutch too, and tagged both as multilingual. Asked in Italian, the 1.7B reasons in English even with the fix above, and one of its answers came in Polish.

## 0.7.40 — 2026-10-07

### Performance
- **Long prompts read 10% faster with an expert cache: the experts it already holds no longer cross the bus.** While a prompt is read, every expert of a layer used to be copied from RAM, those the expert cache keeps in VRAM included; now those are copied within the GPU, and only the others over PCIe, which at the default micro-batch is what reading a prompt waits for. On an RTX 5070 Ti, Qwen3.8-Flash-Next IQ2_XS with a 5.75 GiB cache took 17% of the bytes from VRAM and read a 33,200-token prompt at 1,509 tokens/s instead of 1,368 (two runs in each order), to the same answer. In the same runs answers were written at 53.3 tokens/s instead of 54.8; nothing of this change runs while an answer is written, and that difference is being checked. It needs nothing set; `LLAMA_MOE_PREFETCH_FROM_CACHE=0` copies everything over the bus, to compare.

### Changed
- **Copying an MoE's experts ahead while a prompt is read is now on by default, as `--moe-prefetch`, and `LLAMA_MOE_PREFETCH` is gone.** 0.7.30 brought it in behind `LLAMA_MOE_PREFETCH=1`, off by default: while a prompt is read, the next expert tensors are copied to the GPU on a second stream as the current ones compute, into four slots of VRAM. It now runs wherever it applies (one NVIDIA GPU, experts kept in RAM, the model read into memory, which `--moe-cache` does by itself when the RAM can spare the experts), with no setting. With `--moe-cache`, the VRAM of the slots (four times the largest expert tensor) now comes out of the cache, which `--fit` sizes that much smaller so that the prefetch has room to turn on. On an RTX 5070 Ti, Qwen3.8-Flash-Next IQ2_XS with `--moe-cache auto` read a 33,200-token prompt 42% faster by default (1,373 tokens/s against 968, the mean of two runs in each order), to the same answer, and wrote answers as fast with its cache 1 GiB smaller (54.3 tokens/s against 53.3). `--moe-prefetch N` takes 2 to 8 slots and `--moe-prefetch 0` turns it off, which gives the cache its room back; `LLAMA_MOE_PREFETCH`, `LLAMA_MOE_PREFETCH_SLOTS` and `LLAMA_MOE_PREFETCH_MIN_TOKENS` are no longer read. The startup log says what was kept for the slots, and the banner how many there are. Where the cache would fall below its minimum, below a size `--moe-cache` asked for or lose the larger micro-batch, nothing is kept, and the slots are made at the first long prompt only if the VRAM left has room for them, as before.

### Added
- **A Windows build for AMD and Intel GPUs: `eullm-windows-x64-vulkan.zip`.** On Windows only NVIDIA RTX 3000, 4000 and 5000 cards had a GPU build, so a Radeon, an Intel Arc or an older GeForce ran models on the CPU. The new ZIP reaches the GPU through Vulkan, which every current AMD, Intel and NVIDIA driver installs: AMD Radeon cards and Ryzen integrated graphics, Intel Arc cards and Core Ultra integrated graphics, and NVIDIA cards the CUDA build does not cover (GTX 1000, RTX 2000) or whose driver is older than 580. Like the CPU ZIP it carries the Visual C++ runtime, and nothing GPU-side: the Vulkan loader is the driver's. `install.ps1` now installs it for those GPUs when the driver has installed the Vulkan loader, and the CPU build otherwise, as before; NVIDIA cards outside the CUDA build used to get the CPU build. `$env:EULLM_VARIANT = 'vulkan'` picks it by hand. It has not yet been run on an AMD or Intel GPU under Windows: reports are welcome.

### Fixed
- **`--fit` sizes a model split into several GGUF files from all of them.** A model published in parts (`<name>-00001-of-00009.gguf`, as gguf-split writes it, the usual shape for the largest MoE models) was sized from its first part alone: DeepSeek-V3.1 Q4_K_M, 378 GiB in nine parts, was reported as "45.14 GiB, fits fully", so `--fit-strict` let a load start that could never fit — on LUMI it read for an hour before the request timed out — instead of refusing it at once, and `--fit` planned a GPU/CPU split for a ninth of the model. The size and the per-layer expert layout `--cpu-moe`, `--n-cpu-moe` and `--moe-cache` plan from now come from every part, in `run`, in `serve` and when a request loads a model. A model in one file is sized as before.

## 0.7.30 — 2026-10-06

### Changed
- **`think: true` on `/api/chat` and `/api/generate` returns the reasoning apart, in `thinking`, as Ollama does.** A reasoning model's thinking came back inside the answer, between `<think>` and `</think>` (`<|channel>thought` and `<channel|>` on Gemma 4), and a client written for Ollama, which reads it from `message.thinking` (`thinking` on `/api/generate`), found nothing there. Asked to think, both endpoints now put the reasoning there, without its tags, and only the answer in `content` (or `response`); streamed, the reasoning comes first, in lines of its own. Qwen3-0.6B, asked to say hello in Italian in one word, answers with its reasoning in `thinking` and `Ciao!` in `content`, streamed or not. A client that sends `think: true` and read the reasoning from the tags in `content` reads it from `thinking` now. Without `think`, and on `/v1/chat/completions`, the reasoning stays in the answer as before. The web chat, which sends `think` and goes through `/api/chat` when a conversation carries an attachment, reads the new field.
- **`confidence` in `/v1/systemone` answers now follows jev-style's definition, so its values move.** It was `1 − H(p) / ln K`, one minus the entropy of the probabilities scaled to the number of answers. It is now `(K · p_max − 1) / (K − 1)`, the definition jev-style's server, MCP tools and guard use: how far the top answer's probability stands above an even split, from 0 (all answers equally likely) to 1 (all on one answer), `2 · p_max − 1` with two options. The same answer gets a different number — a choice of three at 0.99 / 0.005 / 0.005 moves from 0.94 to 0.985 — so thresholds tuned on the old value need retuning. The old value is still in every answer, as `eullm.confidence_entropy`, and `eullm.confidence_method` now says `normalized_max_probability`. The audit trail's decision records carry the same `confidence_method`; records written by earlier versions have none and hold the entropy-based value.
- **`--embedding-model` holds its context's memory from startup.** The companion builds the context its inputs are embedded in at launch, for its longest input (2,048 tokens), and keeps it for every request: about 1.4 GB of VRAM for Qwen3-Embedding-0.6B, measured on an RTX 5070 Ti, which a generation model sized by `--fit` no longer gets. In exchange a long input never fails for lack of room beside the generation model, and no request pays for building a context any more (see Performance). An embedding model loaded by a request builds its context on its first input and keeps it until it is unloaded.

### Added
- **`eullm finetune`: train a model's weights on your own text, on the machine the engine runs on.** llama.cpp's trainer, which the engine did not expose, behind one command: `eullm finetune ./model-f32.gguf --data corpus.jsonl` trains on a plain-text file, or JSONL with a `text` field per line (the format of Forge's corpora), measures loss, perplexity and next-token accuracy on held-out tokens before training and after each epoch, and writes a new GGUF that `eullm serve` loads like any other. The model has to be F32 (`convert_hf_to_gguf.py --outtype f32`); a quantized one is refused, naming the tensors that are not F32. Before loading anything it estimates the memory the run needs — weights, gradients, optimizer state, activations — and refuses one that will not fit the free VRAM (or RAM, on a CPU) unless `--force`; `--dry-run` stops there. `--train-tensors 'blk.*.attn_*'` trains only the tensors that match, `--optimizer sgd` keeps no optimizer state where AdamW keeps 8 bytes a trained parameter, `--report` writes the run as JSON, and the last line printed is `FINETUNE_RESULT {...}` for scripts. On Qwen3-0.6B-Base on 4 CPU cores, nine 256-token steps at the default learning rate (1e-6) took held-out loss on GSM8K's training text from 1.21 to 0.94, at 13 tokens/s, in 8.7 GiB of RAM against an estimate of 8.4; at 1e-5 the same steps raised it to 1.32, because every window is one step, a far smaller batch than a pretrained model is used to. llama.cpp's limits come with it: no flash attention while training, the whole window in one micro-batch (so `--ctx` is a multiple of 256), and the token embeddings are never trained. The saved model declares the context length it had, not the training window.
- **Each answer says how many MTP drafts its model kept.** With `--mtp`, the drafts the head proposed for an answer and the ones the model kept were only in the server's log, so a benchmark had to read the log. They are now in the answer, under llama-server's names: `draft_n` and `draft_n_accepted` beside Ollama's durations on `/api/chat` and `/api/generate`, and in llama-server's `timings` object on `/v1/chat/completions` (with `prompt_n`, `prompt_ms`, `predicted_n`, `predicted_ms`), which OpenAI clients ignore. The answer's audit line carries them too. Without drafts nothing is added. `bench/speed_check.py` prints the share kept after the speed and takes a `--temperature`; `bench/mtp_sweep.sh` reads the share from there instead of the log, and `TEMPERATURE=0.8` measures it at the default sampling temperature.
- **`--mtp N`: speculative decoding with the model's own multi-token prediction (MTP) head.** Qwen3.5 and Qwen3.6 are trained with an extra layer that guesses the tokens after the next one. With `--mtp 2`, after each token the head drafts up to 2 more, one decode reads them all, and the model's own sampler keeps every draft it agrees with and replaces the first it does not: one decode can write several tokens, each still the model's choice. It needs a GGUF that keeps the MTP layers (unsloth's `*-MTP-GGUF` repositories do; most conversions drop them) and one request at a time (`--batch-size 1`, the default); otherwise the startup log says why it is off and the model runs as before. On an RTX 5070 Ti, unsloth's Qwen3.5-9B-MTP (Q4_K_M) wrote a story at 132.6 tokens/s instead of 109.6 and a piece of code at 177.3 instead of 109.9 with `--mtp 2` (+21% and +61%, 58% of the drafts kept); `--mtp 1` was best on the story (+26%), `--mtp 3` gained less on both. Reading a prompt costs about a tenth more, since the head reads it too. On a small model on a CPU the head costs nearly what it saves (Qwen3.5 0.8B on 4 cores: 14-17 tokens/s instead of 20). `--mtp-p-min P` stops drafting once the head is less sure than P of its next draft; on that GPU it lowered the speed. `bench/mtp_sweep.sh` measures every setting on a model. Answers are the model's own, but a token read in a decode of several is computed in a different order than one read alone, so where two tokens are nearly tied the wording can differ from the answer without drafts, as with prompt-cache reuse. Not yet for Qwen3.8-Flash-Next, whose GGUFs carry no MTP layers.
- **`cache_prompt: false`, for answers that reproduce on a GPU.** At temperature 0 the same request could get a different answer depending on the request before it: by default a request starts from the part of its prompt the server already holds, and on a GPU how many prompt tokens are decoded together changes the numbers slightly, enough to change a word somewhere in a long answer, and every word after it. In AutoBench on an RTX 5070 Ti, half of qwen3-8b's GSM8K answers came out different the second time they were asked. `"cache_prompt": false` (llama.cpp's name for it, at the top level or in `options`, on `/api/generate`, `/api/chat` and `/v1/chat/completions`) decodes the whole prompt every time: slower on a long conversation, the same answer every time. The default is unchanged. AutoBench uses it for every answer it compares, and answers it kept from earlier runs are asked again.
- **`GET /api/ps`, Ollama's list of the models in memory.** Ollama clients that call it got a 404. It lists every generation model, the most recently used first, and the embedding and decision models, with Ollama's fields: `size`, `size_vram` (what free VRAM lost when the model loaded, or an estimate when that could not be measured), `context_length`, `digest`, `details`, and `expires_at`, far in the future for a model kept for good as Ollama sends it. An `eullm` object adds which slot holds each model, how many requests it is answering and when it was last used. `/api/tags` marks every loaded model, the most recently used first, and `/v1/models` lists them all.
- **Unload one model: `{"model": "..."}` on `/api/unload`, and `eullm unload --model`.** Without them every generation model is unloaded, as before; with them only the one named, and the others stay loaded. The response's `unloaded` is still the name of a model, or null, and a new `unloaded_all` lists every model unloaded.
- **Several generation models at once: `--max-loaded-models`.** `eullm serve --max-loaded-models 2` keeps up to two chat models loaded, so requests that alternate between them no longer reload a model each time. A model a request names that is not loaded is loaded beside the others; past the limit, the least recently used idle model is unloaded first. A model loads beside others only if it fits whole on the GPU in what they leave free — every layer, and its projector — and otherwise models are unloaded until it does, or until it is alone, when it is sized as before. With a limit above 1, a model answering requests is never unloaded to make room: the load waits up to 120 seconds for one to finish, then answers 503 with `Retry-After: 5`. Embedding and decision models are not counted; one loaded by a request that does not fit beside the chat models unloads the least recently used of them, one at a time, only as many as it needs. The default is 1, which behaves as before: a request for another model replaces the loaded one, even mid-answer. Unlike Ollama's `OLLAMA_MAX_LOADED_MODELS` it is a flag, not an environment variable, and counts generation models only; the server says so at startup when the variable is set. `/api/version` reports `max_loaded_models`, `loaded_models` and `generation_evictions`.
- **`"model": "auto"`: the decision model chooses which model answers.** Start the server with two to eight `--auto-model NAME=DESCRIPTION`, smallest first, and a `--decision-model`, and a request naming `auto` on `/api/chat`, `/api/generate` or `/v1/chat/completions` is answered by the model the decision model judges enough for it — the small one for a quick fact, the large one for multi-step reasoning or code — so the large model answers only what needs it. A candidate that cannot take the request (an image for a model without a projector, a request longer than its context) is never offered. The decision may take up to `--auto-timeout-ms` (1000); when it times out, fails, or there is no decision model, the fallback answers — `--default-model` if it is a candidate, else the last — and so does it when the chosen model will not load. Every answer says which model answered and why: the `model` field, the `X-EuLLM-Model`, `X-EuLLM-Route` and `X-EuLLM-Route-Id` headers, and an `eullm.route` object on the response or the last line of a stream, with each candidate's probability. Each routing is one `route` line in the audit trail, which the answer's own audit line names. The candidates are loaded at startup as far as they fit without unloading anything, and `auto` is listed in `/api/tags` and `/v1/models`. A `raw` prompt cannot be routed and gets a 400. On a CPU a decision model rarely answers within the default timeout, and `auto` then answers with the fallback. Without `--auto-model`, `auto` is a model name like any other.
- **`POST /api/route`: which model `auto` would choose, without generating.** The same body as the three endpoints; the answer gives the model, the reason, every candidate with its probability and whether it is loaded, and the text and question the decision model read, for tuning descriptions and measuring the router. Nothing is loaded for it.
- **`--default-model`: the model a request that names none goes to.** A request without a `model` field, or with an empty one, was answered by whichever model was loaded and refused with none. With `--default-model NAME` it goes to that model, loaded for it when needed; `--default-model auto` routes it. A name that is no model stops the server at startup.
- **A decision model's own calibration temperature, from its GGUF.** A decision model Forge trains is calibrated on held-out data, and its GGUF carries the fitted temperature as `eullm.decision.temperature`. A code-readout model whose GGUF has it now scales its probabilities with it by default, as a Jev-Style model does with its release's temperature; until now it applied none unless every request asked for one. A request's `eullm.temperature` still overrides it, and the response's `eullm.temperature` says which was applied. A value that is not a number greater than 0 and at most 100 is ignored with a warning that names it, and the model loads anyway, unscaled. The load log shows the temperature in effect and where it came from. A Jev-Style model keeps its release's temperature, and the log says so when its GGUF carries a different one.
- **A decision policy keeps options you rule out away from the model.** `EULLM_DECISION_POLICY` names a JSON file read at startup, such as `{"version": 1, "deny_options": ["delete_*", "transfer_funds"]}`. Every `choice` option of a `/v1/systemone` request whose name matches one of its patterns (`*` for any run of characters, case ignored) is removed from the question before the model reads it, so the model chooses among the options that remain instead of being overruled after it picked one. The response lists what was removed in `eullm.policy_removed`, and so does the audit trail. A question left with fewer than two options is refused with a 422 `policy_denied` naming it. A policy file that cannot be read or applied stops the server at startup rather than letting every option through.
- **Decision traces, to train a decision model on your own decisions.** Set `EULLM_DECISION_TRACES` to a directory and every decision `/v1/systemone` makes is also written to `decisions.jsonl` there, one line each: the state, the questions as the model read them and the answers, under the audit record's id. Traces are off by default, since the audit trail keeps the state only as a hash, and they never leave the machine. Before a line is written, e-mail addresses, phone numbers (international and Italian), IBANs, codici fiscali, payment card numbers and IPv4 addresses are replaced by placeholders such as `[EMAIL]`. Names, street addresses and other identifiers are not recognised; the documentation lists what is caught and what is not. A trace that cannot be written never fails the decision, while a directory that cannot be written stops the server at startup.
- **Feedback on decisions: `POST /v1/systemone/feedback`.** Every `/v1/systemone` response now names its decision in `eullm.audit_id`, the id it has in the audit trail and in the traces. Send that id back with the answers that would have been right (`{"id": …, "answers": {"team": "billing", "is_urgent": true, "severity": 2}}`), optionally what came of the decision (`outcome`) and who says so (`source`: `user`, `rule` or `teacher`), and it is appended to `feedback.jsonl` next to the traces, the outcome redacted like them: the corrections a decision model is trained on. The endpoint checks types and sizes and answers 409 `traces_disabled` when traces are off; it sits behind the same API key, IP allowlist and origin checks as `/v1/systemone`. The new key is inside `eullm`, so clients built on the System One SDKs, whose response models refuse unknown top-level keys, are unaffected.
- **`GET /v1/models` lists the decision model.** The list held only generation models, so jev-style's `model_info` tool and the System One SDKs' `models.list()` showed everything except the model `/v1/systemone` answers with. With a decision model loaded, its entry now carries `context_tokens` — the most tokens one request may hold, `--decision-ctx` or less when the model reads fewer — and, for a Jev-Style model, `head_max_tokens`, what one question with its options may take; and a top-level `models` list names it, with a description and, for the Jev-Style releases, their release date, as the System One SDKs read it. For OpenAI clients the list keeps its shape; the decision model is now in it even when it was loaded from a file path, among the models on this machine.
- **`timing.total_ms` in `/v1/systemone` responses.** jev-style's MCP tools and its guard show the server's time for every decision from `timing.total_ms`, which EuLLM did not send, so they showed `null`. The response now carries it: the request's wall time, `eullm.request_ms` to 0.1 ms.
- **`max_completion_tokens` on `/v1/chat/completions`.** OpenAI's Chat Completions API now names the output limit `max_completion_tokens` and keeps `max_tokens` only as a deprecated name, and EuLLM read only `max_tokens`: a client written against the current API had its limit ignored, and the answer ran on until the model stopped or the context was full. Both names now work, and a request that sends both is limited by `max_completion_tokens`. `/api/generate` and `/api/chat` are unchanged.
- **`--no-mmap`: read the model into memory instead of mapping its file.** The experts of an MoE model kept in RAM (by `--moe-cache`, `--cpu-moe`, `--n-cpu-moe` or the `--fit` split) then go to memory the GPU driver has pinned, which the card copies from directly, where from a mapped file every copy is staged by the driver: the expert cache's copies ran at 9 GB/s that way on an RTX 5070 Ti over PCIe 4.0 x16. On that card, Qwen3.8-Flash-Next IQ2_XS with `--moe-cache auto` went from 44.4 to 58.1 tokens/s writing and from 211 to 451.5 reading a prompt, with 33 GiB of experts pinned. Loading reads the whole file up front, and the pinned experts cannot be swapped out, so the RAM has to hold them. The banner says when it is on.
- **One more model architecture loads, `glm5-next`**, from moving the vendored llama.cpp from b11100 (22 September) to b11370 (3 October). The engine now knows 153 architectures.
- **`--moe-cache`: a VRAM cache for the experts of an MoE model that does not fit.** With `--moe-cache auto`, a model whose experts do not all fit in VRAM keeps every expert in RAM, and the VRAM the usual split gave whole layers of them caches the ones the model uses most instead; `--moe-cache 6000` asks for 6,000 MiB. The startup log and the banner say how large it came out. On an RTX 5070 Ti, Qwen3.8-Flash-Next IQ2_XS wrote 49.4 tokens/s with an 8,000 MiB cache, against 22.4 with the usual split; reading a prompt was 17% slower (206 tokens/s against 249), since the cache serves the decode steps only. With `--mtp` on that model it was slower still, so keep the two apart. It needs one CUDA GPU; elsewhere the load says why and runs without it. With the cache on, the experts in RAM are pinned at load, when that leaves a quarter of the RAM and at least 8 GiB free, so that copying one to the card is a direct transfer instead of one the driver stages piece by piece; one line at load says how much was pinned, or why nothing was, and `LLAMA_MOE_CACHE_PIN=0` turns it off. Some drivers refuse to pin a mapped model file (`operation not supported`); `--no-mmap` is then the way to pinned experts. `LLAMA_MOE_CACHE_STATS=64` prints, every 64 decode steps, how long a step takes and where the time goes: computing up to the routers, the cache's copies, the rest. Unless told otherwise, a load with a cache reads prompts 2,048 tokens at a time instead of 512 (`--n-ubatch` sets it) and reads the model into memory when the RAM can spare its experts, as `--no-mmap` does (`--mmap` keeps the file mapped): with both, that model writes 54.9 tokens/s and reads a 33,200-token prompt at 964, against 21.5 and 256 with the usual split. Experimental: the cache is llama.cpp PR #29887, which this build carries on top of b11370 ahead of a llama.cpp release, and the pinning and the statistics are EuLLM's own patches on top of it.

### Fixed
- **The `--fit` fix for models split into several GGUF files, first listed here, is not in 0.7.30.** It was merged after the 0.7.30 tag, so the 0.7.30 binaries still size such a model from its first part; the fix is in 0.7.40.
- **A request the server has no room for is answered 503, with `Retry-After`, before anything is streamed.** Each slot (`--batch-size`) keeps up to eight requests waiting behind the one it is answering. One more was answered 500 without streaming, which tells a client the fault is the server's, and with streaming 200, with a stream whose only line was the error, which a client cannot tell from an answer that broke off halfway. It is now 503 Service Unavailable with `Retry-After: 5` and the error as JSON, streamed or not, on `/api/generate`, `/api/chat` and `/v1/chat/completions`, as Ollama answers its own full queue: a client that retries knows to, and when. A request whose model was unloaded just before it started, which says to send it again, gets a 503 the same way, with `Retry-After: 1`, instead of a 500.
- **The default number of CPU threads stays within the CPUs the engine may use.** It was the machine's physical cores, read from `/proc/cpuinfo`, whatever the process was allowed: bound to 7 CPUs of a 64-core LUMI-G node by Slurm, the engine started 64 threads on them, and `taskset` or `docker --cpuset-cpus` did the same. It is now the physical cores or the CPUs the process may run on, whichever is fewer, so an unrestricted machine gets what it got before. `--threads` still overrides it.
- **With `--batch-size` above 1, a long prompt no longer stops every other answer.** A new request's prompt was read whole as soon as the request was taken, and while it was read nothing else on the server moved: a 30,000-token RAG prompt froze every conversation being answered for as long as it took. It is now read a chunk at a time between their tokens: each answering request gets its next token, then the prompt advances by one micro-batch (`--n-ubatch`). Alone on the server a prompt is still read a whole batch at a time, and with one slot, the default, nothing changes. The answers are the ones a prompt read whole gets: llama.cpp computes it one micro-batch at a time from the same positions either way. A client that disconnects while its prompt is waiting or being read now frees its slot then, instead of after the prompt is read.
- **Ollama's curl examples work as they stand.** A request whose body was not labelled `Content-Type: application/json` was refused with 415, on every endpoint. Ollama reads a body as JSON whatever its label, and its documentation's examples rely on it: `curl http://localhost:11434/api/generate -d '{…}'` sends `application/x-www-form-urlencoded`, and so did this project's own getting-started examples. A body with no `Content-Type`, `text/plain` (what a script's `fetch` sends for a string) or `application/x-www-form-urlencoded` is now read as JSON; one labelled as something else, such as `multipart/form-data`, is still refused with 415. A web page on an origin that is not allowed is refused with 403 before its body is read, whatever its label, as before.
- **The Docker images build and run.** The engine's and the hub's could not be built at all: the engine needed files from outside the directory it was built from (the model catalog it compiles in, the workspace's lockfile), and the hub's pinned a Rust too old to read its manifest. Every image now builds from the repository root, with llama.cpp's submodule checked out (`git submodule update --init --recursive`, then `docker compose build`, or `docker build -f engine/Dockerfile .`). The engine's container starts the server, where it printed its usage and exited, writes its audit trail to its volume, and with `docker compose up engine` answers this machine on 11434 with the chat UI on 11435; it is published on 127.0.0.1 only, and the compose file says what to set (API keys) before publishing it further. There is a CUDA image, `engine/Dockerfile.cuda` (`docker compose --profile gpu up engine-gpu`): CUDA 13 for RTX 3000, 4000 and 5000 cards, with build arguments for CUDA 12 drivers and for A100/H100. The Forge image now carries llama.cpp's GGUF converter and `llama-quantize`, built from the same llama.cpp as the engine, so the pipeline's export stage, which stopped for want of them, runs inside it; its PyTorch is built for CUDA 13 (`--build-arg TORCH_INDEX` for an older driver). The hub stops at once on `docker stop`, where it was killed after ten seconds. Every image runs as the unprivileged uid 10001, so a host directory mounted in place of a volume must be writable by it.
- **`--fit` leaves room for `--mtp`'s draft context.** The MTP head runs in a context of its own, built once the model has loaded, and sizing did not count it: a model sized to fill the card left the head no room. It is now reserved before the model is sized, wherever the head will draft (one slot, no projector): the KV cache of the model's MTP layers at the context size, read from the GGUF's `nextn_predict_layers`, plus a compute buffer for one micro-batch through them. Qwen3.5-0.8B-MTP's measured 8 MiB of KV and 27 MiB of compute at 4,096 tokens come out as 40 MiB.
- **`prompt_eval_duration` and `eval_duration` are measured.** `prompt_eval_duration` was always 0 and `eval_duration` was the whole request, so a client dividing `prompt_eval_count` by the first read prompts at infinite speed, and one dividing `eval_count` by the second counted the prompt as writing time. Both are now measured on every path (the batching scheduler, the sequential engine, images and audio): reading the prompt, then writing the answer, in nanoseconds as Ollama reports them. On a CPU, Qwen3.5-0.8B read a 24-token prompt in 244 ms and wrote 69 tokens in 2.49 s, of a 2.73 s request.
- **`eullm run --image` answers instead of hanging.** After reading the prompt it printed nothing, on every model and every image, in builds with `multimodal`: the command held the terminal's output for the whole answer, and the thread writing the answer stopped at its first log line, which goes to the same output, before writing a token. It now takes the output one write at a time. The API was not affected: an image sent to `/api/chat` or through the web chat was answered.
- **`load_duration` is measured.** It was always 0. A request that had to load its model now says how long that took, in `load_duration` and as part of `total_duration`, as Ollama reports them, on `/api/generate` and `/api/chat`, streamed or not.
- **`keep_alive: 0` on an empty request no longer loads the model first.** An empty prompt, or empty messages, with `keep_alive: 0` is Ollama's way to unload a model, and it loaded the model when it was not loaded — unloading the one that was — only to unload it again. It now unloads that model, and only it, if it is loaded, does nothing otherwise, and answers `done_reason: "unload"` as Ollama does, where it said `load`. A model still answering other requests goes when they are over.
- **`keep_alive: 0` with a prompt answers, then unloads the model.** A request with a prompt and `keep_alive: 0` unloaded the model before reaching it, so on any model served by the batching scheduler — the default — it failed with "Scheduler queue full — try again later" and answered nothing. The answer now comes first, and the model is unloaded once it has been sent.
- **A long answer no longer loses its model to keep_alive.** keep_alive — the request field and `--keep-alive` — was counted from the start of each request, so an answer that took longer than it was cut off halfway, when the idle timer unloaded the model it was coming from. It now counts from the end of the last request on the model, and a model that is answering is never unloaded for being idle. With requests overlapping, the keep_alive of the last one to arrive applies, as in Ollama.
- **A request that reaches a model as it is unloaded says so.** A request submitted to a model being swapped out was told "Scheduler queue full", and one still waiting in the scheduler's queue when the swap began was never answered: without streaming it hung until the client gave up, with streaming it ended without a final line. Both now get "The model was unloaded before this request started — send it again to load it back".
- **An absurdly large `keep_alive` on an embedding or `/v1/systemone` request no longer drops the connection.** A value such as `1e19` seconds is a valid duration but no point in time, and the server's handler crashed on it without answering. It now means what it says: keep the model loaded.
- **A swap away from a multimodal model waits for its requests to end.** A model served sequentially — every multimodal model, and any run with `--batch-size 0` — stays in VRAM until the requests running on it finish, but the next model was sized at once, against free VRAM that still held it: it could load with fewer layers on the GPU than the card has room for, or fail to load. A swap now waits for those requests, up to 30 seconds, before it sizes the next model.
- **An embedding or decision model loaded beside a multimodal model no longer leaves image requests without memory.** A model served sequentially builds its context for each request, so while it was idle that memory looked free, and an embedder or decision model loaded on demand could take it; the next image request then failed to allocate its context. That memory is now kept free for it: a companion that would need it unloads the generation model instead, as one that does not fit always did, and a generation model is sized around it too.
- **Naming the loaded model another way no longer loads it again.** A request that named the loaded model by its file's path, or by a second name `eullm pull` had linked to the same weights, unloaded the model and loaded the same file back, which on a large model costs as long as a cold start. It is now answered by the model already loaded, under the name it was loaded with.
- **No more `←[32m`-style codes in the Windows console.** In the classic Windows PowerShell or Command Prompt window, every log line, the model picker and the terminal chat showed the escape codes behind their colours as text (Windows Terminal was not affected). EuLLM now turns colour support on in the console when it starts, and writes plain log lines when it cannot, for example when the output goes to a file.
- **The CPU build no longer tells you to rebuild it.** Every `eullm run` on a CPU build printed a boxed warning that a GPU was requested and suggested `cargo build --features cuda`, although nobody had asked for a GPU: offloading to it is simply the default. It now prints one line saying it runs on the CPU and where the GPU builds are. The warning box remains for an explicit `--gpu-layers` on a CPU build, and now points to the ready-made GPU downloads first.
- **Pulling a model you already have under another name no longer downloads it again.** `eullm pull qwen3-8b` after `eullm pull hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M`, or the other way round, fetched the same 5 GB file a second time into a second directory, because each pull only looked for its own name. A pull now first looks for the same file from the same repository under any name in the store, models pulled with earlier versions included. When it is there, nothing is downloaded: the new name is hard-linked to the file, so both names run, removing one leaves the other, and no extra disk space is used; `eullm rm` says when the files stay on disk because another name still uses them. Where a hard link is impossible, for example on an exFAT drive, nothing is downloaded either, and the pull tells you which name to run instead. This applies to `eullm pull`, `eullm run` and `POST /api/pull`. Another quantization, or a file of the same name in a different repository, is a different file and is still downloaded.
- **Embedding responses report the tokens they read.** `/v1/embeddings` answered `"usage": {"prompt_tokens": 0, "total_tokens": 0}` whatever the request held, and `/api/embed` returned no counts at all. `usage` now carries the tokens the model read, after truncation to the embedder's context, and `/api/embed` returns the same number as `prompt_eval_count`, next to `total_duration` and `load_duration`, as Ollama does.
- **`/v1/systemone` errors reach System One and jev-style clients.** Every refusal was `{"error": "<message>"}`, which those clients cannot read: jev-style's MCP server and its tool-call guard failed on the body itself, so a tool call with a one-option `choice` or an input too long for the model showed nothing but "Error executing tool". Errors now come in the System One shape, `{"error": {"code": …, "message": …, "question": …}}`, with `question` naming the question at fault, and the message is the one EuLLM always gave, the question's name moved beside it. A request that fails validation is now a 422, as the System One API answers it, where most were 400s: `invalid_json`, `invalid_request`, `invalid_question`, or `input_budget_exceeded` for input too long for the model, which is still refused whole rather than truncated. No decision model loaded is still a 400 (`model_not_loaded`), an unknown `model` a 404 (`not_found`). Refusals by the API-key, IP-allowlist and origin checks take the same shape on this endpoint; every other endpoint's errors are unchanged.
- **Score levels written as `{"label", "description"}` read as labels.** A `score` question whose levels were objects, such as `{"label": "high", "description": "loses data"}` — the form jev-style's tool-call guard uses for its risk question — showed each level to the model as raw JSON, and the response's `legend` repeated that JSON where a client looks for `high`, so jev-style's `score` tool reported a JSON string as the most likely level. The model now reads `high: loses data` (the label alone without a description), and the legend says `high`, as jev-style's own server does, with either kind of decision model. A level that is not a non-empty string, a labelled object, or another non-empty object or array is refused with a 422 naming the question.
- **`instructions` may be an object or an array.** The System One API and jev-style accept a question's `instructions` as a string, an object or an array — the question in one field, the data it refers to in others — but EuLLM refused anything but a string with a 422 about deserializing the body. An object or array is now accepted and shown to the model as one line of compact JSON in the order it was written, exactly as jev-style's server writes it for its models.
- **A decision abandoned by its client stops, and every decision made is audited.** When a client gave up on a `/v1/systemone` request — jev-style's guard stops waiting after 8 seconds — the decision still ran to its end, holding the model while the next request waited behind it, and its audit record was never written: only the handler of the connection that was gone would have written it. The decision now writes its own record, so every decision the model computes is in the audit trail, with `client_disconnected: true` when its answers were never sent. A request whose client leaves before its answers are ready stops at its next question, or before it starts if it was still waiting for the model; it decided nothing and, like a request refused as invalid, is not recorded, while the server log notes it.
- **Long embedding requests no longer hold up the rest of the server.** `/api/embed` and `/v1/embeddings` ran the model on one of the threads that answer every HTTP request, one per CPU core, so whatever else was queued on that thread waited until the embedding finished, and as many long embedding requests as there are cores stopped the whole API: four 1,162-token inputs at once on a 4-core CPU kept even `/api/version` from answering for 25 seconds. Embeddings now run on threads of their own, as chat and decisions already did, and the rest of the API keeps answering within milliseconds while they run. As before, at most one per CPU core runs at a time — each builds a context of its own, so more would only multiply the memory, on a GPU its VRAM — and the others wait their turn without holding up anything else.
- **A burst of embedding requests no longer fails on a full GPU.** Sixteen `/v1/embeddings` requests of about 2,000 tokens each, sent at once to a 16 GB RTX 5070 Ti, left half of them failing with `Failed to create embedding context`: every request built its own context at the same time, and a 2,048-token context of a decoder-based embedder such as Qwen3-Embedding holds about 1.2 GB. Inputs are now embedded one at a time, in the order they came, in the one context the embedder keeps, so a burst waits its turn instead of failing: on the same card, sixteen such requests at once all succeed.
- **A long input to the `--embedding-model` companion no longer fails beside a generation model that fills the card.** `--fit` kept 256 MiB free for the context an embedding request built, and a 2,048-token input of Qwen3-Embedding needs about 1.4 GB: with a generation model sized to fill the GPU, long inputs failed with `Failed to create embedding context`. The companion's context is now built at startup, before the generation model is sized.
- **The model named by `--embedding-model` is no longer loaded a second time by the first request.** An embedder given by its store name (`--embedding-model qwen3-embedding-0.6b-gguf-q8_0`) was registered under its file's name, so the first request naming it the way `eullm list` shows it found nothing loaded and loaded it again: that request waited for the load, and the companion reserved at launch was replaced by an ordinary one, which with `--fit` the next generation model to load could evict. It now keeps the name it was given, and a request naming the same file any other way is answered by the model already loaded.

### Performance
- **Long prompts read up to 42% faster on an MoE model whose experts sit in RAM, with `LLAMA_MOE_PREFETCH=1` (experimental, off by default).** Reading a prompt copied each layer's experts to the card and then computed them, with the GPU idle during every copy. With the variable set, the next expert tensors are copied on a second stream of the GPU while the current ones compute, into four slots of VRAM (1 GiB on Qwen3.8-Flash-Next IQ2_XS, taken from what `--fit` leaves free; `LLAMA_MOE_PREFETCH_SLOTS` sets 2 to 8). On an RTX 5070 Ti that model read a 33,200-token prompt at 1,743 tokens/s instead of 1,228, to the same answer token for token. It needs an NVIDIA GPU and the model read into memory (`--no-mmap`, the default with `--moe-cache` when the RAM allows); where it does not apply, or the VRAM is short, it stays off and says why in one line on stderr.
- **`--n-ubatch`: long prompts read in fewer passes on an MoE model whose experts do not all fit in VRAM.** A prompt is read on the GPU in passes of 512 tokens, and before each pass llama.cpp copies the experts kept in CPU RAM to the card: a 33,000-token prompt to Qwen3.8-Flash-Next IQ2_XS on an RTX 5070 Ti was 65 copies of tens of gigabytes, and read at 256 tokens/s. `--n-ubatch 4096` reads it in 9 passes, at 822 tokens/s. A pass's activations need room on the GPU, so `--fit` keeps fewer layers' experts there: answers are written somewhat slower, 19.4 tokens/s instead of 21.5 on that model, with the experts of 8 layers on the card instead of 11. The default stays 512, llama.cpp's own, and nothing changes without the flag. `--n-batch` is raised to match a larger `--n-ubatch`, and says so.
- **Embedding requests are many times faster on a GPU.** Every request to `/api/embed` and `/v1/embeddings` built a llama.cpp context for its inputs and dropped it afterwards, and on a GPU that took most of the request: with Qwen3-Embedding-0.6B on an RTX 5070 Ti, 904 of the 1,001 ms a 1,966-token input took, 235 of the 261 ms for 510 tokens, 34 of the 40 ms for 62 tokens. The embedder now builds its context once and keeps it from request to request, and the same inputs cost about 97, 26 and 7 ms in it. On a CPU, where the model's own arithmetic takes most of the time, the gain is small. Vectors are bit for bit the same.
- **Qwen3.5 writes 5-10% faster with llama.cpp b11370.** Measured on the same RTX 5070 Ti with `bench/mtp_sweep.sh` and unsloth's Qwen3.5-9B-MTP (Q4_K_M), before and after the move from b11100: a story at 114.8 tokens/s instead of 109.6 and a piece of code at 120.2 instead of 109.9 without drafts, 146.1 instead of 132.6 and 194.3 instead of 177.3 with `--mtp 2`. The model keeps the same 58% of the drafts, and `--mtp 2` adds 27% on the story and 62% on the code.

## 0.7.20 — 2026-09-28

A decision endpoint, `/v1/systemone`, and the Jev-Style models that answer it best. Without a decision model loaded, nothing else changes: chat, completions and embeddings work exactly as in 0.7.11.

### Added
- **Decisions without generation: `POST /v1/systemone`.** Ask a small model typed questions about a state — a ticket, a document, a JSON object — and get probabilities back instead of text: `noul` (is this true? → P(yes)), `choice` (which of these options? → the option, the distribution, a confidence) and `score` (which level of this scale? → the expected level). The request and response follow the System One API (TypeSafe's Jev), so a client written for it works by changing its base URL; a Jev model name such as `jev-latest` means the decision model the server has loaded. Nothing is generated: each answer is read from the model's next-token probabilities over single-token answer codes, which the server checks for every model when it loads. Up to 64 questions about the same state are answered in one request that decodes the state only once, and each question is then decoded on its own, so its answer does not depend on the other questions asked or their order — bit for bit, checked by `bench/decision_bench.py --order-check`; the response reports the tokens the shared state saved. A `batched` mode decodes all the questions in one batch instead, with fewer decode calls, but on quantized weights its answers move with the other questions by the model's own numerical noise. The decision model keeps its context from one request to the next: a request about the same state as the previous one — the next round of questions about the same document — decodes only its questions, and gets the answers a freshly decoded state would give (`prefix_reused` in the response). Each answer also carries the raw log-probabilities, the probabilities before calibration and a `coverage` that drops when the model did not answer in the format asked for. Calibration is opt-in and not yet validated: `content_free` (the model's answer about an empty state divided out) and temperature scaling, to be measured on labelled data before relying on either. Every decision goes to the audit trail with its probabilities; the state is recorded only as a SHA-256. What a request sends is always tokenized as text, so a state that contains the model's own turn markers (`<|im_end|><|im_start|>assistant`) cannot close its turn and answer for itself.
- **Jev-Style decision models.** The decision model can now be a [Jev-Style](https://github.com/lawrence3699/jev-style) release (Apache-2.0): Qwen3.5 fine-tunes trained for exactly these three question types. Get the 0.8B with `eullm pull hf.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3-GGUF:Q4_K_M` (0.53 GB); a 2B is also available. They read each option as its own yes/no verdict at a slot after it, so a `choice` can list up to 255 options. The probabilities use the calibration temperature the model was released with, by default. The server recognizes these models when they load and builds their input — which is not a chat prompt — token for token, the way the release's own runtime does. In `separate` mode the scores match that runtime exactly for both models, one question at a time and many together (checked on the CPU on 24 cases for the 0.8B and 28 for the 2B). The default `shared_prefix` decodes the state once for all the questions: the 2B's scores stay exact, the 0.8B's move by at most 0.04 in probability, and with 64 questions about a 1,024-token state the 0.8B answers in 0.62 s and the 2B in 0.66 s on an RTX 5070 Ti, against 3.2 s and 4.5 s one at a time. The response's `eullm.readout` says which kind of model answered, and `eullm.scores` carries the raw verdict scores. A `noul` question may now say what true and false mean (`"criteria": {"true": "…", "false": "…"}`), for either kind of model.
- **`--decision-model` and `--decision-ctx`** on `eullm run` and `eullm serve`. The decision model runs in its own slot next to the chat and embedding models. `--decision-model qwen3-1.7b` loads one at startup and keeps the VRAM a request needs free when the chat model is sized, like `--embedding-model`; without it, the first request that names a model loads it. `--decision-ctx` (default 8192) is the most context one request may use — the state plus its longest question, or plus every question in `batched` mode — and sets how much VRAM is kept free for it: 896 MiB of KV cache for Qwen3-0.6B at the default.

## 0.7.11 — 2026-09-26

The engine binaries are the same code as 0.7.10; upgrading changes nothing about how EuLLM runs.

### Added
- **`eullm-windows-x64-store.msix` is actually published this time.** 0.7.10 announced it, but the job that builds it skipped itself, so 0.7.10 went out without it. It is the package for the Microsoft Store and is still not for installing directly.

### Fixed
- **The Windows installer no longer downloads a CUDA build the GPU cannot run.** `install.ps1` picked the CUDA ZIP for any NVIDIA card on driver 580 or newer, but that build only covers RTX 3000, 4000 and 5000 cards. An RTX 2080 Ti, an A100 or an H100 got a 500 MB download that could not use the GPU. It now checks the card as `install.sh` already did, installs the CPU build for the others and says why; `$env:EULLM_VARIANT='cuda'` still forces the CUDA build. The installer is served from `main`, so this applies to every release, 0.7.10 included. Reported and fixed by Gabriele Pau.

## 0.7.10 — 2026-09-26

### Added
- **One-line install on every platform.** `curl -fsSL https://raw.githubusercontent.com/eullm/eullm/main/installer/install.sh | sh` on Linux and macOS, `irm https://raw.githubusercontent.com/eullm/eullm/main/installer/install.ps1 | iex` in Windows PowerShell. Both scripts pick the build that fits the machine: CUDA when an NVIDIA GPU with a recent enough driver is present, the A100/H100 build on those cards, the CPU build otherwise, and Metal on Apple Silicon. They refuse to install a download whose checksum does not match the release, and they need no root or administrator rights. On Windows the install goes to `%LOCALAPPDATA%\Programs\EuLLM` and is added to your PATH; `$env:EULLM_UNINSTALL=1` removes it again. The scripts are independent of the engine version, so they already install the current 0.7.9 (older releases used different file names for some builds).
- The Windows CUDA ZIP now contains a `THIRD-PARTY-NOTICES.txt` that names the bundled NVIDIA DLLs and the licence they are distributed under.
- Releases now also publish `eullm-windows-x64-store.msix`, the package for the Microsoft Store. It holds the CPU and CUDA builds, runnable as `eullm` and `eullm-cuda` from any terminal. It is unsigned until the Store signs it, so it is not for installing directly: EuLLM is not in the Store yet.
- **`eullm-windows-x64.zip`**, a new CPU download for Windows: `eullm.exe` together with the Visual C++ runtime it needs. `install.ps1` installs this one. The bare `eullm-windows-x64.exe` is still published for existing links.

### Fixed
- **EuLLM now starts on a Windows without the Visual C++ Redistributable.** Every Windows build needs the Microsoft C++ runtime (`MSVCP140.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll`, `VCOMP140.dll`), and none of the downloads included it. Most PCs already have it from some other program; on one that does not, such as a fresh install or Windows Sandbox, `eullm.exe` refused to start with *"MSVCP140.dll was not found"*. The CPU ZIP and the CUDA ZIP now carry those DLLs next to `eullm.exe`. The bare `eullm-windows-x64.exe` still needs the [Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) installed.

## 0.7.9 — 2026-09-24

### Added
- **Gated and private Hugging Face repositories, with `HF_TOKEN`.** Set it
  to an access token and `eullm pull` / `eullm run hf.co/<owner>/<repo>`,
  and the model catalog in the Chat UI, authenticate to Hugging Face: the
  API calls and every download request, parallel ranges, shards and
  projector included. The token goes to `https://huggingface.co` only — not
  to any other address, not to the CDN a download is redirected to — and is
  never logged or written to a manifest or the audit trail. Without it,
  every request is exactly what it was. A refusal now says what it means
  instead of `HTTP 401 Unauthorized`: a gated repository whose terms need
  accepting, a private or missing one, a token that was not accepted, or an
  account not yet granted access, with Hugging Face's own explanation
  quoted.

### Fixed
- **A picture was forgotten one turn after it was sent.** A follow-up
  question about a photo — "is that thread the tongue?" — reached the model
  without the photo, and it answered from its memory of its own earlier
  description without saying so. Attachments now stay in the conversation:
  the web UI re-sends them every turn, and `/api/chat` reads the `images` of
  every message, not only the latest user turn's, as Ollama does. When the
  conversation outgrows the context, the oldest attachments give way first,
  each replaced by a note telling the model one was there and can no longer
  be viewed; the current turn's own attachments never do. Every turn with a
  picture still in it encodes the picture again, so a follow-up takes as
  long to start answering as the turn that sent the picture did.
- **A conversation that had a picture in it kept working after switching to
  a text-only model.** The picture becomes the same note, rather than every
  turn from then on being refused because the new model has no projector.
- **An attachment that is not valid base64 is refused with a 400 naming it**
  (`messages[1].images[0] is not valid base64`). It used to send the request
  on as text, and the model said it could see no image. Line breaks inside
  the base64 are now ignored, as Ollama ignores them.
- **Two images in one message failed to tokenize**: the prompt carried one
  media marker for the whole message instead of one per image.
- **Switching thinking off in the web UI had no effect on a turn with a
  picture**, because that request did not send the setting.
- **The Linux CPU, CUDA and ROCm binaries could not say which commit they
  were built from.** `eullm -V` and the startup banner print the commit
  hash, so a bug report pins the exact build; those six binaries printed
  `unknown` instead, because they are built in a container where git would
  not read a checkout owned by another user. Windows, macOS, Vulkan and the
  arm64 CPU builds were never affected.

## 0.7.8 — 2026-09-24

### Fixed
- **A vision model that sizing said would fit refused to load, all the way
  down to 512 tokens of context.** The error was `could not allocate a
  context of 512 tokens: allocation succeeded but left only 10% of GPU
  memory free`, and it came from a projector that was loaded every time and
  counted by nothing. Sizing picked the text model's GPU layers against the
  free VRAM it measured, leaving the 12% margin the context check requires;
  the projector then loaded into that margin — 888 MiB of weights and a
  248 MiB compute buffer for a 27B on a 16 GB card — and the check found 10%.
  The advice printed with it, to lower `--ctx-size` or quantize the KV cache,
  could not have helped: the context was already at its floor, and
  quantizing a 512-token cache gives back about 60 MiB of the 328 that were
  missing. When the smallest context still does not fit, the message now
  says so in those terms — how many MiB short, that `--ctx-size` cannot help
  — and names only what can: fewer layers on the GPU, with how many are there
  now; the projector, if it is on the GPU; and KV quantization only when
  what it frees would actually close the gap.

  Sizing now counts the projector, and decides where it goes. It stays on
  the GPU when the whole text model still fits beside it. When it would not,
  it moves to system RAM first, before any text layer is taken off the card,
  because the two are not paid for the same way: a projector runs once per
  image and is idle for every token after it, while a text layer in RAM
  slows every token of every request. In the case above that means the
  model loads with exactly the text layers sizing already chose, and images
  are encoded on the CPU instead. The load log says which one happened.

  `--mmproj-offload` keeps the projector on the GPU regardless, at the cost
  of text layers — worth it when nearly every request carries an image —
  and `--no-mmproj-offload` keeps it in RAM regardless. Both names are
  llama.cpp's. Text-only models are unaffected, and so is any build that
  cannot measure its VRAM, where the projector follows the text model as it
  always did.

- **A download could be written with the wrong bytes and accepted.** Large
  files are fetched in parallel ranges, and each range was written at its
  own offset whatever the server sent back — including a `200` carrying the
  whole file, which a server is allowed to send when it decides to ignore
  the range. The first byte of the file then landed where the middle of it
  belonged. Pulls from the catalog would have caught it at the digest check;
  pulls by `hf.co/owner/repo` carry no digest, so the file was renamed into
  place and used. Only a `206` is accepted now, anything else is retried
  like any other failed range, and a server that keeps refusing fails the
  download with an error instead of corrupting it. A server that never
  honours ranges is unaffected: it fails the first probe and gets the
  single-stream path, as before. `EULLM_DOWNLOAD_CONNECTIONS=1` forces that
  path for one that honours the probe and stops partway.
  Fixed by [@Gabriele06-local](https://github.com/Gabriele06-local) in
  [#508](https://github.com/eullm/eullm/pull/508).

- **Importing a model whose file sets its own tensor alignment produced a
  copy that would not load.** GGUF files say where their tensor data begins
  by declaring `general.alignment`; almost every file leaves it at the
  default of 32 and says nothing, and the importer assumed 32 for all of
  them. For a file that declares anything else, the patched copy came out
  with its tensor data at an offset the file's own header does not point to.
  There was no error and no warning — the import reported success and the
  model failed to load afterwards, which is the wrong end to find out.
  The declared value is now read and used, and a file declaring one that
  llama.cpp itself would reject, or one so large the data would sit past the
  end of the file, is refused instead of copied.

- **A corrupt GGUF could end `eullm import` with a crash instead of being
  refused.** Importing a model from Ollama streams the file's metadata to
  look for the array lengths llama.cpp needs patched, and the importer is
  written so that anything it cannot read means "copy the file as it is" —
  the import still succeeds, it just skips the patch. Several fields could
  not reach that fallback: a length field the file made up was used to size
  an allocation before anything checked it, which past a certain size ends
  the command with a Rust stack trace; a metadata type the parser does not
  recognise was measured as zero bytes and skipped over, leaving the scan
  reading from a position that could not be right; and an element count too
  large to be real was walked one element at a time, which on a multi-gigabyte
  file is a wait long enough to look like a hang. Every one of those is now a
  refusal, and a refusal is the fallback: the file is copied verbatim.

  Nothing changes for a well-formed GGUF, which is every file anyone is
  likely to have. Overflowing array sizes in the same scan were fixed by
  [@Gabriele06-local](https://github.com/Gabriele06-local) in
  [#501](https://github.com/eullm/eullm/pull/501); this is the rest of the
  same sweep.

## 0.7.7 — 2026-09-22

### Added
- **Spark-X2.5 is in the catalog, in both sizes.** `spark-x2.5-1.7b` and
  `spark-x2.5-4b`, Apache-2.0, from the publisher's own GGUF repositories.
  They use a hybrid attention layout — one full-attention layer for every
  three sliding-window ones — which is what buys them a 1M-token context
  without the memory a full-attention model of that length would need.

- **Three more model architectures load**, as a consequence of moving the
  vendored llama.cpp from b10818 (5 September) to b11100: `spark2_5`,
  `hrm_text` and `maple`. The engine now knows 152 architectures. The C
  interface barely moved in those two and a half weeks: the multimodal and
  backend headers are byte-identical, and the one signature that changed
  (`llama_sampler_chain_n`, `int` to `int32_t`) is the same type on every
  platform we build for.

- **The model browser now shows a repository's licence before you download
  it.** Browsing a HuggingFace repo in the web UI puts the licence next to the
  architecture, with a link straight to the terms — the licence file when the
  repo names one, the model page otherwise. Repositories that ship under terms
  of their own are labelled as such and named, `qwen-community-1.0` and the
  like, rather than being flattened into a standard licence they are not.

  The licence is reported, not judged. Whether terms that forbid commercial
  use or hosting allow what you intend to do is between you and the licence;
  what changes here is that you see it before the download instead of after.
  Repositories the Hub states nothing for say exactly that, which is not the
  same as having no licence.

### Fixed
- **A `keep_alive` ending in an accented letter, an emoji or any other
  non-ASCII character crashed the request that carried it.** `"5à"`,
  `"30s€"`, `"1h☃"` — or just `"¡"` on its own — took down the handler task
  instead of being treated as the malformed value they are. The unit was
  split off by byte position, which lands inside a multi-byte character.
  Reachable from any request body, and from `--keep-alive` on the command
  line. Plain `"5m"`, `"30s"`, `"2h"` and bare numbers are unaffected and
  behave exactly as before.

## 0.7.6 — 2026-09-21

### Fixed
- **Every model pull on Windows crashed the moment the download finished.**
  The progress bar reached 100%, the process aborted with `thread 'main' has
  overflowed its stack`, and the model never became usable — what was left on
  disk was a `.gguf.part` that retrying could only bring back to the same
  point. It hit every model in the catalogue, because the integrity check that
  runs at the end of a download needed more stack than Windows gives a
  program's main thread. Linux and macOS have eight times as much and were
  never affected, which is why this survived to a user report. Every Windows
  build since 0.6.80 carried it. Pulling by `hf.co/owner/repo` was never
  affected — that path records no digest, so it never reached the check — and
  neither was anything done with a model already on disk. If an earlier
  attempt left a `.gguf.part` behind, delete it and pull again.    Reported by Fabrice Frébel ([eFFiciency research](https://www.efficiencyresearch.be)).
  

- **A fetched web page could kill the chat that fetched it.** With `--web`, a
  page containing a character such as `İ` — an ordinary Turkish letter — took
  down the request while the page was being reduced to text. Any page on the
  open web can carry one. Reported and fixed by
  [@Gabriele06-local](https://github.com/Gabriele06-local) (#463).

- **`hf.co/…` references containing those same characters** were either
  refused as though they were not HuggingFace references at all, or crashed
  the command outright, depending on how many there were. They now resolve
  like any other reference.

- **An empty `keep_alive` crashed the request instead of being ignored.** The
  documented behaviour is that a malformed value falls back to the server
  default, and an empty string now does that too.

- **`eullm daemon` reported success when it had not written its pidfile.** It
  printed `eullm daemon started (PID N)` and exited cleanly with nothing on
  disk, which leaves a stop script no way to find the process — worse than an
  outright failure. It now names the path and the error, and stops the child
  it had already started instead of leaving it holding the port.

## 0.7.5 — 2026-09-12

### Added
- **AMD ROCm binaries are now published**, two of them. The only build for AMD
  hardware until now was the Vulkan one, which is a fine answer for a Radeon in
  a desktop and the wrong one for a data-centre card — those have no display
  stack for a Vulkan driver to attach to, and their matrix cores go unused
  under one.

  `eullm-linux-x64-rocm-consumer` covers RDNA 3 (RX 7900/7800/7700/7600),
  RDNA 3.5 (the Ryzen AI integrated Radeons) and RDNA 4 (RX 9000), built
  against ROCm 7.2. `eullm-linux-x64-rocm-gfx90a` covers Instinct MI250X and
  MI210, built against ROCm 6.3 to match the stack EuroHPC sites run. Neither
  bundles ROCm: both resolve the libraries already installed on the machine, so
  check `hipconfig --version` against the version in the artifact name before
  assuming one fits. RDNA 2 (RX 6000) is not included — the Vulkan binary
  remains the build for those cards.

  Building from source for a different AMD card now works too, which it did
  not before — `cargo build --features rocm` never passed a GPU architecture,
  so it compiled for whatever card was in the build machine, and produced a
  binary with no device code at all on a machine with no GPU (an HPC login
  node, a CI runner). Set `EULLM_AMDGPU_TARGETS` (e.g. `gfx1100`) to choose.

## 0.7.5-rc9 — 2026-09-07

### Fixed
- **Sending a large image killed the engine.** Not an error message — the
  process aborted, taking the loaded model and every other request with it,
  so the next thing anyone did failed with `network error` and everything
  after that with `Failed to fetch`. A 1584×1584 photo through Gemma 4's
  projector encodes to 1089 tokens; the context had been built for a batch of
  512, and llama.cpp enforces that with a `GGML_ASSERT`, which calls
  `abort()` rather than returning an error.

  Two numbers were involved and neither was derived from the image: the
  context was sized from a fixed 512, measured once against Gemma 4's
  ~256-300 tokens for a typical slice, while the splitting of media chunks
  was handed the *text* prefill batch of 2048. So a single batch of up to
  2048 tokens could be passed to a context that accepted 512. The batch is
  now sized to the largest media chunk the request actually tokenized to,
  and the same figure is used for both, so they cannot disagree. An image
  past 8192 tokens is refused with a message naming
  `EULLM_IMAGE_MAX_TOKENS`, instead of asking for a compute buffer that will
  not fit.

### Fixed
- **The model browser said "no GPU detected" on every build except CUDA, and
  judged downloads against system RAM alone.** VRAM was read with
  `cudaMemGetInfo`, compiled in only for the CUDA binaries, so the Vulkan,
  Metal, ROCm and CPU builds all reported no GPU — a Vulkan machine with a
  16 GB card was told it had none, and a 21 GB model was coloured against its
  64 GB of RAM instead. It is now asked through ggml's device registry, which
  every backend populates, and several GPUs are summed because that is what a
  layer split can use. This also gives `--fit` a real VRAM figure on those
  builds for the first time, where it previously fell back to whatever
  `--gpu-layers` the user passed.

- **Opening a repo in the model browser showed the bottom of its
  quantization list**, so a repo with twenty of them opened on the largest
  and hid the line saying what the traffic lights were judged against. The
  repo name and that line now stay put while only the list scrolls, and the
  list starts at the smallest.

## 0.7.5-rc8 — 2026-09-07

### Added
- **A model browser in the web UI.** The download icon in the top bar opens a
  search over HuggingFace's GGUF repos, and picking one lists every
  quantization it offers with its total download size, its shard count, and a
  traffic light saying whether it is expected to run on this machine — green
  fits on the GPU or comfortably in RAM, amber runs with layers on the CPU,
  red is larger than VRAM and RAM together. Downloading streams a progress
  bar and the model appears in the picker without a reload.

  The engine makes the HuggingFace calls, not the browser. Your address is
  never handed to the Hub by opening the catalog, `EULLM_WEB_ALLOWED_DOMAINS`
  stays the one place the perimeter is decided, and — the reason it was built
  this way — the catalog keeps working on a machine whose browser has no
  route out but whose engine does. That is an HPC login node, which is
  exactly where downloads have to be started when the compute nodes are
  offline.

  The traffic light is an estimate from the download size, and says so in the
  panel. The exact layer split needs the GGUF header, which needs the file;
  this exists to answer whether the download is worth starting, and that has
  to be answered before the download or not at all. It applies the same
  headroom the real sizer does, so a green light does not turn into a partial
  offload after 100 GB.

- **`POST /api/pull` works, and streams NDJSON the way Ollama does.** It was
  a stub that answered `not yet implemented` and did nothing. It now pulls
  `hf.co/<owner>/<repo>[:<quant>]`, emitting one JSON object per line —
  `{"status"}` while it works, `{"status","digest","total","completed"}`
  while bytes move, `{"status":"success"}` at the end — so an existing Ollama
  client shows a progress bar with no changes. `{"stream": false}` returns a
  single object instead. The CLI and the API now run the same download code
  rather than two copies of it.

- **New Linux CUDA download for data-center NVIDIA GPUs**:
  `eullm-linux-x64-cuda-12.4-datacenter`, built for A100 (sm_80) and H100
  (sm_90). The existing `eullm-linux-x64-cuda-13.1` remains the consumer
  build (RTX 3000/4000/5000, sm_86/89/120) and does not run on A100/H100 —
  those are a different, older compute capability that the consumer build
  never targeted. RTX A-series workstation cards are Ampere sm_86 and are
  already covered by the existing consumer download.

  **This build uses CUDA 12.4, not 13.1 like the consumer one**, so its
  minimum NVIDIA driver is r550 rather than r580. The first attempt shipped
  it on CUDA 13.1 and it would not start on CINECA Leonardo at all — CUDA 13
  requires an August-2025 driver, and Leonardo's is older, so the binary
  died with `CUDA driver version is insufficient for CUDA runtime version`
  and silently fell back to running a 27B model on CPU. A100s live
  overwhelmingly in HPC centres and enterprise fleets, which freeze driver
  versions for years: aiming this particular artifact at the newest drivers
  was the wrong trade for its audience.

### Fixed
- **`eullm pull` now downloads split GGUFs, so large quantizations can be
  pulled at all.** A model published as `…-00001-of-00004.gguf` is four
  files, and llama.cpp opens the rest from the first only once they are all
  on disk — but the pull resolved to a single filename and downloaded one.
  With four shards matching the requested quantization, none of the
  single-file branches applied and the pull ended on `multiple .gguf files
  match quant 'UD-Q4_K_XL'`. Every shard is now fetched, in order, and the
  recorded size is the sum rather than the first shard's.

  This completes the previous entry, which did not go as far as it read: it
  made the files in a per-quantization subdirectory *visible*, which changed
  the failure from `contains only a projector` to the ambiguity error above,
  but left `unsloth/Qwen3.8-Flash-Next-GGUF` — and every repo like it —
  still impossible to pull. A repo whose only model is one split is also no
  longer refused with `pass an explicit :<quant>`, which was advice that led
  straight into the same wall. An incomplete split is refused up front,
  naming the missing shards, rather than downloading most of a model and
  failing at load.

- **Images sent to a non-Gemma multimodal model were refused outright, or
  answered badly.** Two separate causes, both now fixed, found running
  Qwen3.8-Flash-Next on 4× A100.

  The first was an outright refusal: `This model requires M-RoPE positions,
  which the current MVP does not yet plumb through the decode loop`. The
  guard assumed a model with multi-dimensional positions needed four
  positions per token in the decode batch. It does not — llama.cpp
  broadcasts a text batch's single position across all RoPE sections, and
  its own reference `mtmd-cli` generates with the same scalar position we
  do. Every Qwen VL was refused for nothing. The guard is gone; `m_rope` is
  now only logged at load.

  The second was quieter and worse. The multimodal path built its prompt
  with Gemma's `<start_of_turn>` turn markers, hardcoded, for every model.
  It now renders the model's own GGUF-embedded chat template — what the
  text path has done since 0.7.0 — with the media marker placed inside the
  user message, so a Qwen VL gets ChatML and a Gemma still gets Gemma. A
  wrong template does not error, it just degrades the answer, which is why
  this survived: Gemma 4 was the only multimodal model in the catalog. The
  `think` parameter now reaches the multimodal path too. Both the API and
  `eullm run --image` are fixed.

- **`eullm pull` could not download from HuggingFace repos that put each
  quantization in its own subdirectory.** Large models are increasingly
  published that way — `unsloth/Qwen3.8-Flash-Next-GGUF` stores its files as
  `UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf` — and the
  repo listing dropped every file whose name contained a `/`, so the whole
  repo looked empty of weights. What the user saw was the misleading
  `this HuggingFace repo contains only a projector (mmproj), no model
  weights`. Subdirectories are now accepted, each path segment still
  validated exactly as a bare filename was, and the file is saved under its
  own name rather than the full repo path.

- **The Linux CUDA binaries (`eullm-linux-x64-cuda-13.1` and the new
  `-datacenter` variant) didn't run on RHEL, CentOS, Rocky Linux, AlmaLinux,
  or Oracle Linux — any RHEL 8-family distro.** They were built against
  Ubuntu 22.04's glibc, and RHEL-family distros freeze glibc for the life of
  the release (8.x stays on 2.28) — the binary failed at startup with
  `GLIBC_2.29' not found` and similar. Found getting EULLM running on CINECA
  Leonardo (RHEL 8.7). Both Linux CUDA builds now compile on a Rocky Linux 8
  base image instead, so they link against glibc 2.28 — which, being
  backward-compatible, still runs fine on current Ubuntu/Fedora/Arch/
  Windows, so nothing changes for existing users.

- **The CPU build `eullm-linux-x64` had the same problem**, and the same
  fix. It was missed on the first pass, which only moved the two CUDA
  builds: running it on Leonardo's login node still failed with
  `GLIBC_2.29' not found`. It now builds on Rocky Linux 8 too. This is the
  binary that matters most on an HPC system, since compute nodes usually
  have no outbound network and model downloads have to run from the login
  node. The Vulkan and ARM64 Linux builds are still produced on Ubuntu and
  carry the same exposure; macOS and Windows are unaffected.

### Changed
- **EULLM's own code is now licensed AGPL-3.0-or-later, not Apache 2.0.**
  This applies to new work going forward only: every version already
  published (0.7.4 and earlier) keeps its original Apache 2.0 terms for
  anyone who already has a copy — a license grant already given can't be
  revoked. The practical difference for AGPL-3.0: if you modify EULLM and
  let others use it over a network, including as a hosted service, you must
  offer them the Corresponding Source of your modified version. Running an
  unmodified build, or modifying it for purely internal/local use, carries
  no new obligation. The models EULLM runs (Qwen 3, Mistral, Falcon 3, etc.)
  are unaffected — they keep their own separate licenses. Contributions now
  require signing the project's CLA before merge.

## 0.7.4 — 2026-08-28

### Fixed
- **Loading a model with `--n-cpu-moe N` for `N` greater than 1 crashed
  instead of loading**, panicking with `last buft_override was not empty`.
  Every MoE-to-CPU layer override after the first was written into the same
  slot instead of the next free one, so the crash was guaranteed as soon as
  more than one layer needed offloading — in practice, any large MoE model
  that `--fit` or a manual `--n-cpu-moe` chose to partially offload, such as
  Qwen3-Next-80B-A3B on a single consumer GPU. `--cpu-moe` (offload every MoE
  layer in one call) and single-layer `--n-cpu-moe 1` were unaffected; this
  is what broke everything above that.
- **`--fit`'s automatic GPU-layer sizing reserved more headroom for the
  compute buffer than modern loads actually use**, so it sometimes left a
  layer or two on CPU that would have fit on GPU. The reserve was set years
  ago and had already been flagged as outdated; a real measurement on
  today's loader (27B model, 16384 context) now backs the new, smaller
  figure. This only affects the automatic split `--fit` picks when no
  `--gpu-layers` is given — `--gpu-layers` still overrides it, and
  `--no-fit` skips it entirely.

## 0.7.3 — 2026-08-23

### Changed
- **The NVIDIA downloads shrink by a large fraction, and their file names
  change.** The CUDA binaries were carrying NVIDIA's cuBLAS device code for
  every GPU architecture the toolkit supports — Maxwell through Blackwell —
  while the binary itself is built for, and can only run on, RTX
  3000/4000/5000. That unusable code is now stripped out before linking, and
  the build moved to the CUDA 13 toolkit, which had already dropped the
  oldest architectures on its own. Nothing about what the binary does or
  which GPUs it supports changes; it is the same engine in a much smaller
  file. Two consequences worth knowing before you upgrade: the downloads are
  now named `eullm-linux-x64-cuda-13.1`, `eullm-linux-arm64-cuda-13.1` and
  `eullm-windows-x64-cuda-13.1.zip` (they were `-cuda-12.8`), so a script
  that fetches the old name by URL needs updating; and they require **NVIDIA
  driver 580 or newer**, up from 570. The CPU, Vulkan and macOS builds are
  untouched.

### Fixed
- **The terminal chat cut every reply off at 2048 tokens, even with a much
  bigger context window open and mostly empty.** `--ctx-size 4096` with a
  short prompt left roughly 4000 tokens of real room, but a leftover cap
  clamped every reply to 2048 regardless, and reported it as
  `truncated — out of context` — a context exhaustion that had not actually
  happened. Longer answers, and models that think before answering, are no
  longer cut short for a reason unrelated to the context you asked for.
  `/maxtokens <n>` still sets an explicit cap when you want one.
- **A long chat with a reasoning model ran out of context far sooner than it
  should have in the terminal.** Every reply was stored in the conversation
  complete with the model's thinking, so each new turn re-sent all of the
  reasoning from every previous turn — several times more text than the
  answers themselves, for no benefit, until the context filled and replies
  came back truncated. The terminal chat now keeps the answers and drops the
  thinking, which is what the web UI already did. Long conversations with
  models like DeepSeek and the Qwen3 thinking variants now last several times
  longer before hitting the limit, and the model is no longer fed its own
  earlier deliberations as if they were part of the conversation.

## 0.7.2 — 2026-08-23

### Fixed
- **A model that fit and ran a moment ago could suddenly fail to allocate its
  context — down to `--ctx-size 512` — on a card with just enough VRAM for
  it.** The physical prefill micro-batch (`n_ubatch`) was set to 1024 instead
  of llama.cpp's own default of 512, doubling the compute buffer that sizing
  depends on; on a card where a model barely fits, that doubling was the
  difference between loading a real context and failing at every size. Now
  matches llama.cpp's default, so eullm allocates the same context a stock
  `llama-cli` does on the same file, layers, and card.
- **Roughly 300 MiB of VRAM per loaded model was reserved for output rows the
  server never uses, on top of the fix above.** The load-time graph sized its
  logit output for the full batch when a chat only ever reads one logit per
  sequence per step; that space is now reclaimed, which on a large model can
  mean one or two more layers fit on the GPU, or a bigger context, before
  anything spills to slower CPU offload.
- **Security: a request naming a model with `../` in it could reach files
  outside the model store.** A crafted `model` field (e.g.
  `"../../../../tmp/x"`) let the loader resolve, and in the delete path
  *remove*, a directory outside the store, and could confirm whether a file
  existed anywhere the process could read. Every model-name lookup now refuses
  a name that would escape the store directory. Relevant to any deployment
  that exposes the API beyond the local machine.
- **With prompt checkpoints enabled (`--ctx-checkpoints`), resubmitting an
  identical prompt on a hybrid/recurrent model could make the first reply
  token come from the wrong conversation.** A checkpoint covering the entire
  prompt left nothing to decode, so the reply was sampled from whatever the
  context last held — silently. Fixed; the affected case now re-runs the
  prompt normally.

### Added
- **`eullm -V` and the startup banner now show the exact git commit the binary
  was built from** (e.g. `0.7.2 (CUDA) [a1b2c3d4e5f6]`, with `-dirty` when the
  working tree had uncommitted changes at build time) — so a build from source
  is identifiable beyond its version number.

## 0.7.1 — 2026-08-22

### Changed
- **Bumped the pinned `llama.cpp` from tag `b10200` (2026-07-30) to `b10405`
  (2026-08-12), and re-vendored the Rust bindings (`llama-cpp-rs`) cleanly
  against upstream's own current release — the three C-API compatibility
  patches carried by hand since 0.6.70 (`load_mode`, `mtmd_input_text`'s
  length field, the multimodal bitmap helper's return type) are gone,
  superseded by upstream's own equivalent code. Brings every upstream fix
  and model architecture addition from that window. No flag, default, or
  observable behaviour changes.

## 0.7.0 — 2026-08-21

### Fixed
- **The embedding model could fail to load with `Failed to load embedding
  model: BackendAlreadyInitialized` whenever a generation model was already
  loaded** — in practice, whenever `--embedding-model` or `/api/embed`/
  `/v1/embeddings` tried to do the one thing they exist for: run alongside a
  resident chat model on a card with room for both. The generation model and
  the embedding model each initialized their own `llama.cpp` backend, but
  llama.cpp allows only one live backend per process — a second
  initialization while the first is still active always fails. This affected
  every release since 0.6.82 (when in-process embeddings first shipped)
  whenever a card had room to keep both models resident at once; a card too
  small for both never hit it, because the coexistence path is exactly the
  one that was broken. Fixed by initializing one `llama.cpp` backend at
  process startup and sharing it across every model the process loads —
  the launch model, every later model swap, and the embedding slot.

## 0.6.90 — 2026-08-18

### Added
- **`POST /api/embed` and `POST /v1/embeddings`** — text embeddings served
  from the same binary, with any GGUF embedding model (BGE, E5, and
  similar). The embedding model loads into its own slot, independent of
  whatever generation model is loaded: on a card with enough VRAM for both,
  a RAG pipeline can embed and generate without either one displacing the
  other. On a smaller card, requesting the embedding model automatically
  frees VRAM by unloading the generation model first (it reloads on the
  next generation request), and the reverse happens too — a generation
  load can evict a resident embedder if it needs the room. Which
  direction happened, and how often, is in `/api/version`'s new
  `model_swaps` field.
- **`--embedding-model <path-or-name>`** — load a text-embedding model at
  startup, on both `eullm run` and `eullm serve`, as a **reserved
  companion**: it loads first, so its weights already count as used VRAM by
  the time `--fit` sizes the generation model, and `--fit` keeps a small
  compute-buffer margin free on top for it — so both stay resident together
  whenever the card has room, instead of depending on which of two
  independently-launched processes claims VRAM first. A reserved companion
  is never evicted to free room for a generation load, unlike an embedding
  model loaded on demand by naming it in a request. If reserving that
  margin would leave the generation model no headroom at all, the launch
  proceeds anyway with a warning and the embedder falls back to loading on
  demand, exactly as if the flag had not been given.
- **`--keep-alive <duration>`**, plus a per-request `keep_alive` field
  (Ollama-compatible) on `/api/generate`, `/api/chat`,
  `/v1/chat/completions`, `/api/embed` and `/v1/embeddings`. Idle-unloads a
  model after this long without a request, so a card left untouched
  actually goes idle instead of holding an active CUDA context (and its
  higher memory clocks) indefinitely. Unset by default — matches every
  earlier release, where nothing unloaded a model on its own.
- **An empty `prompt` on `/api/generate`, or an empty `messages` array on
  `/api/chat`, now loads (or `keep_alive`-refreshes) the model without
  generating anything** — Ollama's documented way to warm a model up in
  advance, which previously fell through to the model as literal input.

### Fixed
- **A mistyped slash command in the terminal chat is no longer sent to the
  model as a message.** `/q` (and any other unrecognised `/`-prefixed line)
  now prints the command and points at `/help` instead of being answered by
  the model at a few tokens per second with no indication of what happened.
  `/q` also now works as an exit command, alongside `/bye`, `/exit` and
  `/quit`. A message that genuinely starts with a literal `/` still goes
  through — type `//` and the first slash is stripped.
- **The model picker now shows directories with no `manifest.json`.**
  Reorganizing a loose `models/x.gguf` into `models/x/x.gguf`, an
  interrupted pull, a restored backup, or a directory copied from another
  machine all used to vanish from the picker, even though `eullm list` and
  running the model by path both still worked. The picker now finds these
  too — skipping any `mmproj*.gguf` sitting alongside them.

## 0.6.81 — 2026-08-11

### Changed
- **The daemon writes its log to `~/.eullm/logs/eullm.log`, not `/tmp`.**
  The log path was derived from the PID file, so it inherited `/tmp` — a
  directory that is small on many systems and is cleared on reboot or
  under space pressure, which is exactly when the daemon's log is the only
  record of what happened. The PID file stays in `/tmp`, where a file that
  is meaningless after a reboot belongs. Reported by
  [@PeterHickman](https://github.com/PeterHickman) (#354).

### Added
- **`qwen3.5-9b` in the catalog** (`eullm run qwen3.5-9b`). Qwen 3.5 9B,
  Apache 2.0, hybrid architecture: three Gated DeltaNet blocks per
  full-attention block, so only 8 of its 32 layers carry a KV cache and
  its 262K native context is affordable on a mid-range card. 5.7 GB at
  Q4_K_M. Vision-capable through the projector shipped with it, which
  `eullm pull` fetches alongside the weights.
- **`--logfile <PATH>`**, on both `run` and `serve`, to put the daemon log
  wherever the deployment wants it (`/var/log/eullm.log`, a mounted
  volume). Setting `--pidfile` on its own still keeps the log beside the
  PID file, so a deployment that already redirects one is unaffected.

### Fixed
- **Ctrl+C stops the process, instead of leaving it running invisibly.**
  The shutdown message printed and the terminal came back, but the process
  stayed alive until any in-flight work finished — with a long prompt in
  progress, that is minutes of an apparently-dead process still holding
  the port and the model's memory. `#[tokio::main]`'s runtime drop waits
  for every blocking task, and inference runs in exactly those. The
  process now exits once the command is done: nothing needed the wait,
  since the audit trail is written per completed request and models are
  read-only.

### Performance
- No engine change, but a measurement worth acting on: on a Radxa Orion
  O6, the `eullm-linux-arm64-cix-p1` binary is **2.2–3.1× faster at prompt
  processing and 1.8× faster at generation** than the generic
  `eullm-linux-arm64` one (qwen3-4b Q4_K_M, CPU-only, same GGUF, same
  flags). The two builds differ only in the CPU instruction set their
  kernels are compiled for. If you run this board, use the `cix-p1`
  binary; the generic one exists so ARM64 boards without those extensions
  still work. Full A/B in `docs/arm-cix-p1-cpu-profile.md`.

## 0.6.80 — 2026-08-10

*Accumulated through pre-releases `rc1`–`rc12`, each validated on real
hardware as it landed. Two users' reports drove most of this release: tool
calling and the model-identity fixes came from [@odlg](https://github.com/odlg)
running EuLLM behind an IDE agent, and the sizing work came from watching a
16 GiB card actually load these models — a vision model, a dense 27B and a
35B MoE swapped back and forth in one conversation.*

### Changed
- **The GPU offload is now sized automatically, without `--fit`.** Loading
  a model larger than the free VRAM used to end in an out-of-memory error;
  with sizing the worst case is a slower partial split, so the old default
  was the one that picked the crash. It bit a user mid-session: a chat-UI
  switch to a 27B loaded with `all` layers and died. Three things keep it
  out of the way: `--gpu-layers` becomes an upper bound rather than a
  fixed count — sizing still runs and may offload fewer, so a number
  chosen for one model cannot run the next one out of memory — `--no-fit`
  restores the previous behaviour outright for anyone who wants to force
  a count past the estimate, and automatic sizing never asks questions:
  it applies the split and logs one line naming both flags. Passing `--fit`
  explicitly still means what it did: on an interactive terminal a partial
  split asks for confirmation. Where free VRAM cannot be probed (any
  non-CUDA build) sizing stays silent and `--gpu-layers` is used as-is.

### Added
- **Tool calling on the OpenAI endpoint** (#334). `tools` and `tool_choice`
  in a `/v1/chat/completions` request now reach the model: the prompt is
  rendered through the model's own chat template with the request's full
  OpenAI-format JSON (tool definitions, `tool` role messages, and
  assistant `tool_calls` in the history all survive), and the raw output
  is parsed back with llama.cpp's format-aware parser — the same one
  llama-server uses — into structured `tool_calls`, `content`, and
  `reasoning_content`, with `finish_reason: "tool_calls"` when the model
  called something. Reasoning arrives in `reasoning_content` on this path,
  which is what clients render as a separate thinking box. Works on models
  whose GGUF embeds a chat template (Qwen3 family and most modern
  releases); without one, tools are ignored with a logged warning, as
  before. One knowing limit: tool requests are parsed whole, so a
  streaming request gets its answer as a single delta rather than
  token-by-token — incremental tool-call streaming is separate future
  work. From rc6, a strict parse failure no longer leaks the raw call
  markup into the reply: the parser retries in salvage mode, which
  extracts the tool calls it recognized even when surrounding text
  confused the strict grammar (reported live in #334 on a second-round
  call, "unparsed peg-native output"). rc8 adds the last line of defense
  for the case where both parse modes reject a reply whose call block is
  perfectly readable — reproduced byte for byte from the #334 report: a
  format-agnostic extractor recognizes well-formed native-syntax
  `<tool_call>` blocks and returns them structured, with the surrounding
  text as content. Only a reply with no readable call at all still falls
  back to plain text.

### Fixed
- **Automatic sizing no longer produces a split the loader then refuses.**
  Swapping into a 27B on a 16 GiB card loaded the weights and then failed
  to allocate a context at all, down to 512 tokens: *"allocation succeeded
  but left only 10% of GPU memory free"*. Two parts of the engine disagreed
  about how much VRAM must stay free — the sizer aimed to leave 3% of what
  was free, the loader's context probe requires 12% of the card's total —
  so the sizer could hand over a layer count that could never load. The
  sizer now respects the loader's floor, which is the larger of the two on
  any card with memory in use.

- **A vision model no longer pins the server to sequential mode.** After
  launching a multimodal model, every model swapped in afterwards ran
  without the continuous-batching scheduler, because the sequential
  fallback that vision needs was passed on to the server instead of
  staying with the model that needed it. The requested batch size is kept;
  the fallback is re-applied per model, to whichever one actually carries
  a projector.

- **Switching away from a vision model no longer breaks the next load.**
  Launching a multimodal model (Gemma 3/4 and friends) and then switching
  to any other model from the chat UI failed with `mismatch between text
  model (n_embd = 2048) and mmproj (n_embd = 2560)`: the projector found
  for the launch model was handed to the server as a fallback and applied
  to every model swapped in afterwards. Only an explicit `--mmproj` is a
  fallback now. Models with a projector of their own still find it, from
  the store entry or from the file beside their weights.

- **A download onto an unmounted volume says so, instead of "File
  exists".** When the model store lives behind a symlink to a volume that
  is not mounted, creating the destination directory fails with EEXIST —
  the link is there, it just leads nowhere — and the pull reported
  `Download failed: File exists (os error 17)`, which reads as "you
  already have this model". The download path now uses the same
  diagnostic the rest of the store already had: it names the dangling
  symlink and says to mount the volume or set `EULLM_MODELS_DIR`.

- **Different quants of the same model are different models again**
  (#345). Switching between `repo:UD-Q5_K_XL` and `repo:UD-Q4_K_M` did
  nothing: the server compared names with a file-stem rule that cuts at
  the last dot, so every `ornith-1.*` quant collapsed into `ornith-1` and
  the requested model looked already loaded. Comparison now keys on the
  full name (path component and `.gguf` extension aside), so names with
  dots in them — `qwen3.6-27b`, any `x.y` release — stay distinct.
  Related: running a bare `hf.co/owner/repo` when a quant of that repo is
  already downloaded now uses it instead of downloading a second copy; if
  several are present, it lists them and asks which one, rather than
  guessing.

- **`--fit` no longer overcharges KV on hybrid-SSM models, so far more
  layers reach the GPU at large contexts.** Found by a user reading nvtop:
  at `--ctx-size 262144` on Qwen3.6-35B the sizer used ~6 GiB of a 16 GiB
  card and left the rest idle. The sizer charged every layer a full KV
  slice, but hybrid models pay KV only on their full-attention layers (one
  in four on Qwen3.6, `full_attention_interval` in the GGUF header); the
  other layers carry fixed-size recurrent state. The per-layer and
  total-KV estimates now scale by that cadence, on both the dense split
  and the MoE sizing path. Classic transformers are unaffected. Measured
  on the 35B MoE at the 262144 extreme: from ~11 tok/s with the GPU idle
  to ~40 tok/s with the card 89% packed. Measured equilibrium for a 16
  GiB card, for reference: 32768 context with q8_0 KV runs at ~45
  chunk/s, and a 5900-token answer completes without truncation. From
  rc7 the paying-layer count is exact instead of averaged — an offloaded
  block can hold one more attention layer than the mean (a block of 22
  with cadence 4 holds 6, not 5.5), and that half-slice under-charge was
  eating ~0.5 GiB of the safety margin at large contexts. From rc8 the
  discount also applies to hybrid GGUFs that ship WITHOUT the explicit
  cadence key: llama.cpp hardcodes the default of 4 for the qwen35 family
  and qwen3next before even reading the key, and real models rely on that
  (Ornith-1.0-35B, arch `qwen35moe`, has no such key at all), so the
  sizer now reads `general.architecture` and applies the same default.

- **Normal vertical spacing between blocks in the chat UI.** Headings,
  lists, tables and code blocks were surrounded by up to three times the
  intended air, and a blank line between numbered list items visibly
  restarted the numbering. Two causes stacked on top of the elements' own
  margins, and both are fixed: the source's blank lines next to a block
  element rendered as visible gaps (the message body preserves newlines,
  which is what separates plain-text paragraphs), and the renderer's own
  join put a newline between every pair of elements, which between two
  blocks — two list items included — rendered as one more empty line.
  Fixed in two steps: rc3 removed the first cause, rc4 the second, which
  real output showed was the dominant one. Blank lines between plain
  paragraphs still render exactly as before.

- **Markdown tables render as tables in the chat UI** (#335). They used to
  come out as plain text with visible pipes. GFM syntax — a header row, a
  `|---|` separator, optional `:` alignment markers — now produces a real
  table, with wide ones scrolling inside their own box instead of
  stretching the page. Tables inside code blocks are left alone.

## 0.6.70 — 2026-08-08

*Accumulated through pre-releases `rc1`–`rc21`, each validated on real
hardware as it landed: the dynamic chat template across every locally
available model family (Qwen3/3.6 dense and MoE, QwQ, gemma-4 including
vision, DeepSeek-R1 distills), `--fit` auto-sizing on big-vocabulary and
MoE models, and the reasoning-mode toggle end to end.*

### Added
- **Switching model mid-conversation now tells the new model it is not the
  old one — once, at the switch point.** The web UI keeps the conversation
  across a model switch, and the new model reads the previous model's
  turns as its own words: observed live, gemma-4 introduced itself as Qwen
  "to be consistent with my previous answer" (its own reasoning said so).
  The UI now records the switch as a single system turn inserted into the
  history *at the point where it happened* — naming who wrote the earlier
  replies and inviting the new model to answer as itself — plus a visible
  divider in the transcript. Nothing is repeated on later prompts, the
  conversation is never cleared or compressed, and the history before the
  switch stays byte-identical so prefix KV reuse keeps working. Flipping
  the dropdown back and forth without sending coalesces the pending note
  (and cancels it when returning to the model the conversation was already
  on).

- **The web UI's "Reasoning mode" checkbox now actually works on the
  dynamic-template path.** The Settings checkbox (and the API's
  `think: false`) was silently ignored for any model rendered through its
  own GGUF-embedded template — the Jinja render never received the flag.
  It now maps to llama.cpp's `enable_thinking` template input: models
  whose template has a reasoning toggle (the Qwen3 family) render their
  official suppression form (Qwen3.6 emits the same pre-closed empty
  `<think>` block the hardcoded ChatML fallback injects by hand);
  always-reasoning models (DeepSeek-R1, QwQ) have no suppressed form and
  ignore it, as before. Checkbox label updated to say exactly that.
  Reasoning stays ON by default — suppressing it on models that need it
  degrades answers, and unchecking is one click for the models where it
  works.

### Added
- **`--fit` now works on `serve`, and on every model swap — without ever
  prompting.** Found live: `run --fit` sized a dense 27B at 43/64 layers,
  then switching to the 22 GB MoE from the web UI loaded it with those
  same launch settings — no expert offload, wrong split — and OOM'd
  ("Failed to load model: null result from llama cpp"). The `--fit`/
  `--fit-strict` flags moved into the shared `RuntimeOpts` (so `serve` has
  them too), and `api::swap_model` now runs the same sizing before every
  load — the initial lazy load on `serve` and every API-triggered swap on
  both commands — after the old model is unloaded, so the measured free
  VRAM is real. MoE auto-sizing resolves silently as always; a dense
  partial split is applied and logged instead of asked about (a daemon has
  nobody at the keyboard — `serve` started from a shell is still a TTY, so
  the interactive gate alone would have blocked it); `--fit-strict`
  surfaces as an error to the API caller instead of a question. The server
  also now inherits the user's original `--gpu-layers`/`--cpu-moe`/
  `--n-cpu-moe` flags rather than the values a launch-time fit computed
  for the first model.

### Fixed
- **Reasoning models no longer get truncated mid-think by the default
  response cap.** Validating the reasoning toggle on real hardware,
  Qwen3.6-35B spent ~2000 tokens thinking about a hard question and hit
  the web UI's 2048 max-tokens default before answering at all. The
  server's own default was already correct (unlimited, clamped to the
  remaining context, matching Ollama's `num_predict=-1`) — but the web UI
  always sent its fixed 2048 on top of it, and the `--cli` REPL had the
  same 2048 default of its own. Both now default to unlimited: the web
  Settings field reads "0 = unlimited" and omits the cap from the request,
  and `/maxtokens 0` in the REPL restores unlimited after setting a cap.
  The context window (`--ctx-size`) remains the real bound — reasoning
  models benefit from raising it beyond the 4096 default; previous-turn
  reasoning was already stripped from the resent history, so the window is
  spent on the current turn only.

- **Reasoning no longer leaks as plain text with a dangling `</think>` on
  the dynamic-template path.** Found on real hardware the day the dynamic
  template reached the batching path (rc16): both Qwen3.6 models answered
  in the web chat with their whole reasoning as ordinary body text ending
  in a bare `</think>` — no Reasoning box. Their template *pre-opens* the
  thinking block in the prompt, so the model starts mid-think and emits
  only the closing tag, leaving clients nothing to key on. The dynamic
  path now strips a pre-opened thinking tag from the rendered prompt's
  tail (llama.cpp reports the template's tag delimiters), so the model
  emits the opening tag itself and the full block stays in the output —
  the same deliberate deviation, borrowed from Ollama, that the hardcoded
  DeepSeek-R1 template has always documented and applied.

- **The dynamic GGUF chat template now works with continuous batching too —
  the web/API and CLI paths finally build prompts the same way on every
  loading path.** Found on QwQ-32B-Preview: asked "ciao come ti chiami?"
  via the web chat it answered as an OpenAI assistant and leaked a literal
  `<|im_start|>` into the visible reply, while the same question via
  `--cli` on the same running binary answered cleanly. The web/API path
  only rendered the model's own embedded Jinja template in sequential
  mode; with the batching scheduler (the default — even `--batch-size 1`
  runs it) it silently fell back to the hardcoded name-detected template,
  which for QwQ meant bare ChatML without the default system turn the
  model was trained to expect. The scheduler now shares its model with
  API/CLI threads for template rendering (read-only, the same pattern
  llama-server uses: HTTP threads render prompts while slots decode),
  through a weak reference so an in-flight request can never pin a
  swapped-out model's VRAM. Both `build_chat_prompt` (web/API) and
  `build_cli_prompt` (`--cli`) now try the embedded template first on
  both backends and fall back to the hardcoded family template only when
  the GGUF has none.

- **`--fit` failed outright on big-vocabulary models — including the one
  MoE model the new auto-sizing was built for.** Found on real hardware
  immediately after rc14: picking Qwen3.6-35B-A3B from the menu printed
  "--fit could not size the model: could not parse layer count", fell back
  to `--gpu-layers all`, and OOM'd — the exact failure `--fit` exists to
  prevent. The file's layer count was present and readable; the parser read
  only the first 8 MiB of the file and gave up wholesale when the metadata
  ran past that — and this model's 248k-token vocabulary alone overruns it.
  The header parser now keeps what it has already read when the buffer ends
  (the layer count and attention dims sit well before the tokenizer block,
  which is also why it now stops as soon as it has them), and the MoE
  tensor-layout reader — which genuinely needs the full metadata span,
  since the tensor table sits after it — retries with larger read budgets
  instead of failing. The MoE sizing decision also moved *before* the
  "doesn't fit, continue?" prompt: it always resolves to a loadable
  configuration, so there is nothing left to ask — previously the prompt
  quoted a whole-layer split that the MoE step was about to override.
  Confirmed not MoE-specific before release: dense Qwen3.6-27B (same 248k
  vocabulary) failed identically on rc14 — same root cause, same fix; its
  `qwen35.block_count` sits at key 17, twenty keys before the tokenizer
  arrays that overrun the buffer, and the suffix-based key matching is
  architecture-agnostic so the hybrid-SSM `qwen35` arch needs no special
  handling.

### Added
- **`--fit` now auto-sizes MoE expert offload too, not just whole GPU
  layers.** Previously `--fit` (on by default from the interactive picker)
  only decided how many *whole* transformer layers fit on the GPU — it had
  no notion of MoE expert tensors, so a large mixture-of-experts model could
  be judged "doesn't fit" and prompt to abort, or worse be judged "fits" and
  then OOM at load, even though `--cpu-moe`/`--n-cpu-moe` would have let it
  run. `--fit` now parses the GGUF's tensor-info section (real per-tensor
  byte sizes from consecutive tensor offsets, not a type/shape guess) to
  split each layer's weight into expert vs. non-expert bytes, and — when the
  user hasn't already chosen `--cpu-moe`/`--n-cpu-moe` themselves —
  automatically computes the minimum number of layers whose experts need to
  move to CPU RAM for the rest to fit fully on GPU. If even every expert on
  CPU RAM still doesn't leave room for the non-expert weights, it falls back
  further to a reduced whole-layer split for those too (down to fully CPU in
  the extreme case) — the model always loads, never a size-related OOM, just
  possibly slower. Implements roadmap item `0.7-E`.

### Fixed
- **The default math-formatting hint is gone for good, not just moved.**
  rc12 tried to keep it on by default by folding it into the outgoing user
  turn instead of a `system`-role message, on the theory that the system
  role itself was the trigger. Real-hardware testing disproved that: the
  identical question on the identical model (DeepSeek-R1-Distill-Qwen-14B)
  still hallucinated — this time inventing the name "MathAI" — with the
  hint riding along in the user turn (prompt token count confirmed it: 57
  tokens web vs. 16 tokens `--cli` for the same question). The common factor
  across both failed attempts was appending unsolicited instructions to a
  short, unrelated prompt, not which role carried them. There is no default
  nudge anymore in either place; it's opt-in only, typed into the system
  prompt field in Settings.
- **The browser chat's default system message broke every model tested
  except the one it was implicitly tuned for.** After the previous fix made
  `--cli` and the browser chat share the same template decision, real
  hardware testing surfaced a browser-only regression: with the identical
  question ("ciao come ti chiami") and the identical model, `--cli` answered
  correctly while the browser chat did not — ruling out the chat template
  itself and pointing at the one thing still different between the two.
  That was the browser's always-on default system message, a LaTeX
  formatting hint. On DeepSeek-R1-Distill-Qwen-14B it produced an entire
  unrelated calculus derivation instead of a greeting — DeepSeek's own
  model card recommends against any system prompt for R1 models, and an
  atypical one appears to send them into a stereotyped reasoning trace from
  training instead of engaging with the actual turn. On Qwen2-VL-2B and
  gemma-4-e4b it produced unrelated hallucinated identity claims. The
  browser chat now starts with no default system message, matching the
  CLI; the LaTeX hint is still available, opt-in, from Settings.
- **`eullm run --cli` answered differently than the browser chat for the
  identical model and question.** The dynamic GGUF chat template added
  earlier in this version only reached the web/API chat handlers; the
  terminal chat built its prompt exactly as before, always through the
  hardcoded per-family template. Two doors onto the same loaded model
  deciding differently depending only on which one was used to ask. `--cli`
  now goes through the same decision (`build_cli_prompt`, mirroring
  `api::routes::build_chat_prompt`): the model's own embedded template first
  in sequential mode, the hardcoded fallback otherwise — identically to the
  browser chat.
- **A context that barely fit at load time could crash outright — not just
  fail cleanly — on the very first real request.** Found on real hardware
  running rc8: `--ctx-size 65536` reduced to 4096 with no warning of
  anything unusual, and the first message crashed the process (a llama.cpp
  `GGML_ASSERT`, not the clean "does not fit" error this probe exists to
  produce). Re-running the identical command landed on a smaller size
  instead and worked — pointing at free VRAM fluctuating slightly between
  runs, with the probe having accepted a candidate that left nothing to
  absorb that. `probe_and_shrink_context` now requires at least 12% of the
  GPU's memory to stay free after the probe's own context is allocated, not
  just a successful allocation, rejecting a knife-edge fit the same way it
  already rejects an outright failure. It also no longer settles for the
  first size that clears that bar: plain halving from a large request can
  land far below what's actually usable (65536 down to 16384 skips
  everything in between), so it now refines upward from there in
  1024-token steps to recover as much of that middle ground as still fits
  with margin.
- **A multimodal model's load-time context probe undersold what an ordinary
  text message needs.** The previous fix (below) made the probe use the same
  batch size a real *image* request needs, since that's usually smaller than
  the general text batch — but a model loaded with an mmproj still receives
  plain text-only messages too, and those go through the ordinary
  `generate`/`generate_streaming` path, whose batch is `--n-batch` capped at
  1024, not the smaller image-sized one. Found immediately on real hardware:
  `--ctx-size 65536` reduced clean to 4096, then the very first text-only
  message (no image attached) failed with the OOM the probe exists to catch,
  while a follow-up message with an image went through fine. The probe now
  checks the larger of the two batch sizes a loaded multimodal model can
  actually be asked to serve, not just the image-request one.

### Added
- **Chat models that ship their own template in the GGUF now use it,
  instead of a name-based guess.** Comparing eullm's answers against
  llama-server's for the same `gemma-4-12b-q8` model turned up a real
  correctness bug: the file's actual chat template — read from its GGUF
  metadata — is a reasoning-channel, tool-calling format completely unlike
  Gemma's own `<start_of_turn>`/`<end_of_turn>` markers, but eullm's Gemma
  detection (matching on the model name) built a plain Gemma-shaped prompt
  regardless. The model still answered, because LLMs are forgiving of a
  slightly-off prompt, but not the way it was actually instruction-tuned —
  and it explains the `<|channel|>`/`<|message|>` marker leakage the harmony
  filters (0.6.69) were already band-aiding. Sequential-mode requests (any
  model without continuous batching active, which includes every multimodal
  model today) now render through llama.cpp's own Jinja engine reading the
  GGUF's embedded template — the same mechanism llama-server uses by
  default — and fall back to eullm's own per-family templates only when a
  model has no embedded template at all. Continuous-batching requests are
  unchanged for now: the scheduler runs the model on its own thread and
  doesn't expose it to this code path yet.

### Fixed
- **A multimodal model no longer reserves a compute buffer sized for a
  2048-token image when the image itself needs a few hundred.** The fix above
  (probing with the same batch a real image request uses) exposed a second,
  pre-existing sizing problem: that batch defaulted to the general text
  prefill batch (`--n-batch`, 2048), not to how many tokens an image actually
  encodes to. Found immediately after shipping the probe fix, on the same real
  hardware: a 12B Q8 vision model that needs its context reduced all the way
  to 1024 to fit, even though Gemma 4's own projector output for that image
  was ~266 tokens — nowhere near 2048. `EULLM_IMAGE_MAX_TOKENS` still raises
  this explicitly for higher-resolution images; absent that, the floor is now
  512 (comfortably above a typical single image slice) instead of following
  the text batch size upward. Every multimodal model gets a meaningfully
  larger usable context as a result.
- **The context probe at load time now proves what a real image request will
  actually need, not a smaller stand-in.** `generate_multimodal` sizes its
  batch/micro-batch to fit a whole image in one pass — larger than the plain
  text batch the load-time probe (added earlier in this same pre-release) was
  using. Found on real hardware, on rc4: a 12B Q8 vision model loaded clean at
  `--ctx-size 4096` — the probe passed — and then the same OOM the probe
  exists to catch anyway on the first message with an attached image, because
  that request's compute buffer was sized differently than the one just
  proven to fit. The probe now uses the same multimodal batch sizing as the
  real request whenever an mmproj is configured, so a load-time pass means an
  image request will actually go through.

### Changed
- **Bumped the pinned `llama.cpp` from a commit six weeks old to tag
  `b10200`, current as of 2026-07-30.** Brings every upstream fix and model
  architecture addition from that window. Three C-API breaks needed porting
  in the vendored Rust wrapper: `use_mlock`/`use_mmap` became a single
  `load_mode` value (no user-visible change — eullm never overrides either
  flag), the multimodal input struct gained a required length field, and a
  multimodal helper's return type changed shape internally. None of this
  changes any flag, default, or observable behaviour; it keeps eullm current
  with upstream instead of falling further behind.

### Fixed
- **A context that will not fit is caught at load, and shrunk automatically
  instead of failing on the first message.** The sequential engine — every
  multimodal model, and anything run with `--batch-size 0` — creates its
  context on the first request rather than at load, so an oversized
  `--ctx-size` printed "Model loaded successfully" and only failed once a chat
  message actually asked for the KV cache. Found running a 12B Q8 vision model
  plus its projector on a 16 GB card: `--ctx-size 4096` loaded clean and then
  refused every message, and `--cache-type-k/-v q8_0` did nothing about it —
  Gemma 4's mixed sliding-window architecture forces f16 regardless of what is
  asked for, so that flag was never the lever here. The context is now proven
  by allocating it once during load; a size that does not fit is halved and
  retried until one does, with the reduction and the KV cost printed plainly,
  or the load fails outright if even a 512-token window will not fit. The
  startup banner reports the size actually used, not the one that was asked
  for, so the two numbers it prints — context and KV memory — always describe
  the same load.
- **The startup banner no longer claims continuous batching on a model running
  sequentially.** A multimodal model forces the sequential engine, and the log
  said so, but the banner two lines below still printed `Mode: continuous
  batching` — the corrected value never left the block that computed it. The
  same stale number was handed to the API server, so it believed it had a
  batching scheduler that did not exist.
- **The name `eullm list` shows is always a name you can run.** It printed the
  `id` recorded inside each manifest, which is not necessarily the directory
  the model lives in. A manifest edited by hand, or copied from another model,
  therefore made a model list under a name that resolves to a *different*
  model, leaving it impossible to start: `run`, `rm` and `show` all resolve the
  directory. Found on a real store where a 12B listed under a 4B's name and
  could not be launched at all. The listing now shows the directory, and the
  `id` field is advisory.
- **A model whose manifest is missing no longer disappears from `eullm list`
  without a word.** The listing counted a directory only when it held a
  readable `manifest.json` and skipped everything else in silence, so an
  interrupted pull, a restored backup or a directory copied from another
  machine left weights on disk and nothing on screen. The store this was found
  on had 12 GB of a model hidden that way. Those directories are now reported
  under the table, with the reason and how to repair them.
- **DeepSeek R1 models answer instead of declining the turn.** R1 and its
  distills are trained on DeepSeek's own chat format, and eullm was falling
  back to ChatML for them. The result was not a worse answer but none:
  `deepseek-r1-distill-14b` replied with an empty think block and end-of-turn —
  six tokens, empty content — deterministically, on every request, over the API
  and in the terminal chat alike. They now get the DeepSeek template
  (`<｜User｜>` / `<｜Assistant｜>`), matching Ollama's behaviour for the same
  models, and previous turns' reasoning is stripped from the history exactly as
  DeepSeek's own template does, so long chats do not re-feed thought that the
  model was trained never to see.

## 0.6.60 — 2026-07-30

### Changed
- **`eullm serve` now defaults to one request at a time, not eight.**
  `--ctx-size` is the total KV budget and is split evenly across batch slots,
  so the old default of 8 gave each request an eighth of the window: with the
  4096 default context, 512 tokens. A reasoning model spends that before it
  finishes thinking, so the answer stopped mid-sentence and came back as
  `done_reason="length"` — with nothing pointing at a flag, because the
  operator had never set one. `run` already defaulted to 1 and now `serve` does
  too.

  **If you serve concurrent clients, set `--batch-size` explicitly**, and raise
  `--ctx-size` with it: `--batch-size 8 --ctx-size 32768` keeps the same 4096
  tokens per slot the old default only appeared to give you. Requests beyond
  the slot count queue rather than fail.

### Fixed
- **`eullm serve` now prints the same startup diagnostics as `eullm run`.**
  `GPU backend`, `CPU features`, `GPU layers`, `Context`, `KV cache` and
  `Threads` were printed by `run` alone, so anyone driving the engine as a
  daemon — every automated harness, and everyone using it as a backend behind
  an editor or a UI — never saw which backend actually initialised or how many
  layers were offloaded. Those are the lines that diagnose a wrong-looking
  result, and the people who could not see them are the ones best placed to
  report one. `serve` starts without a model, so it prints them after each
  model load rather than at startup.
- **Two security advisories in the dependency tree, both now closed.**
  `rustls-webpki` could panic while parsing a certificate revocation list, on a
  path reached *before* the CRL's signature is verified (RUSTSEC-2026-0104), and
  `crossbeam-epoch` dereferenced an invalid pointer when formatting a null
  atomic pointer (RUSTSEC-2026-0204). Both arrive through dependencies rather
  than our own code — the first through the HTTPS client used for model
  downloads, the second through llama.cpp's Rust bindings — and both are fixed
  by the updated versions in this release. Neither is known to be triggerable
  by anything eullm does, and they were found by a check that did not exist
  before this release rather than by a report.

## 0.6.52 — 2026-07-28

### Fixed
- **The terminal chat works on multimodal models.** 0.6.51 stopped `--cli` and
  `--no-ui` from killing the engine on a model that loads in sequential mode,
  but it did so by explaining that the terminal chat was unavailable there —
  which covers every vision and audio model, so `eullm run <a vision model>
  --cli` still left you without a prompt. The chat now runs on either backend,
  so it is available for exactly the same models the API is.
- **The arrow keys work in the terminal chat and in the model picker.** Both
  prompts read the line raw, so pressing left to fix a typo printed `^[[D` on
  screen and put it in what you sent: a bewildering "Invalid choice" at the
  picker, and escape sequences inside the message at the `>>>` prompt. 0.6.50
  removed them from the value but not from the display, and left the cursor
  unable to move. Both prompts now use a real line editor: left and right move
  the cursor, backspace works anywhere in the line, and up and down recall what
  you typed earlier in the session. That history is kept in memory only and is
  never written to disk. Ctrl+C discards the line being typed instead of killing
  the engine; Ctrl+D quits, as does `/bye`.
- **Asking for the terminal chat and not getting it is never silent.** Only two
  things can stop it now — no model loaded, or a standard input that is not a
  terminal — and each says which.

## 0.6.51 — 2026-07-28

### Fixed
- **`--cli` and `--no-ui` no longer make the engine exit immediately.** On a
  model that loads in sequential mode — every multimodal model, and anything
  run with `--batch-size 0` — asking to stay in the terminal printed "Type a
  message to chat" and then quit without a word, taking the API server with it.
  The terminal chat needs the batching scheduler, which those models do not
  have. The engine now stays up and serves the API, and says plainly that the
  terminal chat is unavailable for this model instead of promising it. It still
  does not give you the terminal chat on those models — 0.6.52 does that.
- **A context that does not fit says what did not fit.** Asking for a large
  `--ctx-size` and getting `Failed to create context: null reference from
  llama.cpp` told you nothing: the window was the thing that failed, and its
  cost was on screen two lines earlier. The error now names the window, the
  memory its KV cache needs, and the two flags that change it. Seen with
  `--ctx-size 131072` on a 4B model, where the cache alone wants about 17 GB.

## 0.6.50 — 2026-07-28

### Fixed
- **The arrow keys no longer break the model picker.** Pressing left to correct
  a typo at the `Choice >` prompt inserted `^[[D` into the line and answered
  "Invalid choice" for what looked blank. Those keys are now ignored. This is
  not line editing: the cursor still cannot be moved, but a keystroke that does
  nothing no longer breaks the input it lands in.
- **A download no longer goes silent partway.** The projector was fetched
  without a progress counter, so a pull sat for the best part of a minute
  between announcing the file and finishing, with nothing on screen. It reports
  progress like any other download, and its line is closed before the next
  message rather than being written over.

## 0.6.49 — 2026-07-28

### Added
- **Pulling a vision model from HuggingFace brings its projector too.** A
  catalog model already did this; one pulled by repo name did not, so the
  weights arrived without the file that lets the model see, and you had to
  notice the second file yourself and pass `--mmproj`. `eullm pull
  hf.co/owner/repo` now fetches both, the same as llama.cpp's `-hf`. If the
  projector download fails the model is still usable for text, and the warning
  says so.

### Fixed
- **A projector is no longer mistaken for the model itself.** It is a `.gguf`
  in the same repo, so on a vision repo a plain pull saw two candidates and
  refused as ambiguous, and asking for `:F16` could download `mmproj-F16.gguf`
  as the weights, which then failed to load with an error about the file
  rather than about the choice.

## 0.6.48 — 2026-07-28

### Added
- **A Vulkan binary, `eullm-linux-x64-vulkan`.** Until now the published GPU
  builds were NVIDIA only, which left out every AMD and Intel GPU — including
  the unified-memory laptops and mini PCs whose integrated graphics can address
  far more memory than a consumer discrete card. Vulkan needs a driver on your
  machine (mesa RADV, amdvlk, NVIDIA, Intel ANV) and `libvulkan.so.1`; nothing
  is bundled, unlike the CUDA builds which ship their runtime. First community
  run: a Ryzen AI 9 HX 470 with Radeon 890M, all layers offloaded.

  Two releases announced this binary before one carried it. 0.6.46 failed to
  build it, and 0.6.47 built it and then did not attach it, because the list of
  files to publish was maintained by hand and nobody had added a line. Its
  checksum was in `checksums.txt` both times, which is how the second one was
  spotted. The release now publishes whatever was built rather than a list
  someone has to remember to update.

## 0.6.47 — 2026-07-28

### Added
- **A projector next to the weights is found on its own, and `--mmproj` names
  one that is not.** Vision and audio models only worked when pulled from the
  catalog: the projector was looked up by model id inside the model store, so a
  GGUF you downloaded yourself could never be multimodal, whatever sat beside
  it. A file called `mmproj*.gguf` in the same folder as the weights is now
  used automatically — the layout every HuggingFace vision repo ships — and
  `--mmproj <path>` covers the case where the two live apart. Available on both
  `run` and `serve`.

### Fixed
- **Asking a text-only model for an image now says what to do about it.** The
  refusal read "engine is in batched (text-only) mode", which is true and
  useless: it named an internal mode rather than the missing projector. It now
  names the model, and says both ways to get one.
- **A model you pulled yourself now appears in the model lists.** Both
  `/v1/models` and `/api/tags` were assembled from the built-in catalog and
  whatever was loaded at that moment, so a model downloaded from a URL or a
  HuggingFace repo was invisible to them. On `/v1/models` that is the
  difference between usable and not: a coding editor offers the models that
  endpoint names, so one it never names cannot be selected at all. Reported by
  a user whose pulled 35B ran fine in the chat UI and could not be reached from
  the editor.

## 0.6.46 — 2026-07-28

### Added
- **Image and audio input now work on a build from source.** Multimodal is a
  default feature, so `cargo build --release --features vulkan` (or cuda, or
  rocm) gets it without asking. Every published binary already had it; only
  hand-built ones did not.

### Fixed
- **A build that cannot read media says so instead of ignoring it.** Attaching
  a photo to a binary compiled without multimodal support used to drop the
  image on the way in and pass the question through as plain text, so the model
  answered that it could not see any image — which reads as the model's
  limitation rather than the binary's. It is now an explicit error naming what
  is missing.
- **The startup banner no longer reports less for some models than others.**
  The KV cache size and the "this model was trained for N tokens" hint were
  produced only by the batching loader, so for multimodal models and for
  `--batch-size 0` both lines were simply absent, with nothing saying why.

## 0.6.45 — 2026-07-28

### Fixed
- **Gemma replies no longer end with a stray `</start_of_turn>`.** The model
  sometimes closes a turn by writing that tag as ordinary text instead of
  emitting the end-of-generation token, and only the plain `<end_of_turn>`
  spelling was being watched for, so the closing form was passed through to
  you. Seen at the end of an audio transcription; it affects text replies the
  same way. Both closing spellings now end the turn.
- **The reported KV cache memory was half the real figure on Qwen3 models.**
  The startup banner works out how much memory the context window costs, and it
  derived a value the model can declare for itself. On Qwen3 the two differ by a
  factor of two, so the banner promised 112 MB where 224 MB was allocated. It
  now reads what the model declares. The cache itself was always the right size;
  only the number shown to you was wrong, and it was wrong in the direction that
  invites choosing a context window that does not fit.
- **The banner says when the context window is far below what the model can
  hold.** The default is 4096 tokens, models are commonly trained for ten times
  that, and nothing connected a plugin running out of room to the flag that
  fixes it. When the window is below half the model's, the banner now says so
  and names `--ctx-size`.
- **Starting the browser no longer prints a wall of errors.** On a machine with
  no graphical browser, the desktop handler reports every fallback it tried,
  which landed seven `command not found` lines immediately after the banner said
  the engine was ready. A failure to open now costs one line, and the chat URL
  is printed either way.

## 0.6.44 — 2026-07-28

### Fixed
- **Building from source no longer fails on a missing header.** llama.cpp is a
  git submodule and the README said to clone without `--recursive`, so the build
  died minutes in on `llama.h file not found`, which reads like a broken
  compiler rather than an incomplete checkout. The build now stops immediately
  and prints the command that fixes it. Note that the `Source code (zip/tar.gz)`
  archives on the releases page can never build: GitHub generates them without
  submodule contents, so clone the repository instead.
- **`eullm -V` reports the right version again.** The 0.6.43 binaries answer
  `0.6.42`, because the version bump landed after that release was tagged. Only
  the reported string was wrong: those binaries do contain everything listed
  under 0.6.43.

## 0.6.43 — 2026-07-28

### Fixed
- **The browser chat works again after choosing a model from the picker.** Start
  `eullm` with no arguments, pick a model, and every message came back with
  "No model loaded" while that model was loaded and answering. The model list
  the UI reads marks the loaded model by leaving its checksum blank, and for a
  model from the catalog that blank was immediately overwritten with the
  catalog's real checksum, so the UI lost the only thing telling it what was
  loaded. Starting from a file path (`eullm run ./model.gguf`) was never
  affected, which is why this survived so long.
- **A model already on your disk can be picked in the chat UI.** With
  `eullm serve` the picker offered nothing selectable, because every catalog
  entry was greyed out as "not yet downloaded" whether you had it or not. The
  list now separates what is on this machine from what would be a download, and
  the first one is selected for you when nothing is loaded. The server was
  always able to switch to it on the first message.
- **Voice notes and other audio formats are accepted.** A WhatsApp recording is
  Ogg/Opus, which the engine cannot decode, so it arrived as unreadable bytes.
  Audio outside wav, mp3 and flac is now converted in the browser before being
  sent, the same as images outside jpg/png/bmp/gif already were. If your browser
  cannot decode the file either, the message now says so and suggests a command.
- **A download that cannot create its folder says why, before downloading.**
  `eullm pull` reported `File exists (os error 17)` and then suggested the model
  might not be published yet. Both halves were wrong: the problem was a local
  path, and the model was fine. The check now runs first and names the path and
  what is sitting on it.

## 0.6.42 — 2026-07-27

### Added
- **Images work without a GPU.** Multimodal input used to be compiled only into
  the three CUDA builds, so sending an image to any other binary failed no
  matter how much memory the machine had. Every published binary now reads
  images: Linux x64 and arm64, both macOS builds, Windows, and the CIX P1
  board. Expect it to be slow on CPU — the image encoder is the expensive part,
  and a large photo can take tens of seconds before the first word — but on a
  machine with shared memory it is the difference between slow and impossible.
  The binaries are about 1 MB larger; nothing changes if you never send an
  image.

### Fixed
- **`eullm list` no longer fails completely because of one damaged model.** A
  `manifest.json` truncated by an interrupted download or a full disk made the
  command answer with a parser error and nothing else, hiding every healthy
  model. The damaged one is now skipped with a warning that names the directory,
  and manifests are written atomically so an interrupted write cannot produce
  that state in the first place.
- **`list` and the server now say which model directory they are using.** When
  `EULLM_MODELS_DIR` is set in one shell and not in another, `list` would show a
  model as installed while the API answered `404` for the same name, and both
  were right. Each now prints the directory it reads, and where that setting
  came from.
- **A model whose file is missing is no longer reported as ready.** `list` was
  repeating the status recorded at download time, so a model whose weights were
  deleted, or never fully arrived, stayed `ready` forever. It now checks the
  disk and reports `ready (file missing)`.
- **The model chooser finds your local models again.** The screen shown by a
  plain `eullm` looked them up by their display title rather than their name, so
  most models on disk were missing from the `LOCAL` section, and it ignored
  `EULLM_MODELS_DIR` when scanning for loose `.gguf` files. The `[local]` tag
  next to a catalog entry now means the weights are actually present, not just
  that a download was started.

## 0.6.41 — 2026-07-27

### Fixed
- **Image replies no longer start with `<|channel>thought`.** Gemma emits a
  channel preamble before its answer, and on image requests it was being shown
  to you verbatim instead of being stripped. Reasoning blocks that actually
  contain text still come through, so a UI can render them as a reasoning
  section.
- **An unsupported image format now says so.** Sending a `.webp` failed with
  `Media #0 failed to decode: NullResult`, which looked the same as a corrupt
  file. The error now names what the multimodal backend reads: jpg, png, bmp,
  gif for images, and wav, mp3, flac for audio.

## 0.6.40 — 2026-07-26

### Fixed
- **Stop sequences are now honoured in every mode.** Outside the continuous-batching
  scheduler, a stop marker was only detected when it happened to fall at the very end
  of a token, so generation could run past the end of a turn, and a marker split
  across two tokens leaked its first half to the client. Affected `--batch-size 0`
  and multimodal requests. It could also crash the request outright when the marker
  landed inside a multi-byte character.
- **`"think": false` no longer leaves stray `<think>` tags in the reply.** The tags
  are still passed through untouched when you ask for thinking, so a UI can render
  them as a reasoning section.
- **Asking for a model that does not exist returns `404` instead of `500`.** A `5xx`
  reads as "temporary" to any client with automatic retry, so a typo in a model name
  could turn into a retry loop that never succeeded. A genuine load failure (out of
  VRAM, corrupt file) still returns `500`, because that one is worth retrying.
- **Harmony scaffolding (`<|channel|>…`) is stripped on multimodal requests too.**
  It was only being removed on text requests.
- **A grammar that fails to compile is now logged on multimodal requests.** Asking
  for `format: "json"` with a broken grammar silently returned free-form text.

## 0.6.39 — 2026-07-26

### Fixed
- **Intel Macs work.** `eullm-macos-x64` was loading the whole model onto the
  machine's GPU through Metal while reporting that it was running on CPU. On the
  Intel and AMD GPUs those Macs carry, that produces wrong numbers: garbage output,
  hangs, and in one case a kernel panic. The binary now genuinely has no Metal
  backend. Validated on a 2018 Mac mini and a 2018 MacBook Pro. **If you use an
  Intel Mac, this is the version to be on.**
- **`"think": false` actually suppresses thinking.** It never did: the model kept
  reasoning, you paid for those tokens, and the reasoning appeared in the answer.
  The prompt we generate was one character away from what the model expects.
- **The startup banner tells the truth about GPU offload.** A CPU-only build
  reported `GPU layers: all` next to `GPU backend: none`.

## 0.6.38 — 2026-07-26

No functional change. Build-environment only: the macOS Intel binary is now
compiled on Intel hardware rather than cross-compiled.

## 0.6.37 — 2026-07-26

### Fixed
- **A numerically broken response fails instead of returning nonsense.** When the
  model's output becomes invalid (NaN/Inf), the request now returns an explicit
  error rather than a long string of repeated characters reported as a successful
  answer. This detects the failure, it does not repair it.

## 0.6.36 — 2026-07-26

### Added
- **API keys with per-key rate limits** (`EULLM_API_KEYS`). Needed if the engine is
  reachable beyond localhost, including behind Docker's published ports, where every
  client looks like the bridge gateway to the IP allowlist.
- **Browser origin policy** (`EULLM_ALLOWED_ORIGINS`), defaulting to loopback only.
- **Web-tool hardening**: redirects are re-validated at every hop, responses are size
  capped, and private or link-local addresses are refused unless you opt in.

### Fixed
- **`eullm serve` and `eullm run` start with the same KV cache defaults.** `serve`
  used `q8_0`/`q4_0` while `run` used `f16`/`f16`, so the same model gave different
  output quality depending on which command started it. Both now use `f16`. Expect
  more VRAM for the KV cache on `serve` than before, and better output; the old
  behaviour is `--cache-type-k q8_0 --cache-type-v q4_0`.
- **`done_reason` distinguishes a finished answer from a truncated one.** A reply cut
  off by the token limit was reported as `"stop"`, the same as a complete one.
- **`--daemon` reports a startup failure instead of claiming success.** It printed a
  PID and exited 0 even when the engine died immediately, for example on a port
  already in use.
- **Thread count defaults to physical cores.** On machines with SMT this was counting
  logical CPUs and oversubscribing, which on one 6-core Intel Mac meant 0.8 tok/s.
- **The audit trail no longer interleaves records under concurrent load.**

## 0.6.35 — 2026-07-25

### Fixed
- Close the remaining small hardening items, and bump to 0.6.35
- Never emit another sequence's tokens, never drop a slow client's
- Size the KV cache from attention.key_length, read the allowlist from the environment, and validate externally-supplied filenames
- Close the six blocking items from the fix/hardening backlog

## 0.6.34 — 2026-07-24

### Added
- Gate NaN/Inf logit check behind --rust-debug, off by default

### Fixed
- Stop scheduler panic in warn_if_logits_corrupt at idx=-1

## 0.6.33 — 2026-07-24

### Added
- Add CPU-feature startup line and NaN/Inf logit checks

## 0.6.32 — 2026-07-23

### Fixed
- Enable AVX2 baseline for x86_64 CPU-only release binaries

## 0.6.31 — 2026-07-22

### Added
- Add F0 evaluation harness (eullm_forge.eval)

### Fixed
- Commit eval seed set that .gitignore silently dropped
- Actually build eullm-macos-x64 CPU-only

## 0.6.30 — 2026-07-22

### Fixed
- Apply Gemma 4 KV cache correction on every model swap
- Expose run's model-loading flags on serve

## 0.6.29 — 2026-07-19

### Added
- Add ip_allowlist module and .env.example
- IP allowlist for API and chat UI, bump to v0.6.29

## 0.6.28 — 2026-07-19

### Added
- Verify SHA-256 of downloaded model weights

### Fixed
- Catch missing ML deps gracefully in the forge command
- Validate model slug before resolving download path
- Validate manifest digests, wire up serve batch-size, sanitize log fields

### Performance
- Set n_ubatch explicitly instead of relying on llama.cpp's default

## 0.6.27 — 2026-07-19

### Fixed
- Stop diverging from Ollama's max_tokens and seed defaults

## 0.6.26 — 2026-07-17

### Fixed
- Preserve think-suppression text when storing /no_think history
- Stop retokenizing conversation history every turn

## 0.6.24 — 2026-07-17

### Added
- Bounded checkpoint restore for hybrid-model KV reuse

## 0.6.23 — 2026-07-17

### Added
- Expose --rs-seq to let KV-cache reuse work on hybrid models

## 0.6.22 — 2026-07-17

### Added
- CIX P1 (Armv9.2-A) CPU build profile for POSCAR WP4

### Fixed
- Correct the default tracing filter target to eullm

## 0.6.20 — 2026-07-14

### Fixed
- Stop misreading a full event channel as a disconnected client

## 0.6.19 — 2026-07-13

### Fixed
- Treat a rejected KV-cache rollback as a reuse failure

## 0.6.18 — 2026-07-13

### Fixed
- Honor /no_think in the CLI REPL via template suppression
- Satisfy clippy::collapsible_if in the reuse fallback retry

## 0.6.16 — 2026-07-12

### Fixed
- Fall back to full reprefill when a reused prefill fails

## 0.6.15 — 2026-07-12

### Added
- KV-cache prefix reuse for --cli and /api/generate

## 0.6.13 — 2026-07-10

### Fixed
- Use last_mut() for buft/kv override slots, not index 0

## 0.6.12 — 2026-07-10

### Added
- Add --n-cpu-moe N for per-layer MoE CPU offload

## 0.6.11 — 2026-07-10

### Added
- Add --cpu-moe for MoE models on small GPUs

## 0.6.9 — 2026-07-07

### Fixed
- Drop NCCL so Linux CUDA binaries need only the driver
- Make near-dedup test robust to MinHash estimator noise

## 0.6.7 — 2026-07-02

### Fixed
- Don't require the model store to run a direct GGUF path

## 0.6.6 — 2026-06-25

### Added
- Parallel, resumable model downloads

## 0.6.5 — 2026-06-24

### Added
- Make --fit KV-cache aware

## 0.6.4-rc.2 — 2026-06-24

### Fixed
- Enable --fit by default in the interactive picker

## 0.6.4-rc.1 — 2026-06-24

### Added
- Add --fit to auto-size GPU layers to free VRAM
- Support HuggingFace repo shorthand in run and pull

### Fixed
- Deref gguf filename refs in HuggingFace quant selection
- Clearer model-store init error — name the path, hint broken symlink/unmounted volume
- Allow --gpu-layers -1 (clap hyphen value)

## 0.6.3-rc.2 — 2026-06-23

### Fixed
- Pass placeholder arg to MtmdBitmap::from_buffer

## 0.6.3-rc.1 — 2026-06-23

### Fixed
- Build macOS release binaries with Metal
- Status box shows canonical API endpoint (11434), not UI origin

## 0.6.2 — 2026-06-09

### Fixed
- Show audio attachments cleanly in the web chat preview

## 0.6.1-beta.4 — 2026-06-09

### Fixed
- Add BOS token to image prompt (the real vision bug)

## 0.6.1-beta.3 — 2026-06-09

### Fixed
- Size n_ubatch to image tokens (non-causal vision attention)

## 0.6.1-beta.2 — 2026-06-08

### Added
- Expose image_min/max_tokens to raise vision resolution

### Fixed
- Drop per-request MtmdContext experiment

## 0.6.1-beta.1 — 2026-06-08

### Added
- Accept audio files in the web chat (multimodal)

### Fixed
- WebP→PNG in UI, surface decode errors, fresh MtmdContext per request

## 0.6.0 — 2026-06-07

### Fixed
- Raise request body limit to 64 MB for multimodal payloads

## 0.6.0-beta.8 — 2026-06-06

### Added
- Attach-image button + multimodal turn dispatch
- Route /api/chat images through mtmd (MVP)

## 0.6.0-beta.7 — 2026-06-06

### Added
- Vendor llama-cpp-rs for Gemma 4 12B Unified, bump to 0.6.0-beta.7

### Fixed
- Keep clippy gate off vendored crates; fix CUDA submodule checkout

## 0.5.20 — 2026-06-06

### Added
- Mark gemma-4-e4b as multimodal (mmproj available)

### Fixed
- Pull recovers a missing mmproj for an already-downloaded model

## 0.6.0-beta.6 — 2026-06-06

### Fixed
- Surface Gemma 4 channel-thought blocks as a Reasoning section
- Keep numbered lists alive across blank lines and display math; tighten vertical spacing

## 0.6.0-beta.5 — 2026-06-06

### Fixed
- Render orphan \frac / \sqrt and nudge math delimiting in system prompt

## 0.6.0-beta.4 — 2026-06-06

### Added
- Mark catalog entries already pulled with a [local] tag

### Fixed
- Expose the catalog id (not the human name) in /api/tags and /v1/models

## 0.6.0-beta.3 — 2026-06-06

### Added
- Enable multimodal (mtmd) in the Windows CUDA release binary

### Fixed
- Use the catalog id as the one addressable model name
- Handle LaTeX spacing commands in math renderer

## 0.6.0-beta.2 — 2026-06-05

### Added
- Markdown-lite + math-lite rendering in chat UI
- Unify Linux CUDA build — multimodal feature always on, drop the parallel job

### Fixed
- Collapse nested if into let-chain to satisfy clippy 1.96
- Elide harmony channel blocks as whole units, not just delimiters

## 0.6.0-beta.1 — 2026-06-05

### Added
- Pre-release-only multimodal CUDA build (eullm-linux-x64-cuda-12.8-multimodal)
- Multimodal MVP via mtmd — Gemma 4 12B vision (--image, beta)

## 0.5.18 — 2026-06-05

### Added
- Release workflow honours -beta/-rc/-alpha tag suffix as pre-release
- Suppress harmony-style format artifacts in stream

### Fixed
- Stop hijacking scroll during streaming, add jump-to-latest pill
- Tell models the web fetch is their own capability

## 0.5.17 — 2026-06-04

### Added
- Add Gemma 4 12B (Apache-2.0), flagged text-only
- Add Gemma 4 E4B (Apache-2.0) to curated catalog

## 0.5.16 — 2026-06-04

### Added
- Pull and run any GGUF by URL — catalog becomes an index, not a fence
- Clean failure of pull + new `eullm rm` to delete installed models

### Fixed
- Link NCCL on Linux CUDA build (v0.5.16)
- Hold back partial stop sequences in streaming output
- Refresh to June 2026 — 4 broken entries fixed, lineup updated to current Apache 2.0 / MIT GGUFs
- Don't start the terminal REPL when the browser chat is taking over

## 0.5.14 — 2026-06-03

### Added
- Windows CUDA release uses Ninja + sccache S3 (0.5.14)

### Fixed
- Try-windows-ninja — replace nonexistent ilammar/msvc-dev-cmd with vcvars64.bat

## 0.5.13 — 2026-06-03

### Added
- Try-windows-ninja experiment — isolated test of Ninja generator + sccache on Windows CUDA
- B1 — isolated workflow to build llama.cpp as a Windows CUDA DLL

### Fixed
- Release workflow back to S3/MinIO — GitHub cache is ref-scoped

## 0.5.12 — 2026-06-03

### Fixed
- Reasoning default, web multi-turn, sticky /no_think, bigger logo, auto-open browser

## 0.5.10 — 2026-06-03

### Fixed
- Don't spawn a nested tokio runtime when pulling a model
- Drop TurboQuant + installer from release notes & file list

## 0.5.8 — 2026-06-02

### Added
- Remove TurboQuant from production build path (R&D archived)

### Fixed
- Box CatalogEntry in Picked enum to satisfy clippy::large_enum_variant

## 0.5.7 — 2026-06-02

### Added
- Interactive model picker + curated catalog from GitHub raw

## 0.5.3 — 2026-05-31

### Fixed
- {userprofile} -> {userdocs} + pre-flight CI to catch Inno bugs in <2 min

## 0.5.2 — 2026-05-31

### Added
- 'eullm -V' includes build variant suffix
- Windows one-click installers for CPU / CUDA / TurboQuant
- Embedded chat UI on separate port (dual-listener)

### Fixed
- Make 'eullm run' default to single-slot context, warn on tight per-seq

## 0.5.1 — 2026-05-30

### Added
- Windows x64 build targets (CPU, CUDA, CUDA+TurboQuant)
- Add Zenodo DOI badge and citation section

### Fixed
- Cross-platform ggml_type cast in TurboQuant KvCacheType

## 0.4.4 — 2026-05-27

### Added
- Add auto GPU layer fitting to Phase 1 roadmap
- Phase 2 distillation + Phase 3 GGUF quantize scaffolding
- Training scaffolding (smoke + production configs)
- Prepare_legislation accepts single AKN XML files
- Wire Normattiva codici into the pretraining pipeline
- Final-stage formatter — dedup'd chunks → train/val JSONL
- Exact + near dedup for the chunked corpus
- CLI wrapper for italgiure fetcher
- Char-based chunker for anonymised italgiure corpus
- Role-aware person tokens in NER pass
- Add GDPR anonymiser for legal corpora
- Add italgiure corpus validation script
- Add verify flag for TLS cert fallback in italgiure fetcher
- Fetch Cassazione sentences from italgiure SentenzeWeb

### Fixed
- Phase 2 defaults to LoRA student to fit a 94-96 GB single GPU
- Drop fragile 8-bit optim, add pre-flight env check
- Drop 'formatting: pretrain' from dataset_info — removed in LF 0.9.5
- Keep dataset_dir + resume inside the YAML for LF 0.9.5
- Install_training_deps — drop bogus extras, add bitsandbytes explicitly
- Align TurboQuant intro paragraph with real benchmarks
- Round-5 — Avverso FP, role-aware all-caps, unified counters
- Round-4 NER FPs — P.Q.M., ORG prefixes, acronym spans
- Company C.F., address locutions, acronym spans, extra whitelist
- Drop institutional NER spans, suppress company FPs, extend whitelist
- NER junk-span guard and word boundaries in replacement
- Address OCR variants, extended whitelist, spacy auto-install
- Rename ambiguous 'l' to 'line' in cassazione parser
- Italgiure SentenzeWeb covers 2021+ only, not 2011+
- Don't mark italgiure slice complete on empty response
- Ricostruisci parser Cassazione dal DOM reale
- Pulisci rumore UI dal parser sentenze Cassazione
- Paginazione cortedicassazione.it via frame3_item, no Playwright
- Usa homepage come entry point per Cassazione, headers WAF-bypass
- Correggi URL e selettori cortedicassazione.it
- Incremental JSON save after each test to prevent data loss
- Add --timeout flag to turboquant_math_accuracy collect

## 0.4.3 — 2026-04-12

### Fixed
- Correct TurboQuant VRAM estimate in startup display
- Defer void_logs() and improve OOM error messages

## 0.4.2 — 2026-04-12

### Added
- Aggiungi alias bare tbqp3/tbq3/tbqp4/tbq4 per config raccomandata
- Upgrade TurboQuant to v1.5.3, add KV cache accuracy tests
- Sostituisci italgiure (paywall) con sorgenti gratuite
- Aggiungi sentenze Cassazione da italgiure.giustizia.it
- Add dati.normattiva.it OpenData AKN ZIP support
- Add Playwright support for EUR-Lex (bypasses AWS WAF)
- Add dataset preparation module for domain corpora

### Fixed
- Stub NCCL symbols for TurboQuant v1.5.3 single-GPU CI build
- Use sm_89 for TurboQuant CUDA build to avoid Blackwell kernel failures
- Aggiorna GGML type ID e tipi TurboQuant per v1.5.3
- Correggi timeout CC e aggiungi diagnostica URL sentenze
- Correggi URL italgiure, aggiungi fallback cortedicassazione.it
- Correggi condizione fallback — if not records bloccava doc_collection
- Parser documentCollection per regio decreto (codice civile/penale)
- Aggiungi parser NIR <articolo> per regio decreto anni 1930-40
- Add structure diagnostic + eId fallback for missing article elements
- Fall back to itertext() for old regio-decreto AKN structure
- Auto-detect AKN law identity from XML metadata, fix namespace
- Correct ZIP source hints and fix attoCompleto session degradation
- Replace AJAX per-article scraping with single attoCompleto bulk download
- Add rate-limit delay and article cap to normattiva.it AJAX scraper
- Rewrite normattiva.it scraper to use article AJAX endpoint
- Shared normattiva session, EUR-Lex content validation, Referer header
- Rewrite EUR-Lex parser and improve normattiva.it session handling
- Resolve ruff lint errors in legal_it dataset module
- Use requests.Session() for normattiva.it JSESSIONID cookie handling

## 0.4.1 — 2026-04-08

### Added
- Add transparent web browsing with --web flag (v0.4.0)

### Fixed
- Portable sccache install — no --wildcards, version 0.8.0, fail-fast off
- Use disk-backed sccache to avoid GHA cache API crashes
- Panic in extract_urls on multibyte UTF-8 chars
- Web content injected only in prompt, not in persistent REPL history
- Use per-slot context budget for web content injection
- Remove useless format! in web injection (clippy)
- Inject web content in REPL (interactive_chat bypassed API routes)
- Enable Qwen3 thinking mode by default in math accuracy benchmark

## 0.3.13 — 2026-04-06

### Added
- Add /temp, /maxtokens, /system commands to interactive REPL
- Multi-model chat template support (ChatML, Gemma, Llama2)
- Add --note flag to math accuracy benchmark for cache config tracking

### Fixed
- Force f16/f16 for all Gemma 4 KV cache configs until AmesianX v1.5.1
- Auto-correct incompatible KV cache for Gemma 4 instead of blocking
- Stop sequence erase and Gemma 4 q8_0 KV cache warning
- Suppress ggml logs in scheduler and warn on asymmetric TQ KV cache
- Strip stop sequence tokens from REPL display and conversation history
- Suppress llama.cpp internal log messages (CUDA graph warmup noise)

## 0.3.5 — 2026-04-03

### Added
- Upgrade llama-cpp-2 to 0.1.141 and switch TQ backend to AmesianX v1.4.1
- Add context-size breakdown and extended filler for bug-window testing
- Add throughput metrics to turboquant_math_accuracy bench

### Fixed
- Add head_dim-specific TurboQuant types (_1 for head_dim=128)
- Patch unused mut warning in llama-cpp-sys-2 build.rs during vendor setup
- Read llama-cpp-sys-2 version dynamically in setup-turboquant.sh
- Increase default num_predict from 512 to 2048 in math accuracy bench

## 0.3.3 — 2026-04-01

### Added
- Add --no-think flag for non-Qwen3 math models (Qwen2.5-Math, DeepSeek-Math)
- Add math accuracy benchmark to isolate computation vs KV recall errors
- KV cache stress test — precision recall across context distance
- TurboQuant quality report — 100 tests, test-by-test analysis
- Expand quality benchmark to 100 tests (20 per category)
- Add TurboQuant quality benchmark (matrix, math, logic, factual)

### Fixed
- Remove incorrect FWHT rotation fix from setup-turboquant.sh
- Use POSIX [[:space:]] instead of \s in sed pattern
- Collapse remaining collapsible_if for Clippy edition 2024 compliance
- Collapse nested if blocks for Clippy edition 2024 compliance
- Use portable sed temp-file pattern in setup-turboquant.sh
- Bump engine to 0.3.3, patch Bug#7 FWHT rotation mismatch in setup-turboquant.sh
- Add LaTeX matrix parser and --num-predict flag for math-specialized models
- Correct TurboQuant cache type names tq4_0/tq3_0 in docs (not q4_0)
- Default model name to qwen3-14b to match engine convention
- Skip delayed tests when --filler 0 (direct-only mode)
- Rewrite math accuracy prompts to match codebase style (inline concise format)
- Handle --filler 0 (direct-only mode) without ValueError
- Escape pipe characters in math test row (broke markdown table)
- Disable thinking mode in quality benchmark (think: false)
- Strip <think> blocks and check last line in quality benchmark

## 0.3.2 — 2026-03-30

### Added
- Full Ollama-compatible sampling parameters
- GPU scaling + cost savings charts, update README with TurboQuant showcase
- TurboQuant benchmark charts and results
- Auto-probe max ctx_size for non-TurboQuant cache types
- TurboQuant benchmark script and orchestrator
- Show KV cache memory estimate in startup banner
- Show TurboQuant active status in startup banner
- Display TurboQuant KV cache type names in startup banner
- Wire spiritbuun CUDA fork as TurboQuant backend
- TurboQuant feature naming, startup logging, strict mode
- TurboQuant backend integration scaffold
- TurboQuant KV cache compression scaffold (experimental, feature-gated)
- Support raw:true for pre-tokenized ChatML prompts
- Dynamic ctx_size on model swap (like batch_size)
- Dynamic batch_size on model swap
- Ollama name mapping and proper VRAM unload on model swap
- KV cache quantization (--cache-type-k, --cache-type-v)
- Dynamic model swap — load different models at runtime via API
- GGUF metadata patcher for Ollama compatibility
- Fix /api/tags and add format:"json" constrained decoding
- Add `eullm import-ollama` command for testing parity
- Add logging for num_predict cap and request params
- Add stress test with parallelism verification
- Support Ollama num_ctx/num_predict semantics
- Enable flash attention and n_batch for faster single-request inference
- Normalize bench.sh for fair comparison (long prompt + 16 concurrent)
- Support think:false parameter to disable Qwen3 thinking mode
- Add multi-sequence batching benchmark script
- Add interactive chat REPL to `eullm run`
- Upgrade CUDA build to 13.2 and add Blackwell architectures
- Add CUDA 12.8 build to release workflow for NVIDIA GPU support
- Add CI and release workflows for Engine binary distribution
- Add continuous batching scheduler for multi-request inference
- Dockerize all components (Engine, Forge, Hub)
- Add SSE streaming on all generation endpoints
- Implement real registry, persistent audit, Hub downloads + update all docs
- Integrate llama.cpp for real GGUF inference
- Universal notebook and unified forge CLI command
- Implement Forge pipeline and port detection
- Add verticalizzazione pipeline, demo models, and compression profiles
- Implement functional CLI skeleton with mock model management
- Create project directory structure (engine, forge, hub)

### Fixed
- Handle mixed TurboQuant KV cache types with graceful fallback
- Use sp.* fields in all GenerateRequest initializations
- Remove --host flag, engine doesn't support it
- Use 'run' subcommand instead of --model flag
- Detect engine OOM/crash during health check
- Default EULLM_BIN to ./eullm-tq in benchmark script
- Update start() return type to (SchedulerHandle, ModelReadyInfo)
- Add type comments for model dimension method return types
- Patch chat.h with awk brace-depth tracking instead of wrapper sed
- Simplify wrapper compat patch — no conditions, hard fail
- Comment out thinking_forced_open in wrapper instead of patching header
- Add compat patch for thinking_forced_open in fork
- Patch workspace root Cargo.toml, not engine member
- Setup-turboquant.sh now activates [patch.crates-io] automatically
- Clippy errors in codebook precision and unused variable
- Run cargo fetch before setup-turboquant.sh
- Disable GBNF grammar in raw mode to prevent GGML_ASSERT crash
- Serialize model swaps to prevent concurrent swap race condition
- Model name matching for swap and /models/ directory lookup
- Use AtomicBool shutdown flag instead of channel disconnect
- Properly shutdown old scheduler thread before model swap
- Resolve_model accepts any file path, directories, and paths without .gguf extension
- KV cache fallback checks quantized type instead of error message
- Auto-fallback to F16 KV cache when GPU rejects quantized V cache
- Use AUTO flash attention policy to prevent GPU→CPU fallback
- Revert KV cache defaults to F16 — quantized types cause GPU fallback
- Add GPU support check to scheduler startup
- Explicitly offload KV cache to GPU and cap CPU threads
- Use ctx-size as total KV cache budget instead of multiplying by batch slots
- Clippy doc_overindented_list_items in import-ollama docstring
- Prevent CI hangs from GPU-dependent pipeline steps and apt-get prompts
- Add DEBIAN_FRONTEND=noninteractive to prevent apt-get hanging in CI
- Use Q4_K_M quantization for fair Ollama comparison
- Ollama API compatibility — NDJSON streaming + missing response fields
- Daemon segfault (re-exec instead of fork) + Ollama options parsing
- Chunk prefill to avoid SIGABRT on long prompts + add daemon mode
- Add SIGABRT handler and crash diagnostics for llama.cpp assertions
- Remove Q8_0 KV cache — caused 10% performance regression
- Use output index (-1) instead of batch index for sampler
- Add Content-Type header to bench.sh curl requests
- Make bench.sh compatible with both Ollama and EULLM APIs
- Use /api/chat with think=false to disable Qwen thinking mode
- Improve bench.sh reliability and cap token output
- Recycle seq_ids in scheduler to prevent KV cache overflow
- Use strip_suffix to satisfy clippy manual_strip lint
- Sample first token after prefill to unblock decode loop
- Cancel redundant CI runs on merge
- Scheduler start() now blocks until model is fully loaded
- Limit CUDA build to sm_120 (Blackwell only) for faster iteration
- Limit CUDA architectures to reduce binary size (~940MB → ~200MB)
- Add CUDA env vars and libclang for llama-cpp-sys CUDA build
- Use macos-15 (Tahoe) runners for macOS builds
- Use macos-14 runner for x86_64 macOS build (macos-13 deprecated)
- Correct binary path in release workflow for workspace layout
- Resolve clippy and ruff lint errors for CI
- Rebrand engine to just "eullm"
- Remove all Ollama references from engine source code

### Performance
- Reduce CPU overhead between GPU decode steps
- Use Q8_0 KV cache instead of F16 for lower memory bandwidth
- Reuse LlamaBatch instead of allocating per token

## 0.3.1 — 2026-03-30

### Added
- Full Ollama-compatible sampling parameters
- GPU scaling + cost savings charts, update README with TurboQuant showcase
- TurboQuant benchmark charts and results
- Auto-probe max ctx_size for non-TurboQuant cache types
- TurboQuant benchmark script and orchestrator

### Fixed
- Use sp.* fields in all GenerateRequest initializations
- Remove --host flag, engine doesn't support it
- Use 'run' subcommand instead of --model flag
- Detect engine OOM/crash during health check
- Default EULLM_BIN to ./eullm-tq in benchmark script

## 0.2.98 — 2026-03-29

### Added
- Show KV cache memory estimate in startup banner
- Show TurboQuant active status in startup banner
- Display TurboQuant KV cache type names in startup banner

### Fixed
- Update start() return type to (SchedulerHandle, ModelReadyInfo)
- Add type comments for model dimension method return types

## 0.2.97 — 2026-03-29

### Added
- Wire spiritbuun CUDA fork as TurboQuant backend
- TurboQuant feature naming, startup logging, strict mode
- TurboQuant backend integration scaffold
- TurboQuant KV cache compression scaffold (experimental, feature-gated)

### Fixed
- Patch chat.h with awk brace-depth tracking instead of wrapper sed
- Simplify wrapper compat patch — no conditions, hard fail
- Comment out thinking_forced_open in wrapper instead of patching header
- Add compat patch for thinking_forced_open in fork
- Patch workspace root Cargo.toml, not engine member
- Setup-turboquant.sh now activates [patch.crates-io] automatically
- Clippy errors in codebook precision and unused variable
- Run cargo fetch before setup-turboquant.sh
- Disable GBNF grammar in raw mode to prevent GGML_ASSERT crash

## 0.2.96 — 2026-03-27

### Added
- Support raw:true for pre-tokenized ChatML prompts
- Dynamic ctx_size on model swap (like batch_size)
- Dynamic batch_size on model swap
- Ollama name mapping and proper VRAM unload on model swap

### Fixed
- Serialize model swaps to prevent concurrent swap race condition
- Model name matching for swap and /models/ directory lookup
- Use AtomicBool shutdown flag instead of channel disconnect
- Properly shutdown old scheduler thread before model swap
- Resolve_model accepts any file path, directories, and paths without .gguf extension
- KV cache fallback checks quantized type instead of error message
- Auto-fallback to F16 KV cache when GPU rejects quantized V cache
- Use AUTO flash attention policy to prevent GPU→CPU fallback
- Revert KV cache defaults to F16 — quantized types cause GPU fallback
- Add GPU support check to scheduler startup
- Explicitly offload KV cache to GPU and cap CPU threads
- Use ctx-size as total KV cache budget instead of multiplying by batch slots

## 0.2.95 — 2026-03-26

### Added
- KV cache quantization (--cache-type-k, --cache-type-v)
- Dynamic model swap — load different models at runtime via API

## 0.2.92 — 2026-03-26

### Added
- GGUF metadata patcher for Ollama compatibility

## 0.2.9 — 2026-03-25

### Added
- Fix /api/tags and add format:"json" constrained decoding
- Add `eullm import-ollama` command for testing parity

### Fixed
- Clippy doc_overindented_list_items in import-ollama docstring

## 0.2.8 — 2026-03-24

### Added
- Add logging for num_predict cap and request params
- Add stress test with parallelism verification
- Support Ollama num_ctx/num_predict semantics
- Enable flash attention and n_batch for faster single-request inference
- Normalize bench.sh for fair comparison (long prompt + 16 concurrent)
- Support think:false parameter to disable Qwen3 thinking mode
- Add multi-sequence batching benchmark script

### Fixed
- Prevent CI hangs from GPU-dependent pipeline steps and apt-get prompts
- Add DEBIAN_FRONTEND=noninteractive to prevent apt-get hanging in CI
- Use Q4_K_M quantization for fair Ollama comparison
- Ollama API compatibility — NDJSON streaming + missing response fields
- Daemon segfault (re-exec instead of fork) + Ollama options parsing
- Chunk prefill to avoid SIGABRT on long prompts + add daemon mode
- Add SIGABRT handler and crash diagnostics for llama.cpp assertions
- Remove Q8_0 KV cache — caused 10% performance regression
- Use output index (-1) instead of batch index for sampler
- Add Content-Type header to bench.sh curl requests
- Make bench.sh compatible with both Ollama and EULLM APIs
- Use /api/chat with think=false to disable Qwen thinking mode
- Improve bench.sh reliability and cap token output

### Performance
- Reduce CPU overhead between GPU decode steps
- Use Q8_0 KV cache instead of F16 for lower memory bandwidth
- Reuse LlamaBatch instead of allocating per token

## 0.2.5 — 2026-03-23

### Added
- Add interactive chat REPL to `eullm run`
- Upgrade CUDA build to 13.2 and add Blackwell architectures
- Add CUDA 12.8 build to release workflow for NVIDIA GPU support
- Add CI and release workflows for Engine binary distribution
- Add continuous batching scheduler for multi-request inference
- Dockerize all components (Engine, Forge, Hub)
- Add SSE streaming on all generation endpoints
- Implement real registry, persistent audit, Hub downloads + update all docs
- Integrate llama.cpp for real GGUF inference
- Universal notebook and unified forge CLI command
- Implement Forge pipeline and port detection
- Add verticalizzazione pipeline, demo models, and compression profiles
- Implement functional CLI skeleton with mock model management
- Create project directory structure (engine, forge, hub)

### Fixed
- Recycle seq_ids in scheduler to prevent KV cache overflow
- Use strip_suffix to satisfy clippy manual_strip lint
- Sample first token after prefill to unblock decode loop
- Cancel redundant CI runs on merge
- Scheduler start() now blocks until model is fully loaded
- Limit CUDA build to sm_120 (Blackwell only) for faster iteration
- Limit CUDA architectures to reduce binary size (~940MB → ~200MB)
- Add CUDA env vars and libclang for llama-cpp-sys CUDA build
- Use macos-15 (Tahoe) runners for macOS builds
- Use macos-14 runner for x86_64 macOS build (macos-13 deprecated)
- Correct binary path in release workflow for workspace layout
- Resolve clippy and ruff lint errors for CI
- Rebrand engine to just "eullm"
- Remove all Ollama references from engine source code
