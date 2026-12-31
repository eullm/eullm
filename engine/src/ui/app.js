// EuLLM Chat UI — talks to /v1/chat/completions (OpenAI-compatible, SSE).
// Conversation lives in memory; no persistence, no telemetry.

(() => {
  "use strict";

  // ── API key ────────────────────────────────────────────────────────────
  // When the engine is started with EULLM_API_KEYS, every request to /api and
  // /v1 needs a bearer token — including the ones this page makes. A browser
  // cannot be handed a header before its first navigation, so the key arrives
  // once as ?api_key=… , is kept in sessionStorage (cleared when the tab
  // closes, unlike localStorage) and is then sent as a header on every fetch.
  // The query string is stripped from the visible URL immediately so the key
  // does not sit in the address bar, get bookmarked, or leak through Referer.
  //
  // With no keys configured the engine ignores the header entirely, so this
  // costs nothing in the common local case.
  const API_KEY_STORAGE = "eullm.apiKey";
  const apiKey = (() => {
    const fromUrl = new URLSearchParams(location.search).get("api_key");
    if (fromUrl) {
      try { sessionStorage.setItem(API_KEY_STORAGE, fromUrl); } catch {}
      const clean = location.pathname + location.hash;
      // window.history: `history` below is this page's conversation, and
      // naming it here, before that declaration, throws and stops the page.
      window.history.replaceState(null, "", clean);
      return fromUrl;
    }
    try { return sessionStorage.getItem(API_KEY_STORAGE) || ""; } catch { return ""; }
  })();

  /** Merge the auth header into a fetch init, leaving everything else alone. */
  const withAuth = (init = {}) => {
    if (!apiKey) return init;
    return { ...init, headers: { ...(init.headers || {}), "X-Api-Key": apiKey } };
  };

  // The admin key, for a server where only an administrator changes the
  // models (EULLM_ADMIN_KEY). Asked for when the server says it is needed,
  // kept in this page's memory only, never stored.
  let adminKey = "";
  const askAdminKey = (why) => new Promise((resolve) => {
    const dialog = document.getElementById("admin-key-dialog");
    const input = document.getElementById("admin-key-input");
    if (!dialog?.showModal) { resolve(null); return; }
    document.getElementById("admin-key-why").textContent = why;
    input.value = "";
    dialog.returnValue = "";
    dialog.addEventListener("close", () => {
      resolve(dialog.returnValue === "ok" && input.value.trim() ? input.value.trim() : null);
    }, { once: true });
    dialog.showModal();
    input.focus();
  });
  /** fetch for what only an administrator may do: on the server's answer
   * that the admin key is missing or wrong, ask for it and try once more. */
  const adminFetch = async (url, init = {}) => {
    const go = () => fetch(url, withAuth({
      ...init,
      headers: { ...(init.headers || {}), ...(adminKey ? { "X-Admin-Key": adminKey } : {}) },
    }));
    let r = await go();
    if (r.status !== 403) return r;
    const body = await r.clone().json().catch(() => ({}));
    if (body.admin !== "missing" && body.admin !== "wrong") return r;
    const key = await askAdminKey(body.admin === "wrong"
      ? "That key was not right. Only an administrator may change the models on this server."
      : "Only an administrator may change the models on this server.");
    if (!key) return r;
    adminKey = key;
    r = await go();
    if (r.status === 403 || r.status === 429) adminKey = "";
    // This page is the administrator's from now on (pro.js listens).
    else document.dispatchEvent(new CustomEvent("eullm:admin"));
    return r;
  };

  const $ = (id) => document.getElementById(id);
  const els = {
    modelSelect: $("model-select"),
    settingsBtn: $("settings-btn"),
    params: $("params"),
    paramsClose: $("params-close"),
    paramsReset: $("params-reset"),
    settingsSystem: $("settings-system"),
    settingsMaxTokens: $("settings-max-tokens"),
    settingsSeed: $("settings-seed"),
    settingsThink: $("settings-think"),
    settingsMath: $("settings-math"),
    settingsFiles: $("settings-files"),
    messages: $("messages"),
    form: $("chat-form"),
    input: $("input"),
    sendBtn: $("send-btn"),
    stopBtn: $("stop-btn"),
    clearBtn: $("clear-btn"),
    statusGrid: $("status-grid"),
    attachBtn: $("attach-btn"),
    imageInput: $("image-input"),
    attachmentBar: $("attachment-bar"),
    attachmentThumb: $("attachment-thumb"),
    attachmentAudio: $("attachment-audio"),
    attachmentName: $("attachment-name"),
    attachmentRemove: $("attachment-remove"),
    docChips: $("doc-chips"),
    composerHint: $("composer-hint"),
    exportMenu: $("export-menu"),
    importBtn: $("import-btn"),
    importInput: $("import-input"),
    chatSearch: $("chat-search"),
    sidebar: $("sidebar"),
    scrim: $("scrim"),
    menuBtn: $("menu-btn"),
    viewTitle: $("view-title"),
    newChat: $("new-chat"),
    chatList: $("chat-list"),
    sideVersion: $("side-version"),
  };
  // The welcome block as the page ships it, put back by a new chat.
  const WELCOME_HTML = els.messages.innerHTML;

  // Pending media (image OR audio) attached to the next outgoing user
  // message. `dataUrl` drives the in-page preview; `base64` (no `data:`
  // prefix) is what we ship to the backend over /api/chat; `kind` is
  // "image" | "audio"; `name` is the original filename. The backend's mtmd
  // path auto-detects image vs audio from the bytes, so both travel through
  // the same `images:[...]` field. Cleared after each send.
  let pendingMedia = null;

  // Documents attached to the next message: PDF, Word, LibreOffice, Excel,
  // PowerPoint, text. The engine reads each one's text once, when it is
  // attached (POST /api/documents/extract); the text then travels with its
  // turn as `documents: [{name, text}]`, and the engine decides on every
  // turn how much of it fits the context (`tools::documents`). Entries are
  // {id, name, state: "reading" | "ready" | "failed", text, kind, chars,
  // tokens, parts, error}.
  let pendingDocs = [];

  const settings = {
    // Free-form system prompt, opt-in, sent as a literal system-role message
    // when set (e.g. persona/tone/language instructions the user types in
    // Settings). Left empty by default.
    //
    // A default math-formatting nudge lived here through rc10-rc12 and was
    // removed for good after two separate real-hardware failures: as a
    // system-role message (rc10) it sent DeepSeek-R1-Distill-Qwen-14B into
    // an unrelated reasoning trace and hallucinated identities on
    // Qwen2-VL-2B/gemma-4-e4b; moving it into the user turn instead (rc12,
    // to dodge R1's documented sensitivity to system prompts) did not fix
    // it — same question, same model, still hallucinated (invented the name
    // "MathAI") once the hint text rode along in the same turn. The common
    // factor both times was appending unsolicited instructions to a short,
    // unrelated prompt, not which role carried them. `--cli`, which sends
    // neither, answers correctly every time. Any such nudge is opt-in only
    // now, typed by the user into this field.
    system: "",
    temperature: 0.7,
    // The engine's own defaults (Ollama's), sent explicitly so that what the
    // panel shows is what the request asks for.
    topP: 0.9,
    topK: 40,
    minP: 0,
    // Off, as llama-server and /v1/chat/completions have it. Ollama's 1.1 over
    // the last 64 tokens counts the newlines, `###` and `**` a Markdown answer
    // repeats all the time, and pushed Gemma 4 into joins like
    // "anal### Il problema" (20-11-2026). Gemma and Qwen3 recommend none.
    repeatPenalty: 1.0,
    // null = a new seed each answer.
    seed: null,
    // 0 = unlimited: max_tokens is omitted from the request and the server
    // generates until the model stops or the context window fills (its own
    // default, matching Ollama's num_predict=-1). A fixed cap here truncated
    // reasoning models mid-think: Qwen3.6 spent ~2000 tokens thinking about a
    // hard question and hit the old 2048 default before answering at all.
    maxTokens: 0,
    // Reasoning ON by default. Reasoning models (DeepSeek-R1, QwQ) are trained
    // to always emit a <think> block; suppressing it (think:false injects an
    // empty <think></think>) makes them degenerate into a canned greeting.
    // On models whose own template has a reasoning toggle (Qwen3 family) the
    // server maps think:false to the template's enable_thinking=false, which
    // renders the model's official suppression form.
    think: true,
    // Math rendering ON by default. Heuristics protect currency-looking `$NN`
    // patterns; user can disable from settings if false positives appear.
    math: true,
    // The model is told how to write a file to download, on the turns that
    // ask for one (see FILE_INSTRUCTION).
    files: true,
  };

  // The panel's values are kept in this browser (not the conversation, which
  // never is), so the next visit starts from them. Storage that is blocked
  // or cleared just means the defaults.
  const DEFAULT_SETTINGS = { ...settings };
  const SETTINGS_STORAGE = "eullm.params";
  try {
    const saved = JSON.parse(localStorage.getItem(SETTINGS_STORAGE) || "{}");
    for (const k of Object.keys(DEFAULT_SETTINGS)) {
      const fits = k === "seed"
        ? saved[k] === null || Number.isInteger(saved[k])
        : typeof saved[k] === typeof DEFAULT_SETTINGS[k];
      // 1.1 kept from before 0.9.1 was the old default, not a choice: it
      // gives way to the new one. A value chosen since is kept.
      const oldDefault = k === "repeatPenalty" && saved[k] === 1.1 && !saved.penaltyOffByDefault;
      if (k in saved && fits && !oldDefault) settings[k] = saved[k];
    }
  } catch {}
  const saveSettings = () => {
    try {
      localStorage.setItem(
        SETTINGS_STORAGE,
        JSON.stringify({ ...settings, penaltyOffByDefault: true }),
      );
    } catch {}
  };

  // Strip reasoning blocks from an assistant turn before storing it in history.
  // Re-sending the model's own reasoning back as context confuses reasoning
  // models and bloats the prompt; only the final answer belongs in history.
  // Covers Qwen3 `<think>…</think>` and Gemma 4 `<|channel>thought\n…<channel|>`.
  const stripThink = (s) =>
    s
      .replace(/<\|channel>thought\n?[\s\S]*?<channel\|>\s*/g, "")
      .replace(/<\|channel>thought\n?[\s\S]*$/, "")
      .replace(/<think>[\s\S]*?<\/think>\s*/g, "")
      .replace(/<think>[\s\S]*$/, "")
      .trim();

  // /api/chat streams the reasoning apart when asked to think, in Ollama's
  // `message.thinking`. Put back in front of the answer as a `<think>` block,
  // it renders as the same reasoning section and strips the same way; left
  // open while no answer has come, so it reads as reasoning in progress.
  const withThinking = (thinking, answer) =>
    !thinking ? answer : answer ? `<think>${thinking}</think>${answer}` : `<think>${thinking}`;

  // {role, content}, plus `media: {base64, kind}` on a user turn that carried
  // an attachment (see toApiMessages for how it is re-sent).
  const history = [];
  let currentModel = "";
  // What /api/tags said last: the model picker and the Model hub's list.
  let modelsData = [];
  const loadedModelEntry = () => modelsData.find((m) => m.loaded);
  let abortController = null;

  // ── Presentation layer: Markdown-lite + Math-lite ──────────────────────
  // Everything in this section transforms the assistant's raw text for DISPLAY
  // ONLY. The original LaTeX/Markdown string is preserved in `assistantText`
  // and `history`, and the API stream is never touched. Any unsupported syntax
  // falls back to the raw escaped text — no broken HTML, no thrown errors.

  const escapeHtml = (s) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  // Reverse the escape so the math parser sees real `<`, `>`, `&`. We re-escape
  // inside MathML token content before injecting it back into the DOM.
  const unescapeHtml = (s) =>
    s.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&amp;/g, "&");

  // ── Math: LaTeX subset → MathML ────────────────────────────────────────
  // Browsers render MathML natively (Chrome/Edge ≥ 109, Firefox always,
  // Safari ≥ 18). This translator covers the subset commonly produced by
  // LLMs and throws on anything else so the caller can fall back gracefully.

  const MATH_GREEK = {
    alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", varepsilon: "ε",
    zeta: "ζ", eta: "η", theta: "θ", vartheta: "ϑ", iota: "ι", kappa: "κ",
    lambda: "λ", mu: "μ", nu: "ν", xi: "ξ", pi: "π", varpi: "ϖ", rho: "ρ",
    varrho: "ϱ", sigma: "σ", varsigma: "ς", tau: "τ", upsilon: "υ", phi: "φ",
    varphi: "ϕ", chi: "χ", psi: "ψ", omega: "ω",
    Gamma: "Γ", Delta: "Δ", Theta: "Θ", Lambda: "Λ", Xi: "Ξ", Pi: "Π",
    Sigma: "Σ", Upsilon: "Υ", Phi: "Φ", Psi: "Ψ", Omega: "Ω",
  };
  const MATH_OPS = {
    sum: "∑", prod: "∏", coprod: "∐", int: "∫", oint: "∮", iint: "∬", iiint: "∭",
    bigcup: "⋃", bigcap: "⋂", bigvee: "⋁", bigwedge: "⋀",
    times: "×", cdot: "·", div: "÷", pm: "±", mp: "∓", ast: "∗", star: "⋆",
    circ: "∘", bullet: "∙", oplus: "⊕", ominus: "⊖", otimes: "⊗",
    leq: "≤", le: "≤", geq: "≥", ge: "≥", neq: "≠", ne: "≠",
    approx: "≈", equiv: "≡", sim: "∼", simeq: "≃", cong: "≅",
    ll: "≪", gg: "≫", subset: "⊂", supset: "⊃", subseteq: "⊆", supseteq: "⊇",
    in: "∈", notin: "∉", ni: "∋", propto: "∝", perp: "⊥", parallel: "∥",
    to: "→", rightarrow: "→", leftarrow: "←", leftrightarrow: "↔",
    Rightarrow: "⇒", Leftarrow: "⇐", Leftrightarrow: "⇔", mapsto: "↦",
    infty: "∞", partial: "∂", nabla: "∇", forall: "∀", exists: "∃",
    emptyset: "∅", cdots: "⋯", ldots: "…", dots: "…", vdots: "⋮", ddots: "⋱",
    langle: "⟨", rangle: "⟩", lfloor: "⌊", rfloor: "⌋", lceil: "⌈", rceil: "⌉",
    log: "log", ln: "ln", sin: "sin", cos: "cos", tan: "tan",
    arcsin: "arcsin", arccos: "arccos", arctan: "arctan",
    sinh: "sinh", cosh: "cosh", tanh: "tanh",
    exp: "exp", lim: "lim", max: "max", min: "min", det: "det",
    gcd: "gcd", deg: "deg", arg: "arg", dim: "dim", ker: "ker",
  };

  const escapeMath = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  // Read a `{ ... }` group; returns { text, end } where end is past the `}`.
  function readGroup(s, i) {
    if (s[i] !== "{") throw new Error("expected {");
    let depth = 1, j = i + 1;
    while (j < s.length && depth > 0) {
      if (s[j] === "\\") { j += 2; continue; }
      if (s[j] === "{") depth++;
      else if (s[j] === "}") { depth--; if (depth === 0) break; }
      j++;
    }
    if (depth !== 0) throw new Error("unmatched {");
    return { text: s.slice(i + 1, j), end: j + 1 };
  }

  function latexToTokens(latex) {
    const out = [];
    let i = 0;
    while (i < latex.length) {
      const c = latex[i];
      if (c === "\\") {
        // LaTeX spacing commands with non-alphabetic names: \, \: \; \! — these
        // would fail the [a-zA-Z]+ match below and fall back to raw. Standard
        // TeX widths: \, = 3mu, \: = 4mu, \; = 5mu, \! = -3mu (1mu ≈ 0.0556em).
        const next = latex[i + 1];
        if (next === "," || next === ":" || next === ";" || next === "!") {
          const w = next === "," ? "0.167em"
                  : next === ":" ? "0.222em"
                  : next === ";" ? "0.278em"
                  :                "-0.167em";
          out.push(`<mspace width="${w}"/>`);
          i += 2;
          continue;
        }
        const m = latex.slice(i + 1).match(/^[a-zA-Z]+/);
        if (!m) throw new Error("bad escape");
        const name = m[0];
        i += 1 + name.length;
        if (latex[i] === " ") i++;
        if (name === "frac" || name === "dfrac" || name === "tfrac") {
          if (latex[i] !== "{") throw new Error("\\frac needs {");
          const num = readGroup(latex, i); i = num.end;
          if (latex[i] !== "{") throw new Error("\\frac needs second {");
          const den = readGroup(latex, i); i = den.end;
          out.push(`<mfrac><mrow>${latexToTokens(num.text)}</mrow><mrow>${latexToTokens(den.text)}</mrow></mfrac>`);
        } else if (name === "sqrt") {
          if (latex[i] !== "{") throw new Error("\\sqrt needs {");
          const arg = readGroup(latex, i); i = arg.end;
          out.push(`<msqrt>${latexToTokens(arg.text)}</msqrt>`);
        } else if (name === "text" || name === "mathrm" || name === "mathit" || name === "mathbf") {
          if (latex[i] !== "{") throw new Error("\\text needs {");
          const arg = readGroup(latex, i); i = arg.end;
          out.push(`<mtext>${escapeMath(arg.text)}</mtext>`);
        } else if (name === "left" || name === "right") {
          // Stretchy delimiters not modelled; the next char is emitted normally.
        } else if (name === "quad") {
          out.push('<mspace width="1em"/>');
        } else if (name === "qquad") {
          out.push('<mspace width="2em"/>');
        } else if (MATH_GREEK[name]) {
          out.push(`<mi>${MATH_GREEK[name]}</mi>`);
        } else if (MATH_OPS[name]) {
          out.push(`<mo>${MATH_OPS[name]}</mo>`);
        } else {
          throw new Error(`unknown \\${name}`);
        }
      } else if (c === "^" || c === "_") {
        const prev = out.pop();
        if (prev === undefined) throw new Error(`${c} without base`);
        i++;
        let argText;
        if (latex[i] === "{") {
          const g = readGroup(latex, i); argText = g.text; i = g.end;
        } else if (latex[i] === "\\") {
          const m = latex.slice(i + 1).match(/^[a-zA-Z]+/);
          if (!m) throw new Error("bad escape after script");
          argText = "\\" + m[0];
          i += 1 + m[0].length;
        } else if (i < latex.length) {
          argText = latex[i]; i++;
        } else {
          throw new Error("script at end");
        }
        const tag = c === "^" ? "msup" : "msub";
        out.push(`<${tag}>${prev}<mrow>${latexToTokens(argText)}</mrow></${tag}>`);
      } else if (/[0-9]/.test(c)) {
        const m = latex.slice(i).match(/^\d+(\.\d+)?/);
        out.push(`<mn>${m[0]}</mn>`);
        i += m[0].length;
      } else if (/[a-zA-Z]/.test(c)) {
        out.push(`<mi>${c}</mi>`); i++;
      } else if (c === " " || c === "\t" || c === "\n") {
        i++;
      } else if ("+-*/=<>(),;:!?|[]".includes(c)) {
        out.push(`<mo>${escapeMath(c)}</mo>`); i++;
      } else if (c === "{" || c === "}") {
        i++;
      } else if (c === "'") {
        out.push("<mo>'</mo>"); i++;
      } else {
        throw new Error(`unsupported char: ${c}`);
      }
    }
    return out.join("");
  }

  function latexToMathml(latex, displayMode) {
    const tokens = latexToTokens(unescapeHtml(latex));
    const attr = displayMode ? ' display="block"' : "";
    return `<math xmlns="http://www.w3.org/1998/Math/MathML"${attr}><mrow>${tokens}</mrow></math>`;
  }

  // Currency guard: `$100`, `$ 1,250.50` etc. — pure numeric content.
  const looksLikeCurrency = (s) => /^[\s\d.,]+$/.test(s);

  function tryMath(latex, displayMode, raw) {
    try {
      // Collapse internal newlines so block-level markdown won't split mid-<math>.
      return latexToMathml(latex, displayMode).replace(/\n/g, " ");
    } catch (_) {
      return `<span class="math-raw">${raw}</span>`;
    }
  }

  function renderMath(body) {
    // Display first (greediest), then inline.
    body = body.replace(/\$\$([\s\S]+?)\$\$/g, (raw, inner) => tryMath(inner, true, raw));
    body = body.replace(/\\\[([\s\S]+?)\\\]/g, (raw, inner) => tryMath(inner, true, raw));
    body = body.replace(/\\\((.+?)\\\)/g, (raw, inner) => tryMath(inner, false, raw));
    // Inline `$ ... $` with strict guards to avoid currency / random `$` pairs:
    //   - opening `$` not preceded by word char or another `$`
    //   - no whitespace right after `$` or right before closing `$`
    //   - closing `$` not followed by word char or digit
    body = body.replace(
      /(?<![\w$])\$(?!\s)([^\s$][^\n$]*?[^\s$]|[^\s$])\$(?![\w$\d])/g,
      (raw, inner) => looksLikeCurrency(inner) ? raw : tryMath(inner, false, raw)
    );
    // Orphan LaTeX: LLMs often close a $...$ block before the final fraction
    // and leave `\frac{..}{..}` / `\sqrt{..}` as bare text. A backslash command
    // with brace args never occurs in normal prose, so rendering it is safe.
    body = renderOrphanMath(body);
    return body;
  }

  // Render bare \frac{..}{..} and \sqrt{..} that sit OUTSIDE math delimiters,
  // without re-touching the <math> / .math-raw islands already produced above
  // (we only scan the plain-text gaps between them).
  function renderOrphanMath(body) {
    if (!/\\(?:frac|sqrt)/.test(body)) return body;
    const island = /<math[\s\S]*?<\/math>|<span class="math-raw">[\s\S]*?<\/span>/g;
    let out = "";
    let last = 0;
    let m;
    while ((m = island.exec(body)) !== null) {
      out += renderOrphanInPlain(body.slice(last, m.index));
      out += m[0];
      last = island.lastIndex;
    }
    out += renderOrphanInPlain(body.slice(last));
    return out;
  }

  function renderOrphanInPlain(text) {
    let out = "";
    let i = 0;
    while (i < text.length) {
      if (text[i] === "\\") {
        const cmd = text.slice(i + 1).match(/^(frac|sqrt)/);
        if (cmd) {
          const name = cmd[1];
          let k = i + 1 + name.length;
          let ok = true;
          try {
            if (name === "sqrt" && text[k] === "[") {
              const close = text.indexOf("]", k);
              if (close === -1) throw new Error("bad");
              k = close + 1;
            }
            const groups = name === "frac" ? 2 : 1;
            for (let g = 0; g < groups; g++) {
              if (text[k] !== "{") throw new Error("bad");
              k = readGroup(text, k).end;
            }
          } catch (_) {
            ok = false;
          }
          if (ok) {
            const span = text.slice(i, k);
            out += tryMath(span, false, span);
            i = k;
            continue;
          }
        }
      }
      out += text[i];
      i++;
    }
    return out;
  }


  // ── Markdown-lite: headings, lists, blockquote, hr, bold/italic ────────
  // Line-based block processing (so a heading at line 1 doesn't bleed into
  // the next line), then inline emphasis passes. Code spans are stashed
  // upstream so their `*`, `_`, `#` characters never reach this pass.

  function renderInline(s) {
    // Bold first (so its `*` aren't consumed by the italic pass).
    s = s.replace(/\*\*([^*\n]+?)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/__([^_\n]+?)__/g, "<strong>$1</strong>");
    // Italic: only `*` (the `_` variant clashes too often with snake_case),
    // and not with a space on its inner side: `2 * 3 * 4` is a product.
    s = s.replace(/(^|[^*\w])\*(?!\s)([^*\n]*[^*\s])\*(?!\*)/g, "$1<em>$2</em>");
    return s;
  }

  // Split a markdown table row into cells: outer pipes are optional, inner
  // pipes separate, and `\|` is a pipe inside a cell. Pipes inside code spans
  // can't reach here — code is stashed as opaque placeholders before the
  // block pass runs.
  function splitTableRow(line) {
    let t = line.trim();
    if (t.startsWith("|")) t = t.slice(1);
    if (/(^|[^\\])\|$/.test(t)) t = t.slice(0, -1);
    return t.split(/(?<!\\)\|/).map((c) => c.replace(/\\\|/g, "|"));
  }

  // The row under a table header: only dashes and alignment colons per cell,
  // e.g. `|---|:---:|--:|`. This is what commits the block as a table.
  function isTableSeparator(line) {
    if (!line || !line.includes("|") || !line.includes("-")) return false;
    const cells = splitTableRow(line);
    return cells.length > 0 && cells.every((c) => /^\s*:?-+:?\s*$/.test(c));
  }

  function renderMarkdownBlocks(text) {
    const lines = text.split("\n");
    const out = [];
    let listKind = null; // "ul" | "ol" | null
    const closeList = () => { if (listKind) { out.push(`</${listKind}>`); listKind = null; } };

    // A line that should NOT break an open list: blank lines, and lines whose
    // only content is a single block-level <math> island. Both are common
    // separators between numbered items when math appears in the middle.
    const inListAllowed = (l) => {
      if (!listKind) return false;
      if (!l.trim()) return true;
      return /^\s*<math[^>]*display="block"[^>]*>[\s\S]*?<\/math>\s*$/.test(l);
    };

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      // GFM table: a row with pipes whose NEXT line is a separator row with
      // the same cell count (issue #335 — tables used to render as plain
      // text with visible pipes). During streaming the separator hasn't
      // arrived yet, so the header shows as text for a moment and snaps
      // into a table on the next re-render; that's fine.
      if (
        line.includes("|") &&
        i + 1 < lines.length &&
        isTableSeparator(lines[i + 1]) &&
        splitTableRow(line).length === splitTableRow(lines[i + 1]).length
      ) {
        closeList();
        const aligns = splitTableRow(lines[i + 1]).map((c) => {
          const t = c.trim();
          if (t.startsWith(":") && t.endsWith(":")) return "center";
          if (t.endsWith(":")) return "right";
          return null;
        });
        const cell = (c, tag, k) =>
          `<${tag}${aligns[k] ? ` style="text-align:${aligns[k]}"` : ""}>${renderInline(c.trim())}</${tag}>`;
        const rows = [];
        rows.push("<tr>" + splitTableRow(line).map((c, k) => cell(c, "th", k)).join("") + "</tr>");
        i += 1; // consume the separator row
        while (i + 1 < lines.length && lines[i + 1].includes("|") && lines[i + 1].trim()) {
          i += 1;
          rows.push("<tr>" + splitTableRow(lines[i]).map((c, k) => cell(c, "td", k)).join("") + "</tr>");
        }
        out.push(
          `<table><thead>${rows[0]}</thead><tbody>${rows.slice(1).join("")}</tbody></table>`,
        );
        continue;
      }
      // Horizontal rule
      if (/^[-_*]{3,}\s*$/.test(line)) {
        closeList(); out.push("<hr/>"); continue;
      }
      // Headings #..######
      const h = line.match(/^(#{1,6})\s+(.+?)\s*#*\s*$/);
      if (h) {
        closeList();
        const lvl = h[1].length;
        out.push(`<h${lvl}>${renderInline(h[2])}</h${lvl}>`);
        continue;
      }
      // Unordered list item
      const ul = line.match(/^\s*[-*+]\s+(.+)$/);
      if (ul) {
        if (listKind !== "ul") { closeList(); out.push("<ul>"); listKind = "ul"; }
        out.push(`<li>${renderInline(ul[1])}</li>`);
        continue;
      }
      // Ordered list item
      // Text between its items ends a list: the next one goes on from the
      // number written, not from 1.
      const ol = line.match(/^\s*(\d{1,9})\.\s+(.+)$/);
      if (ol) {
        const from = Number(ol[1]);
        if (listKind !== "ol") { closeList(); out.push(from === 1 ? "<ol>" : `<ol start="${from}">`); listKind = "ol"; }
        out.push(`<li>${renderInline(ol[2])}</li>`);
        continue;
      }
      // Blockquote (after HTML escape, `>` is `&gt;`)
      const bq = line.match(/^\s*&gt;\s?(.*)$/);
      if (bq) {
        closeList();
        out.push(`<blockquote>${renderInline(bq[1])}</blockquote>`);
        continue;
      }
      // Plain line. Keep the list alive across blank lines and standalone
      // display-math blocks — otherwise every `1.` after a `$$...$$` would
      // start a new <ol> and the numbering would visibly restart at 1.
      if (!inListAllowed(line)) {
        closeList();
      }
      out.push(renderInline(line));
    }
    closeList();

    // The message body is white-space: pre-wrap, so blank SOURCE lines
    // render as visible gaps — and block elements bring their own CSS
    // margins, so a blank line next to a heading, list, table or code block
    // doubles the spacing (H4-B: roughly twice the intended air between
    // blocks). Swallow blank lines that touch block-level output; blank
    // lines between plain-text paragraphs stay, because there pre-wrap is
    // exactly what separates the paragraphs.
    const blockish = (s) =>
      /^<(?:h[1-6]|ul|ol|\/ul|\/ol|li|hr|table|blockquote)\b/.test(s) ||
      /^CODE\d+$/.test(s.trim());
    const compact = [];
    for (let k = 0; k < out.length; k++) {
      if (!out[k].trim()) {
        const prev = compact.length ? compact[compact.length - 1] : null;
        let next = null;
        for (let j = k + 1; j < out.length; j++) {
          if (out[j].trim()) { next = out[j]; break; }
        }
        if ((prev && blockish(prev)) || (next && blockish(next))) continue;
      }
      compact.push(out[k]);
    }

    // Second layer of the same problem: the join separator itself. Under
    // pre-wrap, a "\n" BETWEEN two block elements (two <li>, two
    // blockquotes, a </ul> and a <table>) renders as an empty line box on
    // top of the elements' margins. Block elements break the line on their
    // own, so the newline is only needed between two plain-text entries.
    let html = "";
    for (let k = 0; k < compact.length; k++) {
      if (k > 0 && !blockish(compact[k]) && !blockish(compact[k - 1])) {
        html += "\n";
      }
      html += compact[k];
    }
    return html;
  }

  // A reasoning block, folded once the answer has begun. `think` carries what
  // the caller knows: `open` (the reader's own choice, or null to fold it
  // when it is done), `seconds` (how long it took, or has taken so far).
  function thinkBlock(inner, done, think) {
    const trimmed = inner.trim();
    if (done && !trimmed) return "";
    const open = think.open ?? !done;
    const secs = think.seconds;
    const time = secs == null ? "" : secs < 10 ? `${secs.toFixed(1)} s` : `${Math.round(secs)} s`;
    const label = done ? (time ? `Thought for ${time}` : "Reasoning") : `Thinking${time ? ` · ${time}` : "…"}`;
    return `<details class="think${done ? "" : " live"}"${open ? " open" : ""}><summary>${label}</summary>` +
      `<div class="think-body">${escapeHtml(trimmed)}</div></details>`;
  }

  // The reasoning blocks renderContent puts at the start of a message.
  function leadingReasoning(root) {
    const out = [];
    for (const node of root.childNodes) {
      if (node.nodeType !== Node.ELEMENT_NODE || !node.matches("details.think")) break;
      out.push(node);
    }
    return out;
  }

  // Puts `fresh`'s render of a streaming message into `contentEl`, updating
  // the reasoning boxes already there in place rather than replacing them.
  // Every piece, and every tick of the reasoning's clock, renders the message
  // again, and a new box starts at its top: once a long reasoning overflowed
  // its 420 px, a reader scrolling in it was thrown back there several times a
  // second, a turn of the wheel over it was lost halfway through its
  // animation, and the box never showed the newest lines (reported on a 122B
  // model on Windows, 11-11-2026). A box keeps its place, and one left at its
  // end follows the newest line, as the page does.
  function repaintKeepingReasoning(contentEl, fresh) {
    const olds = leadingReasoning(contentEl);
    const news = leadingReasoning(fresh);
    if (!olds.length || olds.length !== news.length) {
      contentEl.replaceChildren(...fresh.childNodes);
      for (const b of contentEl.querySelectorAll(".think-body")) b.scrollTop = b.scrollHeight;
      return;
    }
    news.forEach((n, i) => {
      const o = olds[i];
      if (o.className !== n.className) o.className = n.className;
      if (o.open !== n.open) o.open = n.open;
      const label = n.querySelector("summary").textContent;
      const summary = o.querySelector("summary");
      if (summary.textContent !== label) summary.textContent = label;
      const ob = o.querySelector(".think-body");
      const text = n.querySelector(".think-body").textContent;
      if (ob.textContent !== text) {
        const atEnd = ob.scrollHeight - ob.scrollTop - ob.clientHeight < 8;
        ob.textContent = text;
        if (atEnd) ob.scrollTop = ob.scrollHeight;
      }
      n.remove();
    });
    const last = olds[olds.length - 1];
    while (last.nextSibling) last.nextSibling.remove();
    contentEl.append(...fresh.childNodes);
  }

  // ── Files the model writes ───────────────────────────────────────────
  // A ```file:<name> block in an answer is a file: a card with a download.
  // The text formats are the block itself; the others the engine makes from
  // it (POST /api/files/render, `tools::files`): Excel and Calc from
  // Markdown tables or CSV; Word, Writer and PDF from Markdown; PowerPoint
  // and Impress from Markdown slides.
  const MADE_FILES = ["xlsx", "ods", "docx", "odt", "pdf", "pptx", "odp"];
  // What the model is told, on the turns that ask for a file (`wantsFile`):
  // never on others, since an instruction a question did not ask for has
  // sent small models astray (see `settings.system`).
  const FILE_INSTRUCTION =
    "To give the user a file, write its whole content in a fenced code block whose info string " +
    "is file: and the file name, for example ```file:report.xlsx — the chat turns the block into " +
    "a download. In the block write: for .xlsx or .ods, a Markdown table per sheet, each after " +
    "a ## heading with the sheet's name; for .docx, .odt or .pdf, the document in Markdown " +
    "(headings, lists, tables, **bold**); for .pptx or .odp, Markdown with a # heading per " +
    "slide, its points as a list. Under a slide's heading a line layout: NAME picks its design: " +
    "cover, section (a divider), columns (each column after a ### heading), number (the first " +
    "line a large figure such as 63%, the next its caption), quote (a > line, then its source), " +
    "bars (a chart drawn from a Markdown table of labels and numbers); without it the slide is " +
    "a title and points, the first one a cover. Vary the layouts to suit the content. For an " +
    "office file or a PDF you may choose its look in a front matter at the top of the block: " +
    "---, then theme: light or dark, color: #RRGGBB (the accent), font: a font name, then ---; " +
    "leave it out for the default look. For a text format (.csv, .txt, .md, .json, .html, .svg, source " +
    "code), the file itself. Fill the file with real, complete content, never placeholders such " +
    "as [insert ...]; what you do not know, say outside the block. You can make files this way: " +
    "do not say you cannot.";
  const wantsFile = (text) =>
    /\b(files?|excel|xlsx?|csv|tsv|docx?|word|odt|ods|pdf|pptx?|powerpoint|slides?|foglio|fogli|spreadsheet|presentazion[ei]|presentation|scarica\w*|download\w*|json|html|svg|markdown|txt|datei|fichier|archivo|tableur|tabelle)\b/i
      .test(text);
  const fileStore = new Map();
  const fileKey = (name, content) => {
    let h = 5381;
    const s = `${name}\u0000${content}`;
    for (let i = 0; i < s.length; i++) h = ((h * 33) ^ s.charCodeAt(i)) >>> 0;
    return `${h.toString(36)}-${s.length}`;
  };
  const fileExt = (name) => (name.match(/\.([^.]+)$/)?.[1] || "").toLowerCase();
  // The formats a card offers to save as: the one the model named, or any
  // other, since a small model names a file wrongly now and then (qwen3-0.6b
  // asked for a .pptx answered with "presentation.ele", 05-12-2026). An
  // extension not in the list is offered as Markdown.
  const SAVE_AS = ["xlsx", "ods", "docx", "odt", "pdf", "pptx", "odp", "csv", "md", "txt", "html", "json"];
  const fileStem = (name) => name.replace(/\.[^.]*$/, "") || "file";
  function fileCard(f) {
    const key = fileKey(f.name, f.content);
    fileStore.set(key, f);
    const ext = fileExt(f.name);
    const kb = Math.max(1, Math.round(new Blob([f.content]).size / 1024));
    const meta = f.done ? `${ext.toUpperCase() || "FILE"} · ${kb} KB` : "writing…";
    const chosen = SAVE_AS.includes(ext) ? ext : "md";
    const options = [...new Set([ext, ...SAVE_AS])]
      .filter(Boolean)
      .map((x) => `<option value="${escapeHtml(x)}"${x === chosen ? " selected" : ""}>.${escapeHtml(x)}</option>`)
      .join("");
    return `<div class="file-card${f.done ? "" : " writing"}" data-file="${key}">` +
      `<div class="file-card-head"><span class="file-card-name">${escapeHtml(f.name)}</span>` +
      `<span class="file-card-meta">${meta}</span>` +
      (f.done
        ? `<select class="file-card-as" aria-label="Save as">${options}</select>` +
          `<button type="button" class="file-card-download">Download</button>`
        : "") +
      `</div><details class="file-card-source"><summary>Content</summary>` +
      `<pre><code>${escapeHtml(f.content)}</code></pre></details></div>`;
  }
  /** The file `f` saved as `ext`: made by the engine, or its text. */
  // `verbatim`: the text is an answer, not one the model wrote as a file, and
  // no line of it is read as a choice of look.
  async function downloadFile(f, ext = fileExt(f.name), verbatim = false) {
    const name = ext === fileExt(f.name) ? f.name : `${fileStem(f.name)}.${ext}`;
    if (!MADE_FILES.includes(ext)) {
      download(name, "text/plain;charset=utf-8", f.content);
      return;
    }
    const r = await fetch(`/api/files/render?name=${encodeURIComponent(name)}${verbatim ? "&verbatim=true" : ""}`, withAuth({
      method: "POST",
      headers: { "Content-Type": "text/plain; charset=utf-8" },
      body: f.content,
    }));
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      throw new Error(e.error || `HTTP ${r.status}`);
    }
    const blob = await r.blob();
    download(name, blob.type, blob);
  }

  function renderContent(text, think = {}) {
    // 1a. Pull out Gemma 4 channel-thought blocks, then Qwen3 <think> blocks.
    // Gemma 4 12B emits  `<|channel>thought\n[reasoning]<channel|>[final]`
    // (Google's official prompt format). Surface the reasoning as a Reasoning
    // section identical to <think>, then keep the final answer as body text.
    let thinkHtml = "";
    text = text.replace(/<\|channel>thought\n?([\s\S]*?)<channel\|>/g, (_, inner) => {
      thinkHtml += thinkBlock(inner, true, think);
      return "";
    });
    // Unclosed Gemma channel-thought at the end (streaming in progress).
    text = text.replace(/<\|channel>thought\n?([\s\S]*)$/, (_, inner) => {
      thinkHtml += thinkBlock(inner, false, think);
      return "";
    });
    // 1b. Pull out Qwen3 <think>...</think> blocks.
    text = text.replace(/<think>([\s\S]*?)<\/think>/g, (_, inner) => {
      thinkHtml += thinkBlock(inner, true, think);
      return "";
    });
    // Unclosed <think> at the end (streaming): render as in-progress reasoning.
    text = text.replace(/<think>([\s\S]*)$/, (_, inner) => {
      thinkHtml += thinkBlock(inner, false, think);
      return "";
    });

    // 1c. Files the model wrote (```file:<name> blocks): the closed ones, and
    //     while streaming the one still being written. Taken out before the
    //     escape, so that the download has the text as written; put back as
    //     cards after the Markdown pass (step 7).
    const files = [];
    const fileName = (name) => name.trim().split(/[\\/]/).pop();
    const fileMark = (f) => `\n\n\u0001FILE${files.push(f) - 1}\u0001\n\n`;
    text = text.replace(/```file:([^\n`]+)\n([\s\S]*?)\n?```/g, (_, name, content) =>
      fileMark({ name: fileName(name), content, done: true }));
    text = text.replace(/```file:([^\n`]+)\n([\s\S]*)$/, (_, name, content) =>
      fileMark({ name: fileName(name), content, done: false }));

    // The blank lines a model writes after its reasoning would show as a gap
    // under the folded block.
    if (thinkHtml) text = text.replace(/^\s+/, "");

    // 2a. Collapse runs of blank lines (LLMs commonly emit `\n\n\n`+, which —
    //     combined with `white-space: pre-wrap` on .msg-content — creates
    //     visible empty lines that pile up on top of block-element margins).
    //     One blank line between blocks is enough to separate paragraphs.
    text = text.replace(/\n{3,}/g, "\n\n");

    // 2b. Escape HTML first so user/model text can never inject tags.
    let body = escapeHtml(text);

    // 3. Stash code spans (fenced + inline) as opaque placeholders so the
    //    Markdown and math passes don't see their `$`, `*`, `_`, `#` chars.
    const stash = [];
    const stashPush = (html) => `CODE${stash.push(html) - 1}`;
    body = body.replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g, (_, lang, code) =>
      stashPush(`<pre><code class="lang-${lang || "txt"}">${code}</code></pre>`));
    body = body.replace(/`([^`\n]+)`/g, (_, code) => stashPush(`<code>${code}</code>`));

    // 4. Math rendering (best-effort, opt-out via settings.math).
    if (settings.math) body = renderMath(body);

    // 5. Markdown blocks + inline emphasis.
    body = renderMarkdownBlocks(body);

    // 6. Restore code spans. In a table a pipe is written `\|` in code too.
    body = body.replace(/<table>[\s\S]*?<\/table>/g, (table) =>
      table.replace(/\u0001CODE(\d+)\u0001/g, (_, i) => stash[parseInt(i, 10)].replace(/\\\|/g, "|")));
    body = body.replace(/CODE(\d+)/g, (_, i) => stash[parseInt(i, 10)]);

    // 7. The files, as cards.
    // A card is a block: the line breaks around its mark would show as gaps.
    body = body.replace(/\n*\u0001FILE(\d+)\u0001\n*/g, (_, i) => fileCard(files[parseInt(i, 10)]));

    return thinkHtml + body;
  }

  // ── DOM helpers ───────────────────────────────────────────────────────
  function dismissWelcome() {
    const w = els.messages.querySelector(".welcome");
    if (w) w.remove();
  }

  function appendMessage(role, content = "", media = null, docs = null, turn = null) {
    dismissWelcome();
    const msg = document.createElement("div");
    msg.className = `msg ${role}`;
    if (turn != null) msg.dataset.turn = String(turn);
    msg.innerHTML = `
      <div class="msg-avatar">${role === "user" ? "U" : "Eu"}</div>
      <div class="msg-body">
        <div class="msg-name">${role === "user" ? "You" : "Assistant"}</div>
        <div class="msg-content"></div>
        <div class="msg-meta"></div>
      </div>`;
    els.messages.appendChild(msg);
    const contentEl = msg.querySelector(".msg-content");
    // Media first, then text — matches how the model sees it (marker, then prompt).
    if (media && media.kind === "image") {
      const img = document.createElement("img");
      img.className = "msg-image";
      img.src = media.dataUrl;
      img.alt = "Attached image";
      contentEl.appendChild(img);
    } else if (media && media.kind === "missing") {
      // A reopened chat: the attachment was not kept in this browser.
      const gone = document.createElement("span");
      gone.className = "msg-missing";
      gone.textContent = `${media.label === "audio" ? "Audio" : "Image"} not kept in this browser`;
      contentEl.appendChild(gone);
    } else if (media && media.kind === "audio") {
      const audio = document.createElement("audio");
      audio.className = "msg-audio";
      audio.controls = true;
      audio.src = media.dataUrl;
      contentEl.appendChild(audio);
    }
    if (docs && docs.length) contentEl.appendChild(documentChips(docs));
    if (content) {
      const textEl = document.createElement("div");
      textEl.className = "msg-text";
      textEl.innerHTML = renderContent(content);
      contentEl.appendChild(textEl);
    }
    const metaEl = msg.querySelector(".msg-meta");
    if (role === "user" && turn != null) {
      const edit = document.createElement("button");
      edit.type = "button";
      edit.className = "meta-act meta-edit";
      edit.textContent = "Edit";
      edit.title = "Change this message and answer it again; what came after it is replaced";
      edit.addEventListener("click", () => editMessage(msg));
      metaEl.appendChild(edit);
    }
    scrollToBottom();
    return { msg, contentEl, metaEl };
  }

  // The documents of a turn, as chips: name, then pages or size.
  function documentChips(docs) {
    const box = document.createElement("div");
    box.className = "msg-docs";
    for (const d of docs) {
      const chip = document.createElement("span");
      chip.className = "doc-chip" + (d.text ? "" : " missing");
      chip.title = d.text ? `${d.name}\n${documentFacts(d)}` : `${d.name}: its text was not kept`;
      chip.innerHTML = `<span aria-hidden="true">📄</span><span class="doc-name"></span><span class="doc-facts"></span>`;
      chip.querySelector(".doc-name").textContent = d.name;
      chip.querySelector(".doc-facts").textContent = d.text ? documentFacts(d) : "not kept";
      box.appendChild(chip);
    }
    return box;
  }

  function documentFacts(d) {
    const parts = d.parts && d.parts > 0
      ? { pdf: "pages", pptx: "slides", odp: "slides", xlsx: "sheets", xls: "sheets", ods: "sheets" }[d.kind]
      : null;
    const size = d.tokens != null
      ? `~${d.tokens >= 1000 ? `${(d.tokens / 1000).toFixed(d.tokens >= 10000 ? 0 : 1)}k` : d.tokens} tokens`
      : "";
    return [parts ? `${d.parts} ${d.parts === 1 ? parts.slice(0, -1) : parts}` : null, size].filter(Boolean).join(" · ");
  }

  // ── Regenerate and edit ────────────────────────────────────────────────
  // Both take the conversation back to a user turn and answer it again:
  // what came after it goes, from the page and from the history alike.

  function truncateAfter(turn) {
    history.length = turn + 1;
    const anchor = els.messages.querySelector(`.msg[data-turn="${turn}"]`);
    if (anchor) while (anchor.nextSibling) anchor.nextSibling.remove();
  }

  function lastUserTurn() {
    for (let i = history.length - 1; i >= 0; i--) if (history[i].role === "user") return i;
    return -1;
  }

  async function regenerate() {
    if (abortController) return;
    const turn = lastUserTurn();
    if (turn < 0) return;
    truncateAfter(turn);
    saveChat();
    scrollToBottom(true);
    setSending(true);
    await answer(history[turn]);
  }

  // Under the last answer (or the last error, or a stopped answer): Regenerate.
  function refreshTurnActions() {
    els.messages.querySelectorAll(".meta-regen").forEach((b) => b.remove());
    const msgs = els.messages.querySelectorAll(".msg");
    const last = msgs[msgs.length - 1];
    if (!last || !last.classList.contains("assistant") || lastUserTurn() < 0) return;
    const meta = last.querySelector(".msg-meta");
    const b = document.createElement("button");
    b.type = "button";
    b.className = "meta-act meta-regen";
    b.textContent = "Regenerate";
    b.title = "Answer the last message again";
    b.addEventListener("click", regenerate);
    const actions = meta.querySelector(".meta-actions");
    if (actions) actions.before(b); else { b.style.marginLeft = "auto"; meta.appendChild(b); }
  }

  function editMessage(msg) {
    if (abortController || msg.querySelector(".msg-edit")) return;
    const turn = Number(msg.dataset.turn);
    const entry = history[turn];
    if (!entry || entry.role !== "user") return;
    const textEl = msg.querySelector(".msg-text");
    const box = document.createElement("div");
    box.className = "msg-edit";
    box.innerHTML = `<textarea aria-label="Edit the message"></textarea>
      <div class="msg-edit-actions">
        <button type="button" class="btn-secondary" data-act="cancel">Cancel</button>
        <button type="button" class="btn-primary" data-act="send">Send</button>
      </div>`;
    const area = box.querySelector("textarea");
    area.value = entry.content;
    if (textEl) textEl.hidden = true;
    msg.querySelector(".msg-content").appendChild(box);
    area.focus();
    area.setSelectionRange(area.value.length, area.value.length);
    const close = () => { box.remove(); if (textEl) textEl.hidden = false; };
    box.querySelector('[data-act="cancel"]').addEventListener("click", close);
    const submit = async () => {
      const text = area.value.trim();
      if (!text && !entry.media && !(entry.documents || []).length) return;
      entry.content = text;
      box.remove();
      let el = msg.querySelector(".msg-text");
      if (!el && text) {
        el = document.createElement("div");
        el.className = "msg-text";
        msg.querySelector(".msg-content").appendChild(el);
      }
      if (el) { el.hidden = false; el.innerHTML = text ? renderContent(text) : ""; }
      // A failed attachment is tried again with the edited message.
      if (entry.media && entry.media.base64) delete entry.media.failed;
      truncateAfter(turn);
      saveChat();
      scrollToBottom(true);
      setSending(true);
      await answer(entry);
    };
    box.querySelector('[data-act="send"]').addEventListener("click", submit);
    area.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); }
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); }
    });
  }

  // Stick-to-bottom: while an answer streams, the page follows its newest
  // line until the reader moves away, and the answer goes on streaming below.
  //
  // Moving away used to mean being more than 80 px from the bottom when a
  // scroll event came. A turn of the wheel upward moved the page less than
  // that, the next token brought it back down, and stopping it took several
  // energetic turns, some of them undone (reported 20-11-2026). Now any
  // gesture that goes up lets go at once: the wheel turned up, a click or a
  // drag in the messages (the scrollbar included), a finger on a touch
  // screen, Page Up, Up or Home. The page follows again once the reader
  // scrolls back down to the bottom, sends a message, or clicks
  // "Jump to latest".
  let stickToBottom = true;
  let letGo = false;
  let lastScrollTop = 0;
  const STICK_THRESHOLD_PX = 80;

  function letGoOfBottom() {
    if (!document.querySelector(".msg.streaming")) return;
    letGo = true;
    stickToBottom = false;
    updateJumpButton();
  }
  els.messages.addEventListener("wheel", (e) => {
    if (e.deltaY < 0) letGoOfBottom();
  }, { passive: true });
  els.messages.addEventListener("mousedown", letGoOfBottom);
  // A file card's download: the text as written, or the file the engine
  // makes from it. A failure says why on the button.
  els.messages.addEventListener("click", async (e) => {
    const button = e.target.closest(".file-card-download");
    if (!button) return;
    const card = button.closest(".file-card");
    const f = fileStore.get(card?.dataset.file);
    if (!f) return;
    button.disabled = true;
    button.textContent = "…";
    try {
      await downloadFile(f, card.querySelector(".file-card-as")?.value);
      button.textContent = "Download";
      button.title = "";
    } catch (err) {
      button.textContent = "Failed — retry";
      button.title = err.message;
    } finally {
      button.disabled = false;
    }
  });
  els.messages.addEventListener("touchstart", letGoOfBottom, { passive: true });
  document.addEventListener("keydown", (e) => {
    const typing = e.target instanceof HTMLElement && e.target.closest("textarea, input, select");
    if (!typing && ["PageUp", "ArrowUp", "Home"].includes(e.key)) letGoOfBottom();
  });

  els.messages.addEventListener("scroll", () => {
    const { scrollTop, scrollHeight, clientHeight } = els.messages;
    const distanceFromBottom = scrollHeight - (scrollTop + clientHeight);
    const wentDown = scrollTop > lastScrollTop;
    lastScrollTop = scrollTop;
    if (!letGo) {
      stickToBottom = distanceFromBottom < STICK_THRESHOLD_PX;
    } else if (wentDown && distanceFromBottom < STICK_THRESHOLD_PX) {
      // Back at the bottom by the reader's own hand: follow again.
      letGo = false;
      stickToBottom = true;
    }
    updateJumpButton();
  });

  function scrollToBottom(force = false) {
    if (force) {
      letGo = false;
      stickToBottom = true;
    }
    if (force || stickToBottom) {
      els.messages.scrollTop = els.messages.scrollHeight;
      lastScrollTop = els.messages.scrollTop;
    }
  }

  // Floating "jump to latest" button — shown only when the user has scrolled
  // up during an active stream, so they have a one-click way back without
  // disturbing the reading position they chose.
  const jumpBtn = document.createElement("button");
  jumpBtn.type = "button";
  jumpBtn.className = "jump-to-bottom";
  jumpBtn.textContent = "↓ Jump to latest";
  jumpBtn.hidden = true;
  jumpBtn.addEventListener("click", () => {
    scrollToBottom(true);
    updateJumpButton();
  });
  document.body.appendChild(jumpBtn);

  function updateJumpButton() {
    const streaming = !!document.querySelector(".msg.streaming");
    jumpBtn.hidden = stickToBottom || !streaming;
  }

  // ── API calls ─────────────────────────────────────────────────────────
  async function loadModels() {
    const keepModel = currentModel;
    try {
      const r = await fetch("/api/tags", withAuth());
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const data = await r.json();
      // Three groups, and the middle one is the point: a model whose weights
      // are on disk is selectable even when nothing is loaded yet, because the
      // server swaps to it on the first request. Until `downloaded` existed
      // every catalog entry was disabled, so starting with `eullm serve` and
      // an already-pulled model left the picker empty and the UI unusable.
      // `loaded` comes from the server. It replaced a heuristic — "the loaded
      // entry is the one with no digest" — which was true only for a model
      // started from a file path: a catalog model in the slot is answered with
      // its catalog digest, so it read as not-downloaded, every option was
      // disabled, and the UI said "No model loaded" while that model was
      // loaded and answering.
      const all = data.models || [];
      modelsData = all;
      const reallyLoaded = all.filter((m) => m.loaded);
      const onDisk = all.filter((m) => !m.loaded && m.downloaded);
      const catalog = all.filter((m) => !m.loaded && !m.downloaded);

      const addGroup = (label, items, disabled, text) => {
        if (!items.length) return;
        const group = document.createElement("optgroup");
        group.label = label;
        for (const m of items) {
          const opt = document.createElement("option");
          opt.value = m.name;
          opt.textContent = text(m);
          opt.disabled = disabled;
          group.appendChild(opt);
        }
        els.modelSelect.appendChild(group);
      };

      els.modelSelect.innerHTML = "";
      addGroup("Loaded", reallyLoaded, false, (m) => m.name);
      addGroup("On this machine", onDisk, false, (m) => `${m.name} — ${(m.size / 1e9).toFixed(1)} GB`);
      addGroup("EU Catalog (not yet downloaded)", catalog, true, (m) => `${m.name} — ${(m.size / 1e9).toFixed(1)} GB`);

      // Prefer what is already loaded; otherwise pre-select something that can
      // actually answer, so the first message does not need a manual pick.
      currentModel = reallyLoaded[0]?.name || onDisk[0]?.name || "";
      // A model already picked stays picked when it is still offered.
      const keep = keepModel && all.some((m) => m.name === keepModel && (m.loaded || m.downloaded));
      currentModel = keep ? keepModel : currentModel;
      if (currentModel) els.modelSelect.value = currentModel;
      updateStatus(reallyLoaded[0]);
      document.dispatchEvent(new CustomEvent("eullm:models"));
    } catch (err) {
      console.error("Could not load /api/tags:", err);
      const opt = document.createElement("option");
      opt.textContent = "(no models — start engine with: eullm run model.gguf)";
      opt.disabled = true;
      els.modelSelect.innerHTML = "";
      els.modelSelect.appendChild(opt);
    }
  }

  async function loadVersion() {
    try {
      const r = await fetch("/api/version", withAuth());
      if (!r.ok) return null;
      return await r.json();
    } catch { return null; }
  }

  function updateStatus(loadedModel) {
    if (!els.statusGrid) return;
    // The chat UI lives on its own port; external clients (Open WebUI,
    // LangChain, RAG) must point at the canonical API port (Ollama default
    // 11434), reported by /api/version. Fall back to this origin if unknown.
    const apiOrigin = window.__eullm_api_port
      ? `${location.protocol}//${location.hostname}:${window.__eullm_api_port}`
      : location.origin;
    const items = [
      ["Engine", `${window.__eullm_version || "v?"}`],
      ["API", apiOrigin],
      ["Chat UI", location.origin],
      ["APIs", "/api  +  /v1"],
      ["Model", loadedModel?.name || "(none loaded)"],
      ["Telemetry", "off — local-only audit"],
    ];
    els.statusGrid.innerHTML = items
      .map(([k, v]) => `<span class="k">${escapeHtml(k)}</span><span class="v">${escapeHtml(v)}</span>`)
      .join("");
  }

  // ── Streaming chat ────────────────────────────────────────────────────

  // Every turn re-sends the attachments still in the conversation — that is
  // what lets a follow-up question see the photo it is about — and the
  // engine refuses request bodies over 64 MiB (MAX_BODY_BYTES). Newest
  // first, attachments spend this budget; each older one goes as the note
  // below instead, so a long photo conversation runs short of pictures
  // rather than failing every turn with 413 from then on. The context
  // usually runs out long before this does, and then it is the engine that
  // drops the oldest attachments, with the same note.
  const MEDIA_RESEND_BUDGET = 48 * 1024 * 1024; // base64 characters

  // Word for word the engine's DROPPED_IMAGE_NOTE / DROPPED_AUDIO_NOTE, so the
  // model reads one kind of note whichever side dropped the attachment.
  const DROPPED_NOTE = {
    image:
      "[An image was attached here. It is no longer part of this conversation, so it " +
      "cannot be viewed; only what was said about it remains.]",
    audio:
      "[An audio clip was attached here. It is no longer part of this conversation, so it " +
      "cannot be heard; only what was said about it remains.]",
  };

  // History → API messages: role and content only (history entries also carry
  // UI-internal fields: the authoring model, model-switch metadata), plus
  // `images` for each attachment that still fits the budget. Walks newest to
  // oldest so the budget goes to what the conversation is about now: the
  // newest attachment is always sent, and once one does not fit no older one
  // is sent either — a conversation forgets from its start. An attachment
  // whose own turn failed is never re-sent (see send()), and does not count.
  function toApiMessages(entries) {
    let budget = MEDIA_RESEND_BUDGET;
    let newest = true;
    let dropping = false;
    const out = new Array(entries.length);
    for (let i = entries.length - 1; i >= 0; i--) {
      const { role, media } = entries[i];
      const content = withDocumentNotes(entries[i]);
      let resend = false;
      if (media && !media.failed && !dropping) {
        resend = newest || media.base64.length <= budget;
        dropping = !resend;
        newest = false;
      }
      if (resend) {
        budget -= media.base64.length;
        out[i] = { role, content, images: [media.base64] };
      } else if (media) {
        out[i] = { role, content: `${DROPPED_NOTE[media.kind] || DROPPED_NOTE.image}\n${content}` };
      } else {
        out[i] = { role, content };
      }
      const docs = (entries[i].documents || []).filter((d) => d.text);
      if (docs.length) out[i].documents = docs.map((d) => ({ name: d.name, text: d.text }));
    }
    return out;
  }

  // A document whose text this browser did not keep (a reopened chat whose
  // documents were too large for its storage) is a note in its turn, as an
  // attachment no longer sent is.
  function withDocumentNotes(entry) {
    const gone = (entry.documents || []).filter((d) => !d.text);
    if (!gone.length) return entry.content;
    const notes = gone.map((d) =>
      `[A document, "${d.name}", was attached here. Its text was not kept, so it is no longer ` +
      "part of this conversation; only what was said about it remains.]");
    return `${notes.join("\n")}\n${entry.content}`;
  }

  async function send(userText) {
    if (!currentModel) {
      // Reached only when nothing is loaded and nothing is on disk either:
      // with `eullm serve` a downloaded model is selectable and swaps in on
      // the first request, so telling everyone to restart the engine was
      // wrong advice for the one command that does not need it.
      alert(
        "No model available.\n\nDownload one:\n  eullm pull gemma-4-12b\n\n" +
          "or start the engine with a file:\n  eullm run /path/to/model.gguf",
      );
      return;
    }
    // Snapshot + clear the pending media at send time so a fast re-attach
    // mid-stream cannot mix into the next turn. `media` is null for normal
    // text turns; `dataUrl` is for the preview only, `base64` is what
    // /api/chat consumes.
    const media = pendingMedia;
    const docs = pendingDocs
      .filter((d) => d.state === "ready")
      .map(({ name, text, kind, chars, tokens, parts }) => ({ name, text, kind, chars, tokens, parts }));
    clearAttachment();

    // The attachment stays with its turn, and every later turn re-sends it
    // (see toApiMessages): a follow-up question about the photo still sees
    // the photo. It used to be sent once and forgotten, and the next turn's
    // answer came from the model's memory of its own description.
    const userEntry = { role: "user", content: userText };
    if (media) userEntry.media = { base64: media.base64, kind: media.kind };
    if (docs.length) userEntry.documents = docs;
    history.push(userEntry);
    appendMessage("user", userText, media, docs, history.length - 1);
    // A new question: the page follows its answer, wherever the reader was.
    scrollToBottom(true);
    saveChat();
    await answer(userEntry);
  }

  // The answer to the conversation as it stands, whose last user turn is
  // `userEntry`: by send(), and again by Regenerate and by editing a
  // message, which first take the conversation back to that turn.
  async function answer(userEntry) {
    // An attachment whose own turn failed is not re-sent. When the failure
    // was the attachment's — a file the engine cannot decode, an image past
    // its token cap — sending it again would fail every turn after this one
    // as well. The model reads the note in its place; attaching the file
    // again sends it afresh.
    const markAttachmentFailed = () => {
      if (userEntry.media) userEntry.media.failed = true;
    };


    const { msg, contentEl, metaEl } = appendMessage("assistant", "", null, null, history.length);
    msg.classList.add("streaming");
    updateJumpButton();
    setSending(true);

    abortController = new AbortController();
    const t0 = performance.now();
    let assistantText = "";
    let thinkingText = "";
    let chunks = 0;
    let firstChunkAt = null;
    // The reasoning's own clock: from its first piece to the answer's first.
    let thinkStart = null;
    let thinkEnd = null;
    // null = folded by itself once the answer begins; a click makes it the
    // reader's choice for the rest of this answer.
    let thinkOpen = null;
    // The engine's own figures, from the last line of the stream.
    let final = null;
    let finishReason = null;

    const thinking = (full) =>
      /<think>(?![\s\S]*<\/think>)/.test(full) || /<\|channel>thought(?![\s\S]*<channel\|>)/.test(full);
    const thinkSeconds = () =>
      thinkStart == null ? null : ((thinkEnd ?? performance.now()) - thinkStart) / 1000;
    const paint = (ended = false) => {
      let full = withThinking(thinkingText, assistantText);
      // An answer cut off mid-reasoning shows its reasoning as finished.
      if (ended && thinking(full)) full += /<think>(?![\s\S]*<\/think>)/.test(full) ? "</think>" : "<channel|>";
      const fresh = document.createElement("div");
      fresh.innerHTML = renderContent(full, { open: thinkOpen, seconds: thinkSeconds() });
      repaintKeepingReasoning(contentEl, fresh);
    };
    msg.addEventListener("click", (e) => {
      const summary = e.target.closest("summary");
      if (!summary || !msg.contains(summary)) return;
      thinkOpen = !summary.parentElement.open;
    });
    // The reasoning's clock moves while no new piece comes.
    const ticker = setInterval(() => {
      if (thinkStart != null && thinkEnd == null) paint();
    }, 500);

    try {
      const messagesToSend = [];
      // One system message, at the start: many chat templates take no other.
      const lastAsk = [...history].reverse().find((m) => m.role === "user");
      const askText = typeof lastAsk?.content === "string" ? lastAsk.content : "";
      const fileTurn = settings.files && wantsFile(askText);
      const system = [settings.system, fileTurn ? FILE_INSTRUCTION : ""].filter(Boolean).join("\n\n");
      if (system) messagesToSend.push({ role: "system", content: system });
      messagesToSend.push(...toApiMessages(history));
      // A conversation still carrying attachments goes to /api/chat (Ollama
      // NDJSON, `images: [base64]` on each message that has one — image and
      // audio alike, the engine tells them apart by their bytes); a text-only
      // one to /v1/chat/completions (OpenAI SSE). For the same text both
      // render the same prompt.
      const ndjson = messagesToSend.some((m) => m.images);
      let requestBody = {
          model: currentModel,
          messages: messagesToSend,
          stream: true,
          temperature: settings.temperature,
          top_p: settings.topP,
          top_k: settings.topK,
          min_p: settings.minP,
          repeat_penalty: settings.repeatPenalty,
          ...(settings.seed != null ? { seed: settings.seed } : {}),
          // 0 = unlimited: omit the cap and let the server generate until
          // the model stops or the context window fills.
          ...(settings.maxTokens > 0 ? { max_tokens: settings.maxTokens } : {}),
          // Read by both endpoints. The attachment request used to leave it
          // out, so switching thinking off did nothing on a turn with a
          // picture in it.
          think: settings.think,
      };
      // A program building on the engine may add to the request (see
      // window.eullm.addRequestHook); a hook that fails is skipped.
      for (const hook of requestHooks) {
        try { requestBody = hook(requestBody, { chatId: currentChatId }) || requestBody; }
        catch (err) { console.warn("request hook:", err); }
      }
      const resp = await fetch(ndjson ? "/api/chat" : "/v1/chat/completions", withAuth({
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: abortController.signal,
        body: JSON.stringify(requestBody),
      }));

      if (!resp.ok) {
        const errText = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${errText.slice(0, 200)}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line) continue;
          // Two streaming formats live behind the same loop:
          //   * Ollama NDJSON (/api/chat, with attachments): one JSON object
          //     per line, no `data:` prefix; delta = `message.content`.
          //   * OpenAI SSE (/v1/chat/completions): `data: {...}` lines + a
          //     trailing `[DONE]`; delta = `choices[0].delta.content`.
          let payload, delta;
          if (ndjson) {
            payload = line;
          } else {
            if (!line.startsWith("data:")) continue;
            payload = line.slice(5).trim();
            if (payload === "[DONE]") continue;
          }
          try {
            const obj = JSON.parse(payload);
            // The backend emits `{"error": "..."}` as a stream line on a
            // failure (e.g. an undecodable image). Surface it instead of
            // ending silently with an empty "0 chunks" reply. A plain
            // `throw` here would be swallowed by the inner catch below, so
            // render it and bail out of send() directly (finally{} restores
            // the composer).
            if (obj.error) {
              contentEl.innerHTML =
                `<span style="color: var(--danger)">Error: ${escapeHtml(obj.error)}</span>`;
              metaEl.innerHTML = "";
              markAttachmentFailed();
              return;
            }
            // The last line carries the engine's counts: Ollama's
            // `eval_count`/`*_duration` (nanoseconds), or OpenAI's `usage`
            // with llama-server's `timings` (milliseconds).
            if (ndjson && obj.done) {
              final = {
                promptN: obj.prompt_eval_count, promptMs: obj.prompt_eval_duration / 1e6,
                outN: obj.eval_count, outMs: obj.eval_duration / 1e6,
                drafts: obj.draft_n, kept: obj.draft_n_accepted,
              };
              finishReason = obj.done_reason;
            } else if (!ndjson && obj.timings) {
              const t = obj.timings;
              final = {
                promptN: t.prompt_n, promptMs: t.prompt_ms, outN: t.predicted_n, outMs: t.predicted_ms,
                drafts: t.draft_n, kept: t.draft_n_accepted,
              };
            }
            if (!ndjson && obj.choices?.[0]?.finish_reason) finishReason = obj.choices[0].finish_reason;
            const d = obj.choices?.[0]?.delta;
            const thought = ndjson ? (obj.message?.thinking || "") : (d?.reasoning_content || "");
            delta = ndjson ? (obj.message?.content || "") : (d?.content || "");
            if (thought || delta) {
              const now = performance.now();
              if (firstChunkAt == null) firstChunkAt = now;
              thinkingText += thought;
              assistantText += delta;
              chunks++;
              const full = withThinking(thinkingText, assistantText);
              if (thinking(full)) {
                if (thinkStart == null) thinkStart = now;
              } else if (thinkStart != null && thinkEnd == null) {
                thinkEnd = now;
              }
              paint();
              const secs = (now - (firstChunkAt ?? t0)) / 1000;
              metaEl.innerHTML = thinkStart != null && thinkEnd == null
                ? `<span>Thinking</span>`
                : `<span>Writing</span><span>${chunks.toLocaleString()} tokens</span>${secs > 0.5 ? `<span>${(chunks / secs).toFixed(1)} tok/s</span>` : ""}`;
              scrollToBottom();
            }
          } catch (e) {
            console.warn("stream parse error:", e, payload);
          }
        }
      }

      if (thinkStart != null && thinkEnd == null) thinkEnd = performance.now();
      paint(true);
      // Tag the turn with the model that wrote it: after a mid-conversation
      // model switch, the send path uses this to tell the new model that the
      // earlier assistant turns are not its own words (see modelSwitchNotice).
      const reply = withThinking(thinkingText, assistantText);
      const answer = stripThink(reply) || reply;
      const meta = {
        final, finishReason, chunks,
        total: (performance.now() - t0) / 1000,
        firstToken: firstChunkAt == null ? null : (firstChunkAt - t0) / 1000,
      };
      history.push({ role: "assistant", content: answer, model: currentModel, meta });
      renderMeta(metaEl, { ...meta, answer });
      saveChat();
    } catch (err) {
      if (err.name === "AbortError") {
        metaEl.innerHTML = `<span class="meta-warn">Stopped</span>`;
      } else {
        contentEl.innerHTML = `<span style="color: var(--danger)">Error: ${escapeHtml(err.message)}</span>`;
        markAttachmentFailed();
        console.error(err);
      }
    } finally {
      clearInterval(ticker);
      msg.classList.remove("streaming");
      updateJumpButton();
      setSending(false);
      abortController = null;
      refreshTurnActions();
    }
  }


  // Under an answer: what the engine counted, when it said (an older engine
  // or an interrupted stream leaves only what the browser saw), and a copy
  // button for the answer without its reasoning.
  function renderMeta(metaEl, { final, finishReason, chunks, total, firstToken, answer }) {
    const rate = (n, ms) => (n > 0 && ms > 0 ? (n / (ms / 1000)) : null);
    const items = [];
    if (final && final.outN != null) {
      const out = rate(final.outN, final.outMs);
      items.push(`<span title="Answer tokens and writing speed"><b>${out != null ? out.toFixed(1) : "–"}</b> tok/s</span>`);
      items.push(`<span>${final.outN.toLocaleString()} tokens</span>`);
      const read = rate(final.promptN, final.promptMs);
      if (final.promptN != null) {
        items.push(`<span title="Prompt tokens read for this answer, and how fast">prompt ${final.promptN.toLocaleString()}${read != null ? ` · ${Math.round(read).toLocaleString()} tok/s` : ""}</span>`);
      }
      if (final.drafts > 0) {
        items.push(`<span title="MTP drafts the model kept">${Math.round((final.kept / final.drafts) * 100)}% drafts kept</span>`);
      }
    } else {
      items.push(`<span>${chunks.toLocaleString()} tokens</span>`);
    }
    if (firstToken != null) items.push(`<span title="Time to the first piece of the answer">first token ${firstToken.toFixed(2)} s</span>`);
    items.push(`<span title="From sending to the last token">${total.toFixed(1)} s</span>`);
    if (finishReason === "length") {
      items.push(`<span class="meta-warn" title="Raise the longest answer or the context size">cut at the length limit</span>`);
    }
    metaEl.innerHTML = `${items.join("")}<span class="meta-actions">
      <details class="export-menu meta-export">
        <summary class="meta-act" title="Save the answer as a file, word for word">Export</summary>
        <div class="export-pop" role="menu">
          <button type="button" role="menuitem" data-as="docx">Word (.docx)</button>
          <button type="button" role="menuitem" data-as="odt">LibreOffice (.odt)</button>
          <button type="button" role="menuitem" data-as="pdf">PDF</button>
          <button type="button" role="menuitem" data-as="md">Markdown</button>
        </div>
      </details><button type="button" class="meta-copy" title="Copy the answer">Copy</button></span>`;
    const menu = metaEl.querySelector(".meta-export");
    menu.querySelectorAll("[data-as]").forEach((b) =>
      b.addEventListener("click", () => exportAnswer(menu, answer, b.dataset.as)));
    const btn = metaEl.querySelector(".meta-copy");
    btn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(answer);
        btn.textContent = "Copied";
      } catch {
        btn.textContent = "Copy failed";
      }
      setTimeout(() => (btn.textContent = "Copy"), 1500);
    });
  }

  // An answer as a document: its text as the chat shows it, not written again
  // by the model, which changes words when asked for the same text in a file.
  // A line is a line in the chat, where Markdown would join it to the next;
  // a file the answer carries is read as text, or as code when it is not a
  // document.
  function answerDocument(answer) {
    const text = stripThink(answer).replace(
      /```file:([^\n`]+)\n([\s\S]*?)\n?```/g,
      (_, name, content) => (["docx", "odt", "pdf", "md"].includes(fileExt(name.trim()))
        ? content.replace(/^\s*---\n(?:\s*[^\n:]+:[^\n]*\n)+---\n/, "")
        : `\`\`\`\n${content}\n\`\`\``));
    const plain = (l) => !!l?.trim() && !/^\s|^(?:#|>|[-*+] |\d+[.)] |```)|\|/.test(l);
    const lines = text.split("\n");
    let fenced = false;
    return lines.map((l, i) => {
      if (/^\s*```/.test(l)) fenced = !fenced;
      return !fenced && plain(l) && plain(lines[i + 1]) ? `${l}\n` : l;
    }).join("\n");
  }

  async function exportAnswer(menu, answer, ext) {
    const button = menu.querySelector("summary");
    menu.open = false;
    const stamp = new Date().toISOString().slice(0, 10);
    const name = `${fileSlug(chatTitle(chatTurns()))}-${stamp}.${ext}`;
    try {
      const content = ext === "md" ? stripThink(answer) : answerDocument(answer);
      await downloadFile({ name, content }, ext, true);
      button.textContent = "Export";
      button.title = "Save the answer as a file, word for word";
    } catch (err) {
      button.textContent = "Export failed";
      button.title = err.message;
    }
  }

  function canSend() {
    if (pendingDocs.some((d) => d.state === "reading")) return false;
    return !!(els.input.value.trim() || pendingMedia || pendingDocs.some((d) => d.state === "ready"));
  }

  function setSending(busy) {
    els.sendBtn.disabled = busy || !canSend();
    els.input.disabled = busy;
    els.attachBtn.disabled = busy;
    els.stopBtn.hidden = !busy;
    els.sendBtn.hidden = busy;
    if (!busy) els.input.focus();
  }

  // ── Input UX ──────────────────────────────────────────────────────────
  function autoresize() {
    els.input.style.height = "auto";
    els.input.style.height = Math.min(els.input.scrollHeight, 200) + "px";
    els.sendBtn.disabled = !canSend();
  }

  els.input.addEventListener("input", autoresize);
  els.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      els.form.requestSubmit();
    }
  });

  // ── Attachment handling ───────────────────────────────────────────────
  // The 📎 button opens the hidden file picker; the chosen image OR audio
  // file is read as a data URL, the base64 payload is stripped off the
  // `data:...;base64,` prefix for the backend, and a preview bar appears
  // above the textarea (thumbnail for images, a mini player for audio)
  // until the user sends or removes it.
  function clearMedia() {
    pendingMedia = null;
    els.imageInput.value = "";
    els.attachmentThumb.removeAttribute("src");
    els.attachmentThumb.hidden = true;
    els.attachmentAudio.removeAttribute("src");
    els.attachmentAudio.hidden = true;
    els.attachmentName.textContent = "";
    renderPendingDocs();
  }

  function clearAttachment() {
    pendingDocs = [];
    clearMedia();
  }

  // The attachment bar: the image or audio, if any, and a chip per document.
  function renderPendingDocs() {
    els.docChips.innerHTML = "";
    for (const d of pendingDocs) {
      const chip = document.createElement("span");
      chip.className = `doc-chip ${d.state}`;
      chip.innerHTML = `<span aria-hidden="true">📄</span><span class="doc-name"></span><span class="doc-facts"></span><button type="button" aria-label="Remove">×</button>`;
      chip.querySelector(".doc-name").textContent = d.name;
      chip.querySelector(".doc-facts").textContent =
        d.state === "reading" ? "reading" : d.state === "failed" ? d.error : documentFacts(d);
      chip.title = d.state === "failed" ? `${d.name}: ${d.error}` : d.name;
      chip.querySelector("button").addEventListener("click", () => {
        pendingDocs = pendingDocs.filter((x) => x !== d);
        d.cancelled = true;
        renderPendingDocs();
      });
      els.docChips.appendChild(chip);
    }
    els.attachmentRemove.hidden = !pendingMedia;
    els.attachmentBar.hidden = !pendingMedia && !pendingDocs.length;
    els.sendBtn.disabled = !!abortController || !canSend();
  }

  // A document's text, read by the engine. The chip shows it being read;
  // Send waits until every document is read or has failed.
  async function attachDocument(file) {
    const doc = { id: Math.random().toString(36).slice(2), name: file.name, state: "reading" };
    pendingDocs.push(doc);
    renderPendingDocs();
    try {
      const r = await fetch(`/api/documents/extract?name=${encodeURIComponent(file.name)}`, withAuth({
        method: "POST",
        headers: { "Content-Type": file.type || "application/octet-stream" },
        body: file,
      }));
      const body = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(body.error || `HTTP ${r.status}`);
      Object.assign(doc, {
        state: "ready", text: body.text, kind: body.kind, chars: body.chars,
        tokens: body.tokens, parts: body.parts,
      });
    } catch (err) {
      Object.assign(doc, { state: "failed", error: err.message });
    }
    if (!doc.cancelled) renderPendingDocs();
  }

  // llama.cpp's mtmd decodes images via stb_image, which only handles
  // jpg / png / bmp / gif. WebP, AVIF and HEIC reach the server as
  // "failed to decode image bytes" and the model then hallucinates. We
  // transparently re-encode anything outside this set to PNG in-browser.
  const MTMD_SAFE_IMAGE = new Set(["image/jpeg", "image/png", "image/bmp", "image/gif"]);

  // mtmd decodes audio through miniaudio, which handles wav / mp3 / flac and
  // nothing else. A WhatsApp voice note is Ogg/Opus, so it reached the server
  // as undecodable bytes. Browsers can decode Opus, so the same trick used for
  // images applies: re-encode locally to something the engine reads.
  const MTMD_SAFE_AUDIO = new Set([
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/mpeg",
    "audio/mp3",
    "audio/flac",
    "audio/x-flac",
  ]);

  // 16 kHz mono is what speech encoders resample to anyway, and it keeps an
  // uncompressed WAV small enough to base64 into a JSON body: one minute is
  // about 1.9 MB rather than the 10 MB a 44.1 kHz stereo copy would cost.
  const WAV_RATE = 16000;

  /// Decode any audio the browser understands and re-encode it as 16-bit PCM
  /// mono WAV. Rejects when the browser itself cannot decode the source.
  const convertAudioToWav = async (arrayBuffer) => {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) throw new Error("no audio support");
    const decoded = await new Ctx().decodeAudioData(arrayBuffer);
    const frames = Math.ceil(decoded.duration * WAV_RATE);
    const off = new OfflineAudioContext(1, frames, WAV_RATE);
    const src = off.createBufferSource();
    src.buffer = decoded;
    src.connect(off.destination);
    src.start();
    const mono = (await off.startRendering()).getChannelData(0);

    const bytes = new ArrayBuffer(44 + mono.length * 2);
    const view = new DataView(bytes);
    const ascii = (at, s) => {
      for (let i = 0; i < s.length; i++) view.setUint8(at + i, s.charCodeAt(i));
    };
    ascii(0, "RIFF");
    view.setUint32(4, 36 + mono.length * 2, true);
    ascii(8, "WAVEfmt ");
    view.setUint32(16, 16, true); // PCM header size
    view.setUint16(20, 1, true); // format: PCM
    view.setUint16(22, 1, true); // channels
    view.setUint32(24, WAV_RATE, true);
    view.setUint32(28, WAV_RATE * 2, true); // byte rate
    view.setUint16(32, 2, true); // block align
    view.setUint16(34, 16, true); // bits per sample
    ascii(36, "data");
    view.setUint32(40, mono.length * 2, true);
    for (let i = 0; i < mono.length; i++) {
      const s = Math.max(-1, Math.min(1, mono[i]));
      view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }

    let binary = "";
    const raw = new Uint8Array(bytes);
    for (let i = 0; i < raw.length; i += 0x8000) {
      binary += String.fromCharCode.apply(null, raw.subarray(i, i + 0x8000));
    }
    return `data:audio/wav;base64,${btoa(binary)}`;
  };

  const fileToArrayBuffer = (file) =>
    new Promise((resolve, reject) => {
      const r = new FileReader();
      r.onload = () => resolve(r.result);
      r.onerror = () => reject(new Error("read failed"));
      r.readAsArrayBuffer(file);
    });

  const fileToDataUrl = (file) =>
    new Promise((resolve, reject) => {
      const r = new FileReader();
      r.onload = () => resolve(r.result);
      r.onerror = () => reject(new Error("read failed"));
      r.readAsDataURL(file);
    });

  // Re-encode an unsupported image to PNG via a canvas. Resolves to a PNG
  // data URL. Rejects if the browser itself can't decode the source (HEIC
  // on most desktops) — caught below with an actionable message.
  const convertImageToPng = (dataUrl) =>
    new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const canvas = document.createElement("canvas");
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        canvas.getContext("2d").drawImage(img, 0, 0);
        resolve(canvas.toDataURL("image/png"));
      };
      img.onerror = () => reject(new Error("decode failed"));
      img.src = dataUrl;
    });

  els.attachBtn.addEventListener("click", () => els.imageInput.click());
  els.imageInput.addEventListener("change", async () => {
    const files = [...(els.imageInput.files || [])];
    els.imageInput.value = "";
    // Documents, as many as chosen; of images and audio, one per message
    // (the first chosen), as the models take them.
    let mediaFile = null;
    for (const f of files) {
      const isMedia = f.type.startsWith("image/") || f.type.startsWith("audio/");
      if (!isMedia) attachDocument(f);
      else if (!mediaFile) mediaFile = f;
    }
    if (mediaFile) await attachMedia(mediaFile);
  });

  async function attachMedia(file) {
    const kind = file.type.startsWith("image/") ? "image" : "audio";
    try {
      let dataUrl = await fileToDataUrl(file);
      if (kind === "image" && !MTMD_SAFE_IMAGE.has(file.type)) {
        // WebP / AVIF / HEIC … → normalise to PNG so mtmd can decode it.
        dataUrl = await convertImageToPng(dataUrl);
      } else if (kind === "audio" && !MTMD_SAFE_AUDIO.has(file.type)) {
        // Ogg/Opus (WhatsApp), M4A, WebM … → 16 kHz mono WAV.
        dataUrl = await convertAudioToWav(await fileToArrayBuffer(file));
      }
      const comma = dataUrl.indexOf(",");
      const base64 = comma >= 0 ? dataUrl.slice(comma + 1) : dataUrl;
      pendingMedia = { dataUrl, base64, kind, name: file.name };
      if (kind === "image") {
        els.attachmentThumb.src = dataUrl;
        els.attachmentThumb.hidden = false;
        els.attachmentAudio.hidden = true;
      } else {
        els.attachmentAudio.src = dataUrl;
        els.attachmentAudio.hidden = false;
        els.attachmentThumb.hidden = true;
      }
      els.attachmentName.textContent =
        kind === "audio" ? `🎵 ${file.name}` : file.name;
      renderPendingDocs();
    } catch {
      alert(
        kind === "audio"
          ? "Could not read this audio. The engine accepts wav, mp3 and flac; " +
            "anything else is converted here first, and this browser could not " +
            "decode it. Convert it yourself, e.g. ffmpeg -i in.ogg out.wav"
          : "Could not read this file. If it's a HEIC/HEIF photo, convert it to " +
            "JPG or PNG first — the engine accepts jpg/png/bmp/gif/webp.",
      );
    }
  }
  els.attachmentRemove.addEventListener("click", clearMedia);

  // Files dropped on the chat attach as the button would.
  for (const zone of [els.messages, els.form]) {
    zone.addEventListener("dragover", (e) => {
      if ([...(e.dataTransfer?.types || [])].includes("Files")) e.preventDefault();
    });
    zone.addEventListener("drop", async (e) => {
      const files = [...(e.dataTransfer?.files || [])];
      if (!files.length || abortController) return;
      e.preventDefault();
      let mediaFile = null;
      for (const f of files) {
        const isMedia = f.type.startsWith("image/") || f.type.startsWith("audio/");
        if (!isMedia) attachDocument(f);
        else if (!mediaFile) mediaFile = f;
      }
      if (mediaFile) await attachMedia(mediaFile);
    });
  }

  els.form.addEventListener("submit", (e) => {
    e.preventDefault();
    const txt = els.input.value.trim();
    // An image-only turn is allowed (the model falls back to its default
    // "describe this image" behaviour); a fully empty submit is not.
    if (!canSend()) return;
    els.input.value = "";
    autoresize();
    send(txt);
  });

  els.stopBtn.addEventListener("click", () => abortController?.abort());

  els.clearBtn.addEventListener("click", () => {
    if (!history.length) return;
    if (!confirm("Delete this chat? It is removed from this browser.")) return;
    deleteChat(currentChatId);
  });

  els.modelSelect.addEventListener("change", (e) => {
    const previous = currentModel;
    currentModel = e.target.value;
    if (!previous || previous === currentModel || !history.length) return;

    // A mid-conversation model switch keeps the history — but the new model
    // would read the previous model's turns as its own words and stay in
    // character (observed live: gemma-4 introduced itself as Qwen "to be
    // consistent with my previous answer"). Record the switch ONCE, as a
    // system turn *at this point in the history*: the new model sees a past
    // event it can act on, nothing is repeated on later prompts, and the
    // history before the switch stays byte-identical for prefix KV reuse.
    // Deliberately a narrow exception to the no-automatic-injections rule
    // (see the `system` setting's comment): it exists only at a switch
    // point, states facts about turn authorship, and carries no style or
    // formatting instructions.
    //
    // Flipping the dropdown without sending anything coalesces: the pending
    // note is updated in place, and removed entirely if the user returns to
    // the model the conversation was already on.
    const last = history[history.length - 1];
    const pendingSwitch = last?.switchFrom ? history.pop() : null;
    const from = pendingSwitch ? pendingSwitch.switchFrom : previous;
    const lastNote = els.messages.querySelector(".model-switch-note:last-child");
    if (pendingSwitch && lastNote) lastNote.remove();
    if (from === currentModel) return; // switched back — nothing changed

    history.push({
      role: "system",
      content:
        `The assistant model changed at this point in the conversation: the replies above ` +
        `were written by ${from}, and from here on the assistant is ${currentModel}. ` +
        `${currentModel}, answer as yourself — your own identity, knowledge and style. Do ` +
        `not claim the previous model's identity, and feel free to differ from its answers.`,
      switchFrom: from,
    });

    const note = document.createElement("div");
    note.className = "model-switch-note";
    note.textContent = `— model changed: ${from} → ${currentModel} —`;
    els.messages.appendChild(note);
    els.messages.scrollTop = els.messages.scrollHeight;
    saveChat();
  });

  // ── Parameters panel ─────────────────────────────────────────────────
  // Every change applies to the next message and is kept in this browser.
  const sliders = [
    { id: "settings-temp", key: "temperature", digits: 2 },
    { id: "settings-top-p", key: "topP", digits: 2 },
    { id: "settings-top-k", key: "topK", digits: 0 },
    { id: "settings-min-p", key: "minP", digits: 2 },
    { id: "settings-repeat", key: "repeatPenalty", digits: 2 },
  ].map((s) => ({ ...s, input: $(s.id), out: $(`${s.id}-val`) }));

  function showSettings() {
    for (const s of sliders) {
      s.input.value = settings[s.key];
      s.out.textContent = Number(settings[s.key]).toFixed(s.digits);
      s.input.closest(".slider")?.classList.toggle("changed", settings[s.key] !== DEFAULT_SETTINGS[s.key]);
    }
    els.settingsSystem.value = settings.system;
    els.settingsMaxTokens.value = settings.maxTokens;
    els.settingsSeed.value = settings.seed ?? "";
    els.settingsThink.checked = settings.think;
    els.settingsMath.checked = settings.math;
    els.settingsFiles.checked = settings.files;
  }

  for (const s of sliders) {
    s.input.addEventListener("input", () => {
      settings[s.key] = s.digits ? parseFloat(s.input.value) : parseInt(s.input.value, 10);
      s.out.textContent = Number(settings[s.key]).toFixed(s.digits);
      s.input.closest(".slider")?.classList.toggle("changed", settings[s.key] !== DEFAULT_SETTINGS[s.key]);
      saveSettings();
    });
  }
  els.settingsSystem.addEventListener("input", () => { settings.system = els.settingsSystem.value.trim(); saveSettings(); });
  els.settingsMaxTokens.addEventListener("input", () => { settings.maxTokens = Math.max(0, parseInt(els.settingsMaxTokens.value, 10) || 0); saveSettings(); });
  els.settingsSeed.addEventListener("input", () => {
    const v = parseInt(els.settingsSeed.value, 10);
    settings.seed = Number.isInteger(v) && v >= 0 ? v : null;
    saveSettings();
  });
  els.settingsThink.addEventListener("change", () => { settings.think = els.settingsThink.checked; saveSettings(); });
  els.settingsFiles.addEventListener("change", () => { settings.files = els.settingsFiles.checked; saveSettings(); });
  els.settingsMath.addEventListener("change", () => {
    settings.math = els.settingsMath.checked;
    saveSettings();
    // Re-render the last assistant turn so the math toggle takes effect immediately.
    const lastAssistant = els.messages.querySelector(".msg.assistant:last-child .msg-content");
    const lastTurn = history[history.length - 1];
    if (lastAssistant && lastTurn?.role === "assistant") lastAssistant.innerHTML = renderContent(lastTurn.content);
  });
  els.paramsReset.addEventListener("click", () => {
    Object.assign(settings, DEFAULT_SETTINGS);
    saveSettings();
    showSettings();
  });

  function toggleParams(open) {
    // The drawer starts under the top bar, whose height depends on the width.
    const bar = document.querySelector(".topbar");
    if (bar) document.documentElement.style.setProperty("--topbar-h", `${bar.offsetHeight}px`);
    els.params.hidden = !open;
    els.settingsBtn.setAttribute("aria-expanded", String(open));
    els.settingsBtn.classList.toggle("active", open);
    document.body.classList.toggle("params-open", open);
    if (open) { showSettings(); els.paramsClose.focus({ preventScroll: true }); }
  }
  els.settingsBtn.addEventListener("click", () => toggleParams(els.params.hidden));
  els.paramsClose.addEventListener("click", () => { toggleParams(false); els.settingsBtn.focus(); });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !els.params.hidden && !document.querySelector("dialog[open]")) {
      toggleParams(false);
      els.settingsBtn.focus();
    }
  });

  // ── Pages ────────────────────────────────────────────────────────────
  // One page at a time beside the sidebar: the chat, the Model hub, the
  // Monitor or About. Monitor and About listen for `eullm:view` to start and
  // stop their own reading.
  const VIEWS = {
    chat: { title: "Chat", nodes: () => [els.messages, els.form] },
    hub: { title: "Model hub", nodes: () => [$("hub")] },
    monitor: { title: "Monitor", nodes: () => [$("monitor")] },
    about: { title: "About", nodes: () => [$("about")] },
  };
  let currentView = "chat";

  function showView(name) {
    if (!VIEWS[name]) name = "chat";
    currentView = name;
    for (const [key, view] of Object.entries(VIEWS)) {
      for (const node of view.nodes()) if (node) node.hidden = key !== name;
    }
    document.querySelectorAll(".side-item").forEach((b) => {
      const on = b.dataset.view === name;
      b.classList.toggle("active", on);
      if (on) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
    });
    els.viewTitle.textContent = VIEWS[name].title;
    document.dispatchEvent(new CustomEvent("eullm:view", { detail: name }));
    if (name === "hub") openHub();
    if (name === "chat") els.input.focus({ preventScroll: true });
    toggleSidebar(false);
  }

  document.querySelectorAll(".side-item").forEach((b) =>
    b.addEventListener("click", () => showView(b.dataset.view)));

  // For a program that builds on the engine and adds a script of its own
  // (/eullm-ui/extension.js, empty in eullm itself): a page beside Chat,
  // Model hub, Monitor and About, the headers the page's own requests
  // need, and where chats are kept (see "Where chats are kept" below).
  // Nothing else of this page is promised to stay as it is.
  window.eullm = Object.freeze({
    // fn(body, {chatId}) → the body to send, for every chat request.
    addRequestHook(fn) {
      if (typeof fn !== "function") return false;
      requestHooks.push(fn);
      return true;
    },
    setChatStore(store) {
      const needed = ["list", "get", "put", "remove"];
      if (!store || needed.some((k) => typeof store[k] !== "function")) return false;
      chatStore = store;
      searchResults = null;
      els.chatSearch.value = "";
      els.composerHint.textContent = store.describe || "";
      if (history.length) newChat();
      reloadChats();
      return true;
    },
    // The chats this browser keeps, to move them into another store.
    browserChats: () => readBrowserChats(),
    clearBrowserChats: () => browserStore.clear(),
    addView({ name, title, icon = "", node }) {
      if (!name || VIEWS[name] || !(node instanceof HTMLElement)) return false;
      VIEWS[name] = { title, nodes: () => [node] };
      node.hidden = true;
      $("about").after(node);
      const button = document.createElement("button");
      button.type = "button";
      button.className = "side-item";
      button.dataset.view = name;
      button.innerHTML = `${icon}<span></span>`;
      button.querySelector("span").textContent = title;
      button.addEventListener("click", () => showView(name));
      $("about-btn").after(button);
      return true;
    },
    showView: (name) => showView(name),
    headers: () => ({ ...(withAuth().headers || {}) }),
  });

  // On a narrow screen the sidebar slides in over the page.
  function toggleSidebar(open) {
    document.body.classList.toggle("side-open", open);
    els.scrim.hidden = !open;
    els.menuBtn.setAttribute("aria-expanded", String(open));
  }
  els.menuBtn.addEventListener("click", () => toggleSidebar(!document.body.classList.contains("side-open")));
  els.scrim.addEventListener("click", () => toggleSidebar(false));

  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || document.querySelector("dialog[open]") || !els.params.hidden) return;
    if (document.body.classList.contains("side-open")) toggleSidebar(false);
    else if (currentView !== "chat") showView("chat");
  });

  // ── Where chats are kept ─────────────────────────────────────────────
  // In this browser by default: each chat's turns in localStorage, on this
  // browser alone, never sent anywhere. A program building on the engine
  // may keep them elsewhere instead (window.eullm.setChatStore: on its
  // server, for the person signed in). A store has
  //   list()       → [{id, title, model, updated}], newest first
  //   get(id)      → {id, title, model, updated, turns} or null
  //   put(chat)    → kept
  //   remove(id)   → gone
  //   search(q)    → [{id, title, model, updated, hit}] (optional)
  //   describe     → the line under the composer
  // all of them returning promises. An attachment is not kept (it would
  // fill the storage): a chat reopened tells the model the attachment is
  // gone, as a long chat already does. A document's text is kept, unless
  // this browser's storage has no room for it.
  const requestHooks = [];
  const CHATS_STORAGE = "eullm.chats";
  const MAX_CHATS = 50;
  // localStorage holds about 5 MB per site: past this, a chat keeps its
  // documents' names and not their text.
  const LOCAL_DOCUMENT_CHARS = 400_000;

  function readBrowserChats() {
    try {
      const saved = JSON.parse(localStorage.getItem(CHATS_STORAGE) || "[]");
      if (Array.isArray(saved)) return saved.filter((c) => c && c.id && Array.isArray(c.turns));
    } catch {}
    return [];
  }

  const browserStore = (() => {
    let all = readBrowserChats();
    const write = () => {
      // A full storage drops the oldest chats until the rest fit.
      for (;;) {
        try {
          localStorage.setItem(CHATS_STORAGE, JSON.stringify(all));
          return;
        } catch {
          if (all.length <= 1) return;
          all.pop();
        }
      }
    };
    const summary = ({ id, title, model, updated }) => ({ id, title, model, updated });
    const lighten = (chat) => {
      const chars = chat.turns.reduce(
        (n, t) => n + (t.documents || []).reduce((m, d) => m + (d.text ? d.text.length : 0), 0), 0);
      if (chars <= LOCAL_DOCUMENT_CHARS) return chat;
      return {
        ...chat,
        turns: chat.turns.map((t) => t.documents
          ? { ...t, documents: t.documents.map(({ text, ...rest }) => rest) }
          : t),
      };
    };
    return {
      describe: "Chats are kept in this browser only. The bin deletes this one.",
      async list() { return all.map(summary); },
      async get(id) { return all.find((c) => c.id === id) || null; },
      async put(chat) {
        all = [lighten(chat), ...all.filter((c) => c.id !== chat.id)].slice(0, MAX_CHATS);
        write();
      },
      async remove(id) { all = all.filter((c) => c.id !== id); write(); },
      async search(q) {
        const needle = q.toLowerCase();
        const out = [];
        for (const c of all) {
          if (c.title.toLowerCase().includes(needle)) { out.push({ ...summary(c), hit: "" }); continue; }
          const turn = c.turns.find((t) => typeof t.content === "string" && t.content.toLowerCase().includes(needle));
          if (turn) out.push({ ...summary(c), hit: snippet(turn.content, needle) });
        }
        return out;
      },
      clear() { all = []; write(); },
    };
  })();

  // A few words around the first match, for a search result.
  function snippet(text, needle) {
    const at = text.toLowerCase().indexOf(needle);
    if (at < 0) return "";
    const start = Math.max(0, at - 30);
    const line = text.slice(start, at + needle.length + 50).replace(/\s+/g, " ").trim();
    return `${start > 0 ? "…" : ""}${line}…`;
  }

  let chatStore = browserStore;
  let chats = []; // summaries, newest first
  let currentChatId = null;
  let searchResults = null; // null: no search; else the matches

  function storeFailed(err) {
    console.warn("chat store:", err);
    els.composerHint.textContent = "This chat could not be saved: " + (err?.message || err);
  }

  async function reloadChats() {
    try {
      chats = (await chatStore.list()) || [];
    } catch (err) {
      chats = [];
      storeFailed(err);
    }
    renderChatList();
  }

  function chatTitle(turns) {
    const first = turns.find((t) => t.role === "user" && t.content.trim());
    if (!first) {
      const doc = turns.find((t) => t.role === "user" && t.documents?.length);
      return doc ? doc.documents[0].name : "New chat";
    }
    const line = first.content.trim().split("\n")[0];
    return line.length > 60 ? `${line.slice(0, 57)}…` : line;
  }

  function chatTurns() {
    return history.map((t) => {
      const kept = { role: t.role, content: t.content };
      if (t.model) kept.model = t.model;
      if (t.meta) kept.meta = t.meta;
      if (t.switchFrom) kept.switchFrom = t.switchFrom;
      if (t.media) kept.media = { kind: t.media.kind, failed: true };
      if (t.documents) kept.documents = t.documents.map((d) => ({ ...d }));
      return kept;
    });
  }

  function saveChat() {
    if (!history.length) return;
    if (!currentChatId) currentChatId = `c${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
    const turns = chatTurns();
    const chat = { id: currentChatId, title: chatTitle(turns), model: currentModel, updated: Date.now(), turns };
    const { id, title, model, updated } = chat;
    chats = [{ id, title, model, updated }, ...chats.filter((c) => c.id !== currentChatId)];
    if (chatStore === browserStore) chats = chats.slice(0, MAX_CHATS);
    els.composerHint.textContent = chatStore.describe || "";
    Promise.resolve()
      .then(() => chatStore.put(chat))
      .catch(storeFailed);
    renderChatList();
  }

  function renderChatList() {
    els.chatList.innerHTML = "";
    const list = searchResults ?? chats;
    if (!list.length) {
      const li = document.createElement("li");
      li.className = "chat-empty";
      li.textContent = searchResults ? "No chat matches" : "No chats yet";
      els.chatList.appendChild(li);
      return;
    }
    for (const c of list) {
      const li = document.createElement("li");
      li.className = "chat-item" + (c.id === currentChatId ? " active" : "");
      const open = document.createElement("button");
      open.type = "button";
      open.className = "chat-open";
      open.textContent = c.title;
      if (c.hit) {
        const hit = document.createElement("span");
        hit.className = "chat-hit";
        hit.textContent = c.hit;
        open.appendChild(hit);
      }
      open.title = `${c.title}\n${c.model || ""} · ${new Date(c.updated).toLocaleString()}`;
      if (c.id === currentChatId) open.setAttribute("aria-current", "true");
      open.addEventListener("click", () => openChat(c.id));
      const del = document.createElement("button");
      del.type = "button";
      del.className = "chat-del";
      del.setAttribute("aria-label", `Delete chat: ${c.title}`);
      del.title = "Delete this chat";
      del.textContent = "×";
      del.addEventListener("click", (e) => {
        e.stopPropagation();
        if (confirm(`Delete "${c.title}"? It cannot be recovered.`)) deleteChat(c.id);
      });
      li.append(open, del);
      els.chatList.appendChild(li);
    }
  }

  // Search: titles and text, as the store finds them.
  let searchSeqChats = 0;
  let chatSearchTimer = null;
  els.chatSearch.addEventListener("input", () => {
    clearTimeout(chatSearchTimer);
    chatSearchTimer = setTimeout(async () => {
      const q = els.chatSearch.value.trim();
      const seq = ++searchSeqChats;
      if (!q) {
        searchResults = null;
      } else if (chatStore.search) {
        try {
          const found = await chatStore.search(q);
          if (seq !== searchSeqChats) return;
          searchResults = found || [];
        } catch (err) {
          storeFailed(err);
          return;
        }
      } else {
        const needle = q.toLowerCase();
        searchResults = chats.filter((c) => c.title.toLowerCase().includes(needle));
      }
      renderChatList();
    }, 200);
  });
  els.chatSearch.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && els.chatSearch.value) {
      e.stopPropagation();
      els.chatSearch.value = "";
      els.chatSearch.dispatchEvent(new Event("input"));
    }
  });

  function resetChat() {
    abortController?.abort();
    history.length = 0;
    currentChatId = null;
    clearAttachment();
    els.messages.innerHTML = WELCOME_HTML;
    updateStatus(loadedModelEntry());
    document.dispatchEvent(new CustomEvent("eullm:chat", { detail: { id: null } }));
  }

  function newChat() {
    resetChat();
    renderChatList();
    showView("chat");
  }

  async function deleteChat(id) {
    chats = chats.filter((c) => c.id !== id);
    if (searchResults) searchResults = searchResults.filter((c) => c.id !== id);
    if (id === currentChatId) resetChat();
    renderChatList();
    try {
      await chatStore.remove(id);
    } catch (err) {
      storeFailed(err);
    }
  }

  async function openChat(id) {
    let chat;
    try {
      chat = await chatStore.get(id);
    } catch (err) {
      storeFailed(err);
      return;
    }
    if (!chat) return;
    showChat(chat);
  }

  function showChat(chat) {
    resetChat();
    currentChatId = chat.id;
    dismissWelcome();
    for (const t of chat.turns) {
      const turn = { ...t };
      history.push(turn);
      if (t.switchFrom) {
        const note = document.createElement("div");
        note.className = "model-switch-note";
        const to = t.content.match(/from here on the assistant is (.+?)\. /)?.[1] || "another model";
        note.textContent = `— model changed: ${t.switchFrom} → ${to} —`;
        els.messages.appendChild(note);
        continue;
      }
      if (t.role === "system") continue;
      const { metaEl } = appendMessage(
        t.role, t.content, t.media ? { kind: "missing", label: t.media.kind } : null,
        t.documents || null, history.length - 1);
      if (t.role === "assistant" && t.meta) renderMeta(metaEl, { ...t.meta, answer: t.content });
      else if (t.role === "assistant" && t.model) metaEl.innerHTML = `<span>${escapeHtml(t.model)}</span>`;
    }
    // The chat goes on with the model it was on, when that model is offered.
    if (chat.model && [...els.modelSelect.options].some((o) => o.value === chat.model && !o.disabled)) {
      currentModel = chat.model;
      els.modelSelect.value = chat.model;
    }
    refreshTurnActions();
    renderChatList();
    showView("chat");
    scrollToBottom(true);
    document.dispatchEvent(new CustomEvent("eullm:chat", { detail: { id: chat.id, chat } }));
  }

  // ── Export and import ────────────────────────────────────────────────
  function download(name, type, text) {
    const url = URL.createObjectURL(new Blob([text], { type }));
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function fileSlug(title) {
    return (title || "chat").normalize("NFKD").replace(/[^\w\s-]/g, "").trim().replace(/\s+/g, "-").slice(0, 60) || "chat";
  }

  function chatMarkdown(title, turns) {
    const lines = [`# ${title}`, ""];
    for (const t of turns) {
      if (t.role === "system") continue;
      const who = t.role === "user" ? "You" : `Assistant${t.model ? ` (${t.model})` : ""}`;
      lines.push(`## ${who}`, "");
      for (const d of t.documents || []) lines.push(`> 📄 ${d.name}`, "");
      if (t.media) lines.push(`> ${t.media.kind === "audio" ? "🎵 audio" : "🖼 image"} attached`, "");
      lines.push(stripThink(t.content) || t.content, "");
    }
    return lines.join("\n");
  }

  els.exportMenu.querySelectorAll("[data-format]").forEach((b) =>
    b.addEventListener("click", () => {
      els.exportMenu.open = false;
      if (!history.length) return;
      const turns = chatTurns();
      const title = chatTitle(turns);
      const stamp = new Date().toISOString().slice(0, 10);
      if (b.dataset.format === "md") {
        download(`${fileSlug(title)}-${stamp}.md`, "text/markdown", chatMarkdown(title, turns));
      } else {
        const chat = { eullm_chat: 1, title, model: currentModel, exported: new Date().toISOString(), turns };
        download(`${fileSlug(title)}-${stamp}.json`, "application/json", JSON.stringify(chat, null, 2));
      }
    }));
  document.addEventListener("click", (e) => {
    document.querySelectorAll(".export-menu[open]").forEach((menu) => {
      if (!menu.contains(e.target)) menu.open = false;
    });
  });

  els.importBtn.addEventListener("click", () => els.importInput.click());
  els.importInput.addEventListener("change", async () => {
    const file = els.importInput.files?.[0];
    els.importInput.value = "";
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      if (!data || !Array.isArray(data.turns)) throw new Error("this is not a chat exported from EuLLM");
      const turns = data.turns
        .filter((t) => t && ["user", "assistant", "system"].includes(t.role) && typeof t.content === "string")
        .map((t) => {
          const kept = { role: t.role, content: t.content };
          if (typeof t.model === "string") kept.model = t.model;
          if (t.meta && typeof t.meta === "object") kept.meta = t.meta;
          if (typeof t.switchFrom === "string") kept.switchFrom = t.switchFrom;
          if (t.media) kept.media = { kind: t.media.kind === "audio" ? "audio" : "image", failed: true };
          if (Array.isArray(t.documents)) {
            kept.documents = t.documents
              .filter((d) => d && typeof d.name === "string")
              .map((d) => ({
                name: d.name, kind: String(d.kind || ""), text: typeof d.text === "string" ? d.text : "",
                chars: d.chars, tokens: d.tokens, parts: d.parts,
              }));
          }
          return kept;
        });
      if (!turns.length) throw new Error("the chat has no messages");
      const chat = {
        id: `c${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`,
        title: typeof data.title === "string" && data.title.trim() ? data.title.trim().slice(0, 80) : chatTitle(turns),
        model: typeof data.model === "string" ? data.model : "",
        updated: Date.now(),
        turns,
      };
      await chatStore.put(chat);
      const { id, title, model, updated } = chat;
      chats = [{ id, title, model, updated }, ...chats];
      showChat(chat);
    } catch (err) {
      alert(`Could not import this file: ${err.message}`);
    }
  });

  els.newChat.addEventListener("click", newChat);

  // Welcome-screen suggestion buttons
  document.addEventListener("click", (e) => {
    if (e.target.classList?.contains("suggest")) {
      els.input.value = e.target.textContent;
      autoresize();
      els.input.focus();
    }
  });

  // ── Model catalog ─────────────────────────────────────────────────────
  //
  // Everything here talks to the engine, never to huggingface.co: the browser
  // making the Hub call directly would hand the viewer's address to the Hub,
  // put a second host outside EULLM_WEB_ALLOWED_DOMAINS, and stop working on
  // the machine that needs this most — an HPC login node, where the engine
  // has a route out and the browser does not.

  const catalogEls = {
    body: $("hub-body"),
    sort: $("catalog-sort"),
    search: $("catalog-search"),
    results: $("catalog-results"),
    detail: $("catalog-detail"),
    direct: $("catalog-direct"),
    directInput: $("catalog-direct-input"),
  };

  const humanBytes = (n) => {
    if (!n) return "—";
    const gib = n / 1024 ** 3;
    return gib >= 1 ? `${gib.toFixed(1)} GB` : `${Math.round(n / 1024 ** 2)} MB`;
  };
  const humanCount = (n) =>
    n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${Math.round(n / 1e3)}k` : String(n);

  // What each verdict means, in words. A colour alone is not readable to
  // everyone, and "too large" deserves saying rather than implying.
  const VERDICT_TEXT = {
    fits: ["Fits", "Expected to run fully on this machine's GPU, or comfortably in RAM."],
    tight: ["Tight", "Expected to run with layers on the CPU, or filling most of RAM. Slower."],
    too_large: ["Too large", "Larger than this machine's VRAM and RAM together."],
    unknown: ["Unknown", "Neither VRAM nor RAM could be read here, so there is no honest answer."],
  };

  function catalogError(where, msg) {
    where.innerHTML = "";
    const p = document.createElement("p");
    p.className = "catalog-error";
    p.textContent = msg;
    where.appendChild(p);
  }

  // `hf.co/owner/repo` typed straight in, for a repo the search does not
  // surface. It only jumps to the detail view a search result would have
  // opened, so every check there — sizes, traffic lights, architecture —
  // applies unchanged, and nothing new crosses the perimeter: the engine
  // still talks to the Hub and to nothing else.
  function repoIdFromInput(raw) {
    const t = raw
      .trim()
      .replace(/^https?:\/\//i, "")
      .replace(/^(hf\.co|huggingface\.co)\//i, "");
    const m = t.match(/^([A-Za-z0-9][\w.-]*)\/([\w.-]+?)\/?$/);
    return m ? `${m[1]}/${m[2]}` : null;
  }

  // A search, or with nothing typed the GGUF repos in the chosen order.
  let searchSeq = 0;
  async function searchCatalog(q) {
    const seq = ++searchSeq;
    const sort = catalogEls.sort.value;
    catalogEls.results.innerHTML = `<p class="hub-empty">${q.trim() ? "Searching…" : "Reading Hugging Face…"}</p>`;
    try {
      const r = await fetch(
        `/api/hf/search?q=${encodeURIComponent(q.trim())}&sort=${encodeURIComponent(sort)}&limit=40`,
        withAuth(),
      );
      const data = await r.json();
      if (seq !== searchSeq) return; // a newer search is on its way
      if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
      catalogEls.results.innerHTML = "";
      if (!data.models.length) {
        catalogEls.results.innerHTML = `<p class="hub-empty">Nothing found.</p>`;
        return;
      }
      for (const m of data.models) {
        catalogEls.results.appendChild(repoRow(m));
      }
    } catch (err) {
      if (seq === searchSeq) catalogError(catalogEls.results, `Search failed: ${err.message}`);
    }
  }

  // One Hub repo as a row that opens it: in the search results, and among
  // the GGUF conversions offered for a repo that has none of its own.
  function repoRow(m) {
    const row = document.createElement("button");
    row.type = "button";
    row.className = "hub-row";
    row.dataset.id = m.id;
    const [owner, repo] = m.id.split("/");
    const age = m.updated ? relativeDate(m.updated) : "";
    row.innerHTML =
      `<span class="hub-avatar" aria-hidden="true">${escapeHtml((owner || "?")[0].toUpperCase())}</span>` +
      `<span class="hub-row-main"><span class="hub-row-name">${escapeHtml(repo || m.id)}</span>` +
      `<span class="hub-row-sub">${escapeHtml(owner || "")}${m.gated ? " · gated" : ""}</span></span>` +
      `<span class="hub-row-meta"><span title="Downloads">↓ ${humanCount(m.downloads)}</span>` +
      `<span title="Likes">♥ ${humanCount(m.likes)}</span>${age ? `<span>${escapeHtml(age)}</span>` : ""}</span>`;
    row.addEventListener("click", () => showRepo(m.id));
    return row;
  }

  function relativeDate(iso) {
    const d = (Date.now() - new Date(iso).getTime()) / 86400000;
    if (!(d >= 0)) return "";
    if (d < 1) return "today";
    if (d < 30) return `${Math.floor(d)} d ago`;
    if (d < 365) return `${Math.floor(d / 30)} mo ago`;
    return `${Math.floor(d / 365)} y ago`;
  }

  // The detail column beside the list; on a narrow screen it replaces it.
  function showDetail(which) {
    $("device-detail").hidden = which !== "device";
    catalogEls.detail.hidden = which !== "catalog";
    catalogEls.body.classList.toggle("detail-open", !!which);
  }
  function markSelected(list, attr, value) {
    list.querySelectorAll(".hub-row").forEach((r) => r.classList.toggle("selected", r.dataset[attr] === value));
  }

  async function showRepo(id) {
    showDetail("catalog");
    markSelected(catalogEls.results, "id", id);
    catalogEls.detail.textContent = `Reading ${id}…`;
    let data;
    try {
      const r = await fetch(`/api/hf/repo?id=${encodeURIComponent(id)}`, withAuth());
      data = await r.json();
      if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
    } catch (err) {
      catalogError(catalogEls.detail, `Could not read ${id}: ${err.message}`);
      return;
    }

    catalogEls.detail.innerHTML = "";
    // The head does not scroll: the repo name and, above all, what the traffic
    // lights were judged against have to be visible without hunting for them.
    // They were inside the scrolling list, and a repo with twenty
    // quantizations opened showing the largest ones and none of the context —
    // which reads as the colours having no basis at all.
    const head = document.createElement("div");
    head.className = "catalog-detail-head";
    const list = document.createElement("div");
    list.className = "quant-list";
    const back = document.createElement("button");
    back.type = "button";
    back.className = "catalog-back";
    back.textContent = "← Back to the list";
    back.addEventListener("click", () => showDetail(null));
    const title = document.createElement("h3");
    title.textContent = id;
    head.append(back, title);

    // Say what the traffic light was judged against, rather than showing a
    // colour with no stated basis.
    const basis = document.createElement("p");
    basis.className = "catalog-note";
    const parts = [];
    if (data.vram_total_bytes) {
      parts.push(`${humanBytes(data.vram_free_bytes)} of ${humanBytes(data.vram_total_bytes)} VRAM free`);
    } else {
      parts.push("no GPU detected");
    }
    if (data.ram_total_bytes) parts.push(`${humanBytes(data.ram_total_bytes)} RAM`);
    basis.textContent = `Judged against: ${parts.join(", ")}. An estimate from the download size — the exact layer split is computed after the model is on disk.`;
    head.appendChild(basis);

    // What the file says it is, and whether this binary has that architecture
    // compiled in. Three states, and the third is a question rather than a
    // verdict: the Hub does not always parse an architecture out of a repo,
    // and "it did not say" must never be shown as "this will not load".
    const arch = document.createElement("p");
    arch.className = "catalog-note";
    if (data.architecture && data.architecture_supported === false) {
      arch.classList.add("catalog-warn");
      arch.textContent =
        `Architecture ${data.architecture}: this build cannot load it. Downloading would ` +
        `spend the transfer for nothing — it needs a newer llama.cpp than this binary was built with.`;
    } else if (data.architecture && data.conversions) {
      arch.textContent = `Architecture ${data.architecture}: this build can load it once it is in GGUF.`;
    } else if (data.architecture) {
      arch.textContent = `Architecture ${data.architecture}: this build can load it.`;
    } else {
      arch.textContent =
        "Architecture: the Hub did not report one for this repo, so whether this build can " +
        "load it is not known until the file is on disk.";
    }
    head.appendChild(arch);

    // Stated, not interpreted. `apache-2.0` is a name the reader knows or can
    // look up; `other` is the Hub saying these weights carry terms of their
    // own. What those terms permit is between the licence and whoever runs the
    // model — our part is to put it here, before the download rather than
    // after, and to link the text instead of summarising it.
    const lic = document.createElement("p");
    lic.className = "catalog-note";
    // `other` is not a name, so it never reaches the page as one: it means the
    // repo named its own terms in `license_name`, or did not name them at all.
    const named = data.license === "other" ? data.license_name : data.license;
    let stated;
    if (data.license === "other") {
      stated = named
        ? `Licence ${named}: terms of its own rather than a standard licence. `
        : "Licence: terms of its own rather than a standard licence. ";
    } else if (named) {
      stated = `Licence ${named}. `;
    } else {
      stated = "Licence: the Hub did not state one. ";
    }
    lic.append(document.createTextNode(stated));
    if (data.license_url) {
      const a = document.createElement("a");
      a.href = data.license_url;
      a.target = "_blank";
      a.rel = "noopener";
      a.textContent = "Read the terms";
      lic.appendChild(a);
    }
    head.appendChild(lic);

    if (data.mmproj) {
      const mm = document.createElement("p");
      mm.className = "catalog-note";
      mm.textContent = `Ships a multimodal projector (${humanBytes(data.mmproj_bytes)}); it is downloaded with whichever quantization you pick.`;
      head.appendChild(mm);
    }

    for (const q of data.quants) {
      list.appendChild(quantRow(q));
    }
    // No GGUF file here: these are the original weights, which the engine
    // cannot load. An empty list under "this build can load it" read as a
    // repo with nothing to pick; what helps is the GGUF repos made from it.
    if (data.conversions) {
      const none = document.createElement("p");
      none.className = "catalog-note catalog-warn";
      none.textContent =
        "This repo has no GGUF file: it holds the original weights, which the engine cannot load. " +
        "Download a GGUF conversion of it instead.";
      head.appendChild(none);
      const conv = data.conversions;
      const found = document.createElement("p");
      found.className = "catalog-note";
      if (conv.error) {
        found.textContent = `Looking for conversions failed: ${conv.error}`;
      } else if (!conv.models.length) {
        found.textContent = "No GGUF conversion of it is published on Hugging Face yet.";
      } else if (conv.found_by === "name") {
        found.textContent =
          "GGUF repos whose name contains this model's. None declares it as its base model, " +
          "so check the card before downloading.";
      } else {
        found.textContent = "GGUF conversions that declare this repo as their base model, most downloaded first.";
      }
      list.appendChild(found);
      for (const m of conv.models || []) list.appendChild(repoRow(m));
    }
    catalogEls.detail.append(head, list);
    // Smallest first is the useful end of the list, so start there rather than
    // wherever the previous view happened to leave the scroll position.
    list.scrollTop = 0;
  }

  function quantRow(q) {
    const row = document.createElement("div");
    row.className = "quant-row";

    const [text, why] = VERDICT_TEXT[q.verdict] || VERDICT_TEXT.unknown;
    const badge = document.createElement("span");
    badge.className = `verdict ${q.verdict}`;
    badge.textContent = text;
    badge.title = why;

    const label = document.createElement("span");
    label.className = "label";
    label.textContent = q.label + (q.shards > 1 ? ` · ${q.shards} shards` : "");

    const size = document.createElement("span");
    size.className = "size";
    size.textContent = humanBytes(q.bytes);

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn-secondary";
    btn.textContent = "Download";

    const state = document.createElement("span");
    state.className = "pull-state";
    state.hidden = true;
    const bar = document.createElement("progress");
    bar.max = 1;
    bar.value = 0;
    bar.hidden = true;

    btn.addEventListener("click", () => pullModel(q, btn, state, bar));
    row.append(badge, label, size, btn, bar, state);
    return row;
  }

  // Reads the NDJSON the engine streams from /api/pull — one JSON object per
  // line, the same shape Ollama emits, so the parsing is a split on newlines
  // and nothing more. A line can arrive in pieces, hence the buffer.
  async function pullModel(q, btn, state, bar) {
    btn.disabled = true;
    state.hidden = false;
    state.textContent = "starting…";
    try {
      const r = await adminFetch("/api/pull", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: q.pull }),
      });
      if (!r.ok || !r.body) {
        const err = await r.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${r.status}`);
      }
      const reader = r.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      let done = false;
      for (;;) {
        const { value, done: finished } = await reader.read();
        if (finished) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() ?? "";
        for (const line of lines) {
          if (!line.trim()) continue;
          const ev = JSON.parse(line);
          if (ev.error) throw new Error(ev.error);
          if (ev.total) {
            bar.hidden = false;
            bar.value = ev.completed / ev.total;
            state.textContent = `${humanBytes(ev.completed)} of ${humanBytes(ev.total)}`;
          } else if (ev.status === "success") {
            done = true;
          } else if (ev.status) {
            state.textContent = ev.status;
          }
        }
      }
      bar.hidden = true;
      if (done) {
        state.textContent = "Downloaded — now in the model list.";
        btn.textContent = "Done";
        // The picker is built from /api/tags, so it has to be rebuilt for the
        // new model to be selectable without a page reload.
        await loadModels();
      } else {
        state.textContent = "The download ended without confirming. Try again.";
        btn.disabled = false;
      }
    } catch (err) {
      bar.hidden = true;
      state.textContent = `Failed: ${err.message}`;
      btn.disabled = false;
    }
  }

  let searchTimer = null;
  catalogEls.search.addEventListener("input", (e) => {
    clearTimeout(searchTimer);
    const q = e.target.value;
    // Debounced: every keystroke is a request the engine forwards to the Hub.
    searchTimer = setTimeout(() => searchCatalog(q), 350);
  });
  catalogEls.sort.addEventListener("change", () => searchCatalog(catalogEls.search.value));
  catalogEls.direct.addEventListener("submit", (e) => {
    e.preventDefault();
    const id = repoIdFromInput(catalogEls.directInput.value);
    if (!id) {
      catalogError(
        catalogEls.results,
        "Expected owner/repo, optionally prefixed with hf.co/ — for example hf.co/unsloth/Qwen3-8B-GGUF.",
      );
      return;
    }
    showRepo(id);
  });

  // ── Model hub: the models on this machine ────────────────────────────
  const hubEls = {
    tabDevice: $("tab-device"),
    tabDiscover: $("tab-discover"),
    device: $("hub-device"),
    discover: $("hub-discover"),
    filter: $("hub-filter"),
    detail: $("device-detail"),
    stats: $("hub-stats"),
  };
  let hubTab = "device";
  let discoverLoaded = false;
  let selectedModel = null;

  function setHubTab(tab) {
    hubTab = tab;
    const device = tab === "device";
    hubEls.tabDevice.setAttribute("aria-selected", String(device));
    hubEls.tabDiscover.setAttribute("aria-selected", String(!device));
    hubEls.device.hidden = !device;
    hubEls.discover.hidden = device;
    hubEls.filter.hidden = !device;
    catalogEls.search.hidden = device;
    catalogEls.sort.hidden = device;
    showDetail(null);
    if (device) {
      if (selectedModel) showDeviceModel(selectedModel);
      else hubEls.detail.innerHTML = `<p class="hub-empty">Pick a model to see what it is and what you can do with it.</p>`;
      $("device-detail").hidden = false;
      catalogEls.body.classList.remove("detail-open");
    } else {
      catalogEls.detail.hidden = false;
      if (!catalogEls.detail.childElementCount) {
        catalogEls.detail.innerHTML = `<p class="hub-empty">Pick a repo to see its quantizations, how large each is and whether it fits this machine.</p>`;
      }
      if (!discoverLoaded) {
        discoverLoaded = true;
        searchCatalog("");
      }
      catalogEls.search.focus({ preventScroll: true });
    }
  }
  hubEls.tabDevice.addEventListener("click", () => setHubTab("device"));
  hubEls.tabDiscover.addEventListener("click", () => setHubTab("discover"));
  hubEls.filter.addEventListener("input", renderDevice);
  document.addEventListener("eullm:models", () => {
    renderDevice();
    if (selectedModel && hubTab === "device") showDeviceModel(selectedModel);
  });

  function openHub() {
    setHubTab(hubTab);
    renderDevice();
    loadHubStats();
    loadModels();
  }

  // What the downloads are judged against: this machine's memory.
  async function loadHubStats() {
    try {
      const r = await fetch("/api/about", withAuth());
      if (!r.ok) return;
      const a = await r.json();
      const m = a.machine || {};
      const gpus = (m.devices || []).filter((d) => d.kind !== "cpu" && d.memory_total);
      const vram = gpus.reduce((n, d) => n + d.memory_total, 0);
      const onDisk = modelsData.filter((x) => x.downloaded || x.loaded).length;
      const chip = (label, value, title = "") =>
        `<span class="hub-stat" title="${escapeHtml(title)}"><b>${escapeHtml(value)}</b> ${escapeHtml(label)}</span>`;
      hubEls.stats.innerHTML = [
        gpus.length ? chip("VRAM", humanBytes(vram), gpus.map((d) => d.description).join(", ")) : chip("GPU", "No", "This binary or this machine has no GPU llama.cpp can use"),
        chip("RAM", humanBytes(m.ram_total)),
        chip("CPU threads", String(m.cores || "–"), m.cpu || ""),
        chip("models here", String(onDisk)),
      ].join("");
    } catch {}
  }

  function renderDevice() {
    const f = hubEls.filter.value.trim().toLowerCase();
    const match = (m) => !f || `${m.name} ${m.details?.display_name || ""} ${m.details?.family || ""}`.toLowerCase().includes(f);
    const usable = modelsData.filter((m) => m.name !== "auto" || m.details?.family !== "eullm-router");
    const groups = [
      ["In memory", usable.filter((m) => m.loaded)],
      ["On this machine", usable.filter((m) => !m.loaded && m.downloaded && m.details?.source !== "library")],
      ["Used where they are (read only)", usable.filter((m) => !m.loaded && m.details?.source === "library")],
      ["EuLLM catalog, not downloaded", usable.filter((m) => !m.loaded && !m.downloaded)],
    ];
    hubEls.device.innerHTML = "";
    let shown = 0;
    for (const [label, items] of groups) {
      const visible = items.filter(match);
      if (!visible.length) continue;
      const h = document.createElement("h3");
      h.className = "hub-group";
      h.textContent = `${label} · ${visible.length}`;
      hubEls.device.appendChild(h);
      for (const m of visible) {
        shown++;
        const d = m.details || {};
        const row = document.createElement("button");
        row.type = "button";
        row.className = "hub-row" + (m.name === selectedModel ? " selected" : "");
        row.dataset.name = m.name;
        const sub = [d.parameter_size, d.quantization_level, m.size ? humanBytes(m.size) : ""].filter(Boolean).join(" · ");
        const badge = m.loaded
          ? `<span class="hub-badge live">In memory</span>`
          : d.source === "library" ? `<span class="hub-badge">Library</span>`
          : !m.downloaded ? `<span class="hub-badge dim">Not downloaded</span>` : "";
        row.innerHTML =
          `<span class="hub-avatar" aria-hidden="true">${escapeHtml((d.family || m.name)[0]?.toUpperCase() || "?")}</span>` +
          `<span class="hub-row-main"><span class="hub-row-name">${escapeHtml(d.display_name && d.display_name !== m.name ? d.display_name : m.name)}</span>` +
          `<span class="hub-row-sub">${escapeHtml(sub || m.name)}</span></span>` +
          `<span class="hub-row-meta">${badge}</span>`;
        row.addEventListener("click", () => showDeviceModel(m.name));
        hubEls.device.appendChild(row);
      }
    }
    if (!shown) {
      hubEls.device.innerHTML = f
        ? `<p class="hub-empty">No model matches “${escapeHtml(f)}”.</p>`
        : `<p class="hub-empty">No model on this machine yet. Find one in Discover.</p>`;
    }
  }

  function showDeviceModel(name) {
    const m = modelsData.find((x) => x.name === name);
    selectedModel = name;
    markSelected(hubEls.device, "name", name);
    if (!m) {
      hubEls.detail.innerHTML = `<p class="hub-empty">${escapeHtml(name)} is no longer here.</p>`;
      return;
    }
    showDetail("device");
    const d = m.details || {};
    const facts = [
      ["Name to use", `<code>${escapeHtml(m.name)}</code>`],
      d.family ? ["Family", escapeHtml(d.family)] : null,
      d.parameter_size ? ["Parameters", escapeHtml(d.parameter_size)] : null,
      d.quantization_level ? ["Quantization", escapeHtml(d.quantization_level)] : null,
      m.size ? ["Size", humanBytes(m.size)] : null,
      d.domain ? ["Domain", escapeHtml(d.domain)] : null,
      d.source_model ? ["Made from", escapeHtml(d.source_model)] : null,
      ["Where", m.loaded ? "in memory" : d.source === "library" ? "used where it is: a model library, or a file put in the models folder by hand" : m.downloaded ? "in the models folder" : "not downloaded"],
      m.digest ? ["Digest", `<code class="digest">${escapeHtml(m.digest)}</code>`] : null,
    ].filter(Boolean);
    hubEls.detail.innerHTML = `
      <button type="button" class="catalog-back">← Back to the list</button>
      <div class="hub-detail-head">
        <span class="hub-avatar big" aria-hidden="true">${escapeHtml((d.family || m.name)[0]?.toUpperCase() || "?")}</span>
        <div><h3>${escapeHtml(d.display_name || m.name)}</h3><p class="hub-row-sub">${escapeHtml(m.name)}</p></div>
      </div>
      <div class="hub-actions"></div>
      <p class="hub-action-state" role="status"></p>
      <dl class="kv">${facts.map(([k, v]) => `<div><dt>${escapeHtml(k)}</dt><dd>${v}</dd></div>`).join("")}</dl>`;
    hubEls.detail.querySelector(".catalog-back").addEventListener("click", () => showDetail(null));
    const actions = hubEls.detail.querySelector(".hub-actions");
    const state = hubEls.detail.querySelector(".hub-action-state");
    const button = (label, cls, fn) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = cls;
      b.textContent = label;
      b.addEventListener("click", () => fn(b));
      actions.appendChild(b);
      return b;
    };
    if (m.loaded || m.downloaded) {
      button("Chat with it", "btn-primary", () => {
        els.modelSelect.value = m.name;
        els.modelSelect.dispatchEvent(new Event("change"));
        showView("chat");
      });
    }
    if (m.loaded) {
      button("Unload", "btn-secondary", async (b) => {
        b.disabled = true;
        state.textContent = "Unloading…";
        try {
          const r = await adminFetch("/api/unload", {
            method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: m.name }),
          });
          if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || `HTTP ${r.status}`);
          state.textContent = "Unloaded: its memory is free again.";
          await loadModels();
        } catch (e) {
          state.textContent = `Could not unload: ${e.message}`;
          b.disabled = false;
        }
      });
    }
    if (m.downloaded && !m.loaded && d.source !== "library") {
      // Two clicks: the first says what goes, the second deletes.
      button("Delete", "btn-danger", async (b) => {
        if (!b.dataset.armed) {
          b.dataset.armed = "1";
          b.textContent = `Delete ${m.size ? humanBytes(m.size) : "the files"}?`;
          state.textContent = "Click again to remove its files from the models folder.";
          return;
        }
        b.disabled = true;
        state.textContent = "Deleting…";
        try {
          const r = await adminFetch("/api/delete", {
            method: "DELETE", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: m.name }),
          });
          const body = await r.json().catch(() => ({}));
          if (!r.ok) throw new Error(body.error || `HTTP ${r.status}`);
          selectedModel = null;
          await loadModels();
          hubEls.detail.innerHTML = `<p class="hub-empty">${escapeHtml(m.name)} deleted${body.freed_bytes ? `: ${humanBytes(body.freed_bytes)} freed` : ""}.</p>`;
        } catch (e) {
          state.textContent = `Could not delete: ${e.message}`;
          b.disabled = false;
        }
      });
    }
    if (!m.downloaded && !m.loaded) {
      const bar = document.createElement("progress");
      bar.max = 1;
      bar.value = 0;
      bar.hidden = true;
      const b = button(`Download${m.size ? ` · ${humanBytes(m.size)}` : ""}`, "btn-primary", (btn) =>
        pullModel({ pull: m.name }, btn, state, bar));
      b.after(bar);
    }
    if (d.source === "library") {
      state.textContent = "EuLLM reads this file where it is and never moves or deletes it.";
    }
  }

  // ── Boot ──────────────────────────────────────────────────────────────
  async function init() {
    const v = await loadVersion();
    if (v?.version) window.__eullm_version = `v${v.version}`;
    if (v?.api_port) window.__eullm_api_port = v.api_port;
    if (v?.version && els.sideVersion) els.sideVersion.textContent = `EuLLM Engine ${v.version}`;
    await loadModels();
    await reloadChats();
    showServerWarnings();
  }

  // What the server found at start that costs speed (a graphics card left
  // idle because Vulkan is missing), above the chat: whoever opens the chat
  // in the browser may never see the terminal that printed it. Closing it
  // hides it until the tab is closed.
  async function showServerWarnings() {
    try {
      const r = await fetch("/api/about", withAuth());
      if (!r.ok) return;
      const warnings = (await r.json()).warnings || [];
      let closed = [];
      try { closed = JSON.parse(sessionStorage.getItem("eullm.closedWarnings") || "[]"); } catch {}
      for (const w of warnings) {
        if (closed.includes(w.title) || document.querySelector(".server-warning")) continue;
        const box = document.createElement("div");
        box.className = "server-warning";
        box.setAttribute("role", "alert");
        box.innerHTML = `<div class="server-warning-text"><strong>${escapeHtml(w.title)}</strong>
          <span>${escapeHtml(w.text)}</span>
          ${w.command ? `<code>${escapeHtml(w.command)}</code>` : ""}</div>
          <button type="button" class="server-warning-close" aria-label="Close">×</button>`;
        box.querySelector("button").addEventListener("click", () => {
          box.remove();
          try { sessionStorage.setItem("eullm.closedWarnings", JSON.stringify([...closed, w.title])); } catch {}
        });
        els.messages.parentNode.insertBefore(box, els.messages);
      }
    } catch {}
  }

  init();
})();
