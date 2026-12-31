//! Files the chat makes: a model writes a file's content as text, in a
//! fenced block whose info string is `file:<name>`, and the chat offers it
//! as a download. Text formats (`.csv`, `.txt`, `.md`, `.json`, `.html`,
//! `.svg`, source code) are the block's text itself and the browser saves
//! them; the formats that are not text are made here from it
//! (`POST /api/files/render`):
//!
//! - `.xlsx`: a sheet per Markdown table (named by the heading before it),
//!   or CSV (comma, semicolon or tab), sections after `## Name` headings
//!   making a sheet each. Numbers are written as numbers, the first row bold
//!   and frozen, the columns as wide as their text.
//! - `.docx`, `.odt` and `.pdf`: Markdown: headings, paragraphs, bulleted
//!   and numbered lists, tables, code blocks, `**bold**`, `*italic*` and
//!   `` `code` ``.
//! - `.ods`: as `.xlsx`.
//! - `.pptx` and `.odp`: Markdown, a slide per `#` or `##` heading or per
//!   section between `---` lines; the heading is the slide's title, lists
//!   its bullets.
//!
//! The Office and OpenDocument formats are zip archives of XML, written here
//! with `zip`, which the engine already takes to read documents; the PDF is
//! written by hand with the standard fonts (`pdf`): no library per format. Why not the model calling a tool: a model of a few
//! billion parameters loses tool calls (Qwen3.8-Flash-Next IQ2_XS did on
//! nearly every one, 28-11-2026), and writes a fenced block every time.
//!
//! **The text is untrusted input**, as any request body: it is limited to
//! `MAX_SOURCE_BYTES`, is only ever written into the file, escaped for XML,
//! and nothing is kept on the server.

use std::io::{Cursor, Write};

mod odf;
mod pdf;
mod pptx;
mod style;

use style::Look;

/// The largest text a file is made from.
pub const MAX_SOURCE_BYTES: usize = 4 << 20;

/// A file made from text: its bytes and their media type.
pub struct Rendered {
    pub bytes: Vec<u8>,
    pub mime: &'static str,
}

const XLSX: &str = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
const DOCX: &str = "application/vnd.openxmlformats-officedocument.wordprocessingml.document";

/// The file `name` made from `source`, by the name's extension. A `verbatim`
/// source is a text to keep, an answer of the chat, and not one written to
/// become a file: a front matter and `layout:` lines in it are its words (an
/// example of a configuration, say), not a choice of look.
pub fn render(name: &str, source: &str, verbatim: bool) -> Result<Rendered, String> {
    let ext = extension(name).ok_or_else(|| format!("`{name}` has no extension"))?;
    if source.len() > MAX_SOURCE_BYTES {
        return Err(format!(
            "the content is {} KB; the largest accepted is {} KB",
            source.len() / 1024,
            MAX_SOURCE_BYTES / 1024
        ));
    }
    let bytes =
        |r: std::io::Result<Vec<u8>>| r.map_err(|e| format!("the file could not be made: {e}"));
    // The look the model chose, for the formats made here; a text format
    // keeps its text whole.
    let (chosen, text) = if verbatim {
        (Default::default(), source)
    } else {
        style::front_matter(source)
    };
    let look = Look::of(&chosen);
    let made = |ext: &str| {
        matches!(
            ext,
            "xlsx" | "ods" | "docx" | "odt" | "pdf" | "pptx" | "odp"
        )
    };
    let source = if made(&ext) { text } else { source };
    let document = |source: &str| {
        if verbatim {
            blocks(source)
        } else {
            document_blocks(source)
        }
    };
    match ext.as_str() {
        "xlsx" => Ok(Rendered {
            bytes: bytes(xlsx(&sheets(source), &look))?,
            mime: XLSX,
        }),
        "docx" => Ok(Rendered {
            bytes: bytes(docx(&document(source), &look))?,
            mime: DOCX,
        }),
        "odt" => Ok(Rendered {
            bytes: bytes(odf::odt(&document(source), &look))?,
            mime: odf::ODT_MIME,
        }),
        "ods" => Ok(Rendered {
            bytes: bytes(odf::ods(&sheets(source), &look))?,
            mime: odf::ODS_MIME,
        }),
        "pptx" => Ok(Rendered {
            bytes: bytes(pptx::pptx(&slides(source), &look))?,
            mime: pptx::PPTX_MIME,
        }),
        "odp" => Ok(Rendered {
            bytes: bytes(odf::odp(&slides(source), &look))?,
            mime: odf::ODP_MIME,
        }),
        "pdf" => Ok(Rendered {
            bytes: pdf::pdf(&document(source), &look),
            mime: pdf::PDF_MIME,
        }),
        other => match text_mime(other) {
            Some(mime) => Ok(Rendered {
                bytes: source.as_bytes().to_vec(),
                mime,
            }),
            None => Err(format!("`.{other}` files are not made here")),
        },
    }
}

/// The lowercase extension of `name`.
fn extension(name: &str) -> Option<String> {
    let (stem, ext) = name.rsplit_once('.')?;
    (!stem.is_empty() && !ext.is_empty()).then(|| ext.to_ascii_lowercase())
}

/// The media type of a text format, `None` for anything else.
fn text_mime(ext: &str) -> Option<&'static str> {
    Some(match ext {
        "csv" => "text/csv; charset=utf-8",
        "tsv" => "text/tab-separated-values; charset=utf-8",
        "md" | "markdown" => "text/markdown; charset=utf-8",
        "html" | "htm" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "xml" => "application/xml",
        "svg" => "image/svg+xml",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "txt" | "log" | "ini" | "cfg" | "conf" | "toml" | "yaml" | "yml" | "sql" | "sh"
        | "bash" | "py" | "rs" | "ts" | "java" | "c" | "h" | "cpp" | "hpp" | "cs" | "go" | "rb"
        | "php" | "kt" | "swift" | "r" | "tex" | "bib" | "srt" | "vtt" | "ics" | "vcf" | "env" => {
            "text/plain; charset=utf-8"
        }
        _ => return None,
    })
}

// ── Tables ──────────────────────────────────────────────────────────────────

/// A sheet: its name and its rows of cells.
#[derive(Debug, PartialEq)]
pub(crate) struct Sheet {
    pub name: String,
    pub rows: Vec<Vec<String>>,
}

/// The sheets of `source`: its Markdown tables when it has any, each named
/// by the heading before it; otherwise CSV, a sheet per section after a
/// heading. Names are made unique and fit Excel's rules.
pub(crate) fn sheets(source: &str) -> Vec<Sheet> {
    let mut out: Vec<Sheet> = Vec::new();
    let markdown = source.lines().any(is_table_row);
    let mut heading: Option<String> = None;
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut csv = String::new();
    let flush = |out: &mut Vec<Sheet>, heading: &mut Option<String>, rows: Vec<Vec<String>>| {
        if !rows.is_empty() {
            out.push(Sheet {
                name: heading.take().unwrap_or_default(),
                rows,
            });
        }
    };
    for line in source.lines() {
        let trimmed = line.trim();
        if let Some(h) = heading_text(trimmed) {
            if markdown {
                flush(&mut out, &mut heading, std::mem::take(&mut rows));
            } else {
                flush(&mut out, &mut heading, parse_csv(&std::mem::take(&mut csv)));
            }
            heading = Some(h.to_string());
            continue;
        }
        if markdown {
            if is_table_row(trimmed) {
                if !is_separator_row(trimmed) {
                    rows.push(split_row(trimmed));
                }
            } else if !rows.is_empty() {
                flush(&mut out, &mut heading, std::mem::take(&mut rows));
            }
        } else if !trimmed.starts_with("```") {
            csv.push_str(line);
            csv.push('\n');
        }
    }
    if markdown {
        flush(&mut out, &mut heading, rows);
    } else {
        flush(&mut out, &mut heading, parse_csv(&csv));
    }
    if out.is_empty() {
        out.push(Sheet {
            name: String::new(),
            rows: Vec::new(),
        });
    }
    let mut used: Vec<String> = Vec::new();
    for (i, sheet) in out.iter_mut().enumerate() {
        sheet.name = sheet_name(&sheet.name, i + 1, &used);
        used.push(sheet.name.to_lowercase());
    }
    out
}

/// A heading line's text: `# Name` to `###### Name`.
fn heading_text(line: &str) -> Option<&str> {
    let text = line.trim_start_matches('#');
    if text.len() < line.len() && text.starts_with(' ') {
        return Some(text.trim().trim_end_matches('#').trim());
    }
    None
}

fn is_table_row(line: &str) -> bool {
    let line = line.trim();
    line.starts_with('|') && line.len() > 1
}

fn is_separator_row(line: &str) -> bool {
    let cells = split_row(line);
    !cells.is_empty()
        && cells.iter().all(|c| {
            let c = c.trim();
            !c.is_empty() && c.contains('-') && c.chars().all(|ch| matches!(ch, '-' | ':' | ' '))
        })
}

/// The cells of a Markdown table row, their inline marks taken off.
fn split_row(line: &str) -> Vec<String> {
    split_cells(line).iter().map(|c| strip_inline(c)).collect()
}

/// The cells of a Markdown table row as written, `\|` read as a pipe.
fn split_cells(line: &str) -> Vec<String> {
    let inner = line.trim();
    let inner = inner.strip_prefix('|').unwrap_or(inner);
    let inner = inner.strip_suffix('|').unwrap_or(inner);
    let mut cells = Vec::new();
    let mut cell = String::new();
    let mut chars = inner.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&'|') => {
                cell.push('|');
                chars.next();
            }
            '|' => cells.push(std::mem::take(&mut cell).trim().to_string()),
            _ => cell.push(c),
        }
    }
    cells.push(cell.trim().to_string());
    cells
}

/// Whether a table without outer pipes starts at `lines[i]`: `A | B` over
/// `---|---`, as the chat reads it too.
fn is_bare_table(lines: &[&str], i: usize) -> bool {
    let Some(under) = lines.get(i + 1) else {
        return false;
    };
    lines[i].contains('|')
        && under.contains('|')
        && is_separator_row(under)
        && split_cells(lines[i]).len() == split_cells(under).len()
}

/// CSV, the delimiter the one of `,` `;` and tab the first line has most of
/// outside quotes; quoted fields may hold delimiters, `""` and newlines.
pub(crate) fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let first = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    let count = |d: char| {
        let mut quoted = false;
        first
            .chars()
            .filter(|&c| {
                if c == '"' {
                    quoted = !quoted;
                }
                c == d && !quoted
            })
            .count()
    };
    let delimiter = [',', ';', '\t']
        .into_iter()
        .max_by_key(|&d| (count(d), d == ','))
        .unwrap_or(',');
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            '"' => quoted = !quoted,
            c if c == delimiter && !quoted => row.push(std::mem::take(&mut field)),
            '\r' if !quoted => {}
            '\n' if !quoted => {
                row.push(std::mem::take(&mut field));
                if row.iter().any(|f| !f.trim().is_empty()) {
                    rows.push(std::mem::take(&mut row));
                } else {
                    row.clear();
                }
            }
            _ => field.push(c),
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        if row.iter().any(|f| !f.trim().is_empty()) {
            rows.push(row);
        }
    }
    rows.into_iter()
        .map(|r| r.into_iter().map(|f| f.trim().to_string()).collect())
        .collect()
}

/// A sheet name Excel takes: at most 31 characters, none of `[]:*?/\`, not
/// empty, and unique (case aside) among `used`.
fn sheet_name(wanted: &str, n: usize, used: &[String]) -> String {
    let clean: String = wanted
        .chars()
        .filter(|c| !matches!(c, '[' | ']' | ':' | '*' | '?' | '/' | '\\') && !c.is_control())
        .collect();
    let clean = clean.trim().trim_matches('\'').to_string();
    let base = if clean.is_empty() {
        format!("Sheet{n}")
    } else {
        clean
    };
    let cut = |s: &str, max: usize| s.chars().take(max).collect::<String>();
    let mut name = cut(&base, 31);
    let mut k = 2;
    while used.contains(&name.to_lowercase()) {
        let suffix = format!(" ({k})");
        name = cut(&base, 31 - suffix.chars().count()) + &suffix;
        k += 1;
    }
    name
}

/// A cell's number, when its text is one: `1234.5`, `-3`, `1e3`, and the
/// comma as decimal point where there is no other (`3,5`).
fn number(text: &str) -> Option<f64> {
    let t = text.trim();
    if t.is_empty() || t.len() > 30 || t.starts_with('+') {
        return None;
    }
    // Leading zeros are codes (postcodes, ids), not numbers.
    let digits = t.trim_start_matches('-');
    if digits.len() > 1
        && digits.starts_with('0')
        && !digits.starts_with("0.")
        && !digits.starts_with("0,")
    {
        return None;
    }
    let t = if t.matches(',').count() == 1 && !t.contains('.') {
        t.replace(',', ".")
    } else {
        t.to_string()
    };
    t.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// `**bold**`, `*italic*` and `` `code` `` marks taken off, for a cell.
fn strip_inline(text: &str) -> String {
    inlines(text).into_iter().map(|run| run.text).collect()
}

// ── Markdown ────────────────────────────────────────────────────────────────

/// A block of a Markdown document.
#[derive(Debug, PartialEq)]
pub(crate) enum Block {
    Heading(u8, String),
    Paragraph(String),
    /// `start` is the first item's number, as written: a numbered list with
    /// a paragraph between its items is a list per item, and each goes on
    /// from where the last one stopped.
    List {
        ordered: bool,
        start: usize,
        items: Vec<String>,
    },
    Code(String),
    /// Rows of cells, with their inline marks.
    Table(Vec<Vec<String>>),
    Quote(String),
    Rule,
}

/// The blocks of a Markdown document.
pub(crate) fn blocks(source: &str) -> Vec<Block> {
    let mut out = Vec::new();
    let mut paragraph: Vec<&str> = Vec::new();
    let lines: Vec<&str> = source.lines().collect();
    let flush = |out: &mut Vec<Block>, paragraph: &mut Vec<&str>| {
        if !paragraph.is_empty() {
            out.push(Block::Paragraph(paragraph.join(" ")));
            paragraph.clear();
        }
    };
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if trimmed.is_empty() {
            flush(&mut out, &mut paragraph);
            i += 1;
            continue;
        }
        if trimmed.starts_with("```") {
            flush(&mut out, &mut paragraph);
            let mut code = Vec::new();
            i += 1;
            while i < lines.len() && !lines[i].trim().starts_with("```") {
                code.push(lines[i]);
                i += 1;
            }
            out.push(Block::Code(code.join("\n")));
            i += 1;
            continue;
        }
        if let Some(level) = heading_level(trimmed) {
            flush(&mut out, &mut paragraph);
            let text = trimmed[level as usize..]
                .trim()
                .trim_end_matches('#')
                .trim();
            out.push(Block::Heading(level, text.to_string()));
            i += 1;
            continue;
        }
        if is_rule(trimmed) {
            flush(&mut out, &mut paragraph);
            out.push(Block::Rule);
            i += 1;
            continue;
        }
        let bare = is_bare_table(&lines, i);
        if bare || is_table_row(trimmed) {
            flush(&mut out, &mut paragraph);
            let mut rows = Vec::new();
            while i < lines.len() && (is_table_row(lines[i]) || bare && lines[i].contains('|')) {
                if !is_separator_row(lines[i]) {
                    rows.push(split_cells(lines[i]));
                }
                i += 1;
            }
            out.push(Block::Table(rows));
            continue;
        }
        if let Some((ordered, _)) = list_item(trimmed) {
            flush(&mut out, &mut paragraph);
            let digits = trimmed.chars().take_while(char::is_ascii_digit).count();
            let start = trimmed[..digits].parse().unwrap_or(1);
            let mut items = Vec::new();
            while i < lines.len() {
                match list_item(lines[i].trim()) {
                    Some((o, text)) if o == ordered => items.push(text.to_string()),
                    _ => break,
                }
                i += 1;
            }
            out.push(Block::List {
                ordered,
                start,
                items,
            });
            continue;
        }
        if trimmed.starts_with('>') {
            flush(&mut out, &mut paragraph);
            let mut quote = Vec::new();
            while i < lines.len() && lines[i].trim().starts_with('>') {
                let line = lines[i].trim().trim_start_matches('>').trim();
                if !line.is_empty() {
                    quote.push(line);
                }
                i += 1;
            }
            out.push(Block::Quote(quote.join(" ")));
            continue;
        }
        paragraph.push(trimmed);
        i += 1;
    }
    flush(&mut out, &mut paragraph);
    out
}

fn heading_level(line: &str) -> Option<u8> {
    let level = line.chars().take_while(|&c| c == '#').count();
    ((1..=6).contains(&level) && line[level..].starts_with(' ')).then_some(level as u8)
}

fn is_rule(line: &str) -> bool {
    line.len() >= 3
        && (line.chars().all(|c| c == '-')
            || line.chars().all(|c| c == '*')
            || line.chars().all(|c| c == '_'))
}

/// A list item's kind (ordered or not) and text.
fn list_item(line: &str) -> Option<(bool, &str)> {
    for marker in ["- ", "* ", "+ "] {
        if let Some(rest) = line.strip_prefix(marker) {
            return Some((false, rest.trim()));
        }
    }
    let digits = line.chars().take_while(char::is_ascii_digit).count();
    if digits > 0 && digits <= 3 {
        let rest = &line[digits..];
        if let Some(rest) = rest.strip_prefix(". ").or_else(|| rest.strip_prefix(") ")) {
            return Some((true, rest.trim()));
        }
    }
    None
}

/// A slide: its title and its lines.
#[derive(Debug, PartialEq)]
pub(crate) struct Slide {
    pub title: String,
    pub lines: Vec<SlideLine>,
    pub layout: Layout,
}

/// How a slide is laid out: chosen with a `layout: <name>` line on it, or
/// the default (the first slide a cover, the others title and lines).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Layout {
    Default,
    /// The title large on the accent.
    Cover,
    /// A divider: the title alone, large, on the accent.
    Section,
    /// The lines in columns, a column at each `###` heading.
    Columns,
    /// The first line as a large figure, the rest as its caption.
    Number,
    /// The first quote or line large, as a quotation.
    Quote,
    /// The slide's table as horizontal bars: the first column the labels,
    /// the first column of numbers the values.
    Bars,
}

impl Layout {
    /// The layout a `layout: <name>` line names, in English or Italian.
    fn named(name: &str) -> Option<Layout> {
        Some(
            match name.trim().to_lowercase().replace(['_', ' '], "-").as_str() {
                "cover" | "copertina" | "title" | "titolo" => Layout::Cover,
                "section" | "sezione" | "divider" => Layout::Section,
                "columns" | "two-columns" | "colonne" | "due-colonne" => Layout::Columns,
                "number" | "big-number" | "numero" | "kpi" | "stat" => Layout::Number,
                "quote" | "citazione" => Layout::Quote,
                "bars" | "bar" | "chart" | "barre" | "grafico" => Layout::Bars,
                "default" | "bullets" | "punti" | "list" | "elenco" => Layout::Default,
                _ => return None,
            },
        )
    }
}

/// A line on a slide.
#[derive(Debug, PartialEq)]
pub(crate) enum SlideLine {
    Bullet(String),
    Numbered(usize, String),
    Text(String),
    /// A heading below the slide's title (`###`): a column's head in
    /// `Layout::Columns`, a bold line otherwise.
    Heading(String),
    Quote(String),
    Code(String),
    Table(Vec<Vec<String>>),
}

/// The layout a line asks for, `layout: columns`, however the model
/// dressed it: Qwen4-35B-A3B wrote `## layout: cover` under each title, a
/// heading, and it was printed on the slides and in the PDF (05-12-2026).
/// Bold, italics, code marks and an HTML comment around it are taken off.
pub(crate) fn layout_line(text: &str) -> Option<Layout> {
    let bare = |s: &str| {
        s.trim_matches(|c: char| c.is_whitespace() || "*_`<>!-#".contains(c))
            .to_string()
    };
    let line = bare(text);
    let (key, name) = line.split_once(':')?;
    if !bare(key).eq_ignore_ascii_case("layout") {
        return None;
    }
    Layout::named(&bare(name))
}

/// A document's blocks without the slides' `layout:` lines, which a model
/// that was asked for slides before may write in a document too.
fn document_blocks(source: &str) -> Vec<Block> {
    let kept: Vec<&str> = source
        .lines()
        .filter(|line| layout_line(line).is_none())
        .collect();
    blocks(&kept.join("\n"))
}

/// `source` with each line of plain text a paragraph of its own: on a
/// slide a line is a line, and a `layout:` line, or a cover's subtitle
/// over its date, ran into the next as one paragraph (05-12-2026). Code
/// blocks are left as they are.
fn lines_apart(source: &str) -> String {
    let mut out = String::with_capacity(source.len() + 64);
    let mut fenced = false;
    for line in source.lines() {
        let t = line.trim_start();
        out.push_str(line);
        out.push('\n');
        if t.starts_with("```") || t.starts_with("~~~") {
            fenced = !fenced;
            continue;
        }
        let numbered = t
            .split_once(". ")
            .is_some_and(|(n, _)| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()));
        let plain = !t.is_empty()
            && !line.starts_with([' ', '\t'])
            && !t.starts_with(['#', '|', '>'])
            && !["- ", "* ", "+ "].iter().any(|m| t.starts_with(m))
            && !numbered;
        if !fenced && plain {
            out.push('\n');
        }
    }
    out
}

/// The slides of a Markdown text: a new one after each `---` and at each
/// title heading, the heading its title. Title headings are the `#` ones
/// when there are two or more, else `#` and `##` (a document title over
/// `##` slides): Qwen4-35B-A3B wrote `# Slide 1: EuLLM` with a `##` subtitle
/// under it, and the subtitle made a slide of its own (05-12-2026). A
/// "Slide 1:" before a title is left out. A deeper heading is a bold line; a
/// table's rows become lines with their cells between `|`.
pub(crate) fn slides(source: &str) -> Vec<Slide> {
    let blocks = blocks(&lines_apart(source));
    let top = blocks
        .iter()
        .filter(|b| matches!(b, Block::Heading(1, _)))
        .count();
    let title_level = if top >= 2 { 1 } else { 2 };
    let mut out: Vec<Slide> = Vec::new();
    let mut current = Slide {
        title: String::new(),
        lines: Vec::new(),
        layout: Layout::Default,
    };
    let flush = |out: &mut Vec<Slide>, current: &mut Slide| {
        if !current.title.is_empty() || !current.lines.is_empty() {
            out.push(std::mem::replace(
                current,
                Slide {
                    title: String::new(),
                    lines: Vec::new(),
                    layout: Layout::Default,
                },
            ));
        }
    };
    for block in blocks {
        if let Block::Heading(_, text) | Block::Paragraph(text) = &block
            && let Some(layout) = layout_line(text)
        {
            current.layout = layout;
            continue;
        }
        match block {
            Block::Rule => flush(&mut out, &mut current),
            Block::Heading(level, text) if level <= title_level => {
                flush(&mut out, &mut current);
                current.title = slide_title(&text).to_string();
            }
            Block::Heading(_, text) => current.lines.push(SlideLine::Heading(text)),
            Block::Paragraph(text) => current.lines.push(SlideLine::Text(text)),
            Block::List {
                ordered,
                start,
                items,
            } => {
                for (i, item) in items.into_iter().enumerate() {
                    current.lines.push(if ordered {
                        SlideLine::Numbered(start + i, item)
                    } else {
                        SlideLine::Bullet(item)
                    });
                }
            }
            Block::Code(code) => current
                .lines
                .extend(code.lines().map(|l| SlideLine::Code(l.to_string()))),
            Block::Table(rows) => current.lines.push(SlideLine::Table(
                rows.iter()
                    .map(|row| row.iter().map(|c| strip_inline(c)).collect())
                    .collect(),
            )),
            Block::Quote(text) => current.lines.push(SlideLine::Quote(text)),
        }
    }
    flush(&mut out, &mut current);
    if out.is_empty() {
        out.push(current);
    }
    out
}

/// A slide's title without a "Slide 1:" or "Diapositiva 1 -" before it.
fn slide_title(text: &str) -> &str {
    // ASCII only, so that byte offsets in `lower` are the same in `text`.
    let lower = text.to_ascii_lowercase();
    for word in ["slide", "diapositiva", "folie", "diapo"] {
        if let Some(rest) = lower.strip_prefix(word) {
            let rest = rest.trim_start();
            let digits = rest.chars().take_while(char::is_ascii_digit).count();
            let after = rest[digits..].trim_start();
            if digits > 0
                && let Some(c) = after.chars().next()
                && matches!(c, ':' | '.' | '-' | '–' | '—')
            {
                let cut = text.len() - after.len() + c.len_utf8();
                let title = text[cut..].trim();
                if !title.is_empty() {
                    return title;
                }
            }
        }
    }
    text
}

/// A piece of text with one style.
#[derive(Debug, PartialEq)]
pub(crate) struct Run {
    pub text: String,
    pub bold: bool,
    pub italic: bool,
    pub code: bool,
}

/// The runs of a line: `**bold**` (or `__bold__`), `*italic*` (or
/// `_italic_` between spaces), `` `code` ``; a mark without its pair is text,
/// and so is one with a space on its inner side, `2 * 3 * 4`.
pub(crate) fn inlines(text: &str) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    let (mut bold, mut italic) = (false, false);
    let mut current = String::new();
    let chars: Vec<char> = text.chars().collect();
    let push = |runs: &mut Vec<Run>, current: &mut String, bold: bool, italic: bool, code: bool| {
        if !current.is_empty() {
            runs.push(Run {
                text: std::mem::take(current),
                bold,
                italic,
                code,
            });
        }
    };
    let closes = |from: usize, mark: &[char]| -> bool {
        (from..chars.len()).any(|j| chars[j..].starts_with(mark))
    };
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '`'
            && let Some(end) = (i + 1..chars.len()).find(|&j| chars[j] == '`')
        {
            push(&mut runs, &mut current, bold, italic, false);
            current = chars[i + 1..end].iter().collect();
            push(&mut runs, &mut current, bold, italic, true);
            i = end + 1;
            continue;
        }
        let double = i + 1 < chars.len() && chars[i + 1] == c;
        if (c == '*' || c == '_') && double && (bold || closes(i + 2, &[c, c])) {
            push(&mut runs, &mut current, bold, italic, false);
            bold = !bold;
            i += 2;
            continue;
        }
        let word_inside = c == '_'
            && i > 0
            && chars[i - 1].is_alphanumeric()
            && chars.get(i + 1).is_some_and(|n| n.is_alphanumeric());
        let after_space = |j: usize| j == 0 || chars[j - 1].is_whitespace();
        let pairs = if italic {
            !after_space(i)
        } else {
            chars.get(i + 1).is_some_and(|n| !n.is_whitespace())
                && (i + 2..chars.len()).any(|j| chars[j] == c && !after_space(j))
        };
        if (c == '*' || c == '_') && !word_inside && pairs {
            push(&mut runs, &mut current, bold, italic, false);
            italic = !italic;
            i += 1;
            continue;
        }
        current.push(c);
        i += 1;
    }
    push(&mut runs, &mut current, bold, italic, false);
    runs
}

// ── XML and zip ─────────────────────────────────────────────────────────────

/// `text` escaped for XML, the characters XML 1.0 forbids left out.
fn xml(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\t' | '\n' | '\r' => out.push(c),
            c if (c as u32) < 0x20 || c == '\u{FFFE}' || c == '\u{FFFF}' => {}
            c => out.push(c),
        }
    }
    out
}

/// A zip archive of `parts`, `(path, content)`, compressed.
fn zip_of(parts: &[(&str, String)]) -> std::io::Result<Vec<u8>> {
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    for (path, content) in parts {
        zip.start_file(*path, options)
            .map_err(std::io::Error::other)?;
        zip.write_all(content.as_bytes())?;
    }
    Ok(zip.finish().map_err(std::io::Error::other)?.into_inner())
}

const XML_HEAD: &str = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>"#;

// ── xlsx ────────────────────────────────────────────────────────────────────

/// Excel's column letters for a column index from 0: A, B, ..., Z, AA.
fn column(mut index: usize) -> String {
    let mut name = Vec::new();
    loop {
        name.push(b'A' + (index % 26) as u8);
        if index < 26 {
            break;
        }
        index = index / 26 - 1;
    }
    name.reverse();
    String::from_utf8(name).unwrap_or_default()
}

/// A workbook of `sheets`.
pub(crate) fn xlsx(sheets: &[Sheet], look: &Look) -> std::io::Result<Vec<u8>> {
    let font = xml(look.font.as_deref().unwrap_or("Calibri"));
    let (accent, on_accent) = (&look.accent, &look.on_accent);
    let mut parts: Vec<(String, String)> = Vec::new();
    let mut overrides = String::new();
    let mut entries = String::new();
    let mut rels = String::new();
    for (i, sheet) in sheets.iter().enumerate() {
        let n = i + 1;
        overrides.push_str(&format!(
            r#"<Override PartName="/xl/worksheets/sheet{n}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>"#
        ));
        entries.push_str(&format!(
            r#"<sheet name="{}" sheetId="{n}" r:id="rId{n}"/>"#,
            xml(&sheet.name)
        ));
        rels.push_str(&format!(
            r#"<Relationship Id="rId{n}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{n}.xml"/>"#
        ));
        parts.push((format!("xl/worksheets/sheet{n}.xml"), worksheet(sheet)));
    }
    let styles_rel = sheets.len() + 1;
    rels.push_str(&format!(
        r#"<Relationship Id="rId{styles_rel}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>"#
    ));
    let content_types = format!(
        r#"{XML_HEAD}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>{overrides}</Types>"#
    );
    let root_rels = format!(
        r#"{XML_HEAD}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>"#
    );
    let workbook = format!(
        r#"{XML_HEAD}<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>{entries}</sheets></workbook>"#
    );
    let workbook_rels = format!(
        r#"{XML_HEAD}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>"#
    );
    // Style 0 the default, 1 bold: the first row.
    let styles = format!(
        r#"{XML_HEAD}<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><fonts count="2"><font><sz val="11"/><name val="{font}"/></font><font><b/><sz val="11"/><color rgb="FF{on_accent}"/><name val="{font}"/></font></fonts><fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF{accent}"/><bgColor indexed="64"/></patternFill></fill></fills><borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/><xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/></cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>"#
    );
    let mut all: Vec<(&str, String)> = vec![
        ("[Content_Types].xml", content_types),
        ("_rels/.rels", root_rels),
        ("xl/workbook.xml", workbook),
        ("xl/_rels/workbook.xml.rels", workbook_rels),
        ("xl/styles.xml", styles),
    ];
    for (path, content) in &parts {
        all.push((path.as_str(), content.clone()));
    }
    zip_of(&all)
}

/// A sheet's XML: numbers as numbers, text inline, the first row bold and
/// frozen when there is more than one row, columns as wide as their text.
fn worksheet(sheet: &Sheet) -> String {
    let columns = sheet.rows.iter().map(Vec::len).max().unwrap_or(0);
    let mut widths = vec![8usize; columns];
    for row in &sheet.rows {
        for (c, cell) in row.iter().enumerate() {
            widths[c] = widths[c].max(cell.chars().count().min(60) + 2);
        }
    }
    let cols: String = widths
        .iter()
        .enumerate()
        .map(|(c, w)| {
            format!(
                r#"<col min="{0}" max="{0}" width="{w}" customWidth="1"/>"#,
                c + 1
            )
        })
        .collect();
    let header = sheet.rows.len() > 1;
    let mut data = String::new();
    for (r, row) in sheet.rows.iter().enumerate() {
        data.push_str(&format!(r#"<row r="{}">"#, r + 1));
        for (c, cell) in row.iter().enumerate() {
            if cell.is_empty() {
                continue;
            }
            let at = format!("{}{}", column(c), r + 1);
            let style = if header && r == 0 { r#" s="1""# } else { "" };
            match number(cell).filter(|_| !(header && r == 0)) {
                Some(v) => data.push_str(&format!(r#"<c r="{at}"{style}><v>{v}</v></c>"#)),
                None => data.push_str(&format!(
                    r#"<c r="{at}" t="inlineStr"{style}><is><t xml:space="preserve">{}</t></is></c>"#,
                    xml(cell)
                )),
            }
        }
        data.push_str("</row>");
    }
    let view = if header {
        r#"<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>"#
    } else {
        r#"<sheetViews><sheetView workbookViewId="0"/></sheetViews>"#
    };
    let cols = if cols.is_empty() {
        String::new()
    } else {
        format!("<cols>{cols}</cols>")
    };
    format!(
        r#"{XML_HEAD}<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">{view}{cols}<sheetData>{data}</sheetData></worksheet>"#
    )
}

// ── docx ────────────────────────────────────────────────────────────────────

/// A Word document of `blocks`.
pub(crate) fn docx(blocks: &[Block], look: &Look) -> std::io::Result<Vec<u8>> {
    let font = xml(look.font.as_deref().unwrap_or("Calibri"));
    let accent = &look.accent;
    let mut body = String::new();
    for block in blocks {
        match block {
            Block::Heading(level, text) => {
                body.push_str(&paragraph(&format!("Heading{}", (*level).min(3)), text, ""));
            }
            Block::Paragraph(text) => body.push_str(&paragraph("", text, "")),
            Block::Quote(text) => body.push_str(&paragraph("Quote", text, "")),
            Block::List { ordered, start, items } => {
                for (i, item) in items.iter().enumerate() {
                    let mark = if *ordered { format!("{}.\t", start + i) } else { "•\t".to_string() };
                    body.push_str(&paragraph("ListParagraph", item, &mark));
                }
            }
            Block::Code(code) => {
                for line in code.lines() {
                    body.push_str(&format!(
                        r#"<w:p><w:pPr><w:pStyle w:val="Code"/></w:pPr><w:r><w:t xml:space="preserve">{}</w:t></w:r></w:p>"#,
                        xml(line)
                    ));
                }
            }
            Block::Table(rows) => body.push_str(&table(rows, look)),
            Block::Rule => body.push_str(
                r#"<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="6" w:space="1" w:color="999999"/></w:pBdr></w:pPr></w:p>"#,
            ),
        }
    }
    let content_types = format!(
        r#"{XML_HEAD}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>"#
    );
    let root_rels = format!(
        r#"{XML_HEAD}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>"#
    );
    let document_rels = format!(
        r#"{XML_HEAD}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>"#
    );
    let document = format!(
        r#"{XML_HEAD}<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{body}<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1418" w:right="1134" w:bottom="1418" w:left="1134" w:header="709" w:footer="709" w:gutter="0"/></w:sectPr></w:body></w:document>"#
    );
    let heading = |id: &str, size: u32| {
        format!(
            r#"<w:style w:type="paragraph" w:styleId="{id}"><w:name w:val="heading {}"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="240" w:after="120"/><w:outlineLvl w:val="{}"/></w:pPr><w:rPr><w:b/><w:color w:val="{accent}"/><w:sz w:val="{size}"/></w:rPr></w:style>"#,
            &id[7..],
            id[7..].parse::<u32>().unwrap_or(1) - 1
        )
    };
    let styles = format!(
        r#"{XML_HEAD}<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:eastAsia="{font}" w:cs="{font}"/><w:sz w:val="22"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>{}{}{}<w:style w:type="paragraph" w:styleId="ListParagraph"><w:name w:val="List Paragraph"/><w:basedOn w:val="Normal"/><w:pPr><w:tabs><w:tab w:val="left" w:pos="360"/></w:tabs><w:spacing w:after="60"/><w:ind w:left="360" w:hanging="360"/></w:pPr></w:style><w:style w:type="paragraph" w:styleId="Quote"><w:name w:val="Quote"/><w:basedOn w:val="Normal"/><w:pPr><w:ind w:left="567"/><w:pBdr><w:left w:val="single" w:sz="12" w:space="8" w:color="{accent}"/></w:pBdr></w:pPr><w:rPr><w:i/><w:color w:val="555555"/></w:rPr></w:style><w:style w:type="paragraph" w:styleId="Code"><w:name w:val="Code"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/><w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/></w:pPr><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/><w:sz w:val="20"/></w:rPr></w:style><w:style w:type="table" w:styleId="Grid"><w:name w:val="Table Grid"/><w:tblPr><w:tblBorders><w:top w:val="single" w:sz="4" w:space="0" w:color="999999"/><w:left w:val="single" w:sz="4" w:space="0" w:color="999999"/><w:bottom w:val="single" w:sz="4" w:space="0" w:color="999999"/><w:right w:val="single" w:sz="4" w:space="0" w:color="999999"/><w:insideH w:val="single" w:sz="4" w:space="0" w:color="999999"/><w:insideV w:val="single" w:sz="4" w:space="0" w:color="999999"/></w:tblBorders><w:tblCellMar><w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style></w:styles>"#,
        heading("Heading1", 32),
        heading("Heading2", 28),
        heading("Heading3", 24),
    );
    zip_of(&[
        ("[Content_Types].xml", content_types),
        ("_rels/.rels", root_rels),
        ("word/document.xml", document),
        ("word/_rels/document.xml.rels", document_rels),
        ("word/styles.xml", styles),
    ])
}

/// A paragraph of `style` (none: Normal), its text's runs after `lead`.
fn paragraph(style: &str, text: &str, lead: &str) -> String {
    let style = if style.is_empty() {
        String::new()
    } else {
        format!(r#"<w:pPr><w:pStyle w:val="{style}"/></w:pPr>"#)
    };
    let lead = if lead.is_empty() {
        String::new()
    } else {
        run(&Run {
            text: lead.to_string(),
            bold: false,
            italic: false,
            code: false,
        })
    };
    let runs: String = inlines(text).iter().map(run).collect();
    format!("<w:p>{style}{lead}{runs}</w:p>")
}

/// A run of text in its style; a tab stays a tab.
fn run(r: &Run) -> String {
    let mut props = String::new();
    if r.bold {
        props.push_str("<w:b/>");
    }
    if r.italic {
        props.push_str("<w:i/>");
    }
    if r.code {
        props.push_str(r#"<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/><w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>"#);
    }
    let props = if props.is_empty() {
        props
    } else {
        format!("<w:rPr>{props}</w:rPr>")
    };
    let mut out = String::new();
    for (i, piece) in r.text.split('\t').enumerate() {
        if i > 0 {
            out.push_str(&format!("<w:r>{props}<w:tab/></w:r>"));
        }
        if !piece.is_empty() {
            out.push_str(&format!(
                r#"<w:r>{props}<w:t xml:space="preserve">{}</w:t></w:r>"#,
                xml(piece)
            ));
        }
    }
    out
}

/// The characters a line of text across the page holds, about, in the body
/// size of the documents made here.
const LINE_CHARS: f32 = 90.0;

/// A row taller than this many lines may break across pages: kept whole it
/// would leave most of a page empty, or not fit on one.
const WHOLE_ROW_LINES: usize = 25;

/// Each column's part of the table's width, from what its cells hold: no
/// narrower than its longest word, and what is left shared by how much text
/// each has. Columns of one width gave an ID of two letters as much room as
/// a paragraph beside it (31-12-2026).
pub(crate) fn column_shares(rows: &[Vec<String>]) -> Vec<f32> {
    let columns = rows.iter().map(Vec::len).max().unwrap_or(0).max(1);
    // About how wide a text is: capitals are wider, and a Chinese or
    // Japanese character takes two.
    let width = |text: &str| -> f32 {
        text.chars()
            .map(|c| match c {
                '\u{2E80}'.. => 2.0,
                c if c.is_uppercase() => 1.3,
                _ => 1.0,
            })
            .sum()
    };
    // The space beside the text in a cell.
    const PAD: f32 = 3.0;
    let mut least = vec![PAD; columns];
    let mut most = vec![PAD; columns];
    for c in 0..columns {
        let (mut word, mut longest, mut total, mut filled) = (0f32, 0f32, 0f32, 0f32);
        for (r, row) in rows.iter().enumerate() {
            let Some(cell) = row.get(c).map(|t| strip_inline(t)) else {
                continue;
            };
            let bold = if r == 0 { 1.1 } else { 1.0 };
            for w in cell.split_whitespace() {
                word = word.max(width(w) * bold);
            }
            let w = width(&cell) * bold;
            longest = longest.max(w);
            total += w;
            filled += f32::from(w > 0.0);
        }
        // Between its longest cell and its average one: one long cell does
        // not take the room of a column that is long on every row.
        let text = (longest + total / filled.max(1.0)) / 2.0;
        least[c] += word.min(LINE_CHARS / 3.0);
        most[c] += text.max(word.min(LINE_CHARS / 3.0));
    }
    let (narrow, wide) = (least.iter().sum::<f32>(), most.iter().sum::<f32>());
    if wide <= LINE_CHARS {
        most.iter().map(|w| w / wide).collect()
    } else if narrow >= LINE_CHARS {
        least.iter().map(|w| w / narrow).collect()
    } else {
        let part = (LINE_CHARS - narrow) / (wide - narrow);
        least
            .iter()
            .zip(&most)
            .map(|(l, m)| (l + (m - l) * part) / LINE_CHARS)
            .collect()
    }
}

/// Whether `row` is kept on one page in columns of these `shares`.
pub(crate) fn keeps_whole(row: &[String], shares: &[f32]) -> bool {
    row.iter().zip(shares).all(|(cell, share)| {
        let line = (share * LINE_CHARS - 2.0).max(1.0);
        (cell.chars().count() as f32 / line).ceil() as usize <= WHOLE_ROW_LINES
    })
}

/// The width of the text on an A4 page with this document's margins, in
/// twentieths of a point.
const DOCX_TEXT_W: f32 = 9638.0;

/// A table with a border, its first row bold when it has more than one and
/// repeated on every page the table goes on to.
fn table(rows: &[Vec<String>], look: &Look) -> String {
    let shares = column_shares(rows);
    let columns = shares.len();
    let widths: Vec<u32> = shares
        .iter()
        .map(|s| (s * DOCX_TEXT_W).round() as u32)
        .collect();
    let grid: String = widths
        .iter()
        .map(|w| format!(r#"<w:gridCol w:w="{w}"/>"#))
        .collect();
    let mut out = format!(
        r#"<w:tbl><w:tblPr><w:tblStyle w:val="Grid"/><w:tblW w:w="5000" w:type="pct"/><w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid>"#
    );
    for (r, row) in rows.iter().enumerate() {
        let header = r == 0 && rows.len() > 1;
        out.push_str("<w:tr>");
        let whole = keeps_whole(row, &shares);
        if whole || header {
            out.push_str("<w:trPr>");
            if whole {
                out.push_str("<w:cantSplit/>");
            }
            if header {
                out.push_str("<w:tblHeader/>");
            }
            out.push_str("</w:trPr>");
        }
        for (c, width) in widths.iter().enumerate().take(columns) {
            let text = row.get(c).map(String::as_str).unwrap_or("");
            let cell = if header {
                format!(
                    r#"<w:p><w:r><w:rPr><w:b/><w:color w:val="{}"/></w:rPr><w:t xml:space="preserve">{}</w:t></w:r></w:p>"#,
                    look.on_accent,
                    xml(&strip_inline(text))
                )
            } else {
                paragraph("", text, "")
            };
            let shade = if header {
                format!(
                    r#"<w:shd w:val="clear" w:color="auto" w:fill="{}"/>"#,
                    look.accent
                )
            } else {
                String::new()
            };
            out.push_str(&format!(
                r#"<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{shade}</w:tcPr>{cell}</w:tc>"#
            ));
        }
        out.push_str("</w:tr>");
    }
    out.push_str("</w:tbl><w:p/>");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    fn part(bytes: &[u8], name: &str) -> String {
        let mut zip = zip::ZipArchive::new(Cursor::new(bytes)).expect("a zip");
        let mut file = zip.by_name(name).expect(name);
        let mut text = String::new();
        file.read_to_string(&mut text).unwrap();
        text
    }

    /// The file made of a text the model wrote as one.
    fn render(name: &str, source: &str) -> Result<Rendered, String> {
        super::render(name, source, false)
    }

    #[test]
    fn markdown_tables_become_sheets_named_by_their_headings() {
        let source = "## Vendite 2026\n| Mese | Euro |\n|---|---:|\n| Gennaio | 1200,50 |\n| Febbraio | 980 |\n\n## Costi\n| Voce | Euro |\n|---|---|\n| Affitto | 700 |\n";
        let sheets = sheets(source);
        assert_eq!(sheets.len(), 2);
        assert_eq!(sheets[0].name, "Vendite 2026");
        assert_eq!(sheets[0].rows[1], ["Gennaio", "1200,50"]);
        assert_eq!(sheets[1].name, "Costi");
        let bytes = xlsx(&sheets, &Look::of(&Default::default())).unwrap();
        let sheet1 = part(&bytes, "xl/worksheets/sheet1.xml");
        // A number is a number, the comma read as decimal point; the header bold.
        assert!(
            sheet1.contains(r#"<c r="B2"><v>1200.5</v></c>"#),
            "{sheet1}"
        );
        assert!(sheet1.contains(r#"<c r="A1" t="inlineStr" s="1">"#));
        assert!(
            part(&bytes, "xl/workbook.xml")
                .contains(r#"<sheet name="Costi" sheetId="2" r:id="rId2"/>"#)
        );
    }

    #[test]
    fn csv_takes_the_delimiter_the_first_line_has_and_keeps_quoted_ones() {
        assert_eq!(
            parse_csv("Nome;Città\n\"Rossi; Mario\";Roma\n"),
            [vec!["Nome", "Città"], vec!["Rossi; Mario", "Roma"]]
        );
        assert_eq!(
            parse_csv("a,b\n\"x \"\"y\"\"\",2\n"),
            [vec!["a", "b"], vec!["x \"y\"", "2"]]
        );
        let sheets = sheets("id\tcode\n1\t00123\n");
        // Leading zeros stay text: a code, not a number.
        let sheet = part(
            &xlsx(&sheets, &Look::of(&Default::default())).unwrap(),
            "xl/worksheets/sheet1.xml",
        );
        assert!(sheet.contains(">00123<"), "{sheet}");
        assert!(sheet.contains(r#"<c r="A2"><v>1</v></c>"#));
    }

    #[test]
    fn sheet_names_fit_excel_and_are_unique() {
        assert_eq!(sheet_name("Q1/Q2: [bozza]", 1, &[]), "Q1Q2 bozza");
        assert_eq!(sheet_name("", 3, &[]), "Sheet3");
        assert_eq!(sheet_name("Costi", 2, &["costi".into()]), "Costi (2)");
        assert_eq!(sheet_name(&"x".repeat(40), 1, &[]).chars().count(), 31);
    }

    #[test]
    fn columns_are_lettered_as_in_excel() {
        assert_eq!(column(0), "A");
        assert_eq!(column(25), "Z");
        assert_eq!(column(26), "AA");
        assert_eq!(column(701), "ZZ");
        assert_eq!(column(702), "AAA");
    }

    #[test]
    fn markdown_reads_as_blocks_and_runs() {
        let source = "# Relazione\n\nUn **primo** paragrafo\nsu due righe.\n\n- uno\n- due\n\n1. a\n2. b\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n```\nlet x = 1;\n```\n---\n";
        assert_eq!(
            blocks(source),
            [
                Block::Heading(1, "Relazione".into()),
                Block::Paragraph("Un **primo** paragrafo su due righe.".into()),
                Block::List {
                    ordered: false,
                    start: 1,
                    items: vec!["uno".into(), "due".into()]
                },
                Block::List {
                    ordered: true,
                    start: 1,
                    items: vec!["a".into(), "b".into()]
                },
                Block::Table(vec![
                    vec!["A".into(), "B".into()],
                    vec!["1".into(), "2".into()]
                ]),
                Block::Code("let x = 1;".into()),
                Block::Rule,
            ]
        );
        let runs = inlines("a **b** *c* `d` snake_case 2*3");
        let styled: Vec<(&str, bool, bool, bool)> = runs
            .iter()
            .map(|r| (r.text.as_str(), r.bold, r.italic, r.code))
            .collect();
        assert_eq!(
            styled,
            [
                ("a ", false, false, false),
                ("b", true, false, false),
                (" ", false, false, false),
                ("c", false, true, false),
                (" ", false, false, false),
                ("d", false, false, true),
                (" snake_case 2*3", false, false, false),
            ]
        );
    }

    #[test]
    fn a_numbered_list_goes_on_after_a_paragraph() {
        let source = "1. **Uno**\n\nTesto.\n\n2. **Due**\n- punto\n3. Tre\n4. Quattro\n";
        let made = render("e.docx", source).unwrap();
        let word = part(&made.bytes, "word/document.xml");
        for mark in ["1.", "2.", "3.", "4."] {
            assert_eq!(
                word.matches(&format!(r#"<w:t xml:space="preserve">{mark}</w:t>"#))
                    .count(),
                1,
                "{mark}"
            );
        }
        let odt = part(&render("e.odt", source).unwrap().bytes, "content.xml");
        assert!(odt.contains(r#"<text:list-item text:start-value="2">"#));
        assert!(odt.contains(r#"<text:list-item text:start-value="3">"#));
        let pdf = render("e.pdf", source).unwrap();
        let pdf = String::from_utf8_lossy(&pdf.bytes);
        assert!(pdf.contains("(2.) Tj") && pdf.contains("(4.) Tj"));
    }

    /// An answer showing a configuration lost its `layout:` line when it was
    /// exported, and one that starts with a front matter lost all of it.
    #[test]
    fn a_verbatim_text_keeps_the_lines_that_choose_a_look() {
        let source = "---\ntheme: dark\n\nfont: Georgia\n---\n\n```\nlayout: cover\n```\n";
        for (name, inner) in [("e.docx", "word/document.xml"), ("e.odt", "content.xml")] {
            let kept = part(&super::render(name, source, true).unwrap().bytes, inner);
            let read = part(&render(name, source).unwrap().bytes, inner);
            for words in ["theme: dark", "font: Georgia", "layout: cover"] {
                assert!(kept.contains(words), "{name}: {words}");
                assert!(!read.contains(words), "{name}: {words}");
            }
        }
        let pdf = super::render("e.pdf", source, true).unwrap();
        let pdf = String::from_utf8_lossy(&pdf.bytes);
        assert!(pdf.contains("layout: cover") && pdf.contains("theme: dark"));
    }

    #[test]
    fn an_asterisk_between_spaces_is_text() {
        for text in ["2 * 3 * 4 = 24", "i file *.rs e *.py", "a * b*"] {
            assert_eq!(strip_inline(text), text);
        }
        let runs = inlines("un *corsivo* e **un *misto* qui** e 2 * 3");
        let italic: Vec<&str> = runs
            .iter()
            .filter(|r| r.italic)
            .map(|r| r.text.as_str())
            .collect();
        assert_eq!(italic, ["corsivo", "misto"]);
        assert!(runs.last().unwrap().text.ends_with("2 * 3"));
    }

    #[test]
    fn a_table_without_outer_pipes_and_its_marks_are_kept() {
        let found = blocks("Voce | Euro\n---|---:\n**Affitto** | 700\nLuce | 90\n\nA | B\n");
        let row = |a: &str, b: &str| vec![a.to_string(), b.to_string()];
        assert_eq!(
            found,
            [
                Block::Table(vec![
                    row("Voce", "Euro"),
                    row("**Affitto**", "700"),
                    row("Luce", "90")
                ]),
                Block::Paragraph("A | B".into()),
            ]
        );
    }

    /// The export of 31-12-2026: an ID, a severity and three columns of
    /// text, over 19 pages.
    fn findings(rows: usize) -> String {
        let mut out = String::from(
            "| ID | Gravità | Conflitto | Posizione | Correzione |\n|---|---|---|---|---|\n",
        );
        for i in 1..=rows {
            out.push_str(&format!(
                "| A{i} | Media | {} | Sezione 1.2, tabella {i} | {} |\n",
                "Le due date indicate non sono compatibili tra loro. ".repeat(4),
                "Uniformare tutte le occorrenze. ".repeat(3)
            ));
        }
        out
    }

    #[test]
    fn columns_are_as_wide_as_what_they_hold() {
        let Block::Table(rows) = &blocks(&findings(12))[0] else {
            panic!("no table");
        };
        let shares = column_shares(rows);
        assert!(
            (shares.iter().sum::<f32>() - 1.0).abs() < 0.001,
            "{shares:?}"
        );
        assert!(shares[0] < 0.08, "{shares:?}");
        assert!(shares[1] < 0.15, "{shares:?}");
        assert!(shares[2] > shares[4] && shares[4] > shares[3], "{shares:?}");
        // Numbers and empty tables, and a word longer than the page.
        assert_eq!(column_shares(&[]), [1.0]);
        let long = vec![vec!["x".repeat(400), "a".into()], vec![String::new()]];
        let shares = column_shares(&long);
        assert!(shares[1] > 0.02 && shares[0] < 0.98, "{shares:?}");
    }

    #[test]
    fn a_long_table_repeats_its_header_and_keeps_its_rows_whole() {
        let source = findings(40);
        let word = render("t.docx", &source).unwrap();
        let word = part(&word.bytes, "word/document.xml");
        assert_eq!(word.matches("<w:tblHeader/>").count(), 1);
        assert_eq!(word.matches("<w:cantSplit/>").count(), 41);
        assert!(word.contains(r#"<w:tblLayout w:type="fixed"/>"#));

        let odt = part(&render("t.odt", &source).unwrap().bytes, "content.xml");
        assert_eq!(odt.matches("<table:table-header-rows>").count(), 1);
        assert_eq!(odt.matches(r#"table:style-name="RowWhole""#).count(), 41);
        assert_eq!(odt.matches("<table:table-column ").count(), 5);

        let pdf = render("t.pdf", &source).unwrap();
        let pdf = String::from_utf8_lossy(&pdf.bytes);
        let pages = pdf.matches("/Type /Page ").count();
        assert!(pages > 1);
        assert_eq!(pdf.matches("(Conflitto) Tj").count(), pages);
    }

    #[test]
    fn a_pdf_heading_stays_with_the_table_under_it() {
        for n in 30..60 {
            let before: String = (0..n).map(|i| format!("Riga {i}.\n\n")).collect();
            let source = format!("{before}## TITOLO\n{}", findings(3));
            let made = render("t.pdf", &source).unwrap();
            let text = String::from_utf8_lossy(&made.bytes);
            let page = text
                .split("endstream")
                .find(|p| p.contains("TITOLO"))
                .unwrap();
            assert!(page.contains("(A1) Tj"), "{n} lines before the heading");
        }
    }

    /// A row longer than a page went past its foot, and the text was lost.
    #[test]
    fn a_pdf_row_longer_than_a_page_goes_on_to_the_next() {
        let cell: String = (0..900).map(|i| format!("parola{i} ")).collect();
        let source = format!("| A | B |\n|---|---|\n| uno | {cell} |\n| due | fine |\n");
        let made = render("t.pdf", &source).unwrap();
        let text = String::from_utf8_lossy(&made.bytes);
        assert!(text.matches("/Type /Page ").count() > 1);
        assert!(text.contains("parola899"));
        for line in text.lines().filter(|l| l.starts_with("BT ")) {
            let y: f32 = line.split(' ').nth(2).unwrap().parse().unwrap();
            assert!(y > 20.0, "{line}");
        }
        // Too long to be kept whole in the other two.
        let word = part(
            &render("t.docx", &source).unwrap().bytes,
            "word/document.xml",
        );
        assert_eq!(word.matches("<w:cantSplit/>").count(), 2);
    }

    #[test]
    fn a_word_document_holds_the_markdown_escaped() {
        let bytes = docx(
            &blocks("# Titolo & co\n\nTesto con <tag> e **grassetto**.\n\n- voce\n"),
            &Look::of(&Default::default()),
        )
        .unwrap();
        let document = part(&bytes, "word/document.xml");
        assert!(document.contains(r#"<w:pStyle w:val="Heading1"/>"#));
        assert!(document.contains("Titolo &amp; co"));
        assert!(document.contains("&lt;tag&gt;"));
        assert!(
            document.contains(r#"<w:rPr><w:b/></w:rPr><w:t xml:space="preserve">grassetto</w:t>"#)
        );
        assert!(part(&bytes, "word/styles.xml").contains(r#"w:styleId="Heading1""#));
    }

    #[test]
    fn a_layout_is_read_however_the_model_dresses_it() {
        for line in [
            "layout: bars",
            "## layout: bars",
            "**layout:** bars",
            "*Layout: Bars*",
            "<!-- layout: bars -->",
            "`layout: barre`",
        ] {
            assert_eq!(layout_line(line), Some(Layout::Bars), "{line}");
        }
        assert_eq!(layout_line("layout: whatever"), None);
        assert_eq!(layout_line("Il layout: conta"), None);
        let deck = slides("# Uno\n## layout: cover\nTesto\n# Due\n### layout: quote\n> Detto\n");
        assert_eq!(deck[0].layout, Layout::Cover);
        assert_eq!(deck[0].lines, [SlideLine::Text("Testo".into())]);
        assert_eq!(deck[1].layout, Layout::Quote);
        let doc = document_blocks("# Titolo\n## layout: cover\nlayout: bars\nTesto\n");
        assert_eq!(
            doc,
            [
                Block::Heading(1, "Titolo".into()),
                Block::Paragraph("Testo".into())
            ]
        );
    }

    #[test]
    fn a_layout_line_and_the_lines_under_it_stay_apart() {
        let deck = slides(
            "# Uno\nlayout: sezione\nIl mercato\ne le regole\n\n# Due\nlayout: numero\n-63%\nsul costo\n- una voce\n- due\n",
        );
        assert_eq!(deck[0].layout, Layout::Section);
        assert_eq!(
            deck[0].lines,
            [
                SlideLine::Text("Il mercato".into()),
                SlideLine::Text("e le regole".into())
            ]
        );
        assert_eq!(deck[1].layout, Layout::Number);
        assert_eq!(deck[1].lines[0], SlideLine::Text("-63%".into()));
        assert_eq!(deck[1].lines[1], SlideLine::Text("sul costo".into()));
        assert_eq!(deck[1].lines[3], SlideLine::Bullet("due".into()));
    }

    #[test]
    fn slides_start_at_headings_and_rules() {
        let slides = slides("# Uno\n- a\n- b\n\n## Due\n1. x\n\n---\nTesto senza titolo\n");
        assert_eq!(slides.len(), 3);
        assert_eq!(slides[0].title, "Uno");
        assert_eq!(
            slides[0].lines,
            [SlideLine::Bullet("a".into()), SlideLine::Bullet("b".into())]
        );
        assert_eq!(slides[1].lines, [SlideLine::Numbered(1, "x".into())]);
        assert_eq!(slides[2].title, "");
        assert_eq!(
            slides[2].lines,
            [SlideLine::Text("Testo senza titolo".into())]
        );
    }

    #[test]
    fn a_subtitle_under_a_slide_title_stays_on_its_slide() {
        // As Qwen4-35B-A3B wrote it (05-12-2026).
        let source =
            "# Slide 1: EuLLM\n## Innovazione per il futuro\n\n# Slide 2: Chi siamo\n- Missione\n";
        let slides = slides(source);
        assert_eq!(slides.len(), 2);
        assert_eq!(slides[0].title, "EuLLM");
        assert_eq!(
            slides[0].lines,
            [SlideLine::Heading("Innovazione per il futuro".into())]
        );
        assert_eq!(slides[1].title, "Chi siamo");
        // One `#` title over `##` slides: the `##` make the slides.
        let slides = super::slides("# Deck\n## Uno\n- a\n## Due\n- b\n");
        assert_eq!(
            slides.iter().map(|s| s.title.as_str()).collect::<Vec<_>>(),
            ["Deck", "Uno", "Due"]
        );
        assert_eq!(slide_title("Diapositiva 3 - Contatti"), "Contatti");
        assert_eq!(slide_title("Slide show"), "Slide show");
    }

    #[test]
    fn every_format_is_made_and_is_what_it_says() {
        let markdown =
            "# Relazione\n\nTesto **forte** & <x>.\n\n- uno\n\n| A | B |\n|---|---|\n| 1 | 2 |\n";
        let pptx = render("s.pptx", markdown).unwrap();
        assert!(part(&pptx.bytes, "ppt/slides/slide1.xml").contains("Relazione"));
        assert!(
            part(&pptx.bytes, "ppt/presentation.xml")
                .contains(r#"<p:sldId id="256" r:id="rId3"/>"#)
        );
        for (name, content) in [
            ("d.odt", "content.xml"),
            ("s.ods", "content.xml"),
            ("p.odp", "content.xml"),
        ] {
            let made = render(name, markdown).unwrap();
            // OpenDocument: `mimetype` first and stored, as the standard asks.
            assert_eq!(&made.bytes[30..38], b"mimetype", "{name}");
            assert!(
                String::from_utf8_lossy(&made.bytes[38..100]).starts_with(made.mime),
                "{name}"
            );
            assert!(
                part(&made.bytes, content).contains("Relazione") || name == "s.ods",
                "{name}"
            );
        }
        let ods = render("s.ods", markdown).unwrap();
        assert!(
            part(&ods.bytes, "content.xml")
                .contains(r#"office:value-type="float" office:value="1""#)
        );
        let pdf = render("r.pdf", markdown).unwrap();
        assert!(pdf.bytes.starts_with(b"%PDF-1.4"));
        assert!(pdf.bytes.ends_with(b"%%EOF\n"));
        let text = String::from_utf8_lossy(&pdf.bytes);
        assert!(text.contains("(Relazione) Tj"), "{text}");
        assert!(text.contains("(forte) Tj"));
    }

    #[test]
    fn pdf_text_is_winansi_and_escaped() {
        let made = render("x.pdf", "Perché (sì) costa 5 € \\ fine 日本").unwrap();
        let text = String::from_utf8_lossy(&made.bytes);
        // é and ì in octal, the euro sign at 0x80, parentheses and the
        // backslash escaped, what WinAnsi lacks as `?`.
        assert!(
            text.contains(r"(Perch\351 \(s\354\) costa 5 \200 \\ fine ??) Tj"),
            "{text}"
        );
    }

    #[test]
    fn a_pdf_puts_stand_ins_for_what_its_fonts_lack() {
        let made = render(
            "x.pdf",
            "🚀 Piano \u{2192} 4,5\u{202f}M\u{20ac} \u{2265} 3 \u{26a0}\u{fe0f} \u{2588}\u{2588}\u{2591}",
        )
        .unwrap();
        let text = String::from_utf8_lossy(&made.bytes);
        assert!(
            text.contains(r"( Piano -> 4,5 M\200 >= 3 ! ||) Tj"),
            "{text}"
        );
    }

    #[test]
    fn a_long_pdf_breaks_into_numbered_pages() {
        let long: String = (0..200)
            .map(|i| format!("Paragrafo {i} con del testo.\n\n"))
            .collect();
        let made = render("lungo.pdf", &long).unwrap();
        let text = String::from_utf8_lossy(&made.bytes);
        let pages = text.matches("/Type /Page ").count();
        assert!(pages > 2, "{pages} pages");
        assert!(text.contains(&format!("(1 / {pages}) Tj")));
    }

    #[test]
    fn a_pdf_heading_is_never_left_at_the_foot_of_a_page() {
        // However much comes before it, the heading lands on the page of
        // the line under it, a heading on two lines too (a quote as a
        // slide's title, the one that was left behind).
        let long = "parole ".repeat(14);
        for n in 30..90 {
            let before: String = (0..n).map(|i| format!("Riga {i}.\n\n")).collect();
            let source = format!("{before}## {long}TITOLO\nSEGUE\n");
            let made = render("t.pdf", &source).unwrap();
            let text = String::from_utf8_lossy(&made.bytes);
            let page = text
                .split("endstream")
                .find(|p| p.contains("TITOLO"))
                .unwrap();
            assert!(page.contains("SEGUE"), "{n} lines before the heading");
        }
    }

    #[test]
    fn render_goes_by_the_extension() {
        assert_eq!(
            render("dati.CSV", "a,b\n").unwrap().mime,
            "text/csv; charset=utf-8"
        );
        assert_eq!(render("x.json", "{}").unwrap().bytes, b"{}");
        assert_eq!(render("r.xlsx", "a,b\n1,2\n").unwrap().mime, XLSX);
        assert!(render("r.docx", "# x").unwrap().bytes.starts_with(b"PK"));
        assert!(render("programma.exe", "x").is_err());
        assert!(render("p.pptx", "# x").unwrap().bytes.starts_with(b"PK"));
        assert!(render("senza-estensione", "x").is_err());
        assert!(render("big.txt", &"x".repeat(MAX_SOURCE_BYTES + 1)).is_err());
    }
}
