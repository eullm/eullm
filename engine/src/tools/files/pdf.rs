//! PDF: an A4 document laid out from Markdown blocks with the standard
//! Type 1 fonts every reader has (Helvetica, its bold and oblique faces,
//! Courier), so nothing is embedded and the file stays small. The standard
//! fonts take WinAnsi text: the Latin alphabets of Western and Central
//! Europe, `€` and typographic quotes; a character outside it is written
//! as `?`. Headings, paragraphs, lists, tables with borders, code on a grey
//! ground, rules, and page numbers.

use super::{Block, Look, column_shares, inlines};

/// A colour as PDF's fill operator.
fn fill(hex: &str) -> String {
    let (r, g, b) = Look::rgb(hex);
    format!("{r:.3} {g:.3} {b:.3} rg")
}

pub(super) const PDF_MIME: &str = "application/pdf";

const PAGE_W: f32 = 595.28;
const PAGE_H: f32 = 841.89;
const MARGIN: f32 = 56.69; // 2 cm
const TEXT_W: f32 = PAGE_W - 2.0 * MARGIN;

/// The five fonts, as `/F1`..`/F5`.
#[derive(Clone, Copy, PartialEq)]
enum Font {
    Regular,
    Bold,
    Italic,
    BoldItalic,
    Mono,
}

impl Font {
    fn of(bold: bool, italic: bool, code: bool) -> Font {
        match (code, bold, italic) {
            (true, _, _) => Font::Mono,
            (_, true, true) => Font::BoldItalic,
            (_, true, false) => Font::Bold,
            (_, false, true) => Font::Italic,
            _ => Font::Regular,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Font::Regular => "/F1",
            Font::Bold => "/F2",
            Font::Italic => "/F3",
            Font::BoldItalic => "/F4",
            Font::Mono => "/F5",
        }
    }

    /// The width of WinAnsi byte `b` in thousandths of the font size.
    fn width(self, b: u8) -> f32 {
        let bold = matches!(self, Font::Bold | Font::BoldItalic);
        match b {
            _ if self == Font::Mono => 600.0,
            32..=126 => {
                let table = if bold { &HELVETICA_BOLD } else { &HELVETICA };
                f32::from(table[usize::from(b - 32)])
            }
            0x95 => 350.0,
            0xC0..=0xDE => 700.0,
            _ => 556.0,
        }
    }
}

/// Helvetica's widths, from Adobe's metrics, for the characters 32 to 126.
const HELVETICA: [u16; 95] = [
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667,
    611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
    667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500,
    222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
];

/// Helvetica Bold's widths, for the characters 32 to 126.
const HELVETICA_BOLD: [u16; 95] = [
    278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667,
    611, 778, 722, 278, 556, 722, 611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
    667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556,
    278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584,
];

/// What stands in for a character the standard fonts do not have: a
/// space for the spaces of other widths, a hyphen for the other hyphens,
/// `->` for an arrow, a bullet for other bullets, nothing for an emoji or
/// a zero-width mark. Models write these in titles (`4,5\u{202f}M€`, `→`,
/// `⚠`, `🚀 Titolo`, bars of `█`), and each came out of a PDF as `?` in
/// decks Gemma 4 and Qwen4-35B-A3B wrote (05-12-2026). `None` for a
/// character that is encoded as it is, or has no stand-in.
fn stand_in(c: char) -> Option<&'static str> {
    Some(match c {
        '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => " ",
        '\u{200B}'..='\u{200D}' | '\u{2060}' | '\u{FEFF}' | '\u{FE00}'..='\u{FE0F}' => "",
        '\u{2010}' | '\u{2011}' | '\u{2043}' | '\u{2212}' => "-",
        '\u{2012}' => "–",
        '\u{2015}' => "—",
        '\u{2032}' | '\u{201B}' => "'",
        '\u{2033}' | '\u{201F}' => "\"",
        '→' | '⟶' | '➜' | '➔' | '➡' => "->",
        '←' | '⟵' | '⬅' => "<-",
        '↔' | '⟷' => "<->",
        '⇒' | '⟹' => "=>",
        '⇐' => "<=",
        '↑' | '⬆' => "^",
        '≥' => ">=",
        '≤' => "<=",
        '≠' => "!=",
        '≈' | '∼' => "~",
        '✓' | '✔' | '☑' | '✅' => "+",
        '✗' | '✘' | '❌' => "x",
        '⚠' | '❗' | '❕' => "!",
        '●' | '▪' | '■' | '◆' | '►' | '▶' | '‣' | '◦' | '∙' | '▸' | '◾' | '◼' => {
            "•"
        }
        // A bar drawn in blocks (`█████░░`, Gemma 4) stays a bar.
        '\u{2588}'..='\u{258F}' | '\u{2593}' | '\u{2580}' | '\u{2584}' => "|",
        '\u{2590}'..='\u{2592}'
        | '\u{2594}'..='\u{259F}'
        | '\u{2581}'..='\u{2583}'
        | '\u{2585}'..='\u{2587}' => "",
        // Emoji and pictographs: no stand-in says what they say.
        '\u{1F000}'..='\u{1FAFF}' | '\u{2600}'..='\u{27BF}' | '\u{2B00}'..='\u{2BFF}' => "",
        _ => return None,
    })
}

/// `text` in WinAnsi, a tab as four spaces and anything it lacks as `?`.
fn winansi(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    for c in text.chars() {
        if let Some(near) = stand_in(c) {
            out.extend(winansi(near));
            continue;
        }
        let b = match c {
            '\t' => {
                out.extend_from_slice(b"    ");
                continue;
            }
            ' '..='~' => c as u8,
            '\u{A0}'..='\u{FF}' => c as u32 as u8,
            '€' => 0x80,
            '‚' => 0x82,
            'ƒ' => 0x83,
            '„' => 0x84,
            '…' => 0x85,
            '†' => 0x86,
            '‡' => 0x87,
            'ˆ' => 0x88,
            '‰' => 0x89,
            'Š' => 0x8A,
            '‹' => 0x8B,
            'Œ' => 0x8C,
            'Ž' => 0x8E,
            '‘' => 0x91,
            '’' => 0x92,
            '“' => 0x93,
            '”' => 0x94,
            '•' => 0x95,
            '–' => 0x96,
            '—' => 0x97,
            '˜' => 0x98,
            '™' => 0x99,
            'š' => 0x9A,
            '›' => 0x9B,
            'œ' => 0x9C,
            'ž' => 0x9E,
            'Ÿ' => 0x9F,
            c if c.is_control() => continue,
            _ => b'?',
        };
        out.push(b);
    }
    out
}

/// WinAnsi bytes as a PDF string literal, the bytes above ASCII in octal.
fn literal(bytes: &[u8]) -> String {
    let mut out = String::from("(");
    for &b in bytes {
        match b {
            b'(' | b')' | b'\\' => {
                out.push('\\');
                out.push(b as char);
            }
            0x20..=0x7E => out.push(b as char),
            _ => out.push_str(&format!("\\{b:03o}")),
        }
    }
    out.push(')');
    out
}

/// A piece of a line in one font.
struct Piece {
    font: Font,
    bytes: Vec<u8>,
}

fn measure(font: Font, bytes: &[u8], size: f32) -> f32 {
    bytes.iter().map(|&b| font.width(b)).sum::<f32>() * size / 1000.0
}

/// `text`'s runs broken into lines no wider than `width`, every run in the
/// face its marks give over `base` (bold for headings).
fn wrap(text: &str, size: f32, width: f32, bold: bool, italic: bool) -> Vec<Vec<Piece>> {
    let mut words: Vec<Piece> = Vec::new();
    for run in inlines(text) {
        let font = Font::of(bold || run.bold, italic || run.italic, run.code);
        let bytes = winansi(&run.text);
        let mut word = Vec::new();
        for &b in &bytes {
            word.push(b);
            if b == b' ' {
                words.push(Piece {
                    font,
                    bytes: std::mem::take(&mut word),
                });
            }
        }
        if !word.is_empty() {
            words.push(Piece { font, bytes: word });
        }
    }
    let mut lines: Vec<Vec<Piece>> = vec![Vec::new()];
    let mut used = 0.0;
    for word in words {
        let trimmed: Vec<u8> = word
            .bytes
            .iter()
            .copied()
            .take_while(|&b| b != b' ')
            .collect();
        let w = measure(word.font, &word.bytes, size);
        let fits = used + measure(word.font, &trimmed, size) <= width;
        if !fits && used > 0.0 {
            lines.push(Vec::new());
            used = 0.0;
        }
        // A word wider than the line is cut where it fills it.
        if measure(word.font, &trimmed, size) > width {
            let mut part = Vec::new();
            for &b in &word.bytes {
                if used + measure(word.font, &[b], size) > width && !part.is_empty() {
                    lines.last_mut().unwrap().push(Piece {
                        font: word.font,
                        bytes: std::mem::take(&mut part),
                    });
                    lines.push(Vec::new());
                    used = 0.0;
                }
                used += measure(word.font, &[b], size);
                part.push(b);
            }
            lines.last_mut().unwrap().push(Piece {
                font: word.font,
                bytes: part,
            });
            continue;
        }
        used += w;
        let line = lines.last_mut().unwrap();
        match line.last_mut() {
            Some(last) if last.font == word.font => last.bytes.extend_from_slice(&word.bytes),
            _ => line.push(word),
        }
    }
    lines
}

/// The pages being laid out: their content streams and where the next line
/// goes.
struct Pages {
    done: Vec<String>,
    page: String,
    y: f32,
}

impl Pages {
    fn new() -> Self {
        Pages {
            done: Vec::new(),
            page: String::new(),
            y: PAGE_H - MARGIN,
        }
    }

    /// Room for `height` more points on this page, or a new page.
    fn need(&mut self, height: f32) {
        if self.y - height < MARGIN && !self.page.is_empty() {
            self.done.push(std::mem::take(&mut self.page));
            self.y = PAGE_H - MARGIN;
        }
    }

    /// A line of pieces at `x`, its baseline `size` below the current top.
    fn line(&mut self, pieces: &[Piece], x: f32, size: f32, leading: f32) {
        self.need(leading);
        let baseline = self.y - size;
        self.text(pieces, x, baseline, size);
        self.y -= leading;
    }

    fn text(&mut self, pieces: &[Piece], x: f32, baseline: f32, size: f32) {
        if pieces.iter().all(|p| p.bytes.is_empty()) {
            return;
        }
        self.page.push_str(&format!("BT {x:.2} {baseline:.2} Td "));
        for piece in pieces {
            self.page.push_str(&format!(
                "{} {size} Tf {} Tj ",
                piece.font.name(),
                literal(&piece.bytes)
            ));
        }
        self.page.push_str("ET\n");
    }

    fn finish(mut self) -> Vec<String> {
        if !self.page.is_empty() || self.done.is_empty() {
            self.done.push(self.page);
        }
        self.done
    }
}

/// A PDF of `blocks`.
pub(super) fn pdf(blocks: &[Block], look: &Look) -> Vec<u8> {
    let mut pages = Pages::new();
    for (b, block) in blocks.iter().enumerate() {
        match block {
            Block::Heading(level, text) => {
                let size = match level {
                    1 => 18.0,
                    2 => 15.0,
                    _ => 13.0,
                };
                // The heading and two lines of what follows it on the same
                // page: a heading at the foot of a page, its text on the next,
                // came out of a deck turned into a PDF (05-12-2026).
                let lines = wrap(text, size, TEXT_W, true, false);
                // Of a table, its header and first row.
                let heading = size * 0.9 + lines.len() as f32 * size * 1.25;
                let under = match blocks.get(b + 1) {
                    Some(Block::Table(rows)) => table_start(rows),
                    _ => 2.0 * 14.5,
                };
                pages.need((heading + under).min(PAGE_H - 2.0 * MARGIN));
                pages.y -= size * 0.6;
                pages.page.push_str(&format!("{}\n", fill(&look.accent)));
                for line in lines {
                    pages.line(&line, MARGIN, size, size * 1.25);
                }
                pages.page.push_str("0 g\n");
                pages.y -= size * 0.3;
            }
            Block::Paragraph(text) => {
                for line in wrap(text, 11.0, TEXT_W, false, false) {
                    pages.line(&line, MARGIN, 11.0, 14.5);
                }
                pages.y -= 6.0;
            }
            Block::List {
                ordered,
                start,
                items,
            } => {
                for (i, item) in items.iter().enumerate() {
                    let mark = if *ordered {
                        format!("{}.", start + i)
                    } else {
                        "•".to_string()
                    };
                    for (k, line) in wrap(item, 11.0, TEXT_W - 20.0, false, false)
                        .iter()
                        .enumerate()
                    {
                        pages.need(14.5);
                        if k == 0 {
                            let mark = [Piece {
                                font: Font::Regular,
                                bytes: winansi(&mark),
                            }];
                            pages.text(&mark, MARGIN + 4.0, pages.y - 11.0, 11.0);
                        }
                        pages.line(line, MARGIN + 20.0, 11.0, 14.5);
                    }
                }
                pages.y -= 6.0;
            }
            Block::Code(code) => {
                for text in code.lines() {
                    let pieces = [Piece {
                        font: Font::Mono,
                        bytes: winansi(text),
                    }];
                    // Courier is 0.6 of its size wide: the characters that fit.
                    let fit = ((TEXT_W - 12.0) / (9.0 * 0.6)) as usize;
                    let chunks: Vec<&[u8]> = if pieces[0].bytes.is_empty() {
                        vec![&[]]
                    } else {
                        pieces[0].bytes.chunks(fit.max(1)).collect()
                    };
                    for chunk in chunks {
                        pages.need(11.5);
                        pages.page.push_str(&format!(
                            "0.95 g {:.2} {:.2} {:.2} 11.5 re f 0 g\n",
                            MARGIN,
                            pages.y - 11.5,
                            TEXT_W
                        ));
                        let piece = [Piece {
                            font: Font::Mono,
                            bytes: chunk.to_vec(),
                        }];
                        pages.line(&piece, MARGIN + 6.0, 9.0, 11.5);
                    }
                }
                pages.y -= 8.0;
            }
            Block::Table(rows) => table(&mut pages, rows, look),
            Block::Quote(text) => {
                for line in wrap(text, 11.0, TEXT_W - 24.0, false, true) {
                    pages.need(14.5);
                    pages.page.push_str(&format!(
                        "{} {:.2} {:.2} 2 14.5 re f 0 g 0.35 g\n",
                        fill(&look.accent),
                        MARGIN + 4.0,
                        pages.y - 14.5
                    ));
                    pages.line(&line, MARGIN + 18.0, 11.0, 14.5);
                    pages.page.push_str("0 g\n");
                }
                pages.y -= 6.0;
            }
            Block::Rule => {
                pages.need(12.0);
                pages.y -= 6.0;
                pages.page.push_str(&format!(
                    "0.6 G 0.5 w {:.2} {:.2} m {:.2} {:.2} l S 0 G\n",
                    MARGIN,
                    pages.y,
                    PAGE_W - MARGIN,
                    pages.y
                ));
                pages.y -= 6.0;
            }
        }
    }
    document(pages.finish(), look.serif())
}

/// The size of a table's text, its lines' height and the space around it.
const CELL: (f32, f32, f32) = (10.0, 12.5, 4.0);

/// A row's cells broken into lines in columns of these `shares`.
fn wrap_row(row: &[String], shares: &[f32], bold: bool) -> Vec<Vec<Vec<Piece>>> {
    let (size, _, pad) = CELL;
    shares
        .iter()
        .enumerate()
        .map(|(c, share)| {
            let text = row.get(c).map(String::as_str).unwrap_or("");
            wrap(text, size, share * TEXT_W - 2.0 * pad, bold, false)
        })
        .collect()
}

/// The lines of a wrapped row, and the height of a row of `lines`.
fn row_lines(cells: &[Vec<Vec<Piece>>]) -> usize {
    cells.iter().map(Vec::len).max().unwrap_or(1).max(1)
}

fn row_height(lines: usize) -> f32 {
    let (_, leading, pad) = CELL;
    lines as f32 * leading + 2.0 * pad
}

/// The height of a table's first two rows, the least of it that goes on one
/// page.
fn table_start(rows: &[Vec<String>]) -> f32 {
    let shares = column_shares(rows);
    rows.iter()
        .take(2)
        .enumerate()
        .map(|(r, row)| row_height(row_lines(&wrap_row(row, &shares, r == 0 && rows.len() > 1))))
        .sum()
}

/// A table: columns as wide as what they hold, cells wrapped inside them,
/// borders, the first row bold when there is more than one and drawn again on
/// every page the table goes on to. A row that does not fit goes to the next
/// page whole; one longer than a page goes on over the next ones.
fn table(pages: &mut Pages, rows: &[Vec<String>], look: &Look) {
    let shares = column_shares(rows);
    let (size, leading, pad) = CELL;
    let wrapped: Vec<Vec<Vec<Vec<Piece>>>> = rows
        .iter()
        .enumerate()
        .map(|(r, row)| wrap_row(row, &shares, r == 0 && rows.len() > 1))
        .collect();
    // Lines `from..to` of a row's cells, at the top of what is left.
    let draw =
        |pages: &mut Pages, cells: &[Vec<Vec<Piece>>], from: usize, to: usize, bold: bool| {
            let top = pages.y;
            let height = row_height(to - from);
            if bold {
                pages.page.push_str(&format!(
                    "{} {MARGIN:.2} {:.2} {TEXT_W:.2} {height:.2} re f 0 g\n",
                    fill(&look.accent),
                    top - height
                ));
            }
            let mut x = MARGIN;
            for (cell, share) in cells.iter().zip(&shares) {
                let col_w = share * TEXT_W;
                pages.page.push_str(&format!(
                    "0.6 G 0.5 w {x:.2} {:.2} {col_w:.2} {height:.2} re S 0 G\n",
                    top - height
                ));
                if bold {
                    pages.page.push_str(&format!("{}\n", fill(&look.on_accent)));
                }
                for (k, line) in cell.iter().take(to).skip(from).enumerate() {
                    pages.text(line, x + pad, top - pad - size - k as f32 * leading, size);
                }
                if bold {
                    pages.page.push_str("0 g\n");
                }
                x += col_w;
            }
            pages.y = top - height;
        };
    let page_h = PAGE_H - 2.0 * MARGIN;
    let header = (rows.len() > 1).then(|| &wrapped[0]);
    // A header as tall as half a page is not worth repeating.
    let header_h = header.map_or(0.0, |h| row_height(row_lines(h)));
    let repeated = header.filter(|_| header_h < page_h / 2.0);
    let room = page_h - repeated.map_or(0.0, |_| header_h);
    let per_page = (((room - 2.0 * pad) / leading) as usize).max(1);
    for (r, cells) in wrapped.iter().enumerate() {
        let total = row_lines(cells);
        let bold = r == 0 && header.is_some();
        let mut from = 0;
        while from < total {
            let to = total.min(from + per_page);
            // The header on the page of the row under it.
            let under = if bold && to == total {
                row_height(row_lines(&wrapped[1]).min(per_page))
            } else {
                0.0
            };
            let page = pages.done.len();
            pages.need((row_height(to - from) + under).min(page_h));
            if let Some(h) = repeated
                && pages.done.len() > page
                && !bold
            {
                draw(pages, h, 0, row_lines(h), true);
            }
            draw(pages, cells, from, to, bold);
            from = to;
        }
    }
    pages.y -= 8.0;
}

/// The PDF file of `contents`, a content stream per page, numbered at the
/// foot when there is more than one.
fn document(contents: Vec<String>, serif: bool) -> Vec<u8> {
    let total = contents.len();
    let mut objects: Vec<Vec<u8>> = Vec::new();
    // 1 catalog, 2 pages, 3-7 fonts, then a page and its content each.
    objects.push(b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
    let kids: Vec<String> = (0..total).map(|i| format!("{} 0 R", 8 + 2 * i)).collect();
    objects.push(
        format!(
            "<< /Type /Pages /Kids [{}] /Count {total} >>",
            kids.join(" ")
        )
        .into_bytes(),
    );
    // A serif font asked for is Times, the standard serif. Its letters are
    // narrower than Helvetica's, whose widths the lines are broken by: a
    // line ends a little short, never past the margin.
    let faces = if serif {
        [
            "Times-Roman",
            "Times-Bold",
            "Times-Italic",
            "Times-BoldItalic",
            "Courier",
        ]
    } else {
        [
            "Helvetica",
            "Helvetica-Bold",
            "Helvetica-Oblique",
            "Helvetica-BoldOblique",
            "Courier",
        ]
    };
    for base in faces {
        objects.push(
            format!(
                "<< /Type /Font /Subtype /Type1 /BaseFont /{base} /Encoding /WinAnsiEncoding >>"
            )
            .into_bytes(),
        );
    }
    for (i, mut content) in contents.into_iter().enumerate() {
        if total > 1 {
            let number = format!("{} / {total}", i + 1);
            let w = measure(Font::Regular, number.as_bytes(), 9.0);
            content.push_str(&format!(
                "0.4 g BT {:.2} 28 Td /F1 9 Tf {} Tj ET 0 g\n",
                (PAGE_W - w) / 2.0,
                literal(number.as_bytes())
            ));
        }
        objects.push(
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}] /Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R /F4 6 0 R /F5 7 0 R >> >> /Contents {} 0 R >>",
                9 + 2 * i
            )
            .into_bytes(),
        );
        let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
        stream.extend_from_slice(content.as_bytes());
        stream.extend_from_slice(b"\nendstream");
        objects.push(stream);
    }
    let mut out = b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut offsets = Vec::with_capacity(objects.len());
    for (i, object) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(object);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for offset in offsets {
        out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}
