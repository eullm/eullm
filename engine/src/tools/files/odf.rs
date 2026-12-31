//! OpenDocument: `.odt` (text), `.ods` (spreadsheet) and `.odp`
//! (presentation), LibreOffice's own formats and the EU public sector's
//! standard. A zip whose first member is `mimetype`, stored uncompressed, a
//! manifest, the content and the styles.

use super::{Block, Look, Run, Sheet, Slide, column_shares, inlines, keeps_whole, number, xml};
use std::io::{Cursor, Write};

const NS: &str = r#"xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0" xmlns:svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0" xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0" office:version="1.3""#;

const ODT: &str = "application/vnd.oasis.opendocument.text";
const ODS: &str = "application/vnd.oasis.opendocument.spreadsheet";
const ODP: &str = "application/vnd.oasis.opendocument.presentation";

pub(super) const ODT_MIME: &str = ODT;
pub(super) const ODS_MIME: &str = ODS;
pub(super) const ODP_MIME: &str = ODP;

/// The package: `mimetype` first and stored, then the parts, compressed.
fn package(mime: &str, content: &str, styles: &str) -> std::io::Result<Vec<u8>> {
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    let deflated = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    zip.start_file("mimetype", stored)
        .map_err(std::io::Error::other)?;
    zip.write_all(mime.as_bytes())?;
    let manifest = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" manifest:version="1.3"><manifest:file-entry manifest:full-path="/" manifest:version="1.3" manifest:media-type="{mime}"/><manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/><manifest:file-entry manifest:full-path="styles.xml" manifest:media-type="text/xml"/></manifest:manifest>"#
    );
    for (path, text) in [
        ("META-INF/manifest.xml", manifest.as_str()),
        ("content.xml", content),
        ("styles.xml", styles),
    ] {
        zip.start_file(path, deflated)
            .map_err(std::io::Error::other)?;
        zip.write_all(text.as_bytes())?;
    }
    Ok(zip.finish().map_err(std::io::Error::other)?.into_inner())
}

/// The text styles the runs use: T1 bold, T2 italic, T3 bold italic, T4 code.
const TEXT_STYLES: &str = r##"<style:style style:name="T1" style:family="text"><style:text-properties fo:font-weight="bold"/></style:style><style:style style:name="T2" style:family="text"><style:text-properties fo:font-style="italic"/></style:style><style:style style:name="T3" style:family="text"><style:text-properties fo:font-weight="bold" fo:font-style="italic"/></style:style><style:style style:name="T4" style:family="text"><style:text-properties style:font-name="Liberation Mono" fo:font-family="'Liberation Mono'" fo:background-color="#f2f2f2"/></style:style>"##;

/// A line's runs as ODF spans; spaces and tabs kept.
fn spans(text: &str) -> String {
    inlines(text).iter().map(span).collect()
}

fn span(run: &Run) -> String {
    let text = keep_spaces(&xml(&run.text));
    let style = match (run.code, run.bold, run.italic) {
        (true, _, _) => "T4",
        (false, true, true) => "T3",
        (false, true, false) => "T1",
        (false, false, true) => "T2",
        _ => return text,
    };
    format!(r#"<text:span text:style-name="{style}">{text}</text:span>"#)
}

/// Runs of spaces and tabs as ODF writes them: a lone space is a space,
/// the rest `text:s` and `text:tab`.
fn keep_spaces(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut spaces = 0usize;
    let flush = |out: &mut String, spaces: &mut usize| {
        match *spaces {
            0 => {}
            1 => out.push(' '),
            n => out.push_str(&format!(r#" <text:s text:c="{}"/>"#, n - 1)),
        }
        *spaces = 0;
    };
    for c in text.chars() {
        match c {
            ' ' => spaces += 1,
            '\t' => {
                flush(&mut out, &mut spaces);
                out.push_str("<text:tab/>");
            }
            c => {
                flush(&mut out, &mut spaces);
                out.push(c);
            }
        }
    }
    flush(&mut out, &mut spaces);
    out
}

// ── odt ─────────────────────────────────────────────────────────────────────

/// A text document of `blocks`.
pub(super) fn odt(blocks: &[Block], look: &Look) -> std::io::Result<Vec<u8>> {
    let mut body = String::new();
    // The styles of the tables' columns, whose widths are each table's own.
    let mut widths = String::new();
    let mut tables = 0;
    for block in blocks {
        match block {
            Block::Heading(level, text) => body.push_str(&format!(
                r#"<text:h text:style-name="Heading_20_{0}" text:outline-level="{0}">{1}</text:h>"#,
                (*level).min(3),
                spans(text)
            )),
            Block::Paragraph(text) => {
                body.push_str(&format!(
                    r#"<text:p text:style-name="Text_20_body">{}</text:p>"#,
                    spans(text)
                ));
            }
            Block::List {
                ordered,
                start,
                items,
            } => {
                let style = if *ordered { "L2" } else { "L1" };
                body.push_str(&format!(r#"<text:list text:style-name="{style}">"#));
                for (i, item) in items.iter().enumerate() {
                    let from = if *ordered && i == 0 {
                        format!(r#" text:start-value="{start}""#)
                    } else {
                        String::new()
                    };
                    body.push_str(&format!(
                        r#"<text:list-item{from}><text:p text:style-name="P_List">{}</text:p></text:list-item>"#,
                        spans(item)
                    ));
                }
                body.push_str("</text:list>");
            }
            Block::Code(code) => {
                for line in code.lines() {
                    body.push_str(&format!(
                        r#"<text:p text:style-name="P_Code">{}</text:p>"#,
                        keep_spaces(&xml(line))
                    ));
                }
            }
            Block::Table(rows) => {
                tables += 1;
                body.push_str(&odt_table(rows, tables, &mut widths));
            }
            Block::Quote(text) => body.push_str(&format!(
                r#"<text:p text:style-name="P_Quote">{}</text:p>"#,
                spans(text)
            )),
            Block::Rule => body.push_str(r#"<text:p text:style-name="P_Rule"/>"#),
        }
    }
    let content = format!(
        r##"<?xml version="1.0" encoding="UTF-8"?><office:document-content {NS}><office:font-face-decls><style:font-face style:name="Liberation Mono" svg:font-family="'Liberation Mono'" style:font-family-generic="modern" style:font-pitch="fixed"/></office:font-face-decls><office:automatic-styles>{TEXT_STYLES}{widths}<style:style style:name="RowWhole" style:family="table-row"><style:table-row-properties fo:keep-together="always"/></style:style><style:style style:name="P_List" style:family="paragraph" style:parent-style-name="Text_20_body"><style:paragraph-properties fo:margin-bottom="0.1cm"/></style:style><style:style style:name="P_Code" style:family="paragraph" style:parent-style-name="Standard"><style:paragraph-properties fo:margin-top="0cm" fo:margin-bottom="0cm" fo:background-color="#f2f2f2"/><style:text-properties style:font-name="Liberation Mono" fo:font-family="'Liberation Mono'" fo:font-size="9pt"/></style:style><style:style style:name="P_Quote" style:family="paragraph" style:parent-style-name="Text_20_body"><style:paragraph-properties fo:margin-left="1cm"/><style:text-properties fo:font-style="italic" fo:color="#555555"/></style:style><style:style style:name="P_Rule" style:family="paragraph" style:parent-style-name="Standard"><style:paragraph-properties fo:border-bottom="0.5pt solid #999999" fo:padding-bottom="0.1cm"/></style:style><style:style style:name="P_Head" style:family="paragraph" style:parent-style-name="Standard"><style:text-properties fo:font-weight="bold"/></style:style><style:style style:name="Cell" style:family="table-cell"><style:table-cell-properties fo:padding="0.08cm" fo:border="0.5pt solid #999999"/></style:style><style:style style:name="CellHead" style:family="table-cell"><style:table-cell-properties fo:padding="0.08cm" fo:border="0.5pt solid #999999" fo:background-color="#003399"/></style:style><text:list-style style:name="L1"><text:list-level-style-bullet text:level="1" text:bullet-char="•"><style:list-level-properties text:list-level-position-and-space-mode="label-alignment"><style:list-level-label-alignment text:label-followed-by="listtab" text:list-tab-stop-position="0.635cm" fo:text-indent="-0.635cm" fo:margin-left="0.635cm"/></style:list-level-properties></text:list-level-style-bullet></text:list-style><text:list-style style:name="L2"><text:list-level-style-number text:level="1" style:num-suffix="." style:num-format="1"><style:list-level-properties text:list-level-position-and-space-mode="label-alignment"><style:list-level-label-alignment text:label-followed-by="listtab" text:list-tab-stop-position="0.635cm" fo:text-indent="-0.635cm" fo:margin-left="0.635cm"/></style:list-level-properties></text:list-level-style-number></text:list-style></office:automatic-styles><office:body><office:text>{body}</office:text></office:body></office:document-content>"##
    );
    let heading = |n: u8, size: &str| {
        format!(
            r##"<style:style style:name="Heading_20_{n}" style:display-name="Heading {n}" style:family="paragraph" style:parent-style-name="Standard" style:next-style-name="Text_20_body" style:default-outline-level="{n}"><style:paragraph-properties fo:margin-top="0.42cm" fo:margin-bottom="0.21cm" fo:keep-with-next="always"/><style:text-properties fo:font-size="{size}" fo:font-weight="bold" fo:color="#003399"/></style:style>"##
        )
    };
    let styles = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><office:document-styles {NS}><office:styles><style:default-style style:family="paragraph"><style:text-properties style:font-name="Liberation Sans" fo:font-family="'Liberation Sans'" fo:font-size="11pt"/></style:default-style><style:style style:name="Standard" style:family="paragraph" style:class="text"/><style:style style:name="Text_20_body" style:display-name="Text body" style:family="paragraph" style:parent-style-name="Standard" style:class="text"><style:paragraph-properties fo:margin-top="0cm" fo:margin-bottom="0.25cm" fo:line-height="115%"/></style:style>{}{}{}</office:styles><office:automatic-styles><style:page-layout style:name="pm1"><style:page-layout-properties fo:page-width="21cm" fo:page-height="29.7cm" fo:margin-top="2.5cm" fo:margin-bottom="2.5cm" fo:margin-left="2cm" fo:margin-right="2cm"/></style:page-layout></office:automatic-styles><office:master-styles><style:master-page style:name="Standard" style:page-layout-name="pm1"/></office:master-styles></office:document-styles>"#,
        heading(1, "16pt"),
        heading(2, "14pt"),
        heading(3, "12pt"),
    );
    package(ODT, &styled(content, look), &styled(styles, look))
}

/// The width of the text on the page, in centimetres.
const ODT_TEXT_W: f32 = 17.0;

/// Table number `n`, with borders, its first row bold when it has more than
/// one and repeated on every page the table goes on to. Its own styles, the
/// columns' widths, are added to `styles`.
fn odt_table(rows: &[Vec<String>], n: usize, styles: &mut String) -> String {
    let shares = column_shares(rows);
    let columns = shares.len();
    styles.push_str(&format!(
        r#"<style:style style:name="Table{n}" style:family="table"><style:table-properties style:width="{ODT_TEXT_W}cm" table:align="margins"/></style:style>"#
    ));
    let mut out = format!(r#"<table:table table:name="Table{n}" table:style-name="Table{n}">"#);
    for (c, share) in shares.iter().enumerate() {
        let name = format!("Table{n}.{}", c + 1);
        styles.push_str(&format!(
            r#"<style:style style:name="{name}" style:family="table-column"><style:table-column-properties style:column-width="{:.3}cm" style:rel-column-width="{}*"/></style:style>"#,
            share * ODT_TEXT_W,
            (share * 65535.0).round()
        ));
        out.push_str(&format!(
            r#"<table:table-column table:style-name="{name}"/>"#
        ));
    }
    for (r, row) in rows.iter().enumerate() {
        let header = r == 0 && rows.len() > 1;
        if header {
            out.push_str("<table:table-header-rows>");
        }
        out.push_str(if keeps_whole(row, &shares) {
            r#"<table:table-row table:style-name="RowWhole">"#
        } else {
            "<table:table-row>"
        });
        for c in 0..columns {
            let text = row.get(c).map(String::as_str).unwrap_or("");
            let (cell, style) = if header {
                ("CellHead", "P_Head")
            } else {
                ("Cell", "Standard")
            };
            out.push_str(&format!(
                r#"<table:table-cell table:style-name="{cell}" office:value-type="string"><text:p text:style-name="{style}">{}</text:p></table:table-cell>"#,
                spans(text)
            ));
        }
        out.push_str("</table:table-row>");
        if header {
            out.push_str("</table:table-header-rows>");
        }
    }
    out.push_str("</table:table>");
    out
}

// ── ods ─────────────────────────────────────────────────────────────────────

/// A spreadsheet of `sheets`: numbers as numbers, the first row bold, the
/// columns as wide as their text.
pub(super) fn ods(sheets: &[Sheet], look: &Look) -> std::io::Result<Vec<u8>> {
    let mut tables = String::new();
    let mut column_styles = String::new();
    for (s, sheet) in sheets.iter().enumerate() {
        let columns = sheet.rows.iter().map(Vec::len).max().unwrap_or(0);
        tables.push_str(&format!(
            r#"<table:table table:name="{}">"#,
            xml(&sheet.name)
        ));
        for c in 0..columns {
            let chars = sheet
                .rows
                .iter()
                .filter_map(|row| row.get(c))
                .map(|cell| cell.chars().count())
                .max()
                .unwrap_or(0)
                .clamp(6, 60);
            let name = format!("co{s}_{c}");
            column_styles.push_str(&format!(
                r#"<style:style style:name="{name}" style:family="table-column"><style:table-column-properties style:column-width="{:.2}cm"/></style:style>"#,
                0.22 * chars as f64 + 0.3
            ));
            tables.push_str(&format!(
                r#"<table:table-column table:style-name="{name}"/>"#
            ));
        }
        let header = sheet.rows.len() > 1;
        for (r, row) in sheet.rows.iter().enumerate() {
            tables.push_str("<table:table-row>");
            for cell in row {
                let style = if header && r == 0 {
                    r#" table:style-name="ce1""#
                } else {
                    ""
                };
                match number(cell).filter(|_| !(header && r == 0)) {
                    Some(v) => tables.push_str(&format!(
                        r#"<table:table-cell{style} office:value-type="float" office:value="{v}"><text:p>{}</text:p></table:table-cell>"#,
                        xml(cell)
                    )),
                    None if cell.is_empty() => tables.push_str("<table:table-cell/>"),
                    None => tables.push_str(&format!(
                        r#"<table:table-cell{style} office:value-type="string"><text:p>{}</text:p></table:table-cell>"#,
                        xml(cell)
                    )),
                }
            }
            tables.push_str("</table:table-row>");
        }
        if sheet.rows.is_empty() {
            tables.push_str(
                "<table:table-column/><table:table-row><table:table-cell/></table:table-row>",
            );
        }
        tables.push_str("</table:table>");
    }
    let content = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><office:document-content {NS}><office:automatic-styles>{column_styles}<style:style style:name="ce1" style:family="table-cell"><style:text-properties fo:font-weight="bold"/></style:style></office:automatic-styles><office:body><office:spreadsheet>{tables}</office:spreadsheet></office:body></office:document-content>"#
    );
    let styles = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><office:document-styles {NS}><office:styles><style:default-style style:family="table-cell"><style:text-properties style:font-name="Liberation Sans" fo:font-family="'Liberation Sans'" fo:font-size="10pt"/></style:default-style></office:styles></office:document-styles>"#
    );
    package(ODS, &styled(content, look), &styled(styles, look))
}

// ── odp ─────────────────────────────────────────────────────────────────────

/// A presentation of `slides`, 16:9: a title and a body per slide.
pub(super) fn odp(slides: &[Slide], look: &Look) -> std::io::Result<Vec<u8>> {
    let mut pages = String::new();
    for (i, slide) in slides.iter().enumerate() {
        let title = if slide.title.is_empty() {
            String::new()
        } else {
            format!(
                r#"<draw:frame draw:style-name="gr1" svg:x="1.5cm" svg:y="0.9cm" svg:width="25cm" svg:height="2.6cm"><draw:text-box><text:p text:style-name="P_Title">{}</text:p></draw:text-box></draw:frame>"#,
                spans(&slide.title)
            )
        };
        let mut body = String::new();
        for line in &slide.lines {
            let (style, text) = match line {
                super::SlideLine::Bullet(t) => ("P_Bullet", format!("• {}", spans(t))),
                super::SlideLine::Numbered(n, t) => ("P_Bullet", format!("{n}. {}", spans(t))),
                super::SlideLine::Text(t) => ("P_Body", spans(t)),
                super::SlideLine::Code(t) => ("P_Code", keep_spaces(&xml(t))),
                super::SlideLine::Quote(t) => ("P_Quote", spans(t)),
                super::SlideLine::Heading(t) => (
                    "P_Body",
                    format!(
                        r#"<text:span text:style-name="T1">{}</text:span>"#,
                        spans(t)
                    ),
                ),
                super::SlideLine::Table(rows) => {
                    for row in rows {
                        body.push_str(&format!(
                            r#"<text:p text:style-name="P_Body">{}</text:p>"#,
                            spans(&row.join("  |  "))
                        ));
                    }
                    continue;
                }
            };
            body.push_str(&format!(
                r#"<text:p text:style-name="{style}">{text}</text:p>"#
            ));
        }
        let body = if body.is_empty() {
            String::new()
        } else {
            format!(
                r#"<draw:frame draw:style-name="gr1" svg:x="1.5cm" svg:y="3.8cm" svg:width="25cm" svg:height="11cm"><draw:text-box>{body}</draw:text-box></draw:frame>"#
            )
        };
        pages.push_str(&format!(
            r#"<draw:page draw:name="page{}" draw:master-page-name="Default">{title}{body}</draw:page>"#,
            i + 1
        ));
    }
    let content = format!(
        r##"<?xml version="1.0" encoding="UTF-8"?><office:document-content {NS}><office:automatic-styles>{TEXT_STYLES}<style:style style:name="gr1" style:family="graphic"><style:graphic-properties draw:stroke="none" draw:fill="none" draw:textarea-vertical-align="top" draw:auto-grow-height="false" draw:fit-to-size="false" style:shrink-to-fit="true" fo:min-height="1cm"/></style:style><style:style style:name="P_Title" style:family="paragraph"><style:text-properties fo:font-size="32pt" fo:font-weight="bold" fo:color="#003399"/></style:style><style:style style:name="P_Body" style:family="paragraph"><style:paragraph-properties fo:margin-bottom="0.25cm"/><style:text-properties fo:font-size="20pt"/></style:style><style:style style:name="P_Bullet" style:family="paragraph"><style:paragraph-properties fo:margin-left="0.8cm" fo:text-indent="-0.6cm" fo:margin-bottom="0.2cm"/><style:text-properties fo:font-size="20pt"/></style:style><style:style style:name="P_Quote" style:family="paragraph"><style:paragraph-properties fo:margin-left="0.6cm" fo:margin-bottom="0.2cm"/><style:text-properties fo:font-size="18pt" fo:font-style="italic" fo:color="#6b7280"/></style:style><style:style style:name="P_Code" style:family="paragraph"><style:text-properties style:font-name="Liberation Mono" fo:font-family="'Liberation Mono'" fo:font-size="14pt"/></style:style></office:automatic-styles><office:body><office:presentation>{pages}</office:presentation></office:body></office:document-content>"##
    );
    let styles = format!(
        r##"<?xml version="1.0" encoding="UTF-8"?><office:document-styles {NS}><office:styles><style:default-style style:family="graphic"><style:text-properties style:font-name="Liberation Sans" fo:font-family="'Liberation Sans'"/></style:default-style></office:styles><office:automatic-styles><style:page-layout style:name="PM1"><style:page-layout-properties fo:margin-top="0cm" fo:margin-bottom="0cm" fo:margin-left="0cm" fo:margin-right="0cm" fo:page-width="28cm" fo:page-height="15.75cm" style:print-orientation="landscape"/></style:page-layout><style:style style:name="dp1" style:family="drawing-page"><style:drawing-page-properties draw:fill="solid" draw:fill-color="#ffffff"/></style:style></office:automatic-styles><office:master-styles><style:master-page style:name="Default" style:page-layout-name="PM1" draw:style-name="dp1"/></office:master-styles></office:document-styles>"##
    );
    package(ODP, &styled(content, look), &styled(styles, look))
}

/// `xml`, a part written in EuLLM's look, in `look`: the accent where the
/// blue is, the text on it, the page and the font.
fn styled(xml: String, look: &Look) -> String {
    let mut out = xml
        // Headings, titles, the table head's ground, the quote's colour.
        .replace("#003399", &format!("#{}", look.accent))
        .replace(
            r#"<style:style style:name="P_Head" style:family="paragraph" style:parent-style-name="Standard"><style:text-properties fo:font-weight="bold"/>"#,
            &format!(
                r##"<style:style style:name="P_Head" style:family="paragraph" style:parent-style-name="Standard"><style:text-properties fo:font-weight="bold" fo:color="#{}"/>"##,
                look.on_accent
            ),
        )
        .replace(
            r#"<style:style style:name="ce1" style:family="table-cell"><style:text-properties fo:font-weight="bold"/>"#,
            &format!(
                r##"<style:style style:name="ce1" style:family="table-cell"><style:table-cell-properties fo:background-color="#{}"/><style:text-properties fo:font-weight="bold" fo:color="#{}"/>"##,
                look.accent, look.on_accent
            ),
        )
        // A presentation's page and text.
        .replace(r##"draw:fill-color="#ffffff""##, &format!(r##"draw:fill-color="#{}""##, look.background))
        .replace(
            r#"<style:text-properties fo:font-size="20pt"/>"#,
            &format!(r##"<style:text-properties fo:font-size="20pt" fo:color="#{}"/>"##, look.text),
        );
    if let Some(font) = &look.font {
        out = out.replace(
            r#"style:font-name="Liberation Sans" fo:font-family="'Liberation Sans'""#,
            &format!(r#"fo:font-family="'{}'""#, xml_attr(font)),
        );
    }
    out
}

fn xml_attr(text: &str) -> String {
    super::xml(text).replace('\'', "")
}
