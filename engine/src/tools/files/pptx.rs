//! PowerPoint (`.pptx`): a slide per `Slide`, 16:9, drawn with shapes and
//! text boxes on a blank layout, so that nothing depends on a template's
//! placeholders. The first slide is a cover (EU blue, the title large in
//! white over a gold rule); the others have their title on a blue band,
//! their lines below it, tables as tables (a blue header, banded rows), and
//! their number at the foot. The package holds what PowerPoint needs to
//! open it: the presentation, a slide master, its one layout, a theme and
//! the slides.

use super::{Layout, Look, Run, Slide, SlideLine, XML_HEAD, inlines, number, xml, zip_of};

pub(super) const PPTX_MIME: &str =
    "application/vnd.openxmlformats-officedocument.presentationml.presentation";

const NS: &str = r#"xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main""#;
const REL: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const EMPTY_TREE: &str = r#"<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>"#;

/// A presentation of `slides`.
pub(super) fn pptx(slides: &[Slide], look: &Look) -> std::io::Result<Vec<u8>> {
    let mut parts: Vec<(String, String)> = Vec::new();
    let mut overrides = String::new();
    let mut slide_ids = String::new();
    let mut presentation_rels = format!(
        r#"<Relationship Id="rId1" Type="{REL}/slideMaster" Target="slideMasters/slideMaster1.xml"/><Relationship Id="rId2" Type="{REL}/theme" Target="theme/theme1.xml"/>"#
    );
    for (i, slide) in slides.iter().enumerate() {
        let n = i + 1;
        overrides.push_str(&format!(
            r#"<Override PartName="/ppt/slides/slide{n}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>"#
        ));
        slide_ids.push_str(&format!(
            r#"<p:sldId id="{}" r:id="rId{}"/>"#,
            255 + n,
            n + 2
        ));
        presentation_rels.push_str(&format!(
            r#"<Relationship Id="rId{}" Type="{REL}/slide" Target="slides/slide{n}.xml"/>"#,
            n + 2
        ));
        parts.push((
            format!("ppt/slides/slide{n}.xml"),
            slide_xml(slide, i, slides.len(), look),
        ));
        parts.push((
            format!("ppt/slides/_rels/slide{n}.xml.rels"),
            rels(&format!(
                r#"<Relationship Id="rId1" Type="{REL}/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>"#
            )),
        ));
    }
    let content_types = format!(
        r#"{XML_HEAD}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/><Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/><Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/><Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>{overrides}</Types>"#
    );
    let presentation = format!(
        r#"{XML_HEAD}<p:presentation {NS} saveSubsetFonts="1"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:sldIdLst>{slide_ids}</p:sldIdLst><p:sldSz cx="12192000" cy="6858000"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>"#
    );
    let master = format!(
        r#"{XML_HEAD}<p:sldMaster {NS}><p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg><p:spTree>{EMPTY_TREE}</p:spTree></p:cSld><p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/><p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst></p:sldMaster>"#
    );
    let layout = format!(
        r#"{XML_HEAD}<p:sldLayout {NS} type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>{EMPTY_TREE}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>"#
    );
    let mut all: Vec<(&str, String)> = vec![
        ("[Content_Types].xml", content_types),
        (
            "_rels/.rels",
            rels(&format!(
                r#"<Relationship Id="rId1" Type="{REL}/officeDocument" Target="ppt/presentation.xml"/>"#
            )),
        ),
        ("ppt/presentation.xml", presentation),
        ("ppt/_rels/presentation.xml.rels", rels(&presentation_rels)),
        ("ppt/slideMasters/slideMaster1.xml", master),
        (
            "ppt/slideMasters/_rels/slideMaster1.xml.rels",
            rels(&format!(
                r#"<Relationship Id="rId1" Type="{REL}/slideLayout" Target="../slideLayouts/slideLayout1.xml"/><Relationship Id="rId2" Type="{REL}/theme" Target="../theme/theme1.xml"/>"#
            )),
        ),
        ("ppt/slideLayouts/slideLayout1.xml", layout),
        (
            "ppt/slideLayouts/_rels/slideLayout1.xml.rels",
            rels(&format!(
                r#"<Relationship Id="rId1" Type="{REL}/slideMaster" Target="../slideMasters/slideMaster1.xml"/>"#
            )),
        ),
        ("ppt/theme/theme1.xml", theme(look)),
    ];
    for (path, content) in &parts {
        all.push((path.as_str(), content.clone()));
    }
    zip_of(&all)
}

fn rels(inner: &str) -> String {
    format!(
        r#"{XML_HEAD}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{inner}</Relationships>"#
    )
}

// The slide's geometry, in EMU (914,400 to the inch): 13.33 × 7.5 inches.
const SLIDE_W: u64 = 12_192_000;
const SLIDE_H: u64 = 6_858_000;
const SIDE: u64 = 609_600;
const BAND_H: u64 = 1_143_000;
const TOP: u64 = BAND_H + 320_040;
const BOTTOM: u64 = SLIDE_H - 548_640;

/// A slide being drawn: its shapes, the next shape's id, and the look.
struct Draw<'a> {
    tree: String,
    id: u32,
    look: &'a Look,
}

impl Draw<'_> {
    fn next(&mut self) -> u32 {
        self.id += 1;
        self.id
    }

    /// A filled rectangle without an outline.
    fn rect(&mut self, (x, y, cx, cy): (u64, u64, u64, u64), fill: &str) {
        let id = self.next();
        self.tree.push_str(&format!(
            r#"<p:sp><p:nvSpPr><p:cNvPr id="{id}" name="Shape {id}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="{fill}"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr></p:sp>"#
        ));
    }

    /// A text box of `paragraphs`; the text shrinks when it does not fit.
    fn text(&mut self, (x, y, cx, cy): (u64, u64, u64, u64), paragraphs: &str, anchor: &str) {
        if paragraphs.is_empty() {
            return;
        }
        let id = self.next();
        self.tree.push_str(&format!(
            r#"<p:sp><p:nvSpPr><p:cNvPr id="{id}" name="Text {id}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr><p:txBody><a:bodyPr wrap="square" lIns="0" rIns="0" anchor="{anchor}"><a:normAutofit/></a:bodyPr><a:lstStyle/>{paragraphs}</p:txBody></p:sp>"#
        ));
    }

    /// A line's runs at `size` hundredths of a point in `color`.
    fn runs(&self, text: &str, size: u32, bold: bool, italic: bool, color: &str) -> String {
        let font = self
            .look
            .font
            .as_deref()
            .map(|f| format!(r#"<a:latin typeface="{}"/>"#, xml(f)))
            .unwrap_or_default();
        inlines(text)
            .iter()
            .map(|r: &Run| {
                let b = if bold || r.bold { r#" b="1""# } else { "" };
                let i = if italic || r.italic { r#" i="1""# } else { "" };
                let face = if r.code { r#"<a:latin typeface="Consolas"/>"#.to_string() } else { font.clone() };
                format!(
                    r#"<a:r><a:rPr lang="it-IT" sz="{size}"{b}{i} dirty="0"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>{face}</a:rPr><a:t>{}</a:t></a:r>"#,
                    xml(&r.text)
                )
            })
            .collect()
    }

    /// A paragraph of `text`, aligned `align` (`l`, `ctr`, `r`).
    fn para(
        &self,
        text: &str,
        size: u32,
        bold: bool,
        italic: bool,
        color: &str,
        align: &str,
    ) -> String {
        format!(
            r#"<a:p><a:pPr algn="{align}"><a:buNone/></a:pPr>{}</a:p>"#,
            self.runs(text, size, bold, italic, color)
        )
    }

    /// A line of a slide as a paragraph; `on_accent` when it lies on the
    /// accent colour (a cover).
    fn line(&self, line: &SlideLine, size: u32, on_accent: bool) -> String {
        let look = self.look;
        let (color, mark, quote) = if on_accent {
            (
                look.on_accent.as_str(),
                look.on_accent.as_str(),
                look.on_accent.as_str(),
            )
        } else {
            (look.text.as_str(), look.rule.as_str(), look.muted.as_str())
        };
        let space = r#"<a:spcBef><a:spcPts val="600"/></a:spcBef>"#;
        match line {
            SlideLine::Bullet(t) => format!(
                r#"<a:p><a:pPr marL="342900" indent="-342900">{space}<a:buClr><a:srgbClr val="{mark}"/></a:buClr><a:buFont typeface="Arial"/><a:buChar char="•"/></a:pPr>{}</a:p>"#,
                self.runs(t, size, false, false, color)
            ),
            SlideLine::Numbered(_, t) => format!(
                r#"<a:p><a:pPr marL="457200" indent="-457200">{space}<a:buClr><a:srgbClr val="{mark}"/></a:buClr><a:buFont typeface="+mj-lt"/><a:buAutoNum type="arabicPeriod"/></a:pPr>{}</a:p>"#,
                self.runs(t, size, false, false, color)
            ),
            SlideLine::Text(t) => format!(
                r#"<a:p><a:pPr>{space}<a:buNone/></a:pPr>{}</a:p>"#,
                self.runs(t, size, false, false, color)
            ),
            SlideLine::Heading(t) => format!(
                r#"<a:p><a:pPr>{space}<a:buNone/></a:pPr>{}</a:p>"#,
                self.runs(
                    t,
                    size,
                    true,
                    false,
                    if on_accent { color } else { &look.accent }
                )
            ),
            SlideLine::Quote(t) => format!(
                r#"<a:p><a:pPr marL="228600">{space}<a:buNone/></a:pPr>{}</a:p>"#,
                self.runs(t, size, false, true, quote)
            ),
            SlideLine::Code(t) => format!(
                r#"<a:p><a:pPr><a:buNone/></a:pPr><a:r><a:rPr lang="it-IT" sz="{}" dirty="0"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:latin typeface="Consolas"/></a:rPr><a:t>{}</a:t></a:r></a:p>"#,
                size * 7 / 10,
                xml(t)
            ),
            SlideLine::Table(_) => String::new(),
        }
    }

    /// A table across the slide at `y`, no taller than `room` when its rows
    /// can shrink to fit: a header on the accent when there is more than one
    /// row, the others banded. Returns its height.
    fn table(&mut self, rows: &[Vec<String>], y: u64, room: u64) -> u64 {
        let look = self.look;
        let columns = rows.iter().map(Vec::len).max().unwrap_or(0).max(1) as u64;
        let width = SLIDE_W - 2 * SIDE;
        let col_w = width / columns;
        let row_h = (room / rows.len().max(1) as u64).clamp(274_320, 457_200);
        let size = match row_h {
            0..365_760 => 1200,
            365_760..457_200 => 1400,
            _ => 1600,
        };
        let band = if look.dark { "1F2937" } else { "F3F4F6" };
        let plain = if look.dark {
            look.background.as_str()
        } else {
            "FFFFFF"
        };
        let grid: String = (0..columns)
            .map(|_| format!(r#"<a:gridCol w="{col_w}"/>"#))
            .collect();
        let header = rows.len() > 1;
        let mut body = String::new();
        for (r, row) in rows.iter().enumerate() {
            let (fill, color, bold) = match (header && r == 0, r % 2) {
                (true, _) => (look.accent.as_str(), look.on_accent.as_str(), true),
                (false, 1) => (band, look.text.as_str(), false),
                _ => (plain, look.text.as_str(), false),
            };
            body.push_str(&format!(r#"<a:tr h="{row_h}">"#));
            for c in 0..columns as usize {
                let text = row.get(c).map(String::as_str).unwrap_or("");
                body.push_str(&format!(
                    r#"<a:tc><a:txBody><a:bodyPr/><a:lstStyle/><a:p>{}</a:p></a:txBody><a:tcPr marL="91440" marR="91440" marT="45720" marB="45720" anchor="ctr"><a:solidFill><a:srgbClr val="{fill}"/></a:solidFill></a:tcPr></a:tc>"#,
                    self.runs(text, size, bold, false, color)
                ));
            }
            body.push_str("</a:tr>");
        }
        let height = row_h * rows.len() as u64;
        let id = self.next();
        self.tree.push_str(&format!(
            r#"<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{id}" name="Table {id}"/><p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x="{SIDE}" y="{y}"/><a:ext cx="{width}" cy="{height}"/></p:xfrm><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl><a:tblPr firstRow="1" bandRow="1"/><a:tblGrid>{grid}</a:tblGrid>{body}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>"#
        ));
        height
    }
}

/// A slide's XML in its layout: the first slide a cover unless it says
/// otherwise.
fn slide_xml(slide: &Slide, index: usize, total: usize, look: &Look) -> String {
    let layout = match slide.layout {
        Layout::Default if index == 0 => Layout::Cover,
        layout => layout,
    };
    let mut d = Draw {
        tree: String::new(),
        id: 1,
        look,
    };
    if look.background != "FFFFFF" {
        d.rect((0, 0, SLIDE_W, SLIDE_H), &look.background);
    }
    match layout {
        Layout::Cover | Layout::Section => cover(&mut d, slide, layout == Layout::Section),
        _ => {
            match layout {
                Layout::Number => figure(&mut d, slide),
                Layout::Quote => quote(&mut d, slide),
                _ => {
                    band(&mut d, slide);
                    match layout {
                        Layout::Columns => columns(&mut d, slide),
                        Layout::Bars if bars(&mut d, slide) => {}
                        _ => content(&mut d, slide),
                    }
                }
            }
            let n = d.para(
                &format!("{} / {total}", index + 1),
                1200,
                false,
                false,
                &look.muted,
                "r",
            );
            d.text(
                (
                    SLIDE_W - SIDE - 1_828_800,
                    SLIDE_H - 457_200,
                    1_828_800,
                    320_040,
                ),
                &n,
                "ctr",
            );
        }
    }
    format!(
        r#"{XML_HEAD}<p:sld {NS}><p:cSld><p:spTree>{EMPTY_TREE}{}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>"#,
        d.tree
    )
}

/// The cover, or a section divider: the accent everywhere, the title large
/// over a rule; a cover's lines below, a divider's in small.
fn cover(d: &mut Draw, slide: &Slide, section: bool) {
    let look = d.look;
    d.rect((0, 0, SLIDE_W, SLIDE_H), &look.accent);
    let rule = if look.rule == look.accent {
        look.on_accent.clone()
    } else {
        look.rule.clone()
    };
    let (title_y, rule_y) = if section {
        (2_286_000, 3_840_480)
    } else {
        (1_371_600, 3_520_440)
    };
    d.rect((SIDE, rule_y, 1_828_800, 54_864), &rule);
    if !slide.title.is_empty() {
        let size = if section { 4000 } else { 4400 };
        let title = d.para(&slide.title, size, true, false, &look.on_accent, "l");
        d.text(
            (SIDE, title_y, SLIDE_W - 2 * SIDE, rule_y - title_y - 91_440),
            &title,
            "b",
        );
    }
    let lines: Vec<&SlideLine> = slide
        .lines
        .iter()
        .filter(|l| !matches!(l, SlideLine::Table(_)))
        .collect();
    let size = if section || lines.len() > 4 {
        2000
    } else {
        2400
    };
    let text: String = lines.iter().map(|l| d.line(l, size, true)).collect();
    d.text(
        (
            SIDE,
            rule_y + 228_600,
            SLIDE_W - 2 * SIDE,
            SLIDE_H - rule_y - 685_800,
        ),
        &text,
        "t",
    );
}

/// The title on a band of the accent, over a rule.
fn band(d: &mut Draw, slide: &Slide) {
    let look = d.look;
    d.rect((0, 0, SLIDE_W, BAND_H), &look.accent);
    d.rect((0, BAND_H, SLIDE_W, 45_720), &look.rule);
    if !slide.title.is_empty() {
        let title = d.para(&slide.title, 2800, true, false, &look.on_accent, "l");
        d.text(
            (SIDE, 91_440, SLIDE_W - 2 * SIDE, BAND_H - 182_880),
            &title,
            "ctr",
        );
    }
}

/// The lines, then the tables under them.
fn content(d: &mut Draw, slide: &Slide) {
    let text_lines: Vec<&SlideLine> = slide
        .lines
        .iter()
        .filter(|l| !matches!(l, SlideLine::Table(_)))
        .collect();
    let tables: Vec<&Vec<Vec<String>>> = slide
        .lines
        .iter()
        .filter_map(|l| match l {
            SlideLine::Table(rows) => Some(rows),
            _ => None,
        })
        .collect();
    // The text as tall as its lines want, at most half the room when there
    // is a table; the tables share what is left.
    let text_h = if tables.is_empty() {
        BOTTOM - TOP
    } else {
        (text_lines.len() as u64 * 420_624).min((BOTTOM - TOP) / 2)
    };
    let size = if text_lines.len() <= 6 { 2400 } else { 2000 };
    let text: String = text_lines.iter().map(|l| d.line(l, size, false)).collect();
    d.text((SIDE, TOP, SLIDE_W - 2 * SIDE, text_h), &text, "t");
    let mut y = if text_lines.is_empty() {
        TOP
    } else {
        TOP + text_h + 91_440
    };
    let room = BOTTOM.saturating_sub(y) / tables.len().max(1) as u64;
    for rows in tables {
        y += d.table(rows, y, room) + 182_880;
    }
}

/// Columns side by side, one at each `###` heading (or the lines in two
/// halves when there is none), at most three.
fn columns(d: &mut Draw, slide: &Slide) {
    let mut groups: Vec<Vec<&SlideLine>> = Vec::new();
    for line in &slide.lines {
        match line {
            SlideLine::Heading(_) => groups.push(vec![line]),
            SlideLine::Table(_) => {}
            _ => match groups.last_mut() {
                Some(group) => group.push(line),
                None => groups.push(vec![line]),
            },
        }
    }
    if groups.len() == 1 && groups[0].len() > 1 {
        let all = groups.remove(0);
        let half = all.len().div_ceil(2);
        groups = vec![all[..half].to_vec(), all[half..].to_vec()];
    }
    groups.truncate(3);
    let n = groups.len().max(1) as u64;
    let gap = 457_200;
    let width = (SLIDE_W - 2 * SIDE - (n - 1) * gap) / n;
    for (i, group) in groups.iter().enumerate() {
        let x = SIDE + i as u64 * (width + gap);
        let text: String = group.iter().map(|l| d.line(l, 2000, false)).collect();
        d.text((x, TOP, width, BOTTOM - TOP), &text, "t");
    }
}

/// A line's text; a table has none.
fn line_text(line: &SlideLine) -> &str {
    match line {
        SlideLine::Bullet(t)
        | SlideLine::Numbered(_, t)
        | SlideLine::Text(t)
        | SlideLine::Heading(t)
        | SlideLine::Quote(t)
        | SlideLine::Code(t) => t,
        SlideLine::Table(_) => "",
    }
}

/// Whether a title is a figure, `68%` or `1,31 €`: short, with a digit.
/// Qwen4-35B-A3B put the number of a `number` slide in its title
/// (05-12-2026).
fn is_figure(title: &str) -> bool {
    let t = title.trim();
    t.chars().count() <= 16
        && t.chars().any(|c| c.is_ascii_digit())
        && t.split_whitespace().count() <= 3
}

/// Whether a title is the quote itself: in quotation marks, or too long
/// for a title.
fn is_quoted(title: &str) -> bool {
    let t = title.trim();
    t.starts_with(['"', '“', '«', '„', '\'']) || t.chars().count() > 80
}

/// A large figure in the accent and its caption: the figure is the title
/// when the title is one (the slide then has no band), else the first line.
fn figure(d: &mut Draw, slide: &Slide) {
    let look = d.look;
    let mut texts: Vec<&str> = slide
        .lines
        .iter()
        .filter(|l| !matches!(l, SlideLine::Table(_)))
        .map(line_text)
        .collect();
    let (figure, top) = if is_figure(&slide.title) {
        (slide.title.as_str(), 1_143_000)
    } else {
        band(d, slide);
        let first = if texts.is_empty() {
            ""
        } else {
            texts.remove(0)
        };
        (first, TOP + 182_880)
    };
    let big = d.para(figure, 8000, true, false, &look.accent, "ctr");
    d.text((SIDE, top, SLIDE_W - 2 * SIDE, 1_828_800), &big, "ctr");
    // The caption's first line under the figure in the text's colour, the
    // others quieter.
    let caption: String = texts
        .iter()
        .enumerate()
        .map(|(i, t)| {
            if i == 0 {
                d.para(t, 2800, true, false, &look.text, "ctr")
            } else {
                d.para(t, 2000, false, false, &look.muted, "ctr")
            }
        })
        .collect();
    let y = top + 2_011_680;
    d.text(
        (SIDE + 457_200, y, SLIDE_W - 2 * SIDE - 914_400, BOTTOM - y),
        &caption,
        "t",
    );
}

/// A quote large and in italics, the other lines under it to the right as
/// its source. The quote is the slide's first `>` line, or its title when
/// the title is one (the slide then has no band), or its first line.
fn quote(d: &mut Draw, slide: &Slide) {
    let look = d.look;
    let lines: Vec<&SlideLine> = slide
        .lines
        .iter()
        .filter(|l| !matches!(l, SlideLine::Table(_)))
        .collect();
    let marked = lines.iter().position(|l| matches!(l, SlideLine::Quote(_)));
    let (said, rest, top): (&str, Vec<&str>, u64) = match marked {
        None if is_quoted(&slide.title) => (
            slide.title.as_str(),
            lines.iter().map(|l| line_text(l)).collect(),
            685_800,
        ),
        _ => {
            band(d, slide);
            let first = marked.unwrap_or(0);
            (
                lines.get(first).map(|l| line_text(l)).unwrap_or(""),
                lines
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != first)
                    .map(|(_, l)| line_text(l))
                    .collect(),
                TOP + 274_320,
            )
        }
    };
    let said = said
        .trim()
        .trim_matches(['"', '“', '”', '«', '»', '„', '\'']);
    if !said.is_empty() {
        let q = d.para(&format!("“{said}”"), 3200, false, true, &look.text, "ctr");
        d.text(
            (SIDE + 457_200, top, SLIDE_W - 2 * SIDE - 914_400, 2_743_200),
            &q,
            "ctr",
        );
    }
    let source: String = rest
        .iter()
        .filter(|t| !t.is_empty())
        .map(|t| {
            let t = t.trim_start_matches(['—', '–', '-', ' ']);
            d.para(&format!("— {t}"), 2000, false, false, &look.muted, "r")
        })
        .collect();
    let y = top + 2_926_080;
    d.text(
        (SIDE, y, SLIDE_W - 2 * SIDE, BOTTOM.saturating_sub(y)),
        &source,
        "t",
    );
}

/// The slide's first table as horizontal bars: the labels from its first
/// column, the values from its first column of numbers. False when there is
/// nothing to draw, for the slide to be drawn as text instead.
fn bars(d: &mut Draw, slide: &Slide) -> bool {
    let look = d.look;
    let Some(rows) = slide.lines.iter().find_map(|l| match l {
        SlideLine::Table(rows) => Some(rows),
        _ => None,
    }) else {
        return false;
    };
    // A first row with no number in it is the header.
    let body: &[Vec<String>] = match rows.first() {
        Some(first) if first.iter().skip(1).all(|c| number(c).is_none()) => &rows[1..],
        _ => rows,
    };
    let Some(column) = (1..body.iter().map(Vec::len).max().unwrap_or(0)).find(|&c| {
        body.iter()
            .any(|r| r.get(c).and_then(|v| number(v)).is_some())
    }) else {
        return false;
    };
    let values: Vec<(String, f64, String)> = body
        .iter()
        .take(12)
        .filter_map(|r| {
            let raw = r.get(column)?;
            Some((
                r.first().cloned().unwrap_or_default(),
                number(raw)?,
                raw.clone(),
            ))
        })
        .collect();
    let max = values.iter().map(|(_, v, _)| *v).fold(0.0_f64, f64::max);
    if values.is_empty() || max <= 0.0 {
        return false;
    }
    // The lines that are not the table, above the bars.
    let notes: String = slide
        .lines
        .iter()
        .filter(|l| !matches!(l, SlideLine::Table(_)))
        .map(|l| d.line(l, 1800, false))
        .collect();
    let mut top = TOP;
    if !notes.is_empty() {
        d.text((SIDE, TOP, SLIDE_W - 2 * SIDE, 640_080), &notes, "t");
        top += 731_520;
    }
    let row_h = ((BOTTOM - top) / values.len() as u64).min(640_080);
    let label_w = 3_200_400;
    let bar_x = SIDE + label_w + 182_880;
    let bar_max = SLIDE_W - SIDE - bar_x - 1_371_600;
    for (i, (label, value, raw)) in values.iter().enumerate() {
        let y = top + i as u64 * row_h;
        let label = d.para(label, 1600, false, false, &look.text, "r");
        d.text((SIDE, y, label_w, row_h), &label, "ctr");
        let w = ((value.max(0.0) / max) * bar_max as f64) as u64;
        d.rect(
            (bar_x, y + row_h / 5, w.max(45_720), row_h * 3 / 5),
            &look.accent,
        );
        let shown = d.para(raw, 1600, true, false, &look.text, "l");
        d.text((bar_x + w + 91_440, y, 1_280_160, row_h), &shown, "ctr");
    }
    true
}

/// A plain theme: Office's colour roles, Calibri, flat fills.
fn theme(look: &Look) -> String {
    let color = |name: &str, rgb: &str| format!(r#"<a:{name}><a:srgbClr val="{rgb}"/></a:{name}>"#);
    let fill = r#"<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>"#;
    let line = r#"<a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>"#;
    let effect = "<a:effectStyle><a:effectLst/></a:effectStyle>";
    let font = format!(
        r#"<a:latin typeface="{}"/><a:ea typeface=""/><a:cs typeface=""/>"#,
        xml(look.font.as_deref().unwrap_or("Calibri"))
    );
    format!(
        r#"{XML_HEAD}<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="EuLLM"><a:themeElements><a:clrScheme name="EuLLM"><a:dk1><a:sysClr val="windowText" lastClr="000000"/></a:dk1><a:lt1><a:sysClr val="window" lastClr="FFFFFF"/></a:lt1>{}{}{}{}{}{}{}{}{}{}</a:clrScheme><a:fontScheme name="EuLLM"><a:majorFont>{font}</a:majorFont><a:minorFont>{font}</a:minorFont></a:fontScheme><a:fmtScheme name="EuLLM"><a:fillStyleLst>{fill}{fill}{fill}</a:fillStyleLst><a:lnStyleLst>{line}{line}{line}</a:lnStyleLst><a:effectStyleLst>{effect}{effect}{effect}</a:effectStyleLst><a:bgFillStyleLst>{fill}{fill}{fill}</a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>"#,
        color("dk2", "1F2937"),
        color("lt2", "F3F4F6"),
        color("accent1", &look.accent),
        color("accent2", &look.rule),
        color("accent3", "4F81BD"),
        color("accent4", "9BBB59"),
        color("accent5", "8064A2"),
        color("accent6", "F79646"),
        color("hlink", "0563C1"),
        color("folHlink", "954F72"),
    )
}
