//! PowerPoint (`.pptx`): a slide per `Slide`, 16:9, drawn with shapes and
//! text boxes on a blank layout, so that nothing depends on a template's
//! placeholders. The first slide is a cover (EU blue, the title large in
//! white over a gold rule); the others have their title on a blue band,
//! their lines below it, tables as tables (a blue header, banded rows), and
//! their number at the foot. The package holds what PowerPoint needs to
//! open it: the presentation, a slide master, its one layout, a theme and
//! the slides.

use super::{Run, Slide, SlideLine, XML_HEAD, inlines, xml, zip_of};

pub(super) const PPTX_MIME: &str =
    "application/vnd.openxmlformats-officedocument.presentationml.presentation";

const NS: &str = r#"xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main""#;
const REL: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const EMPTY_TREE: &str = r#"<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>"#;

/// A presentation of `slides`.
pub(super) fn pptx(slides: &[Slide]) -> std::io::Result<Vec<u8>> {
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
            slide_xml(slide, i, slides.len()),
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
        ("ppt/theme/theme1.xml", theme()),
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
const BLUE: &str = "003399";
const GOLD: &str = "FFCC00";
const INK: &str = "1F2937";
const GREY: &str = "6B7280";

/// A slide's XML: the cover when `index` is 0, else a content slide.
fn slide_xml(slide: &Slide, index: usize, total: usize) -> String {
    let mut ids = 2u32..;
    let mut next = || ids.next().unwrap_or(2);
    let mut tree = String::new();
    if index == 0 {
        tree.push_str(&rect(next(), 0, 0, SLIDE_W, SLIDE_H, BLUE));
        tree.push_str(&rect(next(), SIDE, 3_520_440, 1_828_800, 54_864, GOLD));
        if !slide.title.is_empty() {
            let title = format!(
                r#"<a:p>{}</a:p>"#,
                runs(&slide.title, 4400, true, false, "FFFFFF")
            );
            tree.push_str(&text_box(
                next(),
                (SIDE, 1_371_600, SLIDE_W - 2 * SIDE, 2_057_400),
                &title,
                "b",
            ));
        }
        let text: String = slide
            .lines
            .iter()
            .filter(|l| !matches!(l, SlideLine::Table(_)))
            .map(|l| {
                paragraph(
                    l,
                    if slide.lines.len() <= 4 { 2400 } else { 2000 },
                    "E5EAF7",
                    true,
                )
            })
            .collect();
        if !text.is_empty() {
            tree.push_str(&text_box(
                next(),
                (SIDE, 3_749_040, SLIDE_W - 2 * SIDE, 2_286_000),
                &text,
                "t",
            ));
        }
    } else {
        tree.push_str(&rect(next(), 0, 0, SLIDE_W, BAND_H, BLUE));
        tree.push_str(&rect(next(), 0, BAND_H, SLIDE_W, 45_720, GOLD));
        if !slide.title.is_empty() {
            let title = format!(
                r#"<a:p>{}</a:p>"#,
                runs(&slide.title, 2800, true, false, "FFFFFF")
            );
            tree.push_str(&text_box(
                next(),
                (SIDE, 91_440, SLIDE_W - 2 * SIDE, BAND_H - 182_880),
                &title,
                "ctr",
            ));
        }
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
        let top = BAND_H + 320_040;
        let bottom = SLIDE_H - 548_640;
        // The text above the tables, as tall as its lines want, at most half
        // the room when there is a table; the tables share what is left.
        let text_h = if tables.is_empty() {
            bottom - top
        } else {
            (text_lines.len() as u64 * 420_624).min((bottom - top) / 2)
        };
        if !text_lines.is_empty() {
            let text: String = text_lines
                .iter()
                .map(|l| {
                    paragraph(
                        l,
                        if text_lines.len() <= 6 { 2400 } else { 2000 },
                        INK,
                        false,
                    )
                })
                .collect();
            tree.push_str(&text_box(
                next(),
                (SIDE, top, SLIDE_W - 2 * SIDE, text_h),
                &text,
                "t",
            ));
        }
        let mut y = if text_lines.is_empty() {
            top
        } else {
            top + text_h + 91_440
        };
        let room = bottom.saturating_sub(y) / tables.len().max(1) as u64;
        for rows in tables {
            let (frame, height) = table(next(), rows, y, room);
            tree.push_str(&frame);
            y += height + 182_880;
        }
        let number = format!(
            r#"<a:p><a:pPr algn="r"/>{}</a:p>"#,
            runs(
                &format!("{} / {total}", index + 1),
                1200,
                false,
                false,
                GREY
            )
        );
        tree.push_str(&text_box(
            next(),
            (
                SLIDE_W - SIDE - 1_828_800,
                SLIDE_H - 457_200,
                1_828_800,
                320_040,
            ),
            &number,
            "ctr",
        ));
    }
    format!(
        r#"{XML_HEAD}<p:sld {NS}><p:cSld><p:spTree>{EMPTY_TREE}{tree}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>"#
    )
}

/// A line of a slide as a paragraph, `size` in hundredths of a point.
fn paragraph(line: &SlideLine, size: u32, color: &str, on_dark: bool) -> String {
    let mark = if on_dark { GOLD } else { BLUE };
    let quote = if on_dark { "C7D2F0" } else { GREY };
    let space = r#"<a:spcBef><a:spcPts val="600"/></a:spcBef>"#;
    match line {
        SlideLine::Bullet(t) => format!(
            r#"<a:p><a:pPr marL="342900" indent="-342900">{space}<a:buClr><a:srgbClr val="{mark}"/></a:buClr><a:buFont typeface="Arial"/><a:buChar char="•"/></a:pPr>{}</a:p>"#,
            runs(t, size, false, false, color)
        ),
        SlideLine::Numbered(_, t) => format!(
            r#"<a:p><a:pPr marL="457200" indent="-457200">{space}<a:buClr><a:srgbClr val="{mark}"/></a:buClr><a:buFont typeface="+mj-lt"/><a:buAutoNum type="arabicPeriod"/></a:pPr>{}</a:p>"#,
            runs(t, size, false, false, color)
        ),
        SlideLine::Text(t) => format!(
            r#"<a:p><a:pPr>{space}<a:buNone/></a:pPr>{}</a:p>"#,
            runs(t, size, false, false, color)
        ),
        SlideLine::Quote(t) => format!(
            r#"<a:p><a:pPr marL="228600">{space}<a:buNone/></a:pPr>{}</a:p>"#,
            runs(t, size, false, true, quote)
        ),
        SlideLine::Code(t) => format!(
            r#"<a:p><a:pPr><a:buNone/></a:pPr><a:r><a:rPr lang="it-IT" sz="{}" dirty="0"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:latin typeface="Consolas"/></a:rPr><a:t>{}</a:t></a:r></a:p>"#,
            size * 7 / 10,
            xml(t)
        ),
        SlideLine::Table(_) => String::new(),
    }
}

/// A filled rectangle without an outline.
fn rect(id: u32, x: u64, y: u64, cx: u64, cy: u64, fill: &str) -> String {
    format!(
        r#"<p:sp><p:nvSpPr><p:cNvPr id="{id}" name="Shape {id}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="{fill}"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr></p:sp>"#
    )
}

/// A text box at `(x, y, width, height)` in EMU; the text shrinks when it
/// does not fit (`normAutofit`).
fn text_box(
    id: u32,
    (x, y, cx, cy): (u64, u64, u64, u64),
    paragraphs: &str,
    anchor: &str,
) -> String {
    format!(
        r#"<p:sp><p:nvSpPr><p:cNvPr id="{id}" name="Text {id}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr><p:txBody><a:bodyPr wrap="square" lIns="0" rIns="0" anchor="{anchor}"><a:normAutofit/></a:bodyPr><a:lstStyle/>{paragraphs}</p:txBody></p:sp>"#
    )
}

/// A table at `y` across the slide, no taller than `room` when its rows
/// can shrink to fit: the first row a blue header when there is more than
/// one, the others banded. Returns the frame and its height.
fn table(id: u32, rows: &[Vec<String>], y: u64, room: u64) -> (String, u64) {
    let columns = rows.iter().map(Vec::len).max().unwrap_or(0).max(1) as u64;
    let width = SLIDE_W - 2 * SIDE;
    let col_w = width / columns;
    let row_h = (room / rows.len().max(1) as u64).clamp(274_320, 457_200);
    let size = match row_h {
        0..365_760 => 1200,
        365_760..457_200 => 1400,
        _ => 1600,
    };
    let grid: String = (0..columns)
        .map(|_| format!(r#"<a:gridCol w="{col_w}"/>"#))
        .collect();
    let header = rows.len() > 1;
    let mut body = String::new();
    for (r, row) in rows.iter().enumerate() {
        let (fill, color, bold) = match (header && r == 0, r % 2) {
            (true, _) => (BLUE, "FFFFFF", true),
            (false, 1) => ("F3F4F6", INK, false),
            _ => ("FFFFFF", INK, false),
        };
        body.push_str(&format!(r#"<a:tr h="{row_h}">"#));
        for c in 0..columns as usize {
            let text = row.get(c).map(String::as_str).unwrap_or("");
            body.push_str(&format!(
                r#"<a:tc><a:txBody><a:bodyPr/><a:lstStyle/><a:p>{}</a:p></a:txBody><a:tcPr marL="91440" marR="91440" marT="45720" marB="45720" anchor="ctr"><a:solidFill><a:srgbClr val="{fill}"/></a:solidFill></a:tcPr></a:tc>"#,
                runs(text, size, bold, false, color)
            ));
        }
        body.push_str("</a:tr>");
    }
    let height = row_h * rows.len() as u64;
    let frame = format!(
        r#"<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{id}" name="Table {id}"/><p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x="{SIDE}" y="{y}"/><a:ext cx="{width}" cy="{height}"/></p:xfrm><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl><a:tblPr firstRow="1" bandRow="1"/><a:tblGrid>{grid}</a:tblGrid>{body}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>"#
    );
    (frame, height)
}

/// A line's runs at `size` hundredths of a point in `color`, bold
/// throughout when `bold`, italic when `italic`.
fn runs(text: &str, size: u32, bold: bool, italic: bool, color: &str) -> String {
    inlines(text)
        .iter()
        .map(|r: &Run| {
            let b = if bold || r.bold { r#" b="1""# } else { "" };
            let i = if italic || r.italic { r#" i="1""# } else { "" };
            let font = if r.code { r#"<a:latin typeface="Consolas"/>"# } else { "" };
            format!(
                r#"<a:r><a:rPr lang="it-IT" sz="{size}"{b}{i} dirty="0"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>{font}</a:rPr><a:t>{}</a:t></a:r>"#,
                xml(&r.text)
            )
        })
        .collect()
}

/// A plain theme: Office's colour roles, Calibri, flat fills.
fn theme() -> String {
    let color = |name: &str, rgb: &str| format!(r#"<a:{name}><a:srgbClr val="{rgb}"/></a:{name}>"#);
    let fill = r#"<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>"#;
    let line = r#"<a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>"#;
    let effect = "<a:effectStyle><a:effectLst/></a:effectStyle>";
    let font = r#"<a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/>"#;
    format!(
        r#"{XML_HEAD}<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="EuLLM"><a:themeElements><a:clrScheme name="EuLLM"><a:dk1><a:sysClr val="windowText" lastClr="000000"/></a:dk1><a:lt1><a:sysClr val="window" lastClr="FFFFFF"/></a:lt1>{}{}{}{}{}{}{}{}{}{}</a:clrScheme><a:fontScheme name="EuLLM"><a:majorFont>{font}</a:majorFont><a:minorFont>{font}</a:minorFont></a:fontScheme><a:fmtScheme name="EuLLM"><a:fillStyleLst>{fill}{fill}{fill}</a:fillStyleLst><a:lnStyleLst>{line}{line}{line}</a:lnStyleLst><a:effectStyleLst>{effect}{effect}{effect}</a:effectStyleLst><a:bgFillStyleLst>{fill}{fill}{fill}</a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>"#,
        color("dk2", "1F2937"),
        color("lt2", "F3F4F6"),
        color("accent1", "003399"),
        color("accent2", "FFCC00"),
        color("accent3", "4F81BD"),
        color("accent4", "9BBB59"),
        color("accent5", "8064A2"),
        color("accent6", "F79646"),
        color("hlink", "0563C1"),
        color("folHlink", "954F72"),
    )
}
