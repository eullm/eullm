//! PowerPoint (`.pptx`): a slide per `Slide`, 16:9, its title and its lines
//! in text boxes on a blank layout, so that nothing depends on a template's
//! placeholders. The package holds what PowerPoint needs to open it: the
//! presentation, a slide master, its one layout, a theme and the slides.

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
        parts.push((format!("ppt/slides/slide{n}.xml"), slide_xml(slide)));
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

/// A slide: the title across the top, the lines in a box below it; the
/// text shrinks when it does not fit (`normAutofit`).
fn slide_xml(slide: &Slide) -> String {
    let mut tree = String::new();
    if !slide.title.is_empty() {
        tree.push_str(&text_box(
            2,
            "Title",
            (609600, 365760, 10972800, 1005840),
            &format!(r#"<a:p>{}</a:p>"#, runs(&slide.title, 3600, true, "003399")),
            "b",
        ));
    }
    if !slide.lines.is_empty() {
        let mut paragraphs = String::new();
        for line in &slide.lines {
            paragraphs.push_str(&match line {
                SlideLine::Bullet(t) => format!(
                    r#"<a:p><a:pPr marL="342900" indent="-342900"><a:buFont typeface="Arial"/><a:buChar char="•"/></a:pPr>{}</a:p>"#,
                    runs(t, 2000, false, "")
                ),
                SlideLine::Numbered(_, t) => format!(
                    r#"<a:p><a:pPr marL="457200" indent="-457200"><a:buFont typeface="+mj-lt"/><a:buAutoNum type="arabicPeriod"/></a:pPr>{}</a:p>"#,
                    runs(t, 2000, false, "")
                ),
                SlideLine::Text(t) => {
                    format!(r#"<a:p><a:pPr><a:buNone/></a:pPr>{}</a:p>"#, runs(t, 2000, false, ""))
                }
                SlideLine::Code(t) => format!(
                    r#"<a:p><a:pPr><a:buNone/></a:pPr><a:r><a:rPr lang="it-IT" sz="1400" dirty="0"><a:latin typeface="Consolas"/></a:rPr><a:t>{}</a:t></a:r></a:p>"#,
                    xml(t)
                ),
            });
        }
        tree.push_str(&text_box(
            3,
            "Body",
            (609600, 1554480, 10972800, 4846320),
            &paragraphs,
            "t",
        ));
    }
    format!(
        r#"{XML_HEAD}<p:sld {NS}><p:cSld><p:spTree>{EMPTY_TREE}{tree}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>"#
    )
}

/// A text box at `(x, y, width, height)` in EMU.
fn text_box(
    id: u32,
    name: &str,
    (x, y, cx, cy): (u64, u64, u64, u64),
    paragraphs: &str,
    anchor: &str,
) -> String {
    format!(
        r#"<p:sp><p:nvSpPr><p:cNvPr id="{id}" name="{name}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr><p:txBody><a:bodyPr wrap="square" anchor="{anchor}"><a:normAutofit/></a:bodyPr><a:lstStyle/>{paragraphs}</p:txBody></p:sp>"#
    )
}

/// A line's runs at `size` hundredths of a point, bold throughout when
/// `bold`, in `color` when one is given.
fn runs(text: &str, size: u32, bold: bool, color: &str) -> String {
    inlines(text)
        .iter()
        .map(|r: &Run| {
            let b = if bold || r.bold { r#" b="1""# } else { "" };
            let i = if r.italic { r#" i="1""# } else { "" };
            let mut children = String::new();
            if !color.is_empty() {
                children.push_str(&format!(r#"<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>"#));
            }
            if r.code {
                children.push_str(r#"<a:latin typeface="Consolas"/>"#);
            }
            format!(
                r#"<a:r><a:rPr lang="it-IT" sz="{size}"{b}{i} dirty="0">{children}</a:rPr><a:t>{}</a:t></a:r>"#,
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
