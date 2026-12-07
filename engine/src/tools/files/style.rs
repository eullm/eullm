//! The look a model chose for a file, in a front matter at the top of the
//! block, every key optional:
//!
//! ```text
//! ---
//! theme: dark
//! color: #0B6E4F
//! font: Georgia
//! ---
//! ```
//!
//! `theme` (or `tema`) `light`/`dark` (`chiaro`/`scuro`); `color` (`accent`,
//! `colore`) and `background` (`sfondo`) as `#RRGGBB`, `#RGB` or a colour's
//! name; `font` (`carattere`). Whatever is left out, or cannot be read,
//! keeps EuLLM's own look: EU blue, gold, Calibri. The model chooses the
//! look; the engine draws it, so no code the model writes is run.

/// What a front matter asked for.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Style {
    pub dark: bool,
    pub accent: Option<String>,
    pub background: Option<String>,
    pub font: Option<String>,
}

/// `source`'s front matter, read, and the text after it. A first `---`
/// line not followed by `key: value` lines and a closing `---` is no front
/// matter (a slide break, say) and the text is returned whole.
pub(crate) fn front_matter(source: &str) -> (Style, &str) {
    let mut style = Style::default();
    let trimmed = source.trim_start_matches(['\u{feff}', '\n', '\r', ' ']);
    let Some(rest) = trimmed.strip_prefix("---") else {
        return (style, source);
    };
    let Some(rest) = rest
        .strip_prefix('\n')
        .or_else(|| rest.strip_prefix("\r\n"))
    else {
        return (style, source);
    };
    let Some(end) = rest.find("\n---") else {
        return (style, source);
    };
    let head = &rest[..end];
    let lines: Vec<&str> = head
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.is_empty() || lines.len() > 20 || !lines.iter().all(|l| l.contains(':')) {
        return (style, source);
    }
    for line in lines {
        let (key, value) = line.split_once(':').unwrap_or((line, ""));
        let value = value.trim().trim_matches(['"', '\'']);
        match key.trim().to_lowercase().as_str() {
            "theme" | "tema" => {
                style.dark = matches!(
                    value.to_lowercase().as_str(),
                    "dark" | "scuro" | "nero" | "black"
                )
            }
            "color" | "colour" | "accent" | "colore" | "accento" => style.accent = color(value),
            "background" | "sfondo" => style.background = color(value),
            "font" | "carattere" | "typeface" => {
                let font: String = value
                    .chars()
                    .filter(|c| c.is_alphanumeric() || matches!(c, ' ' | '-'))
                    .take(40)
                    .collect();
                style.font = Some(font.trim().to_string()).filter(|f| !f.is_empty());
            }
            _ => {}
        }
    }
    let after = &rest[end + 4..];
    (style, after.strip_prefix('\n').unwrap_or(after))
}

/// A colour as `RRGGBB`: `#RRGGBB`, `#RGB`, or a colour's name in English
/// or Italian.
pub(crate) fn color(value: &str) -> Option<String> {
    let v = value.trim().trim_start_matches('#').to_lowercase();
    let named = match v.as_str() {
        "blue" | "blu" => "1D4ED8",
        "navy" => "1E3A8A",
        "green" | "verde" => "15803D",
        "teal" | "petrolio" => "0F766E",
        "red" | "rosso" => "B91C1C",
        "orange" | "arancione" => "EA580C",
        "purple" | "viola" => "7E22CE",
        "pink" | "rosa" => "DB2777",
        "black" | "nero" => "111827",
        "gray" | "grey" | "grigio" => "4B5563",
        "gold" | "oro" => "CA8A04",
        "eu" | "europe" | "europa" => "003399",
        _ => "",
    };
    if !named.is_empty() {
        return Some(named.to_string());
    }
    let hex = |s: &str| s.chars().all(|c| c.is_ascii_hexdigit());
    match v.len() {
        6 if hex(&v) => Some(v.to_uppercase()),
        3 if hex(&v) => Some(
            v.chars()
                .flat_map(|c| [c, c])
                .collect::<String>()
                .to_uppercase(),
        ),
        _ => None,
    }
}

/// The colours and font a file is drawn in.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Look {
    /// Titles, bands, table headers.
    pub accent: String,
    /// The rule under titles and the bullets.
    pub rule: String,
    /// Text on the accent.
    pub on_accent: String,
    pub background: String,
    pub text: String,
    pub muted: String,
    /// The typeface asked for, `None` for each format's own.
    pub font: Option<String>,
    pub dark: bool,
}

impl Look {
    pub(crate) fn of(style: &Style) -> Look {
        let accent = style.accent.clone().unwrap_or_else(|| "003399".into());
        // EuLLM's gold goes with its blue; a colour of the model's own is
        // its own rule.
        let rule = if style.accent.is_some() {
            accent.clone()
        } else {
            "FFCC00".into()
        };
        let background = style.background.clone().unwrap_or_else(|| {
            if style.dark {
                "111827".into()
            } else {
                "FFFFFF".into()
            }
        });
        let dark = style.dark || luminance(&background) < 0.4;
        Look {
            on_accent: if luminance(&accent) > 0.6 {
                "111827".into()
            } else {
                "FFFFFF".into()
            },
            rule: if dark && luminance(&rule) < 0.25 {
                "F3F4F6".into()
            } else {
                rule
            },
            text: if dark {
                "F3F4F6".into()
            } else {
                "1F2937".into()
            },
            muted: if dark {
                "9CA3AF".into()
            } else {
                "6B7280".into()
            },
            accent,
            background,
            font: style.font.clone(),
            dark,
        }
    }

    /// The accent as PDF's `r g b`, from 0 to 1.
    pub(crate) fn rgb(hex: &str) -> (f32, f32, f32) {
        let part =
            |i: usize| u8::from_str_radix(hex.get(i..i + 2).unwrap_or("00"), 16).unwrap_or(0);
        (
            f32::from(part(0)) / 255.0,
            f32::from(part(2)) / 255.0,
            f32::from(part(4)) / 255.0,
        )
    }

    /// Whether the font is a serif one, for the PDF's Times.
    pub(crate) fn serif(&self) -> bool {
        self.font.as_deref().is_some_and(|f| {
            let f = f.to_lowercase();
            [
                "serif",
                "times",
                "georgia",
                "garamond",
                "cambria",
                "palatino",
                "book",
                "baskerville",
            ]
            .iter()
            .any(|s| f.contains(s))
                && !f.contains("sans")
        })
    }
}

/// A colour's relative luminance, 0 for black to 1 for white.
fn luminance(hex: &str) -> f32 {
    let (r, g, b) = Look::rgb(hex);
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_front_matter_is_read_and_taken_off() {
        let (style, rest) =
            front_matter("---\ntema: scuro\ncolore: #0b6e4f\ncarattere: Georgia\n---\n# Titolo\n");
        assert!(style.dark);
        assert_eq!(style.accent.as_deref(), Some("0B6E4F"));
        assert_eq!(style.font.as_deref(), Some("Georgia"));
        assert_eq!(rest, "# Titolo\n");
        // A slide break at the top is not a front matter.
        let (style, rest) = front_matter("---\n# Uno\n---\n# Due\n");
        assert_eq!(style, Style::default());
        assert_eq!(rest, "---\n# Uno\n---\n# Due\n");
    }

    #[test]
    fn colours_by_code_or_name() {
        assert_eq!(color("#abc").as_deref(), Some("AABBCC"));
        assert_eq!(color("verde").as_deref(), Some("15803D"));
        assert_eq!(color("not a colour"), None);
        assert_eq!(color("#12345g"), None);
    }

    #[test]
    fn the_look_keeps_text_readable() {
        let light = Look::of(&Style {
            accent: Some("FDE68A".into()),
            ..Style::default()
        });
        // A pale accent takes dark text on it.
        assert_eq!(light.on_accent, "111827");
        let dark = Look::of(&Style {
            dark: true,
            ..Style::default()
        });
        assert_eq!(dark.background, "111827");
        assert_eq!(dark.text, "F3F4F6");
        assert!(
            Look::of(&Style {
                font: Some("Georgia".into()),
                ..Style::default()
            })
            .serif()
        );
        assert!(
            !Look::of(&Style {
                font: Some("Open Sans".into()),
                ..Style::default()
            })
            .serif()
        );
    }
}
