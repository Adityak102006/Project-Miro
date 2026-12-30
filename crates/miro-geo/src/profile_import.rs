//! Lightweight pure-Rust SVG path and DXF 2D profile importers for wedding bands.
//!
//! Converts closed/open 2D contours into normalized `(r, z)` points in `[-1, 1]`
//! where `r` is radial thickness offset and `z` is axial band-width offset.

use glam::Vec2;

/// Parse a subset of SVG path `d` commands (`M`, `m`, `L`, `l`, `H`, `h`, `V`, `v`, `Q`, `C`, `Z`).
pub fn parse_svg_profile(d: &str) -> Result<Vec<Vec2>, String> {
    let tokens = tokenize_svg(d);
    let mut i = 0usize;
    let mut cmd = b'\0';
    let mut cur = Vec2::ZERO;
    let mut start = Vec2::ZERO;
    let mut pts = Vec::new();

    let next_f = |i: &mut usize| -> Option<f32> {
        let s = tokens.get(*i)?;
        let v = s.parse::<f32>().ok()?;
        *i += 1;
        Some(v)
    };

    while i < tokens.len() {
        let tok = tokens[i];
        if tok.len() == 1 && tok.as_bytes()[0].is_ascii_alphabetic() {
            cmd = tok.as_bytes()[0];
            i += 1;
        }
        match cmd {
            b'M' | b'm' => {
                let (Some(x), Some(y)) = (next_f(&mut i), next_f(&mut i)) else {
                    break;
                };
                cur = if cmd == b'm' { cur + Vec2::new(x, y) } else { Vec2::new(x, y) };
                start = cur;
                pts.push(cur);
                cmd = if cmd == b'm' { b'l' } else { b'L' };
            }
            b'L' | b'l' => {
                let (Some(x), Some(y)) = (next_f(&mut i), next_f(&mut i)) else {
                    break;
                };
                cur = if cmd == b'l' { cur + Vec2::new(x, y) } else { Vec2::new(x, y) };
                pts.push(cur);
            }
            b'H' | b'h' => {
                let Some(x) = next_f(&mut i) else { break };
                cur.x = if cmd == b'h' { cur.x + x } else { x };
                pts.push(cur);
            }
            b'V' | b'v' => {
                let Some(y) = next_f(&mut i) else { break };
                cur.y = if cmd == b'v' { cur.y + y } else { y };
                pts.push(cur);
            }
            b'Q' => {
                let (Some(cx), Some(cy), Some(x), Some(y)) = (
                    next_f(&mut i),
                    next_f(&mut i),
                    next_f(&mut i),
                    next_f(&mut i),
                ) else {
                    break;
                };
                let p0 = cur;
                let p1 = Vec2::new(cx, cy);
                let p2 = Vec2::new(x, y);
                for s in 1..=6 {
                    let t = s as f32 / 6.0;
                    let it = 1.0 - t;
                    pts.push(p0 * (it * it) + p1 * (2.0 * it * t) + p2 * (t * t));
                }
                cur = p2;
            }
            b'C' => {
                let (Some(c1x), Some(c1y), Some(c2x), Some(c2y), Some(x), Some(y)) = (
                    next_f(&mut i),
                    next_f(&mut i),
                    next_f(&mut i),
                    next_f(&mut i),
                    next_f(&mut i),
                    next_f(&mut i),
                ) else {
                    break;
                };
                let p0 = cur;
                let p1 = Vec2::new(c1x, c1y);
                let p2 = Vec2::new(c2x, c2y);
                let p3 = Vec2::new(x, y);
                for s in 1..=8 {
                    let t = s as f32 / 8.0;
                    let it = 1.0 - t;
                    pts.push(
                        p0 * (it * it * it)
                            + p1 * (3.0 * it * it * t)
                            + p2 * (3.0 * it * t * t)
                            + p3 * (t * t * t),
                    );
                }
                cur = p3;
            }
            b'Z' | b'z' => {
                cur = start;
                cmd = b'\0';
            }
            _ => {
                i += 1;
            }
        }
    }

    normalize_profile(pts)
}

/// Parse 2D vertices from ASCII DXF `LWPOLYLINE`, `VERTEX`, or `LINE` group codes.
pub fn parse_dxf_profile(text: &str) -> Result<Vec<Vec2>, String> {
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    let mut pts = Vec::new();
    let mut i = 0usize;
    let mut in_entity = false;
    let mut pending_x: Option<f32> = None;

    while i + 1 < lines.len() {
        let code = lines[i];
        let val = lines[i + 1];
        i += 2;
        if code == "0" {
            in_entity = matches!(val, "LWPOLYLINE" | "VERTEX" | "LINE");
            pending_x = None;
            continue;
        }
        if !in_entity {
            continue;
        }
        match code {
            "10" | "11" => {
                pending_x = val.parse::<f32>().ok();
            }
            "20" | "21" => {
                if let (Some(x), Ok(y)) = (pending_x.take(), val.parse::<f32>()) {
                    pts.push(Vec2::new(x, y));
                }
            }
            _ => {}
        }
    }

    normalize_profile(pts)
}

fn normalize_profile(mut pts: Vec<Vec2>) -> Result<Vec<Vec2>, String> {
    pts.dedup_by(|a, b| (*a - *b).length_squared() < 1e-8);
    if pts.len() < 3 {
        return Err("profile must contain at least 3 distinct points".into());
    }
    let mut min = Vec2::splat(f32::INFINITY);
    let mut max = Vec2::splat(f32::NEG_INFINITY);
    for p in &pts {
        min = min.min(*p);
        max = max.max(*p);
    }
    let center = (min + max) * 0.5;
    let half = ((max - min) * 0.5).max(Vec2::splat(1e-4));
    for p in &mut pts {
        p.x = (p.x - center.x) / half.x;
        p.y = (p.y - center.y) / half.y;
    }
    Ok(pts)
}

fn tokenize_svg(d: &str) -> Vec<&str> {
    let bytes = d.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || b == b',' {
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() {
            tokens.push(&d[i..i + 1]);
            i += 1;
            continue;
        }
        let start = i;
        if b == b'-' || b == b'+' {
            i += 1;
        }
        let mut seen_dot = false;
        while i < bytes.len() {
            let c = bytes[i];
            if c.is_ascii_digit() {
                i += 1;
            } else if c == b'.' && !seen_dot {
                seen_dot = true;
                i += 1;
            } else {
                break;
            }
        }
        if i > start {
            tokens.push(&d[start..i]);
        } else {
            i += 1;
        }
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_svg_and_dxf_profiles() {
        let svg = parse_svg_profile("M 0 0 L 2 0 L 2 4 L 0 4 Z").unwrap();
        assert_eq!(svg.len(), 4);
        assert!((svg[0].x + 1.0).abs() < 1e-4);

        let dxf = "0\nLWPOLYLINE\n10\n0\n20\n0\n10\n2\n20\n0\n10\n1\n20\n2\n0\nENDSEC\n";
        let pts = parse_dxf_profile(dxf).unwrap();
        assert_eq!(pts.len(), 3);
    }
}
