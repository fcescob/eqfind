use std::cmp::Ordering;

use crate::unicode_tables::{DECIMAL_ZEROS, NFKC_ASCII_RUNS, NFKC_ASCII_WORDS, NOT_PRINTABLE, WORD, XID_CONTINUE, XID_START};

fn in_ranges(table: &[(u32, u32)], c: char) -> bool {
    let c = c as u32;
    table
        .binary_search_by(|&(lo, hi)| {
            if hi < c {
                Ordering::Less
            } else if lo > c {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        })
        .is_ok()
}

fn is_printable(c: char) -> bool {
    !in_ranges(NOT_PRINTABLE, c)
}

pub(crate) fn printable(s: &str) -> bool {
    s.chars().all(is_printable)
}

pub(crate) fn sanitize(s: &str) -> String {
    s.chars().map(|c| if is_printable(c) { c } else { ' ' }).collect()
}

fn is_identifier_start(c: char) -> bool {
    in_ranges(XID_START, c)
}

fn is_identifier_continue(c: char) -> bool {
    in_ranges(XID_CONTINUE, c)
}

pub(crate) fn is_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    chars.next().is_some_and(is_identifier_start) && chars.all(is_identifier_continue)
}

pub(crate) fn is_word(c: char) -> bool {
    in_ranges(WORD, c)
}

pub(crate) fn decimal_digit(c: char) -> Option<u8> {
    let c = c as u32;
    let at = DECIMAL_ZEROS.partition_point(|&zero| zero <= c).checked_sub(1)?;
    let offset = c - DECIMAL_ZEROS[at];
    (offset < 10).then_some(offset as u8)
}

fn is_space(c: char) -> bool {
    matches!(c,
        '\t'..='\r' | '\x1c'..='\x1f' | ' ' | '\u{85}' | '\u{a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}'
        | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}')
}

pub(crate) fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

pub(crate) fn nfkc_ascii(c: char, out: &mut String) -> bool {
    if c.is_ascii() {
        out.push(c);
        return true;
    }
    let code = c as u32;
    let at = NFKC_ASCII_RUNS.partition_point(|&(first, _, _)| first <= code);
    if let Some(&(first, last, image)) = at.checked_sub(1).map(|i| &NFKC_ASCII_RUNS[i])
        && code <= last
    {
        out.push((image + (code - first) as u8) as char);
        return true;
    }
    match NFKC_ASCII_WORDS.binary_search_by_key(&code, |&(c, _)| c) {
        Ok(i) => {
            out.push_str(NFKC_ASCII_WORDS[i].1);
            true
        }
        Err(_) => false,
    }
}

pub(crate) fn repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if is_printable(c) => out.push(c),
            c => {
                let code = c as u32;
                if code < 0x100 {
                    out.push_str(&format!("\\x{code:02x}"));
                } else if code < 0x10000 {
                    out.push_str(&format!("\\u{code:04x}"));
                } else {
                    out.push_str(&format!("\\U{code:08x}"));
                }
            }
        }
    }
    out.push(quote);
    out
}

fn digits_and_point(scientific: &str) -> (bool, String, i32) {
    let (negative, body) = match scientific.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, scientific),
    };
    let (mantissa, exponent) = body.split_once('e').expect("scientific notation");
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let exponent: i32 = exponent.parse().expect("decimal exponent");
    (negative, digits, exponent + 1)
}

pub(crate) fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0. { "inf".into() } else { "-inf".into() };
    }
    let (negative, digits, point) = digits_and_point(&format!("{x:e}"));
    let mut out = String::new();
    if negative {
        out.push('-');
    }
    let count = digits.len() as i32;
    if point <= -4 || point > 16 {
        out.push_str(&digits[..1]);
        if count > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let exponent = point - 1;
        out.push_str(&format!("e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.abs()));
    } else if point <= 0 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', (-point) as usize));
        out.push_str(&digits);
    } else if point >= count {
        out.push_str(&digits);
        out.extend(std::iter::repeat_n('0', (point - count) as usize));
        out.push_str(".0");
    } else {
        out.push_str(&digits[..point as usize]);
        out.push('.');
        out.push_str(&digits[point as usize..]);
    }
    out
}

pub fn number(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0. { "inf".into() } else { "-inf".into() };
    }
    if x == 0. {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    const PRECISION: i32 = 8;
    let (negative, digits, point) = digits_and_point(&format!("{x:.7e}"));
    let exponent = point - 1;
    let significant = digits.trim_end_matches('0');
    let mut out = String::new();
    if negative {
        out.push('-');
    }
    if (-4..PRECISION).contains(&exponent) {
        if point <= 0 {
            out.push_str("0.");
            out.extend(std::iter::repeat_n('0', (-point) as usize));
            out.push_str(significant);
        } else if point as usize >= significant.len() {
            out.push_str(&digits[..point as usize]);
        } else {
            out.push_str(&significant[..point as usize]);
            out.push('.');
            out.push_str(&significant[point as usize..]);
        }
    } else {
        out.push_str(&significant[..1]);
        if significant.len() > 1 {
            out.push('.');
            out.push_str(&significant[1..]);
        }
        out.push_str(&format!("e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.abs()));
    }
    out
}

fn numeric_text(s: &str) -> Option<String> {
    let mut out = String::with_capacity(s.len());
    if s.is_ascii() {
        out.push_str(s);
    } else {
        for c in s.chars() {
            if (c as u32) < 127 {
                out.push(c);
            } else if is_space(c) {
                out.push(' ');
            } else {
                out.push((b'0' + decimal_digit(c)?) as char);
            }
        }
    }
    let trimmed = out.trim_matches(|c| matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r'));
    Some(trimmed.to_owned())
}

fn without_underscores(s: &str) -> Option<String> {
    if !s.contains('_') {
        return Some(s.to_owned());
    }
    let mut out = String::with_capacity(s.len());
    let mut previous = '\0';
    for c in s.chars() {
        if c == '_' {
            if !previous.is_ascii_digit() {
                return None;
            }
        } else {
            if previous == '_' && !c.is_ascii_digit() {
                return None;
            }
            out.push(c);
        }
        previous = c;
    }
    (previous != '_').then_some(out)
}

pub(crate) fn parse_float(s: &str) -> Option<f64> {
    let text = without_underscores(&numeric_text(s)?)?;
    let (negative, body) = match text.as_bytes().first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, &text[..]),
    };
    let lower = body.to_ascii_lowercase();
    let magnitude = match lower.as_str() {
        "inf" | "infinity" => f64::INFINITY,
        "nan" => f64::NAN,
        _ => {
            let bytes = body.as_bytes();
            let mut at = 0;
            let digits = |at: &mut usize| {
                let start = *at;
                while bytes.get(*at).is_some_and(u8::is_ascii_digit) {
                    *at += 1;
                }
                *at - start
            };
            let mut mantissa = digits(&mut at);
            if bytes.get(at) == Some(&b'.') {
                at += 1;
                mantissa += digits(&mut at);
            }
            if mantissa == 0 {
                return None;
            }
            if matches!(bytes.get(at), Some(b'e' | b'E')) {
                at += 1;
                if matches!(bytes.get(at), Some(b'+' | b'-')) {
                    at += 1;
                }
                if digits(&mut at) == 0 {
                    return None;
                }
            }
            if at != bytes.len() {
                return None;
            }
            body.parse::<f64>().ok()?
        }
    };
    Some(if negative { -magnitude } else { magnitude })
}

pub(crate) const MAX_INT_DIGITS: usize = 4300;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BigInt {
    negative: bool,
    magnitude: String,
}

impl BigInt {
    pub(crate) fn from_digits(negative: bool, digits: &str) -> BigInt {
        debug_assert!(!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()));
        let magnitude = digits.trim_start_matches('0');
        if magnitude.is_empty() { BigInt { negative: false, magnitude: "0".into() } } else { BigInt { negative, magnitude: magnitude.to_owned() } }
    }

    pub(crate) fn from_usize(n: usize) -> BigInt {
        BigInt { negative: false, magnitude: n.to_string() }
    }

    pub(crate) fn is_negative(&self) -> bool {
        self.negative
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.magnitude == "0"
    }

    pub(crate) fn to_f64(&self) -> Option<f64> {
        let value: f64 = self.magnitude.parse().expect("decimal digits");
        value.is_finite().then_some(if self.negative { -value } else { value })
    }

    pub(crate) fn limbs(&self) -> Vec<u32> {
        let mut limbs: Vec<u32> = vec![0];
        let bytes = self.magnitude.as_bytes();
        let mut at = 0;
        while at < bytes.len() {
            let take = (bytes.len() - at).min(9);
            let chunk: u64 = self.magnitude[at..at + take].parse().expect("decimal digits");
            let mut carry = chunk;
            let scale = 10u64.pow(take as u32);
            for limb in &mut limbs {
                let value = u64::from(*limb) * scale + carry;
                *limb = value as u32;
                carry = value >> 32;
            }
            if carry != 0 {
                limbs.push(carry as u32);
            }
            at += take;
        }
        limbs
    }
}

impl std::fmt::Display for BigInt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.negative {
            f.write_str("-")?;
        }
        f.write_str(&self.magnitude)
    }
}

pub(crate) fn parse_int(s: &str) -> Option<BigInt> {
    let text = numeric_text(s)?;
    let (negative, body) = match text.as_bytes().first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, &text[..]),
    };
    if !body.as_bytes().first()?.is_ascii_digit() {
        return None;
    }
    let digits = without_underscores(body)?;
    if !digits.bytes().all(|b| b.is_ascii_digit()) || digits.len() > MAX_INT_DIGITS {
        return None;
    }
    Some(BigInt::from_digits(negative, &digits))
}

pub(crate) fn path_text(s: &str) -> String {
    let root = if s.starts_with("//") && !s.starts_with("///") {
        "//"
    } else if s.starts_with('/') {
        "/"
    } else {
        ""
    };
    let parts: Vec<&str> = s.split('/').filter(|part| !part.is_empty() && *part != ".").collect();
    let joined = format!("{root}{}", parts.join("/"));
    if joined.is_empty() { ".".into() } else { joined }
}
