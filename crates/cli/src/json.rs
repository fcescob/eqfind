use std::collections::HashSet;

use crate::fault::{Fault, Outcome};
use crate::pytext::{BigInt, MAX_INT_DIGITS, float_repr, parse_float, repr};

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Value {
    Null,
    Bool(bool),
    Int(BigInt),
    Float(f64),
    Str(String),
    List(Vec<Value>),
    Dict(Vec<(String, Value)>),
}

impl Value {
    pub(crate) fn int(n: usize) -> Value {
        Value::Int(BigInt::from_usize(n))
    }

    pub(crate) fn str(s: impl Into<String>) -> Value {
        Value::Str(s.into())
    }

    pub(crate) fn optional(x: Option<f64>) -> Value {
        x.map_or(Value::Null, Value::Float)
    }

    pub(crate) fn type_name(&self) -> &'static str {
        match self {
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Int(_) => "integer",
            Value::Float(_) => "number",
            Value::Str(_) => "string",
            Value::List(_) => "array",
            Value::Dict(_) => "object",
        }
    }

    pub(crate) fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Dict(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub(crate) fn item(&self, key: &str) -> Outcome<&Value> {
        match self {
            Value::Dict(_) => self.get(key).ok_or_else(|| Fault::key(key)),
            other => Err(Fault::shape(format!("expected an object, got {}", other.type_name()))),
        }
    }

    pub(crate) fn truthy(&self) -> bool {
        match self {
            Value::Null => false,
            Value::Bool(b) => *b,
            Value::Int(n) => !n.is_zero(),
            Value::Float(x) => *x != 0.,
            Value::Str(s) => !s.is_empty(),
            Value::List(items) => !items.is_empty(),
            Value::Dict(members) => !members.is_empty(),
        }
    }

    pub(crate) fn to_float(&self) -> Outcome<f64> {
        match self {
            Value::Bool(b) => Ok(f64::from(u8::from(*b))),
            Value::Int(n) => n.to_f64().ok_or_else(|| Fault::overflow("int too large to convert to float")),
            Value::Float(x) => Ok(*x),
            Value::Str(s) => parse_float(s).ok_or_else(|| Fault::value(format!("could not convert string to float: {}", repr(s)))),
            other => Err(Fault::shape(format!("expected a number, got {}", other.type_name()))),
        }
    }

    pub(crate) fn text(&self) -> String {
        match self {
            Value::Str(s) => s.clone(),
            other => other.repr(),
        }
    }

    pub(crate) fn repr(&self) -> String {
        match self {
            Value::Null => "None".into(),
            Value::Bool(true) => "True".into(),
            Value::Bool(false) => "False".into(),
            Value::Int(n) => n.to_string(),
            Value::Float(x) => float_repr(*x),
            Value::Str(s) => repr(s),
            Value::List(items) => {
                let parts: Vec<String> = items.iter().map(Value::repr).collect();
                format!("[{}]", parts.join(", "))
            }
            Value::Dict(members) => {
                let parts: Vec<String> = members.iter().map(|(k, v)| format!("{}: {}", repr(k), v.repr())).collect();
                format!("{{{}}}", parts.join(", "))
            }
        }
    }
}

pub(crate) const FILE_DEPTH: usize = 9997;
pub(crate) const ARGUMENT_DEPTH: usize = 9994;
const HOOK_LEVELS: usize = 2;

struct Decoder<'a> {
    text: &'a [char],
    max_depth: usize,
}

impl Decoder<'_> {
    fn error(&self, message: &str, at: usize) -> Fault {
        let before = &self.text[..at.min(self.text.len())];
        let line = before.iter().filter(|c| **c == '\n').count() + 1;
        let column = match before.iter().rposition(|c| *c == '\n') {
            Some(newline) => at - newline,
            None => at + 1,
        };
        Fault::value(format!("{message}: line {line} column {column} (char {at})"))
    }

    fn expecting_value(&self, at: usize) -> Fault {
        self.error("Expecting value", at)
    }

    fn skip_whitespace(&self, mut at: usize) -> usize {
        while matches!(self.text.get(at), Some(' ' | '\t' | '\n' | '\r')) {
            at += 1;
        }
        at
    }

    fn starts_with(&self, at: usize, word: &str) -> bool {
        let mut chars = word.chars();
        (0..word.len()).all(|i| self.text.get(at + i).copied() == chars.next())
    }

    fn hex4(&self, at: usize) -> Option<u32> {
        let mut value = 0;
        for i in 0..4 {
            value = value << 4 | self.text.get(at + i)?.to_digit(16)?;
        }
        Some(value)
    }

    fn string(&self, begin: usize) -> Outcome<(String, usize)> {
        let len = self.text.len();
        let mut out = String::new();
        let mut end = begin + 1;
        loop {
            let mut next = end;
            let mut stop = None;
            while next < len {
                let c = self.text[next];
                if c == '"' || c == '\\' {
                    stop = Some(c);
                    break;
                }
                if c <= '\x1f' {
                    return Err(self.error("Invalid control character at", next));
                }
                next += 1;
            }
            let Some(stop) = stop else { return Err(self.error("Unterminated string starting at", begin)) };
            out.extend(&self.text[end..next]);
            next += 1;
            if stop == '"' {
                return Ok((out, next));
            }
            if next == len {
                return Err(self.error("Unterminated string starting at", begin));
            }
            let c = self.text[next];
            if c != 'u' {
                end = next + 1;
                out.push(match c {
                    '"' | '\\' | '/' => c,
                    'b' => '\x08',
                    'f' => '\x0c',
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    _ => return Err(self.error("Invalid \\escape", end - 2)),
                });
                continue;
            }
            next += 1;
            end = next + 4;
            let invalid = || self.error("Invalid \\uXXXX escape", next - 1);
            if end >= len {
                return Err(invalid());
            }
            let mut code = self.hex4(next).ok_or_else(invalid)?;
            if (0xd800..0xdc00).contains(&code) && end + 6 < len && self.text[end] == '\\' && self.text[end + 1] == 'u' {
                let low = self.hex4(end + 2).ok_or_else(|| self.error("Invalid \\uXXXX escape", end + 1))?;
                if (0xdc00..0xe000).contains(&low) {
                    code = 0x10000 + ((code - 0xd800) << 10 | (low - 0xdc00));
                    end += 6;
                }
            }
            out.push(char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER));
        }
    }

    fn number(&self, start: usize) -> Outcome<(Value, usize)> {
        let digit = |at: usize| self.text.get(at).is_some_and(char::is_ascii_digit);
        let mut at = start;
        if self.text[at] == '-' {
            at += 1;
        }
        match self.text.get(at) {
            Some('1'..='9') => {
                while digit(at) {
                    at += 1;
                }
            }
            Some('0') => at += 1,
            _ => return Err(self.expecting_value(start)),
        }
        let mut is_float = false;
        if self.text.get(at) == Some(&'.') && digit(at + 1) {
            is_float = true;
            at += 2;
            while digit(at) {
                at += 1;
            }
        }
        if matches!(self.text.get(at), Some('e' | 'E')) {
            let mut exponent = at + 1;
            if matches!(self.text.get(exponent), Some('+' | '-')) {
                exponent += 1;
            }
            if digit(exponent) {
                is_float = true;
                at = exponent;
                while digit(at) {
                    at += 1;
                }
            }
        }
        let literal: String = self.text[start..at].iter().collect();
        if is_float {
            let value = parse_float(&literal).expect("JSON number grammar");
            if !value.is_finite() {
                return Err(Fault::value("JSON numbers must be finite"));
            }
            return Ok((Value::Float(value), at));
        }
        let (negative, digits) = match literal.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, literal.as_str()),
        };
        if digits.len() > MAX_INT_DIGITS {
            return Err(Fault::value(format!("exceeds the limit ({MAX_INT_DIGITS} digits) for integer conversion: value has {} digits", digits.len())));
        }
        Ok((Value::Int(BigInt::from_digits(negative, digits)), at))
    }

    fn value(&self, at: usize, depth: usize) -> Outcome<(Value, usize)> {
        let Some(&c) = self.text.get(at) else { return Err(self.expecting_value(at)) };
        match c {
            '"' => self.string(at).map(|(s, end)| (Value::Str(s), end)),
            '{' => {
                if depth >= self.max_depth {
                    return Err(Fault::recursion("maximum recursion depth exceeded while decoding a JSON object from a unicode string"));
                }
                self.object(at + 1, depth + 1)
            }
            '[' => {
                if depth >= self.max_depth {
                    return Err(Fault::recursion("maximum recursion depth exceeded while decoding a JSON array from a unicode string"));
                }
                self.array(at + 1, depth + 1)
            }
            'n' if self.starts_with(at, "null") => Ok((Value::Null, at + 4)),
            't' if self.starts_with(at, "true") => Ok((Value::Bool(true), at + 4)),
            'f' if self.starts_with(at, "false") => Ok((Value::Bool(false), at + 5)),
            'N' if self.starts_with(at, "NaN") => Err(Fault::value("JSON numbers must be finite")),
            'I' if self.starts_with(at, "Infinity") => Err(Fault::value("JSON numbers must be finite")),
            '-' if self.starts_with(at, "-Infinity") => Err(Fault::value("JSON numbers must be finite")),
            '-' | '0'..='9' => self.number(at),
            _ => Err(self.expecting_value(at)),
        }
    }

    fn object(&self, mut at: usize, depth: usize) -> Outcome<(Value, usize)> {
        let mut members: Vec<(String, Value)> = Vec::new();
        at = self.skip_whitespace(at);
        if self.text.get(at) != Some(&'}') {
            loop {
                if self.text.get(at) != Some(&'"') {
                    return Err(self.error("Expecting property name enclosed in double quotes", at));
                }
                let (key, next) = self.string(at)?;
                at = self.skip_whitespace(next);
                if self.text.get(at) != Some(&':') {
                    return Err(self.error("Expecting ':' delimiter", at));
                }
                at = self.skip_whitespace(at + 1);
                let (value, next) = self.value(at, depth)?;
                members.push((key, value));
                at = self.skip_whitespace(next);
                match self.text.get(at) {
                    Some('}') => break,
                    Some(',') => at = self.skip_whitespace(at + 1),
                    _ => return Err(self.error("Expecting ',' delimiter", at)),
                }
            }
        }
        if depth + HOOK_LEVELS > self.max_depth {
            return Err(Fault::recursion("maximum recursion depth exceeded"));
        }
        let mut seen = HashSet::with_capacity(members.len());
        for (key, _) in &members {
            if !seen.insert(key.as_str()) {
                return Err(Fault::value(format!("duplicate JSON key {}", repr(key))));
            }
        }
        Ok((Value::Dict(members), at + 1))
    }

    fn array(&self, mut at: usize, depth: usize) -> Outcome<(Value, usize)> {
        let mut items = Vec::new();
        at = self.skip_whitespace(at);
        if self.text.get(at) != Some(&']') {
            loop {
                let (value, next) = self.value(at, depth)?;
                items.push(value);
                at = self.skip_whitespace(next);
                match self.text.get(at) {
                    Some(']') => break,
                    Some(',') => at = self.skip_whitespace(at + 1),
                    _ => return Err(self.error("Expecting ',' delimiter", at)),
                }
            }
        }
        Ok((Value::List(items), at + 1))
    }
}

pub(crate) fn decode(text: &str, max_depth: usize) -> Outcome<Value> {
    let chars: Vec<char> = text.chars().collect();
    let decoder = Decoder { text: &chars, max_depth };
    if chars.first() == Some(&'\u{feff}') {
        return Err(decoder.error("Unexpected UTF-8 BOM", 0));
    }
    let (value, end) = decoder.value(decoder.skip_whitespace(0), 0)?;
    let end = decoder.skip_whitespace(end);
    if end != chars.len() {
        return Err(decoder.error("Extra data", end));
    }
    Ok(value)
}

fn escape_into(s: &str, ascii: bool, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if ascii && !(' '..='~').contains(&c) => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn encode_into(value: &Value, level: usize, out: &mut String) -> Outcome<()> {
    let newline = |level: usize, out: &mut String| {
        out.push('\n');
        out.extend(std::iter::repeat_n(' ', 2 * level));
    };
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Int(n) => out.push_str(&n.to_string()),
        Value::Float(x) => {
            if !x.is_finite() {
                return Err(Fault::value(format!("Out of range float values are not JSON compliant: {}", float_repr(*x))));
            }
            out.push_str(&float_repr(*x));
        }
        Value::Str(s) => escape_into(s, false, out),
        Value::List(items) if items.is_empty() => out.push_str("[]"),
        Value::List(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                newline(level + 1, out);
                encode_into(item, level + 1, out)?;
            }
            newline(level, out);
            out.push(']');
        }
        Value::Dict(members) if members.is_empty() => out.push_str("{}"),
        Value::Dict(members) => {
            out.push('{');
            for (i, (key, item)) in members.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                newline(level + 1, out);
                escape_into(key, false, out);
                out.push_str(": ");
                encode_into(item, level + 1, out)?;
            }
            newline(level, out);
            out.push('}');
        }
    }
    Ok(())
}

pub(crate) fn encode(value: &Value) -> Outcome<String> {
    let mut out = String::new();
    encode_into(value, 0, &mut out)?;
    Ok(out)
}

pub(crate) fn encode_error(message: &str) -> String {
    let mut out = String::from("{\"status\": \"error\", \"message\": ");
    escape_into(message, true, &mut out);
    out.push('}');
    out
}
