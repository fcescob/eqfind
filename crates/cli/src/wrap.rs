use crate::pytext::{decimal_digit, is_word, strip};

fn is_blank(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\x0b' | '\x0c' | '\r' | ' ')
}

fn is_word_punct(c: char) -> bool {
    is_word(c) || matches!(c, '!' | '"' | '\'' | '&' | '.' | ',' | '?')
}

fn is_letter(c: char) -> bool {
    is_word(c) && decimal_digit(c).is_none()
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Options<'a> {
    pub(crate) width: usize,
    pub(crate) subsequent_indent: &'a str,
    pub(crate) break_long_words: bool,
    pub(crate) break_on_hyphens: bool,
}

impl Options<'_> {
    pub(crate) fn new(width: usize) -> Options<'static> {
        Options { width, subsequent_indent: "", break_long_words: true, break_on_hyphens: true }
    }
}

fn munge(text: &str) -> Vec<char> {
    let mut out = Vec::with_capacity(text.len());
    let mut column = 0;
    for c in text.chars() {
        match c {
            '\t' => {
                let pad = 8 - column % 8;
                out.extend(std::iter::repeat_n(' ', pad));
                column += pad;
            }
            '\n' | '\r' => {
                out.push(' ');
                column = 0;
            }
            c => {
                out.push(if is_blank(c) { ' ' } else { c });
                column += 1;
            }
        }
    }
    out
}

fn split_simple(text: &[char]) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut at = 0;
    while at < text.len() {
        let blank = is_blank(text[at]);
        let start = at;
        while at < text.len() && is_blank(text[at]) == blank {
            at += 1;
        }
        chunks.push(text[start..at].iter().collect());
    }
    chunks
}

fn split_hyphenated(text: &[char]) -> Vec<String> {
    let get = |i: usize| text.get(i).copied();
    let before = |i: usize, back: usize| i.checked_sub(back).and_then(get);
    let dash_run = |i: usize| {
        let mut j = i;
        while get(j) == Some('-') {
            j += 1;
        }
        (j - i >= 2 && get(j).is_some_and(is_word)).then_some(j)
    };
    let mut chunks = Vec::new();
    let mut at = 0;
    while at < text.len() {
        let start = at;
        if is_blank(text[at]) {
            while get(at).is_some_and(is_blank) {
                at += 1;
            }
        } else if let Some(end) = dash_run(at).filter(|_| before(at, 1).is_some_and(is_word_punct)) {
            at = end;
        } else {
            at += 1;
            loop {
                let hyphen_break = get(at) == Some('-') && {
                    let two_letters = before(at, 1).is_some_and(is_letter) && before(at, 2).is_some_and(is_letter);
                    let letter_hyphen_letter = before(at, 1).is_some_and(is_letter) && before(at, 2) == Some('-') && before(at, 3).is_some_and(is_letter);
                    let ahead = get(at + 1).is_some_and(is_letter)
                        && (get(at + 2).is_some_and(is_letter) || (get(at + 2) == Some('-') && get(at + 3).is_some_and(is_letter)));
                    (two_letters || letter_hyphen_letter) && ahead
                };
                if hyphen_break {
                    at += 1;
                    break;
                }
                if get(at).is_none_or(is_blank) {
                    break;
                }
                if before(at, 1).is_some_and(is_word_punct) && dash_run(at).is_some() {
                    break;
                }
                at += 1;
            }
        }
        chunks.push(text[start..at].iter().collect());
    }
    chunks
}

fn length(s: &str) -> usize {
    s.chars().count()
}

fn is_whitespace_chunk(s: &str) -> bool {
    strip(s).is_empty()
}

pub(crate) fn wrap(text: &str, options: Options) -> Vec<String> {
    let text = munge(text);
    let mut chunks = if options.break_on_hyphens { split_hyphenated(&text) } else { split_simple(&text) };
    chunks.reverse();
    let mut lines: Vec<String> = Vec::new();
    while !chunks.is_empty() {
        let indent = if lines.is_empty() { "" } else { options.subsequent_indent };
        let width = options.width.saturating_sub(length(indent));
        let underflow = options.width < length(indent);
        if !lines.is_empty() && is_whitespace_chunk(chunks.last().unwrap()) {
            chunks.pop();
        }
        let mut line: Vec<String> = Vec::new();
        let mut used = 0;
        while let Some(chunk) = chunks.last() {
            let size = length(chunk);
            if !underflow && used + size <= width {
                used += size;
                line.push(chunks.pop().unwrap());
            } else {
                break;
            }
        }
        let oversized = chunks.last().is_some_and(|chunk| underflow || length(chunk) > width);
        if oversized && options.break_long_words {
            let space_left = if underflow || width < 1 { 1 } else { width - used };
            let chunk: Vec<char> = chunks.pop().unwrap().chars().collect();
            let mut end = space_left.min(chunk.len());
            if options.break_on_hyphens && chunk.len() > space_left {
                let hyphen = chunk[..space_left].iter().rposition(|c| *c == '-');
                if let Some(hyphen) = hyphen.filter(|&h| h > 0 && chunk[..h].iter().any(|c| *c != '-')) {
                    end = hyphen + 1;
                }
            }
            line.push(chunk[..end].iter().collect());
            chunks.push(chunk[end..].iter().collect());
        } else if oversized && line.is_empty() {
            line.push(chunks.pop().unwrap());
        }
        if line.last().is_some_and(|chunk| is_whitespace_chunk(chunk)) {
            line.pop();
        }
        if !line.is_empty() {
            lines.push(format!("{indent}{}", line.concat()));
        }
    }
    lines
}

pub(crate) fn fill(text: &str, options: Options) -> String {
    wrap(text, options).join("\n")
}
