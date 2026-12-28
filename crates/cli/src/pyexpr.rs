use crate::pytext::{MAX_INT_DIGITS, is_identifier, nfkc_ascii};

pub(crate) type NodeId = u32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Number {
    Finite(f64),
    Infinite,
    TooLarge,
    Complex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnaryOp {
    Pos,
    Neg,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Node {
    Name(String),
    Number(Number),
    Binary(BinaryOp, NodeId, NodeId),
    Unary(UnaryOp, NodeId),
    Call { function: String, arguments: Vec<NodeId>, keywords: bool },
    Other,
}

#[derive(Clone, Debug)]
pub(crate) struct Tree {
    nodes: Vec<Node>,
    root: NodeId,
}

impl Tree {
    pub(crate) fn root(&self) -> NodeId {
        self.root
    }

    pub(crate) fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SyntaxError;

type Parse<T> = Result<T, SyntaxError>;

const MAX_BRACKETS: usize = 200;
const MAX_NESTING: usize = 6000;
const MAX_TREE_DEPTH: usize = 9996;

const KEYWORDS: [&str; 35] = [
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del", "elif", "else", "except", "finally", "for",
    "from", "global", "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
];

fn is_keyword(name: &str) -> bool {
    KEYWORDS.binary_search(&name).is_ok()
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Name(String),
    Number(Number),
    Str { bytes: bool },
    FStringStart,
    FStringMiddle,
    FStringEnd,
    Op(&'static str),
    Newline,
    End,
}

#[derive(Clone, Debug)]
struct Token {
    tok: Tok,
    start: usize,
    end: usize,
}

const OPERATORS: [&str; 46] = [
    "**=", "//=", ">>=", "<<=", "...", "**", "//", ">>", "<<", "<=", ">=", "==", "!=", "->", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "@=", ":=", "+",
    "-", "*", "/", "%", "@", "&", "|", "^", "~", "<", ">", "=", ",", ";", ":", ".", "(", ")", "[", "]", "{",
];

struct Field {
    depth: usize,
    spec: bool,
}

struct FString {
    quote: char,
    triple: bool,
    raw: bool,
    fields: Vec<Field>,
}

struct Lexer<'a> {
    src: &'a [char],
    at: usize,
    brackets: Vec<char>,
    fstrings: Vec<FString>,
    out: Vec<Token>,
}

fn escapes_are_valid(body: &[char], bytes: bool) -> bool {
    let hex = |at: usize, count: usize| -> Option<u32> {
        let mut value = 0u32;
        for i in 0..count {
            value = value.checked_mul(16)? + body.get(at + i)?.to_digit(16)?;
        }
        Some(value)
    };
    let mut at = 0;
    while at < body.len() {
        if body[at] != '\\' {
            at += 1;
            continue;
        }
        match body.get(at + 1) {
            Some('x') if hex(at + 2, 2).is_none() => return false,
            Some('u') if !bytes && hex(at + 2, 4).is_none() => return false,
            Some('U') if !bytes && hex(at + 2, 8).is_none_or(|v| v > 0x10ffff) => return false,
            Some('N') if !bytes => {
                let closed = body.get(at + 2) == Some(&'{') && body[at + 3..].iter().position(|c| *c == '}').is_some_and(|len| len > 0);
                if !closed {
                    return false;
                }
            }
            _ => {}
        }
        at += 2;
    }
    true
}

fn radix_value(digits: impl Iterator<Item = u32>, bits_per_digit: u32) -> Option<f64> {
    let (mut mantissa, mut shift, mut sticky) = (0u128, 0u32, false);
    for digit in digits {
        if mantissa >> 120 == 0 {
            mantissa = mantissa << bits_per_digit | u128::from(digit);
        } else {
            shift = shift.saturating_add(bits_per_digit);
            sticky |= digit != 0;
        }
    }
    let value = (mantissa | u128::from(sticky)) as f64 * 2f64.powi(shift.min(4000) as i32);
    value.is_finite().then_some(value)
}

impl Lexer<'_> {
    fn peek(&self, ahead: usize) -> Option<char> {
        self.src.get(self.at + ahead).copied()
    }

    fn push(&mut self, tok: Tok, start: usize) {
        self.out.push(Token { tok, start, end: self.at });
    }

    fn open(&mut self, bracket: char) -> Parse<()> {
        if self.brackets.len() >= MAX_BRACKETS {
            return Err(SyntaxError);
        }
        self.brackets.push(bracket);
        Ok(())
    }

    fn in_fstring_text(&self) -> bool {
        self.fstrings.last().is_some_and(|f| f.fields.last().is_none_or(|field| field.spec))
    }

    fn at_field_level(&self) -> bool {
        self.fstrings.last().and_then(|f| f.fields.last()).is_some_and(|field| !field.spec && field.depth == self.brackets.len())
    }

    fn indentation(&mut self) -> Parse<usize> {
        let (mut column, mut continued) = (0, 0);
        loop {
            match self.peek(0) {
                Some(' ') => column += 1,
                Some('\t') => column = (column / 8 + 1) * 8,
                Some('\x0c') => column = 0,
                Some('\\') => {
                    if continued == 0 {
                        continued = column;
                    }
                    self.continuation()?;
                    continue;
                }
                _ => break,
            }
            self.at += 1;
        }
        Ok(if continued != 0 { continued } else { column })
    }

    fn continuation(&mut self) -> Parse<()> {
        if self.peek(1) != Some('\n') || self.at + 2 >= self.src.len() {
            return Err(SyntaxError);
        }
        self.at += 2;
        Ok(())
    }

    fn skip_comment(&mut self) {
        while self.peek(0).is_some_and(|c| c != '\n') {
            self.at += 1;
        }
    }

    fn leading_lines(&mut self) -> Parse<()> {
        loop {
            let column = self.indentation()?;
            match self.peek(0) {
                Some('#') => self.skip_comment(),
                Some('\n') => {}
                None => return Ok(()),
                Some(_) => return if column == 0 { Ok(()) } else { Err(SyntaxError) },
            }
            if self.peek(0).is_some() {
                self.at += 1;
            }
        }
    }

    fn trailing_lines(&mut self) -> Parse<()> {
        loop {
            let column = self.indentation()?;
            match self.peek(0) {
                Some('#') => self.skip_comment(),
                Some('\n') => {}
                None => return if column == 0 { Ok(()) } else { Err(SyntaxError) },
                Some(_) => return Err(SyntaxError),
            }
            if self.peek(0).is_some() {
                self.at += 1;
            }
        }
    }

    fn run(mut self) -> Parse<Vec<Token>> {
        self.leading_lines()?;
        loop {
            if self.in_fstring_text() {
                self.fstring_text()?;
                continue;
            }
            match self.peek(0) {
                None => break,
                Some(' ' | '\t' | '\x0c') => self.at += 1,
                Some('#') => self.skip_comment(),
                Some('\\') => self.continuation()?,
                Some('\n') if !self.brackets.is_empty() => self.at += 1,
                Some('\n') => {
                    self.at += 1;
                    self.push(Tok::Newline, self.at - 1);
                    self.trailing_lines()?;
                    break;
                }
                Some(c) => self.token(c)?,
            }
        }
        if !self.brackets.is_empty() || !self.fstrings.is_empty() {
            return Err(SyntaxError);
        }
        self.push(Tok::End, self.at);
        Ok(self.out)
    }

    fn token(&mut self, c: char) -> Parse<()> {
        let start = self.at;
        if c.is_ascii_digit() || (c == '.' && self.peek(1).is_some_and(|d| d.is_ascii_digit())) {
            let number = self.number()?;
            self.push(Tok::Number(number), start);
            return Ok(());
        }
        if c == '_' || c.is_ascii_alphabetic() || !c.is_ascii() {
            return self.name();
        }
        if c == '\'' || c == '"' {
            return self.string(start, false, false, false);
        }
        match c {
            '(' | '[' | '{' => {
                self.open(c)?;
                self.at += 1;
                self.push(Tok::Op(OPERATORS.iter().find(|op| op.starts_with(c)).expect("bracket")), start);
            }
            ')' | ']' | '}' => {
                let closes_field = c == '}' && self.at_field_level();
                let open = self.brackets.pop().ok_or(SyntaxError)?;
                if !matches!((open, c), ('(', ')') | ('[', ']') | ('{', '}')) {
                    return Err(SyntaxError);
                }
                if closes_field {
                    self.fstrings.last_mut().expect("open f-string").fields.pop();
                }
                self.at += 1;
                self.push(
                    Tok::Op(if c == ')' {
                        ")"
                    } else if c == ']' {
                        "]"
                    } else {
                        "}"
                    }),
                    start,
                );
            }
            ':' if self.at_field_level() => {
                self.at += 1;
                self.push(Tok::Op(":"), start);
                self.fstrings.last_mut().and_then(|f| f.fields.last_mut()).expect("open field").spec = true;
            }
            '!' if self.peek(1) != Some('=') => {
                if !self.fstrings.last().is_some_and(|f| f.fields.last().is_some_and(|field| !field.spec)) {
                    return Err(SyntaxError);
                }
                self.at += 1;
                self.push(Tok::Op("!"), start);
            }
            _ => {
                let rest = &self.src[self.at..];
                let op = OPERATORS.iter().find(|op| op.len() <= rest.len() && op.chars().zip(rest).all(|(a, b)| a == *b)).ok_or(SyntaxError)?;
                self.at += op.len();
                self.push(Tok::Op(op), start);
            }
        }
        Ok(())
    }

    fn name(&mut self) -> Parse<()> {
        let start = self.at;
        while self.peek(0).is_some_and(|c| c == '_' || c.is_ascii_alphanumeric() || !c.is_ascii()) {
            self.at += 1;
        }
        let raw: String = self.src[start..self.at].iter().collect();
        if matches!(self.peek(0), Some('\'' | '"')) {
            let prefix = raw.to_ascii_lowercase();
            let (bytes, raw_literal, formatted) = match prefix.as_str() {
                "r" => (false, true, false),
                "u" => (false, false, false),
                "b" => (true, false, false),
                "br" | "rb" => (true, true, false),
                "f" => (false, false, true),
                "fr" | "rf" => (false, true, true),
                _ => (false, false, false),
            };
            if matches!(prefix.as_str(), "r" | "u" | "b" | "br" | "rb" | "f" | "fr" | "rf") {
                return self.string(start, bytes, raw_literal, formatted);
            }
        }
        if !is_identifier(&raw) {
            return Err(SyntaxError);
        }
        self.push(Tok::Name(raw), start);
        Ok(())
    }

    fn string(&mut self, start: usize, bytes: bool, raw: bool, formatted: bool) -> Parse<()> {
        let quote = self.peek(0).expect("opening quote");
        let triple = self.peek(1) == Some(quote) && self.peek(2) == Some(quote);
        self.at += if triple { 3 } else { 1 };
        if formatted {
            self.push(Tok::FStringStart, start);
            self.fstrings.push(FString { quote, triple, raw, fields: Vec::new() });
            return Ok(());
        }
        let body_start = self.at;
        let body_end = loop {
            match self.peek(0).ok_or(SyntaxError)? {
                '\\' => {
                    self.peek(1).ok_or(SyntaxError)?;
                    self.at += 2;
                }
                c if c == quote => {
                    if !triple {
                        self.at += 1;
                        break self.at - 1;
                    }
                    if self.peek(1) == Some(quote) && self.peek(2) == Some(quote) {
                        self.at += 3;
                        break self.at - 3;
                    }
                    self.at += 1;
                }
                '\n' if !triple => return Err(SyntaxError),
                _ => self.at += 1,
            }
        };
        let body = &self.src[body_start..body_end];
        if (bytes && body.iter().any(|c| !c.is_ascii())) || (!raw && !escapes_are_valid(body, bytes)) {
            return Err(SyntaxError);
        }
        self.push(Tok::Str { bytes }, start);
        Ok(())
    }

    fn fstring_text(&mut self) -> Parse<()> {
        let (quote, triple, raw, in_spec) = {
            let f = self.fstrings.last().expect("open f-string");
            (f.quote, f.triple, f.raw, !f.fields.is_empty())
        };
        let start = self.at;
        let mut body: Vec<char> = Vec::new();
        let flush = |lexer: &mut Self, body: &[char]| -> Parse<()> {
            if !raw && !escapes_are_valid(body, false) {
                return Err(SyntaxError);
            }
            if lexer.at > start {
                lexer.push(Tok::FStringMiddle, start);
            }
            Ok(())
        };
        loop {
            let c = self.peek(0).ok_or(SyntaxError)?;
            if c == quote && (!triple || (self.peek(1) == Some(quote) && self.peek(2) == Some(quote))) {
                if in_spec {
                    return Err(SyntaxError);
                }
                flush(self, &body)?;
                let end_start = self.at;
                self.at += if triple { 3 } else { 1 };
                self.push(Tok::FStringEnd, end_start);
                self.fstrings.pop();
                return Ok(());
            }
            match c {
                '{' if !in_spec && self.peek(1) == Some('{') => {
                    body.push('{');
                    self.at += 2;
                }
                '{' => {
                    flush(self, &body)?;
                    let brace = self.at;
                    self.open('{')?;
                    self.at += 1;
                    self.push(Tok::Op("{"), brace);
                    let depth = self.brackets.len();
                    self.fstrings.last_mut().expect("open f-string").fields.push(Field { depth, spec: false });
                    return Ok(());
                }
                '}' if in_spec => {
                    flush(self, &body)?;
                    let brace = self.at;
                    self.brackets.pop();
                    self.fstrings.last_mut().expect("open f-string").fields.pop();
                    self.at += 1;
                    self.push(Tok::Op("}"), brace);
                    return Ok(());
                }
                '}' if self.peek(1) == Some('}') => {
                    body.push('}');
                    self.at += 2;
                }
                '}' => return Err(SyntaxError),
                '\n' if !triple && !in_spec => return Err(SyntaxError),
                '\\' => {
                    let next = self.peek(1).ok_or(SyntaxError)?;
                    body.push('\\');
                    self.at += 1;
                    if !raw && next == 'N' && self.peek(1) == Some('{') {
                        while let Some(c) = self.peek(0) {
                            body.push(c);
                            self.at += 1;
                            if c == '}' {
                                break;
                            }
                        }
                    } else if next != '{' && next != '}' {
                        body.push(next);
                        self.at += 1;
                    }
                }
                c => {
                    body.push(c);
                    self.at += 1;
                }
            }
        }
    }

    fn decimal_tail(&mut self) -> Parse<()> {
        loop {
            while self.peek(0).is_some_and(|c| c.is_ascii_digit()) {
                self.at += 1;
            }
            if self.peek(0) != Some('_') {
                return Ok(());
            }
            if !self.peek(1).is_some_and(|c| c.is_ascii_digit()) {
                return Err(SyntaxError);
            }
            self.at += 1;
        }
    }

    fn end_of_number(&self) -> Parse<()> {
        let Some(c) = self.peek(0) else { return Ok(()) };
        let follows = |word: &str| word.chars().enumerate().all(|(i, w)| self.peek(1 + i) == Some(w));
        let keyword = match c {
            'a' => follows("nd"),
            'e' => follows("lse"),
            'f' => follows("or"),
            'i' => matches!(self.peek(1), Some('f' | 'n' | 's')),
            'o' => follows("r"),
            'n' => follows("ot"),
            _ => false,
        };
        if !keyword && (c == '_' || c.is_ascii_alphanumeric()) {
            return Err(SyntaxError);
        }
        Ok(())
    }

    fn radix(&mut self, bits_per_digit: u32) -> Parse<Number> {
        let radix = 1 << bits_per_digit;
        self.at += 2;
        let digits_start = self.at;
        loop {
            if self.peek(0) == Some('_') {
                self.at += 1;
            }
            if !self.peek(0).is_some_and(|c| c.is_digit(radix)) {
                return Err(SyntaxError);
            }
            while self.peek(0).is_some_and(|c| c.is_digit(radix)) {
                self.at += 1;
            }
            if self.peek(0) != Some('_') {
                break;
            }
        }
        if self.peek(0).is_some_and(|c| c.is_ascii_digit()) {
            return Err(SyntaxError);
        }
        self.end_of_number()?;
        let digits = self.src[digits_start..self.at].iter().filter_map(|c| c.to_digit(radix));
        Ok(radix_value(digits, bits_per_digit).map_or(Number::TooLarge, Number::Finite))
    }

    fn number(&mut self) -> Parse<Number> {
        let start = self.at;
        let mut float = false;
        if self.peek(0) == Some('0') {
            match self.peek(1) {
                Some('x' | 'X') => return self.radix(4),
                Some('o' | 'O') => return self.radix(3),
                Some('b' | 'B') => return self.radix(1),
                _ => {}
            }
            loop {
                if self.peek(0) == Some('_') {
                    if !self.peek(1).is_some_and(|c| c.is_ascii_digit()) {
                        return Err(SyntaxError);
                    }
                    self.at += 1;
                }
                if self.peek(0) != Some('0') {
                    break;
                }
                self.at += 1;
            }
            let nonzero = self.peek(0).is_some_and(|c| c.is_ascii_digit());
            if nonzero {
                self.decimal_tail()?;
            }
            if nonzero && !matches!(self.peek(0), Some('.' | 'e' | 'E' | 'j' | 'J')) {
                return Err(SyntaxError);
            }
        } else if self.peek(0) != Some('.') {
            self.decimal_tail()?;
        }
        if self.peek(0) == Some('.') {
            float = true;
            self.at += 1;
            if self.peek(0).is_some_and(|c| c.is_ascii_digit()) {
                self.decimal_tail()?;
            }
        }
        if matches!(self.peek(0), Some('e' | 'E')) {
            let signed = matches!(self.peek(1), Some('+' | '-'));
            let digit_at = if signed { 2 } else { 1 };
            if self.peek(digit_at).is_some_and(|c| c.is_ascii_digit()) {
                float = true;
                self.at += digit_at;
                self.decimal_tail()?;
            } else if signed {
                return Err(SyntaxError);
            }
        }
        let literal: String = self.src[start..self.at].iter().filter(|c| **c != '_').collect();
        if matches!(self.peek(0), Some('j' | 'J')) {
            self.at += 1;
            self.end_of_number()?;
            return Ok(Number::Complex);
        }
        self.end_of_number()?;
        if float {
            let (mantissa, exponent) = match literal.split_once(['e', 'E']) {
                Some((m, e)) => (m, e),
                None => (literal.as_str(), "0"),
            };
            let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
            let canonical = format!("{}.{}e{exponent}", if whole.is_empty() { "0" } else { whole }, if fraction.is_empty() { "0" } else { fraction });
            let value: f64 = canonical.parse().map_err(|_| SyntaxError)?;
            return Ok(if value.is_finite() { Number::Finite(value) } else { Number::Infinite });
        }
        if literal.starts_with('0') {
            return Ok(Number::Finite(0.));
        }
        if literal.len() > MAX_INT_DIGITS {
            return Err(SyntaxError);
        }
        let value: f64 = literal.parse().map_err(|_| SyntaxError)?;
        Ok(if value.is_finite() { Number::Finite(value) } else { Number::TooLarge })
    }
}

#[derive(Clone, Copy)]
struct Parsed {
    id: NodeId,
    depth: usize,
}

const OTHER: NodeId = 0;

struct Parser {
    tokens: Vec<Token>,
    at: usize,
    nodes: Vec<Node>,
    nesting: usize,
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.tokens[self.at].tok
    }

    fn peek_at(&self, ahead: usize) -> &Tok {
        &self.tokens[(self.at + ahead).min(self.tokens.len() - 1)].tok
    }

    fn is_op(&self, op: &str) -> bool {
        matches!(self.peek(), Tok::Op(o) if *o == op)
    }

    fn eat_op(&mut self, op: &str) -> bool {
        let found = self.is_op(op);
        if found {
            self.at += 1;
        }
        found
    }

    fn expect_op(&mut self, op: &str) -> Parse<()> {
        if self.eat_op(op) { Ok(()) } else { Err(SyntaxError) }
    }

    fn is_word(&self, word: &str) -> bool {
        matches!(self.peek(), Tok::Name(name) if name == word)
    }

    fn eat_word(&mut self, word: &str) -> bool {
        let found = self.is_word(word);
        if found {
            self.at += 1;
        }
        found
    }

    fn expect_word(&mut self, word: &str) -> Parse<()> {
        if self.eat_word(word) { Ok(()) } else { Err(SyntaxError) }
    }

    fn identifier(&mut self) -> Parse<String> {
        match self.peek() {
            Tok::Name(name) if !is_keyword(name) => {
                let name = name.clone();
                self.at += 1;
                Ok(name)
            }
            _ => Err(SyntaxError),
        }
    }

    fn walrus_ahead(&self) -> bool {
        matches!(self.peek(), Tok::Name(name) if !is_keyword(name)) && matches!(self.peek_at(1), Tok::Op(":="))
    }

    fn comprehension_ahead(&self) -> bool {
        self.is_word("for") || self.is_word("async")
    }

    fn enter(&mut self) -> Parse<()> {
        self.nesting += 1;
        if self.nesting > MAX_NESTING { Err(SyntaxError) } else { Ok(()) }
    }

    fn node(&mut self, node: Node, depth: usize) -> Parsed {
        self.nodes.push(node);
        Parsed { id: (self.nodes.len() - 1) as NodeId, depth }
    }

    fn other(&self, parts: &[Parsed]) -> Parsed {
        Parsed { id: OTHER, depth: 1 + parts.iter().map(|p| p.depth).max().unwrap_or(0) }
    }

    fn input(&mut self) -> Parse<Parsed> {
        let first = self.expression()?;
        let mut result = first;
        if self.is_op(",") {
            let mut items = vec![first];
            while self.eat_op(",") {
                if matches!(self.peek(), Tok::Newline | Tok::End) {
                    break;
                }
                items.push(self.expression()?);
            }
            result = self.other(&items);
        }
        while matches!(self.peek(), Tok::Newline) {
            self.at += 1;
        }
        if matches!(self.peek(), Tok::End) { Ok(result) } else { Err(SyntaxError) }
    }

    fn expression(&mut self) -> Parse<Parsed> {
        self.enter()?;
        let result = if self.is_word("lambda") {
            self.lambda()?
        } else {
            let body = self.disjunction()?;
            if self.eat_word("if") {
                let test = self.disjunction()?;
                self.expect_word("else")?;
                let orelse = self.expression()?;
                self.other(&[body, test, orelse])
            } else {
                body
            }
        };
        self.nesting -= 1;
        Ok(result)
    }

    fn named_expression(&mut self) -> Parse<Parsed> {
        if self.walrus_ahead() {
            self.at += 2;
            let value = self.expression()?;
            return Ok(self.other(&[value]));
        }
        self.expression()
    }

    fn star_named_expression(&mut self) -> Parse<(Parsed, bool)> {
        if self.eat_op("*") {
            let value = self.bitwise(0)?;
            return Ok((self.other(&[value]), true));
        }
        Ok((self.named_expression()?, false))
    }

    fn at_closer(&self) -> bool {
        matches!(self.peek(), Tok::Op(")" | "}" | "]" | "=" | "!" | ":") | Tok::Newline | Tok::End)
    }

    fn star_expressions(&mut self) -> Parse<Parsed> {
        let mut items = Vec::new();
        loop {
            items.push(if self.eat_op("*") {
                let value = self.bitwise(0)?;
                self.other(&[value])
            } else {
                self.expression()?
            });
            if !self.eat_op(",") {
                return Ok(if items.len() == 1 { items[0] } else { self.other(&items) });
            }
            if self.at_closer() {
                return Ok(self.other(&items));
            }
        }
    }

    fn yield_expression(&mut self) -> Parse<Parsed> {
        self.expect_word("yield")?;
        if self.eat_word("from") {
            let value = self.expression()?;
            return Ok(self.other(&[value]));
        }
        if self.at_closer() {
            return Ok(self.other(&[]));
        }
        let value = self.star_expressions()?;
        Ok(self.other(&[value]))
    }

    fn disjunction(&mut self) -> Parse<Parsed> {
        let first = self.conjunction()?;
        if !self.is_word("or") {
            return Ok(first);
        }
        let mut values = vec![first];
        while self.eat_word("or") {
            values.push(self.conjunction()?);
        }
        Ok(self.other(&values))
    }

    fn conjunction(&mut self) -> Parse<Parsed> {
        let first = self.inversion()?;
        if !self.is_word("and") {
            return Ok(first);
        }
        let mut values = vec![first];
        while self.eat_word("and") {
            values.push(self.inversion()?);
        }
        Ok(self.other(&values))
    }

    fn inversion(&mut self) -> Parse<Parsed> {
        if self.eat_word("not") {
            self.enter()?;
            let operand = self.inversion()?;
            self.nesting -= 1;
            return Ok(self.other(&[operand]));
        }
        self.comparison()
    }

    fn comparison(&mut self) -> Parse<Parsed> {
        let left = self.bitwise(0)?;
        let mut operands = vec![left];
        loop {
            if matches!(self.peek(), Tok::Op("==" | "!=" | "<=" | "<" | ">=" | ">")) || self.is_word("in") {
                self.at += 1;
            } else if self.is_word("not") && matches!(self.peek_at(1), Tok::Name(name) if name == "in") {
                self.at += 2;
            } else if self.eat_word("is") {
                self.eat_word("not");
            } else {
                break;
            }
            operands.push(self.bitwise(0)?);
        }
        Ok(if operands.len() == 1 { left } else { self.other(&operands) })
    }

    fn bitwise(&mut self, level: usize) -> Parse<Parsed> {
        const LEVELS: [&[&str]; 4] = [&["|"], &["^"], &["&"], &["<<", ">>"]];
        if level == LEVELS.len() {
            return self.sum();
        }
        let mut left = self.bitwise(level + 1)?;
        while matches!(self.peek(), Tok::Op(op) if LEVELS[level].contains(op)) {
            self.at += 1;
            let right = self.bitwise(level + 1)?;
            left = self.other(&[left, right]);
        }
        Ok(left)
    }

    fn binary(&mut self, op: BinaryOp, left: Parsed, right: Parsed) -> Parsed {
        self.node(Node::Binary(op, left.id, right.id), 1 + left.depth.max(right.depth))
    }

    fn sum(&mut self) -> Parse<Parsed> {
        let mut left = self.term()?;
        loop {
            let op = match self.peek() {
                Tok::Op("+") => BinaryOp::Add,
                Tok::Op("-") => BinaryOp::Sub,
                _ => return Ok(left),
            };
            self.at += 1;
            let right = self.term()?;
            left = self.binary(op, left, right);
        }
    }

    fn term(&mut self) -> Parse<Parsed> {
        let mut left = self.factor()?;
        loop {
            let op = match self.peek() {
                Tok::Op("*") => Some(BinaryOp::Mul),
                Tok::Op("/") => Some(BinaryOp::Div),
                Tok::Op("//" | "%" | "@") => None,
                _ => return Ok(left),
            };
            self.at += 1;
            let right = self.factor()?;
            left = match op {
                Some(op) => self.binary(op, left, right),
                None => self.other(&[left, right]),
            };
        }
    }

    fn factor(&mut self) -> Parse<Parsed> {
        let op = match self.peek() {
            Tok::Op("+") => Some(UnaryOp::Pos),
            Tok::Op("-") => Some(UnaryOp::Neg),
            Tok::Op("~") => None,
            _ => return self.power(),
        };
        self.at += 1;
        self.enter()?;
        let operand = self.factor()?;
        self.nesting -= 1;
        Ok(match op {
            Some(op) => self.node(Node::Unary(op, operand.id), 1 + operand.depth),
            None => self.other(&[operand]),
        })
    }

    fn power(&mut self) -> Parse<Parsed> {
        let base = if self.eat_word("await") {
            let value = self.primary()?;
            self.other(&[value])
        } else {
            self.primary()?
        };
        if self.eat_op("**") {
            self.enter()?;
            let exponent = self.factor()?;
            self.nesting -= 1;
            return Ok(self.binary(BinaryOp::Pow, base, exponent));
        }
        Ok(base)
    }

    fn primary(&mut self) -> Parse<Parsed> {
        let mut base = self.atom()?;
        loop {
            if self.eat_op(".") {
                self.identifier()?;
                base = self.other(&[base]);
            } else if self.is_op("(") {
                base = self.call(base)?;
            } else if self.is_op("[") {
                base = self.subscript(base)?;
            } else {
                return Ok(base);
            }
        }
    }

    fn call(&mut self, callee: Parsed) -> Parse<Parsed> {
        self.expect_op("(")?;
        let mut positional: Vec<Parsed> = Vec::new();
        let mut keyword_depth = 0;
        let (mut seen_keyword, mut seen_unpacking) = (false, false);
        while !self.eat_op(")") {
            if self.eat_op("**") {
                keyword_depth = keyword_depth.max(1 + self.expression()?.depth);
                seen_unpacking = true;
            } else if self.eat_op("*") {
                if seen_unpacking {
                    return Err(SyntaxError);
                }
                let value = self.expression()?;
                positional.push(self.other(&[value]));
            } else if matches!(self.peek(), Tok::Name(name) if !is_keyword(name)) && matches!(self.peek_at(1), Tok::Op("=")) {
                self.at += 2;
                keyword_depth = keyword_depth.max(1 + self.expression()?.depth);
                seen_keyword = true;
            } else {
                if seen_keyword || seen_unpacking {
                    return Err(SyntaxError);
                }
                let value = self.named_expression()?;
                if self.comprehension_ahead() {
                    if !positional.is_empty() {
                        return Err(SyntaxError);
                    }
                    let clauses = self.comprehension_clauses()?;
                    positional.push(self.other(&[value, clauses]));
                    self.expect_op(")")?;
                    break;
                }
                positional.push(value);
            }
            if !self.eat_op(",") {
                self.expect_op(")")?;
                break;
            }
        }
        let depth = 1 + positional.iter().map(|p| p.depth).max().unwrap_or(0).max(keyword_depth).max(callee.depth);
        if let Node::Name(function) = &self.nodes[callee.id as usize] {
            let node = Node::Call { function: function.clone(), arguments: positional.iter().map(|p| p.id).collect(), keywords: keyword_depth > 0 };
            return Ok(self.node(node, depth));
        }
        Ok(Parsed { id: OTHER, depth })
    }

    fn subscript(&mut self, base: Parsed) -> Parse<Parsed> {
        self.expect_op("[")?;
        let mut items = Vec::new();
        let mut tuple = false;
        loop {
            if self.is_op("]") && !items.is_empty() {
                break;
            }
            let starred = self.is_op("*");
            items.push(self.slice()?);
            tuple |= starred;
            if !self.eat_op(",") {
                break;
            }
            tuple = true;
        }
        self.expect_op("]")?;
        let index = if tuple { self.other(&items) } else { items[0] };
        Ok(self.other(&[base, index]))
    }

    fn slice(&mut self) -> Parse<Parsed> {
        if self.eat_op("*") {
            let value = self.expression()?;
            return Ok(self.other(&[value]));
        }
        let mut parts = Vec::new();
        if !self.is_op(":") {
            let named = self.walrus_ahead();
            let first = self.named_expression()?;
            if !self.is_op(":") {
                return Ok(first);
            }
            if named {
                return Err(SyntaxError);
            }
            parts.push(first);
        }
        self.expect_op(":")?;
        let at_end = |parser: &Self| parser.is_op(":") || parser.is_op(",") || parser.is_op("]");
        if !at_end(self) {
            parts.push(self.expression()?);
        }
        if self.eat_op(":") && !at_end(self) {
            parts.push(self.expression()?);
        }
        Ok(self.other(&parts))
    }

    fn atom(&mut self) -> Parse<Parsed> {
        match self.peek().clone() {
            Tok::Name(raw) => match raw.as_str() {
                "True" | "False" | "None" => {
                    self.at += 1;
                    Ok(self.other(&[]))
                }
                word if is_keyword(word) => Err(SyntaxError),
                _ => {
                    self.at += 1;
                    let mut name = String::with_capacity(raw.len());
                    let name = if raw.chars().all(|c| nfkc_ascii(c, &mut name)) { name } else { raw };
                    Ok(self.node(Node::Name(name), 1))
                }
            },
            Tok::Number(number) => {
                self.at += 1;
                Ok(self.node(Node::Number(number), 1))
            }
            Tok::Str { .. } | Tok::FStringStart => self.strings(),
            Tok::Op("...") => {
                self.at += 1;
                Ok(self.other(&[]))
            }
            Tok::Op("(") => self.parenthesized(),
            Tok::Op("[") => self.list(),
            Tok::Op("{") => self.braces(),
            _ => Err(SyntaxError),
        }
    }

    fn strings(&mut self) -> Parse<Parsed> {
        let (mut any_bytes, mut any_text) = (false, false);
        let mut depth = 1;
        loop {
            match self.peek() {
                Tok::Str { bytes } => {
                    any_bytes |= *bytes;
                    any_text |= !*bytes;
                    self.at += 1;
                }
                Tok::FStringStart => {
                    any_text = true;
                    depth = depth.max(self.fstring()?);
                }
                _ => break,
            }
        }
        if any_bytes && any_text { Err(SyntaxError) } else { Ok(Parsed { id: OTHER, depth }) }
    }

    fn fstring(&mut self) -> Parse<usize> {
        self.at += 1;
        let mut depth = 0;
        loop {
            match self.peek() {
                Tok::FStringMiddle => self.at += 1,
                Tok::Op("{") => depth = depth.max(self.replacement_field()?),
                Tok::FStringEnd => {
                    self.at += 1;
                    return Ok(1 + depth);
                }
                _ => return Err(SyntaxError),
            }
        }
    }

    fn replacement_field(&mut self) -> Parse<usize> {
        self.expect_op("{")?;
        let value = if self.is_word("yield") { self.yield_expression()? } else { self.star_expressions()? };
        let mut depth = value.depth;
        self.eat_op("=");
        if self.is_op("!") {
            let mark_end = self.tokens[self.at].end;
            self.at += 1;
            let letter = self.tokens[self.at].start == mark_end && matches!(self.peek(), Tok::Name(name) if matches!(name.as_str(), "s" | "r" | "a"));
            if !letter {
                return Err(SyntaxError);
            }
            self.at += 1;
        }
        if self.eat_op(":") {
            loop {
                match self.peek() {
                    Tok::FStringMiddle => self.at += 1,
                    Tok::Op("{") => depth = depth.max(1 + self.replacement_field()?),
                    _ => break,
                }
            }
        }
        self.expect_op("}")?;
        Ok(1 + depth)
    }

    fn parenthesized(&mut self) -> Parse<Parsed> {
        self.expect_op("(")?;
        if self.eat_op(")") {
            return Ok(self.other(&[]));
        }
        if self.is_word("yield") {
            let value = self.yield_expression()?;
            self.expect_op(")")?;
            return Ok(value);
        }
        let (first, starred) = self.star_named_expression()?;
        if self.comprehension_ahead() {
            if starred {
                return Err(SyntaxError);
            }
            let clauses = self.comprehension_clauses()?;
            self.expect_op(")")?;
            return Ok(self.other(&[first, clauses]));
        }
        if self.is_op(",") {
            let mut items = vec![first];
            while self.eat_op(",") {
                if self.is_op(")") {
                    break;
                }
                items.push(self.star_named_expression()?.0);
            }
            self.expect_op(")")?;
            return Ok(self.other(&items));
        }
        self.expect_op(")")?;
        if starred { Err(SyntaxError) } else { Ok(first) }
    }

    fn list(&mut self) -> Parse<Parsed> {
        self.expect_op("[")?;
        if self.eat_op("]") {
            return Ok(self.other(&[]));
        }
        let (first, starred) = self.star_named_expression()?;
        if self.comprehension_ahead() {
            if starred {
                return Err(SyntaxError);
            }
            let clauses = self.comprehension_clauses()?;
            self.expect_op("]")?;
            return Ok(self.other(&[first, clauses]));
        }
        let mut items = vec![first];
        while self.eat_op(",") {
            if self.is_op("]") {
                break;
            }
            items.push(self.star_named_expression()?.0);
        }
        self.expect_op("]")?;
        Ok(self.other(&items))
    }

    fn braces(&mut self) -> Parse<Parsed> {
        self.expect_op("{")?;
        if self.eat_op("}") {
            return Ok(self.other(&[]));
        }
        let mut items = Vec::new();
        let dict = if self.eat_op("**") {
            items.push(self.bitwise(0)?);
            true
        } else if self.is_op("*") || self.walrus_ahead() {
            let (first, starred) = self.star_named_expression()?;
            items.push(first);
            if starred && self.comprehension_ahead() {
                return Err(SyntaxError);
            }
            false
        } else {
            items.push(self.expression()?);
            if self.eat_op(":") {
                items.push(self.expression()?);
                true
            } else {
                false
            }
        };
        if self.comprehension_ahead() {
            if dict && items.len() == 1 {
                return Err(SyntaxError);
            }
            items.push(self.comprehension_clauses()?);
            self.expect_op("}")?;
            return Ok(self.other(&items));
        }
        while self.eat_op(",") {
            if self.is_op("}") {
                break;
            }
            if !dict {
                items.push(self.star_named_expression()?.0);
            } else if self.eat_op("**") {
                items.push(self.bitwise(0)?);
            } else {
                items.push(self.expression()?);
                self.expect_op(":")?;
                items.push(self.expression()?);
            }
        }
        self.expect_op("}")?;
        Ok(self.other(&items))
    }

    fn comprehension_clauses(&mut self) -> Parse<Parsed> {
        let mut depth = 0;
        loop {
            self.eat_word("async");
            self.expect_word("for")?;
            let mut clause = self.targets()?;
            self.expect_word("in")?;
            clause = clause.max(self.disjunction()?.depth);
            while self.eat_word("if") {
                clause = clause.max(self.disjunction()?.depth);
            }
            depth = depth.max(1 + clause);
            if !self.comprehension_ahead() {
                return Ok(Parsed { id: OTHER, depth });
            }
        }
    }

    fn targets(&mut self) -> Parse<usize> {
        let mut depth = self.target()?;
        let mut tuple = false;
        while self.eat_op(",") {
            tuple = true;
            if self.is_word("in") || self.is_op(")") || self.is_op("]") {
                break;
            }
            depth = depth.max(self.target()?);
        }
        Ok(depth + usize::from(tuple))
    }

    fn target(&mut self) -> Parse<usize> {
        if self.eat_op("*") {
            if self.is_op("*") {
                return Err(SyntaxError);
            }
            return Ok(1 + self.plain_target()?);
        }
        self.plain_target()
    }

    fn plain_target(&mut self) -> Parse<usize> {
        let start = self.at;
        let simple = self.target_atom();
        if let Ok(depth) = simple
            && !matches!(self.peek(), Tok::Op("." | "(" | "["))
        {
            return Ok(depth);
        }
        self.at = start;
        let mut base = self.atom()?;
        let mut assignable = false;
        loop {
            if self.eat_op(".") {
                self.identifier()?;
                base = self.other(&[base]);
                assignable = true;
            } else if self.is_op("(") {
                base = self.call(base)?;
                assignable = false;
            } else if self.is_op("[") {
                base = self.subscript(base)?;
                assignable = true;
            } else {
                break;
            }
        }
        if assignable { Ok(base.depth) } else { Err(SyntaxError) }
    }

    fn target_atom(&mut self) -> Parse<usize> {
        if self.identifier().is_ok() {
            return Ok(1);
        }
        let close = if self.eat_op("(") {
            ")"
        } else if self.eat_op("[") {
            "]"
        } else {
            return Err(SyntaxError);
        };
        if self.eat_op(close) {
            return Ok(1);
        }
        let starred = self.is_op("*");
        let single = self.target()?;
        if self.is_op(close) {
            self.at += 1;
            return if starred && close == ")" { Err(SyntaxError) } else { Ok(single + usize::from(close == "]")) };
        }
        let mut depth = single;
        while self.eat_op(",") {
            if self.is_op(close) {
                break;
            }
            depth = depth.max(self.target()?);
        }
        self.expect_op(close)?;
        Ok(1 + depth)
    }

    fn lambda(&mut self) -> Parse<Parsed> {
        self.expect_word("lambda")?;
        let mut depth = 1;
        let (mut plain, mut after_star) = (0, 0);
        let (mut seen_default, mut seen_slash, mut seen_star, mut bare_star, mut seen_keywords) = (false, false, false, false, false);
        while !self.is_op(":") {
            if seen_keywords {
                return Err(SyntaxError);
            }
            if self.eat_op("/") {
                if plain == 0 || seen_slash || seen_star {
                    return Err(SyntaxError);
                }
                seen_slash = true;
            } else if self.eat_op("**") {
                self.identifier()?;
                seen_keywords = true;
                depth = depth.max(2);
            } else if self.eat_op("*") {
                if seen_star {
                    return Err(SyntaxError);
                }
                seen_star = true;
                bare_star = self.identifier().is_err();
                depth = depth.max(2);
            } else {
                self.identifier()?;
                depth = depth.max(2);
                if seen_star {
                    after_star += 1;
                } else {
                    plain += 1;
                }
                if self.eat_op("=") {
                    depth = depth.max(1 + self.expression()?.depth);
                    seen_default |= !seen_star;
                } else if seen_default && !seen_star {
                    return Err(SyntaxError);
                }
            }
            if !self.eat_op(",") {
                break;
            }
        }
        if bare_star && after_star == 0 {
            return Err(SyntaxError);
        }
        self.expect_op(":")?;
        let body = self.expression()?;
        Ok(Parsed { id: OTHER, depth: 1 + depth.max(body.depth) })
    }
}

pub(crate) fn parse(source: &str) -> Result<Tree, SyntaxError> {
    if source.contains('\0') {
        return Err(SyntaxError);
    }
    let mut text: Vec<char> = source.replace("\r\n", "\n").replace('\r', "\n").chars().collect();
    let lexer = Lexer { src: &[], at: 0, brackets: Vec::new(), fstrings: Vec::new(), out: Vec::new() };
    let ends_in_blanks = text.iter().rev().take_while(|c| matches!(c, ' ' | '\t' | '\x0c')).count() > 0
        && text.iter().rev().find(|c| !matches!(c, ' ' | '\t' | '\x0c')) == Some(&'\n');
    if text.last() != Some(&'\n') && !ends_in_blanks {
        text.push('\n');
    }
    let tokens = Lexer { src: &text, ..lexer }.run()?;
    let mut parser = Parser { tokens, at: 0, nodes: vec![Node::Other], nesting: 0 };
    let root = parser.input()?;
    if root.depth > MAX_TREE_DEPTH {
        return Err(SyntaxError);
    }
    Ok(Tree { nodes: parser.nodes, root: root.id })
}
