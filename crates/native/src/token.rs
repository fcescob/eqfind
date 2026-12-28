use std::borrow::Cow;
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Token {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Rootn,
    Neg,
    Inv,
    Abs,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Exp,
    Log,
    AddOpen,
    AddClose,
    SubTurn,
    MulOpen,
    MulClose,
    DivTurn,
    Var(u32),
    Constant,
    Pi,
    E,
    Literal(Literal),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Literal(Box<str>);

pub type Program = Vec<Token>;

pub fn parse_program<S: AsRef<str>>(tokens: &[S]) -> Program {
    tokens.iter().map(|t| Token::from(t.as_ref())).collect()
}

const FIXED: [Token; 32] = [
    Token::Add,
    Token::Sub,
    Token::Mul,
    Token::Div,
    Token::Pow,
    Token::Rootn,
    Token::Neg,
    Token::Inv,
    Token::Abs,
    Token::Sin,
    Token::Cos,
    Token::Tan,
    Token::Asin,
    Token::Acos,
    Token::Atan,
    Token::Sinh,
    Token::Cosh,
    Token::Tanh,
    Token::Asinh,
    Token::Acosh,
    Token::Atanh,
    Token::Exp,
    Token::Log,
    Token::AddOpen,
    Token::AddClose,
    Token::SubTurn,
    Token::MulOpen,
    Token::MulClose,
    Token::DivTurn,
    Token::Constant,
    Token::Pi,
    Token::E,
];

impl From<&str> for Token {
    fn from(text: &str) -> Token {
        if let Some(token) = FIXED.iter().find(|token| token.fixed() == Some(text)) {
            return token.clone();
        }
        if let Some(digits) = text.strip_prefix('x')
            && !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
            && (digits == "0" || !digits.starts_with('0'))
            && let Ok(k) = digits.parse::<u32>()
        {
            return Token::Var(k);
        }
        Token::Literal(Literal(text.into()))
    }
}

impl Token {
    fn fixed(&self) -> Option<&'static str> {
        Some(match self {
            Token::Add => "+",
            Token::Sub => "-",
            Token::Mul => "*",
            Token::Div => "/",
            Token::Pow => "pow",
            Token::Rootn => "rootn",
            Token::Neg => "neg",
            Token::Inv => "inv",
            Token::Abs => "abs",
            Token::Sin => "sin",
            Token::Cos => "cos",
            Token::Tan => "tan",
            Token::Asin => "asin",
            Token::Acos => "acos",
            Token::Atan => "atan",
            Token::Sinh => "sinh",
            Token::Cosh => "cosh",
            Token::Tanh => "tanh",
            Token::Asinh => "asinh",
            Token::Acosh => "acosh",
            Token::Atanh => "atanh",
            Token::Exp => "exp",
            Token::Log => "log",
            Token::AddOpen => "<add>",
            Token::AddClose => "</add>",
            Token::SubTurn => "<sub>",
            Token::MulOpen => "<mul>",
            Token::MulClose => "</mul>",
            Token::DivTurn => "<div>",
            Token::Constant => "<constant>",
            Token::Pi => "np.pi",
            Token::E => "np.e",
            Token::Var(_) | Token::Literal(_) => return None,
        })
    }

    fn text(&self) -> Cow<'_, str> {
        match self {
            Token::Var(k) => Cow::Owned(format!("x{k}")),
            Token::Literal(literal) => Cow::Borrowed(&literal.0),
            fixed => Cow::Borrowed(fixed.fixed().unwrap_or_default()),
        }
    }

    pub(crate) fn write_text(&self, out: &mut String) {
        use fmt::Write;
        match self {
            Token::Var(k) => write!(out, "x{k}").unwrap_or_default(),
            Token::Literal(literal) => out.push_str(&literal.0),
            fixed => out.push_str(fixed.fixed().unwrap_or_default()),
        }
    }

    pub(crate) fn chars(&self) -> usize {
        match self {
            Token::Literal(literal) => literal.0.chars().count(),
            Token::Var(k) => 2 + k.checked_ilog10().unwrap_or(0) as usize,
            fixed => fixed.fixed().map_or(0, str::len),
        }
    }

    pub(crate) fn is_binary(&self) -> bool {
        matches!(self, Token::Add | Token::Sub | Token::Mul | Token::Div | Token::Pow | Token::Rootn)
    }

    pub(crate) fn is_unary(&self) -> bool {
        matches!(
            self,
            Token::Neg
                | Token::Inv
                | Token::Abs
                | Token::Sin
                | Token::Cos
                | Token::Tan
                | Token::Asin
                | Token::Acos
                | Token::Atan
                | Token::Sinh
                | Token::Cosh
                | Token::Tanh
                | Token::Asinh
                | Token::Acosh
                | Token::Atanh
                | Token::Exp
                | Token::Log
        )
    }

    pub(crate) fn group(&self) -> Option<(Token, Token)> {
        match self {
            Token::AddOpen => Some((Token::SubTurn, Token::AddClose)),
            Token::MulOpen => Some((Token::DivTurn, Token::MulClose)),
            _ => None,
        }
    }
}

impl fmt::Display for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text())
    }
}

impl Literal {
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }

    pub(crate) fn float(&self) -> Option<f64> {
        parse_float(&self.0)
    }
}

fn is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\x1c'..='\x1f')
}

fn grouped_digits(digits: &str) -> bool {
    let bytes = digits.as_bytes();
    !bytes.is_empty()
        && bytes
            .iter()
            .enumerate()
            .all(|(i, &b)| b.is_ascii_digit() || (b == b'_' && i > 0 && i + 1 < bytes.len() && bytes[i - 1] != b'_' && bytes[i + 1] != b'_'))
}

struct Decimal {
    negative: bool,
    integer: String,
    fraction: String,
    exponent: i64,
}

fn decimal(text: &str) -> Option<Decimal> {
    let text = text.trim_matches(is_space);
    let (negative, body) = match text.as_bytes().first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, text),
    };
    let (mantissa, exponent) = match body.find(['e', 'E']) {
        Some(at) => {
            let digits = &body[at + 1..];
            let (sign, digits) = match digits.as_bytes().first()? {
                b'-' => (-1, &digits[1..]),
                b'+' => (1, &digits[1..]),
                _ => (1, digits),
            };
            if !grouped_digits(digits) {
                return None;
            }
            let value = digits.bytes().filter(|b| *b != b'_').fold(0i64, |v, b| (v * 10 + i64::from(b - b'0')).min(1 << 40));
            (&body[..at], sign * value)
        }
        None => (body, 0),
    };
    let (integer, fraction) = match mantissa.find('.') {
        Some(at) => (&mantissa[..at], &mantissa[at + 1..]),
        None => (mantissa, ""),
    };
    if integer.is_empty() && fraction.is_empty() {
        return None;
    }
    if (!integer.is_empty() && !grouped_digits(integer)) || (!fraction.is_empty() && !grouped_digits(fraction)) {
        return None;
    }
    let plain = |digits: &str| digits.chars().filter(|c| *c != '_').collect::<String>();
    Some(Decimal { negative, integer: plain(integer), fraction: plain(fraction), exponent })
}

pub(crate) fn parse_float(text: &str) -> Option<f64> {
    let trimmed = text.trim_matches(is_space);
    let unsigned = trimmed.strip_prefix(['+', '-']).unwrap_or(trimmed);
    let lower = unsigned.to_ascii_lowercase();
    if lower == "inf" || lower == "infinity" || lower == "nan" {
        let value = if lower == "nan" { f64::NAN } else { f64::INFINITY };
        return Some(if trimmed.starts_with('-') { -value } else { value });
    }
    let parts = decimal(text)?;
    let spelled = format!(
        "{}{}.{}e{}",
        if parts.negative { "-" } else { "" },
        if parts.integer.is_empty() { "0" } else { &parts.integer },
        if parts.fraction.is_empty() { "0" } else { &parts.fraction },
        parts.exponent
    );
    spelled.parse().ok()
}

pub(crate) struct ParsedInt {
    negative: bool,
    digits: String,
}

impl ParsedInt {
    pub(crate) fn is_zero(&self) -> bool {
        self.digits.bytes().all(|b| b == b'0')
    }

    pub(crate) fn to_f64(&self) -> f64 {
        let magnitude: f64 = self.digits.parse().unwrap_or(f64::INFINITY);
        if self.negative { -magnitude } else { magnitude }
    }

    pub(crate) fn to_i64(&self) -> i64 {
        let magnitude = self.digits.bytes().fold(0i64, |v, b| v.saturating_mul(10).saturating_add(i64::from(b - b'0')));
        if self.negative { -magnitude } else { magnitude }
    }
}

pub(crate) fn parse_int(text: &str) -> Option<ParsedInt> {
    let text = text.trim_matches(is_space);
    let (negative, digits) = match text.as_bytes().first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, text),
    };
    grouped_digits(digits).then(|| ParsedInt { negative, digits: digits.chars().filter(|c| *c != '_').collect() })
}

pub(crate) fn parse_rational(text: &str) -> Option<(i128, i128)> {
    let parts = decimal(text)?;
    let digits = format!("{}{}", parts.integer, parts.fraction);
    let digits = digits.trim_start_matches('0');
    if digits.is_empty() {
        return Some((0, 1));
    }
    let mut p: i128 = digits.parse().ok()?;
    let mut q: i128 = 1;
    let scale = parts.exponent - parts.fraction.len() as i64;
    if scale >= 0 {
        for _ in 0..scale {
            p = p.checked_mul(10)?;
        }
    } else {
        let (mut twos, mut fives) = (-scale, -scale);
        while twos > 0 && p % 2 == 0 {
            p /= 2;
            twos -= 1;
        }
        while fives > 0 && p % 5 == 0 {
            p /= 5;
            fives -= 1;
        }
        for _ in 0..twos {
            q = q.checked_mul(2)?;
        }
        for _ in 0..fives {
            q = q.checked_mul(5)?;
        }
    }
    Some((if parts.negative { -p } else { p }, q))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_round_trip_through_their_strings() {
        let text = [
            "+",
            "-",
            "*",
            "/",
            "pow",
            "rootn",
            "neg",
            "inv",
            "abs",
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "sinh",
            "cosh",
            "tanh",
            "asinh",
            "acosh",
            "atanh",
            "exp",
            "log",
            "<add>",
            "</add>",
            "<sub>",
            "<mul>",
            "</mul>",
            "<div>",
            "x1",
            "x12",
            "x0",
            "<constant>",
            "np.pi",
            "np.e",
            "2",
            "-0.5",
            "1e-05",
            "x01",
            "x",
            "3/4",
            "",
        ];
        let program = parse_program(&text);
        assert_eq!(program.iter().map(|t| t.to_string()).collect::<Vec<_>>(), text);
        assert_eq!(program[29], Token::Var(1));
        assert_eq!(program[31], Token::Var(0));
        assert!(matches!(program[38], Token::Literal(_)));
        assert!(matches!(program[39], Token::Literal(_)));
    }

    #[test]
    fn parses_float_literals() {
        let accepted = [
            ("inf", f64::INFINITY),
            ("-Infinity", f64::NEG_INFINITY),
            ("1e400", f64::INFINITY),
            (" 2 ", 2.),
            ("1.e3", 1000.),
            ("1_0.0_1e1_0", 100100000000.),
            ("1e+5", 1e5),
            ("1E5", 1e5),
            ("\t3\n", 3.),
            ("3\x0b", 3.),
            (".5", 0.5),
            ("5.", 5.),
            ("-0.0", -0.),
            ("0.1", 0.1),
            ("1e-05", 1e-5),
            ("123456789.12345678", 123456789.12345678),
        ];
        for (text, value) in accepted {
            assert_eq!(parse_float(text).map(f64::to_bits), Some(value.to_bits()), "{text:?}");
        }
        assert!(parse_float("+nan").is_some_and(f64::is_nan));
        for text in ["0x10", "1__0", "1e", "--1", "_1", "1_", "1._5", "1 0", "", ".", "e5", "x1", "1e_5", "1_e5", "3/4"] {
            assert_eq!(parse_float(text), None, "{text:?}");
        }
    }

    #[test]
    fn parses_integer_literals() {
        for (text, value) in [("5", 5), (" 5 ", 5), ("+5", 5), ("-0", 0), ("0_1", 1), ("007", 7), ("-12", -12)] {
            assert_eq!(parse_int(text).map(|v| v.to_i64()), Some(value), "{text:?}");
        }
        for text in ["5.0", "1e3", "", "1__0", "0x1", "+ 5", "_1", "1_"] {
            assert!(parse_int(text).is_none(), "{text:?}");
        }
        assert!(parse_int("-0").unwrap().is_zero());
        assert_eq!(parse_int("99999999999999999999999999").unwrap().to_i64(), i64::MAX);
        assert_eq!(parse_int("9007199254740993").unwrap().to_f64(), 9007199254740992.);
    }

    #[test]
    fn rationals_are_exact() {
        let cases = [
            ("0.5", (1, 2)),
            ("1e-3", (1, 1000)),
            ("2.50", (5, 2)),
            ("-0.0", (0, 1)),
            ("1_0", (10, 1)),
            ("1e5", (100000, 1)),
            (".5", (1, 2)),
            ("5.", (5, 1)),
            ("+3", (3, 1)),
            ("-0.125", (-1, 8)),
            ("0.1", (1, 10)),
            ("12e-1", (6, 5)),
        ];
        for (text, value) in cases {
            assert_eq!(parse_rational(text), Some(value), "{text:?}");
        }
        assert_eq!(parse_rational("1e-60"), None);
        assert_eq!(parse_rational("inf"), None);
    }
}
