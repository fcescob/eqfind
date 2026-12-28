pub(crate) const END: u16 = 10;

pub(crate) const OPS: [&str; 29] = [
    "<add>", "</add>", "<sub>", "<mul>", "</mul>", "<div>", "+", "-", "neg", "*", "/", "abs", "inv", "pow", "rootn", "sin", "cos", "tan", "asin", "acos",
    "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "exp", "log",
];

pub(crate) const FIRST_OP: u16 = 291;
pub(crate) const FIRST_VARIABLE: u16 = 320;

pub(crate) fn expression(tokens: &[u16], columns: &[String]) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let token = tokens[i];
        if token == END {
            return (out.len() > 1).then_some(out);
        }
        if (FIRST_VARIABLE..).contains(&token) && usize::from(token - FIRST_VARIABLE) < columns.len() {
            out.push(columns[usize::from(token - FIRST_VARIABLE)].clone());
        } else if (FIRST_OP..FIRST_VARIABLE).contains(&token) {
            out.push(OPS[usize::from(token - FIRST_OP)].to_string());
        } else if token == 6 {
            out.push("<constant>".to_string());
        } else if token == 31 {
            out.push("np.pi".to_string());
        } else if token == 32 {
            out.push("np.e".to_string());
        } else if token == 33 && tokens.get(i + 9) == Some(&34) {
            let mut bytes = [0u8; 8];
            for (byte, &digit) in bytes.iter_mut().zip(&tokens[i + 1..i + 9]) {
                *byte = u8::try_from(digit.checked_sub(35)?).ok()?;
            }
            let value = f64::from_be_bytes(bytes);
            if !value.is_finite() {
                return None;
            }
            out.push(if value.fract() == 0. && value.abs() <= 1e6 { format!("{}", value as i64) } else { float_repr(value) });
            i += 9;
        } else {
            return None;
        }
        i += 1;
    }
    None
}

fn float_repr(x: f64) -> String {
    let scientific = format!("{x:e}");
    let (mantissa, exponent) = scientific.split_once('e').expect("LowerExp prints an exponent");
    let exponent: i32 = exponent.parse().expect("LowerExp prints a decimal exponent");
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa),
    };
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let count = digits.len() as i32;
    let point = exponent + 1;
    if point <= -4 || point > 16 {
        let fraction = if count > 1 { format!(".{}", &digits[1..]) } else { String::new() };
        format!("{sign}{}{fraction}e{}{:02}", &digits[..1], if exponent < 0 { '-' } else { '+' }, exponent.abs())
    } else if point <= 0 {
        format!("{sign}0.{}{digits}", "0".repeat((-point) as usize))
    } else if point >= count {
        format!("{sign}{digits}{}.0", "0".repeat((point - count) as usize))
    } else {
        format!("{sign}{}.{}", &digits[..point as usize], &digits[point as usize..])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn columns(n: usize) -> Vec<String> {
        (1..=n).map(|j| format!("x{j}")).collect()
    }

    fn constant(value: f64) -> Vec<u16> {
        let mut out = vec![33];
        out.extend(value.to_be_bytes().iter().map(|&b| u16::from(b) + 35));
        out.push(34);
        out
    }

    fn spell(tokens: &[u16], inputs: usize) -> Option<Vec<String>> {
        expression(tokens, &columns(inputs))
    }

    #[test]
    fn operators_variables_and_named_constants() {
        assert_eq!(spell(&[300, 320, 297, 321, 6, 10, 0, 999], 2).unwrap(), ["*", "x1", "+", "x2", "<constant>"]);
        assert_eq!(spell(&[291, 292, 293, 294, 295, 296, 10], 1).unwrap(), ["<add>", "</add>", "<sub>", "<mul>", "</mul>", "<div>"]);
        assert_eq!(spell(&[319, 31, 32, 10], 1).unwrap(), ["log", "np.pi", "np.e"]);
        assert_eq!(expression(&[306, 321, 320, 10], &["x3".to_string(), "x1".to_string()]).unwrap(), ["sin", "x1", "x3"]);
    }

    #[test]
    fn constants_are_ieee_bytes() {
        let program = |value: f64| {
            let mut tokens = vec![297, 320];
            tokens.extend(constant(value));
            tokens.push(10);
            spell(&tokens, 1).map(|p| p[2].clone())
        };
        for (value, text) in [
            (2., "2"),
            (-3., "-3"),
            (-0., "0"),
            (1e6, "1000000"),
            (-1e6, "-1000000"),
            (1_000_001., "1000001.0"),
            (0.5, "0.5"),
            (-1.5e-5, "-1.5e-05"),
            (0.0001, "0.0001"),
            (0.00012345, "0.00012345"),
            (1e16, "1e+16"),
            (1234567890123456.8, "1234567890123456.8"),
            (12345678901234568., "1.2345678901234568e+16"),
            (1e22, "1e+22"),
            (1e-7, "1e-07"),
            (5e-324, "5e-324"),
            (std::f64::consts::PI, "3.141592653589793"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (123456.75, "123456.75"),
            (1e15, "1000000000000000.0"),
        ] {
            assert_eq!(program(value).as_deref(), Some(text), "{value:e}");
        }
        assert_eq!(program(f64::NAN), None);
        assert_eq!(program(f64::INFINITY), None);
    }

    #[test]
    fn malformed_sequences_are_dropped() {
        assert_eq!(spell(&[297, 320, 321], 2), None);
        assert_eq!(spell(&[320, 10], 2), None);
        assert_eq!(spell(&[10], 2), None);
        assert_eq!(spell(&[], 2), None);
        assert_eq!(spell(&[297, 320, 322, 10], 2), None);
        assert!(spell(&[297, 320, 322, 10], 3).is_some());
        assert_eq!(spell(&[297, 320, 0, 10], 2), None);
        assert_eq!(spell(&[297, 320, 100, 10], 2), None);
        assert_eq!(spell(&[297, 320, 337, 10], 17), None);
        let good = [vec![297, 320], constant(1.5), vec![10]].concat();
        assert!(spell(&good, 1).is_some());
        assert_eq!(spell(&good[..good.len() - 2], 1), None);
        let mut open = good.clone();
        open[11] = 33;
        assert_eq!(spell(&open, 1), None);
        for bad in [34, 291, 320, 10, 0] {
            let mut tokens = good.clone();
            tokens[5] = bad;
            assert_eq!(spell(&tokens, 1), None, "byte token {bad}");
        }
        assert_eq!(spell(&[297, 320, 33, 35, 35, 35, 35, 35, 35, 35, 35], 1), None);
    }
}
