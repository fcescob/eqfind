const DIGITS: usize = 17;

fn digits(x: f64) -> (Vec<u8>, i32) {
    let exact = format!("{x:.800e}");
    let (mantissa, exponent) = exact.split_once('e').expect("scientific notation");
    let mut exponent: i32 = exponent.parse().expect("decimal exponent");
    let all: Vec<u8> = mantissa.bytes().filter(u8::is_ascii_digit).map(|b| b - b'0').collect();
    let mut kept = all[..DIGITS].to_vec();
    if all[DIGITS] >= 5 {
        match kept.iter().rposition(|d| *d != 9) {
            Some(i) => {
                kept[i] += 1;
                kept[i + 1..].fill(0);
            }
            None => {
                kept.fill(0);
                kept[0] = 1;
                exponent += 1;
            }
        }
    }
    (kept, exponent)
}

fn float_text(x: f64, strip: bool) -> String {
    let (digits, exponent) = digits(x.abs());
    let mut text: String = digits.iter().map(|d| (b'0' + d) as char).collect();
    let fixed = -5 < exponent && exponent < DIGITS as i32;
    let split = if fixed && exponent >= 0 { exponent as usize + 1 } else { 1 };
    if fixed && exponent < 0 {
        text.insert_str(0, &"0".repeat(-exponent as usize));
    }
    text.insert(split, '.');
    if strip {
        text.truncate(text.trim_end_matches('0').len());
        if text.ends_with('.') {
            text.push('0');
        }
    }
    let sign = if x < 0. { "-" } else { "" };
    if fixed {
        format!("{sign}{text}")
    } else if exponent >= 0 {
        format!("{sign}{text}e+{exponent}")
    } else {
        format!("{sign}{text}e{exponent}")
    }
}

pub(crate) struct Linear {
    slopes: Vec<(usize, f64)>,
    constant: Option<f64>,
}

impl Linear {
    pub(crate) fn new(slopes: impl IntoIterator<Item = (usize, f64)>, constant: Option<f64>) -> Linear {
        Linear { slopes: slopes.into_iter().filter(|(_, c)| *c != 0.).collect(), constant: constant.filter(|c| *c != 0.) }
    }

    pub(crate) fn text(&self) -> String {
        let product = |(j, c): &(usize, f64)| format!("{}*x{j}", float_text(*c, true));
        match (self.slopes.as_slice(), self.constant) {
            ([], None) => "0".into(),
            ([], Some(c)) => float_text(c, false),
            ([only], None) => product(only),
            (slopes, constant) => {
                let mut terms: Vec<String> = slopes.iter().map(product).collect();
                if let Some(c) = constant {
                    if c > 0. && slopes.len() == 1 && slopes[0].1 < 0. {
                        terms.insert(0, float_text(c, true));
                    } else {
                        terms.push(float_text(c, true));
                    }
                }
                let mut text = terms[0].clone();
                for term in &terms[1..] {
                    match term.strip_prefix('-') {
                        Some(magnitude) => {
                            text.push_str(" - ");
                            text.push_str(magnitude);
                        }
                        None => {
                            text.push_str(" + ");
                            text.push_str(term);
                        }
                    }
                }
                text
            }
        }
    }

    pub(crate) fn predict(&self, columns: &[Vec<f64>], rows: usize) -> Vec<f64> {
        let mut out = vec![0.; rows];
        for (k, (j, c)) in self.slopes.iter().enumerate() {
            for (value, x) in out.iter_mut().zip(&columns[*j]) {
                *value = if k == 0 { c * x } else { *value + c * x };
            }
        }
        if let Some(c) = self.constant {
            for value in &mut out {
                *value = if self.slopes.is_empty() { c } else { *value + c };
            }
        }
        out
    }
}
