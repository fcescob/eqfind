use crate::support::fsum;

pub fn logsum(values: &[f64]) -> f64 {
    let Some(&first) = values.first() else { return f64::NEG_INFINITY };
    let m = values[1..].iter().fold(first, |m, &x| if x > m { x } else { m });
    if m == f64::NEG_INFINITY {
        return m;
    }
    m + fsum(values.iter().map(|x| (x - m).exp())).ln()
}
