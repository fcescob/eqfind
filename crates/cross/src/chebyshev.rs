pub(crate) fn vander(x: f64, out: &mut [f64]) {
    out[0] = x * 0. + 1.;
    if out.len() > 1 {
        let twice = 2. * x;
        out[1] = x;
        for i in 2..out.len() {
            out[i] = out[i - 1] * twice - out[i - 2];
        }
    }
}

pub(crate) fn value(x: f64, c: &[f64]) -> f64 {
    match c {
        [c0] => c0 + 0. * x,
        [c0, c1] => c0 + c1 * x,
        _ => {
            let twice = 2. * x;
            let n = c.len();
            let (mut c0, mut c1) = (c[n - 2], c[n - 1]);
            for i in 3..=n {
                let previous = c0;
                c0 = c[n - i] - c1;
                c1 = previous + c1 * twice;
            }
            c0 + c1 * x
        }
    }
}

pub(crate) fn derivative(c: &[f64], order: usize) -> Vec<f64> {
    if order >= c.len() {
        return vec![c[0] * 0.];
    }
    let mut c = c.to_vec();
    for _ in 0..order {
        let n = c.len() - 1;
        let mut der = vec![0.; n];
        for j in (3..=n).rev() {
            der[j - 1] = (2 * j) as f64 * c[j];
            c[j - 2] += (j as f64 * c[j]) / (j - 2) as f64;
        }
        if n > 1 {
            der[1] = 4. * c[2];
        }
        der[0] = c[1];
        c = der;
    }
    c
}

fn trimmed(c: &[f64]) -> &[f64] {
    let mut n = c.len();
    while n > 1 && c[n - 1] == 0. {
        n -= 1;
    }
    &c[..n]
}

fn trim(mut c: Vec<f64>) -> Vec<f64> {
    c.truncate(trimmed(&c).len());
    c
}

pub(crate) fn subtract(a: &[f64], b: &[f64]) -> Vec<f64> {
    let (a, b) = (trimmed(a), trimmed(b));
    let mut out: Vec<f64> = a.iter().zip(b).map(|(u, v)| u - v).collect();
    if a.len() > b.len() {
        out.extend_from_slice(&a[b.len()..]);
    } else {
        out.extend(b[a.len()..].iter().map(|v| -v));
    }
    trim(out)
}

pub(crate) fn multiply(a: &[f64], b: &[f64]) -> Vec<f64> {
    let laurent = |c: &[f64]| -> Vec<f64> {
        let n = c.len();
        let mut z = vec![0.; 2 * n - 1];
        for (i, v) in c.iter().enumerate() {
            z[n - 1 + i] = v / 2.;
        }
        (0..2 * n - 1).map(|i| z[i] + z[2 * n - 2 - i]).collect()
    };
    let (z1, z2) = (laurent(trimmed(a)), laurent(trimmed(b)));
    let (long, short) = if z2.len() > z1.len() { (&z2, &z1) } else { (&z1, &z2) };
    let half = (long.len() + short.len()) / 2;
    let mut out: Vec<f64> = (half - 1..long.len() + short.len() - 1)
        .map(|k| {
            let first = k.saturating_sub(short.len() - 1);
            let last = k.min(long.len() - 1);
            (first..=last).fold(0., |sum, j| sum + long[j] * short[k - j])
        })
        .collect();
    for v in &mut out[1..] {
        *v *= 2.;
    }
    trim(out)
}

pub(crate) fn scaled(a: f64, c: &[f64]) -> Vec<f64> {
    c.iter().map(|v| a * v).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chebyshev_series_operations() {
        assert_eq!(derivative(&[1., 2., 3., 4.], 1), [14., 12., 24.]);
        assert_eq!(derivative(&[1., 2., 3., 4., 5.], 1), [14., 52., 24., 40.]);
        assert_eq!(derivative(&[1., 2., 3., 4., 5.], 2), [172., 96., 240.]);
        assert_eq!(derivative(&[3., 2.], 2), [0.]);
        assert_eq!(multiply(&[1., 2., 3.], &[4., 5.]), [9., 20.5, 17., 7.5]);
        assert_eq!(multiply(&[4., 5., 0.], &[1., 2., 3.]), [9., 20.5, 17., 7.5]);
        assert_eq!(multiply(&[2.], &[0., 0.]), [0.]);
        assert_eq!(subtract(&[1., 2., 3.], &[1e-4]), [1. - 1e-4, 2., 3.]);
        assert_eq!(subtract(&[1., 2.], &[0., 2., 0.]), [1.]);
        let mut row = [0.; 4];
        vander(0.5, &mut row);
        assert_eq!(row, [1., 0.5, -0.5, -1.]);
        assert_eq!(value(0.5, &[1., 2., 3., 4.]), 1. + 1. - 1.5 - 4.);
        assert_eq!(value(0.5, &[7.]), 7.);
    }
}
