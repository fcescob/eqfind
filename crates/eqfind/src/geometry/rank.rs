use super::Rational;
use eqfind_linalg::{Mat, svd};

const WIDTH: usize = 8;
const TOL: f64 = 1024. * f64::EPSILON;
type Row = [f64; WIDTH];

fn append(r: &mut [Row], mut row: Row) {
    let width = r.len();
    for (i, top) in r.iter_mut().enumerate() {
        if row[i] == 0. {
            continue;
        }
        let length = top[i].hypot(row[i]);
        let (c, s) = (top[i] / length, row[i] / length);
        top[i] = length;
        for j in i + 1..width {
            (top[j], row[j]) = (c * top[j] + s * row[j], c * row[j] - s * top[j]);
        }
    }
}

fn first_candidate(r: &[Row]) -> Option<usize> {
    let cutoff = TOL * r.len() as f64 * r[0][0];
    let mut bound = [0.; WIDTH];
    for j in 0..r.len() {
        let numerator = (0..j).fold(1., |v, i| v + r[i][j].abs() * bound[i]);
        if r[j][j].abs() <= cutoff * numerator {
            return Some(j / 2 + 1);
        }
        bound[j] = numerator / r[j][j].abs();
    }
    None
}

fn recover(kernel: &[f64], center: f64, radius: f64, size: f64) -> Rational {
    let expand = |side: usize, mut scale: f64| {
        let mut a = vec![0.; kernel.len() / 2];
        for (k, pair) in kernel.as_chunks::<2>().0.iter().rev().enumerate() {
            for j in (1..=k).rev() {
                a[j] = a[j - 1] - center * a[j];
            }
            a[0] = scale * pair[side] - center * a[0];
            scale *= radius;
        }
        a
    };
    Rational { p: expand(0, size), q: expand(1, 1.) }
}

pub(super) fn fit(u: &[f64], y: &[f64], max_degree: usize) -> Option<Rational> {
    if u.len() != y.len() || u.len() < 4 || max_degree == 0 {
        return None;
    }
    let limit = 2 * (1 + max_degree.min(WIDTH / 2 - 1));
    let mut distinct = [0.; WIDTH];
    let mut count = 0;
    let (mut lo, mut hi, mut size) = (u[0], u[0], 0_f64);
    for (&x, &v) in u.iter().zip(y) {
        lo = lo.min(x);
        hi = hi.max(x);
        size = size.max(v.abs());
        if count < limit && !distinct[..count].contains(&x) {
            distinct[count] = x;
            count += 1;
        }
    }
    let width = count / 2 * 2;
    if width < 4 || size == 0. {
        return None;
    }
    let center = 0.5 * (lo + hi);
    let radius = (hi - center).max(center - lo);
    let mut triangle = [[0.; WIDTH]; WIDTH];
    let r = &mut triangle[..width];
    for (&x, &v) in u.iter().zip(y) {
        let t = (x - center) / radius;
        let z = -v / size;
        let mut row = [0.; WIDTH];
        let mut power = 1.;
        for pair in row[..width].as_chunks_mut::<2>().0 {
            pair[0] = power;
            pair[1] = z * power;
            power *= t;
        }
        append(r, row);
    }

    for d in first_candidate(r)?..=width / 2 {
        let n = 2 * d;
        let s = svd(&Mat::from_fn(n, n, |i, j| r[i][j])).ok()?;
        let cutoff = TOL * s.s[0];
        if s.s[n - 1] > cutoff {
            continue;
        }
        if d == 1 || s.s[n - 2] <= cutoff {
            return None;
        }
        let fit = recover(s.vt.row(n - 1), center, radius, size);
        let extent = lo.abs().max(hi.abs());
        let q_scale = fit.q.iter().rev().fold(0., |s, a| s * extent + a.abs());
        let valid = u.iter().zip(y).all(|(&x, &v)| {
            let q = fit.q.iter().rev().fold(0., |s, a| s * x + a);
            q.abs() > TOL * q_scale && (fit.eval(x) - v).abs() <= 1e-10 * size
        });
        return valid.then_some(fit);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::fit;

    #[test]
    fn reciprocal_can_have_a_pole_between_samples() {
        let u = [0.12, -0.58, 0.67, -0.21, 0.94, 0.12, -0.7];
        let mut y = u.map(|x| 0.09 / x);
        y[1] += 4. * f64::EPSILON;
        let law = fit(&u, &y, 3).unwrap();
        assert_eq!(law.p.len().max(law.q.len()), 2);
        for x in [-0.08, 0.31] {
            assert!((law.eval(x) - 0.09 / x).abs() < 1e-11);
        }
    }

    #[test]
    fn first_plateau_recovers_polynomial_and_proper_fraction() {
        let u = [0.04, 0.68, 0.1, 0.82, 0.97, 0.29, 0.23, 0.56, 0.44];
        for degree in [2, 3] {
            let f = |x: f64| if degree == 2 { x * x - 0.3 } else { (x - 0.1) / (1. + x * x * x) };
            let y = u.map(f);
            assert!(fit(&u, &y, degree - 1).is_none());
            let law = fit(&u, &y, 3).unwrap();
            assert_eq!(law.p.len().max(law.q.len()), degree + 1);
            assert!((law.eval(0.32) - f(0.32)).abs() < 1e-11);
        }
    }

    #[test]
    fn duplicates_do_not_count_as_evidence_beyond_interpolation() {
        let u = [0., 0.5, 1., -0.5, -1., 0.5, -1., 1., 0.];
        assert!(fit(&u, &u.map(|x| x * x), 3).is_none());
        assert!(fit(&u, &[0.4; 9], 3).is_none());
    }

    #[test]
    fn common_zero_cannot_mask_an_inconsistent_observation() {
        let u = [-0.95, -0.7, -0.2, 0., 0.12, 0.47, 0.75, 0.9];
        let mut y = u;
        y[3] = 0.42;
        assert!(fit(&u, &y, 3).is_none());
    }
}
