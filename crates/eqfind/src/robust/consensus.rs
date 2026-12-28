use eqfind_core::Mat;
use eqfind_core::linalg::{dot, max_abs, mean};

#[derive(Clone, Debug)]
pub struct Consensus {
    pub weights: Vec<f64>,
    pub lower_fvu: f64,
    pub upper_fvu: f64,
    pub member: usize,
    pub member_fvu: f64,
}

pub(super) fn distances(series: &[Vec<f64>]) -> Mat {
    let mut d = Mat::zeros(series.len(), series.len());
    for (i, u) in series.iter().enumerate() {
        for (j, v) in series[..i].iter().enumerate() {
            d[(i, j)] = u.iter().zip(v).map(|(a, b)| (a - b).powi(2)).sum();
            d[(j, i)] = d[(i, j)];
        }
    }
    d
}

fn exchange(d: &Mat, w: &mut [f64], variance: Option<&[f64]>, mut slopes: impl FnMut(&[f64], &mut [f64])) {
    let mut gradient = vec![0.; w.len()];
    for iteration in 0..(64 * w.len()).min(4096) {
        slopes(w, &mut gradient);
        let (mut enter, mut leave) = (0, 0);
        let (mut high, mut low) = (f64::NEG_INFINITY, f64::INFINITY);
        for k in 0..w.len() {
            let slope = gradient[k];
            if slope > high {
                enter = k;
                high = slope;
            }
            if w[k] > 0. && slope < low {
                leave = k;
                low = slope;
            }
        }
        if high - low <= 1e-13 * high.abs().max(low.abs()) || enter == leave {
            break;
        }
        if iteration % 8 == 7
            && let Some(v) = variance
            && correct_face(d, v, &gradient, w).is_some()
        {
            continue;
        }
        let distance = d[(enter, leave)];
        if distance == 0. {
            w[enter] += w[leave];
            w[leave] = 0.;
            continue;
        }
        let (a, b) = variance.map_or((1., 1.), |v| (v[leave], v[enter]));
        let gap = high - low;
        let root = (1. + (a - b) * gap / distance).max(0.).sqrt();
        let take = (b * gap / distance) / (1. + root);
        if !(take > 0.) {
            break;
        }
        if take >= w[leave] {
            w[enter] += w[leave] * a / b;
            w[leave] = 0.;
        } else {
            w[leave] -= take;
            w[enter] += (a * gap / distance) / (1. + root);
        }
        let mass = w.iter().sum::<f64>();
        for p in &mut *w {
            *p /= mass;
        }
    }
}

fn correct_face(d: &Mat, v: &[f64], loss: &[f64], w: &mut [f64]) -> Option<()> {
    let mut support: Vec<_> = (0..w.len()).filter(|&j| w[j] > 0.).collect();
    if !(3..=64).contains(&support.len()) {
        return None;
    }
    let base = (0..support.len()).min_by(|&i, &j| v[support[i]].total_cmp(&v[support[j]]))?;
    let anchor = support.swap_remove(base);
    let size: Vec<_> = support.iter().map(|&j| d[(j, anchor)].sqrt()).collect();
    if size.contains(&0.) {
        return None;
    }
    let r = scatter(d, w) / dot(w, v);
    let fixed = v[anchor] * (loss[anchor] - r);
    let b: Vec<_> = support.iter().zip(&size).map(|(&j, s)| (v[j] * (loss[j] - r) - fixed) / (2. * s)).collect();
    let gram = Mat::from_fn(support.len(), support.len(), |i, j| {
        (d[(anchor, support[i])] + d[(anchor, support[j])] - d[(support[i], support[j])]) / (2. * size[i] * size[j])
    });
    let mut step = eqfind_core::linalg::solve_pos(&gram, &b).ok()?;
    if !(dot(&b, &step) > 0.) {
        return None;
    }
    for (a, s) in step.iter_mut().zip(size) {
        *a /= s;
    }
    step.push(-step.iter().sum::<f64>());
    support.push(anchor);
    let mut alpha = 1_f64;
    for (&i, &a) in support.iter().zip(&step) {
        if !a.is_finite() {
            return None;
        }
        if a < 0. {
            alpha = alpha.min(-w[i] / a);
        }
    }
    if !(alpha > 0.) {
        return None;
    }
    for (&i, a) in support.iter().zip(step) {
        w[i] = (w[i] + alpha * a).max(0.);
    }
    let mass = w.iter().sum::<f64>();
    for t in w {
        *t /= mass;
    }
    Some(())
}

fn scatter(d: &Mat, w: &[f64]) -> f64 {
    0.5 * d.row_iter().zip(w).map(|(row, p)| p * dot(row, w)).sum::<f64>()
}

pub(super) fn maximize(d: &Mat, b: &[f64], w: &mut [f64]) -> f64 {
    exchange(d, w, None, |w, g| {
        for ((t, row), cost) in g.iter_mut().zip(d.row_iter()).zip(b) {
            *t = dot(row, w) + cost;
        }
    });
    scatter(d, w) + dot(w, b)
}

pub fn consensus(predictions: &Mat) -> Option<Consensus> {
    let (n, m) = predictions.shape();
    if n < 2 || m == 0 || !predictions.is_finite() {
        return None;
    }
    let peak = max_abs(predictions.as_slice());
    let unit = f64::from_bits(peak.to_bits() & (0x7ff_u64 << 52)).max(f64::MIN_POSITIVE);
    let mut columns = predictions.columns();
    let mut variance = Vec::with_capacity(m);
    for c in &mut columns {
        let center = c[0] / unit;
        for z in &mut *c {
            *z = *z / unit - center;
        }
        let mu = mean(c);
        let v = c.iter().map(|t| (t - mu).powi(2)).sum::<f64>();
        if !v.is_normal() {
            return None;
        }
        variance.push(v);
    }
    let anchor = (0..m).min_by(|&i, &j| variance[i].total_cmp(&variance[j]))?;
    for (j, c) in columns.iter_mut().enumerate() {
        for (r, t) in c.iter_mut().enumerate() {
            *t = predictions[(r, j)] / unit - predictions[(r, anchor)] / unit;
        }
    }
    let matrix = distances(&columns);
    let (mut pair, mut lower) = ((0, 0), 0.);
    let (mut member, mut member_fvu) = (0, f64::INFINITY);
    for (i, c) in matrix.row_iter().enumerate() {
        for (j, &distance) in c[..i].iter().enumerate() {
            let r = distance / (variance[i].sqrt() + variance[j].sqrt()).powi(2);
            if r > lower {
                lower = r;
                pair = (i, j);
            }
        }
        let risk = c.iter().zip(&variance).map(|(d, v)| d / v).fold(0., f64::max);
        if risk < member_fvu {
            member = i;
            member_fvu = risk;
        }
    }
    if !member_fvu.is_finite() {
        return None;
    }
    let mut weights = vec![0.; m];
    let (i, j) = pair;
    if i == j {
        weights[0] = 1.;
    } else {
        let sum = variance[i].sqrt() + variance[j].sqrt();
        weights[i] = variance[j].sqrt() / sum;
        weights[j] = variance[i].sqrt() / sum;
    }
    let mut prediction = vec![0.; n];
    let mut risks = |w: &[f64], out: &mut [f64]| {
        prediction.fill(0.);
        for (c, &a) in columns.iter().zip(w) {
            if a != 0. {
                eqfind_core::linalg::axpy(a, c, &mut prediction);
            }
        }
        for ((r, c), v) in out.iter_mut().zip(&columns).zip(&variance) {
            *r = c.iter().zip(&prediction).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / v;
        }
    };
    if m > 2 {
        exchange(&matrix, &mut weights, Some(&variance), &mut risks);
        lower = lower.max(scatter(&matrix, &weights) / dot(&variance, &weights));
    }
    let mut residuals = vec![0.; m];
    risks(&weights, &mut residuals);
    let mut upper = max_abs(&residuals);
    if upper > member_fvu {
        weights.fill(0.);
        weights[member] = 1.;
        upper = member_fvu;
    }
    if !upper.is_finite() || !lower.is_finite() {
        return None;
    }
    Some(Consensus { weights, lower_fvu: lower.min(upper), upper_fvu: upper, member, member_fvu })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unequal_scales_meet_at_the_normalized_bisector() {
        for base in [0., 1e15] {
            let p = Mat::from_vec(2, 2, vec![base - 1., base - 3., base + 1., base + 3.]);
            let s = consensus(&p).unwrap();
            assert!((s.lower_fvu - 0.25).abs() < 1e-12 && (s.upper_fvu - 0.25).abs() < 1e-12);
            assert!((s.weights[0] - 0.75).abs() < 1e-12);
            assert_eq!(s.member, 0);
            assert!((s.member_fvu - 4. / 9.).abs() < 1e-12);
        }
    }

    #[test]
    fn no_small_variance_member_can_be_ignored() {
        let points = Mat::from_cols(&[[1e6, -1e6, 0.], [0., 1., -1.], [-1e-6, 0., 1e-6]]);
        for order in [[0, 1, 2], [2, 1, 0], [1, 0, 2]] {
            let s = consensus(&points.select_cols(&order)).unwrap();
            assert!((s.lower_fvu - 1.).abs() < 1e-9 && (s.upper_fvu - 1.).abs() < 1e-9);
            assert!(s.upper_fvu <= s.member_fvu);
        }
    }

    #[test]
    fn simplex_needs_more_than_its_most_separated_pair() {
        let points = Mat::identity(3);
        let p = points.select_cols(&[1, 2, 0, 1]);
        let solution = consensus(&p).unwrap();
        assert!((solution.lower_fvu - 1.).abs() < 1e-10 && (solution.upper_fvu - 1.).abs() < 1e-10);
        for t in p.matvec(&solution.weights) {
            assert!((t - 1. / 3.).abs() < 1e-9);
        }
        let one = consensus(&points.select_cols(&[1, 1])).unwrap();
        assert_eq!(one.upper_fvu, 0.);
        assert!(consensus(&Mat::filled(10, 2, 1.5)).is_none());
    }
}
