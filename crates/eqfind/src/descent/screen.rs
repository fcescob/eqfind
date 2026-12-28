use eqfind_core::Mat;
use eqfind_core::linalg::{QrFactor, axpy, dot};

pub(crate) fn columns_of(qr: &QrFactor, columns: impl ExactSizeIterator<Item = usize>) -> Mat {
    let mut units = Mat::zeros(qr.rows(), columns.len());
    for (i, column) in columns.enumerate() {
        units[(column, i)] = 1.;
    }
    qr.apply_q_mat(&mut units);
    units.t()
}

pub(crate) fn directions(a: &Mat, columns: impl ExactSizeIterator<Item = usize>) -> Mat {
    columns_of(&QrFactor::new(a), columns)
}

pub(crate) const SLACK: f64 = 1e-7;

pub(crate) fn remainders(a: &Mat, targets: &Mat) -> Option<Vec<f64>> {
    const PIVOT: f64 = 1e-6;
    let p = a.cols();
    let mut gram = a.gram();
    let sizes: Vec<_> = (0..p).map(|k| gram[(k, k)]).collect();
    let mut rest: Vec<_> = targets.row_iter().map(|y| dot(y, y)).collect();
    let mut b = a.t_matmul(&targets.t());
    for k in 0..p {
        let (done, tail) = gram.as_mut_slice().split_at_mut((k + 1) * p);
        let row = &mut done[k * p..];
        if !(row[k] > PIVOT * sizes[k]) {
            return None;
        }
        let scale = row[k].sqrt().recip();
        row[k..].iter_mut().for_each(|v| *v *= scale);
        let (done, below) = b.as_mut_slice().split_at_mut((k + 1) * rest.len());
        let along = &mut done[k * rest.len()..];
        for (v, rest) in along.iter_mut().zip(&mut rest) {
            *v *= scale;
            *rest -= *v * *v;
        }
        for (j, (left, right)) in tail.chunks_exact_mut(p).zip(below.chunks_exact_mut(rest.len())).enumerate() {
            let j = k + 1 + j;
            axpy(-row[j], &row[j..], &mut left[j..]);
            axpy(-row[j], along, right);
        }
    }
    Some(rest)
}

pub(crate) fn misses(a: &Mat, y: &[f64], bound: f64) -> bool {
    let target = Mat::from_vec(1, y.len(), y.to_vec());
    remainders(a, &target).is_some_and(|rest| rest[0] > bound * bound + SLACK * dot(y, y))
}

pub(crate) fn log_sum(n: usize, value: impl Fn(usize) -> f64) -> f64 {
    const FRACTION: u64 = (1 << 52) - 1;
    const ONE: u64 = 1023 << 52;
    debug_assert!(n <= 1000);
    let mut exponent = 0;
    let mut mantissa = 1.;
    for i in 0..n {
        let bits = value(i).to_bits();
        exponent += (bits >> 52) as i64 - 1023;
        mantissa *= f64::from_bits(bits & FRACTION | ONE);
    }
    mantissa.ln() + exponent as f64 * std::f64::consts::LN_2
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::linalg::lstsq;
    use eqfind_npyrand::Generator;

    #[test]
    fn screens_agree_with_the_quantities_they_stand_for() {
        let mut rng = Generator::new(2718);
        let a = Mat::from_vec(90, 12, rng.uniform_vec(-1., 1., 1080));
        let y = rng.uniform_vec(-2., 2., 90);
        let rest = lstsq(&a, &y, None).unwrap().residual_ss.unwrap().sqrt();
        assert!(misses(&a, &y, 0.999 * rest));
        assert!(!misses(&a, &y, 1.001 * rest));
        let nulls = directions(&a, 12..20);
        assert!(nulls.matmul(&a).as_slice().iter().all(|v| v.abs() < 1e-13));
        let doubled = Mat::from_fn(90, 13, |i, j| a[(i, j % 12)]);
        assert!(!misses(&doubled, &y, 0.));
        let v: Vec<_> = rng.uniform_vec(-90., 40., 64).into_iter().map(|e| 10f64.powf(e)).collect();
        let sum = v.iter().map(|t| t.ln()).sum::<f64>();
        assert!((log_sum(v.len(), |i| v[i]) - sum).abs() < 1e-11 * sum.abs().max(1.));
    }
}
