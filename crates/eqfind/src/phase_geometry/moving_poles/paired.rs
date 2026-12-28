use super::{Mat, Seed, dot, solve};

fn pencil(x: &Mat, y: &[f64], i: usize, j: usize) -> Option<Seed> {
    let (n, d) = x.shape();
    let mut support = Vec::new();
    for b in 0..=d {
        for a in 0..=b {
            for k in 0..3 {
                for l in 0..2 {
                    let mut word = [a, b, d, d, d];
                    word[2..2 + k].fill(i);
                    if l == 1 {
                        word[4] = j;
                    }
                    word.sort_unstable();
                    support.push(word);
                }
            }
        }
    }
    support.sort_unstable();
    support.dedup();
    let p = support.len();
    if n < 2 * (p + 5) {
        return None;
    }
    let mut a = Mat::zeros(n, p + 5);
    let mut target = vec![0.; n];
    for (r, (&t, row)) in y.iter().zip(x.row_iter()).enumerate() {
        let (u, v) = (row[i], row[j]);
        let (base, extra) = a.row_mut(r).split_at_mut(p);
        for (z, w) in base.iter_mut().zip(&support) {
            *z = w.iter().take_while(|&&k| k < d).map(|&k| row[k]).product();
        }
        extra.copy_from_slice(&[t, t * u, t * v, t * u * v, t * u * u * v]);
        target[r] = -t * u * u;
    }
    let norms = a.col_norms();
    let beta = solve(&mut a, &target)?;
    let q = &beta[p..];
    let slope = q[4];
    if !slope.is_normal() {
        return None;
    }
    let gap = (q[2] - slope * q[0]).hypot(q[3] - slope * q[1]);
    if gap > 0.01 * slope.abs() * q[0].hypot(q[1]).max(1.) {
        return None;
    }
    let center = -q[1] / 2.;
    let bend = q[0] - center * center;
    let b: Vec<_> = beta.iter().zip(norms).map(|(v, s)| v * s).collect();
    let loss = a.row_iter().zip(&target).map(|(r, t)| (t - dot(r, &b)).powi(2)).sum::<f64>();
    let error = (loss / dot(&target, &target)).sqrt();
    (error < 1e-4).then_some(Seed { axis: [i, j], center: [center, -slope.recip()], count: 2, bend: Some(bend), error })
}

pub(super) fn nominate(x: &Mat, y: &[f64], indices: &[usize]) -> Option<Seed> {
    indices.iter().flat_map(|&i| (0..x.cols()).filter_map(move |j| if i == j { None } else { pencil(x, y, i, j) })).min_by(|a, b| a.error.total_cmp(&b.error))
}
