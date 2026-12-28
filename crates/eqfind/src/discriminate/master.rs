use super::Atom;
use eqfind_linalg::{Mat, all_finite, axpy, cho_factor, dot, max_abs};

pub(super) struct Candidate {
    pub mass: Vec<f64>,
    pub shares: Vec<f64>,
    pub w: Vec<f64>,
}

fn step(s: &[f64], ds: &[f64]) -> f64 {
    s.iter().zip(ds).filter(|&(_, &d)| d < 0.).fold(1_f64, |a, (&v, &d)| a.min(-v / d))
}

fn singleton(v: &[f64], b: &[f64], budget: f64) -> Candidate {
    let mut shares = vec![0.; v.len()];
    let mut peak = 0;
    for i in 1..v.len() {
        if v[i].abs() > v[peak].abs() {
            peak = i;
        }
    }
    if budget > 0. {
        shares[peak] = 1.;
    }
    let w = v.iter().enumerate().map(|(i, &x)| (b[i] + budget * shares[i]) * x).collect();
    Candidate { mass: vec![1.], shares, w }
}

pub(super) fn solve(atoms: &[Atom], previous: &[f64], budget: f64) -> Candidate {
    let n = previous.len();
    let k = atoms.len();
    let scale = budget.max(max_abs(previous));
    let b: Vec<_> = previous.iter().map(|&v| v / scale.max(f64::MIN_POSITIVE)).collect();
    let budget = budget / scale.max(f64::MIN_POSITIVE);
    if k == 1 {
        return singleton(&atoms[0].v, &b, budget);
    }

    let active = |i: usize| budget > 0. || b[i] > 0.;
    let mut size = 0_f64;
    for atom in atoms {
        for (i, &x) in atom.v.iter().enumerate() {
            if active(i) {
                size = size.max(x.abs());
            }
        }
    }
    let value = |i: usize, j: usize| {
        if active(i) && size > 0. { atoms[j].v[i] / size } else { 0. }
    };
    let epigraph = budget > 0.;
    let p = k - 1 + usize::from(epigraph);
    let m = k + if epigraph { 2 * n } else { 0 };
    let mut c = Mat::zeros(m, p);
    let mut slack = vec![1. / k as f64; m];
    let mut dual = vec![1. / m as f64; m];
    let mut z = 1.5;
    for j in 0..k - 1 {
        c[(0, j)] = -1.;
        c[(j + 1, j)] = 1.;
    }
    let mut r = Mat::zeros(n + usize::from(epigraph), p);
    for i in 0..n {
        let origin = value(i, 0);
        let mut v = origin;
        for j in 0..k - 1 {
            let d = value(i, j + 1) - origin;
            r[(i, j)] = d * b[i].sqrt();
            if epigraph {
                c[(k + i, j)] = -d;
                c[(k + n + i, j)] = d;
                v += d / k as f64;
            }
        }
        if epigraph {
            c[(k + i, p - 1)] = 1.;
            c[(k + n + i, p - 1)] = 1.;
            slack[k + i] = z - v;
            slack[k + n + i] = z + v;
        }
    }
    if epigraph {
        r[(n, p - 1)] = budget.sqrt();
    }
    let h = r.gram();
    let mut scaled = Mat::zeros(m, p);
    let mut grad = vec![0.; p];
    let mut v = vec![0.; n];
    let mut w = vec![0.; n];
    let mut shares = vec![0.; n];
    let mut best = Candidate { mass: vec![0.; k], w: vec![0.; n], shares: vec![0.; n] };
    let (mut lower, mut upper) = (f64::NEG_INFINITY, f64::INFINITY);
    for _ in 0..56 {
        let total: f64 = slack[..k].iter().sum();
        grad.fill(0.);
        for i in 0..n {
            v[i] = (0..k).map(|j| value(i, j) * slack[j]).sum::<f64>() / total;
            if b[i] > 0. {
                axpy(b[i].sqrt() * v[i], r.row(i), &mut grad);
            }
            let shadow = if epigraph { dual[k + i] - dual[k + n + i] } else { 0. };
            shares[i] = shadow.abs();
            w[i] = b[i] * v[i] + shadow;
        }
        if epigraph {
            grad[p - 1] = budget * z;
        }
        let primal = (v.iter().zip(&b).map(|(&x, &cost)| cost * x * x).sum::<f64>() + budget * max_abs(&v).powi(2)).sqrt();
        if primal < upper {
            upper = primal;
            best.mass.copy_from_slice(&slack[..k]);
        }
        let sum: f64 = shares.iter().sum();
        let mut variance = 0.;
        for i in 0..n {
            if w[i] != 0. {
                let spent = b[i] + if sum > 0. { budget * shares[i] / sum } else { 0. };
                variance += w[i] * w[i] / spent;
            }
        }
        let bound =
            if variance > 0. { (0..k).map(|j| (0..n).map(|i| w[i] * value(i, j)).sum::<f64>()).fold(f64::INFINITY, f64::min) / variance.sqrt() } else { 0. };
        if bound > lower {
            lower = bound;
            best.w.copy_from_slice(&w);
            best.shares.copy_from_slice(&shares);
        }
        if upper == 0. || upper - lower <= 1e-11 * upper {
            break;
        }

        for i in 0..m {
            let factor = (dual[i] / slack[i]).sqrt();
            for j in 0..p {
                scaled[(i, j)] = c[(i, j)] * factor;
            }
        }
        let mut system = scaled.gram();
        axpy(1., h.as_slice(), system.as_mut_slice());
        let diag: Vec<_> = (0..p).map(|i| system[(i, i)].sqrt().recip()).collect();
        for i in 0..p {
            for j in 0..=i {
                system[(i, j)] *= diag[i] * diag[j];
            }
        }
        let Ok(chol) = cho_factor(&system, true).or_else(|_| {
            for i in 0..p {
                system[(i, i)] += 64. * f64::EPSILON;
            }
            cho_factor(&system, true)
        }) else {
            break;
        };
        let direction = |rhs: &[f64]| {
            let mut dx = c.tmatvec(rhs);
            for j in 0..p {
                dx[j] = (dx[j] - grad[j]) * diag[j];
            }
            let mut dx = chol.solve(&dx);
            for j in 0..p {
                dx[j] *= diag[j];
            }
            let ds = c.matvec(&dx);
            let dl: Vec<_> = (0..m).map(|i| rhs[i] - dual[i] * (1. + ds[i] / slack[i])).collect();
            (dx, ds, dl)
        };
        let mut rhs = vec![0.; m];
        let (_, ds, dl) = direction(&rhs);
        let (ap, ad) = (step(&slack, &ds), step(&dual, &dl));
        let mu = dot(&slack, &dual) / m as f64;
        let predicted = (0..m).map(|i| (slack[i] + ap * ds[i]) * (dual[i] + ad * dl[i])).sum::<f64>() / m as f64;
        let target = mu * (predicted / mu).clamp(0., 1.).powi(3);
        for i in 0..m {
            rhs[i] = (target - ds[i] * dl[i]) / slack[i];
        }
        let (dx, ds, dl) = direction(&rhs);
        if !all_finite(&ds) || !all_finite(&dl) {
            break;
        }
        let ap = 0.995 * step(&slack, &ds);
        let ad = 0.995 * step(&dual, &dl);
        axpy(ap, &ds, &mut slack);
        axpy(ad, &dl, &mut dual);
        if epigraph {
            z += ap * dx[p - 1];
        }
    }
    best
}
