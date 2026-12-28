use super::super::spectrum::{LANES, Lanes};
use super::super::{finish, with_trend, wrap};
use super::{Axis, Expr, Mat, PI, Phasor, Trend, Wave, median};

const N: usize = 18;

fn det(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn lift(t: &Axis, w: &Axis, angles: &[f64; N]) -> Option<([f64; 2], f64)> {
    let diff = |i: usize, j: usize| [t.v[i] - t.v[j], w.v[i] - w.v[j]];
    let mut area: f64 = 0.;
    let mut corners = [0; 3];
    for i in 0..N - 2 {
        for j in i + 1..N - 1 {
            let u = diff(j, i);
            for k in j + 1..N {
                let a = det(u, diff(k, i));
                if a.abs() > area.abs() {
                    area = a;
                    corners = [i, j, k];
                }
            }
        }
    }
    if !area.is_normal() {
        return None;
    }
    let [i, j, k] = corners;
    let (a, b) = (diff(j, i), diff(k, i));
    let (h, g) = ((angles[j] - angles[i]) / PI, (angles[k] - angles[i]) / PI);
    let mut residual = [[0.; 3]; N - 3];
    for (p, l) in residual.iter_mut().zip((0..N).filter(|v| !corners.contains(v))) {
        let u = det(diff(l, i), b) / area;
        let v = det(a, diff(l, i)) / area;
        *p = [u, v, (angles[i] - angles[l]) / PI + u * h + v * g];
    }
    for radius in [10_i32, 96] {
        let mut best = (0.2 / PI).powi(2) * (N - 3) as f64;
        let mut winner = None;
        for m in -radius..=radius {
            let first = residual.map(|[u, _, e]| e + m as f64 * u);
            for start in (-radius..=radius).step_by(LANES) {
                let turns: Lanes = std::array::from_fn(|l| (start + l as i32) as f64);
                let mut costs: Lanes = [0.; LANES];
                for (&z, p) in first.iter().zip(&residual) {
                    for (cost, n) in costs.iter_mut().zip(&turns) {
                        let e = z + n * p[1];
                        *cost += (e - e.round()).powi(2);
                    }
                    if costs.iter().all(|&cost| cost >= best) {
                        break;
                    }
                }
                for (n, cost) in (start..=radius).zip(costs) {
                    if cost >= best || radius > 10 && m.abs().max(n.abs()) <= 10 {
                        continue;
                    }
                    best = cost;
                    winner = Some((m, n));
                }
            }
        }
        if let Some((m, n)) = winner {
            let u = PI * (m as f64 + h) / area;
            let v = PI * (n as f64 + g) / area;
            let (r, s) = (u * b[1] - v * a[1], v * a[0] - u * b[0]);
            return Some(([r, s], wrap(angles[i] - r * t.v[i] - s * w.v[i])));
        }
    }
    None
}

pub(super) fn recover(x: &Mat, y: &[f64], trend: &Trend, phase: &[Phasor], bank: &[Axis]) -> Option<Expr> {
    let d = x.cols();
    if !(2..=5).contains(&d) || x.rows() < 4 * N {
        return None;
    }
    let mut order: Vec<_> = (0..x.rows()).collect();
    for i in 0..d {
        for j in 0..d {
            let v: Vec<_> = x.row_iter().map(|r| r[i] * r[j].powi(2)).collect();
            order.select_nth_unstable_by(N, |&a, &b| v[a].abs().total_cmp(&v[b].abs()));
            let rows = &order[..N];
            let angles = std::array::from_fn(|l| {
                let (c, s) = phase[rows[l]];
                0.5 * s.atan2(c)
            });
            let t = Axis { i, j: Some(j), power: 2, v, step: 0. };
            let short = |u: &Axis| Axis { i: u.i, j: u.j, power: u.power, v: rows.iter().map(|&r| u.v[r]).collect(), step: 0. };
            let small = short(&t);
            for u in bank.iter().filter(|a| a.j.is_none()) {
                let slow = short(u);
                let Some((rates, offset)) = lift(&small, &slow, &angles) else { continue };
                let mut local = Wave { trend: trend.clone(), axes: [&small, &slow], rates, offset };
                let target: Vec<_> = rows.iter().map(|&r| y[r]).collect();
                if local.refine(&x.select_rows(rows), &target).is_none() {
                    continue;
                }
                let mut wave = Wave { trend: local.trend, axes: [&t, u], rates: local.rates, offset: local.offset };
                if wave.refine(x, y).is_none() {
                    continue;
                }
                let size = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
                let emit = |wave: &Wave<'_>| finish(x, y, size, |num| with_trend(wave.signal(num), x, &wave.trend.beta, size, num));
                let mut rounded = Wave { trend: wave.trend.clone(), axes: wave.axes, rates: wave.rates, offset: wave.offset };
                for _ in 0..4 {
                    if rounded.balance(x, y).is_none() {
                        break;
                    }
                }
                if let Some(expr) = emit(&rounded).or_else(|| emit(&wave)) {
                    return Some(expr);
                }
            }
        }
    }
    None
}
