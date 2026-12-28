use super::{Cell, Chart, Expr, N, Trace, all_finite, constant, dot, norm, peel};

#[derive(Clone, Copy)]
enum Carrier {
    Plain,
    IteratedLog,
    Sin,
    Cos,
    SinRoot,
    CosRoot,
    SinLog,
    CosLog,
}
use Carrier::*;

struct Line {
    power: i8,
    log: i8,
    carrier: Carrier,
    trace: Trace,
}

fn half(t: f64, j: i8) -> f64 {
    if j % 2 == 0 { t.powi(i32::from(j / 2)) } else { t.sqrt().powi(i32::from(j)) }
}

fn part(x: &Expr, j: i8) -> Expr {
    if j == 0 {
        Expr::one()
    } else if j % 2 == 0 {
        x.powi(i64::from(j / 2))
    } else {
        x.sqrt().powi(i64::from(j))
    }
}

impl Line {
    fn expr(&self, i: usize) -> Expr {
        let x = Expr::sym(i);
        let l = x.abs().log();
        let c = match self.carrier {
            Plain => Expr::one(),
            IteratedLog => l.abs().log(),
            Sin => x.sin(),
            Cos => x.cos(),
            SinRoot => x.sqrt().sin(),
            CosRoot => x.sqrt().cos(),
            SinLog => l.sin(),
            CosLog => l.cos(),
        };
        c * part(&x, self.power) * part(&l, self.log)
    }
}

fn lines(x: &Trace) -> Vec<Line> {
    let mut words = Vec::new();
    let l = x.map(|t| t.abs().ln());
    for carrier in [Plain, IteratedLog, Sin, Cos, SinRoot, CosRoot, SinLog, CosLog] {
        let v = std::array::from_fn::<_, N, _>(|i| match carrier {
            Plain => 1.,
            IteratedLog => l[i].abs().ln(),
            Sin => x[i].sin(),
            Cos => x[i].cos(),
            SinRoot => x[i].sqrt().sin(),
            CosRoot => x[i].sqrt().cos(),
            SinLog => l[i].sin(),
            CosLog => l[i].cos(),
        });
        let degree: i8 = match carrier {
            Plain => 6,
            IteratedLog => 4,
            _ => 2,
        };
        for p in -degree..=degree {
            for k in -degree..=degree {
                if p.abs() + k.abs() > degree
                    || matches!(carrier, Plain) && p == 0 && k == 0
                    || !matches!(carrier, Plain | IteratedLog) && (p * k != 0 || k % 2 != 0)
                {
                    continue;
                }
                let trace = std::array::from_fn(|r| v[r] * half(x[r], p) * half(l[r], k));
                let peak = super::max_abs(&trace);
                if (1e-40..1e40).contains(&peak) && all_finite(&trace) {
                    words.push(Line { power: p, log: k, carrier, trace });
                }
            }
        }
    }
    words
}

fn solve_support(cell: &Cell, axis: usize, bank: &[Line], selected: &[usize]) -> Option<Expr> {
    let mut cols = Vec::with_capacity(selected.len() + 1);
    cols.push([1.; N]);
    cols.extend(selected.iter().map(|&j| bank[j].trace));
    let terms = peel::recover(&cols, &cell.target)?;
    if terms.len() < 2 {
        return None;
    }
    let term = |j: usize| if j == 0 { Expr::one() } else { bank[selected[j - 1]].expr(axis) };
    let gain = terms.iter().map(|t| t.1.abs()).fold(0., f64::max);
    let multiples: Vec<_> = terms.iter().map(|t| (t.1 * 4. / gain).round()).collect();
    if terms.iter().zip(&multiples).all(|(t, &m)| m != 0. && (t.1 * 4. / gain - m).abs() < 2e-6) {
        let v: Trace = std::array::from_fn(|i| terms.iter().zip(&multiples).map(|(t, m)| m * cols[t.0][i]).sum());
        let coeff = dot(&v, &cell.target) / dot(&v, &v);
        if coeff.is_finite()
            && let Some(law) = cell.replay(Expr::sum(terms.iter().zip(&multiples).map(|(t, m)| constant(coeff * m) * term(t.0))))
        {
            return Some(law);
        }
    }
    if terms.iter().filter(|t| t.2).count() > 2 {
        return None;
    }
    cell.replay(Expr::sum(terms.into_iter().map(|(j, c, _)| constant(c) * term(j))))
}

const K: usize = 10;
type Probe = [f64; K];

fn secants(v: &Trace) -> Probe {
    std::array::from_fn(|i| v[(i + 1) * (N - 1) / K] - v[0])
}

fn pairs(cell: &Cell, axis: usize, bank: &[Line]) -> Option<Expr> {
    let y = secants(&cell.target);
    let eps = 3e-13 * super::max_abs(&cell.target);
    let rows: Vec<_> = bank.iter().map(|w| secants(&w.trace)).collect();
    let mut attempts = 0;
    for (i, u) in rows.iter().enumerate() {
        let a = (0..K).max_by(|&i, &j| u[i].abs().total_cmp(&u[j].abs()))?;
        if u[a] == 0. {
            continue;
        }
        let d = u.map(|v| v / u[a]);
        let r: Probe = std::array::from_fn(|k| y[k] - d[k] * y[a]);
        let b = (0..K).max_by(|&i, &j| r[i].abs().total_cmp(&r[j].abs()))?;
        if r[b].abs() < eps {
            if let Some(law) = solve_support(cell, axis, bank, &[i]) {
                return Some(law);
            }
            continue;
        }
        for (j, v) in rows[..i].iter().enumerate() {
            let denom = v[b] - d[b] * v[a];
            if denom == 0. {
                continue;
            }
            let q = r[b] / denom;
            if !(0..K).all(|k| (r[k] - q * (v[k] - d[k] * v[a])).abs() <= eps) {
                continue;
            }
            if let Some(law) = solve_support(cell, axis, bank, &[i, j]) {
                return Some(law);
            }
            attempts += 1;
            if attempts >= 16 {
                return None;
            }
        }
    }
    None
}

fn modules(cell: &Cell, axis: usize, bank: &[Line]) -> Option<Expr> {
    for sign in [1, -1] {
        let mut active = Vec::new();
        for (i, w) in bank.iter().enumerate() {
            let (j, k) = (w.power, w.log * sign);
            if matches!(w.carrier, Plain) && (k == 2 && j.abs() <= 2 || k == 4 && j == 0) {
                active.push(i);
            }
        }
        if let Some(law) = solve_support(cell, axis, bank, &active) {
            return Some(law);
        }
        for link in [false, true] {
            let mut selected = Vec::new();
            for (i, w) in bank.iter().enumerate() {
                let (p, q) = (w.power, w.log);
                let keep = match w.carrier {
                    Plain if link => q == 2 * sign && p.abs() <= 2 || q == 4 * sign && p.abs() == 1,
                    SinLog | CosLog => link && p == 0 && q == 0,
                    Plain => p == -2 && q == 2 * sign || p == -3 && q.abs() == 1,
                    Sin | Cos => !link && ((p, q) == (-2, 0) || (p, q) == (0, -2)),
                    _ => false,
                };
                if keep {
                    selected.push(i);
                }
            }
            if let Some(law) = solve_support(cell, axis, bank, &selected) {
                return Some(law);
            }
        }
    }
    None
}

fn remove(cell: &Cell, axis: usize, bank: &[Line], r: Trace, path: &mut Vec<usize>, depth: usize) -> Option<Expr> {
    let size = dot(&r, &r);
    let mut next = [(0.25 * size, 0, 0.); 4];
    for (j, w) in bank.iter().enumerate() {
        if path.contains(&j) {
            continue;
        }
        let n = dot(&w.trace, &w.trace);
        if n > 64. * size || n < 1e-3 * size {
            continue;
        }
        let z = dot(&w.trace, &r);
        let g = (z / n * 4.).round().clamp(-16., 16.) * 0.25;
        let cost = size - g * (2. * z - g * n);
        if cost < next[3].0 {
            let i = next.partition_point(|p| p.0 < cost);
            next[i..].rotate_right(1);
            next[i] = (cost, j, g);
        }
    }
    for (_, j, g) in next {
        if g == 0. {
            break;
        }
        let u = std::array::from_fn(|i| r[i] - g * bank[j].trace[i]);
        path.push(j);
        if norm(&u) < 2e-13 * norm(&cell.target)
            && let Some(law) = solve_support(cell, axis, bank, path)
        {
            return Some(law);
        }
        if depth > 1
            && let Some(law) = remove(cell, axis, bank, u, path, depth - 1)
        {
            return Some(law);
        }
        path.pop();
    }
    None
}

pub(super) fn recover(cell: &Cell) -> Option<Expr> {
    for j in 0..cell.x.cols() {
        let x = cell.axis(j);
        if x.contains(&0.) {
            continue;
        }
        let mut order = std::array::from_fn::<_, N, _>(|i| i);
        order.sort_unstable_by(|&i, &j| x[i].total_cmp(&x[j]));
        let turns = order
            .windows(3)
            .filter(|p| {
                let [a, b, c] = [cell.target[p[0]], cell.target[p[1]], cell.target[p[2]]];
                (b - a) * (c - b) < 0.
            })
            .count();
        if turns > N / 4 && (matches!(cell.chart, Chart::Reciprocal) || super::max_abs(cell.y) < 10. * super::median(&cell.target.map(f64::abs))) {
            continue;
        }
        let bank = lines(&x);
        if let Some(law) =
            pairs(cell, j, &bank).or_else(|| modules(cell, j, &bank)).or_else(|| remove(cell, j, &bank, cell.target, &mut Vec::with_capacity(4), 4))
        {
            return Some(law);
        }
    }
    None
}
