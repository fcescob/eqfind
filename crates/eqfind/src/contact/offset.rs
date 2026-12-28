use super::*;
use crate::phase_geometry::fit;

#[derive(Clone, Copy)]
struct Sum {
    first: Atom,
    second: Option<(Atom, f64)>,
}

impl Sum {
    fn at(self, x: &[f64]) -> f64 {
        self.first.at(x) + self.second.map_or(0., |(a, s)| s * a.at(x))
    }

    fn append(self, base: Expr, c: f64) -> Expr {
        if c == 0. {
            return base;
        }
        let t = add(base, scale(c, self.first.expr()));
        if let Some((a, s)) = self.second { add(t, scale(s * c, a.expr())) } else { t }
    }
}

struct Offset {
    carrier: Atom,
    weight: Atom,
    term: Kernel,
    shift: Option<Sum>,
}

impl Offset {
    fn row(&self, x: &[f64]) -> [f64; 3] {
        let a = self.term.arg.at(x);
        let b = self.term.op.map_or(a, |f| f.apply(a));
        [self.weight.at(x) * b, self.shift.map_or(0., |q| q.at(x)), self.carrier.at(x)]
    }

    fn replay(&self, x: &Mat, w: &Wave, f: Fun, sign: f64, params: [f64; 3]) -> Option<Expr> {
        let [a, b, c] = params;
        let mut rows = Vec::new();
        for (i, row) in x.row_iter().enumerate() {
            let [u, v, s] = self.row(row);
            let t = s * (a * u + b * v + c);
            if t.abs() < 1e4 {
                if (f.apply(t) - sign * w.z[i]).abs() > 2e-6 {
                    return None;
                }
                rows.push((i, u, v, s));
            }
        }
        if rows.len() < 12 {
            return None;
        }
        let objective = |i: usize, [a, b, c]: [f64; 3]| {
            let (j, u, v, s) = rows[i];
            let t = s * (a * u + b * v + c);
            let (sin, cos) = t.sin_cos();
            let (value, derivative) = if f == Fun::Cos { (cos, -sin) } else { (sin, cos) };
            let d = derivative * s;
            (sign * w.z[j] - value, [d * u, d * v, d])
        };
        let [a, b, c] = if self.shift.is_some() {
            fit(rows.len(), 5, params, objective)?
        } else {
            let [a, c] = fit(rows.len(), 5, [a, c], |i, [a, c]| {
                let (t, [u, _, v]) = objective(i, [a, 0., c]);
                (t, [u, v])
            })?;
            [a, 0., c]
        }
        .map(coefficient);
        let mut winner = None;
        let mut best = x.rows() / 100 + 1;
        for gain in nearby(a) {
            let p = weighted(gain, self.weight, self.term.expr());
            let mut phase = if let Some(q) = self.shift { q.append(p, b) } else { p };
            if c != 0. {
                phase = add(phase, Expr::float(c));
            }
            if self.carrier != Atom::Unit {
                phase = mul(self.carrier.expr(), phase);
            }
            let mut errors = 0;
            for (row, &z) in x.row_iter().zip(&w.z) {
                let a = phase.eval_at(row);
                if !a.is_finite() || (f.apply(a) - sign * z).abs() > 2e-11 {
                    errors += 1;
                }
                if errors >= best {
                    break;
                }
            }
            if errors < best {
                best = errors;
                winner = Some(w.render(phase, f, sign));
                if best == 0 {
                    break;
                }
            }
        }
        winner
    }
}

fn difference([a, b, c, d]: [f64; 4]) -> [f64; 3] {
    [b - a, c - a, d - a]
}

struct Candidate {
    delta: [f64; 3],
    origin: f64,
}

// Four principal contacts remove both an intercept and two unknown gains.
// After differencing and projection along the observed lift, the columns
// of any feasible pair have the same direction in a two-dimensional plane.
fn join(x: &Mat, w: &Wave, s: Atom, index: [usize; 4], words: &[Atom], shifts: &[Sum]) -> Option<Expr> {
    let rows = index.map(|i| x.row(i));
    let factors: Vec<_> = words.iter().map(|&m| (m, rows.map(|r| m.at(r)))).collect();
    let mut bank = Vec::with_capacity(words.len() * words.len() * 4);
    let mut kernels = Vec::new();
    for &(arg, values) in &factors[1..] {
        for op in [None, Some(Fun::Exp), Some(Fun::Sin), Some(Fun::Cos), Some(Fun::Log)] {
            let u = values.map(|v| op.map_or(v, |f| f.apply(v)));
            if u.iter().any(|a| !a.is_finite() || a.abs() > 1e5) {
                continue;
            }
            kernels.push(Kernel { arg, op });
            for &(_, m) in &factors {
                let values = std::array::from_fn(|i| u[i] * m[i]);
                bank.push(Candidate { delta: difference(values), origin: values[0] });
            }
        }
    }
    let sums: Vec<_> = shifts
        .iter()
        .map(|q| {
            let v = rows.map(|r| q.at(r));
            Candidate { delta: difference(v), origin: v[0] }
        })
        .collect();
    let mut next = vec![0u16; sums.len()];
    let scales = rows.map(|r| s.at(r));
    let z = index.map(|i| w.z[i]);
    for (f, sign) in [(Fun::Sin, 1.), (Fun::Cos, 1.), (Fun::Cos, -1.)] {
        let arc = z.map(|v| if f == Fun::Sin { v.asin() } else { (sign * v).acos() });
        let count = if f == Fun::Sin { 1 } else { 8 };
        for mask in 0..count {
            let lift = std::array::from_fn(|j| if mask & (1 << j) == 0 { arc[j] / scales[j] } else { -arc[j] / scales[j] });
            let y = difference(lift);
            let p = (0..3).max_by(|&a, &b| y[a].abs().total_cmp(&y[b].abs()))?;
            let (q, r) = ((p + 1) % 3, (p + 2) % 3);
            let direction = |t: [f64; 3]| {
                let a = y[p] * t[q] - y[q] * t[p];
                let b = y[p] * t[r] - y[r] * t[p];
                a / (a.abs() + b.abs()).copysign(b)
            };
            const SIZE: usize = 16384;
            let key = |t: f64| ((t + 1.) * (SIZE as f64 / 2.)) as usize & (SIZE - 1);
            let mut head = [u16::MAX; SIZE];
            for (j, v) in sums.iter().enumerate() {
                let k = key(direction(v.delta));
                next[j] = head[k];
                head[k] = j as u16;
            }
            for (index, t) in bank.iter().enumerate() {
                let model = |shift| Offset { carrier: s, weight: words[index % words.len()], term: kernels[index / words.len()], shift };
                let u = t.delta;
                let gain = y[p] / u[p];
                if (gain * u[q] - y[q]).abs() < 1e-8 && (gain * u[r] - y[r]).abs() < 1e-8 {
                    let c = lift[0] - gain * t.origin;
                    if let Some(law) = model(None).replay(x, w, f, sign, [gain, 0., c]) {
                        return Some(law);
                    }
                }
                let k = key(direction(u));
                let mut hit = head[k];
                while hit != u16::MAX {
                    let j = hit as usize;
                    let v = sums[j].delta;
                    let d = u[p] * v[q] - u[q] * v[p];
                    let a = (y[p] * v[q] - y[q] * v[p]) / d;
                    let b = (u[p] * y[q] - u[q] * y[p]) / d;
                    if (a * u[r] + b * v[r] - y[r]).abs() < 1e-8 && a.abs() < 1e5 && b.abs() < 1e5 {
                        let c = lift[0] - a * t.origin - b * sums[j].origin;
                        if let Some(law) = model(Some(shifts[j])).replay(x, w, f, sign, [a, b, c]) {
                            return Some(law);
                        }
                    }
                    hit = next[j];
                }
            }
        }
    }
    None
}

pub(super) fn propose(w: &Wave, x: &Mat, cols: &Columns) -> Option<Expr> {
    if w.squared {
        return None;
    }
    let contacts = w.z.iter().filter(|v| v.abs() > 0.98).count();
    if contacts * 40 < w.z.len() || w.z.iter().filter(|v| v.abs() > 1. - 1e-10).count() > w.z.len() / 4 {
        return None;
    }
    let atoms = Atom::primitives(cols);
    let mut shifts = Vec::new();
    for (i, &first) in atoms.iter().enumerate() {
        shifts.push(Sum { first, second: None });
        for &a in &atoms[..i] {
            for sign in [1., -1.] {
                shifts.push(Sum { first, second: Some((a, sign)) });
            }
        }
    }
    let words = Atom::dictionary(x.cols());
    let mut order = Vec::with_capacity(w.z.len());
    for s in (0..x.cols()).map(Atom::Axis).chain(std::iter::once(Atom::Unit)) {
        order.clear();
        for (i, row) in x.row_iter().enumerate() {
            let t = s.at(row).abs();
            if t > 1e-5 && w.z[i].abs() < 1. - 1e-6 {
                order.push((t, i));
            }
        }
        // A small carrier often puts the phase on its principal sheet.
        // With a steep inner response, also require a small observed arc.
        for conditioned in [false, true] {
            if conditioned {
                for (t, i) in &mut order {
                    let a = w.z[*i].abs().asin();
                    *t *= 0.01 + a.min(std::f64::consts::FRAC_PI_2 - a);
                }
            }
            order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            for block in order.as_chunks::<4>().0.iter().take(2) {
                if let Some(law) = join(x, w, s, block.map(|(_, i)| i), &words, &shifts) {
                    return Some(law);
                }
            }
        }
    }
    None
}
