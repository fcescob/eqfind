use super::super::{Columns, fvu, predict, wrap};
use super::{Data, Expr, PI, fit, max_abs};
use eqfind_core::{Fun, Node};

const N: usize = 10;

type Params = [f64; 4];

struct Section<'a> {
    data: &'a Data<'a>,
    order: &'a [usize],
    linear: usize,
    zero: usize,
    modulator: usize,
}

fn mul(a: Expr, b: Expr) -> Expr {
    Expr::raw(Node::Mul(Box::new([a, b])))
}
fn add(a: Expr, b: Expr) -> Expr {
    Expr::raw(Node::Add(Box::new([a, b])))
}

impl Section<'_> {
    fn nominate(&self) -> Option<(f64, f64)> {
        let x = self.data.x;
        let rows: [_; N] = std::array::from_fn(|i| {
            let j = self.order[i];
            (x[(j, self.linear)], x[(j, self.modulator)], (self.data.y[j] / self.data.size).atan())
        });
        let radius = rows.iter().map(|t| t.1.abs()).fold(0., f64::max);
        if !radius.is_normal() {
            return None;
        }
        let step = 20. * PI / (8192. * radius);
        let rotations = rows.map(|(_, v, _)| (step * v).sin_cos());
        let mut state = [(0., 1.); N];
        let mut basis = [0.; N];
        let mut best = 0.024 * N as f64;
        let mut result = None;
        for index in 1..=8192 {
            let mut j = 0;
            for i in 0..N {
                let (s, c) = rotations[i];
                let (a, b) = state[i];
                state[i] = (a * c + b * s, b * c - a * s);
                basis[i] = rows[i].0 * state[i].0;
                if basis[i].abs() > basis[j].abs() {
                    j = i;
                }
            }
            if !basis[j].is_normal() {
                continue;
            }
            'turn: for turn in -16..=16 {
                let a = (rows[j].2 + PI * turn as f64) / basis[j];
                let mut loss = 0.;
                for i in 0..N {
                    loss += wrap(basis[i] * a - rows[i].2).powi(2);
                    if loss >= best {
                        continue 'turn;
                    }
                }
                best = loss;
                result = Some((a, step * index as f64));
            }
        }
        result
    }

    fn rates(&self, a: f64, k: f64, degree: i32) -> Option<Params> {
        let x = self.data.x;
        let eval = |l: usize, [p, q, r, g]: Params| {
            let i = self.order[l];
            let row = x.row(i);
            let u = row[self.linear];
            let v = row[self.zero].powf(f64::from(degree));
            let w = row[self.modulator];
            let (s, c) = (w * r).sin_cos();
            let y = self.data.y[i];
            let angle = (p * u + q * v) * s;
            let residual = wrap((y / g).atan() - angle);
            let weight = 1. / (1. + ((p * u).abs() + (q * v).abs()) * (1. + (w * r).abs()));
            (weight * residual, [u * s, v * s, (p * u + q * v) * w * c, y / (g * g + y * y)].map(|t| t * weight))
        };
        let mut params = [a, 0., k, self.data.size];
        for n in [N, 2 * N, 4 * N, x.rows()] {
            params = fit(n, 9, params, eval)?;
            if n == N && (0..n).any(|l| eval(l, params).0.abs() > 1e-8) {
                return None;
            }
        }
        Some(params)
    }

    fn decode(&self, [a, b, k, g]: Params, p: i32) -> Option<Expr> {
        let x = self.data.x;
        let y = self.data.y;
        let cols = Columns::new(x);
        let v = Expr::raw(Node::Pow(Expr::sym(self.zero), Expr::float(f64::from(p))));
        let u = Expr::sym(self.linear);
        let w = Expr::sym(self.modulator);
        let n = Expr::float;
        let mut best = f64::INFINITY;
        let mut law = None;
        let nearby = |v: f64| [v, v.next_up(), v.next_down()];
        for r in nearby(k) {
            for q in nearby(b) {
                let s = mul(n(r), w.clone()).sin();
                let first = mul(n(a), u.clone());
                let second = mul(n(q), v.clone());
                let angles = [
                    mul(add(first.clone(), second), s.clone()),
                    add(mul(first, s.clone()), mul(mul(n(q), s.clone()), v.clone())),
                    add(mul(n(a), mul(u.clone(), s.clone())), mul(mul(n(q), s), v.clone())),
                ];
                for phase in angles {
                    let expr = mul(n(g), Expr::raw(Node::Fun(Fun::Tan, phase)));
                    let Some(z) = predict(&expr, &cols) else { continue };
                    let Some(error) = fvu(&z, y) else { continue };
                    if error >= best || error > 1e-16 {
                        continue;
                    }
                    let floor = self.data.size.min(1.);
                    if z.iter().zip(y).any(|(p, y)| (p - y).abs() > 1e-7 * (y.abs() + floor)) {
                        continue;
                    }
                    if error < 1e-24 && z.iter().zip(y).all(|(p, y)| (p - y).abs() < 1e-10 * y.abs() + 1e-12 * floor) {
                        return Some(expr);
                    }
                    best = error;
                    law = Some(expr);
                }
            }
        }
        law
    }
}

pub(super) fn recover(data: &Data<'_>) -> Option<Expr> {
    let (n, d) = data.x.shape();
    if !(3..=5).contains(&d) || max_abs(data.y) < 10. * data.size {
        return None;
    }
    let mut harmonics = [0.; 4];
    for &y in data.y {
        let v = y / data.size;
        let a = 2. / (1. + v * v);
        let (c, s) = (a - 1., a * v);
        harmonics[0] += c;
        harmonics[1] += s;
        harmonics[2] += c * c - s * s;
        harmonics[3] += 2. * c * s;
    }
    if harmonics.iter().map(|v| v * v).sum::<f64>() > 14. * n as f64 {
        return None;
    }
    let z: Vec<_> = data.y.iter().map(|t| (t.abs() / data.size).max(1e-14).ln()).collect();
    let center = z.iter().sum::<f64>() / n as f64;
    let energy = z.iter().map(|t| (t - center).powi(2)).sum::<f64>();
    for j in 0..d {
        let (mut sum, mut square, mut cross) = (0., 0., 0.);
        for (u, &t) in data.x.col_iter(j).zip(&z) {
            let v = u.abs().max(1e-14).ln();
            sum += v;
            square += v * v;
            cross += v * (t - center);
        }
        if cross * cross > 0.16 * energy * (square - sum * sum / n as f64) {
            return None;
        }
    }
    let mut order: Vec<_> = (0..n).collect();
    for zero in 0..d {
        let mag = |i: usize| data.x[(i, zero)].abs();
        order.sort_unstable_by(|&i, &j| mag(i).total_cmp(&mag(j)));
        if mag(order[N - 1]) > 0.23 * mag(order[n / 2]) {
            continue;
        }
        for linear in 0..d {
            for modulator in 0..d {
                if linear == zero || modulator == zero || linear == modulator {
                    continue;
                }
                let section = Section { data, order: &order, linear, zero, modulator };
                let Some((a, k)) = section.nominate() else { continue };
                for degree in 2..=7 {
                    if let Some(params) = section.rates(a, k, degree)
                        && let Some(law) = section.decode(params, degree)
                    {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}
