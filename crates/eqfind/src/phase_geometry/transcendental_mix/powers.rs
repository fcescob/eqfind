use super::{Data, Expr, Mat, all_finite, axpy, dot, norm, prune, solve};
use eqfind_core::linalg::qr_complete;

const CHECKS: usize = 8;

#[derive(Clone, Copy)]
enum Leaf {
    Basic(usize),
    Root(usize),
    Ratio(usize, usize),
}

impl Leaf {
    fn value(self, h: &[f64]) -> f64 {
        match self {
            Self::Basic(i) => h[i],
            Self::Root(i) => h[i].sqrt(),
            Self::Ratio(i, j) => h[i] / h[j],
        }
    }

    fn expr(self, data: &Data<'_>) -> Expr {
        match self {
            Self::Basic(i) => data.term(i),
            Self::Root(i) => data.term(i).sqrt(),
            Self::Ratio(i, j) => data.term(i) / data.term(j),
        }
    }
}

struct Factor {
    a: Leaf,
    b: Leaf,
    sign: i64,
    along: f64,
    normal: [f64; CHECKS],
    length: f64,
}

impl Factor {
    fn value(&self, h: &[f64]) -> f64 {
        self.a.value(h) + self.sign as f64 * self.b.value(h)
    }

    fn expr(&self, data: &Data<'_>) -> Expr {
        self.a.expr(data) + self.sign * &self.b.expr(data)
    }

    fn key(&self) -> f64 {
        self.normal[0].abs() / self.length
    }
}

fn factors(data: &Data<'_>, q: &Mat, width: usize) -> Vec<Factor> {
    let h = &data.h;
    let d = data.x.cols();
    let mut leaves: Vec<_> = (0..h.cols()).map(Leaf::Basic).collect();
    for i in 1..=d {
        leaves.push(Leaf::Root(i));
        leaves.extend((1..=d).filter(|&j| i != j).map(|j| Leaf::Ratio(i, j)));
    }
    let v = Mat::from_fn(leaves.len(), q.cols(), |j, i| leaves[j].value(h.row(i)));
    let mut z = vec![0.; q.cols()];
    let mut out = Vec::with_capacity(leaves.len() * (leaves.len() - 1));
    for (j, &b) in leaves.iter().enumerate() {
        for (k, &a) in leaves[..j].iter().enumerate() {
            for sign in [-1, 1] {
                for (i, t) in z.iter_mut().enumerate() {
                    *t = (v[(k, i)] + sign as f64 * v[(j, i)]).abs().ln();
                }
                let normal = std::array::from_fn(|i| dot(q.row(width + 1 + i), &z));
                let length = norm(&normal);
                if length > 1e-10 && length.is_finite() {
                    out.push(Factor { a, b, sign, along: dot(q.row(width), &z), normal, length });
                }
            }
        }
    }
    out.sort_unstable_by(|a, b| a.key().total_cmp(&b.key()));
    out
}

fn decode(data: &Data<'_>, base: &Mat, log_y: &[f64], pair: [(&Factor, i32); 2]) -> Option<Expr> {
    let d = data.x.cols();
    let mut target = log_y.to_vec();
    let mut sign = data.y[0].signum();
    for (f, power) in pair {
        sign *= f.value(data.h.row(0)).signum().powi(power);
        for (z, row) in target.iter_mut().zip(data.h.row_iter()) {
            *z -= f.value(row).abs().ln() * power as f64;
        }
    }
    let mut b = solve(&mut base.clone(), &target)?;
    let mut powers = Vec::with_capacity(d);
    for i in 1..=d {
        let twice = 2. * b[i];
        if twice.abs() > 32. || (twice - twice.round()).abs() > 1e-5 {
            return None;
        }
        let p = twice.round() as i128;
        powers.push(p);
        for (j, z) in target.iter_mut().enumerate() {
            *z -= 0.5 * p as f64 * base[(j, i)];
        }
    }
    prune(&base.col_norms(), &mut b, 1e-8);
    let mut ids = vec![0];
    ids.extend((d + 1..b.len()).filter(|&j| b[j] != 0.));
    if ids.len() == 1 {
        return None;
    }
    let mut reduced = base.select_cols(&ids);
    let rates = solve(&mut reduced, &target)?;
    let gain = sign * rates[0].exp();
    if !gain.is_normal() {
        return None;
    }
    data.replay(|number| {
        let ordinary = Expr::product(powers.iter().enumerate().filter(|&(_, p)| *p != 0).map(|(i, &p)| data.term(i + 1).powr(p, 2)));
        let drift = Expr::sum(ids[1..].iter().zip(&rates[1..]).map(|(&j, &rate)| {
            let k = j - d - 1;
            number(rate) * data.term(1 + d + k % d) / data.term(1 + k / d)
        }));
        let factors = Expr::product(pair.map(|(f, power)| f.expr(data).powi(power.into())));
        number(gain) * ordinary * factors * drift.exp()
    })
}

pub(super) fn identify(data: &Data<'_>) -> Option<Expr> {
    let d = data.x.cols();
    let h = &data.h;
    if h.row_iter().any(|r| r[1..=d].iter().any(|&v| v <= 0.)) {
        return None;
    }
    let log_y: Vec<_> = data.target().iter().map(|t| t.abs().ln()).collect();
    if !all_finite(&log_y) {
        return None;
    }
    let width = 1 + d + d * d;
    let n = width + 1 + CHECKS;
    let entry = |i, j| match j {
        0 => 1.,
        j if j <= d => h[(i, d + j)],
        j => {
            let k = j - d - 1;
            h[(i, 1 + d + k % d)] / h[(i, 1 + k / d)]
        }
    };
    let sketch = Mat::from_fn(n, width + 1, |i, j| if j == width { log_y[i] } else { entry(i, j) });
    if !sketch.is_finite() {
        return None;
    }
    let q = qr_complete(&sketch).0.t();
    let mut shape = log_y[..n].to_vec();
    axpy(-dot(&shape, q.row(0)), q.row(0), &mut shape);
    let length = norm(&shape);
    for row in q.row_iter().skip(1).take(d) {
        axpy(-dot(row, &shape), row, &mut shape);
    }
    let along = dot(&log_y[..n], q.row(width));
    if norm(&shape) > 0.22 * length || along.abs() < 1e-9 * length {
        return None;
    }
    let bank = factors(data, &q, width);
    let mut base = None;
    for (j, f) in bank.iter().enumerate() {
        for g in &bank[j + 1..] {
            if g.key() - f.key() > 1e-6 {
                break;
            }
            let slope = dot(&f.normal, &g.normal) / f.length.powi(2);
            if slope.abs() * f.length < (1. - 1e-11) * g.length {
                continue;
            }
            let b = along / (g.along - slope * f.along);
            let a = -slope * b;
            if ![a, b].iter().all(|v| (0.5..4.5).contains(&v.abs()) && (v - v.round()).abs() < 1e-5) {
                continue;
            }
            let base = base.get_or_insert_with(|| Mat::from_fn(h.rows(), width, entry));
            if let Some(law) = decode(data, base, &log_y, [(f, a.round() as i32), (g, b.round() as i32)]) {
                return Some(law);
            }
        }
    }
    None
}
