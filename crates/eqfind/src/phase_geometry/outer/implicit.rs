use super::{Expr, Mat, Word, analytic::Op, axpy, dot, norm, qr, solve};
use eqfind_core::{
    Columns, Num,
    check::{fvu, predict},
    expr::limit_denominator,
};

fn short(v: f64) -> Expr {
    if let Some(q) = limit_denominator(v, 4096)
        && (q.to_f64() - v).abs() < 2e-12 * v.abs()
    {
        Expr::num(Num::Rat(q))
    } else {
        Expr::float(v)
    }
}

struct System<'a> {
    x: &'a Mat,
    y: &'a [f64],
    sign: i64,
    rows: Vec<usize>,
    words: Vec<Word>,
    design: Mat,
    scales: Vec<f64>,
}

impl System<'_> {
    fn fit(&self, axis: usize, op: Op, word: usize) -> Option<Expr> {
        let n = self.rows.len();
        let m = self.words.len();
        let target: Vec<_> = self.rows.iter().enumerate().map(|(i, &r)| self.design[(i, word)] * op.value(self.x[(r, axis)])).collect();
        let length = norm(&target);
        let p = super::super::lstsq_gelsy(&self.design, &target, Some(1e-12)).ok()?;
        let active: Vec<_> = (0..m * 2).filter(|&j| p.x[j].abs() * self.scales[j] > 1e-10 * length).collect();
        if active.is_empty() || active.len() > 16 || active.iter().all(|&j| j < m) {
            return None;
        }
        let mut h = Mat::from_fn(n, active.len(), |i, k| self.design[(i, active[k])]);
        let beta = solve(&mut h, &target)?;
        let cols = Columns::new(self.x);
        for num in [short as fn(f64) -> Expr, Expr::float] {
            let mut top = self.words[word].expr() * op.apply(Expr::sym(axis));
            let mut den = Expr::zero();
            for (&j, &a) in active.iter().zip(&beta) {
                let term = num(a) * self.words[j % m].expr();
                if j < m {
                    top = top - term;
                } else {
                    den = den + term;
                }
            }
            let law = self.sign * &((top / den).exp());
            let Some(z) = predict(&law, &cols) else { continue };
            if z.iter().zip(self.y).all(|(&v, &t)| v == t || (t != 0. && (v - t).abs() <= 1e-10 * t.abs() + 2. * f64::from_bits(1)))
                && fvu(&z, self.y).is_some_and(|v| v <= 1e-22)
            {
                return Some(law);
            }
        }
        None
    }
}

pub(super) fn exponential(x: &Mat, y: &[f64]) -> Option<Expr> {
    let sign = if y.iter().all(|&v| v >= 0.) {
        1
    } else if y.iter().all(|&v| v <= 0.) {
        -1
    } else {
        return None;
    };
    let rows: Vec<_> = (0..y.len()).filter(|&i| y[i].is_normal()).collect();
    let words: Vec<_> = Word::weights(x.cols()).into_iter().filter(|w| w.under.is_none()).collect();
    let m = words.len();
    if rows.len() < 2 * m + 24 {
        return None;
    }
    let n = rows.len();
    let logs: Vec<_> = rows.iter().map(|&i| y[i].abs().ln()).collect();
    let mut design = Mat::zeros(n, 2 * m);
    for (i, &r) in rows.iter().enumerate() {
        let w = logs[i].hypot(1.).recip();
        for (j, &word) in words.iter().enumerate() {
            let p = w * word.value(x.row(r));
            design[(i, j)] = p;
            design[(i, j + m)] = p * logs[i];
        }
    }
    let scales = design.col_norms();
    let sketch = n.min((2 * m + 32).max(96));
    let q = qr(&Mat::from_fn(sketch, 2 * m, |i, j| design[(i, j)])).0.t();
    let system = System { x, y, sign, rows, words, design, scales };
    let mut v = vec![0.; sketch];
    let mut g = vec![0.; sketch];
    for j in 0..x.cols() {
        for op in [Op::Sin, Op::Cos, Op::Tan, Op::Atan, Op::Log] {
            for (p, &i) in g.iter_mut().zip(&system.rows) {
                *p = op.value(x[(i, j)]);
            }
            for k in 0..m {
                for (i, t) in v.iter_mut().enumerate() {
                    *t = g[i] * system.design[(i, k)];
                }
                let energy = dot(&v, &v);
                if !energy.is_normal() {
                    continue;
                }
                for r in q.row_iter() {
                    axpy(-dot(&v, r), r, &mut v);
                }
                if dot(&v, &v) < 1e-18 * energy
                    && let Some(law) = system.fit(j, op, k)
                {
                    return Some(law);
                }
            }
        }
    }
    None
}
