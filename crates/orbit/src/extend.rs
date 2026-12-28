use std::cell::RefCell;
use std::rc::Rc;

use eqfind_core::iter::combinations;
use eqfind_core::linalg::{max_abs, mean, pairwise_sum, svd};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_optimize::{LeastsqOptions, leastsq};
use eqfind_repair::numeric::{cos, dot, norm, sin};

use crate::Failure;
use crate::student::Reader;
use crate::support::{Value, argsort, round_scale};
use crate::tape::{Edit, Edits, Tape};
use crate::wave::carriers;

enum Name {
    Plain(Expr),
    Product(Expr, Expr),
}

struct Bank {
    names: Vec<Name>,
    scales: Vec<f64>,
    rows: Mat,
    columns: Mat,
    squares: Mat,
}

#[derive(Default)]
struct Donors {
    values: Vec<Vec<f64>>,
    names: Vec<Name>,
}

impl Donors {
    fn add(&mut self, v: Vec<f64>, t: Name) {
        if max_abs(&v) < 1e60 {
            self.values.push(v);
            self.names.push(t);
        }
    }
}

fn bank(x: &Mat, symbols: &[Expr], tape: &Tape) -> Bank {
    let n = x.rows();
    let mut donors = Donors::default();
    carriers(x, symbols, &mut |t, v| donors.add(v, Name::Plain(t)));
    let inputs = x.columns();
    for (t, v) in symbols.iter().zip(&inputs) {
        donors.add(v.iter().map(|v| v.abs().ln()).collect(), Name::Plain(t.abs().log()));
        donors.add(v.iter().map(|v| v.exp()).collect(), Name::Plain(t.exp()));
        donors.add(v.iter().map(|v| (-v).exp()).collect(), Name::Plain((-t).exp()));
        donors.add(v.iter().map(|v| v.abs().sqrt()).collect(), Name::Plain(t.abs().sqrt()));
    }
    for node in 0..tape.len() {
        let t = tape.expr(node);
        if tape.is_operation(node)
            && !t.has_float()
            && t.count_ops() <= 6
            && let Value::Column(v) = tape.value(node)
        {
            donors.add(v.clone(), Name::Plain(t.clone()));
        }
    }
    let width = donors.names.len();
    for pair in combinations(symbols.len(), 2) {
        let (a, b) = (&symbols[pair[0]], &symbols[pair[1]]);
        let (u, v) = (&inputs[pair[0]], &inputs[pair[1]]);
        let combined: [(Expr, Vec<f64>); 3] = [
            (a * b, u.iter().zip(v).map(|(u, v)| u * v).collect()),
            (a + b, u.iter().zip(v).map(|(u, v)| u + v).collect()),
            (a - b, u.iter().zip(v).map(|(u, v)| u - v).collect()),
        ];
        for (g, h) in combined {
            donors.add(h.iter().map(|&h| sin(h)).collect(), Name::Plain(g.sin()));
            donors.add(h.iter().map(|&h| cos(h)).collect(), Name::Plain(g.cos()));
            donors.add(h.iter().map(|h| 1. / h).collect(), Name::Plain(Expr::one() / &g));
        }
    }
    for i in 1..width {
        for (t, v) in symbols.iter().zip(&inputs) {
            let product: Vec<f64> = donors.values[i].iter().zip(v).map(|(a, b)| a * b).collect();
            let Name::Plain(first) = &donors.names[i] else { unreachable!("the first group holds plain donors") };
            let name = Name::Product(first.clone(), t.clone());
            donors.add(product, name);
        }
    }
    let Donors { values, names } = donors;
    let mut squared = vec![0.; n];
    let scales: Vec<f64> = values
        .iter()
        .map(|v| {
            squared.iter_mut().zip(v).for_each(|(s, v)| *s = v * v);
            pairwise_sum(&squared).sqrt()
        })
        .collect();
    let mut rows = Mat::zeros(values.len(), n);
    for ((row, v), scale) in rows.as_mut_slice().chunks_exact_mut(n).zip(&values).zip(&scales) {
        let scale = scale.max(1e-100);
        row.iter_mut().zip(v).for_each(|(o, v)| *o = v / scale);
    }
    let columns = rows.t();
    let squares = columns.map(|v| v * v);
    Bank { names, scales, rows, columns, squares }
}

fn fit(tape: &mut Tape, y: &[f64], scale: f64, p: &[f64], edits: &Edits, steps: usize) -> (f64, Vec<f64>) {
    // The residual and Jacobian callbacks often visit the same point. Only
    // reuse the forward pass within this fit, where the edits are fixed.
    fn evaluate<'a>(tape: &'a mut Tape, edits: &Edits, z: &[f64], last: &mut Vec<f64>) -> &'a Value {
        if !last.is_empty() && last.iter().map(|x| x.to_bits()).eq(z.iter().map(|x| x.to_bits())) {
            return tape.value(tape.len() - 1);
        }
        last.clear();
        last.extend_from_slice(z);
        tape.forward(z, edits)
    }

    let state = RefCell::new((tape, f64::INFINITY, p.to_vec(), Vec::with_capacity(p.len())));
    let residual = |z: &[f64]| -> Vec<f64> {
        let (tape, best, at, last) = &mut *state.borrow_mut();
        let r: Vec<f64> = match evaluate(tape, edits, z, last) {
            Value::Column(pred) => pred.iter().zip(y).map(|(p, y)| (p - y) / scale).collect(),
            Value::Scalar(pred) => y.iter().map(|y| (pred - y) / scale).collect(),
        };
        let loss = dot(&r, &r);
        if loss < *best {
            *best = loss;
            at.clear();
            at.extend_from_slice(z);
        }
        if loss.is_finite() { r } else { vec![1e20; y.len()] }
    };
    let jacobian = |z: &[f64]| -> Mat {
        let (tape, _, _, last) = &mut *state.borrow_mut();
        evaluate(tape, edits, z, last);
        let (mut jac, _) = tape.backward(z.len(), edits);
        jac.as_mut_slice().iter_mut().for_each(|v| *v /= scale);
        jac
    };
    residual(p);
    let first = state.borrow().1;
    if !p.is_empty() && first < f64::INFINITY && first > 1e-24 {
        let options = LeastsqOptions { col_deriv: true, ftol: 1e-11, maxfev: steps, ..LeastsqOptions::default() };
        let _ = leastsq(residual, p, Some(jacobian), &options);
    }
    let (_, best, at, _) = state.into_inner();
    (best, at)
}

struct Cuts {
    nodes: Vec<usize>,
    gradients: Vec<Vec<f64>>,
    sizes: Vec<f64>,
    unit: Mat,
    miss: Vec<f64>,
    norms: Vec<f64>,
    u: Mat,
    singular: Vec<f64>,
    q: Mat,
    rank: usize,
    corr: Mat,
    den: Mat,
    score: Mat,
    floor: f64,
    order: Vec<usize>,
    next: usize,
    previous: Vec<Vec<f64>>,
    count: usize,
}

fn project_out(q: &Mat, rank: usize, v: &mut [f64]) {
    let along: Vec<f64> = (0..rank).map(|i| dot(q.row(i), v)).collect();
    let mut inside = vec![0.; v.len()];
    for (i, a) in along.iter().enumerate() {
        inside.iter_mut().zip(q.row(i)).for_each(|(o, q)| *o += a * q);
    }
    v.iter_mut().zip(&inside).for_each(|(v, o)| *v -= o);
}

impl Cuts {
    fn new(tape: &mut Tape, y: &[f64], scale: f64, p: &[f64], edits: &Edits, bank: &Bank, count: usize) -> Result<Option<Cuts>, Failure> {
        let n = y.len();
        let miss: Vec<f64> = match tape.forward(p, edits) {
            Value::Column(pred) => y.iter().zip(pred).map(|(y, p)| y - p).collect(),
            Value::Scalar(pred) => y.iter().map(|y| y - pred).collect(),
        };
        let (jac, sensitivities) = tape.backward(p.len(), edits);
        if !jac.is_finite() {
            return Ok(None);
        }
        let mut seen: Vec<[u64; 18]> = Vec::new();
        let (mut nodes, mut gradients, mut sizes, mut unit) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in (0..sensitivities.len()).rev() {
            if !tape.expr(i).has_symbols() {
                continue;
            }
            let g = &sensitivities[i];
            let size = g.max_abs();
            if !(1e-70 < size && size < 1e70) {
                continue;
            }
            let start = unit.len();
            unit.extend((0..n).map(|r| g.get(r) / size));
            let mut key = [0; 18];
            key.iter_mut().zip(&unit[start..]).for_each(|(k, a)| *k = round_scale(*a, 1e8).to_bits());
            if seen.contains(&key) {
                unit.truncate(start);
                continue;
            }
            seen.push(key);
            nodes.push(i);
            gradients.push((0..n).map(|r| g.get(r)).collect());
            sizes.push(size);
            if nodes.len() == 22 {
                break;
            }
        }
        if nodes.is_empty() {
            return Ok(None);
        }
        let unit = Mat::from_vec(nodes.len(), n, unit);
        let mut squared = vec![0.; n];
        let norms: Vec<f64> = jac
            .row_iter()
            .map(|row| {
                squared.iter_mut().zip(row).for_each(|(s, v)| *s = v * v);
                pairwise_sum(&squared).sqrt().max(1e-100)
            })
            .collect();
        let (u, singular, q, rank) = if p.is_empty() {
            (Mat::zeros(0, 0), Vec::new(), Mat::zeros(0, n), 0)
        } else {
            let mut normalized = jac;
            for (row, norm) in normalized.as_mut_slice().chunks_exact_mut(n).zip(&norms) {
                row.iter_mut().for_each(|v| *v /= norm);
            }
            let factors = svd(&normalized).map_err(Failure::LinAlg)?;
            let rank = factors.s.iter().filter(|s| **s > 1e-9 * factors.s[0]).count();
            (factors.u, factors.s, factors.vt, rank)
        };
        let mut r = miss.clone();
        project_out(&q, rank, &mut r);
        if norm(&r) < 1e-13 * scale {
            return Ok(None);
        }
        let weighted = |w: &[f64]| {
            let mut out = unit.clone();
            for row in out.as_mut_slice().chunks_exact_mut(n) {
                row.iter_mut().zip(w).for_each(|(g, w)| *g *= w);
            }
            out
        };
        let corr = weighted(&r).matmul(&bank.columns);
        let raw = unit.map(|g| g * g).matmul(&bank.squares);
        let mut den = raw.clone();
        for i in 0..rank {
            let component = weighted(q.row(i)).matmul(&bank.columns);
            den.as_mut_slice().iter_mut().zip(component.as_slice()).for_each(|(d, c)| *d -= c * c);
        }
        let mut score = Mat::zeros(corr.rows(), corr.cols());
        for (((s, c), d), raw) in score.as_mut_slice().iter_mut().zip(corr.as_slice()).zip(den.as_slice()).zip(raw.as_slice()) {
            *s = if *d > 1e-9 * raw { c * c / d } else { 0. };
        }
        let negated: Vec<f64> = score.as_slice().iter().map(|s| -s).collect();
        let mut order = argsort(&negated);
        order.truncate(count * 10);
        let floor = dot(&r, &r);
        Ok(Some(Cuts {
            nodes,
            gradients,
            sizes,
            unit,
            miss,
            norms,
            u,
            singular,
            q,
            rank,
            corr,
            den,
            score,
            floor,
            order,
            next: 0,
            previous: Vec::new(),
            count,
        }))
    }

    fn next(&mut self, bank: &Bank, p: &[f64], edits: &Edits) -> Option<(Vec<f64>, Edits)> {
        let n = self.miss.len();
        while self.next < self.order.len() && self.previous.len() < self.count {
            let k = self.order[self.next];
            self.next += 1;
            let (a, b) = (k / self.score.cols(), k % self.score.cols());
            if self.score[(a, b)] < 0.012 * self.floor {
                self.next = self.order.len();
                break;
            }
            let mut col: Vec<f64> = self.unit.row(a).iter().zip(bank.rows.row(b)).map(|(g, d)| g * d).collect();
            project_out(&self.q, self.rank, &mut col);
            let length = norm(&col);
            col.iter_mut().for_each(|c| *c /= length);
            if self.previous.iter().any(|u| dot(u, &col).abs() > 0.99999) {
                continue;
            }
            self.previous.push(col);
            let donor = match &bank.names[b] {
                Name::Plain(t) => t.clone(),
                Name::Product(first, second) => first * second,
            };
            let amplitude = self.corr[(a, b)] / self.den[(a, b)] / self.sizes[a] / bank.scales[b];
            let term: Rc<[f64]> = bank.rows.row(b).iter().map(|d| d * bank.scales[b]).collect();
            let gradient = &self.gradients[a];
            let rest: Vec<f64> = (0..n).map(|r| self.miss[r] - amplitude * gradient[r] * term[r]).collect();
            let along: Vec<f64> = (0..self.rank).map(|i| dot(self.q.row(i), &rest) / self.singular[i]).collect();
            let mut start: Vec<f64> = p
                .iter()
                .enumerate()
                .map(|(j, p)| {
                    let change = self.u.row(j)[..self.rank].iter().zip(&along).fold(0., |total, (u, a)| total + u * a) / self.norms[j];
                    p + change
                })
                .collect();
            start.push(amplitude);
            let edit = Edit { parameter: p.len(), donor, term };
            return Some((start, edits.with(self.nodes[a], edit)));
        }
        None
    }
}

pub(crate) type Sink<'a> = dyn FnMut(f64, &dyn Fn() -> Expr) -> bool + 'a;

fn extend(tape: &mut Tape, x: &Mat, y: &[f64], symbols: &[Expr], sink: &mut Sink) -> Result<bool, Failure> {
    let n = y.len();
    if tape.len() > 95 || tape.params.len() > 22.min(n / 4) {
        return Ok(false);
    }
    let center = mean(y);
    let scale = norm(&y.iter().map(|y| y - center).collect::<Vec<_>>());
    let none = Edits::default();
    let initial = tape.params.clone();
    let (mut loss, p) = fit(tape, y, scale, &initial, &none, 42);
    if !loss.is_finite() {
        return Ok(false);
    }
    if sink(loss, &|| tape.expression(&p, &none)) {
        return Ok(true);
    }
    if loss < 1e-22 {
        return Ok(false);
    }
    tape.forward(&p, &none);
    let bank = bank(x, symbols, tape);
    let mut beam: Vec<(f64, Vec<f64>, Edits)> = vec![(loss, p, none)];
    for depth in 0..3 {
        let mut trials: Vec<(f64, Vec<f64>, Edits)> = Vec::new();
        for (old, p, edits) in &beam {
            let Some(mut cuts) = Cuts::new(tape, y, scale, p, edits, &bank, if depth == 0 { 8 } else { 4 })? else {
                continue;
            };
            while let Some((start, extended)) = cuts.next(&bank, p, edits) {
                let (cost, w) = fit(tape, y, scale, &start, &extended, 22);
                if cost < old * 0.994 {
                    if cost < 1e-22 {
                        return Ok(sink(cost, &|| tape.expression(&w, &extended)));
                    }
                    trials.push((cost, w, extended));
                }
            }
        }
        if trials.is_empty() {
            break;
        }
        trials.sort_by(|a, b| a.0.total_cmp(&b.0));
        trials.truncate(2);
        beam = trials;
        let (cost, w, extended) = &beam[0];
        if *cost < loss {
            let (refit, p) = fit(tape, y, scale, w, extended, 46);
            loss = refit;
            let extended = extended.clone();
            if sink(loss, &|| tape.expression(&p, &extended)) {
                return Ok(true);
            }
            beam[0] = (loss, p, extended);
            if loss < 1e-22 {
                return Ok(false);
            }
        }
    }
    Ok(false)
}

pub(crate) fn repair(expr: &Expr, reader: &Reader, x: &Mat, columns: &Columns, y: &[f64], symbols: &[Expr], sink: &mut Sink) -> Result<bool, Failure> {
    let mut tape = Tape::new(expr, columns, reader, true)?;
    if extend(&mut tape, x, y, symbols, sink)? {
        return Ok(true);
    }
    if tape.repeated && tape.len() <= 48 {
        let mut free = Tape::new(expr, columns, reader, false)?;
        return extend(&mut free, x, y, symbols, sink);
    }
    Ok(false)
}
