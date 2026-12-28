use super::{Cell, Chart, Columns, Expr, Mat, N, Trace, all_finite, constant, dot, max_abs, peel};
use eqfind_core::linalg::QrFactor;

mod rays;

type Id = usize;

#[derive(Clone, Copy, PartialEq)]
struct Word(Id, Id, Id);

impl Word {
    fn one(i: Id) -> Self {
        Self(i, 0, 0)
    }
    fn pair(i: Id, j: Id) -> Self {
        Self(i.max(j), i.min(j), 0)
    }
}

struct Letters {
    values: Vec<Trace>,
    good: Vec<bool>,
    expr: Vec<Expr>,
}

impl Letters {
    fn add(&mut self, cols: &Columns, e: Expr) -> Id {
        let i = self.expr.len();
        let v: Trace = cols.eval(&e).try_into().unwrap();
        self.good.push(all_finite(&v) && (1e-35..1e35).contains(&max_abs(&v)));
        self.values.push(v);
        self.expr.push(e);
        i
    }

    fn word(&self, Word(a, b, c): Word) -> Expr {
        if c != 0 {
            &self.expr[a] * &self.expr[b] * &self.expr[c]
        } else if b == 0 {
            self.expr[a].clone()
        } else {
            &self.expr[a] * &self.expr[b]
        }
    }

    fn trace(&self, Word(a, b, c): Word) -> Trace {
        if c != 0 {
            std::array::from_fn(|i| self.values[a][i] * self.values[b][i] * self.values[c][i])
        } else if b == 0 {
            self.values[a]
        } else {
            std::array::from_fn(|i| self.values[a][i] * self.values[b][i])
        }
    }
}

struct Axis {
    x: Id,
    root: Id,
    log: Id,
    inverse_log: Id,
    sin: Id,
    cos: Id,
    powers: [Id; 3],
    inverse: [Id; 4],
    fractional: [Id; 4],
    laurent: [Id; 4],
    logarithmic: [Id; 4],
    turns: [Id; 4],
    radial: [Id; 4],
    exponential: Id,
    logs: [Id; 2],
    log_weights: [Id; 6],
    lifted: [Id; 3],
    order: [Id; 5],
    weights: [[Id; 4]; 5],
    carriers: Vec<[Id; 4]>,
}

impl Axis {
    fn new(index: usize, cols: &Columns, b: &mut Letters) -> Self {
        let u = Expr::sym(index);
        let r = u.sqrt();
        let l = u.abs().log();
        let s = u.sin();
        let c = u.cos();
        let mut add = |e| b.add(cols, e);
        let x = add(u.clone());
        let log = add(l.clone());
        let root = add(r.clone());
        let sin = add(s.clone());
        let cos = add(c.clone());
        let sq = add(u.powi(2));
        let cube = add(u.powi(3));
        let inv = add(u.powi(-1));
        let inv2 = add(u.powi(-2));
        let inverse_log = add(l.powi(-1));
        let powers = [x, sq, cube];
        let inverse = [add(r.powi(-1)), inv, add(r.powi(-3)), inv2];
        let fractional = [root, x, add(&r * &u), sq];
        let laurent = [x, sq, inv, inv2];
        let logarithmic = [log, add(l.powi(2)), add(&l / &u), add(l.powi(2) / &u)];
        let turns = [add(r.sin()), add(r.cos()), add(&r * r.sin()), add(&r * r.cos())];
        let radial = [add(l.sin()), add(l.cos()), add(&r * l.sin()), add(&r * l.cos())];
        let exponential = add(u.exp());
        let logs = [add(s.abs().log()), add(c.abs().log())];
        let log_weights = [log, inverse_log, add(&u / &l), logarithmic[2], add(l.powi(-2)), add(l.powi(-2) / &u)];
        let lifted = [add(u.powi(2) * &r), add(u.powi(3) * &r), add((&u * &r).exp())];
        let order = [x, sq, cube, add(u.powi(4)), add(u.powi(5))];
        let weights = [
            logarithmic,
            [log, add(&u * &l), add(u.powi(2) * &l), add(u.powi(3) * &l)],
            [x, sq, inverse_log, log_weights[4]],
            [inv, inverse_log, log, add(Expr::one() / (&u * &l))],
            [root, log, add(&r * &l), logarithmic[1]],
        ];
        let mut carriers = vec![turns, radial];
        for (i, w) in [(sin, &s), (cos, &c)] {
            carriers.push([x, i, add(w.powi(2)), add(&u * w)]);
            for f in [w.sin(), w.cos()] {
                carriers.push([x, i, add(f.clone()), add(&u * f)]);
            }
        }
        Self {
            x,
            root,
            log,
            inverse_log,
            sin,
            cos,
            powers,
            inverse,
            fractional,
            laurent,
            logarithmic,
            turns,
            radial,
            exponential,
            weights,
            carriers,
            logs,
            log_weights,
            lifted,
            order,
        }
    }
}

struct Space<'a> {
    cell: &'a Cell<'a>,
    letters: Letters,
    axes: Vec<Axis>,
    linear: Vec<Id>,
}

impl Space<'_> {
    fn decode(&self, left: &[Word], right: &[Word], anchor: Word) -> Option<Expr> {
        let mut cols = Vec::with_capacity(left.len() + right.len());
        let times_y = |w| {
            let mut u = self.letters.trace(w);
            for (a, y) in u.iter_mut().zip(self.cell.target) {
                *a *= y;
            }
            u
        };
        cols.extend(left.iter().map(|&w| self.letters.trace(w)));
        cols.extend(right.iter().map(|&w| times_y(w)));
        let target = times_y(anchor);
        let terms = peel::recover(&cols, &target)?;
        if terms.iter().all(|&(i, _, _)| i >= left.len()) {
            return None;
        }
        let replay = |weights: &[(usize, f64, bool)]| {
            let mut num = Vec::new();
            let mut den = vec![self.letters.word(anchor)];
            for &(i, v, _) in weights {
                if i < left.len() {
                    num.push(constant(v) * self.letters.word(left[i]));
                } else {
                    den.push(constant(-v) * self.letters.word(right[i - left.len()]));
                }
            }
            self.cell.replay(Expr::sum(num) / Expr::sum(den))
        };
        if terms.iter().any(|t| t.2) {
            let mut tied = terms.clone();
            if peel::tie(&cols, &target, &mut tied).is_some()
                && let Some(law) = replay(&tied)
            {
                return Some(law);
            }
        }
        replay(&terms)
    }

    fn good(&self, w: Word) -> bool {
        [w.0, w.1, w.2].iter().all(|&i| self.letters.good[i])
    }

    fn rectangle(&self, u: &[Id], v: &[Id], margins: bool) -> Option<Expr> {
        if u.iter().chain(v).any(|&i| !self.good(Word::one(i))) {
            return None;
        }
        let mut basis = Vec::with_capacity((u.len() + 1) * (v.len() + 1) + self.axes.len());
        if margins {
            basis.extend(self.linear.iter().filter(|i| !u.contains(i) && !v.contains(i)).copied().map(Word::one));
            basis.extend(u.iter().chain(v).copied().map(Word::one));
        }
        basis.extend(u.iter().flat_map(|&i| v.iter().map(move |&j| Word::pair(i, j))));
        self.decode(&basis, &[], Word::one(0))
    }

    fn stars(&self) -> Option<Expr> {
        let mut wave = self.linear.clone();
        for v in &self.axes {
            wave.extend([v.sin, v.cos]);
        }
        for t in &self.axes {
            for (row, block) in
                [(&self.linear, [t.log, t.inverse_log]), (&self.linear, [t.root, t.inverse[0]]), (&wave, [t.inverse_log, 0]), (&wave, [t.log, 0])]
            {
                let mut left: Vec<_> = row.iter().copied().map(Word::one).collect();
                for j in block {
                    if j != 0 && self.good(Word::one(j)) {
                        left.extend(row.iter().map(|&i| Word::pair(i, j)));
                    }
                }
                if let Some(law) = self.decode(&left, &[], Word::one(0)) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn screen(&self, left: &[Word], right: &[Word], divisors: &[Word]) -> Option<Expr> {
        let n = left.len() + right.len();
        let mut a = Mat::zeros(N, n);
        for (j, &w) in left.iter().chain(right).enumerate() {
            let mut u = self.letters.trace(w);
            if j >= left.len() {
                for (v, y) in u.iter_mut().zip(self.cell.target) {
                    *v *= y;
                }
            }
            if !all_finite(&u) {
                return None;
            }
            a.set_col(j, &u);
        }
        let factor = QrFactor::new(&a);
        let probes: [Trace; 3] = std::array::from_fn(|j| {
            let mut e = [0.; N];
            e[n + j] = 1.;
            factor.apply_q(&mut e);
            std::array::from_fn(|i| e[i] * self.cell.target[i])
        });
        for &d in divisors {
            let value = self.letters.trace(d);
            let eps = 1e-12 * max_abs(&value) * max_abs(&self.cell.target);
            if probes.iter().all(|p| dot(&value, p).abs() <= eps)
                && let Some(law) = self.decode(left, right, d)
            {
                return Some(law);
            }
        }
        None
    }

    fn poles(&self) -> Option<Expr> {
        let mut divisors = Vec::new();
        let linear: Vec<_> = self.linear.iter().copied().map(Word::one).collect();
        let mut offset = linear.clone();
        for a in &self.axes {
            if self.good(Word::one(a.log)) {
                offset.push(Word::one(a.log));
            }
            for t in [a.root, a.log, a.sin, a.cos, a.inverse[0], a.inverse[1], a.fractional[2]].into_iter().chain(a.radial) {
                if !self.good(Word::one(t)) {
                    continue;
                }
                for &j in &self.linear {
                    divisors.push(Word::pair(j, t));
                }
            }
        }
        if let Some(law) = self.screen(&offset, &[], &divisors) {
            return Some(law);
        }
        for a in &self.axes {
            for t in [a.inverse[2], a.inverse[0], a.root, a.log, a.inverse_log] {
                if !self.good(Word::one(t)) {
                    continue;
                }
                let mut left = linear.clone();
                left.extend(self.linear.iter().map(|&i| Word::pair(i, t)));
                if let Some(law) = self.screen(&left, &linear, &divisors) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn additive(&self) -> Option<Expr> {
        for a in &self.axes {
            let mut left: Vec<_> = self.linear.iter().copied().map(Word::one).collect();
            left.extend(a.turns.iter().copied().chain([a.root, a.fractional[2]]).map(Word::one));
            left.extend(self.linear[1..].iter().map(|&u| Word::pair(a.x, u)));
            if left.iter().all(|&w| self.good(w))
                && let Some(law) = self.decode(&left, &[], Word::one(0))
            {
                return Some(law);
            }
            for b in &self.axes {
                if a.x == b.x {
                    continue;
                }
                let sum: Vec<_> = [0, b.exponential, b.log, b.x, a.inverse[0], a.inverse[1], a.root].into_iter().map(Word::one).collect();
                if sum.iter().all(|&w| self.good(w))
                    && let Some(law) = self.decode(&sum, &[], Word::one(0))
                {
                    return Some(law);
                }
            }
        }
        None
    }

    fn tensor(&self) -> Option<Expr> {
        for (i, a) in self.axes.iter().enumerate() {
            for (j, b) in self.axes.iter().enumerate() {
                if i == j {
                    continue;
                }
                for p in [&a.powers[..], &a.fractional, &a.laurent] {
                    for q in [&b.inverse, &b.laurent] {
                        if let Some(law) = self.rectangle(p, q, true) {
                            return Some(law);
                        }
                    }
                }
                if let Some(law) = self.rectangle(&a.logarithmic, &b.logarithmic, false) {
                    return Some(law);
                }
                for p in &a.weights {
                    if let Some(law) = self.rectangle(p, &[b.x, b.inverse[1]], true) {
                        return Some(law);
                    }
                    for q in &b.carriers {
                        if let Some(law) = self.rectangle(p, q, true) {
                            return Some(law);
                        }
                    }
                }
            }
        }
        None
    }
}

pub(super) fn recover(cell: &Cell) -> Option<Expr> {
    if cell.x.cols() < 2 {
        return None;
    }
    let mut letters = Letters { values: vec![[1.; N]], good: vec![true], expr: vec![Expr::one()] };
    let cols = Columns::new(&cell.x.select_rows(&cell.rows));
    let axes: Vec<_> = (0..cell.x.cols()).map(|i| Axis::new(i, &cols, &mut letters)).collect();
    let linear = std::iter::once(0).chain(axes.iter().map(|b| b.x)).collect();
    let model = Space { cell, letters, axes, linear };
    model
        .stars()
        .or_else(|| model.additive())
        .or_else(|| if matches!(cell.chart, Chart::Direct) { model.poles().or_else(|| model.rays()).or_else(|| model.raised()) } else { None })
        .or_else(|| model.tensor())
}
