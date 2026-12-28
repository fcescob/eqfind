use std::f64::consts::PI;

use eqfind_core::iter::combinations;
use eqfind_core::linalg::{argmax, argsort as stable_argsort, dot, lstsq, mean, norm, pairwise_sum, ptp, std};
use eqfind_core::{Columns, Expr, Fun, Mat, Node};
use eqfind_npyrand::Generator;

use crate::PhaseError;
use crate::kernel::{JoinRow, Op, phase_join, phase_strip};
use crate::support::{argsort, max, min, np_round, preorder_count, py_max, py_min, py_round, rowdot, second_neighbours, sign};
use crate::terms::{args, factor_terms};

type Flow = Result<bool, PhaseError>;

fn number(w: f64) -> Expr {
    let mut w = w;
    let rounded = py_round(w, 10);
    if (w - rounded).abs() < 1e-13 * py_min(w.abs(), 1.) {
        w = rounded;
    }
    if w.is_finite() && w == w.trunc() && w.abs() < 1e38 { Expr::int(w as i128) } else { Expr::float(w) }
}

fn words(d: usize, degree: usize, cap: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let letters = 2 * d;
    if letters == 0 || cap == 0 {
        return out;
    }
    let mut word = vec![0usize; degree];
    loop {
        if !word.iter().any(|&j| j < d && word.contains(&(j + d))) {
            out.push(word.clone());
            if out.len() == cap {
                return out;
            }
        }
        let Some(i) = (0..degree).rev().find(|&i| word[i] != letters - 1) else { return out };
        let next = word[i] + 1;
        for slot in &mut word[i..] {
            *slot = next;
        }
    }
}

pub fn monomials(x: &Mat, depth: usize, limit: Option<usize>) -> (Vec<Vec<usize>>, Mat) {
    let (n, d) = x.shape();
    let mut terms: Vec<Vec<usize>> = vec![Vec::new()];
    for k in 1..=depth {
        let room = limit.map_or(usize::MAX, |limit| limit.saturating_sub(terms.len()));
        if room == 0 {
            break;
        }
        terms.extend(words(d, k, room));
    }
    let letters: Vec<Vec<f64>> = (0..2 * d).map(|j| if j < d { x.col(j) } else { x.col_iter(j - d).map(|v| 1. / v).collect() }).collect();
    let mut cols = Mat::zeros(terms.len(), n);
    for (row, word) in terms.iter().enumerate() {
        let out = cols.row_mut(row);
        match word.split_first() {
            None => out.fill(1.),
            Some((first, rest)) => {
                out.copy_from_slice(&letters[*first]);
                for &i in rest {
                    for (o, l) in out.iter_mut().zip(&letters[i]) {
                        *o *= l;
                    }
                }
            }
        }
    }
    (terms, cols)
}

pub fn mono(symbols: &[Expr], word: &[usize]) -> Expr {
    let d = symbols.len();
    Expr::product(word.iter().map(|&j| if j < d { symbols[j].clone() } else { symbols[j - d].recip() }))
}

struct Table<'a> {
    x: &'a Mat,
    cols: Columns,
    s: Vec<Expr>,
    seeds: Vec<(Expr, Vec<f64>)>,
}

impl Table<'_> {
    fn replay(&self, expr: &Expr) -> Option<Vec<f64>> {
        if expr.has_special() || expr.is_constant() {
            return None;
        }
        let v = self.cols.eval(expr);
        v.iter().all(|a| a.is_finite()).then_some(v)
    }
}

enum Name {
    Word(usize),
    Atom(Expr),
    Scaled(Expr, usize),
}

struct Atoms {
    bank: Mat,
    names: Vec<Name>,
    terms: Vec<Vec<usize>>,
}

impl Atoms {
    fn new(table: &Table, rows: &[usize]) -> Atoms {
        let x = table.x.select_rows(rows);
        let (n, d) = x.shape();
        let s = &table.s;
        let (terms, poly) = monomials(&x, 4, Some(2800));
        let short = 1 + 2 * d * (d + 1);
        let head = short.min(terms.len());
        let mut names: Vec<Name> = (0..head).map(Name::Word).collect();
        let mut bank: Vec<f64> = poly.as_slice()[..head * n].to_vec();
        let columns = x.columns();
        for (y, t) in columns.iter().zip(s) {
            let unary: [(fn(f64) -> f64, fn(&Expr) -> Expr); 6] = [
                (f64::sin, |t| t.sin()),
                (f64::cos, |t| t.cos()),
                (f64::exp, |t| t.exp()),
                (|v| (-v).exp(), |t| (-t).exp()),
                (f64::sqrt, |t| t.sqrt()),
                (f64::ln, |t| t.log()),
            ];
            for (f, label) in unary {
                let at = bank.len();
                bank.extend(y.iter().map(|v| f(*v)));
                if bank[at..].iter().all(|v| v.is_finite() && v.abs() < 1e8) {
                    names.push(Name::Atom(label(t)));
                } else {
                    bank.truncate(at);
                }
            }
        }
        let unary = names.len();
        for (expr, values) in &table.seeds {
            bank.extend(rows.iter().map(|&r| values[r]));
            names.push(Name::Atom(expr.clone()));
        }
        let pairs = combinations(d, 2);
        for pair in &pairs {
            let (i, j) = (pair[0], pair[1]);
            names.push(Name::Atom(&s[i] + &s[j]));
            names.push(Name::Atom(&s[i] - &s[j]));
            bank.extend(columns[i].iter().zip(&columns[j]).map(|(a, b)| a + b));
            bank.extend(columns[i].iter().zip(&columns[j]).map(|(a, b)| a - b));
        }
        for pair in &pairs {
            let (i, j) = (pair[0], pair[1]);
            names.push(Name::Atom((&s[i].powi(2) + &s[j].powi(2)).sqrt()));
            names.push(Name::Atom((&s[i] + &s[j]).recip()));
            names.push(Name::Atom((&s[i] - &s[j]).recip()));
            bank.extend(columns[i].iter().zip(&columns[j]).map(|(a, b)| a.hypot(*b)));
            bank.extend(columns[i].iter().zip(&columns[j]).map(|(a, b)| 1. / (a + b)));
            bank.extend(columns[i].iter().zip(&columns[j]).map(|(a, b)| 1. / (a - b)));
        }
        names.extend((head..terms.len()).map(Name::Word));
        bank.extend_from_slice(&poly.as_slice()[head * n..]);
        for j in short..unary {
            let Name::Atom(expr) = &names[j] else { continue };
            let expr = expr.clone();
            for i in 1..=2 * d {
                names.push(Name::Scaled(expr.clone(), i));
                for r in 0..n {
                    let value = bank[j * n + r] * poly[(i, r)];
                    bank.push(value);
                }
            }
        }
        let mut kept = Vec::with_capacity(bank.len());
        let mut labels = Vec::with_capacity(names.len());
        for (row, name) in bank.chunks_exact(n).zip(names) {
            if max(&row.iter().map(|v| v.abs()).collect::<Vec<_>>()) < 1e9 {
                kept.extend_from_slice(row);
                labels.push(name);
            }
        }
        Atoms { bank: Mat::from_vec(labels.len(), n, kept), names: labels, terms }
    }

    fn atom(&self, s: &[Expr], j: f64) -> Expr {
        if j == 0. {
            return Expr::zero();
        }
        let e = match &self.names[j.abs() as usize - 1] {
            Name::Word(t) => mono(s, &self.terms[*t]),
            Name::Atom(e) => e.clone(),
            Name::Scaled(e, t) => e * &mono(s, &self.terms[*t]),
        };
        if j > 0. { e } else { -&e }
    }

    fn decode(&self, s: &[Expr], row: &JoinRow) -> Expr {
        let [op, i, j, w, a, b, c] = *row;
        let left = &(&number(w) * &self.atom(s, i)) + &self.atom(s, j);
        let right = &(&number(c) * &self.atom(s, a)) + &self.atom(s, b);
        match Op::from_code(op) {
            Some(Op::Product) => &left * &right,
            Some(Op::Ratio) => &left / &right,
            Some(Op::PlusExp) => &left + &right.exp(),
            Some(Op::MinusExp) => &left + &(-&right.exp()),
            Some(Op::RootPlus) => &left.sqrt() + &right,
            Some(Op::InvPlus) => &left.recip() + &right,
            Some(Op::LogPlus) => &left.log() + &right,
            Some(Op::ExpPlus) => &left.exp() + &right,
            Some(Op::Root) => (&left + &right).sqrt(),
            Some(Op::Reciprocal) => (&left + &right).recip(),
            Some(Op::Exp) => (&left + &right).exp(),
            Some(Op::Log) => (&left + &right).log(),
            Some(Op::Sum) | None => &left + &right,
        }
    }
}

fn clip(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

fn max_abs(v: &[f64]) -> f64 {
    let mut m = 0f64;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        m = m.max(x.abs());
    }
    m
}

fn share(v: &[f64], test: impl Fn(f64) -> bool) -> f64 {
    v.iter().filter(|a| test(**a)).count() as f64 / v.len() as f64
}

fn joins(table: &Table, angle: &[f64], noise: &[f64], sink: &mut dyn FnMut(Expr) -> bool) -> Flow {
    let q = PI / 2.;
    let dist: Vec<f64> = angle.iter().map(|a| (a - (a / q).round_ties_even() * q).abs()).collect();
    let valid: Vec<bool> = dist.iter().zip(noise).map(|(d, e)| *d > 1e-6 && *e < 2e-6).collect();
    let count = valid.iter().filter(|v| **v).count();
    if count < 9 {
        return Ok(false);
    }
    let keys: Vec<f64> = valid.iter().zip(noise).map(|(v, e)| if *v { *e } else { f64::INFINITY }).collect();
    let mut ix = stable_argsort(&keys);
    ix.truncate(count.min(12));
    let atoms = Atoms::new(table, &ix);
    let total = atoms.names.len();
    let panel: Vec<f64> = ix.iter().map(|&i| dist[i]).collect();
    let worst = max(&ix.iter().map(|&i| noise[i]).collect::<Vec<_>>());
    let tol = py_min(3e-6, py_max(4e-9, 8. * worst));
    let found = phase_join(atoms.bank.as_slice(), &panel, ix.len(), total, total.min(680), total.min(124), tol, 24);
    let mut seen: Vec<Expr> = Vec::new();
    for row in &found {
        let expr = atoms.decode(&table.s, row);
        if !seen.contains(&expr) && !expr.is_constant() {
            seen.push(expr.clone());
            if sink(expr) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn groupings(terms: &[Expr], sink: &mut dyn FnMut(Expr) -> bool) -> bool {
    let total = Expr::sum(terms.iter().cloned());
    let outer = factor_terms(&total);
    if sink(outer.clone()) || sink(total) {
        return true;
    }
    if terms.len() != 3 {
        return false;
    }
    for (j, t) in terms.iter().enumerate() {
        let pair = factor_terms(&Expr::sum(terms.iter().enumerate().filter(|(k, _)| *k != j).map(|(_, e)| e.clone())));
        if sink(factor_terms(&(t + &pair))) {
            return true;
        }
    }
    let Node::Mul(factors) = outer.node() else { return false };
    for inner in factors.iter() {
        let Node::Add(parts) = inner.node() else { continue };
        for pair in combinations(parts.len(), 2) {
            let (a, b) = (&parts[pair[0]], &parts[pair[1]]);
            let theirs = args(b);
            let shared: Vec<Expr> = args(a).into_iter().filter(|t| theirs.contains(t)).collect();
            for k in 1..shared.len() {
                for sub in combinations(shared.len(), k) {
                    let g = Expr::product(sub.iter().map(|&i| shared[i].clone()));
                    let regrouped = &(&(inner - a) - b) + &(&g * &(&(a / &g) + &(b / &g)));
                    if sink(&(&outer / inner) * &regrouped) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn saturated(table: &Table, angle: &[f64], sink: &mut dyn FnMut(Expr) -> bool) -> Flow {
    let tiny = share(angle, |a| a < 1e-6);
    if tiny < 0.05 {
        return Ok(false);
    }
    let loga: Vec<f64> = angle.iter().map(|a| a.ln()).collect();
    let usable: Vec<usize> = (0..angle.len()).filter(|&i| loga[i] < -4. && loga[i] > -10.).collect();
    if usable.len() < 12 {
        return Ok(false);
    }
    let (words, values) = monomials(table.x, 5, Some(8500));
    let target: Vec<f64> = angle
        .iter()
        .zip(&loga)
        .map(|(a, l)| {
            if *a < 1e-6 {
                -16.
            } else if *a > 0.2 {
                1.
            } else {
                *l
            }
        })
        .collect();
    let mut r = vec![0.; target.len()];
    let score: Vec<f64> = (0..values.rows())
        .map(|row| {
            let block = values.row(row);
            let mut loss = f64::INFINITY;
            for flip in [1., -1.] {
                r.iter_mut().zip(block).zip(&target).for_each(|((r, v), t)| *r = clip(v * flip, -16., 1.) - t);
                let sum = rowdot(&r, &r);
                loss = if loss.is_nan() || sum.is_nan() { f64::NAN } else { loss.min(sum) };
            }
            if loss.is_finite() { loss } else { f64::INFINITY }
        })
        .collect();
    let width = usable.len();
    let v = Mat::from_fn(values.rows(), width, |i, k| values[(i, usable[k])] / loga[usable[k]]);
    drop(values);
    let mut rng = Generator::new(42);
    let order = argsort(&score);
    for &pivot in order.iter().take(4) {
        for _ in 0..6 {
            let picks = rng.choice(width, 7, false);
            let sample = Mat::from_fn(v.rows(), 7, |i, k| v[(i, picks[k])]);
            let mut c = sample.clone();
            for i in 0..c.rows() {
                let row = c.row_mut(i);
                let center = pairwise_sum(row) / 7.;
                for a in row.iter_mut() {
                    *a -= center;
                }
            }
            let length = norm(c.row(pivot));
            let direction: Vec<f64> = c.row(pivot).iter().map(|a| a / length).collect();
            for i in 0..c.rows() {
                let row = c.row_mut(i);
                let along = dot(row, &direction);
                for (a, e) in row.iter_mut().zip(&direction) {
                    *a -= along * e;
                }
                let size = pairwise_sum(&row.iter().map(|a| a * a).collect::<Vec<_>>()).sqrt();
                for a in row.iter_mut() {
                    *a /= size;
                }
                let orientation = sign(row[0]);
                for a in row.iter_mut() {
                    *a *= orientation;
                }
            }
            let good: Vec<usize> = (0..c.rows()).filter(|&i| i != pivot && c.row(i).iter().all(|a| a.is_finite())).collect();
            if good.is_empty() {
                continue;
            }
            let coords: Vec<f64> = good.iter().flat_map(|&i| c.row(i).iter().copied()).collect();
            let nearest = second_neighbours(&coords, 7, 1e-4);
            let first = (0..good.len()).filter(|&u| nearest[u] < good.len() && nearest[u] > u);
            for u in first.take(32) {
                let ix = [pivot, good[u], good[nearest[u]]];
                let small = Mat::from_fn(7, 3, |r, k| sample[(ix[k], r)]);
                let w = lstsq(&small, &[1.; 7], None)?.x;
                let chosen: Vec<usize> = (0..width).filter(|&r| ((0..3).map(|k| v[(ix[k], r)] * w[k]).sum::<f64>() - 1.).abs() < 1e-4).collect();
                if (chosen.len() as f64) < py_max(11., 0.65 * width as f64) {
                    continue;
                }
                let design = Mat::from_fn(chosen.len(), 3, |r, k| v[(ix[k], chosen[r])]);
                let w = lstsq(&design, &vec![1.; chosen.len()], None)?.x;
                let terms: Vec<Expr> = ix
                    .iter()
                    .zip(&w)
                    .map(|(&k, &a)| {
                        let snapped = np_round(a, 5);
                        &number(if (a - snapped).abs() < 1e-7 { snapped } else { a }) * &mono(&table.s, &words[k])
                    })
                    .collect();
                return Ok(groupings(&terms, &mut |e| sink(e.exp())));
            }
        }
    }
    Ok(false)
}

fn positive(table: &Table, z: &[f64], sink: &mut dyn FnMut(Expr) -> bool) -> Flow {
    let log: Vec<f64> = z.iter().map(|v| -v.ln()).collect();
    let mut ix: Vec<usize> = (0..z.len()).filter(|&i| log[i] > 1e-9 && log[i] < 650.).collect();
    if ix.len() < 9 {
        return Ok(false);
    }
    ix.truncate(12);
    let atoms = Atoms::new(table, &ix);
    let a = &atoms.bank;
    let rows = a.rows().min(384);
    let peaks: Vec<f64> = (0..rows).map(|i| max_abs(a.row(i))).collect();
    for even in [false, true] {
        let t: Vec<f64> = ix.iter().map(|&i| if even { log[i].sqrt() } else { log[i] }).collect();
        let top = max(&t);
        let signs: &[f64] = if even { &[1., -1.] } else { &[1.] };
        for &orientation in signs {
            let second = orientation * t[1];
            let mut hits = 0;
            'pairs: for i in 1..rows {
                let ai = a.row(i);
                for j in 0..i {
                    let aj = a.row(j);
                    let det = ai[0] * aj[1] - aj[0] * ai[1];
                    let mut u = (t[0] * aj[1] - second * aj[0]) / det;
                    let mut v = (second * ai[0] - t[0] * ai[1]) / det;
                    if !(((u * ai[2] + v * aj[2]).abs() - t[2]).abs() < 1e-9 * t[2]) {
                        continue;
                    }
                    hits += 1;
                    if hits > 64 {
                        break 'pairs;
                    }
                    if !ai.iter().zip(aj).zip(&t).all(|((p, q), t)| ((u * p + v * q).abs() - t).abs() < 1e-8 * t) {
                        continue;
                    }
                    if u.abs() * peaks[i] < 1e-12 * top {
                        u = 0.;
                    }
                    if v.abs() * peaks[j] < 1e-12 * top {
                        v = 0.;
                    }
                    let e = atoms.decode(&table.s, &[0., (i + 1) as f64, 0., u, (j + 1) as f64, 0., v]);
                    if sink(if even { (-&e.powi(2)).exp() } else { (-&e).exp() }) {
                        return Ok(true);
                    }
                }
            }
        }
    }
    Ok(false)
}

fn unfold(table: &Table, z: &[f64], noise: &[f64], sink: &mut dyn FnMut(Expr) -> bool) -> Flow {
    let signed = min(z) < -1e-8;
    let mut unit: Vec<f64> = z.iter().map(|v| clip(*v, -1., 1.)).collect();
    let mut level = noise.to_vec();
    let mut pos = Vec::new();
    if !signed {
        pos = unit.iter().map(|v| if v.is_nan() || *v > 0. { *v } else { 0. }).collect();
        if positive(table, &pos, sink)? {
            return Ok(true);
        }
        unit = pos.iter().map(|v| v.sqrt()).collect();
        for (e, u) in level.iter_mut().zip(&unit) {
            *e /= 2. * u;
        }
    }
    let angle: Vec<f64> = unit.iter().map(|v| v.acos()).collect();
    let mut waves = |phase: Expr| {
        for f in [Fun::Cos, Fun::Sin] {
            let wave = phase.apply(f);
            if signed {
                if sink(wave.clone()) || sink(-&wave) {
                    return true;
                }
            } else if sink(wave.powi(2)) {
                return true;
            }
        }
        false
    };
    let charts: [Vec<f64>; 3] = [angle.clone(), angle.iter().map(|a| PI - a).collect(), angle.iter().map(|a| (a - PI / 2.).abs()).collect()];
    for obs in &charts {
        if saturated(table, obs, &mut waves)? {
            return Ok(true);
        }
    }
    let slope: Vec<f64> = level.iter().zip(&unit).map(|(e, u)| e / (1. - u * u).sqrt()).collect();
    if joins(table, &angle, &slope, &mut waves)? {
        return Ok(true);
    }
    if !signed {
        let direct: Vec<f64> = pos.iter().map(|v| v.acos()).collect();
        let slope: Vec<f64> = noise.iter().zip(&pos).map(|(e, u)| e / (1. - u * u).sqrt()).collect();
        let mut both = |phase: Expr| {
            [Fun::Cos, Fun::Sin].into_iter().any(|f| {
                let wave = phase.apply(f);
                sink(wave.clone()) || sink(-&wave)
            })
        };
        if joins(table, &direct, &slope, &mut both)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn charts(table: &Table, z: &[f64], noise: &[f64], sink: &mut dyn FnMut(Expr) -> bool) -> Flow {
    if share(z, |v| v.abs() > 0.94) < 0.1 {
        for (i, t) in table.s.iter().enumerate() {
            let column = table.cols.col(i);
            for f in [Fun::Cos, Fun::Sin] {
                let v: Vec<f64> = column.iter().map(|a| f.apply(*a)).collect();
                let u: Vec<f64> = z.iter().zip(&v).map(|(a, b)| a / b).collect();
                if max_abs(&u) <= 1. + 1e-8 && share(&u, |a| a.abs() > 0.94) > 0.1 {
                    let level: Vec<f64> = noise.iter().zip(&v).map(|(e, b)| e / b.abs()).collect();
                    let envelope = t.apply(f);
                    if unfold(table, &u, &level, &mut |wave| sink(&envelope * &wave))? {
                        return Ok(true);
                    }
                }
            }
        }
    }
    unfold(table, z, noise, sink)
}

fn strip(table: &Table, center: &[f64], radius: &[f64], sink: &mut dyn FnMut(Expr, Vec<f64>) -> Flow) -> Flow {
    let lo: Vec<f64> = center.iter().zip(radius).map(|(c, r)| clip(c + r, -1., 1.).acos()).collect();
    let hi: Vec<f64> = center.iter().zip(radius).map(|(c, r)| clip(c - r, -1., 1.).acos()).collect();
    let width: Vec<f64> = hi.iter().zip(&lo).map(|(h, l)| h - l).collect();
    let mut ix = argsort(&width);
    ix.truncate(48);
    let evidence: Vec<f64> = ix.iter().map(|&i| ((hi[i] - lo[i]) / PI).ln()).collect();
    if !(pairwise_sum(&evidence) < -35.) {
        return Ok(false);
    }
    let atoms = Atoms::new(table, &ix);
    let n = ix.len();
    let rows = atoms.bank.rows().min(768);
    let mut bank = vec![0.; n];
    bank.extend_from_slice(&atoms.bank.as_slice()[..rows * n]);
    let below: Vec<f64> = ix.iter().map(|&i| lo[i] - 1e-10).collect();
    let above: Vec<f64> = ix.iter().map(|&i| hi[i] + 1e-10).collect();
    let found = phase_strip(&bank, &below, &above, n, rows + 1, (rows + 1).min(68), 8);
    for [mode, i, j, c] in found {
        let arg = atoms.decode(&table.s, &[0., i, j, c, 0., 0., 1.]);
        let mut wave = if mode < 2. { arg.cos() } else { arg.sin() };
        if mode == 1. || mode == 3. {
            wave = -&wave;
        }
        if let Some(v) = table.replay(&wave)
            && sink(wave, v)?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

enum Wave {
    Values(Vec<f64>),
    Found(Expr),
}

struct Mask {
    base: Expr,
    amp: Expr,
    wave: Wave,
    scale: Vec<f64>,
}

fn overlap(table: &Table, res: &[f64], base: &Expr, amp: &Expr, m: &[f64], sink: &mut dyn FnMut(Mask) -> Flow) -> Flow {
    let ones = vec![1.; res.len()];
    for leading in [true, false] {
        let (scale, other) = if leading { (m, &ones[..]) } else { (&ones[..], m) };
        let center: Vec<f64> = res.iter().zip(scale).map(|(r, s)| r / s).collect();
        let radius: Vec<f64> = other.iter().zip(scale).map(|(o, s)| (o / s).abs()).collect();
        let stopped = strip(table, &center, &radius, &mut |wave, v| {
            let residual: Vec<f64> = res.iter().zip(scale).zip(&v).map(|((r, s), w)| r - s * w).collect();
            let lifted = if leading { base + &(amp * &wave) } else { base + &wave };
            if leading {
                let ratio: Vec<f64> = residual.iter().zip(&v).map(|(r, w)| r / w).collect();
                if max_abs(&ratio) <= 1. + 1e-8 && sink(Mask { base: lifted.clone(), amp: wave.clone(), wave: Wave::Values(ratio), scale: v.clone() })? {
                    return Ok(true);
                }
            }
            let z: Vec<f64> = residual.iter().zip(other).map(|(r, o)| r / o).collect();
            if max_abs(&z) <= 1. + 1e-8 {
                let second = if leading { Expr::one() } else { amp.clone() };
                return sink(Mask { base: lifted, amp: second, wave: Wave::Values(z), scale: other.to_vec() });
            }
            Ok(false)
        })?;
        if stopped {
            return Ok(true);
        }
    }
    Ok(false)
}

fn calibrate(table: &Table, ratios: &Mat, bank: &Mat, words: &[Vec<usize>], base: &Expr, sink: &mut dyn FnMut(Mask) -> Flow) -> Flow {
    let n = ratios.cols();
    let lo: Vec<f64> = ratios.row_iter().map(min).collect();
    let span: Vec<f64> = ratios.row_iter().zip(&lo).map(|(row, l)| max(row) - l).collect();
    let peaks: Vec<f64> = (0..ratios.rows())
        .map(|j| {
            let scaled = ratios.row(j).iter().map(|r| (r - lo[j]) / span[j]);
            let left = scaled.clone().filter(|v| *v < 0.03).count() as f64 / n as f64;
            let right = scaled.filter(|v| *v > 0.97).count() as f64 / n as f64;
            if right < left { right } else { left }
        })
        .collect();
    let j = argmax(&peaks);
    if peaks[j] < 0.07 || !span[j].is_finite() {
        return Ok(false);
    }
    let u: Vec<f64> = ratios.row(j).iter().map(|r| (r - lo[j]) / span[j]).collect();
    let center: Vec<f64> = u.iter().map(|a| 2. * a - 1.).collect();
    strip(table, &center, &vec![0.01; n], &mut |wave, v| {
        let m = bank.row(j);
        let top = max_abs(m);
        let mut weight: Vec<f64> = m.iter().map(|a| (a / top).powi(2)).collect();
        let total = pairwise_sum(&weight);
        for w in &mut weight {
            *w /= total;
        }
        let mean_v = dot(&weight, &v);
        let a: Vec<f64> = v.iter().map(|b| b - mean_v).collect();
        let aw: Vec<f64> = a.iter().zip(&weight).map(|(p, w)| p * w).collect();
        let mean_u = dot(&weight, &u);
        let slope = dot(&aw, &u.iter().map(|b| b - mean_u).collect::<Vec<_>>()) / dot(&aw, &a);
        if !slope.is_finite() || slope.abs() < 0.1 {
            return Ok(false);
        }
        let shift = dot(&weight, &u.iter().zip(&v).map(|(p, q)| p - slope * q).collect::<Vec<_>>());
        let gain = span[j] * slope;
        let mut offset = lo[j] + span[j] * shift;
        let scatter = span[j] * dot(&weight, &u.iter().zip(&v).map(|(p, q)| (p - shift - slope * q).powi(2)).collect::<Vec<_>>()).sqrt();
        if offset.abs() < py_max(1e-12 * gain.abs(), scatter) {
            offset = 0.;
        }
        let mon = mono(&table.s, &words[j]);
        sink(Mask { base: base + &(&number(offset) * &mon), amp: &number(gain) * &mon, wave: Wave::Found(wave), scale: m.iter().map(|a| gain * a).collect() })
    })
}

fn masks(table: &Table, y: &[f64], sink: &mut dyn FnMut(Mask) -> Flow) -> Flow {
    let n = y.len();
    let s = &table.s;
    let d = s.len();
    let (words, bank) = monomials(table.x, 3, None);
    let m = 1 + 2 * d * (d + 1);
    let sizes: Vec<f64> = bank.row_iter().map(|row| pairwise_sum(&row.iter().map(|a| a * a).collect::<Vec<_>>()).sqrt()).collect();
    let ones = vec![1.; n];
    let mut bypass = Expr::zero();
    let mut res = y.to_vec();
    if max_abs(y) <= 1. + 1e-8 && sink(Mask { base: Expr::zero(), amp: Expr::one(), wave: Wave::Values(y.to_vec()), scale: ones.clone() })? {
        return Ok(true);
    }
    let mut pending: Option<(Vec<f64>, Expr, Expr, Vec<f64>)> = None;
    for _ in 0..5 {
        let ratios = Mat::from_fn(m, n, |j, r| res[r] / bank[(j, r)]);
        for j in 0..m {
            let top = max_abs(ratios.row(j));
            if !(top > 0. && top.is_finite()) {
                continue;
            }
            let scale = py_round(top, 1 - top.log10().floor() as i32);
            if scale == 0. || (scale - top).abs() > 0.003 * top {
                continue;
            }
            let z: Vec<f64> = ratios.row(j).iter().map(|r| r / scale).collect();
            if max_abs(&z) > 1. + 1e-7 {
                continue;
            }
            if std(&z) > 0.18 && share(&z, |a| a.abs() > 0.94) > 0.105 {
                let amp = &number(scale) * &mono(s, &words[j]);
                let values = bank.row(j).iter().map(|a| a * scale).collect();
                if sink(Mask { base: bypass.clone(), amp, wave: Wave::Values(z), scale: values })? {
                    return Ok(true);
                }
            }
        }
        if calibrate(table, &ratios, &bank, &words, &bypass, sink)? {
            return Ok(true);
        }
        for op in 0..3 {
            let mut lo: Vec<f64> = res.iter().map(|r| r - 1.).collect();
            let mut hi: Vec<f64> = res.iter().map(|r| r + 1.).collect();
            if op == 1 {
                if min(&hi) < 0. {
                    continue;
                }
                for (l, h) in lo.iter_mut().zip(&mut hi) {
                    let floor = if l.is_nan() || *l > 0. { *l } else { 0. };
                    *l = floor * floor;
                    *h *= *h;
                }
            }
            if op == 2 {
                for (l, h) in lo.iter_mut().zip(&mut hi) {
                    *l = l.exp();
                    *h = h.exp();
                }
            }
            for j in 0..m {
                let row = bank.row(j);
                let (mut lower, mut upper) = (f64::NEG_INFINITY, f64::INFINITY);
                for r in 0..n {
                    let (u, v) = (lo[r] / row[r], hi[r] / row[r]);
                    if u.is_nan() || v.is_nan() {
                        (lower, upper) = (f64::NAN, f64::NAN);
                        break;
                    }
                    lower = lower.max(u.min(v));
                    upper = upper.min(u.max(v));
                }
                if !(lower <= upper && upper - lower < 0.015 * lower.abs()) {
                    continue;
                }
                let middle = 0.5 * (lower + upper);
                let Some(c) = (0..6).map(|decimals| py_round(middle, decimals)).find(|c| lower <= *c && *c <= upper && *c != 0.) else { continue };
                let mut f = &number(c) * &mono(s, &words[j]);
                let mut b: Vec<f64> = row.iter().map(|a| c * a).collect();
                if op == 1 {
                    f = f.sqrt();
                    b.iter_mut().for_each(|a| *a = a.sqrt());
                }
                if op == 2 {
                    f = f.log();
                    b.iter_mut().for_each(|a| *a = a.ln());
                }
                let z: Vec<f64> = res.iter().zip(&b).map(|(r, a)| r - a).collect();
                if max_abs(&z) < 1. + 1e-8 && std(&z) > 0.18 && sink(Mask { base: &bypass + &f, amp: Expr::one(), wave: Wave::Values(z), scale: ones.clone() })?
                {
                    return Ok(true);
                }
            }
        }
        let support: Vec<f64> = (1..m)
            .map(|j| {
                let row = bank.row(j);
                let excess: Vec<f64> = res.iter().zip(row).map(|(r, a)| r.abs() - a.abs()).collect();
                if max(&excess) < 1. { share(&excess, |e| e > 0.) } else { 0. }
            })
            .collect();
        if max(&support) > 0.05 {
            let j = argmax(&support) + 1;
            if std(ratios.row(j)) > 0.2 {
                pending = Some((res.clone(), bypass.clone(), mono(s, &words[j]), bank.row(j).to_vec()));
            }
        }
        let score: Vec<f64> = bank
            .row_iter()
            .zip(&sizes)
            .map(|(row, size)| {
                let v = dot(row, &res).abs() / size;
                if v.is_finite() { v } else { 0. }
            })
            .collect();
        let j = argmax(&score);
        if score[j] < 0.45 * norm(&res) {
            break;
        }
        let coeff = dot(bank.row(j), &res) / sizes[j].powf(2.);
        if !coeff.is_finite() {
            return Err(PhaseError::not_finite(coeff));
        }
        let mut w = coeff.round_ties_even();
        if w == 0. || (w - coeff).abs() > 0.18 * w.abs() {
            w = py_round(coeff, 2);
            if w == 0. || (w - coeff).abs() > 1e-3 * w.abs() {
                break;
            }
        }
        for (r, a) in res.iter_mut().zip(bank.row(j)) {
            *r -= w * a;
        }
        bypass = &bypass + &(&number(w) * &mono(s, &words[j]));
    }
    for (expr, b) in &table.seeds {
        let z: Vec<f64> = y.iter().zip(b).map(|(a, b)| a - b).collect();
        if max_abs(&z) <= 1. + 1e-8 && std(&z) > 0.18 && sink(Mask { base: expr.clone(), amp: Expr::one(), wave: Wave::Values(z), scale: ones.clone() })? {
            return Ok(true);
        }
    }
    if let Some((res, base, amp, m)) = pending {
        return overlap(table, &res, &base, &amp, &m, sink);
    }
    Ok(false)
}

fn solve(x: &Mat, y: &[f64], seeds: &[Expr], inner: bool) -> Result<Vec<Expr>, PhaseError> {
    let (n, d) = x.shape();
    if n != y.len() || y.len() < 16 || ptp(y) == 0. || d == 0 {
        return Ok(Vec::new());
    }
    let mut table = Table { x, cols: Columns::new(x), s: Expr::inputs(d), seeds: Vec::new() };
    for expr in seeds {
        if table.seeds.len() == 4 {
            break;
        }
        if expr.is_constant() || preorder_count(expr, 70) >= 70 {
            continue;
        }
        if let Some(v) = table.replay(expr) {
            table.seeds.push((expr.clone(), v));
        }
    }
    let table = &table;
    let mut best: Vec<(f64, Expr)> = Vec::new();
    let mut tried: Vec<(Expr, Expr)> = Vec::new();
    let mut exact: Option<Expr> = None;
    let mut consider = |mask: Mask| -> Flow {
        let key = (mask.base.clone(), mask.amp.clone());
        if tried.contains(&key) {
            return Ok(false);
        }
        tried.push(key);
        let noise: Vec<f64> = y.iter().zip(&mask.scale).map(|(a, s)| 4. * f64::EPSILON * (1. + (a / s).abs())).collect();
        let mut seen: Vec<Expr> = Vec::new();
        let mut check = |wave: Expr| -> bool {
            if seen.contains(&wave) {
                return false;
            }
            seen.push(wave.clone());
            let expr = &mask.base + &(&mask.amp * &wave);
            let Some(v) = table.replay(&expr) else { return false };
            let error: Vec<f64> = y.iter().zip(&v).zip(&mask.scale).map(|((a, b), s)| (a - b) / s).collect();
            if error.iter().zip(&noise).all(|(e, level)| {
                let floor = 4. * level;
                e.abs() < if floor.is_nan() || floor > 5e-10 { floor } else { 5e-10 }
            }) {
                exact = Some(expr);
                return true;
            }
            let spread = mean(&error.iter().map(|e| e * e).collect::<Vec<_>>());
            if share(&error, |e| e.abs() < 1e-10) > 0.8 && spread < 0.15 {
                best.push((spread, expr));
            }
            false
        };
        let stopped = match &mask.wave {
            Wave::Found(wave) => check(wave.clone()),
            Wave::Values(z) => charts(table, z, &noise, &mut check)?,
        };
        Ok(stopped || !best.is_empty() || tried.len() >= 3)
    };
    if inner {
        consider(Mask { base: Expr::zero(), amp: Expr::one(), wave: Wave::Values(y.to_vec()), scale: vec![1.; n] })?;
    } else {
        masks(table, y, &mut consider)?;
    }
    if let Some(expr) = exact {
        return Ok(vec![expr]);
    }
    best.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(best.into_iter().take(6).map(|(_, e)| e).collect())
}

pub fn solve_inner(x: &Mat, z: &[f64], seeds: &[Expr]) -> Result<Vec<Expr>, PhaseError> {
    if z.is_empty() || max_abs(z) > 1. + 1e-7 {
        return Ok(Vec::new());
    }
    if max(z) <= 1e-9 && min(z) < -1e-8 {
        let flipped: Vec<f64> = z.iter().map(|v| -v).collect();
        return Ok(solve(x, &flipped, seeds, true)?.iter().map(|e| -e).collect());
    }
    solve(x, z, seeds, true)
}

pub fn propose(x: &Mat, y: &[f64], seeds: &[Expr]) -> Result<Vec<Expr>, PhaseError> {
    solve(x, y, seeds, false)
}
