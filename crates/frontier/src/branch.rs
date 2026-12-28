use std::cmp::Ordering;
use std::collections::HashSet;

use eqfind_core::linalg::{all_finite, lstsq, max_abs, mean, median, pairwise_sum, qr};
use eqfind_core::{Columns, Expr, Fun, Mat};
use eqfind_native::preimage::{Options, Signature, contexts, signature};
use eqfind_phase::phase_solve::{mono, monomials};
use eqfind_phase::similarity::number;
use eqfind_pursuit::{Library, terms};

use crate::demand::{HOLE, valid};
use crate::ordered::{Task, ordered};
use crate::solvers::{project, refine, singular, solve_inner};
use crate::support::{all_nonzero, amax, amin, bypasses, maximum, norm, py_max, sign};
use crate::{Error, unwrap};

type Sink<'a> = dyn FnMut(Expr) -> bool + Send + 'a;

type Link = (fn(f64) -> f64, fn(&Expr) -> Expr);

struct Branch {
    ratio: f64,
    kind: &'static str,
    target: Vec<f64>,
    frame: Expr,
}

struct Scales {
    pairs: Vec<(usize, usize, f64, f64)>,
    shifts: Vec<Vec<f64>>,
    units: Vec<Vec<f64>>,
    names: Vec<Expr>,
}

fn scales(x: &Mat, s: &[Expr]) -> Scales {
    let (n, d) = x.shape();
    let mut units: Vec<Vec<f64>> = Vec::with_capacity(1 + 2 * d);
    units.push(vec![1.; n]);
    units.extend((0..d).map(|j| x.col(j)));
    let pairs = bypasses(d);
    let shifts = pairs.iter().map(|&(i, j, a, b)| units[i].iter().zip(&units[j]).map(|(u, v)| a * u + b * v).collect()).collect();
    units.extend((0..d).map(|j| x.col_iter(j).map(|v| 1. / v).collect()));
    let names = std::iter::once(Expr::one()).chain(s.iter().cloned()).chain(s.iter().map(Expr::recip)).collect();
    Scales { pairs, shifts, units, names }
}

fn incidence(z: &[f64], frame: &Expr, scales: &Scales, out: &mut Vec<Branch>) {
    let hole: &Expr = &HOLE;
    let mut charts: Vec<(Vec<f64>, Expr)> = vec![(z.to_vec(), hole.clone())];
    if max_abs(z) < 38. {
        charts.push((z.iter().map(|v| v.exp()).collect(), hole.log()));
    }
    let (lo, hi) = (amin(z), amax(z));
    if lo >= 0. || hi <= 0. {
        let root = if lo >= 0. { hole.sqrt() } else { -hole.sqrt() };
        charts.push((z.iter().map(|v| v * v).collect(), root));
    }
    let n = z.len();
    let mut v = vec![0.; n];
    let mut r = vec![0.; n];
    for (t, link) in &charts {
        for (h, name) in scales.units.iter().zip(&scales.names) {
            for ((v, t), h) in v.iter_mut().zip(t).zip(h) {
                *v = t * h;
            }
            if !valid(&v) {
                continue;
            }
            let size = norm(&v);
            for (k, shift) in scales.shifts.iter().enumerate() {
                for ((r, v), s) in r.iter_mut().zip(&v).zip(shift) {
                    *r = v - s;
                }
                let (lo, hi) = (amin(&r), amax(&r));
                let peak = maximum(hi, -lo);
                let cone = lo > 0. || hi < 0.;
                let wave = peak <= 1. + 1e-8 && peak > 0.975 && hi - lo > 0.55;
                if !(cone || wave) {
                    continue;
                }
                let ratio = norm(&r) / size;
                if !(1e-10 < ratio && ratio < 0.94) || !valid(&r) {
                    continue;
                }
                let (i, j, a, b) = scales.pairs[k];
                let bypass = Expr::int(a as i128) * &scales.names[i] + Expr::int(b as i128) * &scales.names[j];
                let inner = link.subs(hole, &((hole + bypass) / name));
                out.push(Branch { ratio, kind: if wave { "wave" } else { "cone" }, target: r.clone(), frame: frame.subs(hole, &inner) });
            }
        }
    }
}

fn snaps(lib: &Library, z: &[f64], frame: &Expr, out: &mut Vec<Branch>) {
    let hole: &Expr = &HOLE;
    let size = norm(z);
    for prefix in lib.pursuit(&Mat::from_rows(&[z]), 4, None) {
        if prefix.loss[0] > 0.25 {
            continue;
        }
        let ids = &prefix.ix[0];
        let snap: Vec<f64> = prefix.coef[0]
            .iter()
            .map(|&c| {
                let integer = c.round_ties_even();
                let root = sign(c) * (c * c).round_ties_even().sqrt();
                let snap = if (c - integer).abs() < 0.08 { integer } else { root };
                if (c - snap).abs() > 0.045 || snap.abs() > 9. { 0. } else { snap }
            })
            .collect();
        if snap[snap.len() - 1] == 0. {
            continue;
        }
        let r: Vec<f64> = (0..z.len()).map(|i| z[i] - ids.iter().zip(&snap).map(|(&id, c)| c * lib.bank[(id, i)]).sum::<f64>()).collect();
        let ratio = norm(&r) / size;
        if !(1e-10 < ratio && ratio < 0.45) || !valid(&r) {
            continue;
        }
        let terms = terms(ids, &snap, 0.);
        let f = frame.subs(hole, &(hole + lib.linear_expr(&terms)));
        let radical = snap.iter().any(|s| *s != s.round_ties_even());
        let inverse: Option<Vec<f64>> = (terms.len() > 1 && all_nonzero(&r)).then(|| r.iter().map(|v| 1. / v).collect());
        let turned = inverse.filter(|t| valid(t)).map(|t| Branch { ratio, kind: "reciprocal", target: t, frame: f.subs(hole, &hole.recip()) });
        if radical {
            out.push(Branch { ratio, kind: "radical", target: r, frame: f });
        }
        out.extend(turned);
    }
}

fn demands(x: &Mat, y: &[f64], s: &[Expr]) -> Vec<Branch> {
    let scales = scales(x, s);
    let lib = Library::new(x, &[]);
    if lib.extras.is_empty() {
        return Vec::new();
    }
    let hole: &Expr = &HOLE;
    let mut branches: Vec<Branch> = Vec::new();
    for path in contexts(x, y, &[], &[], Options::default()).iter().take(4) {
        let frame = path.lift(hole);
        if path.steps.len() > 1 && frame.has_fun(Fun::Exp) {
            let ratio = 0.05 + 0.005 * frame.count_ops() as f64;
            branches.push(Branch { ratio, kind: "product", target: path.target.clone(), frame: frame.clone() });
        }
        incidence(&path.target, &frame, &scales, &mut branches);
        snaps(&lib, &path.target, &frame, &mut branches);
    }
    incidence(y, hole, &scales, &mut branches);
    snaps(&lib, y, hole, &mut branches);
    branches.sort_by(|a, b| a.ratio.partial_cmp(&b.ratio).unwrap_or(Ordering::Equal));
    let mut seen: HashSet<Option<Signature>> = HashSet::new();
    let mut count: Vec<(&'static str, usize)> = Vec::new();
    branches.retain(|branch| {
        let used = count.iter().position(|(kind, _)| *kind == branch.kind);
        if used.is_some_and(|at| count[at].1 >= 2) || !seen.insert(signature(&branch.target)) {
            return false;
        }
        match used {
            Some(at) => count[at].1 += 1,
            None => count.push((branch.kind, 1)),
        }
        true
    });
    branches
}

fn radicand(x: &Mat, t: &[f64], s: &[Expr], sink: &mut Sink) -> Result<bool, Error> {
    let (n, d) = x.shape();
    let (words, scale) = monomials(x, 2, None);
    if !scale.is_finite() || max_abs(t) > 1e45 {
        return Ok(false);
    }
    let design = Mat::from_fn(n, d + 1, |i, j| if j == 0 { 1. } else { x[(i, j - 1)] });
    let (q, _) = qr(&design);
    enum Atom {
        Word(usize),
        Pair { i: usize, j: usize, side: i128, shift: i128, kind: usize },
    }
    let kinds: [Link; 3] = [(f64::ln, Expr::log), (f64::sqrt, Expr::sqrt), (f64::recip, Expr::recip)];
    let mut atoms: Vec<Vec<f64>> = (1..words.len()).map(|w| scale.row(w).to_vec()).collect();
    let mut names: Vec<Atom> = (1..words.len()).map(Atom::Word).collect();
    for i in 0..d {
        for j in 0..d {
            if i == j {
                continue;
            }
            for side in [-1, 1] {
                if side == 1 && j > i {
                    continue;
                }
                for shift in [-1, 0, 1] {
                    let a: Vec<f64> = (0..n).map(|r| x[(r, i)] + side as f64 * x[(r, j)] + shift as f64).collect();
                    for (kind, (op, _)) in kinds.iter().enumerate() {
                        let v: Vec<f64> = a.iter().map(|u| op(*u)).collect();
                        if all_finite(&v) {
                            atoms.push(v);
                            names.push(Atom::Pair { i, j, side, shift, kind });
                        }
                    }
                }
            }
        }
    }
    let name = |atom: &Atom| match *atom {
        Atom::Word(w) => mono(s, &words[w]),
        Atom::Pair { i, j, side, shift, kind } => kinds[kind].1(&(&s[i] + Expr::int(side) * &s[j] + Expr::int(shift))),
    };
    let squares: Vec<f64> = t.iter().map(|v| v * v).collect();
    let quotient = |a: &Mat| -> Mat {
        let mut scratch = Vec::with_capacity(n);
        let whole: Vec<f64> = (0..a.cols())
            .map(|j| {
                scratch.clear();
                scratch.extend(a.col_iter(j).map(|v| v * v));
                pairwise_sum(&scratch).sqrt()
            })
            .collect();
        let projected = q.matmul(&q.t_matmul(a));
        let mut r = Mat::from_fn(n, a.cols(), |i, j| a[(i, j)] - projected[(i, j)]);
        let size = r.col_norms();
        for i in 0..n {
            for (j, v) in r.row_mut(i).iter_mut().enumerate() {
                *v /= if size[j] > 1e-10 * whole[j] { size[j] } else { f64::INFINITY };
            }
        }
        r
    };
    let v = Mat::from_fn(n, words.len(), |i, k| scale[(k, i)] * squares[i]);
    let matched = quotient(&Mat::from_cols(&atoms)).t_matmul(&quotient(&v));
    let positive = amin(t) > 0.;
    for j in 0..atoms.len() {
        for k in 0..words.len() {
            if !(matched[(j, k)].abs() > 1. - 1e-10) {
                continue;
            }
            let a = Mat::from_fn(n, d + 2, |i, c| if c <= d { design[(i, c)] } else { atoms[j][i] });
            let target = v.col(k);
            let c = lstsq(&a, &target, None)?.x;
            let miss: Vec<f64> = a.matvec(&c).iter().zip(&target).map(|(p, t)| p - t).collect();
            if norm(&miss) > 1e-8 * norm(&target) {
                continue;
            }
            let basis = std::iter::once(Expr::one()).chain(s.iter().cloned()).chain(std::iter::once(name(&names[j])));
            let mut expr = Expr::zero();
            for (q, h) in c.iter().zip(basis) {
                if q.abs() > 1e-12 {
                    expr = expr + number(*q, 1e-12)? * h;
                }
            }
            let root = (expr / mono(s, &words[k])).sqrt();
            if sink(if positive { root } else { -root }) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

struct Batch {
    found: Vec<Expr>,
    failure: Option<Error>,
}

impl Batch {
    fn lifted(frame: &Expr, answers: Result<Vec<Expr>, Error>) -> Batch {
        match answers {
            Ok(answers) => Batch { found: answers.iter().map(|h| frame.subs(&HOLE, h)).collect(), failure: None },
            Err(e) => Batch { found: Vec::new(), failure: Some(e) },
        }
    }
}

fn answers(x: &Mat, y: &[f64], s: &[Expr], sink: &mut Sink) -> Result<bool, Error> {
    let hole: &Expr = &HOLE;
    let demands = demands(x, y, s);
    let mut restart: Vec<(Vec<f64>, Expr, bool)> = Vec::new();
    let mut tasks: Vec<Task<Batch>> = Vec::new();
    for Branch { kind, target: t, frame, .. } in &demands {
        match *kind {
            "wave" => tasks.push(Box::new(move || Batch::lifted(frame, solve_inner(x, t, &[]).map_err(Error::from)))),
            "cone" => {
                tasks.push(Box::new(move || {
                    let mut found = Vec::new();
                    let failure = radicand(x, t, s, &mut |h| {
                        found.push(frame.subs(hole, &h));
                        false
                    })
                    .err();
                    Batch { found, failure }
                }));
                tasks.push(Box::new(move || {
                    let solve = || -> Result<Vec<Expr>, Error> {
                        let found = singular(x, t, &[], false)?;
                        if found.is_empty() { Ok(project(x, t, &[])?) } else { Ok(found) }
                    };
                    Batch::lifted(frame, solve())
                }));
                if frame.has_fun(Fun::Log) {
                    let root = if amin(t) > 0. { hole.sqrt() } else { -hole.sqrt() };
                    restart.push((t.iter().map(|v| v * v).collect(), frame.subs(hole, &root), false));
                }
            }
            "radical" => tasks.push(Box::new(move || Batch::lifted(frame, project(x, t, &[]).map_err(Error::from)))),
            _ => restart.push((t.clone(), frame.clone(), *kind == "reciprocal")),
        }
    }
    restart.truncate(2);
    for (t, lift, warm) in &restart {
        let peak = max_abs(t);
        if !(1e-50 < peak && peak < 1e50) {
            continue;
        }
        tasks.push(Box::new(move || {
            let restart = || -> Result<Vec<Expr>, Error> {
                let seeds = if *warm { project(x, t, &[])? } else { Vec::new() };
                Ok(refine(x, t, &seeds, if *warm { 7119 } else { 1639 }, 1)?)
            };
            Batch::lifted(lift, restart())
        }));
    }
    let outcome = ordered(tasks, |_, batch: Batch| {
        if batch.found.into_iter().any(&mut *sink) {
            return Some(Ok(()));
        }
        batch.failure.map(Err)
    });
    outcome.transpose().map(|accepted| accepted.is_some())
}

fn propose(x: &Mat, y: &[f64]) -> Result<Vec<Expr>, Error> {
    let d = x.cols();
    if y.len() < 96 || !(1..=8).contains(&d) || !valid(y) || max_abs(y) > 1e50 {
        return Ok(Vec::new());
    }
    let wave = unwrap::propose(x, y)?;
    if !wave.is_empty() {
        return Ok(wave);
    }
    let s = Expr::inputs(d);
    let center = mean(y);
    let spread = norm(&y.iter().map(|v| v - center).collect::<Vec<f64>>());
    let cols = Columns::new(x);
    let mut found = None;
    answers(x, y, &s, &mut |expr| {
        if expr.has_special() {
            return false;
        }
        let miss: Vec<f64> = cols.eval(&expr).iter().zip(y).map(|(v, t)| v - t).collect();
        if norm(&miss) < 1e-9 * spread {
            found = Some(expr);
        }
        found.is_some()
    })?;
    Ok(found.into_iter().collect())
}

pub(crate) fn recover(x: &Mat, y: &[f64]) -> Result<Option<Expr>, Error> {
    let Some(expr) = propose(x, y)?.into_iter().next() else { return Ok(None) };
    let delta: Vec<f64> = Columns::new(x).eval(&expr).iter().zip(y).map(|(p, t)| p - t).collect();
    let magnitude: Vec<f64> = y.iter().map(|v| v.abs()).collect();
    let floor = py_max(median(&magnitude), 1e-12 * max_abs(y));
    let scale: Vec<f64> = magnitude.iter().map(|m| maximum(*m, floor)).collect();
    let center = mean(y);
    let spread: Vec<f64> = y.iter().map(|v| v - center).collect();
    let relative: Vec<f64> = delta.iter().zip(&scale).map(|(e, s)| e / s).collect();
    let unit: Vec<f64> = y.iter().zip(&scale).map(|(v, s)| v / s).collect();
    let replays = norm(&delta) < 1e-9 * norm(&spread) && norm(&relative) < 1e-7 * norm(&unit);
    Ok(replays.then_some(expr))
}
