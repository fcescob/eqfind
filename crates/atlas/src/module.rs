use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use eqfind_core::constants::coefficient;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{argmax, argmin, dot, lstsq_gelsy, mean, median, norm, qr, qr_complete, qr_r, std};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_leaf::numpy::atanh;
use eqfind_npyrand::Generator;

use crate::support::{argsort, max, maximum, min, sign};

struct Layout {
    words: Vec<Vec<usize>>,
    quadratic: usize,
    blocks: Vec<(Vec<usize>, Vec<usize>, Vec<usize>)>,
    stems: Vec<Vec<usize>>,
    ladders: Vec<Vec<usize>>,
}

fn sorted_with(word: &[usize], extra: usize) -> Vec<usize> {
    let mut w = word.to_vec();
    w.push(extra);
    w.sort_unstable();
    w
}

fn build_layout(d: usize, letters: usize) -> Layout {
    let mut terms: Vec<Vec<usize>> = vec![Vec::new()];
    terms.extend((0..d).map(|i| vec![i]));
    let mut pairs = combinations_with_replacement(d, 2);
    if letters > 1 {
        pairs.sort_by_key(|w| !(w[0] != w[1] && w[1] < letters));
    }
    terms.extend(pairs);
    let quadratic = terms.len();
    let focus = if letters > 0 { letters } else { d };
    for i in 0..focus {
        terms.extend((3..7).map(|k| vec![i; k]));
    }
    terms.extend(combinations_with_replacement(d, 3));
    terms.extend(combinations_with_replacement(d, 4).into_iter().filter(|w| d <= 9 || w[0] < letters.max(1) || w[0] == w[2]));
    for k in [3, 4, 5] {
        for i in 0..focus {
            terms.extend((0..d).filter(|&j| j != i).map(|j| sorted_with(&vec![i; k], j)));
        }
    }
    let mut index: HashMap<Vec<usize>, usize> = HashMap::new();
    let mut words = Vec::new();
    for w in terms {
        if !index.contains_key(&w) {
            index.insert(w.clone(), words.len());
            words.push(w);
        }
    }
    let blocks = (2..7)
        .map(|k| {
            let ids: Vec<usize> = (0..words.len()).filter(|&j| words[j].len() == k).collect();
            let left = ids.iter().map(|&j| index[&words[j][..k - 1]]).collect();
            let right = ids.iter().map(|&j| words[j][k - 1]).collect();
            (ids, left, right)
        })
        .collect();
    let stems = words[d + 1..quadratic].iter().map(|w| std::iter::once(index[w]).chain((0..d).map(|i| index[&sorted_with(w, i)])).collect()).collect();
    let mut ladders = Vec::new();
    for i in 0..focus {
        for j in (0..d).filter(|&j| j != i) {
            let mut row: Vec<usize> = (3..7).map(|k| index[&vec![i; k]]).collect();
            row.extend((2..6).map(|k| index[&sorted_with(&vec![i; k], j)]));
            ladders.push(row);
        }
    }
    Layout { words, quadratic, blocks, stems, ladders }
}

fn layout(d: usize, letters: usize) -> Arc<Layout> {
    type Cache = Mutex<HashMap<(usize, usize), Arc<Layout>>>;
    static CACHE: LazyLock<Cache> = LazyLock::new(|| Mutex::new(HashMap::new()));
    let mut cache = CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    cache.entry((d, letters)).or_insert_with(|| Arc::new(build_layout(d, letters))).clone()
}

fn module(layout: &Layout, d: usize, letters: usize, n: usize) -> Option<(Vec<usize>, Vec<usize>)> {
    let words = &layout.words;
    let quadratic = layout.quadratic;
    let context: Vec<usize> = (0..quadratic).filter(|&j| words[j].is_empty() || words[j][0] >= letters).collect();
    let width = n as isize - context.len() as isize - 8;
    let linear: Vec<usize> = (0..words.len())
        .filter(|&j| {
            let w = &words[j];
            w.len() <= 1 || (w.len() <= 3 && w[0] < letters && letters <= w[1])
        })
        .collect();
    if linear.len() as isize > width || (linear[linear.len() - 1] as isize) < n as isize - quadratic as isize - 18 {
        return None;
    }
    let mut all = linear;
    all.extend(context.iter().copied().filter(|&j| j > d));
    all.extend((d + 1..quadratic).filter(|&j| words[j][1] < letters));
    all.truncate(width as usize);
    all.sort_unstable();
    Some((all, context))
}

fn bank(x: &Mat, layout: &Layout) -> Mat {
    let (d, n) = x.shape();
    let mut values = Mat::zeros(layout.words.len(), n);
    values.row_mut(0).fill(1.);
    for i in 0..d {
        values.row_mut(i + 1).copy_from_slice(x.row(i));
    }
    for (ids, left, right) in &layout.blocks {
        for ((&id, &l), &r) in ids.iter().zip(left).zip(right) {
            let (head, tail) = values.as_mut_slice().split_at_mut(id * n);
            let (src, dst) = (&head[l * n..(l + 1) * n], &mut tail[..n]);
            for ((o, &a), &b) in dst.iter_mut().zip(src).zip(x.row(r)) {
                *o = a * b;
            }
        }
    }
    values
}

fn squared(a: &Mat) -> Vec<f64> {
    a.row_iter().map(|r| dot(r, r)).collect()
}

fn flag(bank: &Mat, rows: &[usize], complete: bool) -> (Mat, Vec<usize>) {
    let n = bank.cols();
    let length: Vec<f64> = rows.iter().map(|&r| dot(bank.row(r), bank.row(r)).sqrt()).collect();
    let mut ids: Vec<usize> = (0..rows.len()).filter(|&k| length[k] > 0.).collect();
    let design = |ids: &[usize]| Mat::from_fn(n, ids.len(), |i, j| bank[(rows[ids[j]], i)] / length[ids[j]]);
    let factor = |a: &Mat| if complete { qr_complete(a) } else { qr(a) };
    let (mut u, r) = factor(&design(&ids));
    let independent: Vec<bool> = (0..ids.len().min(r.rows())).map(|j| r[(j, j)].abs() > 3e-12).collect();
    if !independent.iter().all(|&ok| ok) {
        ids = ids.iter().zip(&independent).filter(|(_, ok)| **ok).map(|(&k, _)| k).collect();
        u = factor(&design(&ids)).0;
    }
    (u, ids.into_iter().map(|k| rows[k]).collect())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Link {
    Identity,
    Square(bool),
    Root(bool),
    Log(bool),
    Reciprocal,
    CubeRoot,
    Cube,
    Exp,
    Sinh,
    Log1p,
    Atanh,
    Logit,
    Asin,
    AcosSquared,
    Tan,
    Sin,
    Cos,
    Asinh,
}

impl Link {
    fn inverse(self, t: &Expr) -> Expr {
        let signed = |positive: bool, e: Expr| if positive { e } else { -e };
        match self {
            Link::Identity => t.clone(),
            Link::Square(positive) => signed(positive, t.sqrt()),
            Link::Root(positive) => signed(positive, t.powi(2)),
            Link::Log(positive) => signed(positive, t.exp()),
            Link::Reciprocal => t.recip(),
            Link::CubeRoot => t.powi(3),
            Link::Cube => &t.sign() * &t.abs().powr(1, 3),
            Link::Exp => t.log(),
            Link::Sinh => t.asinh(),
            Link::Log1p => &t.exp() - 1,
            Link::Atanh => t.tanh(),
            Link::Logit => (1 + &(-t).exp()).recip(),
            Link::Asin => t.sin(),
            Link::AcosSquared => t.sqrt().cos(),
            Link::Tan => t.atan(),
            Link::Sin => t.asin(),
            Link::Cos => t.acos(),
            Link::Asinh => t.sinh(),
        }
    }
}

fn links(y: &[f64]) -> Vec<(Vec<f64>, Link)> {
    let (lo, hi) = (min(y), max(y));
    let map = |f: &dyn Fn(f64) -> f64| -> Vec<f64> { y.iter().map(|&v| f(v)).collect() };
    let nonzero = y.iter().all(|v| *v != 0.);
    let mut out = vec![(y.to_vec(), Link::Identity)];
    if lo >= 0. || hi <= 0. {
        let positive = lo >= 0.;
        out.push((map(&|v| v * v), Link::Square(positive)));
        out.push((map(&|v| v.abs().sqrt()), Link::Root(positive)));
        if nonzero {
            out.push((map(&|v| v.abs().ln()), Link::Log(positive)));
        }
    }
    if nonzero {
        out.push((map(&|v| 1. / v), Link::Reciprocal));
    }
    out.push((map(&f64::cbrt), Link::CubeRoot));
    out.push((map(&|v| v * v * v), Link::Cube));
    if hi - lo < 40. && -600. < lo && hi < 600. {
        out.push((map(&f64::exp), Link::Exp));
        out.push((map(&f64::sinh), Link::Sinh));
    }
    if lo > -1. {
        out.push((map(&f64::ln_1p), Link::Log1p));
    }
    if -1. < lo && hi < 1. {
        out.push((map(&atanh), Link::Atanh));
        if lo > 0. {
            out.push((map(&|v| (v / (1. - v)).ln()), Link::Logit));
        }
    }
    if -1. <= lo && hi <= 1. {
        out.push((map(&f64::asin), Link::Asin));
        out.push((map(&|v| v.acos() * v.acos()), Link::AcosSquared));
    }
    let quarter = std::f64::consts::FRAC_PI_2;
    if -quarter < lo && hi < quarter {
        out.push((map(&f64::tan), Link::Tan));
        out.push((map(&f64::sin), Link::Sin));
    }
    if 0. <= lo && hi <= std::f64::consts::PI {
        out.push((map(&f64::cos), Link::Cos));
    }
    out.push((map(&f64::asinh), Link::Asinh));
    out
}

fn number(c: f64) -> Expr {
    match coefficient(c) {
        Some(exact) if (exact.to_f64() - c).abs() <= 1e-11 * c.abs() => exact,
        _ => Expr::float(c),
    }
}

struct Replay<'a> {
    columns: Columns,
    y: &'a [f64],
    unit: f64,
    spread: f64,
}

impl<'a> Replay<'a> {
    fn new(x: &Mat, y: &'a [f64]) -> Replay<'a> {
        let unit = max(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
        let spread = std(&y.iter().map(|v| v / unit).collect::<Vec<_>>());
        Replay { columns: Columns::new(x), y, unit, spread }
    }

    fn accepts(&self, expr: &Expr) -> bool {
        if expr.has_special() {
            return false;
        }
        let value = self.columns.eval(expr);
        if !value.iter().all(|v| v.is_finite()) {
            return false;
        }
        value.iter().zip(self.y).all(|(&v, &y)| {
            let actual = y / self.unit;
            let tolerance = 2e-8 * actual.abs().min(self.spread) + 2e-11 * self.spread;
            (v.is_sign_negative() == y.is_sign_negative() || y == 0.) && (v / self.unit - actual).abs() <= tolerance
        })
    }
}

fn solve(design: &Mat, pivot: usize) -> Option<Vec<f64>> {
    let (terms, n) = design.shape();
    let free: Vec<usize> = (0..terms).filter(|&k| k != pivot).collect();
    let a = Mat::from_fn(n, free.len(), |i, j| design[(free[j], i)]);
    let rhs: Vec<f64> = design.row(pivot).iter().map(|v| -v).collect();
    let fit = lstsq_gelsy(&a, &rhs, Some(1e-13)).ok()?;
    let mut beta = vec![1.; terms];
    for (&k, &v) in free.iter().zip(&fit.x) {
        beta[k] = v;
    }
    Some(beta)
}

fn combine(coeff: &[f64], rows: &Mat) -> Vec<f64> {
    rows.tmatvec(coeff)
}

struct Relation {
    left: Vec<usize>,
    right: Vec<usize>,
    a: Vec<f64>,
    b: Vec<f64>,
}

fn fit(bank: &Mat, z: &[f64], p: &[usize], q: &[usize], pivot: usize, sink: &mut dyn FnMut(Relation) -> bool) -> bool {
    let n = z.len();
    let terms = p.len() + q.len();
    let mut design = Mat::zeros(terms, n);
    for (k, &word) in p.iter().enumerate() {
        design.row_mut(k).copy_from_slice(bank.row(word));
    }
    for (k, &word) in q.iter().enumerate() {
        for ((dst, &v), &zi) in design.row_mut(p.len() + k).iter_mut().zip(bank.row(word)).zip(z) {
            *dst = -v * zi;
        }
    }
    let scale: Vec<f64> = squared(&design).iter().map(|v| v.sqrt()).collect();
    if !scale.iter().all(|s| *s > 0.) {
        return false;
    }
    for (k, &s) in scale.iter().enumerate() {
        design.row_mut(k).iter_mut().for_each(|v| *v /= s);
    }
    let Some(beta) = solve(&design, pivot) else { return false };
    let order = argsort(&beta.iter().map(|v| -v.abs()).collect::<Vec<_>>());
    let size: Vec<f64> = order.iter().map(|&k| beta[k].abs()).collect();
    let limit = 64.min(n / 2).min(size.len());
    let gaps: Vec<f64> = (0..limit).map(|k| size[k] / maximum(size.get(k + 1).copied().unwrap_or(0.), size[0] * 1e-15)).collect();
    let mut counts = vec![
        if gaps.is_empty() { 1 } else { 1 + argmax(&gaps) },
        size.iter().filter(|s| **s > size[0] * 1e-9).count(),
        size.iter().filter(|s| **s > size[0] * 1e-13).count(),
    ];
    counts.sort_unstable();
    counts.dedup();
    for count in counts {
        if !(2..=limit).contains(&count) {
            continue;
        }
        let ids = &order[..count];
        let den: Vec<bool> = ids.iter().map(|&k| k >= p.len()).collect();
        let Some(first) = den.iter().position(|&d| d) else { continue };
        if den.iter().all(|&d| d) {
            continue;
        }
        let selected = design.select_rows(ids);
        let Some(mut coeff) = solve(&selected, first) else { continue };
        let residual = norm(&combine(&coeff, &selected));
        if residual > 2e-14 * norm(&coeff) {
            continue;
        }
        let masked: Vec<f64> = coeff.iter().zip(&den).map(|(&c, &d)| if d { c } else { 0. }).collect();
        if residual > 5e-13 * norm(&combine(&masked, &selected)) {
            continue;
        }
        if count > 6 {
            let mut weighted = selected.clone();
            for k in 0..count {
                weighted.row_mut(k).iter_mut().step_by(2).for_each(|v| *v *= 0.125);
            }
            let Some(other) = solve(&weighted, first) else { continue };
            let change: Vec<f64> = other.iter().zip(&coeff).map(|(a, b)| a - b).collect();
            if norm(&change) > 1e-5 * norm(&coeff) {
                continue;
            }
        }
        for (c, &k) in coeff.iter_mut().zip(ids) {
            *c /= scale[k];
        }
        let mut relation = Relation { left: Vec::new(), right: Vec::new(), a: Vec::new(), b: Vec::new() };
        for ((&k, &c), &d) in ids.iter().zip(&coeff).zip(&den) {
            if d {
                relation.right.push(q[k - p.len()]);
                relation.b.push(c);
            } else {
                relation.left.push(p[k]);
                relation.a.push(c);
            }
        }
        let (mut top, mut bottom) = (vec![0.; n], vec![0.; n]);
        for (&word, &c) in relation.left.iter().zip(&relation.a) {
            top.iter_mut().zip(bank.row(word)).for_each(|(t, v)| *t += c * v);
        }
        for (&word, &c) in relation.right.iter().zip(&relation.b) {
            bottom.iter_mut().zip(bank.row(word)).for_each(|(t, v)| *t += c * v);
        }
        let error: Vec<f64> = top.iter().zip(&bottom).zip(z).map(|((t, b), z)| (t / b - z).abs()).collect();
        if max(&error) <= 2e-7 * std(z) && sink(relation) {
            return true;
        }
    }
    false
}

struct Decoder<'a> {
    replay: Replay<'a>,
    symbols: Vec<Expr>,
    axes: &'a [usize],
    scales: &'a [f64],
    layout: &'a Layout,
    bank: &'a Mat,
    links: Vec<(Vec<f64>, Link)>,
}

impl Decoder<'_> {
    fn recover(&self, i: usize, p: &[usize], q: &[usize], pivot: usize) -> Option<Expr> {
        let (z, link) = &self.links[i];
        let unit = max(&z.iter().map(|v| v.abs()).collect::<Vec<_>>());
        let scaled: Vec<f64> = z.iter().map(|v| v / unit).collect();
        let mut answer = None;
        fit(self.bank, &scaled, p, q, pivot, &mut |relation| {
            let Relation { left, right, a, b } = relation;
            let words = &self.layout.words;
            let ids: Vec<usize> = left.iter().chain(&right).copied().collect();
            let mut coeffs: Vec<f64> = a.iter().map(|v| v * unit).chain(b.iter().copied()).collect();
            for (c, &j) in coeffs.iter_mut().zip(&ids) {
                *c /= words[j].iter().fold(1., |s, &i| s * self.scales[i]);
            }
            let pivot = a.len() + argmin(&right.iter().map(|&v| v as f64).collect::<Vec<_>>());
            let lead = coeffs[pivot];
            coeffs.iter_mut().for_each(|c| *c /= lead);
            if !coeffs.iter().all(|c| c.is_finite()) {
                return false;
            }
            let terms: Vec<Expr> = ids.iter().map(|&j| Expr::product(words[j].iter().map(|&i| self.symbols[self.axes[i]].clone()))).collect();
            let exact: &dyn Fn(f64) -> Expr = &number;
            let float: &dyn Fn(f64) -> Expr = &Expr::float;
            for convert in [exact, float] {
                let pieces: Vec<Expr> = coeffs.iter().zip(&terms).map(|(&c, t)| &convert(c) * t).collect();
                let ratio = &Expr::sum(pieces[..a.len()].iter().cloned()) / &Expr::sum(pieces[a.len()..].iter().cloned());
                let expr = link.inverse(&ratio);
                if self.replay.accepts(&expr) {
                    answer = Some(expr);
                    return true;
                }
            }
            false
        });
        answer
    }
}

fn pivots(complement: &Mat, z: &[&[f64]], denominator: &Mat, sink: &mut dyn FnMut(usize, usize) -> bool) -> bool {
    let (n, q) = denominator.shape();
    if q == 0 {
        return false;
    }
    let mut weighted = Mat::zeros(n, q);
    for (i, zi) in z.iter().enumerate() {
        for r in 0..n {
            let w = zi[r];
            for (dst, &v) in weighted.row_mut(r).iter_mut().zip(denominator.row(r)) {
                *dst = w * v;
            }
        }
        let r = qr_r(&complement.t_matmul(&weighted));
        let dependent = (0..r.rows().min(q)).position(|j| r[(j, j)].abs() < 2e-12);
        if let Some(j) = dependent
            && sink(i, 1 + j)
        {
            return true;
        }
    }
    false
}

fn pursuit(k: &Mat, sq: &[f64], residual: &mut [f64], first: Option<Vec<f64>>) -> Option<Vec<usize>> {
    let width = k.cols();
    let mut direction: Vec<Vec<f64>> = Vec::with_capacity(10);
    let mut remaining = sq.to_vec();
    let floor: Vec<f64> = sq.iter().map(|v| v * 1e-13).collect();
    let mut selected = Vec::new();
    let mut scores = first;
    for _ in 0..10 {
        let score = scores.take().unwrap_or_else(|| k.matvec(residual).iter().zip(&remaining).map(|(c, r)| c * c / r).collect());
        let j = argmax(&score);
        if score[j] < 0.11 * dot(residual, residual) {
            return None;
        }
        let mut v = k.row(j).to_vec();
        let along: Vec<f64> = direction.iter().map(|p| dot(p, k.row(j))).collect();
        for (p, &a) in direction.iter().zip(&along) {
            for c in 0..width {
                v[c] -= p[c] * a;
            }
        }
        let size = norm(&v);
        v.iter_mut().for_each(|x| *x /= size);
        selected.push(j);
        let along = dot(residual, &v);
        residual.iter_mut().zip(&v).for_each(|(r, x)| *r -= along * x);
        if dot(residual, residual) < 1e-18 {
            return Some(selected);
        }
        for ((r, &c), &f) in remaining.iter_mut().zip(&k.matvec(&v)).zip(&floor) {
            *r -= c * c;
            if *r <= f {
                *r = f64::INFINITY;
            }
        }
        direction.push(v);
    }
    None
}

fn polynomials(h: &Mat, complement: &Mat, z: &[Vec<f64>], sink: &mut dyn FnMut(usize, Vec<usize>) -> bool) -> bool {
    let k = h.matmul(complement);
    let mut sq = squared(&k);
    for (s, hh) in sq.iter_mut().zip(squared(h)) {
        if *s <= 1e-23 * hh {
            *s = f64::INFINITY;
        }
    }
    for (i, zi) in z.iter().enumerate() {
        let mut residual = complement.tmatvec(zi);
        let size = dot(&residual, &residual).sqrt();
        residual.iter_mut().for_each(|v| *v /= size);
        let scores: Vec<f64> = k.matvec(&residual).iter().zip(&sq).map(|(c, s)| c * c / s).collect();
        let strong = max(&scores) > 0.18;
        if !strong {
            continue;
        }
        if let Some(extra) = pursuit(&k, &sq, &mut residual, Some(scores))
            && sink(i, extra)
        {
            return true;
        }
    }
    false
}

fn grouped(k: &Mat, layout: &Layout, start: usize, size: usize, sink: &mut dyn FnMut(Vec<usize>) -> bool) -> bool {
    let split = layout.stems.iter().take_while(|s| s[0] < start).count();
    let below: Vec<Vec<usize>> = layout.stems[..split].iter().map(|s| s[1..].to_vec()).collect();
    for group in [&below[..], &layout.stems[split..], &layout.ladders[..]] {
        let Some(first) = group.first() else { continue };
        let width = 2 * first.len();
        if width + 6 > k.cols() {
            continue;
        }
        let dim = k.cols().min(width + 16);
        let mut hits = 0;
        for row in group {
            let ids: Vec<usize> = row.iter().map(|&w| w - start).chain(row.iter().map(|&w| w + size - start)).collect();
            let mut panel = Mat::zeros(width + 1, dim);
            for (r, &id) in ids.iter().enumerate() {
                panel.row_mut(r).copy_from_slice(&k.row(id)[..dim]);
            }
            panel[(width, 0)] = 1.;
            let r = qr_r(&panel.t());
            let dependent = r[(width, width)].abs() < 1e-9;
            if !dependent {
                continue;
            }
            hits += 1;
            if hits > 3 {
                break;
            }
            let Some(weight) = solve(&panel, width) else { continue };
            let impact: Vec<f64> = (0..width).map(|r| weight[r].abs() * dot(panel.row(r), panel.row(r)).sqrt()).collect();
            if sink(argsort(&impact).into_iter().map(|r| ids[r]).collect()) {
                return true;
            }
        }
    }
    false
}

fn supports(h: &Mat, complement: &Mat, low: &Mat, z: &[f64], layout: &Layout, start: usize, sink: &mut dyn FnMut(Vec<usize>) -> bool) -> bool {
    let (n, m) = low.shape();
    let count = h.rows();
    let (v, _) = qr_complete(&complement.t_matmul(low));
    let tail = Mat::from_fn(n - m, n + 1 - 2 * m, |i, j| v[(i, m - 1 + j)]);
    let quotient = complement.matmul(&tail);
    let weighted = Mat::from_fn(n, quotient.cols(), |i, j| z[i] * quotient[(i, j)]);
    let k = Mat::vstack(&[&h.matmul(&quotient), &h.matmul(&weighted)]);
    let mut sq = squared(&k);
    for (r, hh) in squared(h).into_iter().enumerate() {
        if sq[r] <= 1e-23 * hh {
            sq[r] = f64::INFINITY;
            sq[count + r] = f64::INFINITY;
        }
    }
    sq.iter_mut().filter(|s| **s == 0.).for_each(|s| *s = f64::INFINITY);
    let outside: Vec<f64> = k.row_iter().map(|r| dot(&r[1..], &r[1..])).collect();
    let singles = (0..2 * count).filter(|&r| outside[r] < 1e-19 * sq[r] && sq[r].is_finite());
    for r in singles.take(3) {
        if sink(vec![r]) {
            return true;
        }
    }
    let key: Vec<f64> = k.row_iter().map(|r| r[1] * sign(r[2]) / r[1].hypot(r[2])).collect();
    let order = argsort(&key);
    let mut matches = 0;
    for pair in order.windows(2) {
        let (i, j) = (pair[0], pair[1]);
        let near = key[j] - key[i] < 2e-8;
        if !near {
            continue;
        }
        let ratio = (outside[i] / outside[j]).sqrt().copysign(k[(i, 2)] * k[(j, 2)]);
        let signal = (k[(i, 0)] - ratio * k[(j, 0)]).abs();
        let visible = signal > 1e-9 * (sq[i].sqrt() + ratio.abs() * sq[j].sqrt());
        if !visible {
            continue;
        }
        let error: f64 = k.row(i)[1..].iter().zip(&k.row(j)[1..]).map(|(a, b)| (a - ratio * b) * (a - ratio * b)).sum();
        if error < 1e-16 * (signal * signal) {
            matches += 1;
            if matches > 3 {
                break;
            }
            if sink(vec![i, j]) {
                return true;
            }
        }
    }
    if grouped(&k, layout, start, count, sink) {
        return true;
    }
    let mut residual = vec![0.; k.cols()];
    residual[0] = 1.;
    match pursuit(&k, &sq, &mut residual, None) {
        Some(selected) => sink(selected),
        None => false,
    }
}

fn power_product(x: &Mat, y: &[f64], axes: &[usize], replay: &Replay) -> Option<Expr> {
    let rows: Vec<usize> = (0..y.len()).filter(|&i| y[i] != 0.).collect();
    let k = axes.len();
    if rows.len() <= 2 * k + 4 {
        return None;
    }
    let response: Vec<f64> = rows.iter().map(|&i| y[i].abs().ln()).collect();
    let n = rows.len();
    let nonzero: Vec<bool> = axes.iter().map(|&a| rows.iter().all(|&i| x[(i, a)] != 0.)).collect();
    let mut design = Mat::from_fn(n, 1 + 2 * k, |r, c| {
        if c == 0 {
            1.
        } else if c <= k {
            if nonzero[c - 1] { x[(rows[r], axes[c - 1])].abs().ln() } else { 0. }
        } else {
            x[(rows[r], axes[c - k - 1])]
        }
    });
    let mut scales: Vec<f64> = (0..1 + 2 * k).map(|c| design.col_iter(c).map(|v| v * v).sum::<f64>().sqrt()).collect();
    scales.iter_mut().filter(|s| **s == 0.).for_each(|s| *s = 1.);
    for r in 0..n {
        design.row_mut(r).iter_mut().zip(&scales).for_each(|(v, s)| *v /= s);
    }
    let mut beta = lstsq_gelsy(&design, &response, Some(1e-12)).ok()?.x;
    let error: Vec<f64> = design.matvec(&beta).iter().zip(&response).map(|(a, b)| (a - b).abs()).collect();
    if max(&error) > 1e-10 * std(&response) {
        return None;
    }
    let floor = 1e-12 * norm(&response);
    for (b, s) in beta.iter_mut().zip(&scales) {
        if b.abs() < floor {
            *b = 0.;
        }
        *b /= s;
    }
    if !beta.iter().all(|b| b.is_finite()) || beta[0].abs() > 700. {
        return None;
    }
    let symbols = Expr::inputs(x.cols());
    let (mut powers, mut terms) = (Vec::new(), Vec::new());
    for (j, &axis) in axes.iter().enumerate() {
        let var = &symbols[axis];
        if beta[j + 1] != 0. {
            let exponent = number(beta[j + 1]);
            let positive = min(&rows.iter().map(|&i| x[(i, axis)]).collect::<Vec<_>>()) > 0.;
            let base = if exponent.as_int().is_some() || positive { var.clone() } else { var.abs() };
            powers.push(base.pow(&exponent));
        }
        if beta[k + j + 1] != 0. {
            terms.push(&number(beta[k + j + 1]) * var);
        }
    }
    let unsigned = &(&number(beta[0].exp()) * &Expr::product(powers)) * &Expr::sum(terms).exp();
    let mut candidates = vec![unsigned.clone(), -&unsigned];
    let (lo, hi) = (min(y), max(y));
    if lo >= 0. || hi <= 0. {
        candidates.push(if lo >= 0. { unsigned.abs() } else { -unsigned.abs() });
    }
    candidates.into_iter().find(|expr| replay.accepts(expr))
}

fn sample(n: usize, cap: usize) -> Vec<usize> {
    if n <= cap { (0..n).collect() } else { Generator::new(815).choice(n, cap, false) }
}

fn search(x: &Mat, y: &[f64], axes: &[usize], letters: usize, scales: &[f64]) -> Option<Expr> {
    let d = axes.len();
    let rows = sample(y.len(), if d <= 8 { 224 } else { 256 });
    let layout = layout(d, letters);
    let panel = Mat::from_fn(d, rows.len(), |a, r| x[(rows[r], axes[a])] / scales[a]);
    let bank = bank(&panel, &layout);
    let n = bank.cols();
    let words = layout.words.len();
    let leading: Vec<usize> = (0..words.min(n.saturating_sub(16))).collect();
    let (u, basis) = flag(&bank, &leading, true);
    let mut links: Vec<(Vec<f64>, Link)> =
        links(y).into_iter().filter(|(t, _)| t.iter().all(|v| v.is_finite())).map(|(t, link)| (rows.iter().map(|&r| t[r]).collect(), link)).collect();
    let mut raw: Vec<Vec<f64>> = Vec::with_capacity(links.len());
    let mut z: Vec<Vec<f64>> = Vec::with_capacity(links.len());
    for (t, _) in &links {
        let peak = max(&t.iter().map(|v| v.abs()).collect::<Vec<_>>());
        let scaled: Vec<f64> = t.iter().map(|v| v / peak).collect();
        let center = mean(&scaled);
        let mut centered: Vec<f64> = scaled.iter().map(|v| v - center).collect();
        let size = dot(&centered, &centered).sqrt();
        centered.iter_mut().for_each(|v| *v /= size);
        raw.push(scaled);
        z.push(centered);
    }
    let good: Vec<bool> = z.iter().map(|row| row.iter().all(|v| v.is_finite())).collect();
    if !good[0] {
        return None;
    }
    if !good.iter().all(|&ok| ok) {
        let mut keep = good.iter();
        raw.retain(|_| *keep.next().unwrap_or(&false));
        let mut keep = good.iter();
        z.retain(|_| *keep.next().unwrap_or(&false));
        let mut keep = good.iter();
        links.retain(|_| *keep.next().unwrap_or(&false));
    }
    let symbols = Expr::inputs(x.cols());
    let decoder = Decoder { replay: Replay::new(x, y), symbols, axes, scales, layout: &layout, bank: &bank, links };

    for (i, zi) in z.iter().enumerate() {
        let projection = u.tmatvec(zi);
        let inside = dot(&projection[basis.len()..], &projection[basis.len()..]) < 1e-21;
        if !inside {
            continue;
        }
        let Some(last) = (0..basis.len()).rev().find(|&j| projection[j].abs() > 1e-12) else { continue };
        let p = last + 1;
        if let Some(answer) = decoder.recover(i, &basis[..p], &basis[..1], p) {
            return Some(answer);
        }
    }

    let center = median(y);
    if y.iter().filter(|v| **v != center).count() < 4 {
        return None;
    }

    let half = basis.len().min(n.saturating_sub(18) / 2);
    let mut m = half.min(basis.iter().take_while(|&&b| b < layout.quadratic).count());
    let columns = |from: usize, to: usize| Mat::from_fn(n, to - from, |i, j| u[(i, from + j)]);
    let z_refs: Vec<&[f64]> = z.iter().map(|row| &row[..]).collect();
    let mut answer = None;
    let small = m.min(d + 1);
    let mut budgets = Vec::new();
    for q in [m, small, half] {
        if !budgets.contains(&q) {
            budgets.push(q);
        }
    }
    let mut tried_tight = false;
    for q in budgets {
        if q == 0 || n < 18 + q {
            continue;
        }
        let p = basis.len().min(n - 18 - q);
        let targets = if q == m { &z_refs[..] } else { &z_refs[..1] };
        let stopped = pivots(&columns(p, n), targets, &columns(0, q), &mut |i, count| {
            if p > m && (i != 0 || !tried_tight) {
                tried_tight |= i == 0;
                let stopped = pivots(&columns(m, n), &z_refs[i..i + 1], &columns(0, m), &mut |_, tight| {
                    answer = decoder.recover(i, &basis[..m], &basis[..tight], m + tight - 1);
                    answer.is_some()
                });
                if stopped {
                    return true;
                }
            }
            answer = decoder.recover(i, &basis[..p], &basis[..count], p + count - 1);
            answer.is_some()
        });
        if stopped {
            return answer;
        }
    }

    if 0 < letters
        && letters < d
        && let Some((numerator, denominator)) = module(&layout, d, letters, n)
    {
        let (up, ip) = flag(&bank, &numerator, true);
        let (uq, iq) = flag(&bank, &denominator, false);
        for row in raw.iter_mut() {
            let size = dot(row, row).sqrt();
            row.iter_mut().for_each(|v| *v /= size);
        }
        let raw_refs: Vec<&[f64]> = raw.iter().map(|row| &row[..]).collect();
        let complement = Mat::from_fn(n, n - ip.len(), |i, j| up[(i, ip.len() + j)]);
        let stopped = pivots(&complement, &raw_refs, &uq, &mut |i, count| {
            answer = decoder.recover(i, &ip, &iq[..count], ip.len() + count - 1);
            answer.is_some()
        });
        if stopped {
            return answer;
        }
    }

    if words > layout.quadratic && m > 0 {
        m = m.min(((n as isize - 8) / 2 - d as isize - 1).max(1) as usize);
        let start = basis[m - 1] + 1;
        let h = bank.slice_rows(start, words);
        let complement = columns(m, n);
        let stopped = polynomials(&h, &complement, &z, &mut |i, extra| {
            let left: Vec<usize> = basis[..m].iter().copied().chain(extra.iter().map(|e| start + e)).collect();
            answer = decoder.recover(i, &left, &basis[..1], left.len());
            answer.is_some()
        });
        if stopped {
            return answer;
        }
        let t = &decoder.links[0].0;
        let peak = max(&t.iter().map(|v| v.abs()).collect::<Vec<_>>());
        let scaled: Vec<f64> = t.iter().map(|v| v / peak).collect();
        let count = h.rows();
        let low = Mat::from_fn(n, m, |i, j| scaled[i] * u[(i, m - 1 - j)]);
        let stopped = supports(&h, &complement, &low, &scaled, &layout, start, &mut |extra| {
            let mut left = basis[..m].to_vec();
            let mut right = basis[..m].to_vec();
            left.extend(extra.iter().filter(|&&e| e < count).map(|e| start + e));
            right.extend(extra.iter().filter(|&&e| e >= count).map(|e| start + e - count));
            let numerator = extra[extra.len() - 1] < count;
            let pivot = if numerator { left.len() - 1 } else { left.len() + right.len() - 1 };
            answer = decoder.recover(0, &left, &right, pivot);
            answer.is_some()
        });
        if stopped {
            return answer;
        }
    }
    power_product(x, y, axes, &decoder.replay)
}

pub(crate) fn finish(x: &Mat, y: &[f64], required: &[usize]) -> Option<Expr> {
    let (rows, cols) = x.shape();
    if y.len() != rows || rows < 24 {
        return None;
    }
    if !y.iter().all(|v| v.is_finite()) || min(y) == max(y) || !x.is_finite() {
        return None;
    }
    let lo: Vec<f64> = (0..cols).map(|j| x.col_iter(j).fold(f64::INFINITY, f64::min)).collect();
    let hi: Vec<f64> = (0..cols).map(|j| x.col_iter(j).fold(f64::NEG_INFINITY, f64::max)).collect();
    let mut letters: Vec<usize> = Vec::new();
    for &i in required {
        if !letters.contains(&i) {
            letters.push(i);
        }
    }
    if letters.iter().any(|&i| i >= cols || lo[i] == hi[i]) {
        return None;
    }
    let mut axes = letters.clone();
    axes.extend((0..cols).filter(|&i| lo[i] != hi[i] && !letters.contains(&i)));
    if axes.is_empty() {
        return None;
    }
    let scales: Vec<f64> = axes.iter().map(|&i| lo[i].abs().max(hi[i].abs())).collect();
    let answer = search(x, y, &axes, letters.len(), &scales)?;
    let used = answer.inputs_used();
    letters.iter().all(|i| used.contains(i)).then_some(answer)
}
