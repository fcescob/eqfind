use eqfind_core::expr::limit_denominator;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{self, qr, qr_pivot, svd, svdvals};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_npyrand::Generator;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::ordered::{Loss, NB, Ordered};
use crate::support::{cancel, dot, int_pow};

type Word = u32;
const UNIT: Word = 0;
type Flag = Vec<Vec<Word>>;

struct Words {
    starts: Vec<u32>,
    factors: Vec<u16>,
    ids: FxHashMap<Box<[u16]>, Word>,
    scratch: Vec<u16>,
}

impl Words {
    fn new() -> Self {
        let mut words = Words { starts: vec![0], factors: Vec::new(), ids: FxHashMap::default(), scratch: Vec::new() };
        words.intern(&[]);
        words
    }

    fn len(&self) -> usize {
        self.starts.len() - 1
    }

    fn get(&self, word: Word) -> &[u16] {
        &self.factors[self.starts[word as usize] as usize..self.starts[word as usize + 1] as usize]
    }

    fn intern(&mut self, factors: &[u16]) -> Word {
        if let Some(&id) = self.ids.get(factors) {
            return id;
        }
        let id = self.len() as Word;
        self.factors.extend_from_slice(factors);
        self.starts.push(self.factors.len() as u32);
        self.ids.insert(factors.into(), id);
        id
    }

    fn product(&mut self, a: Word, b: Word) -> Word {
        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.clear();
        scratch.extend_from_slice(self.get(a));
        scratch.extend_from_slice(self.get(b));
        scratch.sort_unstable();
        let id = self.intern(&scratch);
        self.scratch = scratch;
        id
    }

    fn power(&mut self, word: Word, k: usize) -> Word {
        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.clear();
        for _ in 0..k {
            scratch.extend_from_slice(self.get(word));
        }
        scratch.sort_unstable();
        let id = self.intern(&scratch);
        self.scratch = scratch;
        id
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Raw,
    Unary(u8),
    Pair(u8),
}

#[derive(Clone, Copy, Debug)]
struct Atom {
    kind: Kind,
    axes: [u16; 2],
}

const UNARY: u8 = 8;
const PAIR: u8 = 8;
const SIN: u8 = 0;
const COS: u8 = 1;

impl Atom {
    fn arity(&self) -> usize {
        if matches!(self.kind, Kind::Pair(_)) { 2 } else { 1 }
    }

    fn axes(&self) -> &[u16] {
        &self.axes[..self.arity()]
    }

    fn value(&self, x: &[f64]) -> f64 {
        let a = x[self.axes[0] as usize];
        match self.kind {
            Kind::Raw => a,
            Kind::Unary(op) => match op {
                0 => a.sin(),
                1 => a.cos(),
                2 => a.exp(),
                3 => a.tanh(),
                4 => a.abs().ln(),
                5 => (a * a).ln_1p(),
                6 => a.atan(),
                _ => (-a * a).exp(),
            },
            Kind::Pair(op) => {
                let b = x[self.axes[1] as usize];
                match op {
                    0 => (a * b).sin(),
                    1 => (a * b).cos(),
                    2 => (a * b).exp(),
                    3 => (a + b).sin(),
                    4 => (a + b).cos(),
                    5 => (a - b).sin(),
                    6 => (a - b).cos(),
                    _ => (a * a + b * b).ln_1p(),
                }
            }
        }
    }

    fn slopes(&self, x: &[f64]) -> [f64; 2] {
        let a = x[self.axes[0] as usize];
        match self.kind {
            Kind::Raw => [1., 0.],
            Kind::Unary(op) => [
                match op {
                    0 => a.cos(),
                    1 => -a.sin(),
                    2 => a.exp(),
                    3 => 1. - a.tanh() * a.tanh(),
                    4 => 1. / a,
                    5 => 2. * a / (a * a + 1.),
                    6 => 1. / (a * a + 1.),
                    _ => -2. * a * (-a * a).exp(),
                },
                0.,
            ],
            Kind::Pair(op) => {
                let b = x[self.axes[1] as usize];
                match op {
                    0 => [b * (a * b).cos(), a * (a * b).cos()],
                    1 => [-b * (a * b).sin(), -a * (a * b).sin()],
                    2 => [b * (a * b).exp(), a * (a * b).exp()],
                    3 => [(a + b).cos(), (a + b).cos()],
                    4 => [-(a + b).sin(), -(a + b).sin()],
                    5 => [(a - b).cos(), -(a - b).cos()],
                    6 => [-(a - b).sin(), (a - b).sin()],
                    _ => {
                        let den = a * a + b * b + 1.;
                        [2. * a / den, 2. * b / den]
                    }
                }
            }
        }
    }

    fn symbol(&self) -> Expr {
        let a = Expr::sym(self.axes[0] as usize);
        match self.kind {
            Kind::Raw => a,
            Kind::Unary(op) => match op {
                0 => a.sin(),
                1 => a.cos(),
                2 => a.exp(),
                3 => a.tanh(),
                4 => a.abs().log(),
                5 => (1 + &a * &a).log(),
                6 => a.atan(),
                _ => (-(&a * &a)).exp(),
            },
            Kind::Pair(op) => {
                let b = Expr::sym(self.axes[1] as usize);
                match op {
                    0 => (&a * &b).sin(),
                    1 => (&a * &b).cos(),
                    2 => (&a * &b).exp(),
                    3 => (&a + &b).sin(),
                    4 => (&a + &b).cos(),
                    5 => (&a - &b).sin(),
                    6 => (&a - &b).cos(),
                    _ => (1 + &a * &a + &b * &b).log(),
                }
            }
        }
    }
}

struct Bank {
    d: usize,
    m: usize,
    atoms: Vec<Atom>,
    values: Vec<f64>,
    scales: Vec<f64>,
    families: Vec<Vec<Word>>,
    poly: Vec<Word>,
    simple: Vec<Word>,
    pairs: Vec<Word>,
    words: Words,
}

impl Bank {
    fn new(x: &Mat) -> Bank {
        let (m, d) = x.shape();
        let mut words = Words::new();
        let mut atoms: Vec<Atom> = (0..d).map(|i| Atom { kind: Kind::Raw, axes: [i as u16, 0] }).collect();
        let mut columns: Vec<f64> = Vec::with_capacity(d * m * 12);
        for i in 0..d {
            columns.extend(x.col_iter(i));
        }
        let raw: Vec<Word> = (0..d).map(|i| words.intern(&[i as u16])).collect();
        let mut families: Vec<Vec<Word>> = raw.iter().map(|&w| vec![w]).collect();
        families.resize(d + d * d.saturating_sub(1) / 2, Vec::new());
        let (mut simple, mut pairs) = (Vec::new(), Vec::new());
        let mut v = vec![0.; m];
        let mut offer = |atom: Atom, key: usize, list: &mut Vec<Word>, v: &[f64]| {
            if !linalg::all_finite(v) || linalg::ptp(v) == 0. {
                return;
            }
            let word = words.intern(&[atoms.len() as u16]);
            families[key].push(word);
            columns.extend_from_slice(v);
            list.push(word);
            atoms.push(atom);
        };
        for op in 0..UNARY {
            for i in 0..d {
                let atom = Atom { kind: Kind::Unary(op), axes: [i as u16, 0] };
                for (r, out) in v.iter_mut().enumerate() {
                    *out = atom.value(x.row(r));
                }
                offer(atom, i, &mut simple, &v);
            }
        }
        for op in 0..PAIR {
            let mut key = d;
            for i in 0..d {
                for j in i + 1..d {
                    let atom = Atom { kind: Kind::Pair(op), axes: [i as u16, j as u16] };
                    for (r, out) in v.iter_mut().enumerate() {
                        *out = atom.value(x.row(r));
                    }
                    offer(atom, key, &mut pairs, &v);
                    key += 1;
                }
            }
        }
        let scales: Vec<f64> = columns.chunks_exact(m).map(linalg::max_abs).collect();
        for (row, &scale) in columns.chunks_exact_mut(m).zip(&scales) {
            row.iter_mut().for_each(|value| *value /= scale);
        }
        let mut poly = vec![UNIT];
        poly.extend_from_slice(&raw);
        let mut bank = Bank { d, m, atoms, values: columns, scales, families, poly: Vec::new(), simple, pairs, words };
        poly.extend(bank.multiply(&raw, 2));
        bank.poly = poly;
        bank
    }

    fn value(&self, k: u16) -> &[f64] {
        &self.values[k as usize * self.m..(k as usize + 1) * self.m]
    }

    fn carrier(&self, word: Word, out: &mut [f64]) {
        match self.words.get(word) {
            [] => out.fill(1.),
            [first, rest @ ..] => {
                out.copy_from_slice(self.value(*first));
                for &k in rest {
                    for (o, v) in out.iter_mut().zip(self.value(k)) {
                        *o *= v;
                    }
                }
            }
        }
    }

    fn symbol(&self, word: Word) -> Expr {
        Expr::product(self.words.get(word).iter().map(|&k| self.atoms[k as usize].symbol()))
    }

    fn key(&self, k: u16) -> usize {
        let atom = &self.atoms[k as usize];
        let (i, j) = (atom.axes[0] as usize, atom.axes[1] as usize);
        match atom.kind {
            Kind::Pair(_) => self.pair_key(i, j),
            _ => i,
        }
    }

    fn pair_key(&self, i: usize, j: usize) -> usize {
        self.d + i * (2 * self.d - i - 1) / 2 + (j - i - 1)
    }

    fn multiply(&mut self, words: &[Word], degree: usize) -> Vec<Word> {
        let mut seen = FxHashSet::default();
        let mut out = Vec::new();
        for choice in combinations_with_replacement(words.len(), degree) {
            let word = choice.iter().fold(UNIT, |acc, &i| self.words.product(acc, words[i]));
            if seen.insert(word) {
                out.push(word);
            }
        }
        out
    }

    fn aliased(&mut self) -> bool {
        let half = self.m / 2;
        let mut raw = self.poly.clone();
        if raw.len() > half {
            raw.retain(|&w| {
                let f = self.words.get(w);
                f.len() < 2 || f[0] == f[1]
            });
        }
        if raw.len() + self.d <= half {
            for j in 0..self.d as u16 {
                raw.push(self.words.intern(&[j, j, j]));
            }
        }
        let mut a = Mat::zeros(self.m, raw.len());
        let mut column = vec![0.; self.m];
        for (c, &word) in raw.iter().enumerate() {
            self.carrier(word, &mut column);
            a.set_col(c, &column);
        }
        let (q, r) = qr(&a);
        if raw.len() >= self.m || (0..raw.len()).map(|i| r[(i, i)].abs()).fold(f64::INFINITY, f64::min) < 1e-9 {
            return true;
        }
        (self.d..self.atoms.len()).any(|k| {
            let gate = self.value(k as u16);
            let fitted = q.matvec(&q.tmatvec(gate));
            let error = linalg::norm(&linalg::sub(gate, &fitted));
            error < 1e-10 * linalg::ptp(gate)
        })
    }

    fn powers(&mut self, words: &[Word], k: usize) -> Vec<Word> {
        if k == 1 {
            return words.to_vec();
        }
        let sines: Vec<u16> = self
            .simple
            .iter()
            .filter(|w| words.contains(w))
            .map(|&w| self.words.get(w)[0])
            .filter(|&i| self.atoms[i as usize].kind == Kind::Unary(SIN))
            .map(|i| self.atoms[i as usize].axes[0])
            .collect();
        let mut out = Vec::with_capacity(words.len());
        for &w in words {
            if k == 2
                && let [i] = *self.words.get(w)
                && self.atoms[i as usize].kind == Kind::Unary(COS)
                && sines.contains(&self.atoms[i as usize].axes[0])
            {
                continue;
            }
            out.push(self.words.power(w, k));
        }
        out
    }

    fn exchanges(&mut self, path: &[Word]) -> Vec<Word> {
        let mut out = Vec::new();
        for &w in path {
            if let [i, j] = *self.words.get(w) {
                for (i, j) in [(i, j), (j, i)] {
                    let single = self.words.intern(&[j]);
                    for at in 0..self.families[self.key(i)].len() {
                        let other = self.families[self.key(i)][at];
                        out.push(self.words.product(other, single));
                    }
                }
            }
        }
        out
    }

    fn screen(&mut self, thorough: bool) -> (Vec<Word>, Vec<f64>) {
        let raw: Vec<Word> = self.poly[1..=self.d].to_vec();
        let mut words = [&self.poly[1..], &self.simple[..], &self.pairs[..]].concat();
        for &a in &raw {
            for at in 0..self.simple.len() {
                words.push(self.words.product(a, self.simple[at]));
            }
        }
        if thorough && self.d <= 9 {
            let simple = self.simple.clone();
            words.extend(self.multiply(&simple, 2));
            words.extend(self.multiply(&raw, 3));
        }
        let m = self.m;
        let mut a = vec![0.; words.len() * m];
        for (row, &word) in a.chunks_exact_mut(m).zip(&words) {
            self.carrier(word, row);
            let mean = linalg::mean(row);
            row.iter_mut().for_each(|v| *v -= mean);
            let norm = linalg::pairwise_sum(&row.iter().map(|v| v * v).collect::<Vec<_>>()).sqrt();
            let norm = if norm > 1e-12 { norm } else { 1. };
            row.iter_mut().for_each(|v| *v /= norm);
        }
        (words, a)
    }
}

fn powers(t: &[f64], order: usize) -> Vec<Vec<f64>> {
    (0..=order)
        .map(|j| {
            t.iter()
                .map(|&t| {
                    let s = t.abs().max(1.);
                    int_pow(1. / s, order - j) * int_pow(t / s, j)
                })
                .collect()
        })
        .collect()
}

fn project_out(basis: &[Vec<f64>], b: &mut [f64]) {
    let coefficients: Vec<f64> = basis.iter().map(|u| dot(u, b)).collect();
    for (u, c) in basis.iter().zip(coefficients) {
        for (bi, ui) in b.iter_mut().zip(u) {
            *bi -= c * ui;
        }
    }
}

fn pursue(a: &[f64], width: usize, m: usize, powers: &[Vec<f64>], target: &[f64], steps: usize) -> Vec<usize> {
    let nuisance = if powers.len() > 1 { &powers[..powers.len() - 1] } else { powers };
    let mut basis = qr(&Mat::from_cols(nuisance)).0.columns();
    let mut residual = target.to_vec();
    project_out(&basis, &mut residual);
    let mut ids: Vec<usize> = Vec::new();
    let mut energy = vec![0.; width];
    let mut weighted = vec![vec![0.; m]; powers.len()];
    for _ in 0..steps {
        for (w, p) in weighted.iter_mut().zip(powers) {
            for ((w, r), p) in w.iter_mut().zip(&residual).zip(p) {
                *w = r * p;
            }
        }
        let moments = |(e, row): (&mut f64, &[f64])| {
            *e = weighted.iter().map(|w| dot(row, w)).fold(0., |acc, moment| acc + moment * moment);
        };
        if rayon::current_num_threads() > 1 {
            energy.par_iter_mut().zip(a.par_chunks_exact(m)).for_each(moments);
        } else {
            energy.iter_mut().zip(a.chunks_exact(m)).for_each(moments);
        }
        for &i in &ids {
            energy[i] = 0.;
        }
        let i = linalg::argmax(&energy);
        if energy[i] < 1e-24 {
            break;
        }
        ids.push(i);
        let row = &a[i * m..(i + 1) * m];
        let mut block = Mat::zeros(m, powers.len());
        let mut column = vec![0.; m];
        for (j, p) in powers.iter().enumerate() {
            for ((c, r), p) in column.iter_mut().zip(row).zip(p) {
                *c = r * p;
            }
            project_out(&basis, &mut column);
            block.set_col(j, &column);
        }
        let (q, r, _) = qr_pivot(&block);
        let fresh: Vec<Vec<f64>> = (0..q.cols()).filter(|&j| r[(j, j)].abs() > 1e-10).map(|j| q.col(j)).collect();
        project_out(&fresh, &mut residual);
        basis.extend(fresh);
    }
    ids
}

#[derive(Clone, Debug)]
struct Circuit {
    terms: Vec<(Word, usize)>,
    coefficients: Vec<f64>,
    condition: f64,
    grade_condition: f64,
    defect: f64,
    width: usize,
}

#[derive(Default)]
struct Scratch {
    ordered: Ordered,
    carriers: Vec<f64>,
    slots: FxHashMap<Word, u32>,
    list: Vec<Word>,
    terms: Vec<(u32, u32)>,
    scales: Vec<f64>,
    column: Vec<f64>,
}

const LEAD_ROWS: usize = 8;
const LOSS: f64 = 2e-10;

fn circuit(bank: &Bank, grades: &[Vec<Vec<f64>>], flag: &Flag, s: &mut Scratch) -> Option<Circuit> {
    let m = bank.m;
    let order = flag.len() - 1;
    let p = &grades[order];
    s.slots.clear();
    s.list.clear();
    s.terms.clear();
    for (j, block) in flag.iter().enumerate() {
        for &w in block {
            let next = s.list.len() as u32;
            let slot = *s.slots.entry(w).or_insert(next);
            if slot == next {
                s.list.push(w);
            }
            s.terms.push((slot, j as u32));
        }
    }
    let n = s.terms.len();
    s.carriers.resize(s.list.len() * m, 0.);
    for (row, &w) in s.carriers.chunks_exact_mut(m).zip(&s.list) {
        bank.carrier(w, row);
    }
    s.column.resize(m, 0.);
    s.scales.clear();
    s.ordered.reset(m, n);
    let fill = |column: &mut [f64], carriers: &[f64], (slot, j): (u32, u32)| {
        let carrier = &carriers[slot as usize * m..(slot as usize + 1) * m];
        let mut squares = 0.;
        for ((c, a), p) in column.iter_mut().zip(carrier).zip(&p[j as usize]) {
            *c = a * p;
            squares += *c * *c;
        }
        squares.sqrt()
    };
    for (panel, terms) in s.terms.chunks(NB).enumerate() {
        let width = terms.len();
        let empty: &[f64] = &[];
        let mut left = [empty; NB];
        let mut right = [empty; NB];
        for (l, &(slot, j)) in terms.iter().enumerate() {
            left[l] = &s.carriers[slot as usize * m..(slot as usize + 1) * m];
            right[l] = &p[j as usize];
        }
        let rows = s.ordered.panel_mut(panel);
        let mut squares = [0f64; NB];
        for (r, row) in rows.iter_mut().enumerate() {
            for l in 0..width {
                let value = left[l][r] * right[l][r];
                row[l] = value;
                squares[l] += value * value;
            }
        }
        let mut scales = [1f64; NB];
        for l in 0..width {
            scales[l] = squares[l].sqrt();
            s.scales.push(scales[l]);
            if !(scales[l] > 1e-30) {
                return None;
            }
        }
        for row in rows.iter_mut() {
            for l in 0..NB {
                row[l] /= scales[l];
            }
        }
    }
    let Loss::At(k) = s.ordered.first_loss(LOSS, n + LEAD_ROWS, 10.) else {
        return None;
    };
    if k < flag[0].len() {
        return None;
    }
    let mut v = vec![0.; k + 1];
    v[k] = 1.;
    for i in (0..k).rev() {
        let mut acc = -s.ordered.r(i, k);
        for (j, vj) in v.iter().enumerate().take(k).skip(i + 1) {
            acc -= s.ordered.r(i, j) * vj;
        }
        v[i] = acc / s.ordered.r(i, i);
    }
    let peak = linalg::max_abs(&v);
    let mut active: Vec<usize> = (0..=k).filter(|&i| v[i].abs() > 2e-7 * peak).collect();
    let (sv, null) = loop {
        if active.len() < 2 || active.len() > 40.min(m / 6) || active.last() != Some(&k) {
            return None;
        }
        let mut z = Mat::zeros(m, active.len());
        for (c, &i) in active.iter().enumerate() {
            fill(&mut s.column, &s.carriers, s.terms[i]);
            let scale = s.scales[i];
            s.column.iter_mut().for_each(|x| *x /= scale);
            z.set_col(c, &s.column);
        }
        let parts = svd(&z).ok()?;
        let null = parts.vt.row(active.len() - 1).to_vec();
        let peak = linalg::max_abs(&null);
        let keep: Vec<bool> = null.iter().map(|x| x.abs() > 1e-8 * peak).collect();
        if keep.iter().all(|&x| x) {
            break (parts.s, null);
        }
        active = active.iter().zip(&keep).filter(|(_, keep)| **keep).map(|(&i, _)| i).collect();
    };
    let last = sv.len() - 1;
    if sv[last - 1] < 2e-7 * sv[0] || sv[last] > 1e-13 * sv[0] {
        return None;
    }
    let q = s.terms[k].1 as usize;
    if s.terms[active[0]].1 != 0 {
        return None;
    }
    let mut support: Vec<u32> = active.iter().map(|&i| s.terms[i].0).collect();
    support.sort_unstable();
    support.dedup();
    if support.len() < 2 || support.len() * (q + 1) > m.saturating_sub(12) {
        return None;
    }
    let mut rect = Mat::zeros(m, support.len() * (q + 1));
    for (c, &slot) in support.iter().enumerate() {
        for j in 0..=q {
            let size = fill(&mut s.column, &s.carriers, (slot, j as u32));
            if !(size > 1e-30) {
                return None;
            }
            s.column.iter_mut().for_each(|x| *x /= size);
            rect.set_col(c * (q + 1) + j, &s.column);
        }
    }
    let grade = svdvals(&rect).ok()?;
    let g = grade.len();
    if grade[g - 2] < (5e-11 * grade[0]).max(1e5 * grade[g - 1]) {
        return None;
    }
    Some(Circuit {
        terms: active.iter().map(|&i| (s.list[s.terms[i].0 as usize], s.terms[i].1 as usize)).collect(),
        coefficients: active.iter().zip(&null).map(|(&i, x)| x / s.scales[i]).collect(),
        condition: sv[0] / sv[last - 1],
        grade_condition: grade[0] / grade[g - 2],
        defect: sv[last] / sv[0],
        width: k + 1,
    })
}

fn number(v: f64) -> (Expr, f64) {
    match limit_denominator(v, 1024) {
        Some(r) if (r.to_f64() - v).abs() <= 5e-13 * v.abs() => (Expr::rat(r.numer(), r.denom()), r.to_f64()),
        _ => (Expr::float(v), v),
    }
}

fn response() -> Expr {
    Expr::symbol("t")
}

#[derive(Clone, Debug)]
struct Term {
    coefficient: f64,
    atoms: Vec<Atom>,
    power: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Diagnostics {
    pub class: &'static str,
    pub condition: f64,
    pub margin: f64,
    pub fit_residual: f64,
    pub grade_condition: f64,
    pub rank_defect: f64,
    pub width: usize,
    pub support: usize,
    pub order: usize,
    pub audit_residual: f64,
}

#[derive(Clone, Debug)]
pub struct JetRelation {
    pub expression: Option<Expr>,
    pub relation: Expr,
    order: usize,
    pub coordinates: Vec<Expr>,
    pub diagnostics: Diagnostics,
    dimension: usize,
    spread: f64,
    terms: Vec<Term>,
}

impl JetRelation {
    fn measure(&self, x: &Mat, y: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
        let d = self.dimension;
        let q = self.order;
        let (mut residual, mut margin) = (Vec::with_capacity(y.len()), Vec::with_capacity(y.len()));
        let mut ok = true;
        let mut dx = vec![0.; d];
        for (&t, row) in y.iter().zip(x.row_iter()) {
            let (mut f, mut ft, mut size, mut lead, mut lead_size) = (0., 0., 0., 0., 0.);
            dx.fill(0.);
            let wide = t.abs() + self.spread;
            for term in &self.terms {
                let values: Vec<f64> = term.atoms.iter().map(|a| a.value(row)).collect();
                let carrier = term.coefficient * values.iter().product::<f64>();
                let j = term.power;
                let tj = int_pow(t, j);
                f += carrier * tj;
                if j > 0 {
                    ft += j as f64 * carrier * int_pow(t, j - 1);
                }
                size += carrier.abs() * int_pow(wide, j);
                if j == q {
                    lead += carrier;
                    lead_size += carrier.abs();
                }
                for (i, atom) in term.atoms.iter().enumerate() {
                    let others: f64 = values.iter().enumerate().filter(|(l, _)| *l != i).map(|(_, v)| v).product();
                    let slopes = atom.slopes(row);
                    for (axis, slope) in atom.axes().iter().zip(slopes) {
                        dx[*axis as usize] += term.coefficient * others * slope * tj;
                    }
                }
            }
            let m = ft.abs() * self.spread / size;
            let res = f.abs() / (ft.abs() * self.spread);
            for &dxi in &dx {
                ok &= (-dxi / ft).is_finite();
            }
            ok &= m.is_finite() && m > 1e-8 && lead.abs() > 1e-9 * lead_size && res < 3e-9;
            residual.push(res);
            margin.push(m);
        }
        ok.then_some((residual, margin))
    }
}

fn max(v: &[f64]) -> f64 {
    v.iter().fold(f64::NEG_INFINITY, |acc, &x| if acc.is_nan() || x.is_nan() { f64::NAN } else { acc.max(x) })
}

fn min(v: &[f64]) -> f64 {
    -max(&v.iter().map(|x| -x).collect::<Vec<_>>())
}

fn orientation(columns: &Columns, offset: &[f64], coeff: &[Expr]) -> Option<Expr> {
    let d = columns.dimension();
    let mut candidates = vec![Expr::one(), coeff[coeff.len() - 1].clone()];
    candidates.extend(Expr::inputs(d).into_iter().filter(|z| {
        let square = z.powi(2);
        coeff.iter().any(|c| c.has(&square))
    }));
    for g in candidates {
        if !g.is_one() && g.free_symbols().is_empty() {
            continue;
        }
        let value = if g.is_one() { vec![1.; offset.len()] } else { columns.eval(&g) };
        let signed: Vec<f64> = offset.iter().zip(&value).map(|(o, v)| o * v).collect();
        if signed.iter().all(|&s| s > 0.) {
            return Some(g.sign());
        }
        if signed.iter().all(|&s| s < 0.) {
            return Some(-g.sign());
        }
    }
    None
}

fn readout(columns: &Columns, coeff: &[Expr], y: &[f64]) -> Option<Expr> {
    let q = coeff.len() - 1;
    let den = &coeff[q];
    if q == 1 {
        return Some(-&coeff[0] / den);
    }
    let center = -&coeff[q - 1] / (q as i64 * den);
    if q == 3 {
        let linear = (3 * den * &coeff[1] - coeff[2].powi(2)).expand() / (3 * den.powi(2));
        let cube = -&coeff[0] / den - center.powi(3) - &center * &linear;
        if linear.is_zero() {
            return Some(&center + cube.sign() * cube.abs().powr(1, 3));
        }
        if !columns.eval(&linear).iter().all(|&v| v > 0.) {
            return None;
        }
        let u = (&linear / 3).sqrt();
        return Some(&center + 2 * &u * ((&cube / (2 * u.powi(3))).asinh() / 3).sinh());
    }
    let offset: Vec<f64> = y.iter().zip(columns.eval(&center)).map(|(y, c)| y - c).collect();
    let sign = orientation(columns, &offset, coeff)?;
    if q == 2 {
        let mut center = center;
        let mut radius = center.powi(2) - &coeff[0] / den;
        if den.free_symbols().is_empty() {
            radius = radius.expand();
        } else if !center.is_zero() && !radius.has_float() {
            center = cancel(&center);
            radius = cancel(&radius);
        }
        return Some(center + sign * radius.sqrt());
    }
    if !(8 * den.powi(2) * &coeff[1] - 4 * den * &coeff[2] * &coeff[3] + coeff[3].powi(3)).expand().is_zero() {
        return None;
    }
    let b = 3 * center.powi(2) - &coeff[2] / (2 * den);
    let inner: Vec<f64> = offset.iter().zip(columns.eval(&b)).map(|(o, b)| o * o - b).collect();
    let orient = orientation(columns, &inner, coeff)?;
    let value = Expr::sum(coeff.iter().enumerate().map(|(k, c)| c * center.powi(k as i64))) / den;
    let mut delta = b.powi(2) - value;
    if den.free_symbols().is_empty() {
        delta = delta.expand();
    }
    Some(center + sign * (b + orient * delta.sqrt()).sqrt())
}

fn signed(expr: Option<&Expr>, columns: &Columns, y: &[f64], spread: f64) -> bool {
    let Some(expr) = expr else { return false };
    if expr.free_symbols().is_empty() || expr.has_special() {
        return false;
    }
    let yp = columns.eval(expr);
    yp.iter().zip(y).all(|(&p, &y)| (p - y).abs() < 3e-9 * spread && (p.is_sign_negative() == y.is_sign_negative() || y == 0.))
}

fn recover_circuit(bank: &Bank, circuit: &Circuit, x: &Mat, columns: &Columns, y: &[f64], unit: f64, spread: f64) -> Option<JetRelation> {
    let q = circuit.terms[circuit.terms.len() - 1].1;
    let mut weights: Vec<f64> = circuit
        .terms
        .iter()
        .zip(&circuit.coefficients)
        .map(|(&(word, j), c)| {
            let scale = bank.words.get(word).iter().fold(1., |acc, &k| acc * bank.scales[k as usize]);
            c / (scale * unit.powf(j as f64))
        })
        .collect();
    let lead =
        circuit.terms.iter().zip(&weights).filter(|((_, j), _)| *j == q).map(|(_, &w)| w).reduce(|best, w| if w.abs() > best.abs() { w } else { best })?;
    weights.iter_mut().for_each(|w| *w /= lead);
    if weights.iter().any(|w| !w.is_finite() || *w == 0.) {
        return None;
    }
    let mut blocks: Vec<Vec<Expr>> = vec![Vec::new(); q + 1];
    let mut terms = Vec::with_capacity(weights.len());
    for (&(word, j), &c) in circuit.terms.iter().zip(&weights) {
        let (exact, value) = number(c);
        blocks[j].push(exact * bank.symbol(word));
        let atoms = bank.words.get(word).iter().map(|&k| bank.atoms[k as usize]).collect();
        terms.push(Term { coefficient: value, atoms, power: j });
    }
    let coeff: Vec<Expr> = blocks.into_iter().map(Expr::sum).collect();
    let t = response();
    let relation = Expr::sum(coeff.iter().enumerate().map(|(j, c)| c * t.powi(j as i64)));
    let coordinates: Vec<Expr> = coeff.iter().filter(|c| !c.free_symbols().is_empty()).cloned().collect();
    let diagnostics = Diagnostics {
        class: "graded-jet-relation",
        condition: circuit.condition,
        margin: f64::NAN,
        fit_residual: f64::NAN,
        grade_condition: circuit.grade_condition,
        rank_defect: circuit.defect,
        width: circuit.width,
        support: circuit.terms.len(),
        order: q,
        audit_residual: f64::NAN,
    };
    let mut result = JetRelation { expression: None, relation, order: q, coordinates, diagnostics, dimension: bank.d, spread, terms };
    let (residual, margin) = result.measure(x, y)?;
    result.diagnostics.margin = min(&margin);
    result.diagnostics.fit_residual = max(&residual);
    let expression = readout(columns, &coeff, y);
    if signed(expression.as_ref(), columns, y, spread) {
        result.expression = expression;
    }
    Some(result)
}

struct Done;
type Flow = Result<(), Done>;

struct Search<'a> {
    bank: Bank,
    x: &'a Mat,
    columns: Columns,
    observed: &'a [f64],
    t: Vec<f64>,
    unit: f64,
    spread: f64,
    cap: usize,
    thorough: bool,
    grades: Vec<Vec<Vec<f64>>>,
    seen: FxHashSet<Flag>,
    pending: Vec<Flag>,
    batch: usize,
    best: Option<((usize, usize, f64), JetRelation)>,
    done: bool,
    stamp: Vec<u32>,
    epoch: u32,
    scratch: Scratch,
}

fn head(a: &[Word], n: usize) -> &[Word] {
    &a[..n.min(a.len())]
}

impl Search<'_> {
    fn unique(&mut self, items: &[Word]) -> Vec<Word> {
        self.epoch += 1;
        if self.stamp.len() < self.bank.words.len() {
            self.stamp.resize(self.bank.words.len(), 0);
        }
        let mut out = Vec::with_capacity(items.len());
        for &w in items {
            if self.stamp[w as usize] != self.epoch {
                self.stamp[w as usize] = self.epoch;
                out.push(w);
            }
        }
        out
    }

    fn emit(&mut self, flag: Flag) -> Flow {
        if flag.iter().map(Vec::len).sum::<usize>() <= self.cap && self.seen.insert(flag.clone()) {
            self.pending.push(flag);
            if self.pending.len() >= self.batch {
                self.flush();
                self.batch = (2 * self.batch).min(rayon::current_num_threads().max(1));
            }
        }
        if self.done { Err(Done) } else { Ok(()) }
    }

    fn flush(&mut self) {
        let pending = std::mem::take(&mut self.pending);
        if self.done || pending.is_empty() {
            return;
        }
        let (bank, grades) = (&self.bank, &self.grades);
        let outcomes: Vec<Option<Circuit>> = if pending.len() == 1 {
            vec![circuit(bank, grades, &pending[0], &mut self.scratch)]
        } else {
            pending.par_iter().map_init(Scratch::default, |s, flag| circuit(bank, grades, flag, s)).collect()
        };
        for candidate in outcomes.into_iter().flatten() {
            let score = (candidate.terms[candidate.terms.len() - 1].1, candidate.terms.len(), candidate.condition);
            if let Some((best, _)) = &self.best
                && score.partial_cmp(best).is_some_and(|o| o.is_ge())
            {
                continue;
            }
            let found = recover_circuit(&self.bank, &candidate, self.x, &self.columns, self.observed, self.unit, self.spread);
            if let Some(result) = found {
                let first = result.order == 1;
                self.best = Some((score, result));
                if first {
                    self.done = true;
                    return;
                }
            }
        }
    }

    fn flat(&mut self, words: &[Word]) -> Flow {
        let a = self.unique(&[&[UNIT], words].concat());
        for order in [1, 2, 4] {
            let width = self.cap / (order + 1);
            if order < 4 && a.len() <= self.cap / (2 * order + 1) {
                continue;
            }
            self.emit(vec![head(&a, width).to_vec(); order + 1])?;
        }
        Ok(())
    }

    fn moving(&mut self, words: &[Word], shifts: &[Word], order: usize) -> Flow {
        let h = self.unique(&[&[UNIT], shifts].concat());
        let h = head(&h, (self.cap - 1) / (order + 1));
        let lower: Vec<Vec<Word>> = (1..order).rev().map(|k| self.bank.powers(h, k)).collect();
        let room = self.cap - lower.iter().map(Vec::len).sum::<usize>() - 1;
        let top = self.bank.powers(h, order);
        let base = self.unique(&[&top[..], words].concat());
        let mut flag = vec![head(&base, room).to_vec()];
        flag.extend(lower);
        flag.push(vec![UNIT]);
        self.emit(flag)
    }

    fn flags(&mut self) -> Flow {
        let (d, cap, thorough) = (self.bank.d, self.cap, self.thorough);
        let poly = self.bank.poly.clone();
        let simple = self.bank.simple.clone();
        let pairs = self.bank.pairs.clone();
        let raw: Vec<Word> = poly[1..=d].to_vec();
        let squares: Vec<Word> = raw.iter().map(|&w| self.bank.words.product(w, w)).collect();
        let diagonal = [&[UNIT], &raw[..], &squares, &simple].concat();
        let core = [&poly[..], &simple].concat();
        let raw_simple = [&raw[..], &simple].concat();
        let core_pairs = [&core[..], &pairs].concat();
        self.flat(&diagonal)?;
        self.flat(&core)?;
        self.moving(&core, &raw_simple, 2)?;
        self.moving(&core, &raw, 3)?;
        self.flat(&core_pairs)?;
        if thorough {
            for power in [3, 4] {
                self.moving(&core, &raw_simple, power)?;
            }
            if d <= 2 {
                for chunk in simple.chunks(d) {
                    let compact = [&poly[..], chunk].concat();
                    self.flat(&compact)?;
                    self.moving(&compact, &raw, 2)?;
                }
            }
            for power in [2, 3, 4] {
                let a = head(&core_pairs, cap / 2).to_vec();
                let mut flag = vec![a.clone()];
                flag.resize(power, Vec::new());
                flag.push(a);
                self.emit(flag)?;
            }
            let cubes = self.bank.multiply(&raw, 3);
            self.flat(&[&poly[..], &cubes].concat())?;
            if diagonal.len() < cap {
                let mut mixed = core.clone();
                for &a in &raw {
                    for &b in &simple {
                        mixed.push(self.bank.words.product(a, b));
                    }
                }
                self.emit(vec![head(&mixed, cap - diagonal.len()).to_vec(), diagonal.clone()])?;
            }
        }

        let (words, a) = self.bank.screen(thorough);
        let m = self.bank.m;
        let primary = core.len() + pairs.len() - 1;
        let mut probes = vec![(1, primary), (0, words.len()), (1, words.len()), (2, words.len())];
        if thorough {
            probes.extend([(0, primary), (1, primary + raw.len() * simple.len()), (3, words.len())]);
        }
        let mut tried: Vec<(usize, usize)> = Vec::new();
        for (order, width) in probes {
            if tried.contains(&(order, width)) {
                continue;
            }
            tried.push((order, width));
            let grades = powers(&self.t, order);
            let target = if order > 0 { &grades[order][..] } else { &self.t[..] };
            let path: Vec<Word> = pursue(&a, width, m, &grades, target, 20.min(cap / 6)).into_iter().map(|i| words[i]).collect();
            let mut generators: Vec<u16> = Vec::new();
            for &w in &path {
                for &k in self.bank.words.get(w) {
                    if !generators.contains(&k) {
                        generators.push(k);
                    }
                }
            }
            let factors: Vec<Word> = generators.iter().map(|&k| self.bank.words.intern(&[k])).collect();
            let mut axes: Vec<u16> = Vec::new();
            for &w in &path {
                for &k in self.bank.words.get(w) {
                    for &j in self.bank.atoms[k as usize].axes() {
                        if !axes.contains(&j) {
                            axes.push(j);
                        }
                    }
                }
            }
            let mut families = Vec::new();
            for &j in &axes {
                families.push(self.bank.words.intern(&[j, j]));
                families.extend_from_slice(&self.bank.families[j as usize]);
            }
            let (path8, factors8) = (head(&path, 8), head(&factors, 8));
            let neighborhood = self.unique(&[&[UNIT], path8, factors8, &families, &path, &diagonal].concat());
            self.flat(&neighborhood)?;
            self.moving(&neighborhood, &[path8, factors8, &families].concat(), 2)?;
            self.flat(&[&path[..], &core, &pairs].concat())?;
            let exchanged = self.bank.exchanges(head(&path, 5));
            let nearby = self.unique(&[path8, &exchanged].concat());
            let base = self.unique(&[&[UNIT], &families[..], &diagonal].concat());
            let base = head(&base, cap / 2).to_vec();
            let wide = self.unique(&[&[UNIT], &nearby[..], &base, &core].concat());
            self.emit(vec![head(&wide, cap - base.len()).to_vec(), base.clone()])?;
            if thorough {
                self.moving(&neighborhood, &[path8, factors8].concat(), 3)?;
                self.flat(&[&nearby[..], &base].concat())?;
                self.moving(&[&path[..], &diagonal].concat(), &[head(&path, 6), &raw].concat(), 2)?;
                let (mut groups, mut products) = (Vec::new(), Vec::new());
                for &w in path8 {
                    let mut pair: Vec<u16> = Vec::new();
                    for &k in self.bank.words.get(w) {
                        for &j in self.bank.atoms[k as usize].axes() {
                            if !pair.contains(&j) {
                                pair.push(j);
                            }
                        }
                    }
                    pair.sort_unstable();
                    if let [i, j] = pair[..] {
                        groups.extend_from_slice(&self.bank.families[self.bank.pair_key(i as usize, j as usize)]);
                        for (j, k) in [(i, j), (j, i)] {
                            let single = self.bank.words.intern(&[j]);
                            for at in 0..self.bank.families[k as usize].len() {
                                let u = self.bank.families[k as usize][at];
                                products.push(self.bank.words.product(single, u));
                            }
                        }
                    }
                }
                self.moving(&[&groups[..], &base].concat(), &[head(&path, 5), &raw].concat(), 2)?;
                let completed = self.unique(&[&[UNIT], head(&path, 5), &products, &base].concat());
                self.emit(vec![head(&completed, cap - base.len()).to_vec(), base.clone()])?;

                if order <= 1 {
                    for &anchor in head(&path, 3) {
                        let used: Vec<u16> = self.bank.words.get(anchor).iter().flat_map(|&k| self.bank.atoms[k as usize].axes().to_vec()).collect();
                        let rest: Vec<Word> = base
                            .iter()
                            .copied()
                            .filter(|&w| self.bank.words.get(w).iter().all(|&k| self.bank.atoms[k as usize].axes().iter().all(|j| !used.contains(j))))
                            .collect();
                        let carriers = head(&rest, (cap - raw.len()) / 4).to_vec();
                        let times: Vec<Word> = carriers.iter().map(|&w| self.bank.words.product(anchor, w)).collect();
                        let twice: Vec<Word> = times.iter().map(|&w| self.bank.words.product(anchor, w)).collect();
                        let bottom = self.unique(&[&carriers[..], &twice].concat());
                        let middle = self.unique(&[&times[..], &raw].concat());
                        self.emit(vec![bottom, middle, carriers])?;
                        let shifts = [&[anchor], head(&rest, cap / 4 - 1)].concat();
                        let products: Vec<Word> = shifts.iter().map(|&w| self.bank.words.product(anchor, w)).collect();
                        let squared = self.bank.powers(&shifts, 2);
                        let bottom = self.unique(&[&shifts[..], &products, &squared, &base].concat());
                        self.emit(vec![head(&bottom, cap - shifts.len() - 1).to_vec(), shifts, vec![UNIT]])?;
                    }
                }
            }
            for seeds in [&path, &factors] {
                let g = [&[UNIT], head(seeds, 14.min((cap as f64 * 1.4).sqrt() as usize))].concat();
                let square = self.bank.multiply(&g, 2);
                if square.len() + 2 * g.len() <= cap {
                    self.emit(vec![square.clone(), g.clone(), g.clone()])?;
                    self.emit(vec![square.clone(), Vec::new(), g.clone(), Vec::new(), g.clone()])?;
                    if thorough {
                        self.emit(vec![square.clone(), g.clone(), g.clone(), vec![UNIT]])?;
                        let wide = self.unique(&[&square[..], &diagonal].concat());
                        self.emit(vec![head(&wide, cap - g.len() - 1).to_vec(), g.clone(), vec![UNIT]])?;
                    }
                }
                if thorough {
                    let h = head(&g, 8).to_vec();
                    let (cubes, squares) = (self.bank.multiply(&h, 3), self.bank.multiply(&h, 2));
                    self.emit(vec![cubes, squares, h, vec![UNIT]])?;
                    self.flat(&[&square[..], &core].concat())?;
                }
            }
        }
        Ok(())
    }
}

pub fn recover(x: &Mat, y: &[f64], thorough: bool) -> Option<JetRelation> {
    let (n, d) = x.shape();
    if y.len() != n || !x.is_finite() || !linalg::all_finite(y) {
        return None;
    }
    if n < 64 || !(1..=20).contains(&d) {
        return None;
    }
    let rows = Generator::new(59171).permutation(n);
    let cut = 448.min(7 * n / 8);
    let (fit, audit) = rows.split_at(cut);
    let fitted = x.select_rows(fit);
    let observed: Vec<f64> = fit.iter().map(|&i| y[i]).collect();
    let spread = linalg::std(&observed);
    let magnitude: Vec<f64> = observed.iter().map(|v| v.abs()).collect();
    let unit = spread.max(linalg::median(&magnitude));
    if !unit.is_finite() || spread <= 1e-10 * unit || (0..d).any(|j| linalg::ptp(&fitted.col(j)) == 0.) {
        return None;
    }
    let mut bank = Bank::new(&fitted);
    if bank.aliased() {
        return None;
    }
    let t: Vec<f64> = observed.iter().map(|v| v / unit).collect();
    let cap = (cut - 16).min(if thorough { 248 } else { 172 });
    let grades = (0..=4).map(|order| powers(&t, order)).collect();
    let mut search = Search {
        bank,
        x: &fitted,
        columns: Columns::new(&fitted),
        observed: &observed,
        t,
        unit,
        spread,
        cap,
        thorough,
        grades,
        seen: FxHashSet::default(),
        pending: Vec::new(),
        batch: 1,
        best: None,
        done: false,
        stamp: Vec::new(),
        epoch: 0,
        scratch: Scratch::default(),
    };
    if search.flags().is_ok() {
        search.flush();
    }
    let (_, mut result) = search.best?;
    let held = x.select_rows(audit);
    let held_y: Vec<f64> = audit.iter().map(|&i| y[i]).collect();
    let (residual, margin) = result.measure(&held, &held_y)?;
    if result.expression.is_some() && !signed(result.expression.as_ref(), &Columns::new(&held), &held_y, spread) {
        return None;
    }
    result.diagnostics.audit_residual = max(&residual);
    result.diagnostics.margin = result.diagnostics.margin.min(min(&margin));
    Some(result)
}
