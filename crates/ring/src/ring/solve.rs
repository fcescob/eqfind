use std::cell::OnceCell;
use std::sync::Arc;

use eqfind_core::Mat;
use eqfind_core::linalg;

use super::frame::{Profile, block_width, features, profile, terms};
use super::letters::Letter;
use crate::kernel::{axpy, dot, dots, norm, project_out, subtract};
use crate::lm::{self, Residuals};
use crate::observables::{monomials, words};

#[derive(Clone, Debug)]
pub(super) struct Trial {
    pub nodes: Vec<Arc<Letter>>,
    pub theta: Vec<f64>,
    pub loss: f64,
    pub degree: usize,
}

impl Trial {
    pub fn root(degree: usize) -> Trial {
        Trial { nodes: Vec::new(), theta: Vec::new(), loss: 1., degree }
    }
}

struct Base {
    features: Mat,
    degenerate: bool,
    q: Option<Vec<f64>>,
    inverse_norm: f64,
}

impl Base {
    fn new(x: &Mat, terms: &[Vec<usize>]) -> Base {
        let features = features(x, terms);
        let norms = features.col_norms();
        let mut base = Base { features, degenerate: false, q: None, inverse_norm: f64::INFINITY };
        if norms.iter().any(|&v| !v.is_finite() || v < 1e-12) {
            base.degenerate = true;
            return base;
        }
        let (n, m) = base.features.shape();
        if n < m {
            return base;
        }
        let scaled = Mat::from_fn(n, m, |i, j| base.features[(i, j)] / norms[j]);
        let (q, r) = linalg::qr(&scaled);
        if let Some(inverse) = upper_inverse(r.as_slice(), m) {
            base.inverse_norm = dot(&inverse, &inverse);
            base.q = Some(q.t().into_vec());
        }
        base
    }

    fn width(&self) -> usize {
        self.features.cols()
    }
}

fn upper_inverse(r: &[f64], m: usize) -> Option<Vec<f64>> {
    let mut inv = vec![0.; m * m];
    for j in 0..m {
        let pivot = r[j * m + j];
        if pivot == 0. || !pivot.is_finite() {
            return None;
        }
        inv[j * m + j] = 1. / pivot;
        for i in (0..j).rev() {
            let mut s = 0.;
            for k in i + 1..=j {
                s += r[i * m + k] * inv[k * m + j];
            }
            inv[i * m + j] = -s / r[i * m + i];
        }
    }
    inv.iter().all(|v| v.is_finite()).then_some(inv)
}

pub(super) struct Chart {
    x: Mat,
    columns: Vec<Vec<f64>>,
    bases: [OnceCell<Base>; 3],
}

impl Chart {
    pub fn new(x: Mat) -> Chart {
        let columns = x.columns();
        Chart { x, columns, bases: [OnceCell::new(), OnceCell::new(), OnceCell::new()] }
    }

    pub fn x(&self) -> &Mat {
        &self.x
    }

    pub fn dimension(&self) -> usize {
        self.x.cols()
    }

    fn base(&self, degree: usize) -> &Base {
        let which = match degree {
            0 => 0,
            3 => 2,
            _ => 1,
        };
        self.bases[which].get_or_init(|| Base::new(&self.x, &words(self.x.cols(), which)))
    }
}

struct Node<'a> {
    letter: &'a Letter,
    start: usize,
    stop: usize,
    fixed: Vec<Vec<f64>>,
    moving: Vec<Vec<f64>>,
}

enum Readout {
    Bad,
    Split { r: Vec<f64>, coefficients: Vec<f64> },
    Full { profile: Profile, basis: Vec<Vec<f64>> },
}

struct Objective<'a> {
    chart: &'a Chart,
    t: &'a [f64],
    base: &'a Base,
    nodes: Vec<Node<'a>>,
    fixed_terms: usize,
    varying: Vec<Vec<(usize, Option<usize>)>>,
    words: Vec<Vec<usize>>,
    outside: Vec<f64>,

    theta: Vec<f64>,
    evaluated: bool,
    arguments: Vec<Vec<f64>>,
    values: Vec<Vec<f64>>,
    raw: Vec<f64>,
    norms: Vec<f64>,
    columns: Vec<f64>,
    readout: Readout,
    residual: Vec<f64>,
    carried: Vec<Vec<f64>>,
    slopes: Vec<Vec<f64>>,
    correction: Vec<f64>,
    coefficients: Vec<f64>,
}

impl<'a> Objective<'a> {
    fn new(chart: &'a Chart, t: &'a [f64], letters: &'a [Arc<Letter>], degree: usize, terms: &[Vec<usize>]) -> Self {
        let (n, d) = chart.x.shape();
        let base = chart.base(degree);
        let mut nodes = Vec::with_capacity(letters.len());
        let mut start = 0;
        for (k, letter) in letters.iter().enumerate() {
            let center = &letter.center;
            let width = block_width(d + k, letter.degree);
            let (fixed, moving) = if letter.degree == 1 {
                let fixed = (0..d).map(|j| chart.columns[j].iter().map(|v| v - center[j]).collect()).collect();
                (fixed, vec![vec![0.; n]; k])
            } else if k == 0 {
                let block = monomials(&chart.x, 2);
                ((0..width).map(|j| (0..n).map(|i| block[(i, j + 1)] - center[j]).collect()).collect(), Vec::new())
            } else {
                (Vec::new(), vec![vec![0.; n]; width])
            };
            let stop = start + letter.initial.len();
            nodes.push(Node { letter, start, stop, fixed, moving });
            start = stop;
        }

        let fixed_terms = terms.iter().take_while(|w| w.last().is_none_or(|&c| c < d)).count();
        let words: Vec<Vec<usize>> = terms[fixed_terms..].to_vec();
        let varying = words
            .iter()
            .map(|w| match w.as_slice() {
                [l] => vec![(l - d, None)],
                [i, l] if *i < d => vec![(l - d, Some(*i))],
                [i, l] => vec![(l - d, Some(*i)), (i - d, Some(*l))],
                _ => unreachable!("readout words have one or two letters"),
            })
            .collect();

        let mut coefficients = vec![0.; base.width() + words.len()];
        let mut outside = t.to_vec();
        if let Some(q) = &base.q {
            project_out(q, &mut outside, &mut coefficients);
            project_out(q, &mut outside, &mut coefficients);
        }
        let count = letters.len();
        let varying_count = words.len();
        Objective {
            chart,
            t,
            base,
            nodes,
            fixed_terms,
            raw: vec![0.; n * words.len()],
            columns: vec![0.; n * words.len()],
            norms: vec![0.; words.len()],
            varying,
            words,
            outside,
            theta: vec![f64::NAN; start],
            evaluated: false,
            arguments: vec![vec![0.; n]; count],
            values: vec![vec![0.; n]; count],
            readout: Readout::Bad,
            residual: vec![2.; n],
            carried: vec![vec![0.; n]; count],
            slopes: vec![vec![0.; n]; count],
            correction: vec![0.; varying_count * start],
            coefficients,
        }
    }

    fn coordinate(&self, c: usize) -> &[f64] {
        let d = self.chart.x.cols();
        if c < d { &self.chart.columns[c] } else { &self.values[c - d] }
    }

    fn forward(&mut self) -> bool {
        let d = self.chart.x.cols();
        for k in 0..self.nodes.len() {
            let (done, rest) = self.values.split_at_mut(k);
            let node = &mut self.nodes[k];
            let center = &node.letter.center;
            let p = &self.theta[node.start..node.stop];
            if node.letter.degree == 1 {
                for ((column, value), &c) in node.moving.iter_mut().zip(done.iter()).zip(&center[d..]) {
                    for (o, &v) in column.iter_mut().zip(value) {
                        *o = v - c;
                    }
                }
            } else if k > 0 {
                let m = d + k;
                let frame = |c: usize| if c < d { &self.chart.columns[c] } else { &done[c - d] };
                let mut at = 0;
                for a in 0..m {
                    for (o, &v) in node.moving[at].iter_mut().zip(frame(a)) {
                        *o = v - center[at];
                    }
                    at += 1;
                }
                for a in 0..m {
                    for b in a..m {
                        for ((o, &u), &v) in node.moving[at].iter_mut().zip(frame(a)).zip(frame(b)) {
                            *o = u * v - center[at];
                        }
                        at += 1;
                    }
                }
            }
            let argument = &mut self.arguments[k];
            argument.fill(0.);
            for (column, &w) in node.fixed.iter().chain(&node.moving).zip(p) {
                axpy(w, column, argument);
            }
            let kind = node.letter.kind;
            if kind.bias() {
                let offset = p[p.len() - 1];
                argument.iter_mut().for_each(|a| *a += offset);
            }
            if !argument.iter().all(|v| v.is_finite()) || !kind.admits(argument) {
                return false;
            }
            for (f, &a) in rest[0].iter_mut().zip(argument.iter()) {
                *f = kind.value(a);
            }
        }
        true
    }

    fn evaluate(&mut self, theta: &[f64]) {
        self.theta.copy_from_slice(theta);
        self.evaluated = true;
        self.readout = Readout::Bad;
        self.residual.fill(2.);
        if self.base.degenerate || !self.forward() {
            return;
        }
        let (n, d) = self.chart.x.shape();
        let mut columns = std::mem::take(&mut self.raw);
        let mut norms = std::mem::take(&mut self.norms);
        for ((column, length), w) in columns.chunks_exact_mut(n).zip(&mut norms).zip(&self.words) {
            match w.as_slice() {
                [l] => column.copy_from_slice(&self.values[l - d]),
                [i, l] => {
                    let (a, b) = (self.coordinate(*i), &self.values[l - d]);
                    for ((c, &u), &v) in column.iter_mut().zip(a).zip(b) {
                        *c = u * v;
                    }
                }
                _ => unreachable!("readout words have one or two letters"),
            }
            *length = dot(column, column).sqrt();
        }
        self.raw = columns;
        self.norms = norms;
        if self.norms.iter().any(|&v| !v.is_finite() || v < 1e-12) {
            return;
        }
        if !self.split() {
            self.full();
        }
    }

    fn split(&mut self) -> bool {
        let base = self.base;
        let Some(q) = &base.q else { return false };
        let n = self.chart.x.rows();
        let count = self.norms.len();
        let width = base.width();
        let mut r = vec![0.; count * count];
        for j in 0..count {
            let (done, rest) = self.columns.split_at_mut(j * n);
            let column = &mut rest[..n];
            let scale = self.norms[j];
            for (v, &source) in column.iter_mut().zip(&self.raw[j * n..(j + 1) * n]) {
                *v = source / scale;
            }
            let mut before = 1.;
            for _ in 0..2 {
                project_out(q, column, &mut self.coefficients);
                let along = &mut self.coefficients[width..width + j];
                dots(done, column, along);
                subtract(done, along, column);
                for (i, c) in along.iter().enumerate() {
                    r[i * count + j] += c;
                }
                let after = norm(column);
                if after >= 0.1 * before {
                    break;
                }
                before = after;
            }
            let length = norm(column);
            if !(length > 0.) || !length.is_finite() {
                return false;
            }
            column.iter_mut().for_each(|v| *v /= length);
            r[j * count + j] = length;
        }
        let Some(inverse) = upper_inverse(&r, count) else { return false };
        let b = dot(&inverse, &inverse);
        let total = (self.fixed_terms + count) as f64;
        if !((base.inverse_norm * (1. + count as f64 * b) + b) * total <= 1e18) {
            return false;
        }
        let rest = &mut self.carried[0];
        rest.copy_from_slice(&self.outside);
        let mut coefficients = vec![0.; count];
        dots(&self.columns, rest, &mut coefficients);
        subtract(&self.columns, &coefficients, rest);
        for (out, v) in self.residual.iter_mut().zip(rest.iter()) {
            *out = -v;
        }
        self.readout = Readout::Split { r, coefficients };
        true
    }

    fn full(&mut self) {
        let n = self.chart.x.rows();
        let fixed = self.fixed_terms;
        let mut f = Mat::zeros(n, fixed + self.norms.len());
        for i in 0..n {
            let row = f.row_mut(i);
            row[..fixed].copy_from_slice(self.base.features.row(i));
            for (v, column) in row[fixed..].iter_mut().zip(self.raw.chunks_exact(n)) {
                *v = column[i];
            }
        }
        if let Some(profile) = profile(&f, self.t) {
            self.residual.copy_from_slice(&profile.residual);
            let basis = profile.basis.columns();
            self.readout = Readout::Full { profile, basis };
        }
    }

    fn pull(&self, m: usize, l: usize, source: &[f64], target: &mut [f64]) {
        let d = self.chart.x.cols();
        let node = &self.nodes[m];
        let p = &self.theta[node.start..node.stop];
        axpy(p[d + l], source, target);
        if node.letter.degree == 2 {
            let width = d + m;
            let mut at = width;
            for a in 0..width {
                for b in a..width {
                    for (hit, other) in [(a, b), (b, a)] {
                        if hit == d + l {
                            let rate = p[at];
                            for ((o, &s), &v) in target.iter_mut().zip(source).zip(self.coordinate(other)) {
                                *o += rate * v * s;
                            }
                        }
                    }
                    at += 1;
                }
            }
        }
    }

    fn backward(&mut self, top: usize, slopes: &[Vec<f64>]) {
        for l in (0..=top).rev() {
            let mut target = std::mem::take(&mut self.carried[l]);
            for m in l + 1..=top {
                self.pull(m, l, &self.carried[m], &mut target);
            }
            target.iter_mut().zip(&slopes[l]).for_each(|(v, s)| *v *= s);
            self.carried[l] = target;
        }
    }

    fn derivative(&mut self, out: &mut [f64]) {
        let n = self.chart.x.rows();
        let size = self.theta.len();
        let count = self.norms.len();
        let letters = self.nodes.len();
        let weights: Vec<f64> = match &self.readout {
            Readout::Bad => {
                out.fill(0.);
                return;
            }
            Readout::Split { r, coefficients } => {
                let mut b = coefficients.clone();
                for j in (0..count).rev() {
                    for k in j + 1..count {
                        b[j] -= r[j * count + k] * b[k];
                    }
                    b[j] /= r[j * count + j];
                }
                b.iter().zip(&self.norms).map(|(b, s)| b / s).collect()
            }
            Readout::Full { profile, .. } => profile.weights[self.fixed_terms..].to_vec(),
        };
        let mut slopes = std::mem::take(&mut self.slopes);
        for ((slope, node), (t, f)) in slopes.iter_mut().zip(&self.nodes).zip(self.arguments.iter().zip(&self.values)) {
            let kind = node.letter.kind;
            for ((s, &t), &f) in slope.iter_mut().zip(t).zip(f) {
                *s = kind.slope(t, f);
            }
        }

        for l in 0..letters {
            let mut gain = std::mem::take(&mut self.carried[l]);
            gain.fill(0.);
            for (parts, &w) in self.varying.iter().zip(&weights) {
                for &(letter, factor) in parts {
                    if letter == l {
                        match factor {
                            None => gain.iter_mut().for_each(|g| *g += w),
                            Some(c) => axpy(w, self.coordinate(c), &mut gain),
                        }
                    }
                }
            }
            self.carried[l] = gain;
        }
        self.backward(letters - 1, &slopes);
        for (l, node) in self.nodes.iter().enumerate() {
            let e = &self.carried[l];
            let columns = out[node.start * n..node.stop * n].chunks_exact_mut(n);
            for (target, source) in columns.zip(node.fixed.iter().chain(&node.moving).map(Some).chain(std::iter::once(None))) {
                match source {
                    Some(column) => target.iter_mut().zip(e).zip(column).for_each(|((o, &e), &a)| *o = e * a),
                    None => target.copy_from_slice(e),
                }
            }
        }

        let mut correction = std::mem::take(&mut self.correction);
        correction.fill(0.);
        for v in 0..count {
            let top = self.varying[v].iter().map(|&(l, _)| l).max().expect("a word with a letter");
            for l in 0..=top {
                let mut weight = std::mem::take(&mut self.carried[l]);
                weight.fill(0.);
                for &(letter, factor) in &self.varying[v] {
                    if letter == l {
                        match factor {
                            None => weight.copy_from_slice(&self.residual),
                            Some(c) => weight.iter_mut().zip(&self.residual).zip(self.coordinate(c)).for_each(|((o, &r), &f)| *o += r * f),
                        }
                    }
                }
                self.carried[l] = weight;
            }
            self.backward(top, &slopes);
            let row = &mut correction[v * size..(v + 1) * size];
            for (l, node) in self.nodes.iter().enumerate().take(top + 1) {
                let e = &self.carried[l];
                let own = &mut row[node.start..node.stop];
                for (o, column) in own.iter_mut().zip(node.fixed.iter().chain(&node.moving)) {
                    *o = dot(e, column);
                }
                if node.letter.kind.bias() {
                    own[own.len() - 1] = e.iter().sum();
                }
            }
        }
        self.slopes = slopes;

        match &self.readout {
            Readout::Bad => {}
            Readout::Split { r, .. } => {
                let q = self.base.q.as_deref().expect("a split readout has a base");
                for j in 0..count {
                    let scale = self.norms[j];
                    let (done, rest) = correction.split_at_mut(j * size);
                    let row = &mut rest[..size];
                    row.iter_mut().for_each(|v| *v /= scale);
                    for i in 0..j {
                        axpy(-r[i * count + j], &done[i * size..(i + 1) * size], row);
                    }
                    let pivot = r[j * count + j];
                    row.iter_mut().for_each(|v| *v /= pivot);
                }
                let (inside, along) = self.coefficients.split_at_mut(self.base.width());
                let along = &mut along[..count];
                for (p, column) in out.chunks_exact_mut(n).enumerate() {
                    project_out(q, column, inside);
                    dots(&self.columns, column, along);
                    for (j, a) in along.iter_mut().enumerate() {
                        *a += correction[j * size + p];
                    }
                    subtract(&self.columns, along, column);
                }
            }
            Readout::Full { profile, basis } => {
                let mut inside = vec![0.; basis.len()];
                for (p, column) in out.chunks_exact_mut(n).enumerate() {
                    for (a, (c, u)) in inside.iter_mut().zip(basis).enumerate() {
                        *c = dot(u, column);
                        for v in 0..count {
                            *c += profile.inverse[(self.fixed_terms + v, a)] * correction[v * size + p];
                        }
                    }
                    for (c, u) in inside.iter().zip(basis) {
                        axpy(-c, u, column);
                    }
                }
            }
        }
        self.correction = correction;
    }
}

impl Residuals for Objective<'_> {
    fn residuals(&mut self, x: &[f64], out: &mut [f64]) {
        if !(self.evaluated && self.theta == x) {
            self.evaluate(x);
        }
        out.copy_from_slice(&self.residual);
    }

    fn jacobian(&mut self, out: &mut [f64]) {
        self.derivative(out);
    }
}

pub(super) fn solve(chart: &Chart, t: &[f64], nodes: &[Arc<Letter>], initial: &[f64], degree: usize, steps: usize) -> Option<Trial> {
    let (n, d) = chart.x.shape();
    if nodes.is_empty() {
        return None;
    }
    let terms = terms(d, nodes.len(), degree);
    if terms.len() + initial.len() + 8 >= n {
        return None;
    }
    let mut objective = Objective::new(chart, t, nodes, degree, &terms);
    objective.evaluate(initial);
    if matches!(objective.readout, Readout::Bad) {
        return None;
    }
    let options = lm::Options { ftol: 1e-13, xtol: 2e-13, gtol: 1e-13, max_nfev: steps };
    let solution = lm::least_squares(&mut objective, initial, n, &options)?;
    Some(Trial { nodes: nodes.to_vec(), theta: solution.x, loss: (2. * solution.cost).sqrt(), degree })
}
