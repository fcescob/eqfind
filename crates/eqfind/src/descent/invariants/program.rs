mod chirp;
mod fold;
mod gap;
mod laurent;
mod phase;
mod quotient;

use super::Chart;
use crate::blocks::Network;
use eqfind_core::linalg::{dot, lstsq_gelsy, max_abs, mean, norm, ptp};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_npz::Npz;
use std::sync::LazyLock;

const OPS: usize = 8;
const FEATURES: usize = 5 + 9 * OPS;
type Policy = Network<FEATURES, 25>;
static NET: LazyLock<[Policy; 2]> = LazyLock::new(|| {
    let npz = Npz::from_bytes(include_bytes!("../../../coordinates.npz")).expect("coordinate generator weights");
    [Policy::load(&npz, "axis"), Policy::load(&npz, "pair")]
});

fn center(a: &mut [f64]) {
    let avg = mean(a);
    for t in a.iter_mut() {
        *t -= avg;
    }
    let size = norm(a).max(1e-14);
    for t in a {
        *t /= size;
    }
}

fn sign(a: f64) -> f64 {
    if a == 0. { 0. } else { a.signum() }
}

struct Signal {
    signs: Vec<f64>,
    raw: Vec<f64>,
    clip: Vec<f64>,
    logs: Vec<f64>,
    summary: [f64; 5],
    mid: f64,
}
impl Signal {
    fn new(y: &[f64], learned: bool) -> Self {
        let n = y.len();
        let mut clip: Vec<_> = y.iter().map(|t| t.abs()).collect();
        let mid = clip.select_nth_unstable_by(n / 2, f64::total_cmp).1.max(1e-100);
        let peak = max_abs(y).max(1e-100);
        let mut logs = Vec::with_capacity(n);
        let mut summary = [mid.ln().clamp(-20., 20.), (peak / mid).ln().min(25.), 0., 0., 0.];
        for (i, &v) in y.iter().enumerate() {
            summary[2] += sign(v);
            summary[3] += f64::from(v.abs() <= 1. + 1e-9);
            summary[4] += f64::from(v.abs() < 1e-12);
            clip[i] = (v / mid).clamp(-2., 2.);
            logs.push(v.abs().max(1e-100).ln().clamp(-40., 40.));
        }
        for v in &mut summary[2..] {
            *v /= n as f64;
        }
        let mut raw = Vec::new();
        let mut signs = Vec::new();
        if learned {
            raw.extend(y.iter().map(|t| t / peak));
            center(&mut raw);
            signs.extend(y.iter().map(|&v| sign(v)));
        }
        center(&mut clip);
        center(&mut logs);
        Self { signs, raw, clip, logs, summary, mid }
    }
}

struct Word {
    values: Vec<f64>,
    features: Vec<f64>,
    scale: f64,
}
impl Word {
    fn new(values: Vec<f64>, learned: bool) -> Option<Self> {
        let scale = norm(&values) / (values.len() as f64).sqrt();
        if !(1e-50..1e50).contains(&scale) {
            return None;
        }
        let n = values.len();
        let mut features = Vec::with_capacity((2 + usize::from(learned)) * n);
        features.extend_from_slice(&values);
        center(&mut features);
        features.extend(values.iter().map(|v| v.abs().max(1e-100).ln()));
        center(&mut features[n..]);
        if learned {
            features.extend(values.iter().map(|&v| sign(v)));
        }
        Some(Self { values, features, scale })
    }
    fn fill(&self, s: &Signal, y: &[f64], learned: bool, out: &mut [f64]) {
        let (unit, rest) = self.features.split_at(y.len());
        let (logs, signs) = rest.split_at(y.len());
        out[1] = dot(&s.clip, unit);
        out[2] = dot(&s.logs, logs);
        if learned {
            out[0] = dot(&s.raw, unit);
            out[3] = (self.scale / s.mid).ln().clamp(-16., 16.);
            out[4] = dot(&s.signs, signs);
        }
        const LANES: usize = 8;
        let mut lanes = [[0.; LANES]; 2];
        let mut hits = [[0u64; LANES]; 2];
        // Vectorize across lanes, not successive chunks of the same reduction.
        // The array and the short final slice specialize separately.
        #[inline(never)]
        fn add<T: AsRef<[f64]>>(a: T, b: T, lanes: &mut [[f64; LANES]; 2], hits: &mut [[u64; LANES]; 2]) {
            for (l, (a, b)) in a.as_ref().iter().zip(b.as_ref()).enumerate() {
                let size = a.abs();
                for (k, rest) in [(a - b).abs(), (a + b).abs()].into_iter().enumerate() {
                    lanes[k][l] += (size - rest) / (size + rest + 1e-100);
                    hits[k][l] += u64::from(rest < 1e-10 * size);
                }
            }
        }
        let ((ys, y_rest), (vs, v_rest)) = (y.as_chunks::<LANES>(), self.values.as_chunks::<LANES>());
        ys.iter().zip(vs).for_each(|(a, b)| add(a, b, &mut lanes, &mut hits));
        add(y_rest, v_rest, &mut lanes, &mut hits);
        let [minus, plus] = lanes;
        out[5] = minus.iter().sum();
        out[6] = hits[0].iter().sum::<u64>() as f64;
        out[7] = plus.iter().sum();
        out[8] = hits[1].iter().sum::<u64>() as f64;
        for v in &mut out[4..] {
            *v /= y.len() as f64;
        }
    }
}

struct Operand {
    x: Expr,
    multiplier: Option<Expr>,
    words: [Option<Word>; OPS],
}
impl Operand {
    fn transform(op: usize, t: f64) -> f64 {
        match op {
            0 => t,
            1 => t * t,
            2 => t.abs().sqrt(),
            3 => t.abs().ln(),
            4 => t.sin(),
            5 => t.cos(),
            6 => t.recip(),
            _ => t.exp(),
        }
    }
    fn new(x: Expr, values: &[f64], learned: bool) -> Self {
        let words = std::array::from_fn(|op| Word::new(values.iter().map(|&v| Self::transform(op, v)).collect(), learned));
        Self { x, multiplier: None, words }
    }
    fn scaled(&self, values: &[f64], multiplier: Expr, factors: &[f64], learned: bool) -> Self {
        let words = std::array::from_fn(|op| {
            let v = if let Some(base) = &self.words[op] {
                base.values.iter().zip(factors).map(|(a, b)| a * b).collect()
            } else {
                // A rejected axis can still have an admissible scale after multiplication.
                values.iter().zip(factors).map(|(&t, b)| Self::transform(op, t) * b).collect()
            };
            Word::new(v, learned)
        });
        Self { x: self.x.clone(), multiplier: Some(multiplier), words }
    }
    fn expr(&self, op: usize) -> Expr {
        let x = &self.x;
        let t = match op {
            0 => x.clone(),
            1 => x.powi(2),
            2 => x.abs().sqrt(),
            3 => x.abs().log(),
            4 => x.sin(),
            5 => x.cos(),
            6 => x.powi(-1),
            _ => x.exp(),
        };
        if let Some(m) = &self.multiplier { m * t } else { t }
    }
    fn bounded_shift(cols: &Columns, y: &[f64], m: &[f64]) -> bool {
        (0..cols.dimension()).any(|j| {
            let x = cols.col(j);
            [1., -1.].into_iter().any(|sign| {
                let mut wide = false;
                for ((&t, &a), &s) in y.iter().zip(m).zip(x) {
                    if a == 0. || (t - sign * a * s).abs() > a.abs() * (1. + 1e-11) {
                        return false;
                    }
                    wide |= s.abs() > 1.;
                }
                wide
            })
        })
    }

    fn emit(&self, s: &Signal, y: &[f64], root: Option<&Columns>, learned: bool, mut offer: impl FnMut(usize, f64, f64)) {
        let mut features = [0.; FEATURES];
        features[..5].copy_from_slice(&s.summary);
        for (word, f) in self.words.iter().zip(features[5..].as_chunks_mut::<9>().0) {
            if let Some(word) = word {
                word.fill(s, y, learned, f);
            }
        }
        let pred = learned.then(|| NET[usize::from(self.multiplier.is_some())].probabilities(&features));
        for (j, f) in features[5..].as_chunks::<9>().0.iter().enumerate() {
            let Some(word) = &self.words[j] else {
                continue;
            };
            for k in 0..3 {
                let id = k * OPS + j;
                let evidence = if k == 2 {
                    if root.is_some_and(|cols| Self::bounded_shift(cols, y, &word.values)) { 2. } else { f[2] - 0.13 }
                } else {
                    let orient = if k == 0 { 1. } else { -1. };
                    if j == 0 && self.multiplier.is_none() && s.summary[3] < 1. && y.iter().zip(&word.values).all(|(t, v)| (t - orient * v).abs() <= 1. + 1e-11)
                    {
                        2.
                    } else {
                        0.35 * orient * f[1] + 0.65 * f[5 + 2 * k] + f[6 + 2 * k].sqrt()
                    }
                };
                let score = if let Some(p) = pred { 0.32 * evidence + 0.68 * p[id + 1] } else { evidence };
                if score > 0.08 || evidence > 0.1 {
                    offer(id, score, evidence);
                }
            }
        }
    }
}

struct Program {
    chart: Chart,
    score: f64,
    scales: usize,
    terms: Vec<Expr>,
    last: Option<(usize, usize)>,
}

impl Program {
    fn start(y: &[f64]) -> Self {
        Self {
            chart: Chart { values: y.to_vec(), outer: Expr::one(), trend: Expr::zero(), scale: Expr::one(), folded: false, reliable: vec![], merit: 0. },
            score: 0.,
            scales: 0,
            terms: Vec::new(),
            last: None,
        }
    }
    fn extend(&self, source: &Operand, token: &Token) -> Option<Self> {
        let (op, action) = (token.code % OPS, token.code / OPS);
        let word = source.words[op].as_ref()?;
        let c = &self.chart;
        let mut values = Vec::with_capacity(c.values.len());
        for (&a, &b) in c.values.iter().zip(&word.values) {
            let v = match action {
                0 => a - b,
                1 => a + b,
                _ => a / b,
            };
            if !v.is_finite() {
                return None;
            }
            values.push(v);
        }
        if ptp(&values) == 0. {
            return None;
        }
        let mut terms = self.terms.clone();
        let next = &c.scale * source.expr(op);
        let (trend, scale) = if action == 2 {
            (c.trend.clone(), next)
        } else {
            terms.push(next.clone());
            (if action == 0 { &c.trend + next } else { &c.trend - next }, c.scale.clone())
        };
        let merit = token.evidence;
        Some(Self {
            chart: Chart { values, outer: Expr::one(), trend, scale, folded: false, reliable: vec![], merit },
            score: token.score,
            scales: self.scales + usize::from(action == 2),
            terms,
            last: Some((token.operand, token.code)),
        })
    }
}

#[derive(Clone, Copy)]
struct Token {
    score: f64,
    evidence: f64,
    parent: usize,
    operand: usize,
    code: usize,
}

fn generate(x: &Mat, y: &[f64], full: bool, learned: bool) -> Vec<Program> {
    let cols = Columns::new(x);
    let d = x.cols();
    let width = if full { 12 } else { 6 };
    let mut operands = Vec::with_capacity(d * d);
    for j in 0..d {
        operands.push(Operand::new(Expr::sym(j), cols.col(j), learned));
    }
    for j in 0..d {
        for k in 0..d {
            if j != k {
                operands.push(operands[j].scaled(cols.col(j), Expr::sym(k), cols.col(k), learned));
            }
        }
    }
    let mut nodes = vec![Program::start(y)];
    let mut frontier = vec![0];
    let depth = if max_abs(y) > 1e40 {
        2
    } else if full {
        6
    } else {
        4
    };
    let mut proposals = Vec::<Token>::new();
    let mut geometric = Vec::<Token>::new();
    let mut registers = Vec::new();
    for _ in 0..depth {
        proposals.clear();
        geometric.clear();
        registers.clear();
        for &parent in &frontier {
            let h = &nodes[parent];
            let signal = Signal::new(&h.chart.values, learned);
            let mut visit = |index: usize, word: &Operand| {
                word.emit(&signal, &h.chart.values, (parent == 0).then_some(&cols), learned, |code, prob, evidence| {
                    if (code >= 2 * OPS && h.scales >= 2) || h.last.is_some_and(|(prev, action)| prev == index && action % OPS == code % OPS && action != code)
                    {
                        return;
                    }
                    let score = 0.55 * h.score + prob;
                    let evidence = 0.55 * h.chart.merit + evidence;
                    let token = Token { score, parent, operand: index, code, evidence };
                    let insert = |list: &mut Vec<Token>, pos: usize| {
                        if pos < width * 4 {
                            list.insert(pos, token);
                            list.truncate(width * 4);
                        }
                    };
                    let pos = proposals.partition_point(|p| p.score > score);
                    insert(&mut proposals, pos);
                    if learned {
                        let pos = geometric.partition_point(|p| p.evidence > evidence);
                        insert(&mut geometric, pos);
                    }
                });
            };
            for (i, a) in operands.iter().enumerate() {
                visit(i, a);
            }
            if h.terms.len() >= 2 {
                let t = &h.chart.trend;
                let arg = Operand::new(t.clone(), &cols.eval(t), learned);
                visit(operands.len() + registers.len(), &arg);
                registers.push(arg);
            }
        }
        frontier.clear();
        // The same emitted token can be in both rankings. Extend it only at its first position.
        let protected = &geometric[..geometric.len().min(width / 2)];
        let repeated = |t: &Token| protected.iter().any(|p| p.parent == t.parent && p.operand == t.operand && p.code == t.code);
        for token in protected.iter().chain(proposals.iter().filter(|t| !repeated(t))) {
            let op = if token.operand < operands.len() { &operands[token.operand] } else { &registers[token.operand - operands.len()] };
            let Some(mut p) = nodes[token.parent].extend(op, token) else { continue };
            if token.operand >= operands.len() {
                p.last = None;
            }
            if nodes.iter().any(|q| q.chart.trend == p.chart.trend && q.chart.scale == p.chart.scale) {
                continue;
            }
            frontier.push(nodes.len());
            nodes.push(p);
            if frontier.len() == width {
                break;
            }
        }
        if frontier.is_empty() {
            break;
        }
    }
    nodes
}

fn release(cols: &Columns, y: &[f64], p: &Program) -> Option<Expr> {
    if p.terms.is_empty() || max_abs(y) > 1e30 {
        return None;
    }
    let mut terms = vec![Expr::one()];
    terms.extend_from_slice(&p.terms);
    if p.scales > 0 {
        terms.push(p.chart.scale.clone());
    }
    let a = Mat::from_cols(&terms.iter().map(|e| cols.eval(e)).collect::<Vec<_>>());
    if !a.is_finite() {
        return None;
    }
    let fit = lstsq_gelsy(&a, y, Some(1e-12)).ok()?;
    if fit.rank < terms.len() || !a.row_iter().zip(y).all(|(r, t)| (dot(r, &fit.x) - t).abs() < 1e-9 * (1. + t.abs())) {
        return None;
    }
    let threshold = norm(y) * 1e-12;
    let sizes = a.col_norms();
    for number in [super::super::rational as fn(f64) -> Expr, Expr::float] {
        let law = Expr::sum(terms.iter().zip(&fit.x).zip(&sizes).filter(|&((_, &c), &s)| c.abs() * s > threshold).map(|((t, &c), _)| number(c) * t));
        if cols.eval(&law).iter().zip(y).all(|(a, b)| (a - b).abs() <= 1e-11 * (1. + b.abs())) {
            return Some(law);
        }
    }
    None
}

pub(crate) fn propose(x: &Mat, y: &[f64], full: bool, learned: bool, calibration: impl FnOnce() -> (Mat, Vec<f64>)) -> Option<Expr> {
    if !(96..=128).contains(&x.rows()) || !(2..=8).contains(&x.cols()) || max_abs(x.as_slice()) > 1e10 || max_abs(y) < 1e-50 || ptp(y) == 0. {
        return None;
    }
    let programs = generate(x, y, full, learned);
    if let Some(p) =
        programs.iter().skip(1).filter(|p| p.scales == 0 && p.terms.len() <= 2).max_by_key(|p| p.chart.values.iter().filter(|t| t.abs() < 1e-10).count())
        && p.chart.values.iter().filter(|t| t.abs() < 1e-10).count() >= y.len() / 10
    {
        let (cx, cy) = calibration();
        if let Some(law) = quotient::propose(&cx, &cy, &p.chart.trend) {
            return Some(law);
        }
    }
    if max_abs(y) > 1e40 {
        return None;
    }
    let cols = Columns::new(x);
    if let Some(law) = fold::propose(x, &cols, y).or_else(|| gap::propose(x, &cols, y)).or_else(|| laurent::propose(x, &cols, y)) {
        return Some(law);
    }
    let join = super::super::Join::new(x, y);
    for p in programs.iter().skip(1) {
        if let Some(law) = release(&cols, y, p) {
            return Some(law);
        }
        if let Some(join) = &join {
            let z = &p.chart.values;
            if let Some(law) = join.lookup(z, |e| p.chart.restore(e)) {
                return Some(law);
            }
            if z.iter().all(|v| *v >= 0.) || z.iter().all(|v| *v <= 0.) {
                let sign = if z.iter().any(|t| *t < 0.) { -1i64 } else { 1 };
                let squared: Vec<_> = z.iter().map(|t| t * t).collect();
                if let Some(law) = join.lookup(&squared, |e| p.chart.restore(sign * &e.sqrt())) {
                    return Some(law);
                }
            }
        }
    }
    for p in programs.iter().skip(1).filter(|p| ptp(&p.chart.values) > 0.6 && max_abs(&p.chart.values) <= 1. + 1e-10).take(3) {
        if let Some(wave) = chirp::propose(x, &p.chart.values).or_else(|| phase::propose(x, &p.chart.values)) {
            return Some(p.chart.restore(wave));
        }
    }
    let charts: Vec<_> = programs.into_iter().skip(1).map(|p| p.chart).collect();
    super::decode(x, y, &charts, full, true, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::check::fvu;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn sample(seed: u64) -> Mat {
        let mut x = Mat::from_vec(128, 5, Generator::new(seed).uniform_vec(-4., 4., 640));
        for i in 0..128 {
            x[(i, 1)] = 0.1 + x[(i, 1)].abs();
        }
        x
    }

    #[test]
    fn bounded_wave_survives_selection_on_response_magnitude() {
        let truth = parse("x3*x0*(-x1+sin(x0*x2*x4+1.315*x3**2-x2))").unwrap();
        let rows = Generator::new(442).uniform_vec(-8., 8., 5 * 1024);
        let selected = rows.as_chunks::<5>().0.iter().filter(|&x| truth.eval_at(x).abs() < 32.).take(128).flatten().copied().collect();
        let x = Mat::from_vec(128, 5, selected);
        let y = Columns::new(&x).eval(&truth);
        let fresh = Columns::new(&sample(341));
        for learned in [true, false] {
            let law = propose(&x, &y, false, learned, || (x.clone(), y.clone())).unwrap();
            assert!(fvu(&fresh.eval(&law), &fresh.eval(&truth)).unwrap() < 1e-20);
        }
    }

    #[test]
    fn conditional_programs_recover_compositions_and_unknown_coefficients() {
        let x = sample(417);
        let test = Columns::new(&sample(912));
        for text in ["x2*x4+0.8741*x3*cos(x0)-1.732*x1", "x1*(x2-x4+0.92*x0*sin(x3))"] {
            let truth = parse(text).unwrap();
            let y = Columns::new(&x).eval(&truth);
            let found = propose(&x, &y, true, true, || (x.clone(), y.clone())).unwrap_or_else(|| panic!("no solution: {text}"));
            assert!(fvu(&test.eval(&found), &test.eval(&truth)).unwrap() < 1e-20, "{found}");
        }
    }
}
