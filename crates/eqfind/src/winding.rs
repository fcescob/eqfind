use std::f64::consts::TAU;

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::{Columns, Expr, Mat};
use eqfind_phase::phase_solve::mono;

fn centered(t: f64) -> f64 {
    t - t.round_ties_even()
}

fn lifts(y: f64) -> [f64; 4] {
    let t = y.acos() / TAU;
    [t, -t, centered(0.25 + t), 0.25 - t]
}

fn atoms(x: &Mat) -> (Vec<Vec<usize>>, Mat) {
    let d = x.cols();
    let mut words = vec![vec![]];
    for j in 0..d {
        words.extend((1..=4).map(|p| vec![j; p]));
        words.extend((0..j).map(|i| vec![i, j]));
        if x.col_iter(j).all(|t| t.abs() > 0.) {
            words.push(vec![d + j]);
            words.push(vec![d + j, d + j]);
            words.extend((0..d).filter(|&i| i != j).map(|i| vec![i, d + j]));
        }
    }
    let values = Mat::from_fn(x.rows(), words.len(), |i, k| words[k].iter().map(|&j| if j < d { x[(i, j)] } else { x[(i, j - d)].recip() }).product());
    (words, values)
}

struct Search<'a> {
    x: &'a Mat,
    wave: &'a [f64],
    words: Vec<Vec<usize>>,
    values: Mat,
}

impl Search<'_> {
    fn refine(&self, factors: &[usize], u: &[f64], v: usize, w: usize, sine: bool, mut c: f64) -> Option<Expr> {
        for _ in 0..2 {
            let (mut correction, mut weight) = (0., 0.);
            for (i, &scale) in u.iter().enumerate() {
                let (s, t) = (scale * (self.values[(i, v)] + c * self.values[(i, w)])).sin_cos();
                let (prediction, tangent) = if sine { (s, t) } else { (t, -s) };
                let error = self.wave[i] - prediction;
                if !(error.abs() < 0.01) {
                    return None;
                }
                let slope = scale * self.values[(i, w)] * tangent;
                correction += slope * error;
                weight += slope * slope;
            }
            c += correction / weight;
            if !c.is_finite() {
                return None;
            }
        }
        let cols = Columns::new(self.x);
        let axes = Expr::inputs(self.x.cols());
        let outer = mono(&axes, factors);
        let offset = mono(&axes, &self.words[v]);
        let direction = mono(&axes, &self.words[w]);
        let mut best = None;
        let mut score = 1e-22;
        for number in [constant(c), Expr::float(c), Expr::float(c.next_down()), Expr::float(c.next_up())] {
            let phase = &outer * (&offset + number * &direction);
            let law = if sine { phase.sin() } else { phase.cos() };
            if let Some(pred) = predict(&law, &cols)
                && pred.iter().zip(self.wave).all(|(p, t)| (p - t).abs() <= 1e-11 + 1e-10 * t.abs())
                && let Some(loss) = fvu(&pred, self.wave)
                && loss < score
            {
                if loss == 0. {
                    return Some(law);
                }
                score = loss;
                best = Some(law);
            }
        }
        best
    }
}

const BINS: usize = 1024;
const SLACK: f64 = 2e-8;

fn bucket(t: f64) -> usize {
    (t * BINS as f64).round_ties_even() as i64 as usize & (BINS - 1)
}

#[derive(Clone, Copy)]
struct Anchors {
    score: [f64; 2],
    row: [u32; 2],
}

fn anchors(rows: &[usize], u: &[f64], values: &Mat, out: &mut [Anchors]) {
    out.fill(Anchors { score: [f64::INFINITY; 2], row: [0; 2] });
    for &i in rows {
        let scale = u[i];
        let i = i as u32;
        for (a, v) in out.iter_mut().zip(values.row(i as usize)) {
            let q = (scale * v).abs();
            let score = if q > 1.001e-3 { q } else { q.max(1e-6 / q) };
            if score < a.score[1] {
                *a = if score < a.score[0] {
                    Anchors { score: [score, a.score[0]], row: [i, a.row[0]] }
                } else {
                    Anchors { score: [a.score[0], score], row: [a.row[0], i] }
                };
            }
        }
    }
}

const CELLS: usize = 1 << 14;

struct Residues {
    round: u8,
    cells: [u8; CELLS],
}

impl Residues {
    const INTEGER: f64 = 1.5 * (1u64 << 52) as f64;

    fn cell(t: f64) -> u16 {
        (t * CELLS as f64 + Self::INTEGER).to_bits() as u16 & (CELLS as u16 - 1)
    }

    fn fill(&mut self, entries: &[f64]) {
        if self.round == u8::MAX {
            self.cells.fill(0);
            self.round = 0;
        }
        self.round += 1;
        let mut mark = |t: f64| self.cells[usize::from(Self::cell(t))] = self.round;
        entries.iter().for_each(|&t| mark(t));
        let edge = 0.5 - 2. * SLACK * CELLS as f64;
        let near = |t: f64| {
            let t = t * CELLS as f64;
            (t - ((t + Self::INTEGER) - Self::INTEGER)).abs() > edge
        };
        if entries.iter().fold(false, |any, &t| any | near(t)) {
            for t in entries.iter().filter(|&&t| near(t)) {
                mark(t - 2. * SLACK);
                mark(t + 2. * SLACK);
            }
        }
    }

    fn any(&self, cells: &[u16]) -> bool {
        cells.iter().fold(false, |any, &cell| any | (self.cells[usize::from(cell) % CELLS] == self.round))
    }
}

pub(super) fn propose(x: &Mat, wave: &[f64]) -> Option<Expr> {
    if !(2..=8).contains(&x.cols()) || !wave.iter().all(|t| t.abs() <= 1.) {
        return None;
    }
    let mut rows: Vec<_> = (0..wave.len()).filter(|&i| wave[i].abs() < 1. - 1e-9).collect();
    if rows.len() < 2 || wave.iter().all(|t| *t == wave[0]) {
        return None;
    }
    let (words, values) = atoms(x);
    let search = Search { x, wave, words, values };
    let branches: Vec<_> = wave.iter().copied().map(lifts).collect();
    let width = search.values.cols();
    let depth = match x.cols() {
        2..=4 => 6,
        5..=6 => 5,
        _ => 4,
    };
    let products: Vec<_> = (0..=depth).flat_map(|k| combinations_with_replacement(x.cols(), k)).collect();
    let directions = products.len() * width;
    let radius = (200_000 / directions).clamp(2, 64) as i32;
    let count = rows.len().min((1_000_000 / directions).max(16));
    let mut u = vec![0.; x.rows()];
    let mut residues = Residues { round: 0, cells: [0; CELLS] };
    let mut projections = vec![0.; width];
    let turns: Vec<_> = (-radius..=radius).map(f64::from).collect();
    let mut probes = vec![0; turns.len()];
    let mut hits = Vec::new();
    let mut seeds = vec![Anchors { score: [f64::INFINITY; 2], row: [0; 2] }; width];
    for factors in &products {
        for (i, value) in u.iter_mut().enumerate() {
            *value = factors.iter().map(|&j| x[(i, j)]).product();
        }
        if count < rows.len() {
            let size = |i: usize| if u[i] == 0. { f64::INFINITY } else { u[i].abs() };
            rows.select_nth_unstable_by(count, |&i, &j| size(i).total_cmp(&size(j)));
        }
        anchors(&rows[..count], &u, &search.values, &mut seeds);
        for (w, seed) in seeds.iter().enumerate() {
            if !seed.score[1].is_finite() {
                continue;
            }
            let [i, j] = seed.row.map(|i| i as usize);
            let (a, b) = (search.values.row(i), search.values.row(j));
            let (s, t) = (u[i] / TAU, u[j] / TAU);
            let q = s * a[w];
            let ratio = t * b[w] / q;
            for ((projection, &left), &right) in projections.iter_mut().zip(a).zip(b) {
                *projection = t * right - ratio * centered(s * left);
            }
            residues.fill(&projections);
            for (sign, &base) in branches[i].iter().enumerate() {
                let pair = sign & 2;
                let targets = &branches[j][pair..pair + 2];
                hits.clear();
                for (at, &target) in targets.iter().enumerate() {
                    for (probe, k) in probes.iter_mut().zip(&turns) {
                        *probe = Residues::cell(target - ratio * (base + k));
                    }
                    for (block, cells) in probes.chunks(8).enumerate() {
                        if residues.any(cells) {
                            hits.extend((0..cells.len()).filter(|&i| residues.any(&cells[i..=i])).map(|i| (8 * block + i, at)));
                        }
                    }
                }
                hits.sort_unstable();
                for &(turn, at) in &hits {
                    let lift = base + turns[turn];
                    let key = targets[at] - ratio * lift;
                    if projections.iter().filter(|&&p| centered(p - key).abs() <= SLACK).count() == 0 {
                        continue;
                    }
                    let bins = [bucket(key - SLACK), bucket(key + SLACK)];
                    for bin in bins.into_iter().take(1 + usize::from(bins[0] != bins[1])) {
                        for (v, &projection) in projections.iter().enumerate().rev() {
                            if bucket(projection) != bin || !(centered(projection - key).abs() <= SLACK) {
                                continue;
                            }
                            let c = (lift - centered(s * a[v])) / q;
                            if let Some(law) = search.refine(factors, &u, v, w, pair != 0, c) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draw(d: usize, seed: u64, floor: f64) -> Mat {
        let mut data = Generator::new(seed).uniform_vec(-3.2, 3.2, 128 * d);
        for value in &mut data {
            *value += floor.copysign(*value);
        }
        Mat::from_vec(128, d, data)
    }

    #[test]
    fn signed_waves_extrapolate_through_many_turns() {
        for (d, floor, law) in [
            (5, 0., "cos(x2*x0**2*x3*(x1-2.73159*x4**2))"),
            (6, 0.2, "sin(x2*x3**2*x1*x5*(x1/x0+1.638617*x2*x4))"),
            (3, 1.2, "sin(x0**2*x2*(x2**3-5.71983*x1**2))"),
        ] {
            let x = draw(d, 197, floor);
            let truth = parse(law).unwrap();
            let y = Columns::new(&x).eval(&truth);
            let found = propose(&x, &y).unwrap_or_else(|| panic!("no law: {law}"));
            let test = Columns::new(&draw(d, 831, floor));
            assert!(fvu(&test.eval(&found), &test.eval(&truth)).unwrap() < 1e-21, "{found}");
        }
    }

    #[test]
    fn zero_slope_rows_still_veto_the_answer() {
        let mut x = draw(3, 782, 0.1);
        x[(127, 2)] = 0.;
        let mut y = Columns::new(&x).eval(&parse("cos(x0*x2**2*(x0/x1+1.21738*x1**3))").unwrap());
        assert!(propose(&x, &y).is_some());
        y[127] = -y[127];
        assert!(propose(&x, &y).is_none());
    }
}
