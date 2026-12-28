use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::qr;
use eqfind_core::{Expr, Mat};

#[derive(Clone, Copy, Debug)]
pub(crate) enum Atom {
    Input(usize),
    Log { input: usize, sign: i8 },
    Inverse(usize),
    Exp(usize),
}

pub(crate) type Key = Vec<usize>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Level {
    Linear,
    Quadratic,
    Fields,
    LogModule,
    ExpModule,
    Cubic,
}

pub(crate) struct Dictionary {
    dimension: usize,
    columns: Vec<Vec<f64>>,
    keys: Vec<Key>,
    pub atoms: Vec<Atom>,
    linear: usize,
    quadratic: usize,
    logs: Vec<usize>,
    exps: Vec<usize>,
    inverses: Vec<usize>,
}

impl Dictionary {
    pub fn new(x: &[Vec<f64>]) -> Dictionary {
        let d = x.len();
        let n = x.first().map_or(0, Vec::len);
        let mut columns = vec![vec![1.; n]];
        let mut keys: Vec<Key> = vec![Vec::new()];
        for (j, column) in x.iter().enumerate() {
            columns.push(column.clone());
            keys.push(vec![j]);
        }
        let linear = columns.len();
        for pair in combinations_with_replacement(d, 2) {
            columns.push(x[pair[0]].iter().zip(&x[pair[1]]).map(|(a, b)| a * b).collect());
            keys.push(pair);
        }
        let quadratic = columns.len();
        let mut atoms: Vec<Atom> = (0..d).map(Atom::Input).collect();
        let (mut logs, mut exps, mut inverses) = (Vec::new(), Vec::new(), Vec::new());
        let mut log_columns = Vec::new();
        let mut exp_columns = Vec::new();
        let mut inverse_columns = Vec::new();
        for (j, column) in x.iter().enumerate() {
            let low = column.iter().copied().fold(f64::INFINITY, f64::min);
            let high = column.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if column.iter().all(|v| *v != 0.) {
                let sign = if low > 0. {
                    1
                } else if high < 0. {
                    -1
                } else {
                    0
                };
                log_columns.push((column.iter().map(|v| v.abs().ln()).collect::<Vec<f64>>(), atoms.len()));
                atoms.push(Atom::Log { input: j, sign });
                inverse_columns.push((column.iter().map(|v| 1. / v).collect::<Vec<f64>>(), atoms.len()));
                atoms.push(Atom::Inverse(j));
            }
            if low > -40. && high < 40. {
                exp_columns.push((column.iter().map(|v| v.exp()).collect::<Vec<f64>>(), atoms.len()));
                atoms.push(Atom::Exp(j));
            }
        }
        for (group, ids) in [(log_columns, &mut logs), (exp_columns, &mut exps), (inverse_columns, &mut inverses)] {
            for (column, atom) in group {
                ids.push(columns.len());
                columns.push(column);
                keys.push(vec![atom]);
            }
        }
        Dictionary { dimension: d, columns, keys, atoms, linear, quadratic, logs, exps, inverses }
    }

    pub fn levels(&self) -> Vec<Level> {
        let mut levels = vec![Level::Linear, Level::Quadratic, Level::Fields];
        if self.dimension <= 5 {
            if !self.logs.is_empty() {
                levels.push(Level::LogModule);
            }
            if !self.exps.is_empty() {
                levels.push(Level::ExpModule);
            }
            if self.dimension >= 2 {
                levels.push(Level::Cubic);
            }
        }
        levels
    }

    pub fn entries(&mut self, level: Level) -> Vec<usize> {
        let mut ids: Vec<usize> = (0..if level == Level::Linear { self.linear } else { self.quadratic }).collect();
        match level {
            Level::Linear | Level::Quadratic => {}
            Level::Fields => {
                ids.extend(&self.logs);
                ids.extend(&self.exps);
                ids.extend(&self.inverses);
            }
            Level::LogModule | Level::ExpModule => {
                let fields = if level == Level::LogModule { self.logs.clone() } else { self.exps.clone() };
                for field in fields {
                    for other in 0..self.linear {
                        let column = self.columns[field].iter().zip(&self.columns[other]).map(|(u, v)| u * v).collect();
                        let key = [self.keys[field].as_slice(), self.keys[other].as_slice()].concat();
                        ids.push(self.push(column, key));
                    }
                }
            }
            Level::Cubic => {
                for triple in combinations_with_replacement(self.dimension, 3) {
                    let (a, b, c) = (&self.columns[1 + triple[0]], &self.columns[1 + triple[1]], &self.columns[1 + triple[2]]);
                    let column = a.iter().zip(b).zip(c).map(|((a, b), c)| a * b * c).collect();
                    ids.push(self.push(column, triple));
                }
            }
        }
        ids
    }

    fn push(&mut self, column: Vec<f64>, key: Key) -> usize {
        self.columns.push(column);
        self.keys.push(key);
        self.columns.len() - 1
    }

    pub fn key(&self, id: usize) -> &Key {
        &self.keys[id]
    }

    pub fn polynomial(&self, entries: &[usize]) -> bool {
        entries.iter().all(|&id| self.keys[id].iter().all(|&atom| atom < self.dimension))
    }

    pub fn space(&self, entries: &[usize], response: Option<&[f64]>) -> Option<Space> {
        let columns: Vec<&[f64]> = entries.iter().map(|&id| self.columns[id].as_slice()).collect();
        let mut keys: Vec<Key> = entries.iter().map(|&id| self.keys[id].clone()).collect();
        let n = columns.first().map_or(0, |c| c.len());
        let width = columns.len();
        let mut phi = match response {
            None => Mat::from_fn(n, width, |i, j| columns[j][i]),
            Some(y) => Mat::from_fn(n, 2 * width, |i, j| if j < width { columns[j][i] } else { y[i] * columns[j - width][i] }),
        };
        let mut scales = phi.col_norms();
        let divisors: Vec<f64> = scales.iter().map(|&s| if s > 0. { s } else { 1. }).collect();
        let m = phi.cols();
        let mut scaled = phi.clone();
        for row in scaled.as_mut_slice().chunks_exact_mut(m) {
            for (value, divisor) in row.iter_mut().zip(&divisors) {
                *value /= divisor;
            }
        }
        if !scaled.is_finite() {
            return None;
        }
        let (mut v, mut r) = qr(&scaled);
        let keep: Vec<usize> = (0..m).filter(|&i| r[(i, i)].abs() >= 1e-10).collect();
        if keep.len() < m {
            if response.is_some() || keep.len() < 2 {
                return None;
            }
            keys = keep.iter().map(|&i| keys[i].clone()).collect();
            phi = phi.select_cols(&keep);
            scales = keep.iter().map(|&i| scales[i]).collect();
            (v, r) = qr(&scaled.select_cols(&keep));
        }
        Some(Space { v, r, scales, phi, keys })
    }

    pub fn monomials(&self, keys: &[Key], inputs: &[Expr]) -> Vec<Expr> {
        let symbol = |atom: usize| match self.atoms[atom] {
            Atom::Input(j) => inputs[j].clone(),
            Atom::Inverse(j) => inputs[j].recip(),
            Atom::Exp(j) => inputs[j].exp(),
            Atom::Log { input, sign } => match sign {
                1 => inputs[input].log(),
                -1 => (-&inputs[input]).log(),
                _ => inputs[input].abs().log(),
            },
        };
        keys.iter().map(|key| Expr::product(key.iter().map(|&atom| symbol(atom)))).collect()
    }
}

pub(crate) struct Space {
    pub v: Mat,
    pub r: Mat,
    pub scales: Vec<f64>,
    pub phi: Mat,
    pub keys: Vec<Key>,
}
