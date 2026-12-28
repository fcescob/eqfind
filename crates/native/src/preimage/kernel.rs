use rayon::prelude::*;

const ADD: u8 = 0;
const SUB: u8 = 1;
const MUL: u8 = 2;
const DIV: u8 = 3;
const OVER: u8 = 4;

pub(crate) const LEAF: u8 = 0;
pub(crate) const SUM: u8 = 1;
pub(crate) const DIFF: u8 = 2;
pub(crate) const PROD: u8 = 3;
const RATIO: u8 = 4;

const BLOCK: usize = 8;
const LEADING: usize = 64;
const LONG: usize = 192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Hit {
    pub weight: i32,
    pub op: u8,
    pub kind: u8,
    pub i: usize,
    pub j: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct Bank<'a> {
    pub rows: usize,
    pub varying: &'a [f64],
    pub literals: &'a [f64],
}

impl Bank<'_> {
    fn boundary(&self) -> usize {
        self.varying.len().checked_div(self.rows).unwrap_or(0)
    }

    fn width(&self) -> usize {
        self.boundary() + self.literals.len()
    }

    fn column(&self, i: usize) -> &[f64] {
        &self.varying[self.rows * i..self.rows * (i + 1)]
    }
}

#[inline(always)]
fn covers(op: u8, y: f64, a: f64) -> bool {
    match op {
        ADD => (y - a) + a == y,
        SUB => (y + a) - a == y,
        MUL => (y / a) * a == y,
        DIV => (y * a) / a == y,
        _ => a / (a / y) == y,
    }
}

#[inline(always)]
fn scan(y: &[f64], other: &[f64], threshold: i32, operand: impl Fn(usize) -> f64, mut hit: impl FnMut(u8, i32, i32)) {
    let n = y.len();
    let mut bad = [0u32; 5];
    let mut miss = [0u32; 5];
    let mut alive = [true; 5];
    let mut left = 5;
    let mut row = 0;
    while row + BLOCK <= n {
        let z: [f64; BLOCK] = std::array::from_fn(|t| operand(row + t));
        let finite: [bool; BLOCK] = std::array::from_fn(|t| z[t].is_finite());
        let (yb, ob) = (&y[row..row + BLOCK], &other[row..row + BLOCK]);
        macro_rules! action {
            ($op:expr) => {
                if alive[$op as usize] {
                    let mut covered = [false; BLOCK];
                    let mut uncovered = 0;
                    for t in 0..BLOCK {
                        covered[t] = finite[t] & covers($op, yb[t], z[t]);
                        uncovered += u32::from(!covered[t]);
                    }
                    bad[$op as usize] += uncovered;
                    if bad[$op as usize] > 2 {
                        alive[$op as usize] = false;
                        left -= 1;
                    } else {
                        let mut missed = 0;
                        for t in 0..BLOCK {
                            missed += u32::from(covered[t] & !covers($op, ob[t], z[t]));
                        }
                        miss[$op as usize] += missed;
                    }
                }
            };
        }
        action!(ADD);
        action!(SUB);
        action!(MUL);
        action!(DIV);
        action!(OVER);
        row += BLOCK;
        if row == LEADING && n >= LONG {
            for op in [ADD, SUB] {
                if alive[op as usize] && miss[op as usize] == 0 {
                    alive[op as usize] = false;
                    left -= 1;
                }
            }
        }
        if left == 0 {
            return;
        }
    }
    for row in row..n {
        let z = operand(row);
        for op in [ADD, SUB, MUL, DIV, OVER] {
            if !alive[op as usize] {
                continue;
            }
            if !z.is_finite() || !covers(op, y[row], z) {
                bad[op as usize] += 1;
                alive[op as usize] = bad[op as usize] <= 2;
            } else if !covers(op, other[row], z) {
                miss[op as usize] += 1;
            }
        }
    }
    for op in [ADD, SUB, MUL, DIV, OVER] {
        let weight = miss[op as usize] as i32 - 10 * bad[op as usize] as i32;
        if alive[op as usize] && weight >= threshold {
            hit(op, weight, bad[op as usize] as i32);
        }
    }
}

#[inline(always)]
fn attempt(y: &[f64], other: &[f64], threshold: i32, hits: &mut Vec<Hit>, (kind, i, j): (u8, usize, usize), operand: impl Fn(usize) -> f64) {
    scan(y, other, threshold, operand, |op, weight, _| hits.push(Hit { weight, op, kind, i, j }));
}

fn probe(y: &[f64], other: &[f64], bank: Bank<'_>, factors: usize, threshold: i32, i: usize, hits: &mut Vec<Hit>) {
    let n = y.len();
    let boundary = bank.boundary();
    if i >= boundary {
        let c = bank.literals[i - boundary];
        attempt(y, other, threshold, hits, (LEAF, i, i), |_| c);
        for j in 0..i.min(factors) {
            let b = &bank.column(j)[..n];
            attempt(y, other, threshold, hits, (PROD, i, j), |k| c * b[k]);
        }
        return;
    }
    let a = &bank.column(i)[..n];
    attempt(y, other, threshold, hits, (LEAF, i, i), |k| a[k]);
    for j in 0..i.min(factors) {
        let b = &bank.column(j)[..n];
        attempt(y, other, threshold, hits, (SUM, i, j), |k| a[k] + b[k]);
        attempt(y, other, threshold, hits, (DIFF, i, j), |k| a[k] - b[k]);
        attempt(y, other, threshold, hits, (RATIO, i, j), |k| a[k] / b[k]);
        attempt(y, other, threshold, hits, (RATIO, j, i), |k| b[k] / a[k]);
        attempt(y, other, threshold, hits, (PROD, i, j), |k| a[k] * b[k]);
    }
}

pub(crate) fn preimages(y: &[f64], other: &[f64], bank: Bank<'_>, factors: usize, threshold: i32, cap: usize) -> Vec<Hit> {
    let other = &other[..y.len()];
    let mut hits: Vec<Hit> = (0..bank.width())
        .into_par_iter()
        .fold(Vec::new, |mut hits, i| {
            probe(y, other, bank, factors, threshold, i, &mut hits);
            hits
        })
        .reduce(Vec::new, |mut all, mut part| {
            all.append(&mut part);
            all
        });
    hits.sort_unstable_by(|a, b| b.weight.cmp(&a.weight).then(a.kind.cmp(&b.kind)).then(a.i.cmp(&b.i)).then(a.j.cmp(&b.j)).then(a.op.cmp(&b.op)));
    hits.truncate(cap);
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    fn walk(op: u8, y: &[f64], other: &[f64], operand: impl Fn(usize) -> f64) -> Option<(i32, i32)> {
        let n = y.len();
        let (mut bad, mut miss) = (0, 0);
        for k in 0..n {
            let z = operand(k);
            if !z.is_finite() || !covers(op, y[k], z) {
                bad += 1;
                if bad > 2 {
                    return None;
                }
            } else if !covers(op, other[k], z) {
                miss += 1;
            }
            if k == 63 && miss == 0 && op <= SUB && n >= 192 {
                return None;
            }
        }
        Some((miss, bad))
    }

    fn stream(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn blocks_report_what_the_walk_reports() {
        let mut next = stream(7);
        let mut compared = 0;
        for n in [5, 8, 47, 48, 64, 100, 191, 192, 200, 256, 513] {
            for trial in 0..60 {
                let a: Vec<f64> = (0..n).map(|_| 0.5 + next()).collect();
                let lattice: Vec<f64> = (0..n).map(|_| ((next() * 64.) as i64 as f64) / 16. + 0.25).collect();
                let y: Vec<f64> = (0..n)
                    .map(|k| match trial % 6 {
                        0 => lattice[k] * a[k],
                        1 => lattice[k] + a[k] * 1e3,
                        2 => lattice[k] / a[k],
                        3 => a[k] / lattice[k],
                        4 => lattice[k] - a[k] * 1e-3,
                        _ => next(),
                    })
                    .collect();
                let other: Vec<f64> = y.iter().map(|v| v.next_up()).collect();
                let spoiled: Vec<f64> = (0..n).map(|k| if k % 37 == 5 { a[k] * 1.5 } else { a[k] }).collect();
                let holes: Vec<f64> = (0..n).map(|k| if k % 90 == 70 { f64::NAN } else { a[k] }).collect();
                for operand in [&a, &spoiled, &holes] {
                    let mut blocks = Vec::new();
                    scan(&y, &other, i32::MIN, |k| operand[k], |op, weight, bad| blocks.push((op, weight, bad)));
                    let walked: Vec<(u8, i32, i32)> = [ADD, SUB, MUL, DIV, OVER]
                        .into_iter()
                        .filter_map(|op| walk(op, &y, &other, |k| operand[k]).map(|(miss, bad)| (op, miss - 10 * bad, bad)))
                        .collect();
                    assert_eq!(blocks, walked, "n = {n}, trial {trial}");
                    compared += walked.len();
                }
            }
        }
        assert!(compared > 2000, "{compared}");
    }

    #[test]
    fn a_product_leaves_holes_its_factor_explains() {
        let n = 256;
        let a: Vec<f64> = (0..n).map(|k| 1.1 + 0.37 * (k as f64).sin().abs()).collect();
        let z: Vec<f64> = (0..n).map(|k| (3 + k % 17) as f64 / 8.).collect();
        let y: Vec<f64> = a.iter().zip(&z).map(|(a, z)| z * a).collect();
        let other: Vec<f64> = y.iter().map(|v| v.next_up()).collect();
        let noise: Vec<f64> = (0..n).map(|k| 0.9 + (k as f64 * 0.7).cos().abs()).collect();
        let varying: Vec<f64> = [a, noise].concat();
        let bank = Bank { rows: n, varying: &varying, literals: &[0.5, 3.] };
        let hits = preimages(&y, &other, bank, 2, 16, 48);
        assert!(!hits.is_empty());
        assert_eq!((hits[0].op, hits[0].kind, hits[0].i), (MUL, LEAF, 0));
        assert!(hits.windows(2).all(|w| w[0].weight >= w[1].weight));
    }
}
