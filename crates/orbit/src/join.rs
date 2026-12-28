use eqfind_core::linalg::std;
use eqfind_core::{Expr, Mat};

use crate::kernel::{self, ROWS, orbit_join};
use crate::support::argsort;

const LIMIT: usize = 128;

pub(crate) fn number(c: f64) -> Expr {
    if c.abs() < 1e6 {
        for d in [1, 2, 3, 4, 10, 100] {
            let k = (c * d as f64).round_ties_even();
            if (c - k / d as f64).abs() <= 2e-12 * c.abs() {
                return Expr::rat(k as i128, d);
            }
        }
    }
    Expr::float(c)
}

fn problem(x: &Mat, z: &[f64], folded: bool) -> (Vec<f64>, Vec<f64>) {
    let (n, d) = x.shape();
    let mut scale = vec![0f64; d];
    for row in x.row_iter() {
        for (s, v) in scale.iter_mut().zip(row) {
            *s = s.max(v.abs());
        }
    }
    scale.iter_mut().for_each(|s| *s = s.max(1e-100));
    let mut merit: Vec<f64> = x
        .row_iter()
        .map(|row| {
            let mut total = 0.;
            for (v, s) in row.iter().zip(&scale) {
                let t = v / s;
                total += t * t;
            }
            total.sqrt() + if row.contains(&0.) { 10. } else { 0. }
        })
        .collect();
    let target: Vec<f64> = if folded {
        let quarter = std::f64::consts::FRAC_PI_2;
        z.iter()
            .map(|&v| {
                let angle = v.clamp(-1., 1.).acos();
                (angle - (angle / quarter).round_ties_even() * quarter).abs()
            })
            .collect()
    } else {
        z.to_vec()
    };
    if folded {
        merit.iter_mut().zip(&target).for_each(|(m, t)| *m += if *t < 0.04 { 10. } else { 0. });
    } else {
        let floor = std(&target) * 0.01;
        merit.iter_mut().zip(&target).for_each(|(m, t)| *m += if t.abs() < floor { 10. } else { 0. });
    }
    let rows: Vec<usize> = argsort(&merit).into_iter().take(ROWS).collect();
    let mut bank = Vec::with_capacity((d + 1) * rows.len());
    bank.resize(rows.len(), 1.);
    for j in 0..d {
        bank.extend(rows.iter().map(|&i| x[(i, j)]));
    }
    debug_assert_eq!(n, target.len());
    let target = rows.iter().map(|&i| target[i]).collect();
    (bank, target)
}

fn decode(words: &[i32], symbols: &[Expr]) -> Expr {
    let mut stack: Vec<Expr> = Vec::new();
    let mut words = words.iter().copied();
    let malformed = "a well-formed program of the kernel";
    while let Some(op) = words.next() {
        let op = op as u8;
        match op {
            kernel::INPUT => {
                let atom = words.next().expect(malformed) as usize;
                stack.push(if atom == 0 { Expr::one() } else { symbols[atom - 1].clone() });
            }
            kernel::SCALE => {
                let hundredths = words.next().expect(malformed);
                let top = stack.last_mut().expect(malformed);
                *top = &*top * Expr::rat(hundredths as i128, 100);
            }
            kernel::GAIN => {
                let low = words.next().expect(malformed) as u32 as u64;
                let high = words.next().expect(malformed) as u32 as u64;
                let top = stack.last_mut().expect(malformed);
                *top = &*top * number(f64::from_bits(high << 32 | low));
            }
            kernel::NEG..=kernel::COS => {
                let top = stack.last_mut().expect(malformed);
                *top = match op {
                    kernel::NEG => -&*top,
                    kernel::SQ => &*top * &*top,
                    kernel::CUBE => top.powi(3),
                    kernel::INV => Expr::one() / &*top,
                    kernel::ROOT => top.sqrt(),
                    kernel::LOG => top.log(),
                    kernel::EXP => top.exp(),
                    kernel::SIN => top.sin(),
                    _ => top.cos(),
                };
            }
            _ => {
                let rhs = stack.pop().expect(malformed);
                let top = stack.last_mut().expect(malformed);
                *top = match op {
                    kernel::ADD => &*top + &rhs,
                    kernel::MUL => &*top * &rhs,
                    kernel::DIV => &*top / &rhs,
                    _ => &rhs / &*top,
                };
            }
        }
    }
    stack.swap_remove(0)
}

pub(crate) fn join(x: &Mat, symbols: &[Expr], z: &[f64], folded: bool) -> Option<Expr> {
    let (bank, target) = problem(x, z, folded);
    let words = orbit_join(&bank, &target, x.cols() + 1, folded, LIMIT);
    (!words.is_empty()).then(|| decode(&words, symbols))
}
