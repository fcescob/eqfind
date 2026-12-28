use std::f64::consts::PI;
use std::sync::LazyLock;

use crate::support::{min_max, sign};
use crate::tanh::tanh;

pub(crate) type Op = u8;

#[inline]
pub(crate) fn arity(op: Op) -> usize {
    match op {
        b'I' => 0,
        b'E' | b'L' | b'R' | b'Q' => 1,
        _ => 2,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub(crate) struct Word {
    len: u8,
    ops: [Op; 15],
}

impl Word {
    pub fn of(ops: &[Op]) -> Word {
        let mut word = Word::default();
        word.ops[..ops.len()].copy_from_slice(ops);
        word.len = ops.len() as u8;
        word
    }

    pub fn ops(&self) -> &[Op] {
        &self.ops[..self.len as usize]
    }

    pub fn len(&self) -> usize {
        self.len as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn with(mut self, op: Op) -> Word {
        self.ops[self.len as usize] = op;
        self.len += 1;
        self
    }

    pub fn inserted(&self, at: usize, op: Op) -> Word {
        let mut ops = self.ops().to_vec();
        ops.insert(at, op);
        Word::of(&ops)
    }

    pub fn contains(&self, op: Op) -> bool {
        self.ops().contains(&op)
    }

    pub fn as_str(&self) -> &str {
        std::str::from_utf8(self.ops()).expect("extension letters are ASCII")
    }
}

impl PartialOrd for Word {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Word {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.ops().cmp(other.ops())
    }
}

impl std::fmt::Debug for Word {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Start {
    pub op: Op,
    pub p: [f64; 2],
}

impl Start {
    pub fn params(&self) -> &[f64] {
        &self.p[..arity(self.op)]
    }
}

pub(crate) static OPS: LazyLock<Vec<Start>> = LazyLock::new(|| {
    let mut ops = Vec::with_capacity(98);
    let mut one = |op: Op, ks: &[f64], signed: bool| {
        for &k in ks {
            if signed {
                ops.push(Start { op, p: [k, 0.] });
                ops.push(Start { op, p: [-k, 0.] });
            } else {
                ops.push(Start { op, p: [k, 0.] });
            }
        }
    };
    one(b'E', &[0.4, 1., 2.2, 4.5, 8.], true);
    one(b'L', &[0.35, 0.76, 0.96, 0.998], true);
    one(b'R', &[0.25, 0.65, 0.93], true);
    one(b'Q', &[0., -0.4, 0.4, -0.85, 0.85, -1.6, 1.6], false);
    for k in [0.9, 1.8, 3.2, 5., 8., 12., 17.] {
        for phase in 0..4 {
            ops.push(Start { op: b'S', p: [k, f64::from(phase) * PI / 4.] });
        }
    }
    for k in [1., 2.5, 5.] {
        for b in [0., -0.65 * k, 0.65 * k] {
            ops.push(Start { op: b'T', p: [k, b] });
        }
    }
    for k in [1., 3.] {
        for b in [0., -0.6 * k, 0.6 * k] {
            ops.push(Start { op: b'A', p: [k, b] });
        }
    }
    for k in [0.5, 1.8, 3.] {
        for b in [0., -0.55, 0.55] {
            ops.push(Start { op: b'P', p: [k, b] });
        }
    }
    for k in [0.5, 1., 3.] {
        for b in [0., -0.55, 0.55] {
            ops.push(Start { op: b'U', p: [k, b] });
        }
    }
    for k in [0.5, 1.5, -1.5] {
        for b in [-1.25, 1.25] {
            ops.push(Start { op: b'U', p: [k, b] });
        }
    }
    ops
});

#[inline]
fn powers(u: &[f64], b: f64, odd: bool, out: &mut [f64], f: impl Fn(f64) -> f64) {
    for (o, &x) in out.iter_mut().zip(u) {
        let v = x + b;
        let magnitude = f(v.abs());
        *o = if odd { magnitude * sign(v) } else { magnitude };
    }
}

pub(crate) fn map_into(u: &[f64], op: Op, k: f64, b: f64, out: &mut [f64]) {
    let each = out.iter_mut().zip(u);
    match op {
        b'E' => each.for_each(|(o, &x)| *o = (k * x).exp()),
        b'L' => each.for_each(|(o, &x)| *o = (k * x).ln_1p()),
        b'R' => each.for_each(|(o, &x)| *o = 1. / (1. + k * x)),
        b'Q' => each.for_each(|(o, &x)| {
            let v = x + k;
            *o = v * v;
        }),
        b'P' | b'U' => {
            let odd = op == b'P';
            if k == 0.5 {
                powers(u, b, odd, out, f64::sqrt);
            } else if k == 2. {
                powers(u, b, odd, out, |a| a * a);
            } else if k == -1. {
                powers(u, b, odd, out, |a| 1. / a);
            } else {
                powers(u, b, odd, out, |a| a.powf(k));
            }
        }
        b'S' => each.for_each(|(o, &x)| *o = (k * x + b).sin()),
        b'A' => each.for_each(|(o, &x)| *o = (k * x + b).atan()),
        _ => each.for_each(|(o, &x)| *o = tanh(k * x + b)),
    }
}

pub(crate) fn unit(x: &mut [f64]) -> (f64, f64) {
    let (a, b) = min_max(x.iter().copied());
    let (center, radius) = ((a + b) * 0.5, (b - a) * 0.5);
    for v in x.iter_mut() {
        *v = (*v - center) / radius;
    }
    (center, radius)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_has_expected_layout() {
        assert_eq!(OPS.len(), 98);
        let count = |op| OPS.iter().filter(|s| s.op == op).count();
        assert_eq!([count(b'E'), count(b'L'), count(b'R'), count(b'Q'), count(b'S')], [10, 8, 6, 7, 28]);
        assert_eq!([count(b'T'), count(b'A'), count(b'P'), count(b'U')], [9, 6, 9, 15]);
        assert_eq!(OPS[1].p[0], -0.4);
        assert!(Word::of(b"ES") < Word::of(b"ESE") && Word::of(b"ESE") < Word::of(b"L"));
    }
}
