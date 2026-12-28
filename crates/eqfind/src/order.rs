use eqfind_core::{Expr, Mat};

mod discovery;
mod links;

struct Order<'a> {
    y: &'a [f64],
    sorted: Vec<usize>,
    before: Vec<usize>,
    bits: usize,
}

impl<'a> Order<'a> {
    fn new(y: &'a [f64], gap: f64) -> Option<Self> {
        if y.len() < 2 || !gap.is_finite() || gap < 0. || !y.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut sorted: Vec<_> = (0..y.len()).collect();
        sorted.sort_unstable_by(|&a, &b| y[a].total_cmp(&y[b]).then(a.cmp(&b)));
        let mut before = Vec::with_capacity(y.len());
        let mut end = 0;
        for &i in &sorted {
            while y[i] - y[sorted[end]] > gap {
                end += 1;
            }
            before.push(end);
        }
        let bits = (0..(y.len() / 2).min(64)).take_while(|&p| p < before[y.len() - 1 - p]).count();
        Some(Self { y, sorted, before, bits })
    }

    fn pair(&self, p: usize) -> (usize, usize) {
        (self.sorted[p], self.sorted[self.y.len() - 1 - p])
    }

    fn valid(&self, v: &[f64]) -> bool {
        v.len() == self.y.len() && v.iter().all(|x| x.is_finite())
    }

    fn masks(&self, v: &[f64]) -> Option<[u64; 2]> {
        if !self.valid(v) {
            return None;
        }
        let mut masks = [0; 2];
        for p in 0..self.bits {
            let (lo, hi) = self.pair(p);
            masks[0] |= u64::from(v[lo] >= v[hi]) << p;
            masks[1] |= u64::from(v[lo] <= v[hi]) << p;
        }
        Some(masks)
    }

    fn respects(&self, mut increasing: impl FnMut(usize, usize) -> bool) -> bool {
        for (&hi, &end) in self.sorted.iter().zip(&self.before) {
            if end != 0 && !self.sorted[self.before[end - 1]..end].iter().all(|&lo| increasing(lo, hi)) {
                return false;
            }
        }
        true
    }

    fn oriented(&self, u: &[f64], su: f64, v: &[f64], sv: f64) -> Option<(f64, f64)> {
        let mut lower = 0_f64;
        let mut upper = f64::INFINITY;
        self.respects(|lo, hi| {
            let mut a = su * (u[hi] - u[lo]);
            let mut b = sv * (v[hi] - v[lo]);
            if !a.is_finite() || !b.is_finite() {
                a = su * (0.5 * u[hi] - 0.5 * u[lo]);
                b = sv * (0.5 * v[hi] - 0.5 * v[lo]);
            }
            if b > 0. {
                if a < 0. {
                    lower = lower.max(-a / b);
                }
            } else if b < 0. {
                upper = upper.min(-a / b);
            } else {
                return a > 0.;
            }
            lower < upper
        })
        .then_some((lower, upper))
    }
}

fn partners<T>(masks: &[[u64; 2]], bits: usize, mut visit: impl FnMut(usize, usize) -> Option<T>) -> Option<T> {
    let size = (2 * masks.len()).next_power_of_two().min(1 << bits.min(10));
    let prefix = size - 1;
    let mut heads = vec![usize::MAX; size];
    let mut next = Vec::with_capacity(2 * masks.len());
    for (i, pair) in masks.iter().enumerate() {
        for (s, &failed) in pair.iter().enumerate() {
            let success = prefix & !(failed as usize);
            let mut subset = success;
            loop {
                let mut j = heads[subset];
                while j != usize::MAX {
                    if failed & masks[j / 2][j % 2] == 0
                        && let Some(result) = visit(2 * i + s, j)
                    {
                        return Some(result);
                    }
                    j = next[j];
                }
                if subset == 0 {
                    break;
                }
                subset = (subset - 1) & success;
            }
        }
        for &failed in pair {
            let head = &mut heads[failed as usize & prefix];
            next.push(*head);
            *head = next.len() - 1;
        }
    }
    None
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    discovery::propose(x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subset_queries_equal_brute_force_including_tied_features() {
        let y: Vec<_> = (0..82).map(|i| (i / 2) as f64).collect();
        let order = Order::new(&y, 0.).unwrap();
        let masks: Vec<_> = (1..96)
            .map(|j| {
                if j == 1 {
                    return order.masks(&y).unwrap();
                }
                let x: Vec<_> = (0..82).map(|i| ((i * j + i * i) % (j + 3)) as f64).collect();
                order.masks(&x).unwrap()
            })
            .collect();
        let mut actual = Vec::new();
        partners(&masks, order.bits, |i, j| {
            actual.push((i, j));
            None::<()>
        });
        actual.sort_unstable();
        let mut expected = Vec::new();
        for i in 0..2 * masks.len() {
            for j in 0..(i / 2) * 2 {
                if masks[i / 2][i % 2] & masks[j / 2][j % 2] == 0 {
                    expected.push((i, j));
                }
            }
        }
        assert_eq!(actual, expected);
    }

    #[test]
    fn sharp_open_cone_and_tied_responses() {
        let order = Order::new(&[0., 1., 1., 3.], 0.).unwrap();
        let u = [0., -1., 2., 4.];
        let v = [0., 1., -1., 0.];
        assert_eq!(order.oriented(&u, 1., &v, 1.), Some((1., 2.)));
        assert_eq!(order.oriented(&[0., -2., 2., 4.], 1., &v, 1.), None);
        assert_eq!(order.oriented(&u, -1., &v, 1.), None);
        let chain = Order::new(&[0., 1., 2., 3.], 1.).unwrap();
        assert_eq!(chain.oriented(&[1., 2., 0., 3.], 1., &[0.; 4], 1.), None);
        assert_eq!(chain.oriented(&[0., 0., 1., 1.], 1., &[0.; 4], 1.), Some((0., f64::INFINITY)));
    }
}
