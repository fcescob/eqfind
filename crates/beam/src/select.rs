use eqfind_core::linalg::argpartition;

pub(crate) const WIDTH: usize = 4;

pub(crate) fn gains(corr: &[f64], norm2: &[f64], out: &mut Vec<f64>) {
    out.clear();
    out.extend(corr.iter().zip(norm2).map(|(c, n)| if *n > 1e-10 { c * c / n } else { 0. }));
}

pub(crate) fn leaders(gains: &[f64], skipped: &dyn Fn(usize, f64) -> bool, value: &dyn Fn(f64) -> f64, negated: &mut Vec<f64>) -> Vec<usize> {
    if gains.len() > WIDTH {
        let mut top = [(f64::NEG_INFINITY, usize::MAX); WIDTH + 1];
        let mut floor = f64::NEG_INFINITY;
        for (i, &g) in gains.iter().enumerate() {
            if g > floor {
                let mut at = WIDTH;
                while at > 0 && g > top[at - 1].0 {
                    top[at] = top[at - 1];
                    at -= 1;
                }
                top[at] = (g, i);
                floor = top[WIDTH].0;
            }
        }
        if top[WIDTH].0 < top[WIDTH - 1].0 {
            let kept: Vec<f64> = top[..WIDTH].iter().filter(|(g, i)| !skipped(*i, *g)).map(|(g, _)| value(*g)).collect();
            let distinct = (0..kept.len()).all(|a| (0..a).all(|b| kept[a] != kept[b]));
            if distinct {
                return top[..WIDTH].iter().map(|(_, i)| *i).collect();
            }
        }
    }
    negated.clear();
    negated.extend(gains.iter().map(|g| -g));
    let mut order = argpartition(negated, gains.len().min(WIDTH) - 1);
    order.truncate(WIDTH);
    order
}

pub(crate) fn stable_order(keys: &[f64]) -> Vec<usize> {
    let n = keys.len();
    debug_assert!(n < 64, "insertion sort expects fewer than 64 items");
    let mut order: Vec<usize> = (0..n).collect();
    if n < 2 {
        return order;
    }
    let less = |a: usize, b: usize| keys[a] < keys[b];
    let mut run = 2;
    if less(order[1], order[0]) {
        while run < n && less(order[run], order[run - 1]) {
            run += 1;
        }
        order[..run].reverse();
    } else {
        while run < n && !less(order[run], order[run - 1]) {
            run += 1;
        }
    }
    for start in run..n {
        let pivot = order[start];
        let (mut left, mut right) = (0, start);
        while left < right {
            let mid = left + ((right - left) >> 1);
            if less(pivot, order[mid]) {
                right = mid;
            } else {
                left = mid + 1;
            }
        }
        order.copy_within(left..start, left + 1);
        order[left] = pivot;
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_order_is_stable_and_handles_descending_runs() {
        assert_eq!(stable_order(&[3., 2., 1.]), [2, 1, 0]);
        assert_eq!(stable_order(&[1., 1., 0., 1.]), [2, 0, 1, 3]);
        assert_eq!(stable_order(&[2., 1., 2., 1.]), [1, 3, 0, 2]);
        assert_eq!(stable_order(&[]), Vec::<usize>::new());
        assert_eq!(stable_order(&[f64::NAN, 1., 0.]), [0, 2, 1]);
    }

    #[test]
    fn clear_leaders_skip_the_full_selection() {
        let gains = [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.05];
        let mut scratch = Vec::new();
        let picked = leaders(&gains, &|_, _| false, &|g| 1. - g, &mut scratch);
        assert_eq!(picked, [1, 3, 5, 4]);
        assert!(scratch.is_empty());
    }

    #[test]
    fn ties_fall_back_to_partition_selection() {
        let gains = [0.5, 0.5, 0.5, 0.5, 0.5, 0.1];
        let mut scratch = Vec::new();
        let picked = leaders(&gains, &|_, _| false, &|g| 1. - g, &mut scratch);
        assert_eq!(scratch.len(), gains.len());
        assert_eq!(picked, argpartition(&scratch, 3)[..4]);
        let short = leaders(&[0.2, 0.9], &|_, _| false, &|g| g, &mut scratch);
        assert_eq!(short.len(), 2);
    }
}
