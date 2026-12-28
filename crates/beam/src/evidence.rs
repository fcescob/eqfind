use std::sync::LazyLock;

const GRID: usize = 9;

struct Prior {
    penalty: [f64; GRID],
    shrink: [f64; GRID],
    log_points: f64,
}

static PRIOR: LazyLock<Prior> = LazyLock::new(|| {
    let step = 10f64.ln();
    let penalty: [f64; GRID] = std::array::from_fn(|i| logaddexp(0., step * (3 * i) as f64));
    Prior { penalty, shrink: penalty.map(|p| (-p).exp()), log_points: (GRID as f64).ln() }
});

fn logaddexp(x: f64, y: f64) -> f64 {
    if x == y {
        return x + std::f64::consts::LN_2;
    }
    let gap = x - y;
    if gap > 0. {
        x + (-gap).exp().ln_1p()
    } else if gap <= 0. {
        y + gap.exp().ln_1p()
    } else {
        gap
    }
}

pub(crate) fn log_evidence(n: f64, rank: f64, error: f64) -> f64 {
    let prior = &*PRIOR;
    let loss = if error.is_nan() || error > 0. { error } else { 0. };
    let score = |g: usize| {
        let energy = loss + (1. - loss) * prior.shrink[g];
        -0.5 * (rank * prior.penalty[g] + n * energy.ln())
    };
    (1..GRID).fold(score(0), |sum, g| logaddexp(sum, score(g))) - prior.log_points
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_exact_fit_is_charged_only_for_its_rank() {
        let small = log_evidence(100., 1., 0.);
        let large = log_evidence(100., 2., 0.);
        assert!(small > large);
        assert!(log_evidence(100., 1., 0.5) < small);
        assert_eq!(log_evidence(100., 1., -1e-30), small);
        assert!(log_evidence(100., 1., f64::NAN).is_nan());
    }
}
