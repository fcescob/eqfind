use super::*;

pub(super) fn recover(panel: &Panel) -> Option<Expr> {
    let n = panel.y.len();
    let d = panel.cols.dimension();
    let mut peak = (0.22 * n as f64 * panel.peak).powi(2);
    let mut winner = None;
    let steps: Vec<_> = (0..d).map(|j| PI / (10. * max_abs(panel.cols.col(j)))).collect();
    for (phase, &step) in steps.iter().enumerate() {
        let x = panel.cols.col(phase);
        for k in 4..MAIN + 4 {
            let base = k as f64 * step;
            let (mut a, mut b) = (0., 0.);
            for (&t, y) in x.iter().zip(panel.y) {
                let (s, c) = (base * t).sin_cos();
                a += c * y;
                b -= s * y;
            }
            let power = a * a + b * b;
            if power > peak {
                peak = power;
                winner = Some((phase, base, b.atan2(a)));
            }
        }
    }
    let (phase, base, shift) = winner?;
    let residual: Vec<_> = panel
        .cols
        .col(phase)
        .iter()
        .zip(panel.y)
        .map(|(x, y)| {
            let (s, c) = (base * x + shift).sin_cos();
            s * (c - y / panel.peak)
        })
        .collect();
    let mut best = 0.;
    let mut seed = None;
    for numerator in 0..d {
        if numerator == phase {
            continue;
        }
        let v = panel.cols.col(numerator);
        let signal = Mat::from_fn(MAIN, n, |i, j| residual[j] * ((i + 4) as f64 * steps[numerator] * v[j]).sin());
        for (denominator, &step) in steps.iter().enumerate() {
            if denominator == phase || denominator == numerator {
                continue;
            }
            let z = panel.cols.col(denominator);
            let weight = Mat::from_fn(n, MAIN, |i, j| ((j + 4) as f64 * step * z[i]).cos());
            let lines = signal.matmul(&weight);
            for k in 0..MAIN {
                let score = max_abs(lines.row(k));
                if score > best {
                    best = score;
                    let inner = (k + 4) as f64 * steps[numerator];
                    seed = Some(Scan { panel, denominator, seed: Seed { phase, numerator, base, inner, shift, merit: score } });
                }
            }
        }
    }
    let scan = seed?;
    scan.refine(scan.search()?)
}
