use eqfind_core::linalg::{mean, median, std};

pub fn is_noise(cols: &[&[f64]], residual: &[f64]) -> bool {
    bell(residual) && !smooth(cols, residual)
}

fn bell(residual: &[f64]) -> bool {
    let n = residual.len() as f64;
    let center = mean(residual);
    let moment = |p: i32| residual.iter().map(|r| (r - center).powi(p)).sum::<f64>() / n;
    let excess = (moment(4) / moment(2).powi(2) - 3.) / (24. / n).sqrt();
    (-3.2..4.5).contains(&excess)
}

fn smooth(cols: &[&[f64]], residual: &[f64]) -> bool {
    let n = residual.len().min(512);
    let center = median(residual);
    let deviation = median(&residual.iter().map(|r| (r - center).abs()).collect::<Vec<_>>());
    let signed: Vec<f64> = residual[..n].iter().map(|r| (r - center).clamp(-3. * deviation, 3. * deviation)).collect();
    let typical = signed.iter().map(|r| r.abs()).sum::<f64>() / n as f64;
    let size: Vec<f64> = signed.iter().map(|r| r.abs() - typical).collect();
    let energy = |v: &[f64]| v.iter().map(|r| r * r).sum::<f64>();
    let along = cols.iter().any(|x| {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
        [&signed, &size].into_iter().any(|v| {
            let shared: f64 = order.windows(2).map(|w| v[w[0]] * v[w[1]]).sum();
            shared > 3.7 / (n as f64).sqrt() * energy(v)
        })
    });
    if along || cols.len() == 1 {
        return along;
    }
    let units: Vec<f64> = cols.iter().map(|x| std(x).max(f64::MIN_POSITIVE).recip()).collect();
    let nearest = |i: usize| {
        let distance = |k: usize| cols.iter().zip(&units).map(|(x, u)| ((x[i] - x[k]) * u).powi(2)).sum::<f64>();
        (0..n).filter(|&k| k != i).min_by(|&a, &b| distance(a).total_cmp(&distance(b)))
    };
    let shared: f64 = (0..n).filter_map(|i| Some(signed[i] * signed[nearest(i)?])).sum();
    shared > 2.5 * (2. / n as f64).sqrt() * energy(&signed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn a_missing_wave_is_flatter_than_noise_and_a_pole_is_steeper() {
        let mut rng = Generator::new(8);
        let phase = rng.uniform_vec(0., 900., 400);
        assert!(!bell(&phase.iter().map(|p| p.sin()).collect::<Vec<_>>()));
        assert!(!bell(&phase.iter().map(|p| 1. / (p - 450.)).collect::<Vec<_>>()));
        for n in [48, 200, 1000] {
            let wrong = (0..200).filter(|_| !bell(&rng.standard_normal_vec(n))).count();
            assert!(wrong <= 4, "{wrong} of 200 Gaussian samples of {n} rejected");
        }
    }

    #[test]
    fn a_smooth_remainder_is_not_noise() {
        let mut rng = Generator::new(3);
        let table = |rng: &mut Generator, d: usize, n: usize, lo: f64, hi: f64| (0..d).map(|_| rng.uniform_vec(lo, hi, n)).collect::<Vec<_>>();
        let pair = table(&mut rng, 2, 200, 0.35, 1.85);
        let pair: Vec<&[f64]> = pair.iter().map(Vec::as_slice).collect();
        let wave: Vec<f64> = (0..200).map(|i| (4. * pair[0][i] - pair[1][i]).sin()).collect();
        assert!(smooth(&pair, &wave));
        let wide = table(&mut rng, 5, 400, -10., 10.);
        let wide: Vec<&[f64]> = wide.iter().map(Vec::as_slice).collect();
        assert!(smooth(&wide, &wide[2].iter().map(|v| (4.87 * v).sin()).collect::<Vec<_>>()));
        let uneven: Vec<f64> = (0..400).map(|i| wide[0][i] * (90. * wide[1][i]).sin()).collect();
        assert!(smooth(&wide, &uneven));
        let misses = (0..40).filter(|_| smooth(&pair, &rng.standard_normal_vec(200))).count();
        assert!(misses <= 2, "{misses} of 40 noise vectors called smooth");
    }
}
