use crate::generator::Generator;

pub fn latin_hypercube(rng: &mut Generator, n: usize, d: usize) -> Vec<f64> {
    let mut samples = rng.uniform_vec(0.0, 1.0, n * d);
    let mut strata: Vec<usize> = Vec::with_capacity(n);
    for j in 0..d {
        strata.clear();
        strata.extend(1..=n);
        rng.shuffle(&mut strata);
        for (i, &stratum) in strata.iter().enumerate() {
            let cell = &mut samples[i * d + j];
            *cell = (stratum as f64 - *cell) / n as f64;
        }
    }
    samples
}
