pub(crate) struct Factors {
    pub s: Vec<f64>,
    pub v: Vec<f64>,
    pub uf: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SvdError {
    NonFinite,
    NotConverged,
}

pub(crate) fn factor(rows: usize, n: usize, entry: impl Fn(usize, usize) -> f64, f: &[f64]) -> Result<Factors, SvdError> {
    let k = rows.min(n);
    if k == 0 {
        return Ok(Factors { s: Vec::new(), v: Vec::new(), uf: Vec::new() });
    }
    let a = faer::Mat::<f64>::from_fn(rows, n, &entry);
    for j in 0..n {
        for i in 0..rows {
            if !a[(i, j)].is_finite() {
                return Err(SvdError::NonFinite);
            }
        }
    }
    let svd = a.thin_svd().map_err(|_| SvdError::NotConverged)?;
    let (u, vmat, sigma) = (svd.U(), svd.V(), svd.S().column_vector());
    let s: Vec<f64> = (0..k).map(|i| sigma[i]).collect();
    let mut v = vec![0.; n * k];
    for i in 0..n {
        for c in 0..k {
            v[i * k + c] = vmat[(i, c)];
        }
    }
    let uf = (0..k)
        .map(|c| {
            let mut acc = 0.;
            for (i, &fi) in f.iter().enumerate() {
                acc += u[(i, c)] * fi;
            }
            acc
        })
        .collect();
    Ok(Factors { s, v, uf })
}
