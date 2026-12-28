use crate::error::LinAlgError;
use crate::lu::Lu;
use crate::mat::{Mat, axpy};
use crate::triangular::norm1_estimate;

fn gemm_acc(x: &Mat, y: &Mat, out: &mut Mat) {
    let n = y.cols();
    for i in 0..x.rows() {
        let dst = &mut out.as_mut_slice()[i * n..(i + 1) * n];
        for (k, &xik) in x.row(i).iter().enumerate() {
            if xik != 0. {
                axpy(xik, y.row(k), dst);
            }
        }
    }
}

fn norm1(a: &Mat) -> f64 {
    let mut sums = vec![0.; a.cols()];
    for row in a.row_iter() {
        sums.iter_mut().zip(row).for_each(|(s, v)| *s += v.abs());
    }
    sums.iter().fold(0., |m, &s| if s > m { s } else { m })
}

fn norm1_power_estimate(a: &Mat, p: usize) -> f64 {
    norm1_estimate(a.rows(), |x, transpose| {
        for _ in 0..p {
            let y = if transpose { a.tmatvec(x) } else { a.matvec(x) };
            x.copy_from_slice(&y);
        }
        true
    })
    .unwrap_or(0.)
}

fn ell(ratio: f64, divisor: f64) -> i32 {
    ((ratio.log2() / divisor).ceil() as i32).max(0)
}

struct Powers {
    a: Mat,
    a2: Mat,
    a4: Mat,
    a6: Mat,
    a8: Mat,
}

fn pick_pade_structure(a: Mat) -> (Powers, usize, i32) {
    const THETA: [f64; 5] = [1.495585217958292e-2, 2.53939833006323e-1, 9.504178996162932e-1, 2.097847961257068, 4.25];
    const COEFF: [f64; 5] = [1.1191048088221578e-11, 1.1167770708198077e-06, 4.982612431049347e-01, 6.56628625e+05, 1.2573361865339437e+19];
    let n = a.rows();
    let dense_powers = n < 400;
    let mut abs_a = a.map(f64::abs);
    let mut w = abs_a.tmatvec(&vec![1.; n]);
    let peak = |w: &[f64]| w.iter().fold(0., |m: f64, &v| if v > m { v } else { m });
    let mut norm_a = peak(&w);
    let spin = |abs_a: &Mat, w: &mut Vec<f64>, times: usize| {
        for _ in 0..times {
            *w = abs_a.tmatvec(w);
        }
    };
    let a2 = a.matmul(&a);
    let a4 = a2.matmul(&a2);
    let a6 = a4.matmul(&a2);
    let d4 = norm1(&a4).powf(0.25);
    let d6 = norm1(&a6).powf(1. / 6.);
    let eta0 = d4.max(d6);
    let mut p = Powers { a, a2, a4, a6, a8: Mat::zeros(0, 0) };

    spin(&abs_a, &mut w, 6);
    if eta0 < THETA[0] && ell(peak(&w) / norm_a / COEFF[0], 6.) == 0 {
        return (p, 3, 0);
    }
    spin(&abs_a, &mut w, 4);
    if eta0 < THETA[1] && ell(peak(&w) / norm_a / COEFF[1], 10.) == 0 {
        return (p, 5, 0);
    }
    let d8 = if dense_powers {
        p.a8 = p.a4.matmul(&p.a4);
        norm1(&p.a8).powf(0.125)
    } else {
        norm1_power_estimate(&p.a, 8).powf(0.125)
    };
    let eta2 = d6.max(d8);
    spin(&abs_a, &mut w, 4);
    if eta2 < THETA[2] && ell(peak(&w) / norm_a / COEFF[2], 14.) == 0 {
        return (p, 7, 0);
    }
    spin(&abs_a, &mut w, 4);
    if eta2 < THETA[3] && ell(peak(&w) / norm_a / COEFF[3], 18.) == 0 {
        if !dense_powers {
            p.a8 = p.a4.matmul(&p.a4);
        }
        return (p, 9, 0);
    }
    let d10 = if dense_powers { norm1(&p.a6.matmul(&p.a4)).powf(0.1) } else { norm1_power_estimate(&p.a, 10).powf(0.1) };
    let eta4 = eta2.min(d8.max(d10));
    let mut s = ((eta4 / THETA[4]).log2().ceil() as i32).max(0);
    if s != 0 {
        abs_a.scale(2f64.powi(-s));
        let shrink = 2f64.powf(-19. * s as f64);
        w.iter_mut().for_each(|v| *v *= shrink);
        norm_a *= 2f64.powi(-s);
    }
    spin(&abs_a, &mut w, 8);
    s += ell(peak(&w) / norm_a / COEFF[4], 26.);
    if s != 0 {
        p.a.scale(2f64.powi(-s));
        p.a2.scale(4f64.powi(-s));
        p.a4.scale(16f64.powi(-s));
        p.a6.scale(64f64.powi(-s));
    }
    (p, 13, s)
}

fn combine(terms: &[(f64, &Mat)], shift: f64) -> Mat {
    let n = terms[0].1.rows();
    let mut out = Mat::zeros(n, n);
    for (idx, dst) in out.as_mut_slice().iter_mut().enumerate() {
        let mut acc = terms[0].0 * terms[0].1.as_slice()[idx];
        for &(c, m) in &terms[1..] {
            acc += c * m.as_slice()[idx];
        }
        *dst = acc;
    }
    if shift != 0. {
        for i in 0..n {
            out[(i, i)] += shift;
        }
    }
    out
}

fn pade_uv(p: &Powers, m: usize) -> (Mat, Mat) {
    let (a, a2, a4, a6, a8) = (&p.a, &p.a2, &p.a4, &p.a6, &p.a8);
    match m {
        3 => {
            let mut u = a.clone();
            u.scale(60.);
            gemm_acc(a2, a, &mut u);
            (u, combine(&[(12., a2)], 120.))
        }
        5 => {
            let t = combine(&[(1., a4), (420., a2)], 15120.);
            (t.matmul(a), combine(&[(30., a4), (3360., a2)], 30240.))
        }
        7 => {
            let t = combine(&[(1., a6), (1512., a4), (277200., a2)], 8648640.);
            let v = combine(&[(56., a6), (25200., a4), (1995840., a2)], 17297280.);
            (t.matmul(a), v)
        }
        9 => {
            let t = combine(&[(1., a8), (3960., a6), (2162160., a4), (302702400., a2)], 8821612800.);
            let v = combine(&[(90., a8), (110880., a6), (30270240., a4), (2075673600., a2)], 17643225600.);
            (t.matmul(a), v)
        }
        _ => {
            let b: [f64; 13] = [
                64764752532480000.,
                32382376266240000.,
                7771770303897600.,
                1187353796428800.,
                129060195264000.,
                10559470521600.,
                670442572800.,
                33522128640.,
                1323241920.,
                40840800.,
                960960.,
                16380.,
                182.,
            ];
            let mut inner = combine(&[(b[7], a6), (b[5], a4), (b[3], a2)], b[1]);
            let q = combine(&[(b[12], a6), (b[10], a4), (b[8], a2)], 0.);
            let mut v = combine(&[(b[6], a6), (b[4], a4), (b[2], a2)], b[0]);
            let high = combine(&[(1., a6), (b[11], a4), (b[9], a2)], 0.);
            gemm_acc(&q, a6, &mut v);
            gemm_acc(&high, a6, &mut inner);
            let mut u = a6.clone();
            gemm_acc(&inner, a, &mut u);
            (u, v)
        }
    }
}

fn bandwidth(a: &Mat) -> (usize, usize) {
    let (mut lower, mut upper) = (0, 0);
    for i in 0..a.rows() {
        for (j, &v) in a.row(i).iter().enumerate() {
            if v != 0. {
                if i > j {
                    lower = lower.max(i - j);
                } else {
                    upper = upper.max(j - i);
                }
            }
        }
    }
    (lower, upper)
}

pub fn expm(a: &Mat) -> Result<Mat, LinAlgError> {
    let n = a.rows();
    if a.cols() != n {
        return Err(LinAlgError::Shape);
    }
    if n == 0 {
        return Ok(Mat::zeros(0, 0));
    }
    let (lband, uband) = bandwidth(a);
    if lband == 0 && uband == 0 {
        let mut out = Mat::zeros(n, n);
        for i in 0..n {
            out[(i, i)] = a[(i, i)].exp();
        }
        return Ok(out);
    }
    if !a.is_finite() {
        return Ok(Mat::filled(n, n, f64::NAN));
    }
    let triangular = lband == 0 || uband == 0;
    let is_lower = uband == 0;
    let diag: Vec<f64> = (0..n).map(|i| a[(i, i)]).collect();
    let side: Vec<f64> = (0..n - 1).map(|i| if is_lower { a[(i + 1, i)] } else { a[(i, i + 1)] }).collect();

    let (powers, m, s) = pick_pade_structure(a.clone());
    let (u, mut w) = pade_uv(&powers, m);
    w.as_mut_slice().iter_mut().zip(u.as_slice()).for_each(|(v, &x)| *v -= x);
    let lu = Lu::new(&w)?;
    if lu.is_singular() {
        return Err(LinAlgError::Singular);
    }
    let mut r = u;
    lu.solve_rows_transposed(&mut r);
    for i in 0..n {
        let row = r.row_mut(i);
        row.iter_mut().for_each(|v| *v *= 2.);
        row[i] += 1.;
    }
    if triangular {
        for iter in (0..s).rev() {
            r = r.matmul(&r);
            let scale = 2f64.powi(-iter);
            let scaled = |i: usize| diag[i] * scale;
            for i in 0..n - 1 {
                let (d_i, d_ip1) = (scaled(i), scaled(i + 1));
                let diff = d_ip1 - d_i;
                let exp_sinch = if diff == 0. { d_i.exp() } else { (d_ip1.exp() - d_i.exp()) / diff };
                let off = exp_sinch * side[i] * scale;
                if is_lower {
                    r[(i, i)] = d_i.exp();
                    r[(i + 1, i)] = off;
                } else {
                    r[(i, i + 1)] = off;
                    r[(i + 1, i + 1)] = d_ip1.exp();
                }
            }
            let corner = if is_lower { n - 1 } else { 0 };
            r[(corner, corner)] = scaled(corner).exp();
        }
    } else {
        for _ in 0..s {
            r = r.matmul(&r);
        }
    }
    Ok(r)
}
