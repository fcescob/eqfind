use eqfind_core::linalg::{LinAlgError, Mat, norm, qr_r};

const EPS: f64 = f64::EPSILON / 2.;

fn sign(a: f64, b: f64) -> f64 {
    a.abs().copysign(b)
}

fn reflector(alpha: f64, x: &mut [f64]) -> (f64, f64) {
    let size = norm(x);
    if size == 0. {
        return (alpha, 0.);
    }
    let beta = -sign(alpha.hypot(size), alpha);
    let scale = 1. / (alpha - beta);
    x.iter_mut().for_each(|v| *v *= scale);
    (beta, (beta - alpha) / beta)
}

fn rotation(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0. {
        (1., 0., f)
    } else if f == 0. {
        (0., sign(1., g), g.abs())
    } else {
        let d = (f * f + g * g).sqrt();
        let r = sign(d, f);
        (f.abs() / d, g / r, r)
    }
}

fn smaller_singular_value(f: f64, g: f64, h: f64) -> f64 {
    let (fa, ga, ha) = (f.abs(), g.abs(), h.abs());
    let (low, high) = (fa.min(ha), fa.max(ha));
    if low == 0. {
        0.
    } else if ga < high {
        let sum = 1. + low / high;
        let difference = (high - low) / high;
        let ratio = (ga / high) * (ga / high);
        low * (2. / ((sum * sum + ratio).sqrt() + (difference * difference + ratio).sqrt()))
    } else {
        let ratio = high / ga;
        if ratio == 0. {
            (low * high) / ga
        } else {
            let sum = 1. + low / high;
            let difference = (high - low) / high;
            let c = 1. / ((1. + (sum * ratio) * (sum * ratio)).sqrt() + (1. + (difference * ratio) * (difference * ratio)).sqrt());
            let value = (low * c) * ratio;
            value + value
        }
    }
}

fn triangle(f: f64, g: f64, h: f64) -> (f64, f64, f64, f64) {
    let (mut ft, mut fa, mut ht, mut ha) = (f, f.abs(), h, h.abs());
    let mut largest = 1;
    let swap = ha > fa;
    if swap {
        largest = 3;
        std::mem::swap(&mut ft, &mut ht);
        std::mem::swap(&mut fa, &mut ha);
    }
    let (gt, ga) = (g, g.abs());
    let (smin, smax, clt, crt, slt, srt);
    if ga == 0. {
        (smin, smax, clt, crt, slt, srt) = (ha, fa, 1., 1., 0., 0.);
    } else {
        let mut ordinary = true;
        let mut huge = (0., 0., 0., 0., 0., 0.);
        if ga > fa {
            largest = 2;
            if fa / ga < EPS {
                ordinary = false;
                huge = (if ha > 1. { fa / (ga / ha) } else { (fa / ga) * ha }, ga, 1., ft / gt, ht / gt, 1.);
            }
        }
        if ordinary {
            let d = fa - ha;
            let mut l = if d == fa { 1. } else { d / fa };
            let m = gt / ft;
            let mut t = 2. - l;
            let (mm, tt) = (m * m, t * t);
            let s = (tt + mm).sqrt();
            let r = if l == 0. { m.abs() } else { (l * l + mm).sqrt() };
            let a = 0.5 * (s + r);
            if mm == 0. {
                t = if l == 0. { sign(2., ft) * sign(1., gt) } else { gt / sign(d, ft) + m / t };
            } else {
                t = (m / (s + t) + m / (r + l)) * (1. + a);
            }
            l = (t * t + 4.).sqrt();
            let (c, s) = (2. / l, t / l);
            (smin, smax, clt, crt, slt, srt) = (ha / a, fa * a, (c + s * m) / a, c, (ht / ft) * s / a, s);
        } else {
            (smin, smax, clt, crt, slt, srt) = huge;
        }
    }
    let (csl, snl, csr, snr) = if swap { (srt, crt, slt, clt) } else { (clt, slt, crt, srt) };
    let orientation = match largest {
        1 => sign(1., csr) * sign(1., csl) * sign(1., f),
        2 => sign(1., snr) * sign(1., csl) * sign(1., g),
        _ => sign(1., snr) * sign(1., snl) * sign(1., h),
    };
    (sign(smin, orientation * sign(1., f) * sign(1., h)), sign(smax, orientation), snr, csr)
}

fn turn(vt: &mut Mat, j: usize, c: f64, s: f64) {
    for k in 0..vt.cols() {
        let (upper, lower) = (vt[(j - 1, k)], vt[(j, k)]);
        vt[(j, k)] = c * lower - s * upper;
        vt[(j - 1, k)] = s * lower + c * upper;
    }
}

fn diagonalize(d: &mut [f64], e: &mut [f64], vt: &mut Mat) -> Result<(), LinAlgError> {
    let n = d.len();
    if n > 1 {
        let tol = 10f64.max(100f64.min(EPS.powf(-0.125))) * EPS;
        let mut least = d[0].abs();
        let mut mu = least;
        for i in 1..n {
            if least == 0. {
                break;
            }
            mu = d[i].abs() * (mu / (mu + e[i - 1].abs()));
            least = least.min(mu);
        }
        let thresh = (tol * (least / (n as f64).sqrt())).max(6. * (n as f64 * (n as f64 * f64::MIN_POSITIVE)));
        let (mut passes, mut rounds) = (-1i64, 0);
        let (mut old_ll, mut old_m) = (0usize, 0usize);
        let mut fresh = true;
        let mut downward = true;
        let mut rotations: Vec<(usize, f64, f64)> = Vec::with_capacity(n);
        let mut m = n;
        while m > 1 {
            if passes >= n as i64 {
                passes -= n as i64;
                rounds += 1;
                if rounds >= 6 * n {
                    return Err(LinAlgError::NotConverged);
                }
            }
            let mut smax = d[m - 1].abs();
            let mut ll = 0;
            for candidate in (1..m).rev() {
                if e[candidate - 1].abs() <= thresh {
                    e[candidate - 1] = 0.;
                    ll = candidate;
                    break;
                }
                smax = smax.max(d[candidate - 1].abs()).max(e[candidate - 1].abs());
            }
            if ll == m - 1 {
                m -= 1;
                continue;
            }
            ll += 1;
            if ll == m - 1 {
                let (smin, smax, sin, cos) = triangle(d[m - 2], e[m - 2], d[m - 1]);
                d[m - 2] = smax;
                e[m - 2] = 0.;
                d[m - 1] = smin;
                for k in 0..vt.cols() {
                    let (upper, lower) = (vt[(m - 2, k)], vt[(m - 1, k)]);
                    vt[(m - 2, k)] = cos * upper + sin * lower;
                    vt[(m - 1, k)] = cos * lower - sin * upper;
                }
                m -= 2;
                continue;
            }
            if fresh || ll > old_m || m < old_ll {
                downward = d[ll - 1].abs() >= d[m - 1].abs();
                fresh = false;
            }
            let mut smin;
            let mut split = false;
            if downward {
                if e[m - 2].abs() <= tol * d[m - 1].abs() {
                    e[m - 2] = 0.;
                    continue;
                }
                let mut mu = d[ll - 1].abs();
                smin = mu;
                for l in ll..m {
                    if e[l - 1].abs() <= tol * mu {
                        e[l - 1] = 0.;
                        split = true;
                        break;
                    }
                    mu = d[l].abs() * (mu / (mu + e[l - 1].abs()));
                    smin = smin.min(mu);
                }
            } else {
                if e[ll - 1].abs() <= tol * d[ll - 1].abs() {
                    e[ll - 1] = 0.;
                    continue;
                }
                let mut mu = d[m - 1].abs();
                smin = mu;
                for l in (ll..m).rev() {
                    if e[l - 1].abs() <= tol * mu {
                        e[l - 1] = 0.;
                        split = true;
                        break;
                    }
                    mu = d[l - 1].abs() * (mu / (mu + e[l - 1].abs()));
                    smin = smin.min(mu);
                }
            }
            if split {
                continue;
            }
            (old_ll, old_m) = (ll, m);
            let shift = if n as f64 * tol * (smin / smax) <= EPS.max(0.01 * tol) {
                0.
            } else {
                let (first, shift) = if downward {
                    (d[ll - 1].abs(), smaller_singular_value(d[m - 2], e[m - 2], d[m - 1]))
                } else {
                    (d[m - 1].abs(), smaller_singular_value(d[ll - 1], e[ll - 1], d[ll]))
                };
                if first > 0. && (shift / first) * (shift / first) < EPS { 0. } else { shift }
            };
            passes += (m - ll) as i64;
            rotations.clear();
            if shift == 0. {
                let (mut cs, mut old_cs, mut old_sn) = (1., 1., 0.);
                if downward {
                    for i in ll..m {
                        let (c, s, r) = rotation(d[i - 1] * cs, e[i - 1]);
                        cs = c;
                        if i > ll {
                            e[i - 2] = old_sn * r;
                        }
                        (old_cs, old_sn, d[i - 1]) = rotation(old_cs * r, d[i] * s);
                        rotations.push((i, c, s));
                    }
                    let h = d[m - 1] * cs;
                    d[m - 1] = h * old_cs;
                    e[m - 2] = h * old_sn;
                } else {
                    for i in (ll + 1..=m).rev() {
                        let (c, s, r) = rotation(d[i - 1] * cs, e[i - 2]);
                        cs = c;
                        if i < m {
                            e[i - 1] = old_sn * r;
                        }
                        (old_cs, old_sn, d[i - 1]) = rotation(old_cs * r, d[i - 2] * s);
                        rotations.push((i - 1, old_cs, -old_sn));
                    }
                    let h = d[ll - 1] * cs;
                    d[ll - 1] = h * old_cs;
                    e[ll - 1] = h * old_sn;
                }
            } else if downward {
                let mut f = (d[ll - 1].abs() - shift) * (sign(1., d[ll - 1]) + shift / d[ll - 1]);
                let mut g = e[ll - 1];
                for i in ll..m {
                    let (cosr, sinr, r) = rotation(f, g);
                    if i > ll {
                        e[i - 2] = r;
                    }
                    f = cosr * d[i - 1] + sinr * e[i - 1];
                    e[i - 1] = cosr * e[i - 1] - sinr * d[i - 1];
                    g = sinr * d[i];
                    d[i] *= cosr;
                    let (cosl, sinl, r) = rotation(f, g);
                    d[i - 1] = r;
                    f = cosl * e[i - 1] + sinl * d[i];
                    d[i] = cosl * d[i] - sinl * e[i - 1];
                    if i < m - 1 {
                        g = sinl * e[i];
                        e[i] *= cosl;
                    }
                    rotations.push((i, cosr, sinr));
                }
                e[m - 2] = f;
            } else {
                let mut f = (d[m - 1].abs() - shift) * (sign(1., d[m - 1]) + shift / d[m - 1]);
                let mut g = e[m - 2];
                for i in (ll + 1..=m).rev() {
                    let (cosr, sinr, r) = rotation(f, g);
                    if i < m {
                        e[i - 1] = r;
                    }
                    f = cosr * d[i - 1] + sinr * e[i - 2];
                    e[i - 2] = cosr * e[i - 2] - sinr * d[i - 1];
                    g = sinr * d[i - 2];
                    d[i - 2] *= cosr;
                    let (cosl, sinl, r) = rotation(f, g);
                    d[i - 1] = r;
                    f = cosl * e[i - 2] + sinl * d[i - 2];
                    d[i - 2] = cosl * d[i - 2] - sinl * e[i - 2];
                    if i > ll + 1 {
                        g = sinl * e[i - 3];
                        e[i - 3] *= cosl;
                    }
                    rotations.push((i - 1, cosl, -sinl));
                }
                e[ll - 1] = f;
            }
            for &(j, c, s) in &rotations {
                turn(vt, j, c, s);
            }
            let end = if downward { m - 2 } else { ll - 1 };
            if e[end].abs() <= thresh {
                e[end] = 0.;
            }
        }
    }
    for (i, value) in d.iter_mut().enumerate() {
        if *value < 0. {
            *value = -*value;
            vt.row_mut(i).iter_mut().for_each(|v| *v = -*v);
        }
    }
    for i in 1..n {
        let last = n - i;
        let mut at = 0;
        for j in 1..=last {
            if d[j] <= d[at] {
                at = j;
            }
        }
        if at != last {
            d.swap(at, last);
            for k in 0..vt.cols() {
                let (p, q) = (vt[(at, k)], vt[(last, k)]);
                vt[(at, k)] = q;
                vt[(last, k)] = p;
            }
        }
    }
    Ok(())
}

pub(crate) fn right_singular_vectors(a: &Mat) -> Result<Mat, LinAlgError> {
    let n = a.cols();
    if !a.is_finite() {
        return Err(LinAlgError::NotConverged);
    }
    let mut r = qr_r(a);
    let (mut d, mut e, mut taus) = (vec![0.; n], vec![0.; n.saturating_sub(1)], vec![0.; n]);
    let mut v = vec![0.; n];
    for i in 0..n {
        let below = n - i - 1;
        for (k, slot) in v[..below].iter_mut().enumerate() {
            *slot = r[(i + 1 + k, i)];
        }
        let (beta, tau) = reflector(r[(i, i)], &mut v[..below]);
        d[i] = beta;
        if i + 1 == n {
            break;
        }
        if tau != 0. {
            for col in i + 1..n {
                let mut w = r[(i, col)];
                for k in 0..below {
                    w += v[k] * r[(i + 1 + k, col)];
                }
                r[(i, col)] -= tau * w;
                for k in 0..below {
                    r[(i + 1 + k, col)] -= tau * v[k] * w;
                }
            }
        }
        let right = n - i - 2;
        for (k, slot) in v[..right].iter_mut().enumerate() {
            *slot = r[(i, i + 2 + k)];
        }
        let (beta, tau) = reflector(r[(i, i + 1)], &mut v[..right]);
        e[i] = beta;
        taus[i] = tau;
        for k in 0..right {
            r[(i, i + 2 + k)] = v[k];
        }
        if tau != 0. {
            for row in i + 1..n {
                let mut w = r[(row, i + 1)];
                for k in 0..right {
                    w += r[(row, i + 2 + k)] * v[k];
                }
                r[(row, i + 1)] -= tau * w;
                for k in 0..right {
                    r[(row, i + 2 + k)] -= tau * w * v[k];
                }
            }
        }
    }
    let mut vt = Mat::identity(n);
    diagonalize(&mut d, &mut e, &mut vt)?;
    for i in (0..n.saturating_sub(1)).rev() {
        if taus[i] != 0. {
            let right = n - i - 2;
            for row in 0..n {
                let mut w = vt[(row, i + 1)];
                for k in 0..right {
                    w += vt[(row, i + 2 + k)] * r[(i, i + 2 + k)];
                }
                vt[(row, i + 1)] -= taus[i] * w;
                for k in 0..right {
                    vt[(row, i + 2 + k)] -= taus[i] * w * r[(i, i + 2 + k)];
                }
            }
        }
    }
    Ok(vt)
}
