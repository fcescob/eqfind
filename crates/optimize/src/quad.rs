use std::fmt;

use crate::util::{EPS, fmadd, pow};

const UFLOW: f64 = f64::MIN_POSITIVE;
const OFLOW: f64 = f64::MAX;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuadOptions {
    pub epsabs: f64,
    pub epsrel: f64,
    pub limit: usize,
}

impl Default for QuadOptions {
    fn default() -> Self {
        Self { epsabs: 1.49e-8, epsrel: 1.49e-8, limit: 50 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuadResult {
    pub value: f64,
    pub abserr: f64,
    pub neval: usize,
    pub last: usize,
    pub ier: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuadError {
    InvalidTolerance,
    InvalidLimit,
    InfiniteInterval,
}

impl fmt::Display for QuadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidTolerance => "If 'epsabs'<=0, 'epsrel' must be greater than both 5e-29 and 50*(machine epsilon).",
            Self::InvalidLimit => "Invalid 'limit' argument. There must be at least one subinterval",
            Self::InfiniteInterval => "infinite integration limits are not supported",
        })
    }
}

impl std::error::Error for QuadError {}

#[allow(clippy::excessive_precision)]
fn dqk21(f: &mut impl FnMut(f64) -> f64, a: f64, b: f64) -> (f64, f64, f64, f64) {
    const WG: [f64; 5] = [
        0.066671344308688137593568809893332,
        0.149451349150580593145776339657697,
        0.219086362515982043995534934228163,
        0.269266719309996355091226921569469,
        0.295524224714752870173892994651338,
    ];
    const XGK: [f64; 11] = [
        0.995657163025808080735527280689003,
        0.973906528517171720077964012084452,
        0.930157491355708226001207180059508,
        0.865063366688984510732096688423493,
        0.780817726586416897063717578345042,
        0.679409568299024406234327365114874,
        0.562757134668604683339000099272694,
        0.433395394129247190799265943165784,
        0.294392862701460198131126603103866,
        0.148874338981631210884826001129720,
        0.000000000000000000000000000000000,
    ];
    const WGK: [f64; 11] = [
        0.011694638867371874278064396062192,
        0.032558162307964727478818972459390,
        0.054755896574351996031381300244580,
        0.075039674810919952767043140916190,
        0.093125454583697605535065465083366,
        0.109387158802297641899210590325805,
        0.123491976262065851077958109831074,
        0.134709217311473325928054001771707,
        0.142775938577060080797094273138717,
        0.147739104901338491374841515972068,
        0.149445554002916905664936468389821,
    ];

    let centr = 0.5 * (a + b);
    let hlgth = 0.5 * (b - a);
    let dhlgth = hlgth.abs();

    let fc = f(centr);
    let mut resg = 0.;
    let mut resk = WGK[10] * fc;
    let mut resabs = resk.abs();
    let mut fv1 = [0.; 10];
    let mut fv2 = [0.; 10];
    for (j, &wg) in WG.iter().enumerate() {
        let jtw = 2 * j + 1;
        let absc = hlgth * XGK[jtw];
        let fval1 = f(centr - absc);
        let fval2 = f(centr + absc);
        fv1[jtw] = fval1;
        fv2[jtw] = fval2;
        let fsum = fval1 + fval2;
        resg = fmadd(wg, fsum, resg);
        resk = fmadd(WGK[jtw], fsum, resk);
        resabs = fmadd(WGK[jtw], fval1.abs() + fval2.abs(), resabs);
    }
    for j in 0..5 {
        let jtwm1 = 2 * j;
        let absc = hlgth * XGK[jtwm1];
        let fval1 = f(centr - absc);
        let fval2 = f(centr + absc);
        fv1[jtwm1] = fval1;
        fv2[jtwm1] = fval2;
        let fsum = fval1 + fval2;
        resk = fmadd(WGK[jtwm1], fsum, resk);
        resabs = fmadd(WGK[jtwm1], fval1.abs() + fval2.abs(), resabs);
    }

    let reskh = resk * 0.5;
    let mut resasc = WGK[10] * (fc - reskh).abs();
    for j in 0..10 {
        resasc = fmadd(WGK[j], (fv1[j] - reskh).abs() + (fv2[j] - reskh).abs(), resasc);
    }

    let result = resk * hlgth;
    resabs *= dhlgth;
    resasc *= dhlgth;
    let mut abserr = ((resk - resg) * hlgth).abs();
    if resasc != 0. && abserr != 0. {
        abserr = resasc * pow(200. * abserr / resasc, 1.5).min(1.);
    }
    if resabs > UFLOW / (50. * EPS) {
        abserr = (EPS * 50. * resabs).max(abserr);
    }
    (result, abserr, resabs, resasc)
}

fn dqpsrt(limit: usize, last: usize, maxerr: &mut usize, ermax: &mut f64, elist: &[f64], iord: &mut [usize], nrmax: &mut usize) {
    if last <= 2 {
        iord[0] = 0;
        iord[1] = 1;
        *maxerr = iord[*nrmax];
        *ermax = elist[*maxerr];
        return;
    }

    let errmax = elist[*maxerr];
    while *nrmax > 0 && errmax > elist[iord[*nrmax - 1]] {
        iord[*nrmax] = iord[*nrmax - 1];
        *nrmax -= 1;
    }

    let jupbn = if last > limit / 2 + 2 { limit - last + 2 } else { last - 1 };
    let errmin = elist[last - 1];
    let jbnd = jupbn - 1;
    let ibeg = *nrmax + 1;

    let mut insert_at = None;
    for i in ibeg..=jbnd {
        if errmax >= elist[iord[i]] {
            insert_at = Some(i);
            break;
        }
        iord[i - 1] = iord[i];
    }
    match insert_at {
        None => {
            iord[jbnd] = *maxerr;
            iord[jupbn] = last - 1;
        }
        Some(i) => {
            iord[i - 1] = *maxerr;
            let mut k = jbnd;
            for _ in i..=jbnd {
                if errmin < elist[iord[k]] {
                    break;
                }
                iord[k + 1] = iord[k];
                k -= 1;
            }
            if errmin < elist[iord[k]] {
                iord[k + 1] = last - 1;
            } else {
                iord[i] = last - 1;
            }
        }
    }
    *maxerr = iord[*nrmax];
    *ermax = elist[*maxerr];
}

#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn dqelg(n: &mut usize, epstab: &mut [f64; 52], res3la: &mut [f64; 3], nres: &mut usize) -> (f64, f64) {
    const LIMEXP: usize = 49;
    let starting_n = *n;
    *nres += 1;
    let mut abserr = OFLOW;
    let mut result = epstab[*n];
    if *n < 2 {
        return (result, abserr.max(5. * EPS * result.abs()));
    }

    epstab[*n + 2] = epstab[*n];
    let newelm = *n / 2;
    epstab[*n] = OFLOW;
    let mut k1 = *n;
    for i in 0..newelm {
        let (k2, k3) = (k1 - 1, k1 - 2);
        let mut res = epstab[k1 + 2];
        let (e0, e1, e2) = (epstab[k3], epstab[k2], res);
        let e1abs = e1.abs();
        let delta2 = e2 - e1;
        let err2 = delta2.abs();
        let tol2 = e2.abs().max(e1abs) * EPS;
        let delta3 = e1 - e0;
        let err3 = delta3.abs();
        let tol3 = e1abs.max(e0.abs()) * EPS;
        if !(err2 > tol2 || err3 > tol3) {
            return (res, (err2 + err3).max(5. * EPS * res.abs()));
        }
        let e3 = epstab[k1];
        epstab[k1] = e1;
        let delta1 = e1 - e3;
        let err1 = delta1.abs();
        let tol1 = e1abs.max(e3.abs()) * EPS;
        if err1 <= tol1 || err2 <= tol2 || err3 <= tol3 {
            *n = i + i;
            break;
        }
        let ss = 1. / delta1 + 1. / delta2 - 1. / delta3;
        let epsinf = (ss * e1).abs();
        if !(epsinf > 1e-4) {
            *n = i + i;
            break;
        }
        res = e1 + 1. / ss;
        epstab[k1] = res;
        k1 -= 2;
        let error = err2 + (res - e2).abs() + err3;
        if !(error > abserr) {
            abserr = error;
            result = res;
        }
    }

    if *n == LIMEXP {
        *n = 2 * (LIMEXP / 2);
    }
    let n2_rem = starting_n % 2;
    for i in 0..=newelm {
        epstab[2 * i + n2_rem] = epstab[2 * i + 2 + n2_rem];
    }
    if *n != starting_n {
        let shift = starting_n - *n;
        for i in 0..=*n {
            epstab[i] = epstab[i + shift];
        }
    }

    if *nres < 4 {
        res3la[*nres - 1] = result;
        abserr = OFLOW;
    } else {
        abserr = (result - res3la[2]).abs() + (result - res3la[1]).abs() + (result - res3la[0]).abs();
        res3la[0] = res3la[1];
        res3la[1] = res3la[2];
        res3la[2] = result;
    }
    (result, abserr.max(5. * EPS * result.abs()))
}

enum Exit {
    Sum,
    Test,
}

#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn dqagse(f: &mut impl FnMut(f64) -> f64, a: f64, b: f64, epsabs: f64, epsrel: f64, limit: usize) -> (f64, f64, usize, i32) {
    let mut ier = 0;
    if epsabs <= 0. && epsrel < (50. * EPS).max(0.5e-28) {
        return (0., 0., 0, 6);
    }

    let mut alist = vec![0.; limit];
    let mut blist = vec![0.; limit];
    let mut rlist = vec![0.; limit];
    let mut elist = vec![0.; limit];
    let mut iord = vec![0usize; limit.max(2)];
    alist[0] = a;
    blist[0] = b;

    let (mut result, mut abserr, defabs, resabs) = dqk21(f, a, b);
    let dres = result.abs();
    let mut errbnd = epsabs.max(epsrel * dres);
    let mut last = 1;
    rlist[0] = result;
    elist[0] = abserr;
    if abserr <= 100. * EPS * defabs && abserr > errbnd {
        ier = 2;
    }
    if limit == 1 {
        ier = 1;
    }
    if ier != 0 || (abserr <= errbnd && abserr != resabs) || abserr == 0. {
        return (result, abserr, last, ier);
    }

    let mut rlist2 = [0.; 52];
    let mut res3la = [0.; 3];
    rlist2[0] = result;
    let mut errmax = abserr;
    let mut maxerr = 0;
    let mut area = result;
    let mut errsum = abserr;
    abserr = OFLOW;
    let mut nrmax = 0;
    let mut nres = 0;
    let mut numrl2 = 1;
    let mut ktmin = 0;
    let mut extrap = false;
    let mut noext = false;
    let (mut iroff1, mut iroff2, mut iroff3) = (0, 0, 0);
    let mut ierror = 0;
    let (mut small, mut erlarg, mut ertest, mut correc) = (0f64, 0f64, 0f64, 0f64);
    let ksgn = if dres >= (1. - 50. * EPS) * defabs { 1 } else { -1 };

    let mut exit = Exit::Test;
    for l in 1..limit {
        last = l + 1;

        let a1 = alist[maxerr];
        let b1 = 0.5 * (alist[maxerr] + blist[maxerr]);
        let a2 = b1;
        let b2 = blist[maxerr];
        let erlast = errmax;
        let (area1, error1, _, defab1) = dqk21(f, a1, b1);
        let (area2, error2, _, defab2) = dqk21(f, a2, b2);

        let area12 = area1 + area2;
        let error12 = error1 + error2;
        errsum = errsum + error12 - errmax;
        area = area + area12 - rlist[maxerr];
        if defab1 != error1 && defab2 != error2 {
            if !((rlist[maxerr] - area12).abs() > 1.0e-5 * area12.abs() || error12 < 0.99 * errmax) {
                if extrap {
                    iroff2 += 1;
                } else {
                    iroff1 += 1;
                }
            }
            if l > 9 && error12 > errmax {
                iroff3 += 1;
            }
        }
        rlist[maxerr] = area1;
        rlist[l] = area2;
        errbnd = epsabs.max(epsrel * area.abs());

        if iroff1 + iroff2 >= 10 || iroff3 >= 20 {
            ier = 2;
        }
        if iroff2 >= 5 {
            ierror = 3;
        }
        if last == limit {
            ier = 1;
        }
        if a1.abs().max(b2.abs()) <= (1. + 100. * EPS) * fmadd(1000., UFLOW, a2.abs()) {
            ier = 4;
        }

        if !(error2 > error1) {
            alist[l] = a2;
            blist[maxerr] = b1;
            blist[l] = b2;
            elist[maxerr] = error1;
            elist[l] = error2;
        } else {
            alist[maxerr] = a2;
            alist[l] = a1;
            blist[l] = b1;
            rlist[maxerr] = area2;
            rlist[l] = area1;
            elist[maxerr] = error2;
            elist[l] = error1;
        }

        dqpsrt(limit, last, &mut maxerr, &mut errmax, &elist, &mut iord, &mut nrmax);

        if errsum <= errbnd {
            exit = Exit::Sum;
            break;
        }
        if ier != 0 {
            break;
        }
        if l == 1 {
            small = (b - a).abs() * 0.375;
            erlarg = errsum;
            ertest = errbnd;
            rlist2[1] = area;
            continue;
        }
        if noext {
            continue;
        }

        erlarg -= erlast;
        if (b1 - a1).abs() > small {
            erlarg += error12;
        }
        if !extrap {
            if (blist[maxerr] - alist[maxerr]).abs() > small {
                continue;
            }
            extrap = true;
            nrmax = 1;
        }

        if !(ierror == 3 || erlarg <= ertest) {
            let jupbnd = if last > 2 + limit / 2 { limit + 3 - last } else { last };
            let mut larger_interval = false;
            let mut remaining = jupbnd.saturating_sub(nrmax);
            while remaining > 0 {
                maxerr = iord[nrmax];
                errmax = elist[maxerr];
                if (blist[maxerr] - alist[maxerr]).abs() > small {
                    larger_interval = true;
                    break;
                }
                nrmax += 1;
                remaining -= 1;
            }
            if larger_interval {
                continue;
            }
        }

        numrl2 += 1;
        rlist2[numrl2] = area;
        let (reseps, abseps) = dqelg(&mut numrl2, &mut rlist2, &mut res3la, &mut nres);
        ktmin += 1;
        if ktmin > 5 && abserr < 1.0e-3 * errsum {
            ier = 5;
        }
        if !(abseps >= abserr) {
            ktmin = 0;
            abserr = abseps;
            result = reseps;
            correc = erlarg;
            ertest = epsabs.max(epsrel * reseps.abs());
            if abserr <= ertest {
                break;
            }
        }

        if numrl2 == 0 {
            noext = true;
        }
        if ier == 5 {
            break;
        }
        maxerr = iord[0];
        errmax = elist[maxerr];
        nrmax = 0;
        extrap = false;
        small *= 0.5;
        erlarg = errsum;
    }

    let mut use_sum = matches!(exit, Exit::Sum) || abserr == OFLOW;
    let mut check_divergence = false;
    if !use_sum {
        if ier + ierror == 0 {
            check_divergence = true;
        } else {
            if ierror == 3 {
                abserr += correc;
            }
            if ier == 0 {
                ier = 3;
            }
            if result != 0. && area != 0. {
                if abserr / result.abs() > errsum / area.abs() {
                    use_sum = true;
                } else {
                    check_divergence = true;
                }
            } else if abserr > errsum {
                use_sum = true;
            } else if area != 0. {
                check_divergence = true;
            }
        }
    }
    if check_divergence
        && !(ksgn == -1 && result.abs().max(area.abs()) <= defabs * 0.01)
        && (0.01 > result / area || result / area > 100. || errsum > area.abs())
    {
        ier = 6;
    }
    if use_sum {
        result = rlist[..last].iter().fold(0., |acc, r| acc + r);
        abserr = errsum;
    }
    if ier > 2 {
        ier -= 1;
    }
    (result, abserr, last, ier)
}

pub fn quad(mut f: impl FnMut(f64) -> f64, a: f64, b: f64, opts: &QuadOptions) -> Result<QuadResult, QuadError> {
    if a == b {
        return Ok(QuadResult { value: 0., abserr: 0., neval: 0, last: 0, ier: 0 });
    }
    let flip = b < a;
    let (lo, hi) = (if b < a { b } else { a }, if b > a { b } else { a });
    if lo == f64::NEG_INFINITY || hi == f64::INFINITY {
        return Err(QuadError::InfiniteInterval);
    }
    if opts.limit < 1 {
        return Err(QuadError::InvalidLimit);
    }
    let (value, abserr, last, ier) = dqagse(&mut f, lo, hi, opts.epsabs, opts.epsrel, opts.limit);
    if ier == 6 {
        return Err(QuadError::InvalidTolerance);
    }
    Ok(QuadResult { value: if flip { -value } else { value }, abserr, neval: 42 * last - 21, last, ier })
}
