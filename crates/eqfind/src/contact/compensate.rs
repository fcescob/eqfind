use super::*;

const HI: f64 = 0.6931471805601177;
const LO: f64 = -1.7239444525614835e-13;

fn times(x: Expr, c: f64) -> Expr {
    mul(x, Expr::float(c))
}
fn sub(a: Expr, b: Expr) -> Expr {
    add(a, times(b, -1.))
}
fn floor(a: Expr) -> Expr {
    function(Fun::Floor, a)
}
fn round(a: Expr) -> Expr {
    floor(add(a, Expr::half()))
}
fn grid(x: &Expr, bits: i32) -> Expr {
    let unit = 2f64.powi(bits);
    times(round(times(x.clone(), unit)), unit.recip())
}

fn horner(x: &Expr, coefficients: &[f64]) -> Expr {
    let (&last, rest) = coefficients.split_last().unwrap();
    rest.iter().rev().fold(Expr::float(last), |p, &q| add(mul(x.clone(), p), Expr::float(q)))
}

fn coefficients<const N: usize>(head: &[f64]) -> [f64; N] {
    let mut factorial = 2.;
    std::array::from_fn(|i| {
        factorial *= (i + 3) as f64;
        (1. - head.get(i).copied().unwrap_or(0.) * factorial) / factorial
    })
}

pub(super) fn exponential(x: Expr) -> Expr {
    let gate = function(Fun::Sign, add(Expr::one(), function(Fun::Sign, add(x.clone(), Expr::int(800)))));
    let x = mul(gate.clone(), x);
    let k = round(times(x.clone(), std::f64::consts::LOG2_E));
    let r = sub(x, times(k.clone(), HI));
    let (leading, tail) = parts(r, times(k.clone(), -LO));
    rescale(gate, k, add(leading, tail))
}

fn parts(r: Expr, correction: Expr) -> (Expr, Expr) {
    let a = grid(&r, 8);
    let d = grid(&r, 24);
    let b = sub(d.clone(), a.clone());
    let c = add(sub(r, d.clone()), correction);
    let aa = mul(a.clone(), a.clone());
    let bb = mul(b.clone(), b.clone());
    let cube = mul(aa.clone(), a.clone());
    let mut head = [0.; 3];
    for (v, (n, bits)) in head.iter_mut().zip([(6., 28), (24., 20), (120., 12)]) {
        let scale = 2f64.powi(bits);
        *v = (scale / n).round() / scale;
    }
    let slope = 3. / 16.;
    let quadratic = add(add(Expr::one(), d.clone()), times(mul(d.clone(), d.clone()), 0.5));
    let cubic = mul(cube.clone(), add(horner(&a, &head), times(b.clone(), slope)));
    let leading = add(quadratic, add(cubic, times(mul(aa, b.clone()), 0.5)));

    let ar = horner(&a, &coefficients::<15>(&head));
    let br = horner(&a, &coefficients::<14>(&[slope]));
    let tail_a = mul(cube, add(ar, mul(b.clone(), br)));
    let ea = function(Fun::Exp, a);
    let tail_b = mul(bb, add(times(sub(ea.clone(), Expr::one()), 0.5), mul(mul(b.clone(), ea), horner(&b, &coefficients::<5>(&[])))));
    let tail_c = mul(mul(c.clone(), add(Expr::one(), times(c, 0.5))), function(Fun::Exp, d));
    (leading, add(add(tail_a, tail_b), tail_c))
}

fn rescale(gate: Expr, k: Expr, reduced: Expr) -> Expr {
    let half = floor(times(k.clone(), 0.5));
    let two = |p| Expr::raw(Node::Pow(Expr::int(2), p));
    mul(gate, mul(two(half.clone()), mul(two(sub(k, half)), reduced)))
}

pub(super) fn lattice(x: Expr) -> Expr {
    let gate = function(Fun::Sign, add(Expr::one(), function(Fun::Sign, add(x.clone(), Expr::int(800)))));
    let x = mul(gate.clone(), x);
    let k = round(times(x.clone(), 128. * std::f64::consts::LOG2_E));
    let (n, s, tail) = scale_parts(&k);
    let r = sub(sub(x, times(k.clone(), LOG_STEP)), times(k, LOG_REST));
    let u = increment(tail, r.clone(), r.clone());
    let answer = scaled_sum(s, u.clone(), u);
    rescale(gate, n, answer)
}

const LOG_STEP: f64 = 0.005415212348111709;
const LOG_REST: f64 = 1.2864023111638346e-14;

fn scale_parts(k: &Expr) -> (Expr, Expr, Expr) {
    let n = round(times(k.clone(), 1. / 128.));
    let fraction = sub(times(k.clone(), 1. / 128.), n.clone());
    let s = Expr::raw(Node::Pow(Expr::int(2), fraction.clone()));
    let head = [0.6931471805599472, 0.24022650695769698, 0.055504108779132366, 0.009618103504180908, 0.00133514404296875];
    let remainder = [
        -1.8641886737243033e-15,
        1.4037287428291791e-12,
        -1.1431078622727766e-10,
        2.5603447568958854e-08,
        -1.7882283259056576e-6,
        1.540353039338161e-4,
        1.5252733804059841e-5,
        1.321548679014431e-6,
        1.01780860092397e-7,
        7.054911620801123e-9,
        4.4455382718708116e-10,
        2.5678435993488206e-11,
        1.3691488853904128e-12,
        6.778726354822545e-14,
        3.1324367070884287e-15,
        1.3570247948755148e-16,
        5.533046532458242e-18,
        2.130675335489118e-19,
    ];
    let a = add(Expr::one(), mul(fraction.clone(), horner(&fraction, &head)));
    let b = mul(fraction.clone(), horner(&fraction, &remainder));
    let tail = div(add(sub(a, s.clone()), b), s.clone());
    (n, s, tail)
}

fn increment(tail: Expr, r: Expr, coarse: Expr) -> Expr {
    let rr = Expr::raw(Node::Pow(r.clone(), Expr::int(2)));
    let low = mul(rr, add(Expr::float(0.49999999999996786), times(coarse.clone(), 0.16666666666665886)));
    let square = mul(coarse.clone(), coarse.clone());
    let high = mul(mul(square.clone(), square), add(Expr::float(0.0416666808410674), times(coarse, 0.008333335853059549)));
    add(add(add(tail, r), low), high)
}

fn scaled_sum(s: Expr, u: Expr, rough: Expr) -> Expr {
    let sh = grid(&s, 24);
    let uh = grid(&rough, 27);
    let leading = add(s.clone(), mul(sh.clone(), uh.clone()));
    let correction = add(mul(sub(s, sh.clone()), rough), mul(sh, sub(u, uh)));
    add(leading, correction)
}

fn split(x: &Expr) -> (Expr, Expr) {
    let t = times(x.clone(), 134_217_729.);
    let hi = sub(t.clone(), sub(t, x.clone()));
    let lo = sub(x.clone(), hi.clone());
    (hi, lo)
}

fn product((a, da): (Expr, Expr), (b, db): (Expr, Expr)) -> (Expr, Expr) {
    let (h, l) = split(&a);
    let (u, v) = split(&b);
    let p = mul(a.clone(), b.clone());
    let r = sub(mul(h.clone(), u.clone()), p.clone());
    let r = add(add(add(r, mul(h, v.clone())), mul(l.clone(), u)), mul(l, v));
    let r = if da.is_zero() { r } else { add(r, mul(da, b)) };
    (p, if db.is_zero() { r } else { add(r, mul(db, a)) })
}

// Compute a two-term dot product and divide either its rounded value,
// or the unrounded expansion. The orders need not agree if the final
// divisor carries its own (unknown) normalization.
pub(super) fn dot_ratio(x: Expr, y: Expr, z: Expr, a: [f64; 2], b: [f64; 2]) -> [Expr; 2] {
    let term = |v, c: [f64; 2]| product((Expr::float(c[0]), Expr::float(c[1])), (v, Expr::zero()));
    let (p, r) = term(x, a);
    let (q, s) = term(y, b);
    let head = add(p.clone(), q.clone());
    let right = sub(head.clone(), p.clone());
    let tail = add(sub(p, sub(head.clone(), right.clone())), sub(q, right));
    let error = add(tail, add(r, s));
    let first = div(add(head.clone(), error.clone()), z.clone());
    let high = div(head.clone(), z.clone());
    let (hi, lo) = product((high.clone(), Expr::zero()), (z.clone(), Expr::zero()));
    let last = add(high, div(add(sub(head, hi), sub(error, lo)), z));
    [first, last]
}

fn power_parts(x: &Expr, n: u32) -> (Expr, Expr) {
    if n == 1 {
        return (x.clone(), Expr::zero());
    }
    let half = power_parts(x, n / 2);
    let square = product(half.clone(), half);
    if n.is_multiple_of(2) { square } else { product(square, (x.clone(), Expr::zero())) }
}

pub(super) fn power(x: Expr, n: u32) -> Expr {
    let (hi, lo) = power_parts(&x, n);
    add(hi, lo)
}

pub(super) fn reduced_power(x: Expr, degree: u32) -> Expr {
    let mag = function(Fun::Abs, x.clone());
    let sign = function(Fun::Sign, if degree.is_multiple_of(2) { mag.clone() } else { x.clone() });
    let zero = sub(Expr::one(), function(Fun::Sign, mag.clone()));
    let t = times(function(Fun::Log, add(mag, zero.clone())), f64::from(degree));
    let k = round(times(t.clone(), 128. * std::f64::consts::LOG2_E));
    let (n, s, tail) = scale_parts(&k);
    let scale = Expr::raw(Node::Pow(Expr::int(2), times(k.clone(), 1. / 128.)));
    let (a, b) = power_parts(&x, degree);
    let hi = add(function(Fun::Abs, a), zero);
    let lo = mul(sign.clone(), b);
    let delta = sub(hi.clone(), scale.clone());
    let d = div(delta.clone(), scale.clone());
    let (head, rest) = product((d.clone(), Expr::zero()), (scale, Expr::zero()));
    let correction = div(add(sub(delta, head), sub(lo, rest)), hi);
    let coeff = [-0.5, 1. / 3., -0.25, 0.2, -1. / 6., 1. / 7., -0.125];
    let series = mul(mul(d.clone(), d.clone()), horner(&d, &coeff));
    let remainder = sub(add(series, correction), tail.clone());
    let h = times(k.clone(), LOG_STEP);
    let l = times(k, LOG_REST);
    let coarse = sub(sub(t.clone(), h.clone()), l.clone());
    let low = add(add(sub(h, t), d.clone()), add(l, remainder));
    let u = increment(tail, add(coarse.clone(), low), coarse);
    rescale(sign, n, scaled_sum(s, u, d))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::values;

    #[test]
    fn carry_low_parts_through_odd_powers() {
        for (x, n, bits) in [(-7.83246, 3, 0xc07e08054774c2e1), (2.11783, 5, 0x40454d60475b7470), (0.934217, 7, 0x3fe3dfbba09f900b)] {
            let law = power(axis(0), n);
            assert_eq!(law.eval_at(&[x]).to_bits(), bits);
            assert_eq!(values(&law, &Mat::from_vec(1, 1, vec![x]))[0].to_bits(), bits);
        }
    }

    #[test]
    fn reduced_powers_can_differ_from_single_rounding() {
        let cases = [(-5.239030644047609, 0xc0aed5c62602936f), (-0.5664391509431943, 0xbfaddb37c95ae66b), (4.379264589204763, 0x40992aaba3fa87a2), (0., 0)];
        let x = Mat::from_fn(cases.len(), 1, |i, _| cases[i].0);
        let law = reduced_power(axis(0), 5);
        for (i, p) in values(&law, &x).into_iter().enumerate() {
            assert_eq!(p.to_bits(), cases[i].1);
            assert_eq!(p, law.eval_at(x.row(i)));
        }
    }

    #[test]
    fn dyadic_head_handles_normalization_and_rounding_boundaries() {
        let cases = [
            (276.8895706704413, 0x58e61e72fd06573d),
            (244.42535721335955, 0x55f8c852ed2093f3),
            (-124.09008461824199, 0x34bf7803549572b2),
            (-182.32546550057899, 0x2f7f1fbdc7318489),
            (0., 1f64.to_bits()),
            (-100000., 0),
        ];
        let x = Mat::from_fn(cases.len(), 1, |i, _| cases[i].0);
        let f = exponential(axis(0));
        for (i, p) in values(&f, &x).into_iter().enumerate() {
            assert_eq!(p.to_bits(), cases[i].1);
            assert_eq!(p, f.eval_at(x.row(i)));
        }
    }
}
