//! Infer one reversible operation without a model of its other operand.
//! The node order matters here: adjacent products need not round alike.
use super::*;
const SAMPLE: usize = 24;
fn sample(x: &Mat, b: &Dictionary<SAMPLE>, id: usize, i: usize) -> f64 {
    let Node(op, p, q) = b.nodes[id];
    match op {
        One => 1.,
        Var => x[(i, p)],
        _ => op.evaluate(sample(x, b, p, i), sample(x, b, q, i)),
    }
}

// Only use a measured operation to propose another regression problem.
// A compatible predecessor by itself conveys no information if its image
// covers every output bin. For a stretch s measured in units of output
// cells, the probability of hitting a bin is about min(1,1/s). Score
// successful round trips conservatively and penalize contradictions.
#[inline]
fn mantissa(t: f64) -> f64 {
    f64::from_bits(t.to_bits() & ((1u64 << 52) - 1) | 1f64.to_bits())
}
#[inline]
fn binade(t: f64) -> f64 {
    f64::from_bits(t.to_bits() & 0x7ff0000000000000)
}

struct Evidence {
    floor: f64,
}
impl Evidence {
    fn new(y: &[f64]) -> Self {
        // Quantized data can have far fewer significant bits than a double.
        // The finest observed binary spacing bounds the available evidence.
        let q = y
            .iter()
            .filter(|v| v.is_normal())
            .map(|v| {
                let b = v.abs().to_bits();
                (b >> 52) as u32 + b.trailing_zeros().min(52)
            })
            .min()
            .unwrap_or(0)
            .min(2046);
        Self { floor: f64::from_bits((q as u64) << 52) }
    }
    #[inline]
    fn bits(&self, stretch: f64, y: f64) -> f64 {
        let s = stretch * (binade(y) / self.floor).min(1.);
        // s - 1 is a lower bound for log2(s) on [1,2]. Bound the
        // influence of individual poles on the total likelihood ratio.
        if s >= 2. { s.min(32.).log2() } else { (s - 1.).max(0.) }
    }
    fn binary(&self, op: Side, v: f64, y: f64) -> f64 {
        let z = op.lift(y, v);
        if !z.is_normal() || !y.is_normal() {
            return if z.is_finite() { 0. } else { -12. };
        }
        if op.emit(v, z) != y && !(matches!(op, Side::Under) && (op.emit(v, z.next_down()) == y || op.emit(v, z.next_up()) == y)) {
            return -6.;
        }
        let scale = if matches!(op, Side::Add) { binade(z) / binade(y) } else { mantissa(y) / mantissa(z) };
        self.bits(scale, y)
    }
    fn unary(&self, op: &Reading, y: f64) -> f64 {
        let z = op.lift(y, 0);
        if !z.is_normal() || !y.is_normal() {
            return if z.is_finite() { 0. } else { -12. };
        }
        if op.emit(z, 0) != y && op.emit(z.next_down(), 0) != y && op.emit(z.next_up(), 0) != y {
            return -6.;
        }
        let m = mantissa(y) / mantissa(z);
        let stretch = match op {
            Reading::Power(k) => m * (*k as f64),
            Reading::Scalar(Side::Under, _) => m,
            Reading::Link(Fun::Exp) => mantissa(y) * binade(z),
            Reading::Link(Fun::Log) => 1. / (mantissa(z) * binade(y)),
            Reading::Link(Fun::Tan) => (1. + y * y) * binade(z) / binade(y),
            Reading::Link(Fun::Atan) => binade(z) / binade(y) / (1. + z * z),
            Reading::Link(Fun::Tanh) => (1. - y * y) * binade(z) / binade(y),
            Reading::Link(Fun::Sinh) => y.hypot(1.) * binade(z) / binade(y),
            Reading::Link(Fun::Asinh) => binade(z) / binade(y) / z.hypot(1.),
            _ => unreachable!(),
        };
        self.bits(stretch, y)
    }
}

impl Exposure {
    pub(crate) fn search(x: &Mat, y: &[f64]) -> Option<Self> {
        if y.len() < 96 || x.cols() > 8 {
            return None;
        }
        let mut best = 18.;
        let mut chosen = None;
        let evidence = Evidence::new(y);
        for op in [
            Reading::Power(2),
            Reading::Power(3),
            Scalar(Side::Under, 1.),
            Link(Fun::Exp),
            Link(Fun::Log),
            Link(Fun::Tan),
            Link(Fun::Atan),
            Link(Fun::Tanh),
            Link(Fun::Sinh),
            Link(Fun::Asinh),
        ] {
            let mut total = 0.;
            for &z in y {
                total += evidence.unary(&op, z);
                if total < -60. {
                    break;
                }
            }
            if total > best {
                best = total;
                chosen = Some(op)
            }
        }
        let ids = from_fn::<_, SAMPLE, _>(|i| i * y.len() / SAMPLE);
        let probe = ids.map(|j| y[j]);
        let mut words = super::super::Words::<SAMPLE>::new(&x.select_rows(&ids));
        let mut start = 0;
        for depth in 0..=2 {
            if depth > 0 {
                words.grow()
            }
            let b = &words.book;
            for id in start..b.len() {
                'side: for (op, sign) in [(Side::Load, 1.), (Side::Over, 1.), (Side::Under, 1.), (Side::Add, 1.), (Side::Add, -1.)] {
                    let mut errors = 0;
                    let mut score = 0.;
                    for (&v, &t) in b.v[id].iter().zip(&probe) {
                        let bits = evidence.binary(op, sign * v, t);
                        score += bits;
                        if bits < 0. {
                            errors += 1;
                            if errors >= 2 {
                                continue 'side;
                            }
                        }
                    }
                    if score < 0.6 {
                        continue;
                    }
                    score = 0.;
                    errors = 0;
                    for (i, &t) in y.iter().enumerate() {
                        let v = sign * sample(x, b, id, i);
                        let bits = evidence.binary(op, v, t);
                        score += bits;
                        if bits < 0. {
                            errors += 1;
                            if errors > 5 && score < 0. {
                                continue 'side;
                            }
                        }
                    }
                    if score <= best {
                        continue;
                    }
                    let expr = b.expr(id);
                    let cost = 2. * expr.count_ops() as f64;
                    if score - cost > best {
                        best = score - cost;
                        let operand = if sign < 0. { -expr } else { expr };
                        let trace = (0..x.rows()).map(|i| sign * sample(x, b, id, i)).collect();
                        chosen = Some(Operand(op, operand, trace));
                    }
                }
            }
            if chosen.is_some() {
                break;
            }
            start = b.len();
        }
        let e = Self::new(y, vec![chosen?]);
        e.signal.iter().all(|z| z.is_finite()).then_some(e)
    }
}

// All scalar compositions share the complement of the same low-order
// polynomial and rational span. A candidate surviving its annihilators
// must still produce a sparse solution on the original measurements.
pub(super) struct Quotient<'a> {
    x: &'a Mat,
    y: &'a [f64],
    p: &'a Exposure,
    b: Dictionary<128>,
    cols: usize,
    tests: [[f64; 128]; 3],
}
impl<'a> Quotient<'a> {
    pub(super) fn new(x: &'a Mat, y: &'a [f64], p: &'a Exposure) -> Self {
        let mut b = Dictionary::new(x);
        let d = x.cols();
        for i in 1..=d {
            for j in 1..=d {
                if i >= j {
                    b.product(i, j);
                }
                if i != j {
                    b.append(Div, i, j);
                }
            }
        }
        let cols = b.len();
        let m = Mat::from_fn(cols, 128, |i, j| b.v[i][j]);
        let qr = QrFactor::pivoted_rows(&m);
        let tests = from_fn(|i| {
            let mut v = [0.; 128];
            v[cols + i] = 1.;
            qr.apply_q(&mut v);
            v
        });
        Self { x, y, p, b, cols, tests }
    }
    fn test(&self, g: usize) -> Option<Expr> {
        let w = &self.b.v[g];
        let z = from_fn::<_, 128, _>(|i| self.p.signal[i] / w[i]);
        let scale = norm(&z);
        if !scale.is_normal() || self.tests.iter().any(|q| dot(&z, q).abs() > 1e-10 * scale) {
            return None;
        }
        let a = Mat::from_fn(128, self.cols, |i, j| self.b.v[j][i]);
        let fit = sparse(&a, &z)?;
        let h = Expr::sum(fit.into_iter().map(|(i, w)| coeff(w) * self.b.expr(i)));
        self.p.check(self.x, self.y, h * self.b.expr(g))
    }
    fn visit(&mut self, axis: usize, depth: usize) -> Option<Expr> {
        let prev = self.b.op(axis);
        for op in [Sin, Cos, Exp, Tan, Log, Root, Inv, Square, Cube] {
            if matches!((prev, op), (Exp, Log) | (Log, Exp) | (Square, Root) | (Root, Square) | (Inv, Inv)) {
                continue;
            }
            let Some(j) = self.b.unary(axis, op) else { continue };
            if let Some(e) = self.test(j).or_else(|| if depth > 1 { self.visit(j, depth - 1) } else { None }) {
                return Some(e);
            }
            self.b.v.truncate(j);
            self.b.nodes.truncate(j);
        }
        None
    }
    pub(super) fn solve(&mut self) -> Option<Expr> {
        if let Some(e) = self.test(0) {
            return Some(e);
        }
        for axis in 1..=self.x.cols() {
            if let Some(e) = self.visit(axis, 3) {
                return Some(e);
            }
        }
        None
    }
}
