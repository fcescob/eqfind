use eqfind_core::Expr;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    Sin,
    Exp,
    Tanh,
    Atan,
    Asinh,
    Lognorm,
    Norm,
    Inv,
    Log,
    Sqrt,
}

impl Kind {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Kind::Sin => "sin",
            Kind::Exp => "exp",
            Kind::Tanh => "tanh",
            Kind::Atan => "atan",
            Kind::Asinh => "asinh",
            Kind::Lognorm => "lognorm",
            Kind::Norm => "norm",
            Kind::Inv => "inv",
            Kind::Log => "log",
            Kind::Sqrt => "sqrt",
        }
    }

    pub(crate) fn bias(self) -> bool {
        matches!(self, Kind::Sin | Kind::Tanh | Kind::Atan | Kind::Asinh | Kind::Lognorm | Kind::Norm)
    }

    pub(crate) fn admits(self, t: &[f64]) -> bool {
        let extreme = |pick: fn(f64, f64) -> f64, map: fn(f64) -> f64| {
            let mut acc = map(t[0]);
            for &v in t {
                let v = map(v);
                if v.is_nan() {
                    return f64::NAN;
                }
                acc = pick(acc, v);
            }
            acc
        };
        if t.is_empty() {
            return true;
        }
        match self {
            Kind::Exp => !(extreme(f64::max, |v| v) > 32.),
            Kind::Inv => !(extreme(f64::min, |v| (1. + v).abs()) <= 1e-10),
            Kind::Log | Kind::Sqrt => !(extreme(f64::min, |v| v) <= -1. + 1e-11),
            _ => true,
        }
    }

    #[inline]
    pub(crate) fn value(self, t: f64) -> f64 {
        match self {
            Kind::Sin => t.sin(),
            Kind::Exp => t.exp(),
            Kind::Tanh => t.tanh(),
            Kind::Atan => t.atan(),
            Kind::Asinh => t.asinh(),
            Kind::Lognorm => (t * t).ln_1p(),
            Kind::Norm => 1f64.hypot(t),
            Kind::Inv => 1. / (1. + t),
            Kind::Log => t.ln_1p(),
            Kind::Sqrt => (1. + t).sqrt(),
        }
    }

    #[inline]
    pub(crate) fn slope(self, t: f64, f: f64) -> f64 {
        match self {
            Kind::Sin => t.cos(),
            Kind::Exp => f,
            Kind::Tanh => 1. - f * f,
            Kind::Atan => 1. / (1. + t * t),
            Kind::Asinh => 1. / 1f64.hypot(t),
            Kind::Lognorm => 2. * t / (1. + t * t),
            Kind::Norm => t / f,
            Kind::Inv => -f * f,
            Kind::Log => 1. / (1. + t),
            Kind::Sqrt => 0.5 / f,
        }
    }

    pub(crate) fn render(self, t: &Expr) -> Expr {
        match self {
            Kind::Inv => (1 + t).recip(),
            Kind::Lognorm => (1 + t * t).log(),
            Kind::Norm => (1 + t * t).sqrt(),
            Kind::Sqrt => (1 + t).sqrt(),
            Kind::Log => (1 + t).log(),
            Kind::Sin => t.sin(),
            Kind::Exp => t.exp(),
            Kind::Tanh => t.tanh(),
            Kind::Atan => t.atan(),
            Kind::Asinh => t.asinh(),
        }
    }
}

pub(crate) fn image(kind: Kind, t: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    if !kind.admits(t) {
        return None;
    }
    let f: Vec<f64> = t.iter().map(|&v| kind.value(v)).collect();
    let df = t.iter().zip(&f).map(|(&v, &f)| kind.slope(v, f)).collect();
    Some((f, df))
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Letter {
    pub kind: Kind,
    pub degree: usize,
    pub center: Vec<f64>,
    pub initial: Vec<f64>,
}
