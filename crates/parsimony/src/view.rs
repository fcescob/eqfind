use std::f64::consts::FRAC_PI_2;

use crate::cost;
use crate::fit::Data;
use crate::law::{Fun, Sum, Term, power};

pub(crate) struct View {
    pub target: Vec<f64>,
    pub weight: Vec<f64>,
    steps: Vec<Step>,
    sign: f64,
    carrier: Option<Carrier>,
}

#[derive(Clone, Debug)]
pub(crate) struct Carrier {
    pub powers: Vec<(usize, f64)>,
    pub values: Vec<f64>,
}

impl Carrier {
    pub fn new(powers: Vec<(usize, f64)>, cols: &[Vec<f64>]) -> Option<Carrier> {
        let values: Vec<f64> = (0..cols[0].len()).map(|i| powers.iter().map(|&(j, p)| power(cols[j][i], p)).product()).collect();
        values.iter().all(|v| v.is_normal()).then_some(Carrier { powers, values })
    }

    pub fn cost(&self, d: usize) -> f64 {
        self.powers.iter().map(|&(_, p)| cost::variable(d) + cost::power(p) + cost::TIMES).sum()
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Step {
    Power(f64),
    Fun(Fun),
}

impl Step {
    fn invert(self, y: f64) -> (f64, f64) {
        match self {
            Step::Power(p) => {
                let l = power(y, 1. / p);
                (l, p * y / l)
            }
            Step::Fun(Fun::Exp) => (y.ln(), y),
            Step::Fun(Fun::Log) => (y.exp(), (-y).exp()),
            Step::Fun(Fun::Sin) => (y.asin(), (1. - y * y).sqrt()),
            Step::Fun(Fun::Cos) => (y.acos(), (1. - y * y).sqrt()),
            Step::Fun(Fun::Tan) => (y.atan(), 1. + y * y),
            Step::Fun(Fun::Asin | Fun::Atan) if y.abs() >= FRAC_PI_2 => (f64::NAN, 0.),
            Step::Fun(Fun::Asin) => (y.sin(), 1. / y.cos()),
            Step::Fun(Fun::Atan) => (y.tan(), y.cos().powi(2)),
            Step::Fun(Fun::Tanh) => (y.atanh(), 1. - y * y),
            Step::Fun(Fun::Abs) => (y, 1.),
        }
    }
}

const CHAINS: [&[Step]; 18] = [
    &[],
    &[Step::Fun(Fun::Exp)],
    &[Step::Power(2.)],
    &[Step::Power(-1.)],
    &[Step::Power(0.5)],
    &[Step::Fun(Fun::Log)],
    &[Step::Fun(Fun::Cos)],
    &[Step::Fun(Fun::Sin)],
    &[Step::Power(-2.)],
    &[Step::Power(-0.5)],
    &[Step::Fun(Fun::Exp), Step::Power(0.5)],
    &[Step::Fun(Fun::Cos), Step::Power(0.5)],
    &[Step::Fun(Fun::Sin), Step::Power(0.5)],
    &[Step::Fun(Fun::Exp), Step::Power(2.)],
    &[Step::Power(2.), Step::Fun(Fun::Log)],
    &[Step::Power(3.)],
    &[Step::Fun(Fun::Tanh)],
    &[Step::Fun(Fun::Asin)],
];

const DIVIDED: [&[Step]; 6] = [&[], &[Step::Power(-1.)], &[Step::Power(0.5)], &[Step::Power(-0.5)], &[Step::Fun(Fun::Exp)], &[Step::Power(2.)]];

impl View {
    fn new(data: &Data, sign: f64, steps: &[Step], carrier: Option<&Carrier>) -> Option<View> {
        let n = data.rows();
        let mut target = Vec::with_capacity(n);
        let mut weight = Vec::with_capacity(n);
        for (i, (&v, &w)) in data.y.iter().zip(&data.weight).enumerate() {
            let by = carrier.map_or(1., |c| c.values[i]);
            let (mut value, mut slope) = (sign * v / by, w * by.abs());
            for step in steps {
                let (next, by) = step.invert(value);
                value = next;
                slope *= by.abs();
            }
            let sound = value.is_finite() && slope.is_finite();
            target.push(if sound { value } else { 0. });
            weight.push(if sound { slope } else { 0. });
        }
        let lost = weight.iter().filter(|w| **w == 0.).count();
        let (square, fourth) = weight.iter().fold((0., 0.), |(a, b), w| (a + w * w, b + w.powi(4)));
        const LEAST: f64 = 8.;
        (lost * 8 <= n && square * square > LEAST * fourth).then(|| View { target, weight, steps: steps.to_vec(), sign, carrier: carrier.cloned() })
    }

    pub fn all(data: &Data) -> Vec<View> {
        let positive = data.y.iter().filter(|v| **v > 0.).count() * 2 >= data.rows();
        let sign = if positive { 1. } else { -1. };
        CHAINS.iter().filter_map(|steps| View::new(data, if steps.is_empty() { 1. } else { sign }, steps, None)).collect()
    }

    pub fn divided(data: &Data, carrier: &Carrier) -> Vec<View> {
        let positive = data.y.iter().zip(&carrier.values).filter(|(v, c)| **v * **c > 0.).count() * 2 >= data.rows();
        let sign = if positive { 1. } else { -1. };
        DIVIDED.iter().filter_map(|steps| View::new(data, if steps.is_empty() { 1. } else { sign }, steps, Some(carrier))).collect()
    }

    pub fn cost(&self, d: usize) -> f64 {
        self.carrier.as_ref().map_or(0., |c| c.cost(d))
    }

    pub fn bare(&self) -> bool {
        self.carrier.is_none()
    }

    pub fn plain(&self) -> bool {
        self.steps.is_empty()
    }

    pub fn law(&self, inner: Sum) -> Sum {
        let mut term = inner;
        for step in self.steps.iter().rev() {
            let arg = Term::Sum(term);
            term = match *step {
                Step::Power(p) => Term::Prod(vec![(arg, p)]),
                Step::Fun(f) => Term::Fun(f, Box::new(arg)),
            }
            .into();
        }
        if let Some(carrier) = &self.carrier {
            let powers = carrier.powers.iter().map(|&(j, p)| (Term::Var(j), p));
            term = Term::Prod(powers.chain([(Term::Sum(term), 1.)]).collect()).into();
        }
        if self.sign < 0. { Sum { terms: vec![(-1., Term::Sum(term))], offset: 0. } } else { term }
    }
}
