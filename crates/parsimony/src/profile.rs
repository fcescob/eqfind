use crate::cost;
use crate::law::{Fun, Sum, Term};
use crate::moves::{Shape, affine};
use crate::search::OPEN;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Profile {
    pub input: usize,
    form: Form,
    scale: f64,
    shift: f64,
}

#[derive(Clone, Copy, Debug)]
enum Form {
    Shape(Shape),
    Bell,
}

impl Profile {
    pub fn apply(&self, x: f64) -> f64 {
        let u = self.scale * x + self.shift;
        match self.form {
            Form::Shape(shape) => shape.apply(u),
            Form::Bell => (-u * u).exp(),
        }
    }

    pub fn term(&self) -> Term {
        let arg = affine(self.scale, Term::Var(self.input), self.shift);
        match self.form {
            Form::Shape(shape) => shape.term(arg),
            Form::Bell => Term::Fun(Fun::Exp, Box::new(Term::Sum(Sum { terms: vec![(-1., Term::Prod(vec![(arg, 2.)]))], offset: 0. }))),
        }
    }

    pub fn cost(&self, d: usize) -> f64 {
        let place = cost::PLUS + OPEN;
        let scale = cost::TIMES + OPEN;
        cost::variable(d)
            + match self.form {
                Form::Bell => cost::function(Fun::Exp) + cost::power(2.) + place + scale,
                Form::Shape(s @ Shape::Fun(Fun::Exp)) => s.cost() + scale,
                Form::Shape(s @ (Shape::Fun(Fun::Log | Fun::Abs) | Shape::Power(_))) => s.cost() + place,
                Form::Shape(s) => s.cost() + place + scale,
            }
    }
}

pub(crate) fn profiles(input: usize, x: &[f64]) -> Vec<Profile> {
    let mut sorted = x.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.dedup();
    let (Some(&lo), Some(&hi)) = (sorted.first(), sorted.last()) else { return Vec::new() };
    let (middle, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
    if !(half.is_normal() && middle.is_finite()) {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut push = |form: Form, scale: f64, center: f64| {
        let scale = scale / half;
        out.push(Profile { input, form, scale, shift: -scale * (middle + center * half) });
    };
    for k in [0.5, 1., 2., 3.5, 6., 10.] {
        for sign in [1., -1.] {
            push(Form::Shape(Shape::Fun(Fun::Exp)), sign * k, 0.);
        }
    }
    for shape in [Shape::Fun(Fun::Log), Shape::Power(0.5), Shape::Power(-1.), Shape::Power(-2.)] {
        for gap in [0.004, 0.02, 0.08, 0.3, 1., 4.] {
            push(Form::Shape(shape), half, -1. - gap);
            push(Form::Shape(shape), -half, 1. + gap);
        }
    }
    for w in sorted.windows(2) {
        let center = (0.5 * (w[0] + w[1]) - middle) / half;
        push(Form::Shape(Shape::Power(-1.)), half, center);
        push(Form::Shape(Shape::Power(-2.)), half, center);
    }
    for i in -7..=7 {
        let center = f64::from(i) / 8.;
        push(Form::Shape(Shape::Fun(Fun::Abs)), half, center);
        push(Form::Shape(Shape::Power(2.)), half, center);
        for k in [1.5, 5., 16.] {
            push(Form::Shape(Shape::Fun(Fun::Tanh)), k, center);
            push(Form::Shape(Shape::Fun(Fun::Atan)), k, center);
            push(Form::Bell, k, center);
        }
    }
    let step = std::f64::consts::FRAC_PI_4;
    for k in 0..=x.len() {
        let rate = if k == 0 { 0.5 * step } else { step * k as f64 };
        for quarter in 0..4 {
            push(Form::Shape(Shape::Fun(Fun::Sin)), rate, -step * f64::from(quarter) / rate);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_profile_has_the_values_of_its_term() {
        let x: Vec<f64> = (0..40).map(|i| -1.3 + 0.21 * i as f64).collect();
        for p in profiles(0, &x) {
            let e = p.term().canonical().expr();
            for &v in &x {
                let (a, b) = (p.apply(v), e.eval_at(&[v]));
                assert!(!a.is_finite() || (a - b).abs() <= 1e-8 * a.abs().max(1.), "{e} at {v}: {a} {b}");
            }
        }
    }

    #[test]
    fn some_profile_comes_close_to_any_wave_pole_or_step() {
        let x: Vec<f64> = (0..96).map(|i| 4. + 0.1 * i as f64 + 0.03 * ((i * 7) % 5) as f64).collect();
        let all = profiles(0, &x);
        let laws: [&dyn Fn(f64) -> f64; 4] =
            [&|v| (5.13 * v + 0.4).sin(), &|v| (1.7 * (v - 9.21)).atan(), &|v| (v - 3.7).ln(), &|v| (-0.8 * (v - 7.3).powi(2)).exp()];
        for law in laws {
            let centered = |v: Vec<f64>| {
                let mean = v.iter().sum::<f64>() / v.len() as f64;
                v.into_iter().map(|x| x - mean).collect::<Vec<f64>>()
            };
            let y = centered(x.iter().map(|&v| law(v)).collect());
            let best = all
                .iter()
                .map(|p| centered(x.iter().map(|&v| p.apply(v)).collect()))
                .map(|f| (0..x.len()).map(|i| f[i] * y[i]).sum::<f64>().powi(2) / f.iter().map(|v| v * v).sum::<f64>())
                .filter(|v| v.is_finite())
                .fold(0., f64::max);
            assert!(best > 0.9 * y.iter().map(|v| v * v).sum::<f64>());
        }
    }
}
