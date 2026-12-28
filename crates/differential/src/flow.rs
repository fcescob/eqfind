use eqfind_core::linalg::{dot, mean};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Flow {
    E,
    L,
    M,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Word {
    pub first: Option<Flow>,
    pub last: Flow,
}

impl Word {
    pub const fn single(last: Flow) -> Word {
        Word { first: None, last }
    }

    pub const fn pair(first: Flow, last: Flow) -> Word {
        Word { first: Some(first), last }
    }
}

pub(crate) fn exponential(t: f64) -> impl Fn(f64) -> f64 {
    let whole = (2. * t).exp_m1();
    move |z| 2. * (t * (z + 1.)).exp_m1() / whole - 1.
}

pub(crate) fn logarithm(t: f64) -> impl Fn(f64) -> f64 {
    let small = t.abs() < 1.;
    let (slope, shift, decay) = (t.tanh(), t.cosh().ln() / t, (-2. * t).exp());
    move |z| {
        if small { (slope * z).ln_1p() / t + shift } else { 1. + (((1. + z) + (1. - z) * decay) * 0.5).ln() / t }
    }
}

pub(crate) fn mobius(t: f64) -> impl Fn(f64) -> f64 {
    let decay = (-2. * t).exp();
    move |z| {
        let a = 1. + z;
        let b = (1. - z) * decay;
        (a - b) / (a + b)
    }
}

pub(crate) struct Jet {
    pub f: Vec<f64>,
    pub tangent: Vec<Vec<f64>>,
    pub offset: f64,
    pub scale: f64,
}

pub(crate) fn flow(z: &[f64], word: Word, ts: &[f64]) -> Vec<f64> {
    primitive(z, word, ts, false).f
}

pub(crate) fn flow_jet(z: &[f64], word: Word, ts: &[f64]) -> Jet {
    primitive(z, word, ts, true)
}

fn primitive(z: &[f64], word: Word, ts: &[f64], tangent: bool) -> Jet {
    let n = z.len();
    let mut du = Vec::new();
    let inner = word.first.map(|first| {
        let t = ts[0];
        let mut u: Vec<f64> = match first {
            Flow::M => z.iter().copied().map(mobius(t)).collect(),
            Flow::L => z.iter().copied().map(logarithm(t)).collect(),
            Flow::E => z.iter().copied().map(exponential(t)).collect(),
        };
        if tangent {
            du = match first {
                Flow::M => u.iter().map(|&u| 1. - u * u).collect(),
                Flow::L => {
                    let chart = mobius(t);
                    z.iter().zip(&u).map(|(&z, &u)| (chart(z) - u) / t).collect()
                }
                Flow::E => {
                    let slope = t.tanh();
                    z.iter().zip(&u).map(|(&z, &u)| u * z - 1. + (z - u) / slope).collect()
                }
            };
        }
        u.iter_mut().for_each(|u| *u = u.clamp(-1., 1.));
        u
    });
    let u = inner.as_deref().unwrap_or(z);
    let t = ts[ts.len() - 1];
    let mut dt = Vec::new();
    let mut dz = Vec::new();
    let mut v: Vec<f64> = match word.last {
        Flow::E => {
            let half = 0.5 * t;
            let v: Vec<f64> = u.iter().map(|&u| (half * u).tanh()).collect();
            if tangent {
                dt = v.iter().zip(u).map(|(&v, &u)| 0.5 * (1. - v * v) * u).collect();
                dz = v.iter().map(|&v| 0.5 * (1. - v * v) * t).collect();
            }
            v
        }
        _ => {
            let chart = logarithm(t);
            let v: Vec<f64> = u.iter().map(|&u| chart(u)).collect();
            if tangent {
                let pole = mobius(t);
                let slope = 1. / t.tanh();
                dt = v.iter().zip(u).map(|(&v, &u)| (pole(u) - v) / t).collect();
                dz = u.iter().map(|&u| 1. / (t * (slope + u))).collect();
            }
            v
        }
    };
    let offset = mean(&v);
    v.iter_mut().for_each(|v| *v -= offset);
    let scale = (dot(&v, &v) / n as f64).sqrt();
    v.iter_mut().for_each(|v| *v /= scale);
    if !tangent {
        return Jet { f: v, tangent: Vec::new(), offset, scale };
    }
    let mut columns = Vec::with_capacity(2);
    if word.first.is_some() {
        columns.push(du.iter().zip(&dz).map(|(a, b)| a * b).collect::<Vec<f64>>());
    }
    columns.push(dt);
    for column in &mut columns {
        let center = mean(column);
        column.iter_mut().for_each(|c| *c -= center);
        let along = dot(&v, column) / n as f64;
        for (c, &v) in column.iter_mut().zip(&v) {
            *c = (*c - v * along) / scale;
        }
    }
    Jet { f: v, tangent: columns, offset, scale }
}

pub(crate) fn forward(p: &[f64], q: &[f64], word: Word, ts: &[f64], mid: f64, half: f64) -> Vec<f64> {
    let t = ts[ts.len() - 1];
    let mut h: Vec<f64> = p.iter().zip(q).map(|(p, q)| p / q).collect();
    match word.last {
        Flow::E => h.iter_mut().for_each(|h| *h = (2. / t) * h.atanh()),
        _ => {
            let chart = exponential(t);
            h.iter_mut().for_each(|h| *h = chart(*h));
        }
    }
    if let Some(first) = word.first {
        let t = ts[0];
        match first {
            Flow::M => {
                let chart = mobius(-t);
                h.iter_mut().for_each(|h| *h = chart(*h));
            }
            Flow::L => {
                let chart = exponential(t);
                h.iter_mut().for_each(|h| *h = chart(*h));
            }
            Flow::E => {
                let chart = logarithm(t);
                h.iter_mut().for_each(|h| *h = chart(*h));
            }
        }
    }
    h.iter().map(|h| mid + half * h).collect()
}
