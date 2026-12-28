use super::*;
use eqfind_core::linalg::{mean, ptp};

impl Panel<'_> {
    pub(super) fn damped(&self) -> Option<Expr> {
        let axes = &self.degree(1)[1..];
        let n = self.y.len();
        if self.y.contains(&0.) || axes.len() > 6 || n < 48 {
            return None;
        }
        let mut logs: Vec<_> = self.y.iter().map(|t| t.abs().ln()).collect();
        if ptp(&logs) < 16. {
            return None;
        }
        let center = mean(&logs);
        for v in &mut logs {
            *v -= center;
        }
        let ss = dot(&logs, &logs);
        for x in axes {
            let center = mean(&x.v);
            let energy = x.v.iter().map(|v| (v - center).powi(2)).sum::<f64>();
            let slope = dot(&x.v, &logs) / energy;
            if !(slope * slope * energy > 0.95 * ss && slope.abs() * max_abs(&x.v) < 650.) {
                continue;
            }
            let Some(rate) = limit_denominator(slope, 12) else { continue };
            if rate.is_zero() {
                continue;
            }
            let gain = (Expr::num(Num::Rat(rate)) * &x.e).exp();
            let y: Vec<_> = self.y.iter().zip(&x.v).map(|(y, x)| y / (rate.to_f64() * x).exp()).collect();
            if !all_finite(&y) || !(1e-60..=1e60).contains(&max_abs(&y)) {
                continue;
            }
            for axis in axes {
                let a = Term { e: axis.e.sin(), v: axis.v.iter().map(|z| z.sin()).collect() };
                let b = Term { e: axis.e.cos(), v: axis.v.iter().map(|z| z.cos()).collect() };
                let captured = |h: &Term| dot(&h.v, &y).powi(2) / dot(&h.v, &h.v);
                if !(captured(&a) + captured(&b) > 0.5 * dot(&y, &y)) {
                    continue;
                }
                for z in axes {
                    if z.v.contains(&0.) {
                        continue;
                    }
                    let log = Term { e: z.e.abs().log(), v: z.v.iter().map(|x| x.abs().ln()).collect() };
                    let mut basis = vec![log.product(z), log];
                    for d in axes {
                        if d.v.contains(&0.) {
                            continue;
                        }
                        let reciprocal = Term { e: d.e.recip(), v: d.v.iter().map(|v| 1. / v).collect() };
                        basis.extend(axes.iter().filter(|t| t.e != d.e).map(|t| t.product(&reciprocal)));
                        basis.push(reciprocal);
                    }
                    let one = &self.poly[0];
                    let terms: Vec<_> = self.degree(1).iter().chain(&basis).flat_map(|u| [a.product(u), b.product(u)]).collect();
                    if let Some(law) = self.ratio(&[one, z], &terms.iter().collect::<Vec<_>>(), &y, |e| &gain * e) {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}
