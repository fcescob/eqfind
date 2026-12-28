use eqfind_core::Rat;
use eqfind_core::linalg::norm;

use super::FixedDesign;
use super::fractions::{nearest, neighbors};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FiellerSet {
    Empty,
    All,
    Below(f64),
    Above(f64),
    Interval { lower: f64, upper: f64 },
    Outside { lower: f64, upper: f64 },
}

impl FiellerSet {
    pub fn contains(self, x: f64) -> bool {
        x.is_finite()
            && match self {
                Self::Empty => false,
                Self::All => true,
                Self::Below(a) => x <= a,
                Self::Above(a) => x >= a,
                Self::Interval { lower, upper } => lower <= x && x <= upper,
                Self::Outside { lower, upper } => x <= lower || x >= upper,
            }
    }

    pub fn unique_rational(self, max_denominator: usize) -> Option<Rat> {
        let Self::Interval { lower, upper } = self else { return None };
        let candidate = nearest(lower.midpoint(upper), max_denominator)?;
        let [left, right] = neighbors(candidate, max_denominator)?;
        (self.contains(candidate.to_f64()) && left.to_f64() < lower && right.to_f64() > upper).then_some(candidate)
    }
}

impl FixedDesign {
    pub fn fieller(&self, i: usize, j: usize, scale: f64, critical_t: f64) -> Option<FiellerSet> {
        if i == j
            || i >= self.beta.len()
            || j >= self.beta.len()
            || self.residual_df == 0
            || !scale.is_finite()
            || scale == 0.
            || !critical_t.is_finite()
            || critical_t <= 0.
        {
            return None;
        }
        let (a, b) = (self.basis.row(i), self.basis.row(j));
        let (na, nb) = (norm(a), norm(b));
        let corr = a.iter().zip(b).map(|(x, y)| (x / na) * (y / nb)).sum::<f64>() * scale.signum();
        if !corr.is_finite() || corr.abs() >= 1. {
            return None;
        }
        let z = (critical_t * self.sse.sqrt() / (self.residual_df as f64).sqrt()).max(self.roundoff);
        let (u, v, su, sv) = (self.beta[i], scale * self.beta[j], z * na, z * nb * scale.abs());
        let size = u.abs().max(v.abs()).max(su).max(sv);
        if !size.is_finite() {
            return None;
        }
        if size == 0. {
            return Some(FiellerSet::All);
        }
        let (u, v, su, sv) = (u / size, v / size, su / size, sv / size);
        let a = (v.abs() - sv) * (v.abs() + sv);
        let h = (-u).mul_add(v, corr * su * sv);
        let c = (u.abs() - su) * (u.abs() + su);
        if a == 0. {
            return Some(if h > 0. {
                FiellerSet::Below(-c / (2. * h))
            } else if h < 0. {
                FiellerSet::Above(-c / (2. * h))
            } else if c <= 0. {
                FiellerSet::All
            } else {
                FiellerSet::Empty
            });
        }
        let disc = (u * sv - corr * v * su).powi(2) + (1. - corr * corr) * su * su * a;
        if a < 0. && disc <= 0. {
            return Some(FiellerSet::All);
        }
        let q = -h - disc.sqrt().copysign(h);
        let (x, y) = if disc == 0. { (-h / a, -h / a) } else { (q / a, c / q) };
        let (lower, upper) = (x.min(y), x.max(y));
        if !lower.is_finite() || !upper.is_finite() {
            return None;
        }
        Some(if a > 0. { FiellerSet::Interval { lower, upper } } else { FiellerSet::Outside { lower, upper } })
    }
}
