//! Proposals fit the calibration rows. Every remaining row can veto the
//! result. A very accurate approximation to a short arc may still be a
//! poor extrapolator, so only roundoff-level agreement skips the full
//! analytic pass. Keep weaker proposals as challengers, not stopping rules.
use super::{Method, Pilot, Search};
use crate::sketches::conservation::Exposure;
use eqfind_core::{Columns, Expr, Formula, check::fvu};

impl Pilot<'_> {
    fn precise(&self, law: &Formula) -> bool {
        let Some(p) = eqfind_core::check::predict(&law.expression, &Columns::new(self.x)) else { return false };
        let floor = eqfind_core::linalg::median(&self.target.iter().map(|t| t.abs()).collect::<Vec<_>>()) * 0.01;
        p.iter().zip(self.y).all(|(&v, &y)| (v - y).abs() <= 64. * f64::EPSILON * (floor + y.abs()))
    }

    fn project(&self, exposed: &mut Option<Exposure>) -> Option<Formula> {
        // Rounding order matters for lifted arguments in remote periods.
        self.ordered_wave("pilot:winding", crate::winding_rank::propose)
            .or_else(|| self.infer_wave("pilot:contraction", crate::contraction::propose))
            .or_else(|| self.infer_wave("pilot:shift-pencil", crate::scalar_chain::pencil::propose))
            .or_else(|| self.infer_wave("pilot:diagonal-sections", crate::phase_geometry::diagonal_sections::propose))
            .or_else(|| self.infer_wave("pilot:residues", crate::phase_geometry::residues::propose))
            .or_else(|| self.infer_wave("pilot:sheet-witnesses", crate::sketches::witnesses::propose))
            .or_else(|| {
                self.infer_wave("pilot:conservation", |x, y| {
                    *exposed = Exposure::search(x, y);
                    crate::sketches::conservation::propose(x, y, exposed.as_mut())
                })
            })
    }

    fn direct(&self) -> Option<Formula> {
        let methods: &[Method] = &[
            ("pilot:harmonics", crate::sketches::harmonics::propose),
            ("pilot:phase-volume", crate::phase_volume::propose),
            ("pilot:hinges", crate::sketches::hinges::propose),
            ("pilot:projected-pair", crate::sketches::rays::propose),
            ("pilot:curves", crate::sketches::curves::propose),
            ("pilot:forest", crate::forest_rank::propose),
            ("pilot:torus", crate::sketches::torus::propose),
            ("pilot:projected-waves", crate::sketches::plane_wave::propose),
            ("pilot:modulation-rank", crate::modulation_rank::propose),
            ("pilot:curvature", crate::sketches::curvature::propose),
            ("pilot:aperture", crate::sketches::curvature::aperture),
            ("pilot:tracking", crate::sketches::tracker::propose),
            ("pilot:envelope-field", crate::sketches::field::propose),
        ];
        methods.iter().find_map(|&(name, fit)| self.infer_wave(name, fit))
    }

    pub(super) fn remaining(&self, full: bool, reserve: &mut Option<Formula>) -> Option<Formula> {
        let mut lifted = None;
        let mut candidate = None;
        let exact = eqfind_core::check::setting_aside(Some(Default::default()), || {
            let mut exposed = None;
            // Try a measured inverse before more expensive field searches.
            // A restricted pilot never opens a second inverse search.
            if let Some(law) = self.project(&mut exposed) {
                candidate = Some(law);
            } else {
                if full && let Some(law) = exposed.and_then(|hint| self.uncover(hint)) {
                    if self.precise(&law) {
                        return Some(law);
                    }
                    lifted = Some(law);
                }
                candidate = self.direct();
            }
            if candidate.as_ref().is_some_and(|law| self.precise(law)) { candidate.take() } else { None }
        });
        if let Some(law) = exact.or_else(|| self.analytical(full)) {
            return Some(law);
        }
        if !full {
            return candidate;
        }
        let candidate = candidate.or_else(|| {
            eqfind_core::check::setting_aside(Some(Default::default()), || {
                self.numerical_chart("numeric:branches", crate::winding_rank::branches::propose)
                    .or(lifted)
                    .or_else(|| self.numerical_chart("numeric:periodic", crate::sketches::loewner::phase::periodic))
                    .or_else(|| self.numerical_chart("numeric:angular-rank", crate::sketches::phase_rank::arcs::propose))
            })
        })?;
        let pred = eqfind_core::check::predict(&candidate.expression, &Columns::new(self.x))?;
        if fvu(&pred, self.y)? <= 1e-20 {
            return Some(candidate);
        }
        *reserve = Some(candidate);
        None
    }

    fn approximation(&self, method: &str, e: Expr) -> Option<Formula> {
        let v = eqfind_core::check::predict(&e, &Columns::new(self.x))?;
        let floor = eqfind_core::linalg::median(&self.target.iter().map(|t| t.abs()).collect::<Vec<_>>()) * 0.01;
        if fvu(&v, self.y)? < 1e-14 && v.iter().zip(self.y).all(|(p, y)| (*y == 0. || p.signum() == y.signum()) && (p - y).abs() <= 1e-6 * (y.abs() + floor)) {
            Some(self.numerical(method, e))
        } else {
            None
        }
    }

    // A round trip identifies a possible operand, not an equation.
    // Search on its complement, then put the operation back before
    // testing any candidate against observations in the original units.
    fn uncover(&self, hint: Exposure) -> Option<Formula> {
        let (x, y) = self.wave_panel()?;
        let v = &hint.signal;
        if !crate::ordinary_unit(v) || eqfind_core::linalg::ptp(v) == 0. {
            return None;
        }
        let admit = |z| {
            let expr = hint.apply(z);
            self.structural("pilot:preimage", expr.clone()).or_else(|| self.approximation("numeric:preimage", expr))
        };
        // A restricted pilot can use the analytical methods
        // on the hidden operand, but never calls this search again.
        if let Some(model) = super::attempt(x, v, false)
            && let Some(law) = admit(model.expression)
        {
            return Some(law);
        }
        if let Some(law) = hint.wave(x, y).and_then(&admit) {
            return Some(law);
        }
        let seeds = eqfind_reactor::sprint(x, v, &[], 1639).ok()?;
        if let Some(law) = seeds.iter().cloned().find_map(&admit) {
            return Some(law);
        }
        let cols = Columns::new(x);
        let promising = seeds.iter().any(|e| eqfind_core::check::predict(e, &cols).and_then(|p| fvu(&p, v)).is_some_and(|err| err < 0.25));
        if !promising {
            return None;
        }
        eqfind_reactor::follow(x, v, &seeds, 7119).ok()?.into_iter().find_map(admit)
    }

    fn numerical_chart(&self, method: &str, propose: Search) -> Option<Formula> {
        let (x, y) = self.wave_panel()?;
        let law = propose(x, y)?;
        self.approximation(method, law)
    }

    // Unconstrained optimization runs only after ordinary discovery.
    pub(crate) fn supplement(&self) -> Option<Formula> {
        let mut carry = None;
        let mut reserve = None;
        self.sprint(&mut carry)
            .or_else(|| carry.and_then(|(pool, index, error)| self.follow(pool, index, error, &mut reserve)))
            .or_else(|| self.numerical_chart("numeric:loewner", crate::sketches::loewner::propose))
            // Distinct continuations can agree even to roundoff on one
            // measured branch. Use the inferred projective model only
            // after ordinary discovery, never to suppress that search.
            .or_else(|| self.numerical_chart("numeric:projective", crate::sketches::projective::propose))
            .or(reserve)
    }

    fn follow(&self, pool: Vec<Expr>, index: usize, calibration_error: f64, reserve: &mut Option<Formula>) -> Option<Formula> {
        let (x, y) = (self.x, self.y);
        let cols = Columns::new(x);
        let loss = |p: &Expr| {
            let v = eqfind_core::check::predict(p, &cols)?;
            fvu(&v, y)
        };
        let mut leader = pool[index].clone();
        let mut error = loss(&leader).unwrap_or(f64::INFINITY);
        // These populations see the earlier veto rows. Their objective is
        // a training error, never a new estimate of predictive error.
        let inspect = |set: &[Expr], best: &mut f64, leader: &mut Expr| -> Option<Formula> {
            for p in set {
                let Some(e) = loss(p) else { continue };
                if e < 1e-14
                    && let Some(law) = self.structural("pilot:follow", p.clone()).or_else(|| self.approximation("numeric:follow", p.clone()))
                {
                    return Some(law);
                }
                if e < *best {
                    *best = e;
                    *leader = p.clone()
                }
            }
            None
        };
        if calibration_error >= 1e-12 {
            let models = eqfind_reactor::follow(x, y, &pool, 7119).ok()?;
            if let Some(law) = inspect(&models, &mut error, &mut leader) {
                return Some(law);
            }
        }
        // Further warm starts require a seed that already fits the data.
        if !(error < 1e-3) {
            return None;
        }
        // Supply the strongest tree to a new sample and a new context.
        // Refine it on its own as well: otherwise a large combination
        // can crowd the original direction out of the population.
        let anchor = leader.clone();
        let mut pupils = eqfind_reactor::sprint(x, y, &[], 1639).ok()?;
        if let Some(law) = inspect(&pupils, &mut error, &mut leader) {
            return Some(law);
        }
        pupils.push(anchor.clone());
        let transfers = eqfind_reactor::sprint(x, y, &pupils, 7119).ok()?;
        if let Some(law) = inspect(&transfers, &mut error, &mut leader) {
            return Some(law);
        }
        let singleton = std::slice::from_ref(&anchor);
        if calibration_error < 1e-12 || anchor != pool[index] {
            let revised = eqfind_reactor::follow(x, y, singleton, 7119).ok()?;
            if let Some(law) = inspect(&revised, &mut error, &mut leader) {
                return Some(law);
            }
        }
        // Preserve the best numerical model found by the restarts. It is
        // considered only after the remaining structured searches fail,
        // never as an early stopping condition or a symbolic identity.
        if error < 1e-8
            && let Some(p) = eqfind_core::check::predict(&leader, &cols)
        {
            let floor = eqfind_core::linalg::median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>()) * 0.01;
            if p.iter().zip(y).all(|(&v, &t)| (v - t).abs() <= 0.01 * (t.abs() + floor)) {
                *reserve = Some(self.numerical("numeric:population", leader));
            }
        }
        None
    }

    fn sprint(&self, carry: &mut Option<(Vec<Expr>, usize, f64)>) -> Option<Formula> {
        let (x, y) = self.wave_panel()?;
        if y.len() < 100 {
            return None;
        }
        let pool = eqfind_reactor::sprint(x, y, &[], 1639).ok()?;
        let cols = Columns::new(x);
        let mut best = None;
        for (i, expr) in pool.iter().enumerate() {
            let Some(v) = eqfind_core::check::predict(expr, &cols) else { continue };
            let Some(err) = fvu(&v, y) else { continue };
            if best.is_none_or(|(q, _)| err < q) {
                best = Some((err, i));
            }
        }
        let (error, i) = best?;
        // Only spend a second population on an informative seed. A
        // weak seed does not prevent independent searches from running.
        if error >= 0.25 {
            return None;
        }
        let expr = pool[i].clone();
        *carry = Some((pool, i, error));
        if error >= 1e-12 {
            return None;
        }
        if let Some(model) = self.structural("pilot:reactor", expr.clone()) {
            return Some(model);
        }
        self.approximation("numeric:reactor", expr)
    }
}
