//! Laws put together from other laws, as deep as it takes.
//!
//! A question is a function of some inputs that can be asked anywhere in a
//! box. Three moves turn it into smaller ones:
//!
//! * **Rank.** If the readings along one input, next to those along all others,
//!   have rank `r`, the function is a sum of `r` products `a(x) g(rest)`. The
//!   `g` can be slices at values of `x` of one's own choosing, which are as
//!   exact as the readings; the `a` are functions of one input.
//! * **Outer links.** On all slices along one input `v = (1 - exp(h y))^p` or
//!   `v = y^p` is a quotient of two short sums, where `y` itself is none.
//! * **Words.** A law found on the way is likely to stand in the others as
//!   well. It is divided out of them, or they are sums of products of such.
//!
//! The functions that are left are questions with fewer inputs.

use eqfind_core::linalg::svd;

use super::*;

/// Values of an input, and of all others, that a rank is read from.
const SAMPLE: usize = 14;
/// Highest rank that is taken apart, and the share of the largest singular
/// value below which one is rounding.
const RANK: usize = 3;
const NOTHING: f64 = 4e-14;
/// A slice at a special value is preferred if it adds this share of what the
/// best one would.
const SPECIAL: f64 = 0.02;
/// Relative error of a law that does no harm to those built on it.
const REFINED: f64 = 1e-14;
/// Terms of the laws along an input that the other side is resolved in.
const ATOMS: usize = 6;
/// Readings of a function of one input whose law may hold two numbers.
const DEEP: usize = 160;
/// Powers of the response, or of one less its exponential.
const POWERS: [i32; 3] = [4, 2, 3];
/// Relations with an outer link that are followed.
const OUTER: usize = 3;
/// Terms of a relation with an outer link.
const SHORT: usize = 5;
/// Highest exponent of an input that ends at one.
const ENDS: i64 = 16;

/// What stands in place of the response in a relation.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Image {
    /// `y^p`
    Power(i32),
    /// `|1 - exp(h y)|^p`
    Lifted(i32),
}

impl Image {
    fn of(self, h: f64, y: f64) -> f64 {
        match self {
            Image::Power(p) => y.powi(p),
            Image::Lifted(p) => (h * y).exp_m1().abs().powi(p),
        }
    }

    /// The sign of what is raised.
    fn sign(self, h: f64, y: f64) -> f64 {
        match self {
            Image::Power(_) => y.signum(),
            Image::Lifted(_) => -(h * y).signum(),
        }
    }

    /// The change of the response that goes with a relative change of this.
    fn response(self, h: f64, y: f64) -> f64 {
        match self {
            Image::Power(p) => y / f64::from(p),
            Image::Lifted(p) => (h * y).exp_m1() / (f64::from(p) * h * (h * y).exp()),
        }
    }

    /// The image of an expression, and the way back. `sign` is that of what is
    /// raised.
    fn image(self, h: &Expr, y: &Expr, sign: f64) -> Expr {
        match self {
            Image::Power(p) => y.powi(i64::from(p)),
            Image::Lifted(p) => (sided(sign) * (Expr::one() - (h.clone() * y.clone()).exp())).powi(i64::from(p)),
        }
    }

    fn back(self, h: &Expr, v: Expr, sign: f64) -> Expr {
        let (Image::Power(p) | Image::Lifted(p)) = self;
        let root = sided(sign) * v.powr(1, i128::from(p));
        if let Image::Power(_) = self { root } else { (Expr::one() - root).log() / h.clone() }
    }
}

fn sided(sign: f64) -> Expr {
    if sign < 0. { -Expr::one() } else { Expr::one() }
}

/// A relation between the image of the response and powers of one input.
#[derive(Clone, Debug)]
struct Outer {
    image: Image,
    template: Template,
    /// The hidden number, if all slices share it.
    shared: Option<f64>,
    sign: f64,
}

impl Outer {
    /// What the relation leaves on a slice. `off` is that of the response.
    fn miss(&self, h: f64, x: &[f64], y: &[f64]) -> Option<Miss> {
        let v: Vec<f64> = y.iter().map(|&y| self.image.of(h, y)).collect();
        if v.iter().any(|v| !v.is_normal()) {
            return None;
        }
        let mut miss = self.template.miss(1., x, &v)?;
        let terms = self.template.terms();
        let size = max_abs(y);
        miss.off = (0..y.len())
            .map(|i| {
                let below: f64 =
                    terms.iter().zip(&miss.weights).filter(|(t, _)| t.0).map(|(t, w)| half_power(x[i], self.template.step * t.1 as i128) * w).sum();
                (miss.left[i] / (below * v[i]) * self.image.response(h, y[i]) / size).abs()
            })
            .fold(0., |a: f64, b| if b.is_nan() { f64::INFINITY } else { a.max(b) });
        Some(miss)
    }

    /// The number that brings the misses of some slices to nothing.
    fn number(&self, x: &[f64], slices: &[&[f64]], floor: f64) -> Option<f64> {
        let holds = |h: f64| slices.iter().all(|y| self.miss(h, x, y).is_some_and(|m| m.off <= floor));
        if let Image::Power(_) = self.image {
            return holds(1.).then_some(1.);
        }
        let unit = 1. / slices.iter().map(|y| max_abs(y)).fold(f64::MIN_POSITIVE, f64::max);
        let at = |k: usize| unit * (REACH * (2. * k as f64 / (GRID - 1) as f64 - 1.)).exp();
        let missed = |h: f64| slices.iter().take(SOUGHT).map(|y| self.miss(h, x, y).map_or(f64::INFINITY, |m| m.size)).fold(0., f64::max);
        [1., -1.].into_iter().find_map(|side| {
            let seen: Vec<f64> = (0..GRID).map(|k| missed(side * at(k))).collect();
            let dip = |k: usize| 2. * seen[k] / (seen[k - 1] + seen[k + 1]);
            let mut lows: Vec<usize> = (1..GRID - 1).filter(|&k| seen[k] <= seen[k - 1] && seen[k] <= seen[k + 1] && seen[k].is_finite()).collect();
            lows.sort_by(|&a, &b| dip(a).total_cmp(&dip(b)));
            lows.into_iter().take(3).find_map(|k| self.descend(side * at(k), x, slices).filter(|&h| holds(h)))
        })
    }

    /// Newton steps on the misses of all slices together.
    fn descend(&self, start: f64, x: &[f64], slices: &[&[f64]]) -> Option<f64> {
        const NUDGE: f64 = 1e-6;
        let stack = |h: f64| slices.iter().map(|y| self.miss(h, x, y).map(|m| m.left)).collect::<Option<Vec<_>>>();
        let mut h = start;
        for _ in 0..25 {
            let (here, up, down) = (stack(h)?, stack(h * (1. + NUDGE))?, stack(h * (1. - NUDGE))?);
            let (mut along, mut square) = (0., 0.);
            for ((r, u), d) in here.iter().zip(&up).zip(&down) {
                let slope: Vector = std::array::from_fn(|i| (u[i] - d[i]) / (2. * NUDGE));
                along += dot(&slope, r);
                square += dot(&slope, &slope);
            }
            let step = (-along / square).clamp(-0.3, 0.3);
            h *= 1. + step;
            if !(1. / 3. ..=3.).contains(&(h / start)) {
                return None;
            }
            if step.abs() < 1e-14 {
                break;
            }
        }
        Some(h)
    }
}

impl Search<'_> {
    /// The law of a function, put together from those of functions with fewer
    /// inputs. `words` are laws that may stand in it.
    pub(super) fn stack(&self, f: &Function, bounds: &[Range], words: &[Expr]) -> Option<Expr> {
        if let [range] = bounds {
            return self.one(f, *range, words);
        }
        let mut rng = Generator::new(self.seed + 13);
        let rows: Vec<Vec<f64>> = (0..CONFIRMED).map(|_| bounds.iter().map(|&(lo, hi)| rng.uniform(lo, hi)).collect()).collect();
        let (y, blur) = f(&rows)?;
        if !(blur <= BLURRED) || y.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let x = Mat::from_rows(&rows);
        let holds = |law: &Expr| off(law, &x, &y) <= (1e3 * blur).max(JOINED);
        // As it is, or with a word divided out of it. First along the inputs
        // whose functions a quick look settles.
        let factors: Vec<Option<Expr>> = std::iter::once(None).chain(words.iter().flat_map(|w| [Some(w.clone()), Some(w.powi(-1))])).collect();
        for quick in [true, false] {
            if self.quick.get() && !quick {
                break;
            }
            for factor in &factors {
                let left = |rows: &[Vec<f64>]| divided(f, factor.as_ref(), rows);
                if let Some(law) = (0..bounds.len()).find_map(|axis| self.separated(&left, axis, bounds, words, quick)) {
                    let law = factor.as_ref().map_or(law.clone(), |w| law * w.clone());
                    if holds(&law) {
                        return Some(self.refined(f, bounds, law));
                    }
                }
            }
        }
        let linked = (0..bounds.len()).find_map(|spine| self.outer(f, spine, bounds, words).filter(holds));
        // Relations of the response itself. The whole question gets those of
        // what is left without a slice as well, once all this has failed.
        let plain = || if self.nested.get() && !self.quick.get() { self.solve(f, bounds, &[], 0) } else { None };
        linked.or_else(plain).map(|law| self.refined(f, bounds, law))
    }

    /// The law of a function that stands in another.
    fn within(&self, f: &Function, bounds: &[Range], words: &[Expr]) -> Option<Expr> {
        let nested = self.nested.replace(true);
        let law = self.stack(f, bounds, words);
        self.nested.set(nested);
        law
    }

    /// A law with its constants fitted to the function itself, if it does not
    /// give it to rounding: what is built on it would inherit the difference.
    fn refined(&self, f: &Function, bounds: &[Range], law: Expr) -> Expr {
        let mut rng = Generator::new(self.seed + 31);
        let mut rows = |n: usize| anywhere(bounds, n, &mut rng);
        let few = rows(2 * CONFIRMED);
        let Some((y, blur)) = f(&few) else { return law };
        if off(&law, &Mat::from_rows(&few), &y) <= REFINED.max(4. * blur) {
            return law;
        }
        let more = rows(4 * law.floats().len());
        let Some((y, _)) = f(&more) else { return law };
        polish(law, &Mat::from_rows(&more), &y)
    }

    /// The law as a short sum of products of a function of one input and one
    /// of all others.
    fn separated(&self, f: &Function, axis: usize, bounds: &[Range], words: &[Expr], quick: bool) -> Option<Expr> {
        let others: Vec<Range> = without(bounds, axis);
        let mut rng = Generator::new(self.seed + 101 + axis as u64);
        let held: Vec<Vec<f64>> =
            (0..SAMPLE).map(|_| others.iter().map(|&(lo, hi)| rng.uniform(lo + 0.02 * (hi - lo), hi - 0.02 * (hi - lo))).collect()).collect();
        let (lo, hi) = bounds[axis];
        let mut special: Vec<f64> = [0., 1.].into_iter().filter(|v| (lo..=hi).contains(v)).collect();
        // A row for each value of the input.
        let table = |values: &[f64], held: &[Vec<f64>]| -> Option<(Mat, f64)> {
            let (y, blur) = f(&values.iter().flat_map(|v| held.iter().map(|h| with(h, axis, *v))).collect::<Vec<_>>())?;
            y.iter().all(|v| v.is_finite()).then(|| (Mat::from_vec(values.len(), held.len(), y), blur))
        };
        let mut values = [special.clone(), points(bounds[axis], SAMPLE)].concat();
        let (mut m, blur) = table(&values, &held)?;
        let rank = |m: &Mat| -> Option<usize> {
            let s = svd(m).ok()?.s;
            Some(s.iter().filter(|v| **v > (16. * blur).max(NOTHING) * s[0]).count())
        };
        let mut found = rank(&m)?;
        // At special values programs switch and cut off. One that raises the
        // rank is a little beside the law of all others.
        let mut beside: Vec<(f64, Vec<f64>)> = Vec::new();
        for k in (0..special.len()).rev() {
            let fewer = m.select_rows(&(0..values.len()).filter(|&i| i != k).collect::<Vec<_>>());
            let less = rank(&fewer)?;
            if less < found {
                beside.push((special.remove(k), m.row(k).to_vec()));
                values.remove(k);
                (m, found) = (fewer, less);
            }
        }
        let rank = found;
        if rank == 0 || rank > RANK {
            return None;
        }
        let pivots = pivots(&m, rank, special.len());
        // The functions of the input: what of each slice makes up a reading.
        let slices = Mat::from_fn(held.len(), rank, |j, k| m.row(pivots[k])[j]);
        let part = |rows: &[Vec<f64>], k: usize| -> Option<(Vec<f64>, f64)> {
            let (y, _) = table(&rows.iter().map(|r| r[0]).collect::<Vec<_>>(), &held)?;
            let solved = |keep: &dyn Fn(usize) -> bool| -> Option<Vec<f64>> {
                let some: Vec<usize> = (0..held.len()).filter(|&j| keep(j)).collect();
                let design = slices.select_rows(&some);
                (0..rows.len()).map(|i| Some(lstsq(&design, &some.iter().map(|&j| y.row(i)[j]).collect::<Vec<_>>(), Some(1e-15)).ok()?.x[k])).collect()
            };
            let (all, fewer) = (solved(&|_| true)?, solved(&|j| j % 3 != 1)?);
            Some(compared(all, &fewer))
        };
        let own: Vec<Expr> =
            words.iter().filter(|w| !(0..bounds.len()).any(|k| k != axis && depends(w, k))).map(|w| w.subs(&Expr::sym(axis), &Expr::sym(0))).collect();
        let mut along: Vec<Option<Expr>> = vec![None; rank];
        // The laws of some may give those of the others.
        let thorough = self.quick.replace(quick);
        loop {
            let before = along.iter().flatten().count();
            for k in 0..rank {
                if along[k].is_none() {
                    let known = [along.iter().flatten().cloned().collect::<Vec<_>>(), own.clone()].concat();
                    along[k] = self.one(&|rows| part(rows, k), bounds[axis], &known);
                }
            }
            let now = along.iter().flatten().count();
            if now == rank || now == before {
                break;
            }
        }
        self.quick.set(thorough);
        let along: Vec<Expr> = along.into_iter().collect::<Option<_>>()?;
        // The functions of all others: the slices, or else what stands next to
        // each term of the laws just found.
        let rest: Vec<Expr> = words.iter().filter(|w| !depends(w, axis)).map(|w| dropped(w, axis, bounds.len())).collect();
        let mut laws: Vec<Expr> = Vec::new();
        let slice = |k: usize| {
            let c = values[pivots[k]];
            move |rows: &[Vec<f64>]| f(&rows.iter().map(|r| with(r, axis, c)).collect::<Vec<_>>())
        };
        // Slices at special values are the likely ones to be simple.
        let mut order: Vec<usize> = (0..rank).collect();
        order.sort_by_key(|&k| pivots[k] >= special.len());
        let simple = order.iter().filter(|&&k| pivots[k] < special.len()).count();
        for (n, &k) in order.iter().enumerate() {
            if n == simple.max(1) && rank > 1 {
                break;
            }
            if let Some(law) = self.within(&slice(k), &others, &[laws.clone(), rest.clone()].concat()) {
                laws.push(law);
            }
        }
        // Next those that are a little off, with the error they have.
        for (c, row) in beside {
            if laws.len() < rank {
                let fit = lstsq(&slices, &row, Some(1e-15)).ok()?.x;
                let missed = (0..row.len()).map(|j| (slices.row(j).iter().zip(&fit).map(|(v, c)| v * c).sum::<f64>() - row[j]).abs()).fold(0., f64::max);
                let error = 4. * missed / max_abs(&row);
                let slice = |rows: &[Vec<f64>]| f(&rows.iter().map(|r| with(r, axis, c)).collect::<Vec<_>>()).map(|(y, blur)| (y, blur.max(error)));
                let law = self.within(&slice, &others, &[laws.clone(), rest.clone()].concat());
                laws.extend(law.filter(|law| laws.is_empty() || self.adds(law, &laws, &others)));
            }
        }
        if laws.len() < rank {
            let atoms = atoms(&along);
            let grid = points(bounds[axis], SAMPLE);
            let basis = Mat::from_cols(&atoms.iter().map(|a| Columns::new(&Mat::from_cols(&[&grid[..]])).eval(a)).collect::<Vec<_>>());
            if atoms.len() <= ATOMS && basis.is_finite() {
                let next_to = |rows: &[Vec<f64>], j: usize| -> Option<(Vec<f64>, f64)> {
                    let (y, _) = table(&grid, rows)?;
                    let solved = |keep: &dyn Fn(usize) -> bool| -> Option<Vec<f64>> {
                        let some: Vec<usize> = (0..grid.len()).filter(|&i| keep(i)).collect();
                        let design = basis.select_rows(&some);
                        (0..rows.len()).map(|r| Some(lstsq(&design, &some.iter().map(|&i| y.row(i)[r]).collect::<Vec<_>>(), Some(1e-15)).ok()?.x[j])).collect()
                    };
                    let (all, fewer) = (solved(&|_| true)?, solved(&|i| i % 3 != 1)?);
                    Some(compared(all, &fewer))
                };
                for j in 0..atoms.len() {
                    if laws.len() >= rank {
                        break;
                    }
                    let law = self.within(&|rows| next_to(rows, j), &others, &[laws.clone(), rest.clone()].concat());
                    if let Some(law) = law.filter(|law| laws.is_empty() || self.adds(law, &laws, &others)) {
                        laws.push(law);
                    }
                }
            }
            // The slices left over, if those found do not make them up.
            for &k in &order[simple.max(1).min(rank)..] {
                if laws.len() < rank {
                    laws.extend(self.within(&slice(k), &others, &[laws.clone(), rest.clone()].concat()));
                }
            }
        }
        if laws.len() < rank {
            return None;
        }
        // Every slice as a sum of the laws found.
        let rows: Vec<Vec<f64>> = (0..3 * SAMPLE).map(|_| others.iter().map(|&(lo, hi)| rng.uniform(lo, hi)).collect()).collect();
        let columns = Columns::new(&Mat::from_rows(&rows));
        let design = Mat::from_cols(&laws.iter().map(|l| columns.eval(l)).collect::<Vec<_>>());
        if !design.is_finite() {
            return None;
        }
        let names: Vec<Expr> = laws.iter().map(|l| lift(l.clone(), axis, others.len())).collect();
        let sums = (0..rank).map(|k| {
            let (y, blur) = slice(k)(&rows)?;
            let c = lstsq(&design, &y, Some(1e-14)).ok()?.x;
            let missed = (0..rows.len()).map(|i| (design.row(i).iter().zip(&c).map(|(v, c)| v * c).sum::<f64>() - y[i]).abs()).fold(0., f64::max);
            if !(missed <= (1e3 * blur).max(JOINED) * max_abs(&y)) {
                return None;
            }
            let largest = (0..c.len()).map(|j| c[j].abs() * max_abs(&design.col(j))).fold(0., f64::max);
            let kept = (0..c.len()).filter(|&j| c[j].abs() * max_abs(&design.col(j)) > 1e-9 * largest);
            Some(Expr::sum(kept.map(|j| if (c[j] - 1.).abs() < 1e-9 { names[j].clone() } else { Expr::float(c[j]) * names[j].clone() })))
        });
        let sums: Vec<Expr> = sums.collect::<Option<_>>()?;
        Some(Expr::sum(along.iter().zip(sums).map(|(a, g)| a.subs(&Expr::sym(0), &Expr::sym(axis)) * g)))
    }

    /// Whether a law is no sum of some others.
    fn adds(&self, law: &Expr, others: &[Expr], bounds: &[Range]) -> bool {
        let mut rng = Generator::new(self.seed + 5);
        let rows: Vec<Vec<f64>> = (0..3 * SAMPLE).map(|_| bounds.iter().map(|&(lo, hi)| rng.uniform(lo, hi)).collect()).collect();
        let columns = Columns::new(&Mat::from_rows(&rows));
        let (y, design) = (columns.eval(law), Mat::from_cols(&others.iter().map(|l| columns.eval(l)).collect::<Vec<_>>()));
        let Ok(c) = lstsq(&design, &y, Some(1e-14)) else { return false };
        let left = (0..rows.len()).map(|i| (design.row(i).iter().zip(&c.x).map(|(v, c)| v * c).sum::<f64>() - y[i]).abs()).fold(0., f64::max);
        left > 1e-6 * max_abs(&y)
    }

    /// The law from a relation of an image of the response along one input.
    fn outer(&self, f: &Function, spine: usize, bounds: &[Range], words: &[Expr]) -> Option<Expr> {
        let others = without(bounds, spine);
        let mut rng = Generator::new(self.seed + 211 + spine as u64);
        let held: Vec<Vec<f64>> = (0..HELD).map(|_| others.iter().map(|&(lo, hi)| rng.uniform(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo))).collect()).collect();
        let x = points(bounds[spine], ROWS);
        let (y, blur) = f(&held.iter().flat_map(|h| x.iter().map(|v| with(h, spine, *v))).collect::<Vec<_>>())?;
        if !(blur <= BLURRED) || y.iter().any(|v| !v.is_finite() || v * y[0] <= 0.) {
            return None;
        }
        let floor = ROUNDING.max(8. * blur);
        let slices: Vec<&[f64]> = y.as_chunks::<ROWS>().0.iter().map(|y| &y[..]).collect();
        if slices.iter().any(|y| ptp(y) <= 1e-9 * max_abs(y)) {
            return None;
        }
        let images = POWERS.iter().flat_map(|&p| [Image::Power(p), Image::Lifted(p)]);
        let templates = Template::all().iter().filter(|t| t.shape == Shape::Plain && t.len() <= SHORT && t.tells(floor));
        let mut all: Vec<Outer> = templates.flat_map(|t| images.clone().map(|image| Outer { image, template: t.clone(), shared: None, sign: 1. })).collect();
        all.sort_by_key(|o| o.template.len());
        let mut gone: Vec<Outer> = Vec::new();
        for own in [false, true] {
            let mut from = 0;
            for _ in 0..OUTER {
                let find = |o: &Outer| -> Option<Option<f64>> {
                    if gone.iter().any(|g| g.image == o.image && o.template.extends(&g.template)) {
                        return None;
                    }
                    if own {
                        // A number of its own for each slice takes more to tell.
                        let few = matches!(o.image, Image::Lifted(_)) && o.template.len() < SHORT;
                        return (few && slices.iter().all(|y| o.number(&x, &[y], floor).is_some())).then_some(None);
                    }
                    o.number(&x, &slices, floor).map(Some)
                };
                let Some((k, shared)) = all[from..].par_iter().enumerate().find_map_first(|(k, o)| Some((k, find(o)?))) else { break };
                let found = &all[from + k];
                let Some(h) = shared.or_else(|| found.number(&x, &slices[..1], floor)) else { break };
                let relation = Outer { shared, sign: found.image.sign(h, y[0]), ..found.clone() };
                from += k + 1;
                if let Some(law) = self.unfold(f, (spine, &x), bounds, &relation, floor, words) {
                    return Some(law);
                }
                gone.push(relation);
            }
        }
        None
    }

    /// The law of a relation with an outer link.
    fn unfold(&self, f: &Function, (spine, x): (usize, &[f64]), bounds: &[Range], relation: &Outer, floor: f64, words: &[Expr]) -> Option<Expr> {
        let others = &without(bounds, spine)[..];
        let count = relation.template.len();
        let track = |rows: &[Vec<f64>]| -> Option<Vec<[Vec<f64>; 2]>> {
            let (y, _) = f(&rows.iter().flat_map(|r| x.iter().map(|v| with(r, spine, *v))).collect::<Vec<_>>())?;
            let part: Vec<usize> = (0..ROWS).filter(|i| i % 3 != 1).collect();
            let pick = |v: &[f64]| part.iter().map(|&i| v[i]).collect::<Vec<f64>>();
            let fewer = pick(x);
            let both = |y: &[f64]| {
                let less = pick(y);
                let h = match relation.shared {
                    Some(h) => [h, h],
                    None => {
                        let h = relation.number(x, &[y], 8. * floor)?;
                        [h, relation.descend(h, &fewer, &[&less])?]
                    }
                };
                let weights = |h: f64, x: &[f64], y: &[f64]| Some([relation.miss(h, x, y)?.weights, vec![h]].concat());
                Some([weights(h[0], x, y)?, weights(h[1], &fewer, &less)?])
            };
            y.par_chunks_exact(ROWS).map(both).collect()
        };
        let mut words: Vec<Expr> = words.iter().filter(|w| !depends(w, spine)).map(|w| dropped(w, spine, others.len() + 1)).collect();
        let h = match relation.shared {
            Some(h) => Expr::float(h),
            None => {
                let law = self.within(&|rows| ratio(&track, rows, count, None), others, &words)?;
                words.insert(0, law.clone());
                law
            }
        };
        // The slice where the input vanishes holds one weight alone, if the
        // range goes that far.
        let (lo, hi) = bounds[spine];
        let base = (lo..=hi).contains(&0.).then(|| self.within(&|rows| f(&rows.iter().map(|r| with(r, spine, 0.)).collect::<Vec<_>>()), others, &words));
        if let Some(base) = base.flatten() {
            let image = relation.image.image(&h, &base, relation.sign);
            let more = match relation.image {
                Image::Power(_) => vec![image, base],
                Image::Lifted(_) => {
                    let e = (h.clone() * base).exp();
                    vec![image, Expr::one() - e.clone(), e.powi(-1) - Expr::one(), e]
                }
            };
            words = [more, words].concat();
        }
        let laws = self.shares(&track, count, others, &words)?;
        let lifted = |law: Expr| lift(law, spine, others.len());
        let v = relation.template.law(&Expr::one(), &Expr::sym(spine), &laws.into_iter().map(lifted).collect::<Vec<_>>());
        Some(relation.image.back(&lifted(h), v, relation.sign))
    }

    /// Laws of all weights up to a common factor.
    fn shares(&self, track: &Track, count: usize, others: &[Range], words: &[Expr]) -> Option<Vec<Expr>> {
        let mut group: Vec<usize> = (0..count).collect();
        let mut laws = vec![Expr::one(); count];
        // First whatever a quick look settles: it may join all others.
        let quick = self.quick.get();
        for look in [true, false] {
            if quick && !look {
                break;
            }
            self.quick.set(look);
            for b in (0..count).rev() {
                for a in (0..b).rev() {
                    if group[a] == group[b] {
                        continue;
                    }
                    let Some(law) = self.within(&|rows| ratio(track, rows, a, Some(b)), others, words) else { continue };
                    let (from, to) = (group[a], group[b]);
                    let factor = law * laws[b].clone() / laws[a].clone();
                    for k in (0..count).filter(|&k| group[k] == from) {
                        laws[k] = laws[k].clone() * factor.clone();
                    }
                    group.iter_mut().filter(|g| **g == from).for_each(|g| *g = to);
                }
            }
        }
        self.quick.set(quick);
        group.iter().all(|g| *g == group[0]).then_some(laws)
    }

    /// The law of a function of one input, by itself or next to some words.
    fn one(&self, f: &Function, range: Range, words: &[Expr]) -> Option<Expr> {
        self.patience.set(self.patience.get().checked_sub(1)?);
        let x = points(range, SINGLE);
        let (y, blur) = f(&x.iter().map(|v| vec![*v]).collect::<Vec<_>>())?;
        if !(blur <= BLURRED) || y.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let columns = Columns::new(&Mat::from_cols(&[&x[..]]));
        let known: Vec<(Expr, Vec<f64>)> =
            words.iter().map(|w| (w.clone(), columns.eval(w))).filter(|(_, v)| v.iter().all(|v| v.is_finite())).take(WORDS).collect();
        let varies = ptp(&y) > (16. * blur).max(1e-12) * max_abs(&y);
        if let Some(law) = varies.then(|| products(&known, &y, blur)).flatten() {
            return Some(law);
        }
        if let Some(law) = direct(&x, &y, blur) {
            return Some(law);
        }
        // A word divided out, and a power of the input with it.
        let input = Expr::sym(0);
        for (word, v) in &known {
            for (power, shift) in [(1, 0), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)] {
                let left: Vec<f64> = (0..x.len()).map(|i| y[i] / (v[i].powi(power) * x[i].powi(shift))).collect();
                let raised = (0..x.len()).map(|i| (left[i] / y[i]).abs()).fold(0., f64::max) * max_abs(&y) / max_abs(&left);
                if let Some(law) = simple(&x, &left, (blur + f64::EPSILON) * raised) {
                    return Some(law * word.powi(i64::from(power)) * input.powi(i64::from(shift)));
                }
            }
        }
        if let Some(law) = ending(f, range) {
            return Some(law);
        }
        if self.quick.get() {
            return None;
        }
        let sides = self.sides.replace(true);
        let turning = self.single(f, range);
        self.sides.set(sides);
        turning.or_else(|| {
            // Two hidden numbers take more readings, evenly spread.
            let x = deep(range);
            let (y, blur) = f(&x.iter().map(|v| vec![*v]).collect::<Vec<_>>())?;
            two_numbers::recover_blurred(&Mat::from_cols(&[&x[..]]), &y, 4. * blur, Schedule::Concurrent).map(|f| f.expression)
        })
    }
}

/// A quotient of short sums, or one with a hidden number.
fn simple(x: &[f64], y: &[f64], blur: f64) -> Option<Expr> {
    if !(blur <= BLURRED) || y.iter().any(|v| !v.is_finite()) {
        return None;
    }
    direct(x, y, blur.max(2. * SHARP))
}

/// Readings of a function of one input that ends at one: `(1 + x)^q` and
/// `(1 - x)^q` come together there, next to a power of the input.
fn ending(f: &Function, range: Range) -> Option<Expr> {
    if range.0 < 0. || range.1 != 1. {
        return None;
    }
    let x: Vec<f64> = (0..2 * SINGLE)
        .map(|k| 0.5 - 0.5 * (std::f64::consts::PI * (k as f64 + 0.5) / (2 * SINGLE) as f64).cos())
        .map(|t| range.0 + t * (1. - range.0))
        .collect();
    let (y, blur) = f(&x.iter().map(|v| vec![*v]).collect::<Vec<_>>())?;
    if !(blur <= BLURRED) || y.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let sign = y[0].signum();
    let positive = y.iter().all(|v| v * sign > 0.);
    let mean = |q: f64, x: f64| 0.5 * ((1. + x).powf(q) + (1. - x).powf(q));
    let supports: Vec<(i64, Vec<(bool, bool)>)> = std::iter::once((0, vec![(false, false), (true, false)]))
        .chain((1..=ENDS).map(|n| (n, vec![(false, false), (true, false), (false, true), (true, true)])))
        .collect();
    let images: Vec<(i128, i128)> = if positive { vec![(1, 1), (-1, 1), (-1, 2), (1, 2), (-1, 3), (1, 3), (-1, 4), (1, 4)] } else { vec![(1, 1)] };
    for (n, terms) in &supports {
        for &(p, r) in &images {
            let power = p as f64 / r as f64;
            let goal: Vec<f64> = y.iter().map(|v| if (p, r) == (1, 1) { *v } else { (v * sign).powf(power) }).collect();
            let column = |&(mixed, raised): &(bool, bool), q: f64| {
                x.iter().map(|&x| if mixed { mean(q, x) } else { 1. } * if raised { x.powi(*n as i32) } else { 1. }).collect::<Vec<f64>>()
            };
            let fitted = |q: f64| -> Option<(Vec<f64>, f64)> {
                let design = Mat::from_cols(&terms.iter().map(|t| column(t, q)).collect::<Vec<_>>());
                let c = lstsq(&design, &goal, Some(1e-15)).ok()?.x;
                let missed = (0..x.len()).map(|i| (design.row(i).iter().zip(&c).map(|(v, c)| v * c).sum::<f64>() - goal[i]).abs()).fold(0., f64::max);
                Some((c, missed / max_abs(&goal)))
            };
            let size = |q: f64| fitted(q).map_or(f64::INFINITY, |f| f.1);
            let grid: Vec<f64> = (0..80).map(|k| 0.11 + 0.05 * k as f64).collect();
            let seen: Vec<f64> = grid.par_iter().map(|&q| size(q)).collect();
            let floor = (16. * blur).max(1e-12);
            for k in (1..grid.len() - 1).filter(|&k| seen[k] <= seen[k - 1] && seen[k] <= seen[k + 1]) {
                // Golden section: the miss is no square near its end.
                let (mut a, mut b) = (grid[k - 1], grid[k + 1]);
                let ratio = 0.5 * (5_f64.sqrt() - 1.);
                while b - a > 1e-13 {
                    let (c, d) = (b - ratio * (b - a), a + ratio * (b - a));
                    if size(c) <= size(d) { b = d } else { a = c }
                }
                let q = 0.5 * (a + b);
                let Some((c, _)) = fitted(q).filter(|f| f.1 <= floor) else { continue };
                // At whole exponents it is a polynomial, and no such law.
                if (q - q.round()).abs() < 1e-6 {
                    continue;
                }
                let input = Expr::sym(0);
                // Read as a simple fraction, if the readings allow it.
                let near = (2..=6).map(|d| ((q * f64::from(d)).round(), f64::from(d))).find(|(p, d)| (p / d - q).abs() < 1e-7);
                let near = near.and_then(|(p, d)| Some((p, d, fitted(p / d).filter(|f| f.1 <= floor)?.0)));
                let (q, c) = near.map_or((Expr::float(q), c), |(p, d, c)| (Expr::rat(p as i128, d as i128), c));
                let mixed = ((Expr::one() + input.clone()).pow(&q) + (Expr::one() - input.clone()).pow(&q)) * Expr::half();
                let largest = max_abs(&c);
                let sum = Expr::sum(terms.iter().zip(&c).filter(|(_, c)| c.abs() > 1e-10 * largest).map(|(&(m, raised), c)| {
                    Expr::float(*c) * if m { mixed.clone() } else { Expr::one() } * if raised { input.powi(*n) } else { Expr::one() }
                }));
                return Some(if (p, r) == (1, 1) { sum } else { sided(sign) * sum.powr(r * p.signum(), p.abs()) });
            }
        }
    }
    None
}

/// Many points of a range, evenly spread on the scale that suits it.
fn deep((lo, hi): Range) -> Vec<f64> {
    let near = if lo == 0. { 0.01 * hi } else { lo };
    let at = |k: usize| k as f64 / (DEEP - 1) as f64;
    if hi > 30. * near { (0..DEEP).map(|k| near * (hi / near).powf(at(k))).collect() } else { (0..DEEP).map(|k| near + (hi - near) * at(k)).collect() }
}

/// A function with a word divided out.
fn divided(f: &Function, factor: Option<&Expr>, rows: &[Vec<f64>]) -> Option<(Vec<f64>, f64)> {
    let (y, blur) = f(rows)?;
    let Some(factor) = factor else { return Some((y, blur)) };
    let gone = Columns::new(&Mat::from_rows(rows)).eval(factor);
    let left: Vec<f64> = y.iter().zip(&gone).map(|(y, g)| y / g).collect();
    let raised = gone.iter().map(|g| 1. / g.abs()).fold(0., f64::max) * max_abs(&y) / max_abs(&left);
    Some((left, (blur + f64::EPSILON) * raised))
}

/// Results from all readings and from fewer of them, as values and an error.
fn compared(all: Vec<f64>, fewer: &[f64]) -> (Vec<f64>, f64) {
    let gap = all.iter().zip(fewer).map(|(a, b)| (a - b).abs()).fold(0., |m: f64, v| if v.is_nan() { f64::NAN } else { m.max(v) });
    let size = max_abs(&all).max(f64::MIN_POSITIVE);
    (all, gap / size)
}

/// The rows of a matrix that span the others best, those at special values,
/// which come first, before others that are not much better.
fn pivots(m: &Mat, rank: usize, special: usize) -> Vec<usize> {
    let mut left: Vec<Vec<f64>> = m.row_iter().map(<[f64]>::to_vec).collect();
    let mut taken = Vec::new();
    for _ in 0..rank {
        let size = |i: usize| left[i].iter().map(|v| v * v).sum::<f64>().sqrt();
        let best = |range: std::ops::Range<usize>| range.max_by(|&a, &b| size(a).total_cmp(&size(b)));
        let top = best(0..left.len()).expect("a row");
        let row = best(0..special).filter(|&i| size(i) >= SPECIAL * size(top)).unwrap_or(top);
        taken.push(row);
        let q: Vec<f64> = left[row].iter().map(|v| v / size(row)).collect();
        for r in &mut left {
            let f: f64 = r.iter().zip(&q).map(|(a, b)| a * b).sum();
            r.iter_mut().zip(&q).for_each(|(a, b)| *a -= f * b);
        }
    }
    taken
}

/// The terms of some sums, without their constants. Those that come in the
/// same proportion in all sums are one. The constant term is the last.
fn atoms(laws: &[Expr]) -> Vec<Expr> {
    let mut all: Vec<(Expr, Vec<f64>)> = Vec::new();
    for (k, law) in laws.iter().enumerate() {
        let sum = law.expand();
        for term in if sum.is_add() { sum.args().to_vec() } else { vec![sum] } {
            let (c, term) = term.coeff_rest();
            let at = all.iter().position(|(t, _)| *t == term).unwrap_or_else(|| {
                all.push((term, vec![0.; laws.len()]));
                all.len() - 1
            });
            all[at].1[k] += c.to_f64();
        }
    }
    let mut merged: Vec<(Expr, Vec<f64>)> = Vec::new();
    for (term, c) in all {
        let size = max_abs(&c);
        let lead = c.iter().position(|v| v.abs() == size).expect("a law");
        let same = merged.iter_mut().find(|(_, m)| (0..c.len()).all(|k| (m[k] * c[lead] - c[k] * m[lead]).abs() <= 1e-9 * max_abs(m) * size));
        match same {
            Some((sum, m)) => {
                let ratio = c[lead] / m[lead];
                let near = (1..=6).map(|d| ((ratio * f64::from(d)).round(), d)).find(|&(p, d)| (p / f64::from(d) - ratio).abs() < 1e-9);
                *sum = sum.clone() + near.map_or(Expr::float(ratio), |(p, d)| Expr::rat(p as i128, i128::from(d))) * term;
            }
            None => merged.push((term, c)),
        }
    }
    merged.sort_by_key(|(term, _)| !term.has_symbols());
    merged.into_iter().map(|(term, _)| term).collect()
}

fn without(bounds: &[Range], axis: usize) -> Vec<Range> {
    bounds.iter().enumerate().filter(|(k, _)| *k != axis).map(|(_, b)| *b).collect()
}

fn depends(law: &Expr, input: usize) -> bool {
    law.subs(&Expr::sym(input), &Expr::float(0.123_456_789)) != *law
}

/// A law without one input, with the names of a question that lacks it.
fn dropped(law: &Expr, axis: usize, inputs: usize) -> Expr {
    (axis + 1..inputs).fold(law.clone(), |law, k| law.subs(&Expr::sym(k), &Expr::sym(k - 1)))
}

#[cfg(test)]
mod tests {
    use eqfind_core::expr::parse;

    use super::*;

    /// The largest relative error in the box of what `ask` makes of a law that
    /// is `cut` beside itself where the last input is one.
    fn error(law: &str, bounds: &[Range], cut: f64) -> f64 {
        let law = parse(law).unwrap();
        let mut sensor = |x: &Mat| {
            let inside = |row: &[f64]| row.iter().zip(bounds).all(|(v, (lo, hi))| (lo..=hi).contains(&v));
            assert!(x.row_iter().all(inside), "asked outside the box");
            let y = Columns::new(x).eval(&law);
            Some(y.iter().enumerate().map(|(i, y)| if x.row(i)[x.cols() - 1] == 1. { y * (1. + cut) } else { *y }).collect())
        };
        let Some(found) = ask(&mut sensor, bounds, (&Mat::zeros(0, bounds.len()), &[]), 40_000, 1) else { return f64::INFINITY };
        let mut rng = Generator::new(9);
        let x = Mat::from_rows(&anywhere(bounds, 500, &mut rng));
        let (want, got) = (Columns::new(&x).eval(&law), Columns::new(&x).eval(&found.expression));
        want.iter().zip(got).map(|(t, p)| ((p - t) / t).abs()).fold(0., f64::max)
    }

    #[test]
    fn inputs_are_separated_by_rank() {
        for (law, bounds) in [
            // Each input has a law with a number of its own in both terms.
            ("(1 + 0.3*x0)*exp(-0.7*x1) + 0.4*log(1 + 2.3*x0)*x1", vec![(0.1, 5.), (0., 3.)]),
            // Three inputs, and what is left of two of them is no product.
            ("exp(-0.9*x2)*(1.2 + x0*x1)/(1 + 0.4*x0**2 + 0.7*x1) + 0.3*x2*x0", vec![(0.1, 4.), (0., 3.), (0., 2.)]),
        ] {
            let error = error(law, &bounds, 0.);
            assert!(error < 1e-10, "{law}: {error:e}");
        }
    }

    #[test]
    fn a_solved_slice_is_undone_inside_an_outer_link() {
        let law = "0.21*log(1 - (1 - exp(-1.7/(1 + 0.4*x0)))*(1 + 0.6*(2 + x0)/(1 + 0.3*x0)*x1**2)**(-1/3))";
        let error = error(law, &[(0.1, 6.), (0., 3.)], 0.);
        assert!(error < 1e-10, "{error:e}");
    }

    #[test]
    fn nothing_is_asked_outside_the_box() {
        // The slice where an input vanishes would help, but is not on offer.
        let law = "(1.3 + 0.4*x0 + x1**2/(1 + 0.2*x1))**(1/3)";
        let error = error(law, &[(0.1, 6.), (0.1, 3.)], 0.);
        assert!(error < 1e-10, "{error:e}");
    }

    #[test]
    fn exponents_are_read_from_an_input_that_ends_at_one() {
        let law = "(0.2 + 0.35*((1 + x1)**(5/3) + (1 - x1)**(5/3)))*(1 - 0.4*x1**6)*(1.3 + x0)/(2 + x0**2)";
        let error = error(law, &[(0.1, 6.), (0., 1.)], 0.);
        assert!(error < 1e-10, "{error:e}");
    }

    #[test]
    fn a_program_may_cut_off_at_the_end_of_its_range() {
        let law = "(1 + 0.8*x0)*exp(-0.3*x0) + 0.6*x1**2/(1 + 0.5*x0)";
        let error = error(law, &[(0.1, 6.), (0., 1.)], 1e-9);
        assert!(error < 1e-10, "{error:e}");
    }
}
