use eqfind_core::check::predict;
use eqfind_core::linalg::{QrFactor, axpy, dot, lstsq_gelsy, max_abs, qr_complete};
use eqfind_core::{Columns, Expr, Mat};

const K: usize = 4;

fn number(x: f64) -> Expr {
    if (0.5..1e6).contains(&x.abs()) && (x - x.round()).abs() < 5e-14 { Expr::int(x.round() as i128) } else { Expr::float(x) }
}

fn fit(cols: &[Vec<f64>], y: &[f64]) -> Option<Vec<(usize, f64)>> {
    let scales: Vec<_> = cols.iter().map(|v| max_abs(v)).collect();
    if scales.iter().any(|a| *a == 0. || !a.is_finite()) {
        return None;
    }
    let a = Mat::from_fn(y.len(), cols.len(), |i, j| cols[j][i] / scales[j]);
    let c = lstsq_gelsy(&a, y, Some(1e-12)).ok()?.x;
    let size = max_abs(&c);
    let ids: Vec<_> = (0..cols.len()).filter(|&j| c[j].abs() > 2e-9 * size).collect();
    if ids.is_empty() || ids.len() > 20 || ids.len() + 4 > y.len() {
        return None;
    }
    let active = a.select_cols(&ids);
    let mut c = lstsq_gelsy(&active, y, Some(1e-12)).ok()?.x;
    let mut r = y.to_vec();
    for (&j, &v) in ids.iter().zip(&c) {
        axpy(-v / scales[j], &cols[j], &mut r);
    }
    if max_abs(&r) > 1e-7 * max_abs(y) {
        return None;
    }
    for (a, v) in c.iter_mut().zip(lstsq_gelsy(&active, &r, Some(1e-12)).ok()?.x) {
        *a += v;
    }
    Some(ids.into_iter().zip(c).map(|(j, v)| (j, v / scales[j])).collect())
}

struct Feature {
    expr: Expr,
    v: Vec<f64>,
}

struct Panel<'a> {
    cols: Columns,
    z: &'a [f64],
    live: Vec<usize>,
    log: Vec<f64>,
    roots: Vec<Feature>,
    waves: Vec<Feature>,
    links: Vec<(usize, usize)>,
    end: [usize; 5],
    powers: Mat,
}

impl<'a> Panel<'a> {
    fn new(x: &Mat, z: &'a [f64]) -> Option<Self> {
        let d = x.cols();
        if !(2..=8).contains(&d) || x.rows() != z.len() || !x.is_finite() || !max_abs(z).is_finite() {
            return None;
        }
        let mut live: Vec<_> = (0..z.len()).filter(|&i| z[i].abs() >= 0.05).collect();
        live.extend((0..z.len()).filter(|&i| (1e-5..0.05).contains(&z[i].abs())));
        let n = live.len();
        if n < d + K + 2 {
            return None;
        }
        let log: Vec<_> = live.iter().map(|&i| z[i].abs().ln()).collect();
        if max_abs(&log) <= 1e-11 {
            return None;
        }
        let mut pivots = [0; 9];
        for &i in &live {
            let mut bits = 1 | (usize::from(z[i] < 0.) << (d + 1));
            for j in 0..d {
                bits |= usize::from(x[(i, j)] < 0.) << (j + 1);
            }
            for (j, pivot) in pivots.iter_mut().enumerate().take(d + 1) {
                if bits & (1 << j) != 0 {
                    if *pivot == 0 {
                        *pivot = bits;
                    }
                    bits ^= *pivot;
                }
            }
            if bits != 0 {
                return None;
            }
        }
        let cols = Columns::new(x);
        let unit = || Feature { expr: Expr::one(), v: vec![1.; n] };
        let mut roots = vec![unit()];
        let mut waves = vec![unit()];
        for j in 0..d {
            let t = Expr::sym(j);
            let v = cols.col(j);
            let e = if v.iter().any(|a| *a < 0.) { t.abs() } else { t.clone() };
            roots.push(Feature { expr: e.sqrt(), v: live.iter().map(|&i| v[i].abs().sqrt()).collect() });
            for k in 1..=2 {
                let a = t.powi(k);
                let (s, c) = live.iter().map(|&i| v[i].powi(k as i32).sin_cos()).unzip();
                waves.push(Feature { expr: a.sin(), v: s });
                waves.push(Feature { expr: a.cos(), v: c });
            }
        }
        let mut links = vec![(0, 0)];
        let mut end = [1; 5];
        let mut start = 0;
        for stop in &mut end[1..] {
            let last = links.len();
            for k in start..last {
                for j in links[k].1..d {
                    links.push((k, j));
                }
            }
            *stop = links.len();
            start = last;
        }
        let mut powers = Mat::zeros(links.len(), n);
        powers.row_mut(0).fill(1.);
        for j in 0..d {
            let col = cols.col(j);
            let s = max_abs(col);
            if s == 0. {
                return None;
            }
            for (p, &i) in powers.row_mut(j + 1).iter_mut().zip(&live) {
                *p = col[i] / s;
            }
        }
        for (k, &(prefix, j)) in links.iter().enumerate().skip(d + 1) {
            let (before, tail) = powers.as_mut_slice().split_at_mut(k * n);
            for ((p, a), b) in tail[..n].iter_mut().zip(&before[prefix * n..]).zip(&before[(j + 1) * n..]) {
                *p = a * b;
            }
        }
        Some(Self { cols, z, live, log, roots, waves, links, end, powers })
    }

    fn word(&self, j: usize) -> Expr {
        if j == 0 {
            Expr::one()
        } else {
            let (prefix, axis) = self.links[j];
            self.word(prefix) * Expr::sym(axis)
        }
    }

    fn values(&self, e: &Expr) -> Option<Vec<f64>> {
        let v = predict(e, &self.cols)?;
        Some(self.live.iter().map(|&i| v[i]).collect())
    }

    fn accept(&self, carrier: Expr, exponent: Expr) -> Option<Expr> {
        let i = self.live[0];
        let negative = predict(&carrier, &self.cols)?[i].is_sign_negative() != self.z[i].is_sign_negative();
        let law = if negative { -carrier } else { carrier } * exponent.exp();
        predict(&law, &self.cols)?.iter().zip(self.z).all(|(p, t)| (p - t).abs() <= 1e-12 + 3e-11 * t.abs()).then_some(law)
    }

    fn direct(&self, terms: &[Expr], logs: &[usize], gate: &Expr) -> Option<Expr> {
        let mut cols: Vec<_> = terms.iter().map(|e| self.values(e)).collect::<Option<_>>()?;
        if gate != &Expr::one() {
            let values = self.values(gate)?;
            for v in &mut cols[1 + logs.len()..] {
                for (a, g) in v.iter_mut().zip(&values) {
                    *a *= g;
                }
            }
        }
        let mut carrier = Expr::one();
        let mut parts = Vec::new();
        let mut shift = 0.;
        let mut rhs = self.log.clone();
        for (i, &j) in self.live.iter().enumerate() {
            let weight = self.z[j].abs();
            if weight < 1. {
                rhs[i] *= weight;
                for col in &mut cols {
                    col[i] *= weight;
                }
            }
        }
        let mut coeff = fit(&cols, &rhs)?;
        if coeff.iter().any(|&(j, _)| j > 0 && j <= logs.len()) {
            let mut ids = Vec::new();
            for (j, a) in coeff {
                if j > 0 && j <= logs.len() {
                    if (a - a.round()).abs() > 1e-6 || a.abs() > 12. {
                        return None;
                    }
                    carrier = carrier * Expr::sym(logs[j - 1]).powi(a.round() as i64);
                    axpy(-a.round(), &cols[j], &mut rhs);
                } else {
                    ids.push(j);
                }
            }
            let active: Vec<_> = ids.iter().map(|&j| std::mem::take(&mut cols[j])).collect();
            coeff = fit(&active, &rhs)?.into_iter().map(|(i, a)| (ids[i], a)).collect();
        }
        for (j, a) in coeff {
            if j == 0 {
                shift = a;
            } else {
                parts.push(number(a) * &terms[j]);
            }
        }
        if parts.is_empty() {
            return None;
        }
        let mut exponent = gate * Expr::sum(parts);
        if shift.abs() < 20. {
            carrier = number(shift.exp()) * carrier;
        } else {
            exponent = number(shift) + exponent;
        }
        self.accept(carrier, exponent)
    }
}

fn collinear(a: &[f64], b: &[f64]) -> bool {
    let (u, v) = (a[0], b[0]);
    let close = |i: usize| {
        let (p, q) = (u * b[i], v * a[i]);
        (p - q).abs() <= 1e-6 * (p.abs() + q.abs())
    };
    (1..K).all(close)
}

impl Panel<'_> {
    fn pairs(&self) -> Option<Expr> {
        let d = self.cols.dimension();
        let n = self.live.len().min(3 * d + 2 + K + 1);
        if n < 2 * d + 2 + K + 1 {
            return None;
        }
        let words = Mat::from_fn(n, self.powers.rows(), |i, j| self.powers[(j, i)]);
        let mut next = vec![0; words.cols()];
        let mut heads = [usize::MAX; 2048];
        let mut attempts = 0;
        let mut background = vec![Expr::one()];
        let mut logs = Vec::new();
        if n > 3 * d + 2 + K {
            for j in 0..d {
                if !self.cols.col(j).contains(&0.) {
                    logs.push(j);
                    background.push(Expr::sym(j).abs().log());
                }
            }
        }
        background.extend(Expr::inputs(d));
        let fixed: Vec<_> = background.iter().map(|e| self.values(e)).collect::<Option<_>>()?;
        for (r, root) in self.roots.iter().enumerate() {
            if r != 0 && self.cols.col(r - 1).iter().any(|v| *v < 0.) {
                continue;
            }
            background.truncate(fixed.len());
            if r != 0 {
                background.extend((0..=d).map(|j| &root.expr * self.word(j)));
            }
            let p = background.len();
            let basis = Mat::from_fn(n, p + 1, |i, j| {
                if j == p {
                    self.log[i]
                } else if j < fixed.len() {
                    fixed[j][i]
                } else {
                    root.v[i] * self.powers[(j - fixed.len(), i)]
                }
            });
            let (q, tri) = qr_complete(&basis);
            if tri[(p, p)].abs() < 1e-8 * max_abs(&self.log)
                && let Some(law) = self.direct(&background, &logs, &Expr::one())
            {
                return Some(law);
            }
            let tests = Mat::from_fn(self.waves.len() * (K + 1), n, |j, i| q[(i, p + j % (K + 1))] * root.v[i] * self.waves[j / (K + 1)].v[i]);
            let signatures = tests.matmul(&words);
            for (w, wave) in self.waves.iter().enumerate() {
                heads.fill(usize::MAX);
                let at = w * (K + 1);
                let ray = |j| -> [f64; K] { std::array::from_fn(|k| signatures[(at + 1 + k, j)]) };
                for j in (if w == 0 { d + 1 } else { 0 })..words.cols() {
                    let a = ray(j);
                    let along = signatures[(at, j)];
                    let single = max_abs(&a) <= 1e-8 * along.abs() && along != 0.;
                    let key = (a[0] * a[1].signum() / (a[0].abs() + a[1].abs()) * 1e5).round() as i32;
                    let bucket = |k: i32| (k as usize) & (heads.len() - 1);
                    let mut other = None;
                    if !single {
                        for k in key - 1..=key + 1 {
                            let mut h = heads[bucket(k)];
                            while h != usize::MAX {
                                if collinear(&a, &ray(h)) {
                                    other = Some(h);
                                    break;
                                }
                                h = next[h];
                            }
                        }
                    }
                    if single || other.is_some() {
                        attempts += 1;
                        if attempts > 12 {
                            return None;
                        }
                        let gate = &root.expr * &wave.expr;
                        let mut terms = background.clone();
                        terms.push(&gate * self.word(j));
                        if let Some(h) = other {
                            terms.push(&gate * self.word(h));
                        }
                        if let Some(law) = self.direct(&terms, &logs, &Expr::one()) {
                            return Some(law);
                        }
                    }
                    let slot = bucket(key);
                    next[j] = heads[slot];
                    heads[slot] = j;
                }
            }
        }
        None
    }
}

struct Quotients {
    low: Mat,
    tests: Mat,
    width: usize,
    first: usize,
    expanded: bool,
}

impl Quotients {
    fn new(panel: &Panel<'_>) -> Self {
        let d = panel.cols.dimension();
        let expanded = panel.live.len() >= panel.end[2] + d + 1 + K;
        let width = panel.end[if expanded { 2 } else { 1 }];
        let first = panel.end[1];
        let m = if expanded { d + 1 } else { 1 };
        let n = width + m + K;
        let (q, _) = qr_complete(&Mat::from_fn(n, width, |i, j| panel.powers[(j, i)]));
        let low = Mat::from_fn(m + K, n, |j, i| q[(i, width + j)]);
        let mut tests = Mat::zeros(K * (panel.end[3] - first), m + K);
        for h in first..panel.end[3] {
            let skip = usize::from(expanded && h < width);
            let b = Mat::from_fn(n, m - skip, |i, j| panel.powers[(h, i)] * panel.powers[(j + skip, i)]);
            let (q, _) = qr_complete(&low.matmul(&b));
            for k in 0..K {
                for j in 0..m + K {
                    tests[((h - first) * K + k, j)] = q[(j, m + k)];
                }
            }
        }
        Self { low, tests, width, first, expanded }
    }
}

impl Panel<'_> {
    fn gate_score(&self, (r, w, axis): (usize, usize, usize), temp: &mut [f64]) -> f64 {
        let mut peak: f64 = 0.;
        for (i, t) in temp.iter_mut().enumerate() {
            let g = self.roots[r].v[i] * self.waves[w].v[i] * self.powers[(axis, i)];
            *t = g * g;
            peak = peak.max(*t);
        }
        if peak == 0. || !peak.is_finite() {
            return f64::INFINITY;
        }
        let (mut sum, mut mean, mut det) = (0., 0., 1.);
        for (t, &l) in temp.iter_mut().zip(&self.log) {
            let var = *t / peak + 0.002;
            det *= var;
            *t = var.recip();
            sum += *t;
            mean += *t * l;
        }
        let center = mean / sum;
        let loss: f64 = temp.iter().zip(&self.log).map(|(w, l)| w * (l - center).powi(2)).sum();
        loss.ln() + det.ln() / temp.len() as f64
    }

    fn products(&self, same_sign: bool) -> Option<Expr> {
        let d = self.cols.dimension();
        let mut shifts = Vec::new();
        if same_sign {
            shifts.push((Vec::new(), self.log.clone()));
        }
        let at = |j, i| if j == 0 { 1. } else { self.cols.col(j - 1)[i] };
        for a in 0..=d {
            for b in 0..=d {
                if a == b || (a != 0 && self.cols.col(a - 1).contains(&0.)) || (b != 0 && self.cols.col(b - 1).contains(&0.)) {
                    continue;
                }
                let flipped = |i| (at(a, i) < 0.) ^ (at(b, i) < 0.) ^ (self.z[i] < 0.);
                let first = flipped(self.live[0]);
                if self.live.iter().all(|&i| flipped(i) == first) {
                    let logs = [a, b].into_iter().filter(|j| *j != 0).map(|j| j - 1).collect();
                    let rhs = self.live.iter().zip(&self.log).map(|(&i, &l)| l - at(a, i).abs().ln() + at(b, i).abs().ln()).collect();
                    shifts.push((logs, rhs));
                }
            }
        }
        if shifts.is_empty() {
            return None;
        }
        let q = Quotients::new(self);
        let n = q.low.cols();
        let mut factors = vec![Feature { expr: Expr::one(), v: vec![1.; n] }];
        if !q.expanded {
            for j in 0..d {
                for k in 0..=j {
                    for sign in [1., -1.] {
                        let a = self.cols.col(j);
                        let b = |i| if k == j { 1. } else { self.cols.col(k)[i] };
                        let expr = Expr::sym(j) + number(sign) * if k == j { Expr::one() } else { Expr::sym(k) };
                        factors.push(Feature { expr, v: self.live[..n].iter().map(|&i| a[i] + sign * b(i)).collect() });
                    }
                }
            }
        }
        let mut base = Vec::new();
        for (r, _) in self.roots.iter().enumerate() {
            if r != 0 && self.cols.col(r - 1).iter().any(|v| *v < 0.) {
                continue;
            }
            for w in 0..self.waves.len() {
                let limit = if d <= 4 && same_sign { self.end[2] } else { d + 1 };
                for axis in 0..limit {
                    base.push((r, w, axis));
                }
            }
        }
        let mut gates = Vec::new();
        if same_sign && q.expanded {
            gates.extend(base.iter().map(|&g| (g, 0)));
        }
        let start = usize::from(same_sign);
        if !q.expanded || shifts.len() > start {
            let mut temp = vec![0.; self.log.len().min(64)];
            let mut ranked: Vec<_> = base.iter().map(|&g| (self.gate_score(g, &mut temp), g)).collect();
            ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let budget = if q.expanded { 640 } else { 3600 / factors.len() };
            if same_sign && !q.expanded {
                let keep = if shifts.len() == 1 { budget } else { 3 * budget / 4 };
                gates.extend(ranked.iter().take(keep).map(|&(_, g)| (g, 0)));
            }
            let remaining = if q.expanded { budget } else { budget - gates.len() };
            let translated = ranked.iter().flat_map(|&(_, g)| (start..shifts.len()).map(move |s| (g, s)));
            gates.extend(translated.take(remaining));
        }
        let sieve = Mat::from_fn(2 * (self.end[3] - q.first), q.tests.cols(), |j, i| q.tests[(K * (j / 2) + j % 2, i)]);
        let mut attempts = 0;
        let mut readings = Mat::zeros(n, gates.len() * 2);
        let mut floors = vec![0.; gates.len()];
        for (f, factor) in factors.iter().enumerate() {
            for (j, &((r, w, axis), s)) in gates.iter().enumerate() {
                let mut peak: f64 = 0.;
                for i in 0..n {
                    let g = self.roots[r].v[i] * self.waves[w].v[i] * self.powers[(axis, i)] * factor.v[i];
                    if g.abs() < 1e-100 || !g.is_finite() {
                        readings[(0, 2 * j)] = 0.;
                        break;
                    }
                    readings[(i, 2 * j)] = g.recip();
                    readings[(i, 2 * j + 1)] = shifts[s].1[i] * readings[(i, 2 * j)];
                    peak = peak.max(readings[(i, 2 * j + 1)].abs());
                }
                floors[j] = 1e-9 * peak;
            }
            let low = q.low.matmul(&readings);
            let b = sieve.matmul(&low);
            for h in q.first..self.end[3] {
                let t = b.row(2 * (h - q.first));
                let u = b.row(2 * (h - q.first) + 1);
                let contrast = |k, c| q.tests.row(K * (h - q.first) + k).iter().enumerate().map(|(i, a)| a * low[(i, c)]).sum::<f64>();
                for (j, &((r, w, axis), s)) in gates.iter().enumerate() {
                    let c = 2 * j;
                    if readings[(0, c)] == 0. {
                        continue;
                    }
                    let unit = (r, w, axis, f) == (0, 0, 0, 0);
                    let zero = t[c + 1].abs() <= floors[j] && u[c + 1].abs() <= floors[j];
                    if zero {
                        if (2..K).any(|k| contrast(k, c + 1).abs() > floors[j]) {
                            continue;
                        }
                    } else {
                        let (x, y) = (t[c] * u[c + 1], t[c + 1] * u[c]);
                        if unit || (x - y).abs() > 1e-6 * (x.abs() + y.abs()) {
                            continue;
                        }
                        let a = [t[c], u[c], contrast(2, c), contrast(3, c)];
                        let v = [t[c + 1], u[c + 1], contrast(2, c + 1), contrast(3, c + 1)];
                        if !collinear(&a, &v) {
                            continue;
                        }
                    }
                    attempts += 1;
                    if attempts > 12 {
                        return None;
                    }
                    let gate = &self.roots[r].expr * &self.waves[w].expr * self.word(axis) * &factor.expr;
                    let mut terms = vec![Expr::one()];
                    let logs = &shifts[s].0;
                    terms.extend(logs.iter().map(|&i| Expr::sym(i).abs().log()));
                    terms.extend((usize::from(unit)..q.width).map(|j| self.word(j)));
                    let high = self.word(h);
                    let skip = usize::from(h < q.width);
                    let m = if q.expanded { d + 1 } else { 1 };
                    terms.extend((skip..m).map(|j| &high * self.word(j)));
                    if let Some(law) = self.direct(&terms, logs, &gate) {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}

impl Panel<'_> {
    fn read_ratio(&self, bank: &[Feature], extra: Option<&Feature>) -> Option<Expr> {
        let terms: Vec<_> = bank.iter().chain(extra).collect();
        let p = terms.len();
        let mut cols: Vec<_> = terms.iter().map(|v| v.v.clone()).collect();
        cols.extend(terms.iter().map(|a| a.v.iter().zip(&self.log).map(|(v, l)| v * l).collect()));
        let scales: Vec<_> = cols.iter().map(|c| max_abs(c)).collect();
        // The inverse needs only the last pivot, not the explicit Q and R.
        let design = Mat::from_fn(2 * p, self.log.len(), |j, i| cols[j][i] / scales[j]);
        if !design.is_finite() {
            return None;
        }
        let pivot = *QrFactor::pivoted_rows(&design).perm().last()?;
        let rhs = cols.swap_remove(pivot);
        let mut c = fit(&cols, &rhs)?;
        for (j, _) in &mut c {
            if *j == pivot {
                *j = 2 * p - 1;
            }
        }
        c.push((pivot, -1.));
        let mut num = Vec::new();
        let mut den = Vec::new();
        for (j, v) in c {
            if j < p {
                num.push(number(v) * &terms[j].expr);
            } else {
                den.push(number(-v) * &terms[j - p].expr);
            }
        }
        if num.is_empty() || den.is_empty() {
            return None;
        }
        self.accept(Expr::one(), Expr::sum(num) / Expr::sum(den))
    }

    fn inverse(&self) -> Option<Expr> {
        let d = self.cols.dimension();
        let n = self.log.len();
        let capacity = (n - K) / 2;
        if capacity < 2 * d + 1 {
            return None;
        }
        let mut terms: Vec<_> = (0..=d).map(|j| self.word(j)).collect();
        terms.extend(self.roots[1..].iter().map(|v| v.expr.clone()));
        terms.extend(Expr::inputs(d).iter().map(|x| x.powi(2)));
        terms.extend(Expr::inputs(d).iter().map(|x| x.exp()));
        for j in 0..d {
            for k in 0..j {
                terms.push(Expr::sym(j) * Expr::sym(k));
            }
        }
        let mut bank = Vec::new();
        let mut extra = Vec::new();
        for expr in terms {
            let Some(v) = self.values(&expr) else { continue };
            if max_abs(&v) == 0. || max_abs(&v) > 1e100 {
                continue;
            }
            if bank.len() < capacity {
                bank.push(Feature { expr, v });
            } else {
                extra.push(expr);
            }
        }
        let p = bank.len();
        let a = Mat::from_fn(n, 2 * p, |i, j| bank[j % p].v[i] * if j < p { 1. } else { self.log[i] });
        let scales = a.col_norms();
        let scaled = Mat::from_fn(n, 2 * p, |i, j| a[(i, j)] / scales[j]);
        if !scaled.is_finite() {
            return None;
        }
        let (q, r) = qr_complete(&scaled);
        if (p..2 * p).any(|j| r[(j, j)].abs() < 1e-7)
            && let Some(law) = self.read_ratio(&bank, None)
        {
            return Some(law);
        }
        let tests = Mat::from_fn(K, n, |j, i| q[(i, 2 * p + j)]);
        let linked = Mat::from_fn(K, n, |j, i| tests[(j, i)] * self.log[i]);
        for j in 0..d {
            let x = Expr::sym(j);
            extra.extend([x.powi(3), x.powi(4), x.powi(-1), x.sin(), x.cos(), (-&x).exp(), x.powi(2).exp(), (-x.powi(2)).exp()]);
            for k in 0..d {
                extra.push(&x * &self.roots[k + 1].expr);
                extra.push((&x * Expr::sym(k).powi(2)).exp());
                if k < j {
                    let y = Expr::sym(k);
                    extra.extend([(&x * &y).exp(), (-&x * &y).exp(), (&x + &y).abs().sqrt(), (&x - &y).abs().sqrt(), (&x * &y).abs().sqrt()]);
                }
            }
        }
        let mut attempts = 0;
        for expr in extra {
            let Some(v) = self.values(&expr) else { continue };
            let a: [f64; K] = std::array::from_fn(|i| dot(tests.row(i), &v));
            let b: [f64; K] = std::array::from_fn(|i| dot(linked.row(i), &v));
            if collinear(&a, &b) || max_abs(&b) <= 1e-9 * max_abs(&v) * max_abs(&self.log) {
                attempts += 1;
                if attempts > 6 {
                    return None;
                }
                if let Some(law) = self.read_ratio(&bank, Some(&Feature { expr, v })) {
                    return Some(law);
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, z: &[f64]) -> Option<Expr> {
    let panel = Panel::new(x, z)?;
    let same_sign = panel.live.iter().all(|&i| z[i].is_sign_negative() == z[panel.live[0]].is_sign_negative());
    if let Some(law) = panel.pairs() {
        return Some(law);
    }
    panel.products(same_sign).or_else(|| if same_sign { panel.inverse() } else { None })
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn panel(seed: u64, radius: f64) -> Mat {
        let mut x = Mat::from_vec(112, 7, Generator::new(seed).uniform_vec(-1., 1., 784));
        for i in 0..x.rows() {
            for j in 0..x.cols() {
                let t = radius * x[(i, j)];
                x[(i, j)] = if j == 2 || j == 4 { 1.65 + 0.7 * t } else { t };
            }
        }
        x
    }

    fn extrapolate(law: &str, panel: &Mat, z: &[f64]) {
        let got = propose(panel, z).unwrap_or_else(|| panic!("no solution for {law}"));
        let fresh = Columns::new(&self::panel(41123, 1.93));
        let expected = fresh.eval(&parse(law).unwrap());
        let predicted = fresh.eval(&got);
        assert!(predicted.iter().zip(expected).all(|(p, y)| (p - y).abs() <= 4e-11 * y.abs()), "{law} recovered as {got}");
    }

    #[test]
    fn dense_product_lifts_and_shared_wave_pairs() {
        let x = panel(71713, 1.7);
        let cols = Columns::new(&x);
        for law in [
            "-1.3179*exp(x1*sqrt(x4)*(x3-0.72417*x5)*(3.1731*x0*x5**2-2.9713*x6+1.3482*x1)*cos(x2**2))",
            "1.0369*x1/x2*exp(sqrt(x4)*(x0*(2.14237*x1*x3*x5-0.37843*x5)*sin(x6)-2.1341*x5+x2)+1.2382*x3)",
            "0.823751*exp((0.05281*x0+1.2514*x1)/(11.3147+0.73451*x5*x3+0.38139*sqrt(x4)+1.5732*exp(x2)))",
            "exp(x1/(11.3147+0.73451*x5*x3+0.38139*sqrt(x2)+1.5732*exp(x0*x4**2)))",
            "1.3501*x2/x4*exp(x1*sqrt(x4)*(x3-0.72417*x5)*(3.1731*x0*x5**2-2.9713*x6+1.3482*x1)*cos(x2**2))",
        ] {
            let mut z = cols.eval(&parse(law).unwrap());
            for (i, t) in z.iter_mut().enumerate() {
                let trend = 63.251 * x[(i, 4)] - 81.931 * x[(i, 1)];
                *t = (*t + trend) - trend;
            }
            extrapolate(law, &x, &z);
        }
    }

    #[test]
    fn a_short_resolved_panel_uses_the_smaller_quotient() {
        let mut x = panel(641, 1.3);
        for i in 0..88 {
            x[(i, 0)] += 42.;
            x[(i, 6)] *= 0.2;
        }
        let law = "1.4373*exp(-x0*(x2+x4)*(1.2197*x3*x5**2-0.7912*x1+7.437)*cos(x6**2))";
        let mut z = Columns::new(&x).eval(&parse(law).unwrap());
        for t in &mut z {
            *t = (*t + 103.731) - 103.731;
        }
        assert!(z[..88].iter().all(|t| *t == 0.));
        extrapolate(law, &x, &z);
    }

    #[test]
    fn a_lost_row_still_has_a_signed_forward_constraint() {
        let x = panel(7113, 1.7);
        let law = "exp(4.2917*x4*(x1+x2)*(1.473*x3*x5**2-1.1892*x4+0.777*x0)*cos(x6**2))";
        let mut z = Columns::new(&x).eval(&parse(law).unwrap());
        let peak = z.iter().position(|v| *v > 1e8).unwrap();
        let lost = z.iter().position(|v| *v < 1e-14).unwrap();
        z[lost] = 0.;
        extrapolate(law, &x, &z);
        z[lost] = -3e-10;
        assert!(propose(&x, &z).is_none());
        z[lost] = 0.;
        z[peak] *= -1.;
        assert!(propose(&x, &z).is_none());
    }
}
