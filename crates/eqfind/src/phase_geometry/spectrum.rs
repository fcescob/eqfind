pub(super) const LANES: usize = 8;
pub(super) type Lanes = [f64; LANES];

#[derive(Clone, Copy)]
pub(super) struct Peak {
    pub rate: f64,
    pub phase: f64,
    pub strength: f64,
}

#[inline(always)]
pub(super) fn fused(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
pub(super) fn total(a: &Lanes) -> f64 {
    let q: [f64; 4] = std::array::from_fn(|l| a[l] + a[l + 4]);
    (q[0] + q[2]) + (q[1] + q[3])
}

#[inline(always)]
pub(super) fn product(a: &Lanes, b: &Lanes) -> f64 {
    let q: [f64; 4] = std::array::from_fn(|l| fused(a[l], b[l], a[l + 4] * b[l + 4]));
    (q[0] + q[2]) + (q[1] + q[3])
}

pub(super) fn groups<const N: usize>(rows: impl Iterator<Item = [f64; N]>, mut visit: impl FnMut(&[Lanes; N])) -> usize {
    let mut columns = [[0.; LANES]; N];
    let mut count = 0;
    for row in rows {
        for (column, v) in columns.iter_mut().zip(row) {
            column[count % LANES] = v;
        }
        count += 1;
        if count % LANES == 0 {
            visit(&columns);
        }
    }
    let rest = count % LANES;
    if rest != 0 {
        for column in &mut columns {
            column[rest..].fill(0.);
        }
        visit(&columns);
    }
    count
}

#[inline(always)]
pub(super) fn sin_cos(angles: &Lanes) -> (Lanes, Lanes) {
    let (mut s, mut c) = ([0.; LANES], [0.; LANES]);
    for ((s, c), t) in s.iter_mut().zip(&mut c).zip(angles) {
        (*s, *c) = t.sin_cos();
    }
    (s, c)
}

pub(super) struct Rotor {
    s: Lanes,
    c: Lanes,
    pub sin: Lanes,
    pub cos: Lanes,
}

impl Rotor {
    #[inline(always)]
    pub fn new(angles: &Lanes) -> Self {
        let (s, c) = sin_cos(angles);
        Self { s, c, sin: [0.; LANES], cos: [1.; LANES] }
    }

    #[inline(always)]
    pub fn turn(&mut self) {
        (self.sin, self.cos) = rotate(&self.sin, &self.cos, &self.s, &self.c);
    }

    #[inline(always)]
    fn ahead(&self, mut k: usize) -> (Lanes, Lanes) {
        let (mut s, mut c) = ([0.; LANES], [1.; LANES]);
        let (mut u, mut v) = (self.s, self.c);
        while k != 0 {
            if k % 2 == 1 {
                (s, c) = rotate(&s, &c, &u, &v);
            }
            (u, v) = rotate(&u, &v, &u, &v);
            k /= 2;
        }
        (s, c)
    }
}

#[inline(always)]
fn rotate(sa: &Lanes, ca: &Lanes, sb: &Lanes, cb: &Lanes) -> (Lanes, Lanes) {
    let s = std::array::from_fn(|l| fused(sa[l], cb[l], ca[l] * sb[l]));
    let c = std::array::from_fn(|l| fused(ca[l], cb[l], -(sa[l] * sb[l])));
    (s, c)
}

pub(super) type Bin = [[f64; 2]; 4];
pub(super) const EMPTY: Bin = [[0.; 2]; 4];

pub(super) fn totals(bin: &Bin) -> [f64; 4] {
    bin.map(|p| p[0] + p[1])
}

#[inline(always)]
pub(super) fn accumulate(sum: &[f64; 2], a: &Lanes, b: &Lanes) -> [f64; 2] {
    let p: [f64; 2] = std::array::from_fn(|l| fused(a[l], b[l], sum[l]));
    let p: [f64; 2] = std::array::from_fn(|l| fused(a[l + 2], b[l + 2], p[l]));
    let q: [f64; 2] = std::array::from_fn(|l| a[l + 4] * b[l + 4]);
    let q: [f64; 2] = std::array::from_fn(|l| fused(a[l + 6], b[l + 6], q[l]));
    std::array::from_fn(|l| p[l] + q[l])
}

#[inline(always)]
fn gather(sums: &mut [Bin], a: &Lanes, b: &Lanes, mut turn: Rotor) {
    for z in sums {
        let (h, v) = (&turn.sin, &turn.cos);
        *z = [accumulate(&z[0], a, v), accumulate(&z[1], b, h), accumulate(&z[2], b, v), accumulate(&z[3], a, h)];
        turn.turn();
    }
}

pub(super) fn transform(sums: &mut [Bin], rows: impl Iterator<Item = (f64, f64, f64)>) -> usize {
    groups(rows.map(|(t, a, b)| [t, a, b]), |[t, a, b]| gather(sums, a, b, Rotor::new(t)))
}

pub(super) struct Real<S> {
    sums: S,
    center: usize,
    pub count: usize,
}

impl<S: AsRef<[Bin]> + AsMut<[Bin]>> Real<S> {
    pub fn new(mut sums: S, bins: usize, rows: impl Iterator<Item = (f64, f64)>) -> Self {
        let center = bins / 2;
        let head = &mut sums.as_mut()[..=center];
        let count = groups(rows.map(|(t, z)| [t, z]), |[t, z]| {
            let turn = Rotor::new(t);
            let (s, c) = turn.ahead(center);
            let a = std::array::from_fn(|l| z[l] * c[l]);
            let b = std::array::from_fn(|l| z[l] * s[l]);
            gather(head, &a, &b, turn);
        });
        Self { sums, center, count }
    }

    #[inline(always)]
    pub fn bin(&self, k: usize) -> (f64, f64) {
        let [a, b, c, h] = totals(&self.sums.as_ref()[k.abs_diff(self.center)]);
        if k >= self.center { (a - b, c + h) } else { (a + b, c - h) }
    }
}

pub(super) fn trace(last: usize, rows: impl Iterator<Item = (f64, f64)>) -> Real<Vec<Bin>> {
    Real::new(vec![EMPTY; last / 2 + 2], last + 1, rows)
}

pub(super) fn strongest<const BINS: usize>(step: f64, first: usize, samples: impl Iterator<Item = (f64, f64, f64)>) -> Option<Peak> {
    let mut sums = [EMPTY; BINS];
    let count = transform(&mut sums, samples.map(|(x, a, b)| (step * x, a, b)));
    let mut best = 0.;
    let mut winner = None;
    for (i, bin) in sums.iter().enumerate().skip(first) {
        let [a, b, c, h] = totals(bin);
        for sign in [1., -1.] {
            let (re, im) = (a + sign * b, c - sign * h);
            let score = re * re + im * im;
            if score > best {
                best = score;
                winner = Some((sign * i as f64 * step, re, im));
            }
        }
    }
    let (rate, re, im) = winner?;
    Some(Peak { rate, phase: im.atan2(re), strength: best.sqrt() / count as f64 })
}

pub(super) fn strongest_real<const BINS: usize>(step: f64, first: usize, samples: impl Iterator<Item = (f64, f64)>) -> Option<Peak> {
    let trace = Real::new([EMPTY; BINS], BINS, samples.map(|(x, z)| (step * x, z)));
    let mut best = 0.;
    let mut winner = None;
    for i in first..BINS {
        let (re, im) = trace.bin(i);
        let score = re * re + im * im;
        if score > best {
            best = score;
            winner = Some((i as f64 * step, re, -im));
        }
    }
    let (rate, re, im) = winner?;
    Some(Peak { rate, phase: im.atan2(re), strength: best.sqrt() / trace.count as f64 })
}
