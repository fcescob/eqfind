const NARROW_LIMIT: usize = 896;

pub fn ddot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "ddot operands differ in length");
    let n = x.len();
    if n < 4 {
        let mut sum = 0.;
        for (a, b) in x.iter().zip(y) {
            sum += a * b;
        }
        sum
    } else if n <= NARROW_LIMIT {
        narrow(x, y)
    } else {
        wide(x, y)
    }
}

fn narrow(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    let odd = n % 2 == 1;
    let main = if odd { (n - 1) / 2 } else { n / 2 - 1 };
    let mut total = [0f64; 2];
    for (lane, out) in total.iter_mut().enumerate() {
        let at = |t: usize| (x[2 * t + lane], y[2 * t + lane]);
        let fused = |t: usize, acc: f64| {
            let (p, q) = at(t);
            p.mul_add(q, acc)
        };
        let last = match (odd, lane) {
            (true, 0) => 0.,
            (true, _) => x[n - 1] * y[n - 1],
            (false, _) => x[n - 2 + lane] * y[n - 2 + lane],
        };
        let (mut a, mut b, mut c, mut d) = (at(0).0 * at(0).1, 0., 0., last);
        let mut t = 1;
        while t + 4 <= main {
            b = fused(t, b);
            c = fused(t + 1, c);
            a = fused(t + 2, a);
            d = fused(t + 3, d);
            t += 4;
        }
        let mut sums = [a + b, c + d];
        let mut turn = 0;
        while t < main {
            sums[turn] = fused(t, sums[turn]);
            turn ^= 1;
            t += 1;
        }
        *out = sums[0] + sums[1];
    }
    total[0] + total[1]
}

fn wide(x: &[f64], y: &[f64]) -> f64 {
    const LANES: usize = 8;
    const ACCUMULATORS: usize = 32;
    let n = x.len();
    let whole = n / LANES;
    let blocked = whole / 8 * 8;
    let vectors = whole + usize::from(!n.is_multiple_of(LANES));
    let mut acc = [[0f64; LANES]; ACCUMULATORS];
    let mut feed = |t: usize, slot: usize| {
        let start = LANES * t;
        let end = (start + LANES).min(n);
        for (lane, i) in (start..end).enumerate() {
            acc[slot][lane] = x[i].mul_add(y[i], acc[slot][lane]);
        }
    };
    for t in 0..blocked {
        feed(t, t % ACCUMULATORS);
    }
    for (slot, t) in (blocked..vectors).enumerate() {
        feed(t, slot);
    }
    let mut lanes = [0f64; LANES];
    for (lane, out) in lanes.iter_mut().enumerate() {
        let mut fold = [0f64; 8];
        for (j, value) in fold.iter_mut().enumerate() {
            *value = (acc[j][lane] + acc[j + 16][lane]) + (acc[j + 8][lane] + acc[j + 24][lane]);
        }
        *out = ((fold[0] + fold[1]) + (fold[2] + fold[3])) + ((fold[4] + fold[5]) + (fold[6] + fold[7]));
    }
    ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
}

pub fn norm(v: &[f64]) -> f64 {
    ddot(v, v).sqrt()
}
