pub fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    if k > n {
        return out;
    }
    let mut idx: Vec<usize> = (0..k).collect();
    loop {
        out.push(idx.clone());
        let Some(i) = (0..k).rev().find(|&i| idx[i] != i + n - k) else { return out };
        idx[i] += 1;
        for j in i + 1..k {
            idx[j] = idx[j - 1] + 1;
        }
    }
}

pub fn combinations_with_replacement(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    if n == 0 && k > 0 {
        return out;
    }
    let mut idx = vec![0; k];
    loop {
        out.push(idx.clone());
        let Some(i) = (0..k).rev().find(|&i| idx[i] != n - 1) else { return out };
        let v = idx[i] + 1;
        idx[i..].fill(v);
    }
}

pub fn product<T: Copy>(items: &[T], repeat: usize) -> Vec<Vec<T>> {
    let mut out = vec![Vec::with_capacity(repeat)];
    for _ in 0..repeat {
        out = out.into_iter().flat_map(|prefix| items.iter().map(move |&x| [prefix.as_slice(), &[x]].concat())).collect();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orders_match_itertools() {
        assert_eq!(combinations(4, 2), [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]);
        assert_eq!(combinations(3, 0), [Vec::<usize>::new()]);
        assert!(combinations(2, 3).is_empty());
        assert_eq!(combinations_with_replacement(2, 3), [[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1]]);
        assert_eq!(combinations_with_replacement(3, 0), [Vec::<usize>::new()]);
        assert_eq!(product(&[1, -1], 2), [[1, 1], [1, -1], [-1, 1], [-1, -1]]);
        assert_eq!(product(&[0u8], 0), [Vec::<u8>::new()]);
    }
}
