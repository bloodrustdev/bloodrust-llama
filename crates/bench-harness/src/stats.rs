/// Summary statistics for repeated benchmark samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleStats {
    pub median: f64,
    pub p95: f64,
}

/// Return the median of `samples`. The slice must not be empty.
pub fn median(samples: &[f64]) -> f64 {
    assert!(!samples.is_empty());
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    }
}

/// Return the p95 (95th percentile, nearest-rank) of `samples`.
pub fn p95(samples: &[f64]) -> f64 {
    assert!(!samples.is_empty());
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let idx = ((sorted.len() as f64) * 0.95).ceil() as usize;
    let idx = idx.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

pub fn summarize(samples: &[f64]) -> SampleStats {
    SampleStats {
        median: median(samples),
        p95: p95(samples),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_odd() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
    }

    #[test]
    fn median_even() {
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
    }

    #[test]
    fn p95_single() {
        assert_eq!(p95(&[42.0]), 42.0);
    }
}
