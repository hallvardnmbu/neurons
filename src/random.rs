// Copyright (C) 2024 Hallvard Høyland Lavik

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static SEED_COUNTER: AtomicU64 = AtomicU64::new(1);

/// A linear congruential generator. [Source.](https://en.wikipedia.org/wiki/Linear_congruential_generator)
///
/// # Formula
///
/// * `X_{n+1} = (multiplier * X_n + increment) % modulus`
/// * `value = (X_{n+1} / (modulus - 1)) * (min - max) + min`
///
/// # Attributes
///
/// * `seed` - The initial value.
/// * `modulus` - The modulus.
/// * `multiplier` - The multiplier.
/// * `increment` - The increment.
/// * `current` - The current value.
pub struct Generator {
    modulus: u64,
    multiplier: u64,
    increment: u64,

    current: u64,
}

impl Generator {
    /// Creates a new linear congruential generator using C++11's `minstd_rand` parameters.
    ///
    /// # Arguments
    ///
    /// * `seed` - The initial value.
    /// * `modulus` - The modulus.
    /// * `multiplier` - The multiplier.
    /// * `increment` - The increment.
    /// * `current` - The current value.
    ///
    /// # Returns
    ///
    /// A new linear congruential generator.
    pub fn create(seed: u64) -> Self {
        Self {
            modulus: 2u64.pow(31) - 1,
            multiplier: 48271,
            increment: 0,
            current: seed,
        }
    }

    /// Creates a new linear congruential generator seeded dynamically from the
    /// current system time and a monotonic atomic counter, guaranteed non-zero
    /// modulo `2^31 - 1`.
    pub fn seeded() -> Self {
        const MODULUS: u64 = (1u64 << 31) - 1;
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos() as u64;
        let count = SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
        let seed = ((nanos.wrapping_add(count.wrapping_mul(0x9E3779B9))) % (MODULUS - 1)) + 1;
        Self::create(seed)
    }

    /// Generates the next random number.
    ///
    /// # Formula
    ///
    /// * `X_{n+1} = (aX_n + c) mod m`
    /// * `value = X_{n+1} / (m - 1) * (min - max) + min`
    ///
    /// # Returns
    ///
    /// The next random number (`value`).
    pub fn generate(&mut self, min: f32, max: f32) -> f32 {
        self.current = (self.multiplier * self.current + self.increment) % self.modulus;

        (self.current as f32 / (self.modulus - 1) as f32) * (max - min) + min
    }

    /// Shuffles the given values inplace.
    ///
    /// # Arguments
    ///
    /// * `values` - The values to shuffle.
    ///
    /// # Example
    ///
    /// ```
    /// use neurons::random;
    ///
    /// let mut generator = random::Generator::create(12345);
    /// let mut values = vec![1, 2, 3, 4, 5];
    /// generator.shuffle(&mut values);
    /// println!("{:?}", values);
    /// ```
    pub fn shuffle(&mut self, values: &mut Vec<usize>) {
        for i in 0..values.len() {
            let j = (self.generate(0.0, values.len() as f32) as usize).min(values.len() - 1);
            values.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_seeded_generator_distinct_and_nonzero() {
        let mut g1 = Generator::seeded();
        let mut g2 = Generator::seeded();
        assert!(g1.current > 0 && g1.current < g1.modulus);
        assert!(g2.current > 0 && g2.current < g2.modulus);
        assert_ne!(g1.current, g2.current);

        let v1 = g1.generate(0.0, 1.0);
        let v2 = g2.generate(0.0, 1.0);
        assert!(v1 > 0.0);
        assert!(v2 > 0.0);
        assert_ne!(v1, v2);
    }
}
