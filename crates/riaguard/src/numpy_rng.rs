// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! NumPy's default `Generator`: `SeedSequence` plus `PCG64` plus the double
//! ziggurat samplers from NumPy 2.5.5.
//!
//! `synthetic_prices` and `synthetic_ticks` draw in the same order as
//! `src/riaguard/data.py`, so the same seed produces the same series.
//! `assert_causal` draws its cut indexes from this stream as well.

use crate::ziggurat_tables::{
    FE_DOUBLE, FI_DOUBLE, KE_DOUBLE, KI_DOUBLE, WE_DOUBLE, WI_DOUBLE, ZIGGURAT_EXP_R,
    ZIGGURAT_NOR_INV_R, ZIGGURAT_NOR_R,
};

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const PCG_MULT: u128 = (2549297995355413924u128 << 64) | 4865540595714422341u128;

/// NumPy `numpy.random.default_rng(seed)`.
pub struct NumpyRng {
    state: u128,
    inc: u128,
    has_u32: bool,
    cached_u32: u32,
}

impl NumpyRng {
    pub fn seed(seed: u64) -> Self {
        let words = generate_seed_u64s(&entropy_words(seed));
        let mut rng = Self {
            state: 0,
            inc: 1,
            has_u32: false,
            cached_u32: 0,
        };
        rng.set_seed(words);
        rng
    }

    fn set_seed(&mut self, words: [u64; 4]) {
        let initstate = ((words[0] as u128) << 64) | words[1] as u128;
        let initseq = ((words[2] as u128) << 64) | words[3] as u128;
        self.state = 0;
        self.inc = (initseq << 1) | 1;
        self.step();
        self.state = self.state.wrapping_add(initstate);
        self.step();
        self.has_u32 = false;
        self.cached_u32 = 0;
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    fn next_u64(&mut self) -> u64 {
        self.step();
        let high = (self.state >> 64) as u64;
        let low = self.state as u64;
        (high ^ low).rotate_right((high >> 58) as u32)
    }

    fn next_u32(&mut self) -> u32 {
        if self.has_u32 {
            self.has_u32 = false;
            return self.cached_u32;
        }
        let next = self.next_u64();
        self.has_u32 = true;
        self.cached_u32 = (next >> 32) as u32;
        next as u32
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }

    pub fn standard_normal(&mut self) -> f64 {
        loop {
            let mut r = self.next_u64();
            let idx = (r & 0xff) as usize;
            r >>= 8;
            let sign = (r & 1) == 1;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let mut x = rabs as f64 * WI_DOUBLE[idx];
            if sign {
                x = -x;
            }
            if rabs < KI_DOUBLE[idx] {
                return x;
            }
            if idx == 0 {
                loop {
                    let xx = -ZIGGURAT_NOR_INV_R * npy_log1p(-self.next_f64());
                    let yy = -npy_log1p(-self.next_f64());
                    if yy + yy > xx * xx {
                        return if ((rabs >> 8) & 1) == 1 {
                            -(ZIGGURAT_NOR_R + xx)
                        } else {
                            ZIGGURAT_NOR_R + xx
                        };
                    }
                }
            } else if ((FI_DOUBLE[idx - 1] - FI_DOUBLE[idx]) * self.next_f64() + FI_DOUBLE[idx])
                < (-0.5 * x * x).exp()
            {
                return x;
            }
        }
    }

    pub fn standard_exponential(&mut self) -> f64 {
        let mut ri = self.next_u64();
        ri >>= 3;
        let idx = (ri & 0xff) as usize;
        ri >>= 8;
        let x = ri as f64 * WE_DOUBLE[idx];
        if ri < KE_DOUBLE[idx] {
            return x;
        }
        self.exponential_unlikely(idx, x)
    }

    fn exponential_unlikely(&mut self, idx: usize, x: f64) -> f64 {
        if idx == 0 {
            ZIGGURAT_EXP_R - npy_log1p(-self.next_f64())
        } else if ((FE_DOUBLE[idx - 1] - FE_DOUBLE[idx]) * self.next_f64() + FE_DOUBLE[idx])
            < (-x).exp()
        {
            x
        } else {
            self.standard_exponential()
        }
    }

    pub fn exponential(&mut self, scale: f64) -> f64 {
        scale * self.standard_exponential()
    }

    pub fn normal(&mut self, loc: f64, scale: f64) -> f64 {
        loc + scale * self.standard_normal()
    }

    /// `Generator.integers(low, high)` with `high` exclusive, dtype int64, Lemire.
    pub fn integers(&mut self, low: i64, high: i64) -> i64 {
        if high <= low {
            return low;
        }
        let off = low as u64;
        let rng = (high as u64) - (low as u64) - 1;
        self.bounded_u64(off, rng) as i64
    }

    fn bounded_u64(&mut self, off: u64, rng: u64) -> u64 {
        if rng == 0 {
            off
        } else if rng <= 0xffff_ffff {
            if rng == 0xffff_ffff {
                off + self.next_u32() as u64
            } else {
                off + u64::from(self.lemire_u32(rng as u32))
            }
        } else if rng == u64::MAX {
            off.wrapping_add(self.next_u64())
        } else {
            off + self.lemire_u64(rng)
        }
    }

    fn lemire_u32(&mut self, rng: u32) -> u32 {
        let rng_excl = rng.wrapping_add(1);
        let mut x = self.next_u32();
        let mut m = u64::from(x).wrapping_mul(u64::from(rng_excl));
        let mut leftover = m as u32;
        if leftover < rng_excl {
            let threshold = u32::MAX.wrapping_sub(rng) % rng_excl;
            while leftover < threshold {
                x = self.next_u32();
                m = u64::from(x).wrapping_mul(u64::from(rng_excl));
                leftover = m as u32;
            }
        }
        (m >> 32) as u32
    }

    fn lemire_u64(&mut self, rng: u64) -> u64 {
        let rng_excl = rng.wrapping_add(1);
        loop {
            let x = self.next_u64();
            let (hi, lo) = mul_wide(x, rng_excl);
            if lo >= rng_excl {
                return hi;
            }
            let threshold = u64::MAX.wrapping_sub(rng) % rng_excl;
            if lo >= threshold {
                return hi;
            }
        }
    }
}

fn mul_wide(x: u64, y: u64) -> (u64, u64) {
    let p = (x as u128).wrapping_mul(y as u128);
    ((p >> 64) as u64, p as u64)
}

fn npy_log1p(x: f64) -> f64 {
    x.ln_1p()
}

fn entropy_words(seed: u64) -> Vec<u32> {
    if seed == 0 {
        return vec![0];
    }
    let mut n = seed;
    let mut words = Vec::new();
    while n > 0 {
        words.push(n as u32);
        n >>= 32;
    }
    words
}

fn hashmix(mut value: u32, hash_const: &mut u32) -> u32 {
    value ^= *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash_const);
    value ^= value >> 16;
    value
}

fn mix(x: u32, y: u32) -> u32 {
    let mut result = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    result ^= result >> 16;
    result
}

fn mix_entropy(entropy: &[u32]) -> [u32; 4] {
    let mut mixer = [0u32; 4];
    let mut hash_const = INIT_A;
    for i in 0..4 {
        let v = if i < entropy.len() { entropy[i] } else { 0 };
        mixer[i] = hashmix(v, &mut hash_const);
    }
    for i_src in 0..4 {
        for i_dst in 0..4 {
            if i_src != i_dst {
                let h = hashmix(mixer[i_src], &mut hash_const);
                mixer[i_dst] = mix(mixer[i_dst], h);
            }
        }
    }
    if entropy.len() > 4 {
        for &word in &entropy[4..] {
            for i_dst in 0..4 {
                let h = hashmix(word, &mut hash_const);
                mixer[i_dst] = mix(mixer[i_dst], h);
            }
        }
    }
    mixer
}

fn generate_seed_u64s(entropy: &[u32]) -> [u64; 4] {
    let pool = mix_entropy(entropy);
    let mut hash_const = INIT_B;
    let mut words = [0u32; 8];
    for (i, word) in words.iter_mut().enumerate() {
        let mut data = pool[i % 4] ^ hash_const;
        hash_const = hash_const.wrapping_mul(MULT_B);
        data = data.wrapping_mul(hash_const);
        data ^= data >> 16;
        *word = data;
    }
    let mut out = [0u64; 4];
    for i in 0..4 {
        out[i] = u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32);
    }
    out
}

/// Half away from zero is not what NumPy uses for `np.round` of a timedelta.
/// Timestamps use NumPy's round-half-to-even on `seconds * 1e9`.
pub fn numpy_round_half_even(x: f64) -> i64 {
    let floor = x.floor();
    let frac = x - floor;
    if frac > 0.5 {
        (floor + 1.0) as i64
    } else if frac < 0.5 {
        floor as i64
    } else {
        let i = floor as i64;
        if i % 2 == 0 {
            i
        } else {
            i + 1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits_eq(got: f64, expect: f64) {
        assert_eq!(got.to_bits(), expect.to_bits(), "{got} vs {expect}");
    }

    #[test]
    fn seed_zero_matches_numpy_255() {
        let words = generate_seed_u64s(&entropy_words(0));
        assert_eq!(
            words,
            [
                15793235383387715774,
                12390638538380655177,
                2361836109651742017,
                3188717715514472916,
            ]
        );
        let mut rng = NumpyRng::seed(0);
        let expect = [
            0.1257302210933933,
            -0.1321048632913019,
            0.6404226504432821,
            0.10490011715303971,
            -0.535669373161111,
            0.36159505490948474,
            1.3040000451301372,
            0.9470809631292422,
            -0.7037352358069926,
            -1.2654214710460525,
            -0.6232744625373522,
            0.0413259793472436,
            -2.3250307746388343,
            -0.21879166393254573,
            -1.2459109472530652,
            -0.7322673547034516,
            -0.5442589828573099,
            -0.31630015636915454,
            0.4116305363741328,
            1.0425133694426776,
            -0.12853466294403426,
            1.3664634705496859,
            -0.6651946734866135,
            0.3515100700930197,
            0.9034701816518086,
            0.09401229776087457,
            -0.7434992493538084,
            -0.9217253762584194,
            -0.45772582566733916,
            0.2201951234700494,
        ];
        for e in expect {
            bits_eq(rng.standard_normal(), e);
        }
        let mut rng = NumpyRng::seed(0);
        let exp = [
            1.0198978559533645,
            1.529395652198797,
            0.02970999388358303,
            0.0034039900218422736,
            0.8255143089585724,
            2.444910651987578,
            1.0103744290008478,
            1.132952036738087,
            4.225178968613589,
            9.086629620663858,
            4.929642386840616,
            0.001931625502234257,
        ];
        for e in exp {
            bits_eq(rng.exponential(1.5), e);
        }
        let mut rng = NumpyRng::seed(0);
        assert_eq!(
            (0..8)
                .map(|_| rng.integers(100_000, 1_000_000))
                .collect::<Vec<_>>(),
            [865561, 673265, 560022, 342808, 377046, 136876, 167716, 114874]
        );
        let mut rng = NumpyRng::seed(0);
        assert_eq!(
            (0..8).map(|_| rng.integers(1, 500)).collect::<Vec<_>>(),
            [425, 318, 256, 135, 154, 21, 38, 9]
        );
        let mut rng = NumpyRng::seed(0);
        assert_eq!(
            (0..3).map(|_| rng.integers(20, 79)).collect::<Vec<_>>(),
            [70, 57, 50]
        );
        let mut rng = NumpyRng::seed(0);
        assert_eq!(
            (0..3).map(|_| rng.integers(20, 78)).collect::<Vec<_>>(),
            [69, 56, 49]
        );
    }
}
