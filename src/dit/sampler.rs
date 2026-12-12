use crate::pipeline::Preset;
use anyhow::Result;

/// Bit-exact Rust port of `PhiloxRNG` (`src/core/rng_philox.hpp`).
pub struct PhiloxRng {
    seed: u64,
    offset: u32,
}

impl PhiloxRng {
    const M: [u64; 2] = [0xD2511F53, 0xCD9E8D57];
    const W: [u32; 2] = [0x9E3779B9, 0xBB67AE85];
    const TWO_POW32_INV: f32 = 2.3283064e-10f32;
    const TWO_POW32_INV_2PI: f32 = 2.3283064e-10f32 * 6.2831855f32;

    pub fn new(seed: u64) -> Self {
        Self { seed, offset: 0 }
    }

    pub fn randn(&mut self, n: usize) -> Vec<f32> {
        let base_c0 = self.offset;
        self.offset = self.offset.wrapping_add(1);
        let init_k0 = self.seed as u32;
        let init_k1 = (self.seed >> 32) as u32;

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut c0 = base_c0;
            let mut c1 = 0u32;
            let mut c2 = i as u32;
            let mut c3 = 0u32;
            let mut k0 = init_k0;
            let mut k1 = init_k1;

            for r in 0..10 {
                let v1 = (c0 as u64) * Self::M[0];
                let v2 = (c2 as u64) * Self::M[1];
                c0 = ((v2 >> 32) as u32) ^ c1 ^ k0;
                c1 = v2 as u32;
                c2 = ((v1 >> 32) as u32) ^ c3 ^ k1;
                c3 = v1 as u32;
                if r < 9 {
                    k0 = k0.wrapping_add(Self::W[0]);
                    k1 = k1.wrapping_add(Self::W[1]);
                }
            }
            let u = (c0 as f32) * Self::TWO_POW32_INV + Self::TWO_POW32_INV * 0.5f32;
            let v = (c1 as f32) * Self::TWO_POW32_INV_2PI + Self::TWO_POW32_INV_2PI * 0.5f32;
            let s = (-2.0f32 * u.ln()).sqrt();
            out.push(s * v.sin());
        }
        out
    }
}

pub fn turbo_sigmas(width: u32, height: u32, steps: u32) -> Vec<f32> {
    let tokens = (width / 32) * (height / 32);
    let shift = 0.5 + (tokens as f32 - 256.0) * (0.9 - 0.5) / (8192.0 - 256.0);
    let exp_shift = shift.exp();
    (0..steps)
        .map(|i| {
            let t = 1.0 - i as f32 / steps as f32;
            exp_shift / (exp_shift + 1.0 / t - 1.0)
        })
        .chain([0.0])
        .collect()
}

/// Exact port of `FluxScheduler` (`VERSION_QWEN_IMAGE_2_1`, `shift_terminal = 0.02`) for `Quality35`.
pub fn flux_sigmas_qwen21(width: u32, height: u32, steps: u32) -> Vec<f32> {
    if steps == 0 {
        return vec![1.0];
    }
    let tokens = (width / 32) * (height / 32);
    let m = (0.9f32 - 0.5f32) / (8192.0f32 - 256.0f32);
    let b = 0.5f32 - m * 256.0f32;
    let mu = tokens as f32 * m + b;
    let exp_mu = mu.exp();
    let shift_terminal = 0.02f32;

    let mut sigmas = Vec::with_capacity(steps as usize + 1);
    for i in 0..=steps {
        let t = 1.0f32 - i as f32 / steps as f32;
        if t <= 0.0 {
            sigmas.push(0.0);
        } else {
            sigmas.push(exp_mu / (exp_mu + (1.0f32 / t - 1.0f32)));
        }
    }
    if steps > 1 {
        let scale_factor = (1.0f32 - sigmas[steps as usize - 1]) / (1.0f32 - shift_terminal);
        if scale_factor.is_finite() && scale_factor > 0.0 {
            for s in &mut sigmas[..steps as usize] {
                *s = 1.0f32 - (1.0f32 - *s) / scale_factor;
            }
        }
    }
    sigmas[steps as usize] = 0.0;
    sigmas
}

pub fn sigmas_for_preset(preset: Preset, width: u32, height: u32) -> Vec<f32> {
    match preset {
        Preset::Turbo4 | Preset::Turbo8 => turbo_sigmas(width, height, preset.steps()),
        Preset::Quality35 => flux_sigmas_qwen21(width, height, preset.steps()),
    }
}

/// Exact port of `sample_er_sde` (`denoiser.hpp` lines 2527-2660) with DiscreteFlow formulation.
pub fn sample_er_sde<F>(
    mut x: Vec<f32>,
    mut sigmas: Vec<f32>,
    rng: &mut PhiloxRng,
    mut eval_denoised: F,
) -> Result<Vec<f32>>
where
    F: FnMut(&[f32], f32, usize) -> Result<Vec<f32>>,
{
    const MAX_STAGE: usize = 3;
    const NUM_INT_POINTS: usize = 200;
    let s_noise = 1.0f32;

    let er_sde_flow_sigma = |s: f32| s.clamp(1e-6, 1.0 - 1e-4);
    let sigma_to_lambda = |s: f32| {
        let sc = er_sde_flow_sigma(s);
        sc / (1.0f32 - sc).max(1e-6)
    };
    let sigma_to_alpha = |s: f32| 1.0f32 - er_sde_flow_sigma(s);
    let scaler = |v: f32| {
        let v = v.max(0.0);
        v * (v.powf(0.3).exp() + 10.0)
    };

    let last = sigmas.len().saturating_sub(1);
    for s in &mut sigmas[..last] {
        if *s > 1.0 {
            *s = er_sde_flow_sigma(*s);
        }
    }
    let lambdas: Vec<f32> = sigmas.iter().copied().map(sigma_to_lambda).collect();

    let mut old_denoised: Option<Vec<f32>> = None;
    let mut old_denoised_d: Option<Vec<f32>> = None;

    let steps = sigmas.len().saturating_sub(1);
    for i in 0..steps {
        let denoised = eval_denoised(&x, sigmas[i], i + 1)?;
        let stage_used = MAX_STAGE.min(i + 1);

        if sigmas[i + 1] == 0.0 {
            x = denoised.clone();
        } else {
            let ls = lambdas[i];
            let lt = lambdas[i + 1];
            let as_ = sigma_to_alpha(sigmas[i]);
            let at = sigma_to_alpha(sigmas[i + 1]);
            let sc_s = scaler(ls);
            let sc_t = scaler(lt);
            let r_alpha = if as_ > 0.0 { at / as_ } else { 0.0 };
            let r = if sc_s > 0.0 { sc_t / sc_s } else { 0.0 };

            let k1 = r_alpha * r;
            let k2 = at * (1.0 - r);
            for (xv, &dv) in x.iter_mut().zip(&denoised) {
                *xv = k1 * *xv + k2 * dv;
            }

            if stage_used >= 2
                && let Some(prev) = &old_denoised
            {
                let dt = lt - ls;
                let step_sz = -dt / NUM_INT_POINTS as f32;
                let mut s = 0.0f32;
                let mut s_u = 0.0f32;
                for p in 0..NUM_INT_POINTS {
                    let lpos = lt + p as f32 * step_sz;
                    let sp = scaler(lpos);
                    if sp <= 0.0 {
                        continue;
                    }
                    s += 1.0 / sp;
                    if stage_used >= 3 && old_denoised_d.is_some() {
                        s_u += (lpos - ls) / sp;
                    }
                }
                s *= step_sz;

                let denom_d = ls - lambdas[i - 1];
                if denom_d.abs() > 1e-12 {
                    let coeff_d = at * (dt + s * sc_t);
                    let denoised_d: Vec<f32> = denoised
                        .iter()
                        .zip(prev)
                        .map(|(&a, &b)| (a - b) / denom_d)
                        .collect();
                    for (xv, &dd) in x.iter_mut().zip(&denoised_d) {
                        *xv += coeff_d * dd;
                    }
                    if stage_used >= 3
                        && let Some(prev_d) = &old_denoised_d
                    {
                        let denom_u = (ls - lambdas[i - 2]) * 0.5;
                        if denom_u.abs() > 1e-12 {
                            s_u *= step_sz;
                            let coeff_u = at * (0.5 * dt * dt + s_u * sc_t);
                            for (xv, (&dd, &pd)) in
                                x.iter_mut().zip(denoised_d.iter().zip(prev_d))
                            {
                                *xv += coeff_u * ((dd - pd) / denom_u);
                            }
                        }
                    }
                    old_denoised_d = Some(denoised_d);
                }
            }

            let noise_scale_sq = lt * lt - ls * ls * r * r;
            if s_noise > 0.0 && noise_scale_sq > 0.0 {
                let ns = at * noise_scale_sq.sqrt();
                let noise = rng.randn(x.len());
                for (xv, &nv) in x.iter_mut().zip(&noise) {
                    *xv += nv * ns;
                }
            }
        }
        old_denoised = Some(denoised);
    }
    Ok(x)
}
