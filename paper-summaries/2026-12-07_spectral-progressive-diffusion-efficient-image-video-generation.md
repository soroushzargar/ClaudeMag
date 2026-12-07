# Spectral Progressive Diffusion for Efficient Image and Video Generation

**Authors:** Howard Xiao, Brian Chao, Lior Yariv, Gordon Wetzstein  
**Venue:** NeurIPS 2026  
**arXiv ID:** 2605.18736  
**Submitted:** May 2026 (v4 revised 30 Nov 2026)  
**URL:** https://arxiv.org/abs/2605.18736

---

## Summary

This paper introduces SPEED (Spectral Progressive diffusion for Efficient imagE and viDeo generation), a framework that dramatically reduces the computational cost of diffusion-model inference and fine-tuning by exploiting the coarse-to-fine spectral structure of the denoising process. Rather than operating at full resolution throughout all denoising steps, SPEED derives an optimal resolution schedule grounded in the model's power spectrum and grows resolution progressively as denoising proceeds.

## Key Insight

Diffusion models denoise iteratively, starting from pure Gaussian noise and removing noise step by step. Because the signal-to-noise ratio at early timesteps is very low, the model is processing mostly noise at full resolution. Low-frequency (coarse) components of the image stabilise first; high-frequency (fine) detail only emerges at later denoising steps. SPEED formalises this observation: running the denoiser at high resolution during early timesteps is computationally wasteful since those high-frequency modes are still noise-dominated.

## Method

SPEED has two modes:

1. **Training-free acceleration:** A δ-optimal resolution schedule is derived analytically from Proposition 1, which characterises the spectral autoregression of the denoising process. The schedule specifies at which timestep to increase resolution by analysing the power spectrum of the intermediate denoised samples. This yields a per-step resolution map that minimises computation while keeping the spectral error below a user-specified tolerance δ.

2. **Fine-tuning recipe:** Beyond the training-free mode, the authors also introduce a fine-tuning approach that teaches pretrained diffusion models to operate more efficiently under the progressive resolution schedule. A spectral noise expansion mechanism replaces the usual Gaussian noise injection with a frequency-aware expansion that is compatible with the reduced-resolution early steps.

## Experimental Results

SPEED is applied to state-of-the-art pretrained image and video diffusion models. The results show significant wall-clock speedups on both image and video generation benchmarks with minimal degradation in visual quality. The fine-tuning recipe further improves the accuracy-efficiency Pareto frontier. The method is particularly effective for video generation, where the savings scale with both the temporal and spatial dimensions.

## Significance

SPEED is a practical, broadly applicable framework: because it modifies only the resolution schedule and noise injection, it can be dropped into any pretrained diffusion model without changing its weights (in training-free mode) or with lightweight fine-tuning. The derivation from spectral principles provides a theoretically motivated alternative to ad-hoc subsampling heuristics used in prior work.
