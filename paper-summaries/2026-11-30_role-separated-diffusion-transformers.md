# Role-Separated Diffusion Transformers: Global Rule Isolation and Deterministic Sampling Manifold Compression

**arXiv:** 2611.19009  
**Authors:** Zhiguang Liu, Yi Shang  
**Submitted:** November 2026  
**Venue:** arXiv preprint  
**URL:** https://arxiv.org/abs/2611.19009

---

## Summary

Diffusion Transformers (DiTs) condition image generation on a global timestep signal using adaptive layer normalization (adaLN), mixing conditioning information directly into the same parameter stream as the image token representations. This design entangles the "global rule" — the conditioning that governs what should be generated — with the per-token visual content being processed, potentially limiting convergence speed and conditioning fidelity.

This paper introduces **RoSeDiT** (Role-Separated Diffusion Transformer), which enforces a strict architectural separation: a small set of dedicated **controller tokens** holds the global conditioning signal (timestep, class label, text embedding), while image tokens attend to the controller through an **adaLN-Listen** mechanism rather than sharing a monolithic adaLN projection. Alongside the architecture, the authors propose **DSMC** (Deterministic Sampling Manifold Compression), a two-stage training schedule that alternates between deterministic reuse of fixed (image, noise level, noise) triples and stochastic sampling, compressing the generative manifold without sacrificing diversity.

The result is state-of-the-art FID scores on class-conditional ImageNet 256×256, reached in substantially fewer training steps than SiT and SiT+REPA baselines.

---

## Method

### Role Separation: Controller Tokens and adaLN-Listen

In standard DiTs, each transformer block computes adaLN scale and shift parameters $(\gamma, \beta)$ from a shared timestep embedding MLP. All tokens — both image patches and class tokens — receive the same modulation.

RoSeDiT instead maintains a small set of controller tokens $\mathbf{c} \in \mathbb{R}^{k \times d}$ (where $k \ll N_{\text{img}}$). The adaLN parameters for image tokens are derived from the controller:

$$(\gamma, \beta) = \text{adaLN-Listen}(\mathbf{c})$$

The controller tokens attend to the conditioning inputs (timestep MLP output, class embedding) through cross-attention, then broadcast modulation to the image tokens through the adaLN-Listen projection. This isolates the "global rule" into a dedicated representational slot: the controller handles all global conditioning, freeing image tokens to specialize in local visual content.

The design is inspired by RoSeViT (Role-Separated Vision Transformers), which applied a similar separation principle to visual reasoning tasks on ARC puzzles.

### DSMC: Deterministic Sampling Manifold Compression

Standard diffusion training samples a fresh noise level $t$ and noise $\epsilon$ for each training example at each step, producing a broad, high-variance manifold of $(x_0, t, \epsilon)$ triples that the model must simultaneously satisfy.

DSMC introduces a two-stage schedule:
1. **Deterministic phase:** A fixed set of $(x_0, t, \epsilon)$ triples is reused across a window of training steps, forcing the model to converge tightly on a compressed subset of the manifold.
2. **Stochastic phase:** Standard random sampling resumes, allowing the model to generalize across the full manifold.

Alternating between phases progressively tightens the generative manifold while maintaining diversity. The authors argue this accelerates training by reducing the variance the model must handle simultaneously at any given optimization step.

---

## Results

RoSeDiT-XL/2 is evaluated on class-conditional ImageNet 256×256, the standard benchmark for DiT-class models. FID (lower is better) is compared at matched step counts:

| Model | FID | Training Steps |
|-------|-----|---------------|
| SiT-XL/2 | 8.3 | 7M |
| **RoSeDiT-XL/2** | **7.98** | **1.4M** |
| SiT-XL/2 + REPA | 5.9 | 4M |
| **RoSeDiT-XL/2** | **5.84** | **2.4M** |

RoSeDiT surpasses SiT-XL/2 at 1.4M steps versus SiT's 7M steps — a 5× reduction in steps to exceed the same FID. Against SiT+REPA (which uses representation alignment), RoSeDiT reaches a lower FID with 40% fewer steps.

---

## Significance

The paper makes an architectural argument that the entanglement of conditioning and content representation in standard DiTs is a bottleneck for convergence efficiency. By giving conditioning its own representational slot, RoSeDiT converges faster without additional compute per step. DSMC provides a complementary training-time intervention. Together, they offer a practical recipe for more efficient DiT training that does not require external encoders or auxiliary representation alignment objectives.

---

## Limitations

- Results are reported on ImageNet 256×256 only; generalization to text-to-image or higher resolutions is not shown.
- The comparison against SiT+REPA conflates architectural and training-schedule improvements, making it unclear which contributes more.
- The number of controller tokens $k$ and the phase lengths in DSMC require tuning; sensitivity analysis may be limited.
