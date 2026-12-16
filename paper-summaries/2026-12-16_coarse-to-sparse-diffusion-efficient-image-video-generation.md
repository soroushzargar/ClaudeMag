# Coarse-to-Sparse Diffusion for Efficient Image and Video Generation

### Training-Free Sparsification of Diffusion Attention Delivers Up to 86.6x Speedup on Video Generation Via Coarse-to-Sparse Scheduling

**Authors:** Mingxiao Li, Qingyun Liu, Shengju Qian, Tonglin Chen, Tianhao Qi, Shilong Zhang, Yuanzhuo Chen, Lvmin Zhang, Jian Yang, Jiaya Jia  
**Venue:** arXiv preprint (December 2026)  
**arXiv:** [2612.10446](https://arxiv.org/abs/2612.10446)

---

## Layer 1 — The Big Picture

**What problem does the paper solve, and how does it solve it?**

Diffusion transformers (DiTs) for image and video generation are expensive at inference: generating a 5-second video at 720p requires hundreds of billions of floating-point operations per denoising step, and production-quality generation requires dozens to hundreds of steps. While few-step distillation methods reduce step count, they require expensive retraining. Attention sparsification — skipping some attention computations based on predicted importance — is an attractive training-free alternative, but naive sparsification (e.g., dropping fixed low-attention token pairs) degrades quality because the patterns that matter change across denoising timesteps.

**Coarse-to-Sparse Diffusion (CS-Diff)** observes that diffusion models operate very differently at different noise levels. Early steps (high noise) operate on coarse semantic structure where long-range attention is important but spatial precision is not. Late steps (low noise) refine local texture where spatial locality dominates. CS-Diff exploits this by using a coarse-to-sparse attention schedule: early timesteps use dense attention over a spatially downsampled (coarse) representation, while late timesteps use sparse local attention over the full resolution. The method requires no retraining and can be applied to any pretrained diffusion transformer as a drop-in inference wrapper.

---

## Layer 2 — Under the Hood

**Intuition behind the problem and method.**

The key observation motivating CS-Diff is that the spatially important attention patterns in a diffusion transformer change systematically with noise level. At timestep $t$ near $T$ (maximum noise), the model is making global semantic decisions — what objects exist, where they are, how they relate. These decisions benefit from full global attention but are insensitive to spatial resolution (the image is essentially noise anyway). At small $t$, the model is polishing local texture, and the most important attention patterns are local — nearby tokens in the spatial or temporal grid.

**Coarse Phase (high $t$):** Tokens are spatially downsampled by factor $r$ before attention computation. Full dense attention runs on the $1/r^2$ reduced token sequence. The result is upsampled back to full resolution by bilinear interpolation. This reduces attention cost by $r^4$ (quadratic in sequence length).

**Sparse Phase (low $t$):** Tokens participate in attention only within a local spatial neighborhood. Each token attends to a $w \times w$ window of spatially adjacent tokens. This is equivalent to sliding-window attention with complexity $O(n \cdot w^2)$ rather than $O(n^2)$.

**Transition Scheduling:** The crossover from coarse to sparse is controlled by a threshold $t^*$, determined by measuring the "spatial entropy" of attention maps at each noise level on a calibration set of 100 images. High spatial entropy (uniform attention) indicates semantic mode; low entropy indicates local mode. The threshold $t^*$ is set at the timestep where spatial entropy crosses a fixed value.

**Combined with Few-Step Distillation:** When applied on top of a few-step distilled model (4-step sampler), the coarse and sparse phases each apply for 2 steps, giving the full 86.6x reported speedup on video.

---

## Layer 3 — The Math

**Formal foundation.**

Standard self-attention at layer $l$, timestep $t$ over $n$ tokens costs $O(n^2 d)$. CS-Diff replaces this with a schedule:

$$\text{Attn}_t =
\begin{cases}
\text{DenseAttn}\!\left(\downarrow_r Q_t,\, \downarrow_r K_t,\, \downarrow_r V_t\right) \uparrow_r & t \geq t^* \text{ (coarse phase)} \\
\text{SparseAttn}_w\!\left(Q_t, K_t, V_t\right) & t < t^* \text{ (sparse phase)}
\end{cases}$$

where $\downarrow_r$ denotes spatial average pooling by factor $r$, $\uparrow_r$ denotes bilinear upsampling, and $\text{SparseAttn}_w$ computes attention within local $w\!\times\!w$ windows.

The computational cost at each phase is:

$$\text{Cost}_\text{coarse} = O\!\left(\left(\frac{n}{r^2}\right)^{\!2} d\right) = O\!\left(\frac{n^2 d}{r^4}\right)$$

$$\text{Cost}_\text{sparse} = O(n \cdot w^2 \cdot d)$$

For typical values $n = 4096$ (video tokens), $r = 4$, $w = 7$, the coarse phase is $256\times$ cheaper and the sparse phase is $585\times$ cheaper than full dense attention, for average speedup depending on the coarse/sparse split.

The spatial entropy criterion for setting $t^*$ is:

$$H_t = -\sum_{i,j} A_{ij}^{(t)} \log A_{ij}^{(t)}, \quad A^{(t)} = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)\bigg|_{\text{timestep } t}$$

where the average is taken over all attention heads and all token pairs. $t^* = \arg\min_t |H_t - H_\text{threshold}|$.

---

## Experiments & Datasets

**Benchmarks:** GenEval (image quality), T2V-CompBench (text-to-video alignment), UCF-101 FVD (video quality), VBench (video consistency).

**Baselines:** Full dense attention baseline (same model, no acceleration); ToMe (token merging); DiffuserCache (caching-based speedup); DistriFusion (parallelism-based).

**Models tested:** Stable Diffusion 3.5-Large, Wan2.1-14B, HunyuanVideo-13B.

**Results:** On HunyuanVideo-13B at 720p 5-second video, CS-Diff achieves 7.6x speedup at equivalent FVD (1-step baseline model), and 86.6x with 4-step distillation. Quality on GenEval degrades by less than 0.8 points (within human perceptual threshold). Compared to ToMe and DiffuserCache, CS-Diff achieves higher speedup at equivalent quality because its schedule matches the natural structure of the diffusion process rather than applying uniform approximation.

---

## Layer 4 — Broader Significance

CS-Diff demonstrates that the inductive bias of the diffusion process — coarse-to-fine structure across timesteps — can be directly exploited for inference efficiency without any training. This orthogonality to distillation and other speedup methods means CS-Diff can stack with them, as the 86.6x number shows. The method establishes a general principle: inference-time approximations in diffusion models should be calibrated to the noise schedule, not applied uniformly.
