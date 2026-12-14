# Continuous Latent Diffusion Language Model (Cola DLM)

### Hierarchical Flow Matching Over Continuous Text Latents Enables Non-Autoregressive Language Generation

**Authors:** Hongcan Guo, Qinyu Zhao, Yian Zhao, Shen Nie, Rui Zhu, Qiushan Guo, Feng Wang, Tao Yang, Hengshuang Zhao, Guoqiang Wei, Yan Zeng (ByteDance Seed)  
**Venue:** NeurIPS 2026 (Spotlight)  
**arXiv:** [2605.06548](https://arxiv.org/abs/2605.06548)  
**Model:** https://huggingface.co/ByteDance-Seed/Cola-DLM

---

## Layer 1 — The Big Picture

**What problem does the paper solve, and how does it solve it?**

Autoregressive (AR) language models generate text one token at a time, left to right. This sequential constraint limits generation speed and makes it hard to reason globally before committing to early tokens. Discrete diffusion models offer an alternative — they iteratively refine whole-sequence token masks — but their discrete state space makes gradient-based training less stable and precludes the smooth, continuous geometry that continuous diffusion exploits.

**Cola DLM** (Continuous Latent Diffusion Language Model) proposes a hierarchical architecture that works entirely in a continuous latent space: a **Text VAE** first maps tokenized text into stable continuous latents, and a **block-causal Diffusion Transformer (DiT)** trained with flow matching generates those latents autoregressively at the sentence or chunk level. Tokens are decoded only at the end by the VAE decoder. The model is strictly causal for streaming generation, can be sampled at controllable speeds by adjusting the number of flow-matching steps, and achieves competitive performance with AR baselines on language benchmarks including LAMBADA, MMLU, and SIQA.

---

## Layer 2 — Under the Hood

**Intuition behind the problem and method.**

The architectural philosophy has two motivations. First, continuous latent spaces allow flow matching — which defines straight-line probability paths between noise and data — to train efficiently and stably without requiring the per-token masking schedule of discrete diffusion. Second, moving generation up to the latent level allows the model to plan at a coarser semantic granularity before committing to tokens.

**Text VAE:** Trained first to encode sequences of tokens into compact continuous vectors $z$ and decode them back. The VAE uses a learnable log signal-to-noise ratio (logSNR) schedule so the downstream DiT can operate at an optimal noise level. After pretraining, the VAE is kept frozen during early DiT training and then fine-tuned jointly.

**Block-causal DiT:** Receives a sequence of latent chunks $z_1, z_2, \ldots$ corresponding to blocks of tokens. It is causal — each chunk attends only to previous chunks — and trained with flow matching to transport a Gaussian prior $z_0 \sim \mathcal{N}(0, I)$ to the target latent $z_1$. At generation time, $L$ NFE (number of function evaluations) steps integrate the learned vector field to produce each new latent, which is then decoded.

**Staged training:** (1) Train Text VAE alone until stable. (2) Train DiT alone with frozen VAE latents. (3) Joint fine-tuning of VAE + DiT together. The ablations show joint training substantially outperforms using a frozen VAE.

---

## Layer 3 — The Math

**Formal foundation.**

Let $x$ be a sequence of tokens and $z = \mathrm{Enc}_\phi(x) \in \mathbb{R}^d$ its latent. Flow matching defines an interpolant:

$$z_t = (1 - t) z_0 + t z_1, \quad z_0 \sim \mathcal{N}(0, I), \quad z_1 = z$$

The vector field $v_\theta(z_t, t)$ is trained to predict the direction from noise to data:

$$\mathcal{L}_\text{FM}(\theta) = \mathbb{E}_{t, z_0, z_1}\!\left[\|v_\theta(z_t, t) - (z_1 - z_0)\|^2\right]$$

The block-causal constraint makes each latent $z_1^{(k)}$ conditioned on the previous decoded chunks $z_1^{(1:k-1)}$:

$$p_\theta(z_1^{(k)} \mid z_1^{(1:k-1)}) = \int p_\theta(z_1^{(k)} \mid z_T^{(k)}) \prod_{t} \delta(z_t^{(k)} - f_\theta(z_{t-1}^{(k)}, t, \mathrm{context})) \, dz_{0:T-1}^{(k)}$$

where $\mathrm{context} = \mathrm{Attn}(z_1^{(1:k-1)})$ is computed by causal self-attention over past chunks. Training minimizes the flow matching loss summed over all chunk positions.

---

## Experiments & Datasets

**Benchmarks:** LAMBADA (language modeling), MMLU (multi-task understanding), SIQA (social-interaction QA), Task Average across held-out NLP tasks.

**Baselines:** GPT-2 scale autoregressive Transformer, MDLM (masked discrete diffusion), PLAID (prior-latent iterative diffusion).

**Results:** Cola DLM matches or exceeds discrete diffusion baselines at equivalent parameter scale. Joint VAE+DiT training is essential — frozen-VAE variants lag by several points on Task Avg. The learnable logSNR schedule also matters: a fixed schedule loses ~1.5 points MMLU. Throughput scales superlinearly in batch size compared to AR models because generation is highly parallelizable across sequence positions.
