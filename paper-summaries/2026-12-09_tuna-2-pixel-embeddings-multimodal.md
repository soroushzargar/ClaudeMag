# Tuna-2: Pixel Embeddings Beat Vision Encoders for Multimodal Understanding and Generation

**Authors:** Zhiheng Liu, et al. (Meta AI, University of Hong Kong, University of Waterloo)  
**Venue:** NeurIPS 2026  
**arXiv ID:** 2604.24763  
**Submitted:** April 27, 2026 (v2 revised May 18, 2026)  
**URL:** https://arxiv.org/abs/2604.24763

---

## Summary

This paper presents Tuna-2, an encoder-free unified multimodal model that handles both image understanding and image generation from raw pixel patch embeddings alone — without any pretrained vision encoder. It is the third step in the TUNA family, which began with the original Tuna model (arXiv:2512.02014) that cascaded a VAE encoder and a representation encoder; then Tuna-R, which removed the VAE and kept only the representation encoder; and now Tuna-2, which removes that encoder as well, leaving only a simple linear patch projection.

The core finding is that after sufficient end-to-end pretraining, the encoder-free design is competitive with — and on most image-understanding benchmarks, superior to — the encoder-based Tuna-R variant. The simplification dramatically lowers architectural complexity and removes the dependency on pretrained vision components, making unified multimodal modeling more accessible and scalable.

Tuna-2 adopts a single shared transformer whose input sequence interleaves flattened image patch tokens and text tokens. A language modeling head generates text for the understanding task; a flow-matching head synthesises images for the generation task. Training is fully end-to-end, without the staged connector pre-training that many prior encoder-coupled architectures require.

## Key Insight

Pretrained vision encoders such as SigLIP-2 introduce strong semantic priors that accelerate convergence, but they also impose a bottleneck: the encoder's feature space is fixed and may not align optimally with the LLM's native representation. Tuna-2 shows that, at sufficient model and data scale, a learnable linear patch projection is sufficient: the LLM backbone learns its own visual representation jointly with the language objective, achieving better fine-grained perceptual accuracy than encoder-coupled models at the 7B-parameter scale. The generation quality is slightly lower than the encoder-coupled Tuna-R (the semantic prior helps image synthesis), but the understanding gains are consistent and significant.

## Method

**Tuna-2 Architecture:**
- **Visual tokenisation:** An input image of resolution $H \times W$ is divided into non-overlapping $P \times P$ patches. Each patch is flattened to a vector of dimension $P^2 \times 3$ and projected by a learned linear layer $W_e \in \mathbb{R}^{(P^2 \cdot 3) \times d}$ plus a positional embedding to produce a $d$-dimensional token.
- **Token sequence:** The resulting $N = HW/P^2$ image tokens are prepended to the $M$ text tokens and fed into a large language model (Qwen-2.5 7B backbone), forming the unified sequence $[v_1, \ldots, v_N, t_1, \ldots, t_M]$.
- **Attention masks:** Bidirectional (full) attention among image tokens; causal attention for text tokens; cross-attention from text to image tokens is causal.
- **Understanding head:** Standard autoregressive language modelling over the text tokens, conditioned on image tokens.
- **Generation head:** A flow-matching decoder that takes the LLM's image-conditioned hidden states and iteratively denoises a Gaussian sample into an image, using the continuous normalising flow objective.

**Training recipe:**
1. Stage 1 (joint pretraining): simultaneous captioning and text-to-image generation on large web-scale data with the masking-based feature learning scheme introduced in Tuna-R.
2. Stage 2 (supervised fine-tuning): instruction-following data for understanding; prompt-conditioned generation data.

## Experimental Results

Tuna-2 is evaluated on nine image-understanding benchmarks (GQA, RealWorldQA, MMVet, MMMU, MMVP, SEED-Bench2+, and others) and two image-generation benchmarks (GenEval, DPG-Bench).

- **Understanding:** Tuna-2 outperforms both Tuna and Tuna-R on the majority of image-understanding benchmarks, particularly on fine-grained perception tasks (MMVP, RealWorldQA). Both Tuna-R and Tuna-2 achieve state-of-the-art results among all 7B-scale native unified multimodal models.
- **Generation:** Tuna-R slightly outperforms Tuna-2 on GenEval and DPG-Bench, consistent with the hypothesis that the representation encoder's semantic prior provides stronger guidance for the flow-matching synthesis process. Nevertheless Tuna-2 remains competitive.
- **Ablation (Table 6):** The masking-based feature learning scheme during pretraining consistently improves both Tuna-R and Tuna-2 on both understanding and generation, confirming it is complementary to the encoder design choice.

## Significance

Tuna-2 settles a live debate: pretrained vision encoders are not necessary for high-quality unified multimodal models at the 7B scale. The result has practical implications — removing the encoder eliminates a frozen, separately-trained component, simplifying deployment and enabling fully end-to-end gradient flow from both the understanding and generation objectives back to the visual tokeniser. The work opens a path toward scaling encoder-free unified models further, a regime where the LLM's own representation learning may compound in ways encoder-coupled architectures cannot.
