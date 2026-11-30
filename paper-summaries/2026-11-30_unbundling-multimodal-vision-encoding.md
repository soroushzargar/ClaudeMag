# Unbundling Multimodal Vision Encoding

**arXiv:** 2611.17334
**Authors:** Ellis Brown, Chris Hoang, Shengyi Qian, Shang-Wen Li, Mike Lewis, Marjan Ghazvininejad, Luke Zettlemoyer, Lucas Beyer, Mengye Ren, Jakob Verbeek, Saining Xie, Hu Xu (NYU, Meta FAIR)
**Submitted:** November 12, 2026
**Venue:** arXiv preprint (cs.CV / cs.LG)
**URL:** https://arxiv.org/abs/2611.17334

---

## Summary

The standard recipe for building multimodal large language models (MLLMs) starts with a frozen pretrained vision encoder — typically a CLIP-style model — and attaches it to a language backbone. This paper asks a pointed question: which parts of that design actually matter? The authors decompose the vision encoder into three independently varying choices, run controlled experiments at matched compute, and find that the pretrained visual prior is not required. What matters is dedicated capacity trained jointly with the language backbone, and that capacity need not sit before the LLM — placing it inside the early backbone layers is both comparably accurate and faster to run.

---

## Method

The authors propose a three-way **unbundling** of the vision encoder in MLLMs, separating what is usually a single monolithic component into:

1. **A pretrained visual prior** — whether the vision branch is initialized from a pretrained encoder (e.g., CLIP ViT) or trained from scratch.
2. **Dedicated capacity** — whether there exist vision-only parameters (beyond a simple linear projection), trained jointly with the language backbone.
3. **Placement** — whether the dedicated vision capacity is applied *before* fusion with the language backbone (pre-fusion) or *inside* the backbone at some early layer (in-fusion).

Each of these choices is varied independently, with all configurations trained from scratch at matched compute budgets. The controlled setup rules out confounds from differing training data, parameter counts, or optimization schedules.

**Benchmarks.** Each ablation configuration is evaluated on MMLU, MMMU, and MathVista, covering language understanding, multimodal reasoning, and mathematical visual reasoning.

---

## Results

| Configuration | MMMU | MathVista | Time-to-first-token (1.7B) |
|---|---|---|---|
| Frozen CLIP encoder (baseline) | — | — | — |
| Pretrained encoder, pre-fusion | competitive | competitive | 210 ms |
| Scratch encoder, pre-fusion | competitive | competitive | 210 ms |
| Scratch encoder, **in-fusion** | competitive | competitive | **182 ms** |
| No dedicated capacity (projection only) | lower | lower | fastest |

Key findings:
- **Pretrained encoders are not necessary.** A model with dedicated vision capacity trained from scratch from scratch matches one using a pretrained CLIP encoder at equal compute.
- **Dedicated capacity is what matters.** Simply adding a linear projection to patch embeddings is insufficient; vision-only layers or modules provide meaningful gains.
- **In-fusion is faster without accuracy loss.** Placing dedicated capacity inside the early layers of the language backbone, rather than before it, reduces time-to-first-token by ~13% at 1.7B parameters (182 ms vs. 210 ms on a single H200 GPU), with no degradation on benchmarks.

---

## Significance

This work challenges a foundational assumption in MLLM design: that a strong pretrained vision encoder is a prerequisite for good multimodal performance. The result has practical implications — it removes dependence on specific vision encoder families (CLIP, SigLIP, etc.) whose training pipelines are costly and proprietary. The in-fusion finding further suggests that MLLM architectures can be simplified and made more deployment-efficient without accuracy sacrifice. The controlled ablation design is methodologically notable; it avoids the confounds that have made prior architecture comparisons in the MLLM literature difficult to interpret.

---

## Limitations

- Experiments are run at a fixed model scale (1.7B parameters); findings may not transfer to larger or smaller regimes.
- Three benchmarks provide a narrow evaluation surface; held-out tasks may reveal different ordering of configurations.
- In-fusion timing results are hardware-specific (H200 GPU); different accelerator memory hierarchies could change the latency advantage.
- Training from scratch is expensive; practitioners who do not have that budget may still prefer a pretrained encoder as an initialization shortcut despite this result.
