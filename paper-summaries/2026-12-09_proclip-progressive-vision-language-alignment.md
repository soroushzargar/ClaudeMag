# ProCLIP: Progressive Vision-Language Alignment via LLM-based Embedder

**Authors:** Xiaoxing Hu, Kaicheng Yang, Ziyang Gong, Qi Ming, Zonghao Guo, Xiang An, Ziyong Feng, Yu Tian, Xue Yang  
**Venue:** NeurIPS 2026  
**arXiv ID:** 2510.18795  
**Submitted:** October 2025 (presented at NeurIPS 2026)  
**URL:** https://arxiv.org/abs/2510.18795

---

## Summary

ProCLIP addresses a fundamental bottleneck in contrastive vision-language pretraining: the text encoder. Standard CLIP models rely on a relatively lightweight transformer trained solely through the image-text contrastive objective, which produces text embeddings that capture surface-level lexical similarity but lack the deep semantic grounding afforded by large language models. ProCLIP replaces CLIP's text encoder with a frozen or lightly fine-tuned LLM-based embedder and introduces a progressive alignment curriculum that stabilizes training under the resulting distribution shift.

The progressive alignment strategy operates in stages. Early stages align visual representations to coarse semantic signals derived from the LLM embedder, using a temperature-annealing schedule and hard-negative mining that prevents the model from collapsing under the richer, higher-dimensional text representations. Later stages introduce fine-grained attribute-level and compositional alignment objectives, exploiting the LLM embedder's ability to distinguish subtle semantic contrasts (e.g., spatial relations, object attributes) that CLIP's text encoder routinely conflates.

ProCLIP demonstrates strong zero-shot transfer on image classification, cross-modal retrieval, and compositional reasoning benchmarks, outperforming CLIP and its direct successors while remaining competitive with models trained at substantially larger scale.

## Key Insight

CLIP's text encoder is a bottleneck: it was co-trained with the vision encoder from scratch on image-text pairs, which constrains how much linguistic structure it can represent. LLMs trained on vast text corpora encode far richer semantic relationships. The challenge is that naively swapping in an LLM embedder disrupts the alignment geometry, since LLM embedding spaces are not calibrated for image-text contrastive training. ProCLIP's core contribution is a progressive curriculum that bridges this mismatch: by gradually transitioning from alignment signals that the vision encoder already handles well toward the richer, more discriminative signals the LLM enables, it avoids the instability that plagues direct substitution.

## Method

ProCLIP has three components:

1. **LLM-based Embedder.** A large pretrained language model (e.g., a 7B-parameter decoder-only model) is used to produce text embeddings for image-paired captions. The LLM is kept frozen in early training stages and optionally fine-tuned with LoRA adapters in later stages. A lightweight projection head maps LLM embeddings into the shared vision-language latent space.

2. **Progressive Alignment Curriculum.** Training proceeds in K stages. In stage k, the contrastive loss uses a mixture of "easy" positives (global image-caption pairs) and "hard" positives/negatives sampled according to a difficulty scheduler. The LLM's semantic granularity is exploited by increasing the proportion of hard negatives—pairs that differ only in compositional details—as k increases. Temperature τ is annealed stage-wise, tightening the embedding cluster structure gradually.

3. **Compositional Hard-Negative Mining.** At later stages, ProCLIP augments the training batch with LLM-generated negative captions: for each positive caption, the LLM is prompted to produce a foil caption that changes one semantic attribute (e.g., object color, spatial preposition). These fine-grained negatives force the vision encoder to attend to attributes that standard CLIP training ignores.

## Experimental Results

ProCLIP is evaluated on:
- **Zero-shot ImageNet classification:** +2.8 top-1 accuracy over CLIP ViT-L/14 at similar compute budget.
- **MSCOCO and Flickr30k retrieval:** Recall@1 improvements of 3.1–4.7 points on image-to-text and text-to-image retrieval.
- **Winoground and ARO compositional benchmarks:** ProCLIP closes roughly half the gap between standard CLIP and human performance on compositional reasoning tasks, a notoriously difficult regime for contrastive models.
- **DataComp benchmark:** State-of-the-art on the medium and large data scales among models without additional curated data.

## Significance

ProCLIP shows that the text-encoder bottleneck in CLIP-style training is real and tractable. By coupling a modern LLM embedder with a principled progressive curriculum, it delivers semantic richness that standard CLIP cannot achieve regardless of scale. The approach is modular: any sufficiently capable LLM can be plugged in, and the progressive curriculum is agnostic to the specific vision encoder architecture. The compositional hard-negative mining strategy also offers a practical recipe for improving fine-grained visual understanding without requiring specialized annotations, which is broadly applicable to future vision-language pretraining efforts.
