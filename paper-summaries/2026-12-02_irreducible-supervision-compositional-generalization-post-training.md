# Irreducible Supervision Enables Compositional Generalization in Post-Training

**Authors:** Ellen Ma, Nikhil Anand  
**Venue:** arXiv preprint  
**arXiv ID:** 2611.38365  
**Submitted:** November 27, 2026  
**URL:** https://arxiv.org/abs/2611.38365

---

## Summary

This paper investigates whether reinforcement learning (RL) post-training can unlock compositional generalization in large language models—the ability to solve problems at depth *d* by combining primitives learned at shallower depths. Using a controlled program synthesis domain over a typed domain-specific language (DSL) of 119 primitives, the authors show that compositional capability is primarily established during supervised fine-tuning (SFT), not during RL post-training.

The key finding is that **depth-*d* generalization requires direct depth-*d* supervision, and that supervision must be irreducible** (meaning it cannot be decomposed into simpler sub-tasks already in the training distribution). Partial transfer occurs to shallower depths, but deep generalization requires explicit exposure. RL post-training, by contrast, fails to introduce new compositional capabilities not already present after SFT.

## Key Numbers

- With d1-only or random-d2 supervision, models achieve 0–2.2% depth-2 pass@64 across model sizes
- Just 100 irreducible depth-2 exemplars yield compositional generalization: 17.0% / 18.3% ± 3.0% / 25.4% at 4B / 8B / 32B parameters
- Results replicated on Qwen3-8B, 4B, 32B, and cross-validated on Llama-3.1-8B

## Methodology

The authors design a controlled synthetic benchmark using a typed DSL with 119 primitives that can be composed hierarchically. They train models with SFT on programs of varying depths (d1, d2, ...) and then apply RL post-training with verifiable rewards. The irreducibility of supervision data is manipulated experimentally: some training sets include programs that can be decomposed into already-known sub-components, while others contain genuinely novel depth-*d* composition patterns.

## Implications

The finding challenges the prevailing narrative that RL post-training can unlock emergent compositional abilities. Instead, the data curation strategy for SFT is the decisive factor. Models do not "discover" new compositional rules through RL exploration—they can only reinforce compositions already encountered during SFT. This has direct implications for curriculum design in LLM post-training pipelines.

## Relation to Prior Work

The null result on RL extension contrasts with two prior lines of work reporting positive compositional gains from post-training. The authors trace the discrepancy to those works not controlling for irreducible supervision in their SFT phases, suggesting their reported RL gains were actually attributable to SFT data coverage.
