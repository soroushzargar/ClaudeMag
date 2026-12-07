# MILES: Modular Instruction Memory with Learnable Selection for Self-Improving LLM Reasoning

**Authors:** Ruilin Tong, Dong Gong  
**Venue:** NeurIPS 2026  
**arXiv ID:** 2607.06974  
**Submitted:** July 8, 2026  
**URL:** https://arxiv.org/abs/2607.06974

---

## Summary

MILES (Modular Instruction Memory with Learnable Selection) is a framework that enables large language models to improve their reasoning ability through accumulated experience without modifying the model weights. It maintains an external memory of reusable, step-level reasoning modules and learns to retrieve and compose them to guide inference on new problems.

## Motivation

Prior self-improvement approaches either store whole-solution templates that generalise poorly to novel problems, or select reasoning steps using heuristics not optimised for final-answer correctness. MILES addresses both limitations: it decomposes solutions into reusable sub-steps and learns selection heads that are directly tied to downstream task performance.

## Memory Structure

Each memory unit is an asymmetric pair consisting of:
- **A sub-goal embedding:** A dense vector representation of the sub-task the step solves, used for retrieval.
- **A sub-instruction:** A natural-language description of how to execute that reasoning step.

The memory is built incrementally from the LLM's own rollout experience, capturing successful reasoning strategies as it encounters new problems.

## Two Operating Modes

MILES distinguishes between high-confidence and low-confidence inference situations:

1. **Confident samples:** MILES adds new successful reasoning chains to memory and trains lightweight selection heads from rollout outcomes. This expands the memory and improves future retrieval quality.

2. **Uncertain samples:** A coarse-to-fine retrieval procedure identifies the most relevant memory units. Coarse retrieval uses sub-goal embedding similarity; a learned selection head then reranks the shortlisted candidates. The retrieved sub-instructions guide the LLM's reasoning chain.

## Results

On reasoning benchmarks with Qwen-series base models:
- **GPQA Diamond:** 74.24% accuracy
- **MATH-500:** 92.6% accuracy
- **AIME 2024:** 66.67% accuracy

MILES consistently matches or outperforms prior self-improving memory methods while keeping the base LLM frozen, making it compatible with any pretrained model and avoiding catastrophic forgetting.

## Significance

MILES is accepted at NeurIPS 2026 and represents a practical middle ground between costly fine-tuning and weak retrieval-augmented baselines. By learning selection heads tied to accuracy rather than surface similarity, it brings the retrieval decision into the training loop without touching the LLM itself.
