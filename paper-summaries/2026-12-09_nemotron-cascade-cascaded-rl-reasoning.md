# Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models

**Authors:** Boxin Wang, Chankyu Lee, Nayeon Lee, Sheng-Chieh Lin, Wenliang Dai, Yang Chen, Yangyi Chen, Zhuolin Yang, Zihan Liu, Mohammad Shoeybi, Bryan Catanzaro, Wei Ping  
**Venue:** NeurIPS 2026 (Oral — Best Paper Award)  
**arXiv ID:** 2512.13607  
**Submitted:** December 2025 (v1)  
**URL:** https://arxiv.org/abs/2512.13607

---

## Summary

This paper introduces Cascade RL, a post-training paradigm that applies reinforcement learning to language models one domain at a time rather than mixing heterogeneous prompts from different task domains simultaneously. Applied to NVIDIA's Nemotron model family, the approach produces general-purpose reasoning models capable of operating in both instruct mode (fast, no explicit chain-of-thought) and deep-thinking mode (extended reasoning trace) within the same set of weights.

The cascade proceeds through six sequential stages on top of a base model: supervised fine-tuning (SFT), human-feedback alignment (RLHF), instruction-following RL (IF-RL), mathematical reasoning RL (Math-RL), competitive programming RL (Code-RL), and software-engineering RL (SWE-RL). Each stage uses GRPO (Group Relative Policy Optimization) with strict on-policy updates and a domain-appropriate reward function, then passes its checkpoint to the next stage. The released models—Nemotron-Cascade-8B (unified) and Nemotron-Cascade-14B-Thinking (thinking-only, built on Qwen3-14B Base)—are open-released alongside the full training data collection.

The 14B thinking model surpasses DeepSeek-R1-0528 (671B parameters) on competitive coding benchmarks (LiveCodeBench v5: 77.5 vs 74.8; LCB v6: 74.6 vs 73.3) and matches or exceeds specialized software-engineering agents twice its size on SWE-bench Verified (43.1% vs 42.2% for DeepSWE-32B). The result won the Best Paper Award at NeurIPS 2026.

## Key Insight

The core observation is that general-purpose RL training across multiple domains simultaneously is brittle: domains differ sharply in response length, verification latency, and reward signal sparsity. Mixing prompts from alignment, mathematics, and software engineering into a single training batch forces the policy gradient to reconcile incompatible gradient directions. Cascade RL sidesteps this by training each domain sequentially: the model consolidates gains before the next domain is introduced. Empirically, later cascade stages do not cause catastrophic forgetting of earlier domains, and improvements in one domain (e.g., math) transfer positively to adjacent ones (e.g., code).

## Method

The cascade stages in order are:

1. **SFT:** Standard supervised fine-tuning on a curated instruction-following dataset to initialize the policy.
2. **RLHF:** Online RL using a large reward model (Qwen2.5-72B-Instruct backbone) trained on human preference data, aligning the model for general conversational quality.
3. **IF-RL:** Reinforcement of strict instruction-following using a combined reward that integrates rule-based instruction-verification scores with normalized preference scores.
4. **Math-RL:** RL on mathematical reasoning tasks (AIME-style and competition problems) with rule-based outcome verification following the AceReason-Nemotron recipe.
5. **Code-RL:** RL on competitive programming (LeetCode/Codeforces-style) problems using execution-based binary rewards.
6. **SWE-RL:** RL on repository-level software engineering tasks using an execution-free neural verifier (backed by GPTOSS-120B where Docker execution is unavailable) as the reward model.

Throughout all stages, the RL algorithm is GRPO with the KL-divergence penalty removed, reducing the update to a REINFORCE loss with group-normalized advantages and token-level loss averaging.

## Experimental Results

| Benchmark | Cascade-8B | Cascade-14B | DeepSeek-R1-0528 (671B) |
|---|---|---|---|
| AIME 2024 | 89.5 | 89.7 | 91.4 |
| AIME 2025 | 80.1 | 83.3 | 87.5 |
| LiveCodeBench v5 | 74.3 | **77.5** | 74.8 |
| LiveCodeBench v6 | 71.1 | **74.6** | 73.3 |
| SWE-bench Verified | 37.2 | **43.1** | 57.6 |
| IFEval | **90.2** | 81.9 | 84.1 |

The 8B model on IFEval and the 14B model on LiveCodeBench outperform the 671B DeepSeek-R1-0528. The 14B model achieves silver-medal performance at IOI 2025. On SWE-bench, Cascade-14B (43.1%) outperforms specialized models DeepSWE-32B (42.2%) and SWE-agent-LM-32B (40.2%), despite being smaller.

A stage-by-stage ablation on coding performance (LiveCodeBench-style) shows the cascade: SFT 63.1% → RLHF 72.3% → IF-RL 72.7% → Math-RL 72.4% → Code-RL 74.8% → SWE-RL 74.6%, demonstrating that Math-RL provides transferable gains to coding and that SWE-RL does not regress Code-RL performance.

## Significance

Nemotron-Cascade demonstrates that a small, open model trained with a carefully ordered RL curriculum can match or surpass a model more than 40× its size on competitive benchmarks. The cascade framing converts the intractable multi-domain RL problem into a sequence of more manageable single-domain problems, and the finding that cross-domain forgetting is negligible has practical consequences for the post-training community. The public release of models and training data makes this directly usable as a foundation for further post-training research.
