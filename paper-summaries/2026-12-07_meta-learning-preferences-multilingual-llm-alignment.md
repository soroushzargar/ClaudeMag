# Meta-Learning Preferences for Multilingual LLM Alignment

**Authors:** Jiaying Lin, Seongho Son, Nam P. Tran, Long Tran-Thanh, Ilija Bogunovic, Debmalya Mandal  
**Venue:** NeurIPS 2026  
**arXiv ID:** 2607.13315  
**Submitted:** July 14, 2026  
**URL:** https://arxiv.org/abs/2607.13315

---

## Summary

This paper frames the alignment of large language models in low-resource languages as a meta-learning problem. Human preference data — required by both RLHF and DPO — is scarce for most of the world's languages. The authors propose MAML-RLHF and MAML-DPO: variants of Reinforcement Learning from Human Feedback and Direct Preference Optimization that use meta-learning to allow high-resource language preference data to accelerate alignment adaptation for low-resource target languages.

## Problem

Standard RLHF and DPO require large amounts of target-language preference data to train a reward model and align the policy. For languages outside the high-resource tier (English, Mandarin, Spanish, etc.), such data is often unavailable or extremely limited. Naive multilingual training aggregates all languages equally, failing to generalise well to held-out low-resource languages.

## Method

The authors treat each language as a task in the MAML (Model-Agnostic Meta-Learning) framework:

**MAML-RLHF:** Meta-learning is applied to the reward model. The meta-reward model is initialised so that a small number of gradient steps on target-language preference pairs yields a reward model that assigns correct preferences in that language. The adapted reward model then supervises PPO-style policy optimisation.

**MAML-DPO:** Since DPO has no explicit reward model, meta-learning is applied directly to the policy. The policy is meta-trained across source languages so that a few gradient steps of DPO on target-language preference pairs produces a well-aligned policy for that language.

Both methods are accompanied by theoretical convergence guarantees for the meta-reward and meta-policy optimisation stages.

## Results

- In the extremely low-resource setting (100 target-language preference samples), MAML-RLHF and MAML-DPO achieve up to **28% win-rate improvements** over standard multilingual baselines.
- Results are robust to the choice of meta-training languages, holding across varying linguistic distances between source and target languages.
- MAML-DPO is more computationally efficient; MAML-RLHF achieves slightly higher peak performance.

## Significance

The paper demonstrates that the alignment tax paid for low-resource languages can be substantially reduced by borrowing statistical strength from high-resource languages via meta-learning. This is practically important as LLM deployment expands globally, since under-aligned models in non-English languages can generate harmful or low-quality content. The theoretical guarantees and robustness across language pairs strengthen the case for adoption.
