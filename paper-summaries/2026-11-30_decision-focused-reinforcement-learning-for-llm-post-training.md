# Decision-Focused Reinforcement Learning for LLM Post-Training

**arXiv:** 2611.25597  
**Authors:** Haotian Zhai, Leqi Liu  
**Submitted:** November 19, 2026  
**Venue:** arXiv preprint  
**URL:** https://arxiv.org/abs/2611.25597

---

## Summary

Large language models are increasingly used in decision-making pipelines: an LLM produces a prediction (e.g., a demand forecast), and that prediction is fed into a downstream optimizer (e.g., an inventory controller) that acts on it. Standard LLM training maximizes prediction accuracy—minimizing mean squared error or cross-entropy—but accurate predictions do not always translate into good decisions. A demand forecast that is off by 10% in the wrong direction may cause far more cost than one off by 10% in a direction that the optimizer handles gracefully.

This paper introduces **DFRL** (Decision-Focused Reinforcement Learning), a post-training method that directly optimizes an LLM's predictions for downstream decision quality. Instead of using prediction error as the training signal, DFRL uses negative decision regret: how much worse the actual decision cost is compared with the oracle decision that would have been made with perfect information. This signal is model-agnostic with respect to the downstream optimizer—it requires only that the optimizer be callable as a black box, not that it be differentiable or convex.

---

## Method

**Decision Regret as Reward.** Given a context $x$ (e.g., product features, historical sales), the LLM predicts $\hat{y}$ (e.g., future demand). An optimizer then solves $\hat{z} = \arg\min_z c(z, \hat{y})$, where $c$ is the downstream cost and $z$ is the decision (e.g., order quantity). The oracle decision $z^* = \arg\min_z c(z, y^*)$ uses the true outcome $y^*$. Decision regret is $\text{Regret}(\hat{y}; y^*) = c(\hat{z}(\hat{y}), y^*) - c(z^*(y^*), y^*)$. DFRL uses $r = -\text{Regret}$ as the RL reward and trains the LLM with a policy gradient objective.

**Handling Expensive Reward Evaluation.** Computing exact decision regret requires solving the downstream optimization problem for every rollout, which can be expensive. DFRL offers two practical techniques:
- **Heuristic warm-starting:** Use cheap approximate rewards (e.g., prediction MSE) during early training, switching to exact regret rewards once the policy is in a reasonable regime.
- **Reward correction:** Mix cheap approximate evaluations with randomly sampled exact ones, applying a bias-correction term to maintain an unbiased gradient estimate.

**Chain-of-Thought Integration.** The LLM is prompted to reason step by step before producing its prediction. This reasoning is included in the trajectory used for RL, allowing the policy gradient to credit or penalize not just the final prediction but the reasoning chain that produced it.

**Initialization.** DFRL starts from a supervised fine-tuned (SFT) checkpoint trained to predict $y^*$ directly. This warm start stabilizes early RL training and prevents policy collapse.

---

## Results

Experiments cover three synthetic optimization domains (newsvendor, shortest-path, portfolio allocation) and a real-world inventory planning task using H&M transaction data with product descriptions.

| Setting | Metric | SFT Baseline | DFRL |
|---------|--------|-------------|------|
| H&M Inventory Planning | Decision Regret | 1.00× | **0.686×** |
| H&M vs. Best Forecasting | Decision Regret | — | **−12.4%** |
| Synthetic (avg. 3 tasks) | Normalized Regret | 1.00× | **0.74×** |

- DFRL reduces decision regret by **31.4%** relative to the SFT baseline on H&M inventory planning.
- DFRL outperforms the strongest conventional forecasting baseline (gradient boosting with newsvendor loss) by **12.4%** in regret.
- Chain-of-thought reasoning improves results over direct prediction, with the LLM learning to structure its analysis around the downstream cost function.
- Heuristic warm-starting reduces wall-clock training time by ~40% with minimal impact on final regret.

---

## Significance

The work establishes a principled bridge between LLM post-training and decision-focused learning, a field previously confined to classical ML models. It demonstrates that RL post-training is viable even when the downstream optimization problem is a black box—covering combinatorial, stochastic, and mixed-integer programs. The result challenges the assumption that better predictions always lead to better decisions, and shows that an LLM can learn to tailor its outputs to the asymmetric cost structures of specific downstream optimizers.

---

## Limitations

- Reward evaluation requires access to the downstream optimizer at training time; online deployment requires a stable solver.
- Experiments use moderate-sized LLMs; it is unclear whether DFRL benefits scale predictably with model size.
- The reward correction technique introduces hyperparameters (mixing ratio, correction coefficient) that require tuning.
- Results are on planning and inventory tasks; generalization to other decision domains (medical, legal) is not evaluated.
