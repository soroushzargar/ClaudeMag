# Targeted Review for AI-Assisted Biodiversity Surveys: Active Continuous-Score Occupancy Modeling

### ACORN: Active Bayesian Review Prioritization Closes the Gap Between Automated and Expert Biodiversity Monitoring

**Authors:** Timm Haucke, Lauren Harrell, Justin Kay, Mary K Clapp, Sara Beery  
**Venue:** NeurIPS 2026 (Oral — Best Paper Award)  
**arXiv:** [2609.25657](https://arxiv.org/abs/2609.25657)  
**Code:** https://github.com/timmh/acorn

---

## Layer 1 — The Big Picture

**What problem does the paper solve, and how does it solve it?**

Biodiversity monitoring increasingly relies on passive sensors — camera traps and acoustic recorders — that generate more data than human experts can review. Machine learning classifiers can process this data at scale, but they make errors, and those errors propagate into downstream ecological estimates (species occupancy, detection probability, population trends). The standard fix — have experts review a random subset — requires far too many reviews to reach reliable conclusions.

This paper introduces **ACORN** (Active Continuous-Score Occupancy Modeling), a framework that jointly learns a probabilistic occupancy model from raw ML classifier scores while actively selecting which records to send for expert review in an order that maximizes the information gained about ecological quantities of interest. The result is a principled system that dramatically reduces the expert review burden — in one real case study, dropping review time from 217 hours to roughly 10 hours per species — while recovering ecological conclusions that closely match a fully-reviewed baseline.

The key idea is a feedback loop: the occupancy model updates as reviews arrive; the review policy re-ranks remaining records by their expected information gain about the occupancy parameters; and a stopping rule automatically halts review when additional data provides negligible improvement.

---

## Layer 2 — Under the Hood

**Intuition behind the problem and method.**

Standard occupancy models treat species detections as binary and assume classifiers are either perfect or have a known, fixed error rate. Neither holds in practice. ACORN's occupancy model instead directly ingests the continuous-valued classifier scores (e.g., posterior probabilities or log-odds) and links them to species occupancy via a hierarchical likelihood that explicitly accounts for classifier calibration and site-level heterogeneity.

The active review policy treats expert annotation as a resource-constrained Bayesian experimental design problem. Each unlabeled record is a potential "experiment." The policy scores each by the expected information gain — the expected reduction in posterior entropy over occupancy parameters — if that record were reviewed. At each step, the highest-scoring record is dispatched for expert review, the occupancy model is updated, and scores are recomputed. This greedy one-step lookahead is tractable and empirically approaches oracle policies in the experiments.

The stopping criterion uses the expected information gain from the remaining batch: when the maximum expected gain falls below a threshold, further review is judged unhelpful.

---

## Layer 3 — The Math

**Formal foundation.**

Let $y_i \in \{0, 1\}$ be the true label for record $i$, $p_i$ the ML classifier score, and $z_j \in \{0, 1\}$ the latent occupancy state of site $j$. The joint occupancy-and-classifier likelihood is:

$$\mathcal{L}(\psi, \theta) = \prod_j \left[ z_j \cdot p(p_i \mid y_i, \theta) + (1 - z_j) \right]^{z_j \psi_j (1-\psi_j)^{1-z_j}}$$

where $\psi_j$ parameterizes site occupancy probability and $\theta$ parameterizes classifier score emission. The posterior over occupancy parameters $\psi$ is maintained via MCMC. The information gain for reviewing record $i$ is:

$$\mathrm{IG}(i) = H[\psi \mid \mathcal{R}] - \mathbb{E}_{y_i} \left[ H[\psi \mid \mathcal{R} \cup \{(i, y_i)\}] \right]$$

where $\mathcal{R}$ is the current reviewed set and $H[\cdot]$ is posterior entropy.

---

## Experiments & Datasets

**Datasets:** Camera-trap image surveys (North American mammals) and passive acoustic monitoring recordings (bird species). Both involve real-world expert-labeled subsets used as ground truth.

**Baselines:** Fully labeled baseline (oracle), random review, review-highest-score-first, standard binary occupancy with thresholded classifier output.

**Results:** ACORN matches the fully-labeled oracle's occupancy estimates using 5–20× fewer expert reviews than random strategies across all tested species. In acoustic monitoring, the most dramatic case saw review time drop from 217 hours to ~10 hours per species. Even the simpler "review-highest-score-first" heuristic outperforms random, though ACORN's information-theoretic policy is consistently best on hard-to-detect species where classifier scores are least reliable.
