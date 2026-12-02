# Online Conformal Prediction Methods for Sequential Loss Minimization

**Authors:** Tao Wang, Tony Zhou, Edgar Dobriban  
**Venue:** arXiv preprint  
**arXiv ID:** 2611.38217  
**Submitted:** November 27, 2026  
**URL:** https://arxiv.org/abs/2611.38217

---

## Summary

This paper proposes **Decision-Aware Online Conformal Prediction (DCP)**, a method for making robust sequential decisions under a potentially miscalibrated probabilistic classifier. The core problem is a sequential prediction-then-action setting: at each time step, a classifier provides a probability distribution over class labels, the agent takes an action with label-dependent loss, and the true label is revealed only after the action is taken.

Standard conformal prediction provides marginal coverage guarantees but is not designed for loss minimization. DCP extends online conformal prediction to construct prediction sets that are specifically tailored to the downstream loss function, enabling actions that are robust to classification uncertainty without being overly conservative.

## Setting

At each time step $t$:
1. A context $x_t$ is observed
2. A probabilistic classifier outputs $\hat{p}_t(\cdot | x_t)$
3. The agent selects an action $a_t$ based on a prediction set $\mathcal{C}_t$
4. The true label $y_t$ is revealed
5. The agent incurs loss $\ell(a_t, y_t)$

The goal is to minimize cumulative loss while maintaining valid sequential coverage guarantees.

## Method

DCP adapts the threshold parameter of online conformal prediction in a loss-aware manner. Rather than targeting a fixed marginal coverage level, it adapts the coverage level online to minimize the expected loss under the prediction set. The threshold update rule follows an online gradient step on a loss-regularized conformal objective.

Key properties:
- Maintains sequential validity (anytime valid coverage)
- Achieves sublinear regret relative to the best fixed threshold in hindsight
- Requires only black-box access to the classifier (no retraining)
- Computationally lightweight: each step requires only a threshold update

## Experiments

The authors evaluate DCP on four time series classification problems where powerful classifiers can still be miscalibrated. DCP compares favorably against several baselines including standard conformal prediction (uniform coverage), temperature scaling, and naive expected-loss minimization in terms of cumulative decision loss.

## Significance

Decision-aware conformal prediction bridges uncertainty quantification and sequential decision-making. The result is a practical, theoretically-grounded method for deploying classifiers in consequential settings where miscalibration can lead to costly decisions—such as medical diagnosis, financial prediction, and autonomous systems.
