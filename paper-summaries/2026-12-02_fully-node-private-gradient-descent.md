# Fully Node-Private Gradient Descent

**Authors:** Colin Bobocea, Adam Smith  
**Venue:** arXiv preprint  
**arXiv ID:** 2611.38585  
**Submitted:** November 28, 2026  
**URL:** https://arxiv.org/abs/2611.38585

---

## Summary

This paper introduces the first algorithm for gradient descent that satisfies fully node-level differential privacy (DP). Node-level DP is a stronger notion than the standard example-level DP used in most differentially private machine learning: it protects the entire contribution of a node (individual) even when that node participates in multiple training examples.

The need for node-level DP arises in graph-structured data and multi-party data settings. Standard DP-SGD protects individual examples, but in many real-world settings a single person contributes multiple linked data points (e.g., a user with multiple transactions, or a person appearing in multiple connected records). Node-level privacy requires that the aggregate contribution of all data points linked to one node be protected, which is a significantly harder technical challenge.

## Key Technical Contribution

The authors' algorithm uses **Kashin representations** as a central tool for high-dimensional gradient estimation under node-private constraints. Kashin representations decompose high-dimensional vectors into nearly orthogonal components, enabling tight $\ell_\infty$-bounded sensitivity analysis for the privatized gradient.

A second key ingredient is an adaptation of a recent node-private algorithm for edge-weight estimation (Aden-Ali et al., 2026) to the gradient estimation problem. This adaptation handles the high-dimensionality of gradient vectors, which edge-weight estimation does not face.

## Guarantees and Experiments

The algorithm satisfies $(\epsilon, \delta)$-node-level differential privacy with provable utility bounds. The authors test it on:
- Logistic regression on two datasets
- A multi-layer neural network

Both experiments use the new algorithm as a drop-in replacement for DP-SGD in an end-to-end DP optimization pipeline, demonstrating that node-level privacy can be achieved without catastrophic utility loss.

## Significance

Node-level differential privacy has been studied theoretically but remained practically unattainable for general ML training tasks. This work closes that gap, providing a practical algorithm with rigorous guarantees. The use of Kashin representations may generalize to other private optimization problems beyond gradient descent.
