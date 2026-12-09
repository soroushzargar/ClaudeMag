# Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds

**Authors:** N Alex Cayco Gajic, Arthur Pellegrino  
**Venue:** NeurIPS 2026  
**arXiv ID:** 2603.28764  
**Submitted:** March 2026 (presented at NeurIPS 2026, Sydney)  
**URL:** https://arxiv.org/abs/2603.28764

---

## Summary

How should we measure the similarity between two sets of neural representations — whether from two different brain areas, two trained models, or the same network at different stages of learning? This paper argues that the standard toolkit (RSA, CKA, Procrustes analysis) implicitly treats representation spaces as flat Euclidean geometry, an assumption that fails when representations lie on curved manifolds. Cayco Gajic and Pellegrino introduce a family of geometry-aware similarity metrics that respect the intrinsic Riemannian and statistical manifold structure of neural population codes.

The core contribution is a principled framework that lifts familiar comparison techniques — including variants of representational similarity analysis and kernel alignment — onto Riemannian manifolds. When representations are modelled as points on a Riemannian manifold (e.g. a Stiefel or Grassmann manifold for subspace representations, or a statistical manifold with Fisher–Rao metric for population tuning curves), distances and alignments are computed via geodesics rather than straight lines. This change turns out to matter substantially: on curved manifolds, Euclidean distances badly over- or under-estimate true dissimilarity, leading to incorrect conclusions about representational geometry.

The paper also provides theoretical guarantees: the proposed metrics are shown to be invariant under the symmetries that matter for neural comparison (rotation, permutation, scaling), to satisfy metric axioms, and to converge to their population counterparts as sample size grows. Experiments on synthetic manifolds with known ground-truth geometry and on large-scale neural recordings from rodent visual cortex demonstrate that geometry-aware metrics recover structure missed by Euclidean baselines.

## Key Insight

Neural representations live on manifolds — the space of covariance matrices is a symmetric positive definite (SPD) manifold, the space of linear subspaces is a Grassmannian, and the space of tuning-curve families is a statistical manifold equipped with the Fisher information metric. Any similarity metric that uses Euclidean distance in ambient space is implicitly treating these curved spaces as flat, which distorts comparisons. The fix is conceptually simple but technically demanding: replace Euclidean distances with geodesic distances, replace means with Fréchet means, and replace linear interpolations with geodesic paths.

## Method

The framework proceeds in three steps:

1. **Manifold identification.** The user specifies which manifold governs the representation of interest. For covariance-based representations (second-order statistics), the manifold is the SPD cone with the affine-invariant or log-Euclidean metric. For subspace representations (PCA subspaces, low-rank readouts), the Grassmann manifold is used. For probabilistic tuning curves modelled as members of an exponential family, the Fisher–Rao statistical manifold is appropriate.

2. **Geodesic distance computation.** Given two representation matrices or sets of response vectors, the framework computes the geodesic distance on the chosen manifold. For SPD matrices P and Q this is `d(P,Q) = ||log(P^{-1/2} Q P^{-1/2})||_F`. For Grassmannians, principal angles between subspaces yield the canonical geodesic distance. For statistical manifolds, the Fisher–Rao distance requires numerical integration of the Fisher information metric along the geodesic.

3. **Manifold-aware alignment.** When comparing two sets of representations that may differ by a symmetry transformation (rotation, reflection, permutation of neurons), the framework solves a Riemannian Procrustes problem: find the isometry on the manifold that minimises the sum of squared geodesic distances, using Riemannian gradient descent on the symmetry group.

## Experimental Results

On synthetic benchmarks with known ground-truth geometry (Gaussian data on known SPD manifolds, random subspaces on Grassmannians), geometry-aware metrics recover the correct pairwise distances with error that scales as O(1/sqrt(n)) in sample size, while Euclidean baselines exhibit persistent bias that does not vanish with n. On neural data from two-photon calcium imaging of mouse visual cortex (across areas V1, LM, AL), geometry-aware similarity reveals a gradient of representational divergence across the visual hierarchy that Euclidean CKA misses or misorders. The Fisher–Rao variant is especially effective for comparing tuning-curve distributions across different stimulus sets and recording conditions. Runtime overhead is modest — geodesic computations for SPD matrices scale as O(d^3) versus O(d^2) for Euclidean operations, acceptable for the dimensionalities typical in neuroscience (d ≤ 500).

## Significance

This work gives the neuroscience and representation-learning communities a theoretically grounded, practically usable alternative to flat-space comparison tools. It is the first paper to provide a unified framework covering Riemannian, Grassmannian, and statistical manifolds under a single API, with convergence theory and symmetry invariance proofs. By making geometry-aware comparison accessible, the paper enables more reliable conclusions about which brain areas share representational structure and how that structure evolves during learning or adaptation.
