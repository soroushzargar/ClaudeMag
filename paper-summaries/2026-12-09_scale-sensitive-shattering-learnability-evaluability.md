# Scale-Sensitive Shattering: Learnability and Evaluability at Optimal Scale

**Authors:** Shashaank Aiyer, Yishay Mansour, Shay Moran, Han Shao, Tom Waknine  
**Venue:** NeurIPS 2026 (Oral — Best Paper Award)  
**arXiv ID:** 2605.13684  
**Submitted:** May 2026 (v2 revised 29 Sep 2026)  
**URL:** https://arxiv.org/abs/2605.13684

---

## Summary

This paper resolves a nearly 30-year-old gap in statistical learning theory by establishing a tight, scale-sensitive version of the Fundamental Theorem of PAC Learning for real-valued function classes. The classical theorem for binary classifiers states that uniform convergence, agnostic learnability, and finite VC dimension are all equivalent. For real-valued functions, the natural analogue uses the fat-shattering dimension — a scale-sensitive combinatorial complexity measure — and was shown by Alon et al. (1997) to characterize learnability, but only up to a universal constant factor in the scale parameter.

The central contribution is showing that this constant-factor gap is unnecessary. For any bounded real-valued class H and any scale γ > 0, the paper proves that (1) uniform convergence at scale γ, (2) agnostic learnability at scale γ/2, and (3) finite fat-shattering dimension at every scale strictly larger than γ are mutually equivalent. The critical new direction is the implication from finite fat-shattering dimension to uniform convergence at the matching scale, which prior work could only establish at a scale inflated by a factor of roughly 10 or more.

As a secondary contribution, the paper derives sharp metric-entropy bounds: an O(log² n) upper bound holds at scale γ/2 and is sometimes tight, while an O(log n) bound holds at scale 2γ. The paper also applies the theory to integral probability metrics (IPMs), proving a sharp dichotomy: every bounded IPM is either estimable from samples or cannot be weakly approximated within any multiplicative factor c < 3; and 3-weak evaluability always holds.

## Key Insight

The fundamental bottleneck in prior work was that proofs converting fat-shattering dimension bounds into uniform convergence bounds passed through intermediate covering arguments that introduced a constant-factor scale loss. This paper shows that direct ℓ∞ covering bounds, constructed carefully at the target scale, avoid this loss entirely. The result is a perfect equivalence: the critical scale γ* at which fat-shattering dimension transitions from infinite to finite is exactly the scale at which learnability and uniform convergence kick in (up to the factor-2 gap between γ and γ/2 that is an artefact of the agnostic definition).

## Method

The proof proceeds through three main steps:

1. **From fat-shattering dimension to metric entropy:** The authors construct direct ℓ∞ ε-covers of the function class at scale 2γ from the assumption that the fat-shattering dimension is finite at scale γ. The cover has size at most exp(O(fat_H(γ) · log² n)), giving the O(log² n) metric entropy bound. The key technique is a combinatorial "scale-sensitive" shattering argument that tracks the scale at every node of a binary decision tree over sample points.

2. **From metric entropy to uniform convergence:** Sharp concentration inequalities (McDiarmid or bounded-differences) over the empirical covering number translate the metric-entropy bound into a uniform convergence guarantee at scale γ with sample complexity O(fat_H(γ) · log²(1/δ) / γ²).

3. **IPM dichotomy:** For an IPM defined by a bounded class H, the estimability question reduces to whether the empirical estimate concentrates. The factor-3 threshold emerges from the boundary between the O(log² n) regime (scale γ/2) and the O(log n) regime (scale 2γ): a class that is not estimable must lie in the intermediate zone where the metric entropy is super-logarithmic in n, precluding any c < 3 multiplicative approximation.

## Experimental Results

This is a purely theoretical paper with no experiments. The main contributions are:

- **Fundamental equivalence theorem:** UC at scale γ ↔ learnability at scale γ/2 ↔ fat_H(γ') < ∞ for all γ' > γ.
- **Sharp metric entropy:** O(log² n) at scale γ/2 is achievable and sometimes necessary; O(log n) at scale 2γ.
- **IPM dichotomy:** Every bounded IPM is either estimable or not 3-weakly evaluable, with 3-weak evaluability always guaranteed.
- **Aggregation closure:** Uniform convergence is closed under aggregation (finite mixtures, majority votes, etc.), a consequence of the scale-sensitive framework.

The tightness of the O(log² n) bound is demonstrated via explicit lower-bound constructions on appropriate function classes.

## Significance

This paper closes a fundamental open question in statistical learning theory that has stood since Alon et al. (1997). The clean equivalence at optimal scale is both aesthetically satisfying and practically useful: it shows that the right complexity measure for real-valued learning is the fat-shattering dimension at the exact scale of interest, with no hidden constant factors. The IPM application is immediately relevant to generative modelling and two-sample testing, where IPMs such as the Wasserstein distance and Maximum Mean Discrepancy are routinely used. The sharp factor-3 dichotomy gives a theoretical justification for why some IPMs are easier to estimate than others from finite samples.
