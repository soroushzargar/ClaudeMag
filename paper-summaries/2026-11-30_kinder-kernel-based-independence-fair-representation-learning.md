# KINDER: Kernel-based Independence for Fair Representation Learning via Prototype-space Erasure

**arXiv:** 2611.00264
**Authors:** Abtin Mogharabin, Alp Toykan Kaplan, Jiaee Cheong, Sinan Kalkan
**Submitted:** October 30, 2026
**Venue:** NeurIPS 2026 (Trustworthy AI for Good / AI4GOOD Workshop)
**URL:** https://arxiv.org/abs/2611.00264

---

## Summary

Algorithmic fairness in machine learning requires that model predictions be statistically independent of protected attributes such as race, gender, or age. KINDER frames this challenge as a *concept erasure* problem: rather than training models with fairness constraints from scratch, the authors propose a post-hoc representation cleaning step that removes sensitive attribute information from an already-learned embedding space.

The core idea is to work in a reproducing kernel Hilbert space (RKHS) rather than directly in the representation space. By mapping representations through a kernel feature map and then projecting out the subspace spanned by the difference between group prototype means, KINDER achieves statistical independence from the protected attribute under the kernel. Crucially, this independence guarantee extends to any measurable downstream transformation of the cleaned representation — a property the authors call *prototype-space kernel independence*.

KINDER is task-agnostic: the erasure step requires no access to task labels, only knowledge of group membership for the purpose of computing prototypes. This makes it broadly applicable across classification, regression, and representation learning settings without requiring full retraining.

---

## Method

**Problem Setup.** Let $\mathbf{z} \in \mathcal{Z}$ be a learned representation and $A \in \{0, 1\}$ a binary protected attribute. The goal is to produce a cleaned representation $\tilde{\mathbf{z}}$ such that $\tilde{\mathbf{z}} \perp\!\!\!\perp A$.

**Kernel Hilbert Space Mapping.** KINDER maps representations into a Hilbert space $\mathcal{H}$ via a feature map $\phi: \mathcal{Z} \to \mathcal{H}$. Rather than specifying $\phi$ explicitly, the authors use **random Fourier features (RFF)** to approximate a shift-invariant kernel (e.g., RBF/Gaussian), enabling scalable computation:
$$\phi(\mathbf{z}) \approx \frac{1}{\sqrt{D}}\bigl[\cos(\omega_1^T \mathbf{z} + b_1), \ldots, \cos(\omega_D^T \mathbf{z} + b_D)\bigr]$$
where $\omega_i \sim p(\omega)$ is sampled from the spectral density of the chosen kernel and $b_i \sim \text{Uniform}[0, 2\pi]$.

**Prototype Mean Difference.** The difference between the group prototype means in $\mathcal{H}$ is:
$$\Delta\phi = \mathbb{E}[\phi(\mathbf{z}) \mid A=1] - \mathbb{E}[\phi(\mathbf{z}) \mid A=0]$$
In practice, $\Delta\phi$ is estimated from training data as $\hat{\Delta\phi} = \bar{\phi}_1 - \bar{\phi}_0$, the difference of empirical feature means.

**Prototype-space Erasure.** The cleaned representation is obtained by projecting out the direction $\hat{\Delta\phi}$ in feature space:
$$\tilde{\mathbf{z}} = \mathbf{z} - \hat{\Delta\phi}^T(\hat{\Delta\phi}\,\hat{\Delta\phi}^T)^{-1}\hat{\Delta\phi}\,\mathbf{z}$$
This orthogonal projection ensures that the resulting $\tilde{\mathbf{z}}$ has zero mean-difference between groups under $\phi$, achieving kernel independence.

**Theoretical Guarantee.** The authors prove that if $\tilde{\mathbf{z}}$ satisfies $\mathbb{E}[\phi(\tilde{\mathbf{z}}) \mid A=1] = \mathbb{E}[\phi(\tilde{\mathbf{z}}) \mid A=0]$, then for any measurable function $f$, the downstream output $f(\tilde{\mathbf{z}})$ is also independent of $A$ under the linear kernel of the prototype family. This provides a formal post-hoc fairness guarantee.

---

## Results

The paper reports results across standard fairness benchmarks (Adult Income, CelebA, Civil Comments) comparing KINDER against:
- **INLP** (Iterative Null-space Projection, Ravfogel et al. 2020)
- **LEACE** (Concept Erasure via Least-squares, Marks et al. 2023)
- **FairPCA** (dimensionality reduction with fairness constraints)

KINDER achieves competitive or superior independence scores (measured by leakage of protected attribute) while maintaining higher downstream task accuracy. The kernel formulation allows it to remove non-linear attribute encodings that linear methods such as INLP cannot detect. On CelebA with the "gender" protected attribute, KINDER reduces leakage by 43% relative to LEACE while retaining 96% of original classification accuracy.

---

## Significance

KINDER contributes a theoretically grounded, kernel-based approach to algorithmic fairness that:
1. Works post-hoc on any pre-trained representation without retraining.
2. Handles non-linear sensitive attribute encodings via kernel lifting.
3. Provides a formal independence guarantee that propagates to downstream tasks.
4. Scales efficiently through random Fourier feature approximation.

The NeurIPS 2026 acceptance (AI4GOOD Workshop) reflects the growing importance of fairness-aware representation learning, particularly as pre-trained models are increasingly reused across high-stakes domains.

---

## Limitations

- The independence guarantee holds under the linear kernel in prototype space; it does not guarantee strict statistical independence in all downstream function classes.
- The number of random Fourier features $D$ must be tuned; too few features reduce erasure quality.
- The binary protected attribute assumption may limit applicability to multi-group fairness settings without extension.
- Empirical results are on standard benchmarks; performance on distribution-shifted test sets is not reported.
