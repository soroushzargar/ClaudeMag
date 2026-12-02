# Beyond Group Size: The Spectral Geometry of Plackett-Luce Supervision

**Authors:** Anjan Goswami  
**Venue:** arXiv preprint  
**arXiv ID:** 2611.38105  
**Submitted:** November 27, 2026  
**URL:** https://arxiv.org/abs/2611.38105

---

## Summary

This paper develops a theoretical framework for understanding the information content of ranking supervision under the Plackett-Luce model. The central argument is that ranking data carries fundamentally richer structure than pairwise comparisons: under the Plackett-Luce model, a pair of candidates contributes information only while both remain in the ranking, introducing exposure-dependent information weighting that pairwise models ignore.

The author proves that the **Fisher information matrix of a complete ranking has an exact graph representation** with two components: (1) classical pairwise discriminability between candidates, and (2) an *exposure* term that scales the contribution of each pair based on how often both candidates are observed together in the ranking. Universal bounds on exposure are derived, and the exact Plackett-Luce Fisher operator is linked to a simpler reward-gap graph.

## Key Results

- The Fisher information operator for Plackett-Luce rankings admits a graph-spectral decomposition
- Universal bounds on exposure are derived and validated across 9,696 exact instances with no genuine violation
- The spectral bounds characterize the sample complexity of learning under ranking supervision
- The results apply to the ranking model itself and do not directly characterize scalar-reward objectives like GRPO's

## Technical Contributions

The paper provides a rigorous mathematical treatment of the Plackett-Luce likelihood's curvature. The Fisher information is expressed as:

$$\mathcal{F}(\theta) = \sum_{\sigma} P_\theta(\sigma) \nabla \log P_\theta(\sigma) \nabla \log P_\theta(\sigma)^\top$$

The author shows this decomposes into a discriminability graph (connecting candidates with large reward gaps) and an exposure graph (weighting each edge by how often both endpoints appear together). The spectral structure of this sum determines the effective learning signal available from a given ranking dataset.

## Implications for RLHF

The framework has direct implications for RLHF training. Many RLHF pipelines treat rankings as independent pairwise comparisons, which the analysis shows is information-suboptimal. The exposure bounds suggest that group size (the number of candidates ranked simultaneously) is not the primary driver of information content—the structure of which candidates appear together is what matters.

## Paper Scope

The 27-page paper includes 6 figures and 8 tables, covering both theoretical derivations and numerical experiments. It is licensed CC BY 4.0.
