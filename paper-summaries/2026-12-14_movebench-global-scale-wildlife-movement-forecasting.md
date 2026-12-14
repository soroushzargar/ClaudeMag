# MoveBench: A Benchmark for Global-Scale Wildlife Movement Forecasting

### The First Large-Scale Benchmark for Probabilistic Animal Trajectory Prediction Across 110 Species and 127 Countries

**Authors:** Justin Kay, Sara Beery, et al.  
**Venue:** NeurIPS 2026 (Oral — Best Paper Award, Evaluations & Datasets Track)  
**arXiv:** [2609.15780](https://arxiv.org/abs/2609.15780)  
**Data:** https://data.csail.mit.edu/movebench

---

## Layer 1 — The Big Picture

**What problem does the paper solve, and how does it solve it?**

Understanding where animals will be in the future is a fundamental challenge for conservation biology, wildlife management, and ecological modeling. GPS telemetry devices now produce enormous quantities of animal movement data, but the field lacks a standard benchmark for evaluating computational forecasting methods — meaning researchers cannot compare models systematically, and practitioners cannot know which approach to trust.

**MoveBench** fills this gap. It consolidates 2.6 million GPS locations from 800+ individuals across 110 species in 127 countries, pairs these trajectories with 160 raster environmental covariates (land cover, climate, terrain, human footprint), and defines a rigorous probabilistic forecasting task: given an animal's location history, predict where it will be at a future time horizon. Critically, MoveBench evaluates forecast *distributions* rather than point predictions, using the **energy score** as the primary metric. The benchmark reveals several surprising findings: deep learning models do not consistently outperform simpler methods, models generalize better to future time windows than to unseen individuals, and environmental covariate selection has a large effect on accuracy.

---

## Layer 2 — Under the Hood

**Intuition behind the problem and method.**

Animal movement is inherently stochastic and context-dependent. An elk in winter cannot be treated the same as one in summer; a migratory bird follows landscape corridors that shift with weather. Prior benchmarks used either single-species datasets, deterministic evaluation (mean squared error of predicted vs. true location), or region-specific covariates — none provided a global, multi-species, probabilistic challenge.

MoveBench addresses this by:
1. **Data curation at scale:** Aggregating tracking data from 147 published studies, harmonizing projection systems, resampling to regular time steps, and aligning with environmental raster stacks.
2. **Probabilistic evaluation:** Requiring models to output a sample set (or parametric distribution) over future locations, scored by the energy score (a proper scoring rule that penalizes both calibration and sharpness).
3. **Split design:** Evaluating generalization along two axes — temporal (train on past, test on future within the same individuals) and individual (train on some animals, test on held-out animals of the same species).

---

## Layer 3 — The Math

**Formal foundation.**

The forecasting task is defined as follows. Given a trajectory history $\mathbf{h}_t = (l_{t-K}, \ldots, l_t)$ of GPS locations $l_t \in \mathbb{R}^2$ and environmental context $\mathbf{e}_t$, the model outputs a predictive distribution $\hat{P}$ over the future location $l_{t+\Delta}$. Evaluation uses the **energy score**:

$$\mathrm{ES}(\hat{P}, l^*) = \mathbb{E}_{\hat{P}}\left[\|X - l^*\|\right] - \frac{1}{2}\mathbb{E}_{\hat{P}}\left[\|X - X'\|\right]$$

where $X, X'$ are independent draws from $\hat{P}$ and $l^*$ is the observed future location. The energy score is a **proper scoring rule**: it is minimized in expectation only when $\hat{P}$ equals the true distribution $P^*$. For empirical evaluation, $\hat{P}$ is represented by $M$ samples $\{x_m\}_{m=1}^M$:

$$\widehat{\mathrm{ES}} = \frac{1}{M}\sum_m \|x_m - l^*\| - \frac{1}{2M^2}\sum_{m,m'}\|x_m - x_{m'}\|$$

---

## Experiments & Datasets

**Data split:** 80/20 temporal split within individuals; separate individual-level generalization split stratified by species.

**Models evaluated:** Random walk baseline, Brownian bridge, linear regression with covariates, gradient-boosted trees, LSTM, Transformer, neural diffusion model.

**Results:** No single model dominates. Simpler methods (Brownian bridge, linear models) are competitive with neural approaches on most species and horizons. The key performance driver is covariate selection: including relevant environmental layers (migration corridors, land cover) provides larger gains than model architecture choice. All methods show substantially worse individual-level generalization than temporal generalization, pointing to the importance of individual heterogeneity in movement ecology.
