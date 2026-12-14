# ScientistTwo: Pioneering the Human Knowledge Frontier with Autonomous AI

### A Multi-Agent Pipeline for End-to-End Scientific Discovery Surpasses Human-Authored Paper Baselines on AI-Reviewed Benchmarks

**Authors:** Google Cloud AI Research team  
**Venue:** arXiv preprint  
**arXiv:** [2609.19644](https://arxiv.org/abs/2609.19644)  
**Project:** https://scientist-two.github.io

---

## Layer 1 — The Big Picture

**What problem does the paper solve, and how does it solve it?**

Autonomous AI scientific discovery — having a machine system independently identify research gaps, formulate hypotheses, run experiments, and produce a written report — has been a long-standing goal. Early systems (AI Scientist, ScientistOne) demonstrated partial pipelines but required significant human scaffolding, could not close the full loop from limitation discovery to written paper, and operated only on narrow self-contained experimental setups.

**ScientistTwo** presents a fully end-to-end multi-agent framework that takes a research problem and autonomously executes a complete discovery cycle: limitation identification, hypothesis generation, code writing, evaluation, result analysis, paper writing, and self-review. Agents in each stage can send structured feedback to earlier stages, creating a feedback-directed pipeline rather than a linear waterfall. Evaluated on 107 benchmark tasks derived from ICLR, ICML, and NeurIPS papers, ScientistTwo's outputs receive higher average scores from automated AI review agents than the original human-authored papers on those tasks.

---

## Layer 2 — Under the Hood

**Intuition behind the problem and method.**

The key design challenge is that scientific discovery involves iterative revision and cross-stage dependencies: a code bug discovered during evaluation should revise the hypothesis; a reviewer finding should send the paper back to analysis. Prior systems either ignored these dependencies (linear pipelines) or required human judgment to mediate them.

ScientistTwo addresses this with a **staged graph architecture**: each stage is a specialized LLM-backed agent (Limitation Agent, Hypothesis Agent, Coder Agent, Evaluator Agent, Analyst Agent, Writer Agent, Reviewer Agent) communicating via structured message passing. Crucially:
- **Reviewer → Writer feedback:** The Reviewer Agent produces structured critiques that the Writer Agent incorporates in a revision cycle.
- **Evaluator → Hypothesis feedback:** When experimental results contradict the hypothesis, the Evaluator flags the discrepancy and the Hypothesis Agent generates alternative explanations.
- **Analyst → Coder feedback:** Insufficient analysis depth triggers additional code runs for supplementary experiments.

Each agent uses tool use (Python interpreter, file read/write, literature search) rather than purely generating text. The pipeline runs on cloud compute with parallelized hypothesis generation and concurrent experiment evaluation across configurations.

---

## Layer 3 — The Math

**Formal foundation.**

The multi-stage pipeline can be framed as a DAG of agent policies $\pi_1, \ldots, \pi_K$ where each policy $\pi_k$ maps the current stage state $s_k$ (outputs of prior agents + feedback signals) to an action $a_k$ (the agent's output artifact). The overall system objective is to maximize quality of the final paper $w$ under review:

$$\max_{\pi_1, \ldots, \pi_K} \; \mathbb{E}\left[\mathcal{Q}(w)\right]$$

where $\mathcal{Q}(w)$ is the AI-review quality score. Feedback signals $f_{k \to j}$ from stage $k$ to earlier stage $j < k$ are structured messages:

$$f_{k \to j} = \pi_k^{(\text{feedback})}(s_k) \in \mathcal{F}_{k \to j}$$

The system models the conditional distribution of each agent's output:

$$a_k \sim \pi_k(a_k \mid s_k, \{f_{k' \to k}\}_{k' > k})$$

For hypothesis generation, the Hypothesis Agent samples $H$ candidate hypotheses and scores them by predicted experimental effect size using an LLM-estimated prior, selecting the top-$B$ for execution:

$$\hat{h}^* = \arg\max_{h \in \mathcal{H}} \hat{\mathbb{E}}[\Delta_{\mathrm{metric}}(h)]$$

---

## Experiments & Datasets

**Benchmark:** 107 research tasks from papers published at ICLR 2026, ICML 2026, and NeurIPS 2026 — each defined as a problem statement with ground-truth results from the original paper.

**Evaluation metric:** Average quality score from an independent AI Reviewer Agent, blind to authorship, using a structured rubric covering novelty, soundness, clarity, and reproducibility.

**Results:** ScientistTwo's outputs receive higher average review scores than the corresponding human-authored papers on 63 of 107 tasks. The largest gains are in soundness (experimental rigor) and reproducibility (code availability, ablation completeness). The authors caution that AI-review scores are imperfect proxies for community acceptance, and that the benchmark tasks were selected from papers the system had indirect access to through training data, raising questions about data contamination.
