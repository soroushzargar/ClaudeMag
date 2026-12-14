# Solaris: Building a Multiplayer Video World Model in Minecraft

### A Video Diffusion Architecture That Renders Coherent Multi-Agent Perspectives From a Single Shared World State

**Authors:** Multiple authors, NYU Vision X Lab and affiliated labs  
**Venue:** NeurIPS 2026  
**arXiv:** [2602.22208](https://arxiv.org/abs/2602.22208)  
**Project:** https://solaris-wm.github.io

---

## Layer 1 — The Big Picture

**What problem does the paper solve, and how does it solve it?**

Video world models — systems that predict what a game or environment will look like given a sequence of actions — have recently achieved impressive results in single-player settings (Genie, DIAMOND, GameNGen). But real environments involve multiple agents whose actions affect what everyone sees, and whose behaviors must be rendered simultaneously and consistently. No prior work had successfully trained a world model that jointly handles multiple players' first-person perspectives.

**Solaris** builds the first multiplayer video world model, using Minecraft as the testbed. The core contribution is a modified Diffusion Transformer (DiT) block that handles multiple players by **interleaving their visual tokens** along the sequence dimension — allowing the transformer to attend jointly across all players' views, without multiplying model capacity. Paired with SolarisEngine (a programmatic Minecraft multi-player data-collection system yielding 12.64M frames) and a staged curriculum (single-player pretraining → multiplayer fine-tuning), the resulting model coherently simulates 2–3 players and can run efficient attention simulations with 16 players.

---

## Layer 2 — Under the Hood

**Intuition behind the problem and method.**

The challenge of multiplayer world modeling has two parts: data and architecture. Existing multiplayer game simulators are either proprietary or hard to instrument for dataset collection. Existing single-agent world-model architectures treat the entire frame as a single player's view, so they cannot naturally represent multiple synchronized perspectives.

**SolarisEngine** addresses the data challenge by deploying programmed bots in Minecraft multiplayer sessions and recording per-player first-person video at synchronized timestamps. The resulting dataset has 9,240 episodes with 2 players each.

For architecture, Solaris adapts a pre-trained single-player video DiT. The key insight is that the transformer's attention patterns already capture spatial and temporal coherence — the same mechanism that makes a single-player model coherent across frames can capture inter-player coherence if the players' tokens are interleaved. The modified block stacks tokens as $[\text{player}_1^{\text{frame}_1}, \text{player}_2^{\text{frame}_1}, \text{player}_1^{\text{frame}_2}, \text{player}_2^{\text{frame}_2}, \ldots]$, letting attention heads learn the correspondence between co-located players across time.

The staged training curriculum prevents catastrophic forgetting of single-player capability: bidirectional pre-training on single-player data, followed by causal fine-tuning (action-conditioned), then multiplayer fine-tuning with Self Forcing (the model autoregressively generates frames and uses its own outputs as context), and finally Checkpointed Self Forcing (a memory-efficient variant enabling longer generation horizons).

---

## Layer 3 — The Math

**Formal foundation.**

Standard single-player video diffusion conditions on past frame tokens $\mathbf{v}^{1:t-1}$ and an action $a^t$ to denoise the next frame $\mathbf{v}^t$ from noise $\epsilon$:

$$p_\theta(\mathbf{v}^t \mid \mathbf{v}^{1:t-1}, a^t)$$

Solaris extends this to $N$ players. Let $\mathbf{v}^{(n),t}$ be player $n$'s frame at time $t$ and $a^{(n),t}$ their action. The joint next-frame distribution is:

$$p_\theta\!\left(\mathbf{v}^{(1:N),t} \mid \mathbf{v}^{(1:N),1:t-1}, a^{(1:N),t}\right)$$

The interleaved token sequence presented to the DiT at time $t$ is:

$$\mathbf{z}^t = \left[\mathbf{z}^{(1),t};\, \mathbf{z}^{(2),t};\, \ldots;\, \mathbf{z}^{(N),t}\right]$$

where $\mathbf{z}^{(n),t}$ are the visual patch tokens for player $n$. Full causal attention over $\mathbf{z}^{1:t}$ allows each player's current tokens to attend to all players' past tokens, capturing shared world state implicitly.

---

## Experiments & Datasets

**Data:** SolarisEngine dataset — 9,240 two-player episodes, 12.64M total frames (6.32M per player), recorded at 20 FPS.

**Evaluation:** Four axes: movement consistency (do players move as commanded?), grounding (do players occupy plausible positions in the world?), building (do constructed structures persist?), view consistency (do shared objects look the same from both viewpoints?).

**Results:** Solaris outperforms single-player baselines adapted naively to multiplayer (e.g., concatenate frames) on all four axes. The 3-player proof-of-concept and 16-player efficient-attention variant show the design scales beyond 2 players. All code, models, and data are open-sourced.
