# Minimax Optimal Adversarial Reinforcement Learning

**Authors:** Yudan Wang, Kaiyi Ji, Ming Shi, Shaofeng Zou  
**Venue:** ICLR 2026  
**arXiv ID:** 2611.38536  
**Submitted:** November 28, 2026  
**URL:** https://arxiv.org/abs/2611.38536

---

## Summary

This paper studies episodic Markov decision processes (MDPs) in which an adversary can change the transition kernel at every episode, a setting known as adversarial MDPs. The authors develop an algorithm with a matching lower bound, establishing the first minimax optimal regret bound for this problem.

Prior work achieved regret bounds of the form $\tilde{O}(\sqrt{K} + \Delta)$, where $K$ is the number of episodes and $\Delta$ quantifies the total variation in transition dynamics across episodes. When the adversary is highly dynamic, $\Delta$ can grow linearly with $K$, making those bounds vacuous. The main contribution of this paper is an algorithm and lower bound that characterize the exact minimax regret rate.

## Setting

The episodic MDP has $H$ steps per episode, $S$ states, and $A$ actions. At the start of each episode $k$, an adversary (adaptive or oblivious) selects the transition kernel $P_k$. The learner then executes a policy $\pi_k$ and observes the resulting trajectory. The regret measures cumulative suboptimality relative to the best fixed policy in hindsight, computed against the actual transition sequence realized during learning.

## Main Contributions

1. **Minimax optimal algorithm:** An efficient algorithm achieving the optimal regret rate, using a variance-aware policy optimization approach combined with careful handling of the adversarial dynamics structure.
2. **Matching lower bound:** A lower bound construction showing that no algorithm can do better than the achieved rate in the worst case over adversary strategies.
3. **Tight dependence on dynamics variation:** The optimal rate characterizes precisely how much the adversarial variation $\Delta$ costs, closing open questions from prior work.

## Technical Approach

The algorithm builds on the framework of optimistic value iteration but incorporates variance-aware bonuses that correctly account for the non-stationarity of the transition kernels. The key insight is a decomposition of regret into a stochastic component (handled by standard variance-aware bounds) and an adversarial component (handled by tracking variation in the value functions induced by the changing dynamics).

## Significance

This work, accepted at ICLR 2026, closes a gap in the theoretical understanding of RL under non-stationarity. The minimax optimality guarantee means that the algorithm is unimprovable in a worst-case sense, providing a solid foundation for practical algorithms in environments with changing dynamics such as robotics, economics, and competitive multi-agent settings.
