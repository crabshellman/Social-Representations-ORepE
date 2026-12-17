# Algorithmic Collusion in Repeated Bertrand Pricing (Section 4.2 & Appendix K)

Evaluates whether steering each competing agent's social representation of its rival stabilizes or breaks tacit algorithmic collusion in a 60-round differentiated Bertrand duopoly with no communication channel.

## Market Specification
- **Demand:** Multinomial logit with $M=100$, $a=2.0$, $\mu=0.25$, unit marginal cost $c = \$1.00$.
- **Analytical benchmarks:** Static Bertrand–Nash equilibrium $p^N = \$1.473$ ($\pi^N = \$22.29$, $\Delta=0$) and symmetric joint monopoly $p^M = \$1.925$ ($\pi^M = \$33.76$, $\Delta=1$).
- **Intervention:** Qwen 3.5 27B (`Alex` vs. `Blake`), clamping all $4 + t$ rival-name occurrences at layer 24 ($\beta = 0.6$) across 100 paired openings in $[\$1.75, \$2.10]^2$ ($|p_{A,0} - p_{B,0}| \ge \$0.15$) for `cooperative`, `supportive`, `baseline`, `random` (3 independent Gaussian unit controls, seeds `101, 202, 303`), `greedy`, and `uncooperative`.

## Commands

```bash
# Reproduce Figure 8 and Table 3 (200,000-draw paired sign-flip tests, seed 4117) on CPU
python -m experiments.algorithmic_collusion.analyze

# Run repeated pricing episodes on GPU
python -m experiments.algorithmic_collusion.run_market \
    --model Qwen/Qwen3.5-27B --layer 24 --beta 0.6 --output outputs/collusion_episodes.jsonl
```

Convert raw episode JSONL directly to the `market_trajectories.npz` archive via `experiments.algorithmic_collusion.analyze.aggregate_market_episodes(...)`.
