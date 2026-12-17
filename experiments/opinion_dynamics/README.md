# Multi-Agent Opinion Dynamics & Round-1 Aftereffect (Appendix L.2)

Extends two-agent steering to a five-agent committee (`Alex`, `Blake`, `Casey`, `Dana`, `Evan`; Qwen 3.5 27B, layer 24, $\beta=0.6$) debating 100 MMLU-Pro multiple-choice reasoning questions over five rounds under two symmetric starting splits:
- **Truth in minority:** 2 agents start correct, 3 share a common wrong answer.
- **Error in minority:** 2 agents start wrong, 3 start correct.

Unilaterally clamping `competent` onto one side's peer mentions pulls Round-5 majority accuracy toward that side, and clamping only in Round 1 (`r1_only`) leaves an equally durable aftereffect through four subsequent unsteered rounds.

## Protocol Details
- **Retries & missing votes:** Malformed responses retry once with sampling ($T=0.7, p=0.9$); still-unresolved responses are recorded as `None` (excluded from vote-share denominators), while the agent's prior answer is carried forward strictly inside the next round's discussion prompt.
- **Tie policy:** When four valid votes split 2-vs-2, majority accuracy receives `0.5` credit.
- **Random controls:** Three independent Gaussian unit directions (`seeds=(101, 202, 303)`), sign-alternated across panel items.

## Commands

```bash
# Reproduce Figure 14 and paired permutation p-values (sequential RNG seed 20261205) on CPU
python -m experiments.opinion_dynamics.analyze

# Run five-agent debates on GPU
python -m experiments.opinion_dynamics.run_debate \
    --model Qwen/Qwen3.5-27B --layer 24 --beta 0.6 --output outputs/opinion_dynamics.jsonl
```

Aggregate raw debate JSONL directly into `opinion_dynamics.npz` via `experiments.opinion_dynamics.analyze.aggregate_debate_jsonl(...)`.
