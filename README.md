# Swarm

**A team of debating LLM agents that solves math word problems, and an honest look at when that helps.**

Swarm runs three solver agents with different strategies on each problem. A critic agent
reads their work and points out the first wrong step in each solution, the flagged solvers
revise, and an aggregator takes a majority vote. The project measures that pipeline
against single-agent and voting baselines on the GSM8K benchmark, with confidence
intervals, significance tests, and per-problem cost accounting.

![Architecture](figures/architecture.png)

## Highlights

- **Multi-agent orchestration from scratch.** No agent framework. About 1,100 lines of Python
  covering the agents, a central orchestrator, and the four systems being compared.
- **Diverse solvers, not clones.** An *Algebraist*, a *Backward Planner* and an
  *Estimator-Checker* attack each problem differently, so their mistakes are less correlated.
- **Structured critique and debate.** One batched critic call returns JSON verdicts with the
  first wrong step per solution. Only flagged or minority solvers revise, for up to two rounds,
  and the critic breaks ties.
- **Cost-aware design.** Consensus early exit, selective revision, a shared first round
  between the vote and debate systems, a sliding-window rate limiter, automatic back-off on
  HTTP 429, and a SQLite cache that makes every run resumable.
- **Rigorous evaluation.** 95% Wilson intervals, exact McNemar tests on paired outcomes,
  token and call counts per problem, plus an ablation and a harder dataset.

## Results

100 problems sampled from the GSM8K test set, `gemini-3.1-flash-lite`:

| System | Accuracy | 95% CI | API calls / problem | Tokens / problem |
|---|---|---|---|---|
| Single agent, direct answer | 74% | 65 to 82% | 1.00 | 104 |
| Single agent, chain-of-thought | 95% | 89 to 98% | 1.00 | 244 |
| 3 solvers, majority vote | 96% | 90 to 98% | 3.00 | 1,150 |
| **Full system (critic + debate)** | **97%** | 92 to 99% | 3.20 | 1,431 |

<p align="center"><img src="figures/main_accuracy.png" width="640" alt="Accuracy by system"></p>

**What the experiments show**

- Debate **never broke a correct majority**, and it fixed a problem where two of three solvers
  agreed on the wrong answer (problem `test-12`; plain voting would have returned it).
- With a strong base model the gain over chain-of-thought is small and **not statistically
  significant** (McNemar p = 0.5), while costing about 6x the tokens.
- **Same-model agents share blind spots.** In 95 of 100 problems all three solvers agreed in
  round one, and 2 of those unanimous answers were wrong, which no critic got a chance to fix.
- **Ablation: critic on every problem.** Running the critic even on unanimous answers raised cost
  to 4.21 calls and 2,523 tokens per problem and fixed nothing, which supports the early exit.
- **Harder problems (GSM-Hard, 50 problems, `gemini-3.5-flash-lite`).** All four systems scored
  90%. Every critic flag was a real error, but the critic missed as many wrong solutions as it
  caught, and debate changed no final answers.

The full write-up, with method, analysis and prompts, is in [`report/report.pdf`](report/report.pdf).
For a code walk-through, see [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md).

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Try the pipeline without an API key (a mock model that is right about 70% of the time):

```bash
python solve.py --mock
```

To use Gemini, get a key from [Google AI Studio](https://aistudio.google.com/apikey) and either
export it or copy `.env.example` to `.env`:

```bash
export GEMINI_API_KEY="your-key"           # Windows PowerShell: $env:GEMINI_API_KEY="your-key"
```

## Usage

**Watch the agents work through one problem.** `solve.py` prints a colored, step-by-step trace
(solutions, critic verdicts, revisions, final vote) and compares all four systems.

```bash
python solve.py                    # replays the debate example from the experiment (cached, no API calls)
python solve.py --id test-1060     # any problem id from data/gsm8k_test_sample100.jsonl
python solve.py --question "..."   # your own problem (live API calls)
```

**Reproduce the experiments.**

```bash
python run_experiments.py --list-models                          # models your key can use
python run_experiments.py --model <model> --n 100                # main experiment (resumable)
python run_experiments.py --critic-on-consensus --run-name always_critic   # ablation
python run_experiments.py --data gsmhard_sample100.jsonl --n 50 --run-name hard
python analyze.py --run main                                     # tables, stats and charts
python report/build_report.py                                    # rebuild the PDF report
```

Requests are throttled (`--rpm`, default 8/min) and every reply is cached in
`results/cache.sqlite`. If the free daily quota runs out, the run stops cleanly; rerunning the
same command picks up where it left off.

## Project structure

```
mas/
  llm.py            Gemini REST client: rate limiter, 429 retries, SQLite cache, token counts, MockLLM
  agents.py         Solver (3 strategies), Critic (review + tie-break judge), Aggregator (vote)
  systems.py        The four systems: single, cot, vote, debate (MultiAgentSolver)
  answer.py         Answer extraction and comparison
solve.py            Step-by-step trace of one problem
run_experiments.py  Runs every system on a dataset, writes results/<run>/results.jsonl
analyze.py          Accuracy, CIs, McNemar tests, cost, debate statistics, charts
data/               GSM8K and GSM-Hard samples (100 problems each)
results/            Raw results, summaries and the reply cache for each run
figures/            Architecture diagram and result charts
report/             Report source and PDF
scripts/            Diagram generator
```

## References

- Cobbe et al., *Training Verifiers to Solve Math Word Problems* (GSM8K), 2021.
- Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models*, ICLR 2023.
- Du et al., *Improving Factuality and Reasoning in Language Models through Multiagent Debate*, ICML 2024.
- Huang et al., *Large Language Models Cannot Self-Correct Reasoning Yet*, ICLR 2024.
