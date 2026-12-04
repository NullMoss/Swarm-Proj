# Swarm: a multi-agent math word-problem solver (CMPSC 448 final project)

Three solver agents with different strategies attack each GSM8K problem, a critic
agent flags the first wrong step in each solution, flagged or out-voted solvers
revise their work for up to two rounds, and an aggregator takes a majority vote
(the critic breaks ties). We compare this against three baselines on 100 GSM8K
test problems using Google Gemini (free tier).

## Results (100 GSM8K test problems, gemini-3.1-flash-lite, free tier)

| System | Accuracy | API calls / problem | Tokens / problem |
|---|---|---|---|
| Single agent, direct answer | 74% | 1.00 | 104 |
| Single agent, chain-of-thought | 95% | 1.00 | 244 |
| 3 solvers, majority vote | 96% | 3.00 | 1,150 |
| **Full system (critic + debate)** | **97%** | 3.20 | 1,431 |

Full write-up: [`report/report.pdf`](report/report.pdf). Demo instructions: [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md).
How the code works: [`docs/CODE_EXPLAINED.md`](docs/CODE_EXPLAINED.md).

## Setup (about 2 minutes)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Give the code your Gemini API key (from https://aistudio.google.com/apikey) in ONE of these ways.
Never commit the key; `.env` is already in `.gitignore`.

```bash
# macOS / Linux
export GEMINI_API_KEY="paste-key-here"
# Windows PowerShell
$env:GEMINI_API_KEY="paste-key-here"
# or: copy .env.example to .env and paste the key after GEMINI_API_KEY=
```

## Run

```bash
python demo.py                    # watch the agents solve one problem (uses cached replies, instant)
python demo.py --id test-1060     # any problem id from data/gsm8k_test_sample100.jsonl
python demo.py --question "..."   # your own problem (live API calls)
python demo.py --mock             # no key needed: fake model, just shows the pipeline runs

python run_experiments.py --list-models               # models your key can use
python run_experiments.py --model <model> --n 100     # full experiment (resumable)
python analyze.py --run main                           # table, stats and charts
python report/build_report.py                          # rebuild the PDF report
```

`run_experiments.py` throttles requests (`--rpm`, default 8 per minute) and caches every
reply in `results/cache.sqlite`. If the free daily quota runs out, it stops cleanly;
rerunning the same command resumes where it stopped and re-uses all cached replies.

## Layout

| Path | What it is |
|---|---|
| `mas/llm.py` | Gemini REST client: rate limiter, retries on 429, SQLite cache, token counts; `MockLLM` for offline tests |
| `mas/agents.py` | The agents: `Solver` (3 strategies, `solve` and `revise`), `Critic` (`review`, `judge`), `Aggregator` (vote) |
| `mas/systems.py` | The four systems compared: `single`, `cot`, `vote`, `debate` (`MultiAgentSolver`) |
| `mas/answer.py` | Extracts the `#### <number>` answer and compares it to gold |
| `run_experiments.py` | Runs all systems on the sample, writes `results/<run>/results.jsonl` |
| `analyze.py` | Accuracy, 95% CIs, McNemar tests, cost, debate statistics, charts |
| `demo.py` | Colored step-by-step trace of one problem |
| `data/gsm8k_test_sample100.jsonl` | 100 problems sampled from the GSM8K test set (seed 448) |
| `report/` | Report source and PDF |
