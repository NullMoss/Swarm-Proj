# Live demo guide (about 5 minutes)

## The night before / morning of: set up your laptop (10 minutes, once)

You need Python 3.10 or newer (`python3 --version`; on Windows use `python`).

```bash
git clone https://github.com/NullMoss/swarm-proj
cd swarm-proj
python3 -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Set your key for this terminal window (it is never saved in the repo):

```bash
export GEMINI_API_KEY="your-key"     # Windows PowerShell: $env:GEMINI_API_KEY="your-key"
```

Check that everything works:

```bash
python demo.py --mock                # no internet or key needed; proves the code runs
python demo.py                       # replays a real example from the experiment (instant, no API calls)
python demo.py --question "A baker makes 24 muffins and sells 3/4 of them. He bakes 10 more. How many muffins does he have now?"
```

The last command makes real API calls (about 5 to 10). If it prints a "rate limited" or
"daily quota" message, use the cached examples instead (below); they come from the real run.

Tip: make your terminal font large and the window wide before the demo.

## The demo, step by step

**1. One sentence of context (15 s).**
"My project is a multi-agent system that solves math word problems from the GSM8K
benchmark. Three solver agents use different strategies, a critic checks their work,
they debate, and an aggregator votes."

**2. Show the architecture (30 s).** Open `figures/architecture.png` (or page 2 of the report)
and trace the arrows: problem -> three solvers -> critic -> revisions -> vote.

**3. Replay a problem where debate fixed a wrong answer (1.5 min).**

```bash
python demo.py            # problem test-12, the lemon tree (Example A in the report)
```

What happens: two of three solvers answer 12 (the break-even year) and one answers 13 (the first
year with profit). Plain voting would output the wrong 12. The critic flags the two 12s, the
solvers revise, and after a second round all three agree on 13, the correct answer.

Point out, as it prints:
* the three solvers' different strategies and that one or more got it wrong,
* the critic's verdict naming the exact wrong step,
* the solver that changes its answer after reading the critique,
* the final vote, and the comparison table at the bottom (single agent vs. CoT vs. vote vs. full system,
  with API calls and tokens for each).

**4. Run a live problem (1 min).** Ask the TA to give you a word problem, or use:

```bash
python demo.py --question "Sara has 3 times as many stickers as Tom. Together they have 48. Sara gives Tom 6 stickers. How many does Sara have now?"
```
(answer: 30). If all three solvers agree, point out the **early exit**: the critic is skipped and
only 3 calls are used. That is the efficiency optimization.

**5. Show the results (1 min).** Open `report/report.pdf`, Table 2 and Figure 2, and say:
"On 100 GSM8K problems, a single direct answer got 74%, chain-of-thought 95%, three-agent voting
96%, and the full system 97%. Debate never broke a correct answer, but the gain over
chain-of-thought is small and not statistically significant, and costs about 6 times the tokens.
The biggest lesson: same-model agents make the same mistakes, so the critic can't catch errors
all three share. Turning the critic on for every problem cost 30% more calls and fixed nothing,
which is why the early exit is the right optimization."

## Likely TA questions

See `docs/CODE_EXPLAINED.md` for the full walk-through. Short answers:

* **Why multiple agents and not one?** One model tends to confirm its own mistakes. Independent
  solvers make different mistakes, so a vote cancels many, and a separate critic can point to the
  exact wrong step so the solver fixes it instead of being out-voted.
* **Are they different models?** Same Gemini model, different roles (system prompts) and different
  information. Diversity comes from the strategy prompts.
* **How do they communicate?** A central orchestrator passes text: solutions to the critic, critique
  plus peers' solutions back to the solvers. Answers are parsed from a `#### N` line.
* **How do you resolve disagreements?** Up to 2 debate rounds, then majority vote, then the critic
  breaks ties.
* **What did you optimize?** Early exit when all solvers agree, revising only flagged or minority
  solvers, one critic call for all three solutions, caching and rate limiting.
* **How do you know debate helps and not just voting?** The vote baseline and the full system use the
  exact same first-round solutions, so the difference between them is only the critic and debate.
* **Is the difference significant?** We report 95% confidence intervals and an exact McNemar test;
  be honest about what the report says.
* **Where does it fail?** When all three solvers make the same mistake (early exit skips the critic),
  and when the critic wrongly flags a correct solution and talks a solver out of it.
* **What would you do next?** Different models per agent for more diversity, a tool-using calculator
  agent, and a learned rule for when to call the critic.
