# How the code works (for answering TA questions)

## The one-sentence version
Three LLM "solver" agents solve the same math word problem in three different ways, a
"critic" agent checks their work and points out the first mistake in each, the solvers
that were flagged (or out-voted) fix their solutions, and an aggregator takes a majority
vote. All agents are the same Gemini model; they differ only in their role prompt and
in what information they are shown.

## Why multiple agents?
* A single model call makes "slips" (an arithmetic error, a misread condition). Those
  slips are mostly independent between attempts, so several attempts plus a vote catch
  many of them (this is the "vote" baseline).
* Different strategies (algebra / working backwards / estimate-then-check) make the
  attempts *more* independent than just sampling the same prompt three times, so their
  errors are less correlated.
* Voting cannot fix a problem where the majority is wrong. A critic that inspects the
  steps can, by telling a wrong solver *where* it went wrong. That is what debate adds.

## Walk-through of one problem (`mas/systems.py`, `MultiAgentSolver.run`)
1. **Solve.** Each `Solver` gets the problem and its strategy as a system prompt, and
   must end with `#### <number>`. (3 API calls.)
2. **Vote baseline.** `Aggregator.vote` groups equal answers. The biggest group wins;
   on a tie the Algebraist's answer is used. This result is recorded as the `vote` system.
3. **Early exit.** If all three answers are equal, we stop (no critic). This saves about
   half of the calls on easy problems. It is an efficiency trade-off: a unanimous
   wrong answer can't be fixed. We measured how often that happens (see the report).
4. **Critique.** One `Critic.review` call sees all three solutions and returns JSON:
   for each solution, CORRECT/INCORRECT and the first wrong step.
5. **Revise (debate).** A solver revises if the critic flagged it, or if its answer is
   in the minority. It sees its own solution, the critique, and its teammates' solutions,
   and is told not to just follow the majority. Solvers that are approved and in the
   majority keep their solution (saves calls).
6. Repeat 4-5 up to `--rounds` times (default 2), stopping early once everyone agrees.
7. **Aggregate.** Majority vote again. If there is a tie (e.g. three different answers),
   `Critic.judge` picks the candidate it thinks is right.

## Files
* `mas/llm.py`
  * `GeminiLLM.generate()` calls the Gemini REST endpoint `models/<model>:generateContent`.
  * `RateLimiter`: at most N requests per sliding 60 seconds (free-tier friendly).
  * On HTTP 429 it waits the `retryDelay` Google returns; if the error is a *daily* quota,
    it raises `DailyQuotaExceeded` and the run stops cleanly.
  * `Cache`: SQLite table keyed by a SHA-256 hash of (model, settings, system prompt,
    prompt, temperature, agent tag). Every reply is stored, so a rerun never pays twice
    and the demo can replay the experiment instantly.
  * Token counts come from Gemini's `usageMetadata` (prompt, output, "thinking" tokens).
  * Thinking: newer Gemini models "think" before answering. We turn thinking down to
    the minimum the model accepts, which keeps costs low and leaves room for the agents'
    collaboration to matter.
  * `MockLLM`: a fake model that is right 70% of the time, used to test the pipeline offline.
* `mas/agents.py`: prompts and parsing for `Solver`, `Critic`, `Aggregator`.
* `mas/answer.py`: answer extraction (`#### N`, falling back to the last number).
* `mas/systems.py`: the four systems.
* `run_experiments.py`: runs every system on every problem, 2 problems in parallel,
  appends one JSON line per problem, skips problems already done (resumable).
* `analyze.py`: accuracy, 95% Wilson confidence intervals, exact McNemar test (paired
  comparison of two systems on the same problems), cost per problem, debate statistics
  (how often the critic was right, how many revisions went wrong->right vs right->wrong),
  and the charts.

## Likely TA questions
* **Are the agents different models?** No, one model with different roles. Diversity
  comes from the strategy prompts and from what each agent sees.
* **How do agents communicate?** Through text messages the orchestrator passes along:
  solutions go to the critic; the critique and peers' solutions go back to the solvers.
  It is a centralized (orchestrator) design, not free-form chat.
* **How are disagreements resolved?** Debate rounds first, then majority vote, then the
  critic as tie-breaker.
* **What did you optimize?** Early exit on consensus, revising only flagged/minority
  solvers, one critic call for all three solutions, caching and rate limiting.
* **Why is vote vs. debate a fair comparison?** Both use the exact same first-round
  solutions (shared calls), so the difference is only the critic + revision.
* **Why GSM8K?** Exact numeric answers make accuracy objective, and it's a standard benchmark.
* **Is 100 problems enough?** It's enough to see large effects; we report 95% intervals and
  a McNemar test so we don't over-claim small differences.
