"""The report's prose. Numbers are filled in from results/<run>/summary.json."""


def make_text(summary, rows, run):
    S, D, n = summary["systems"], summary["debate"], summary["n"]
    cfg = summary["config"]
    acc = {s: S[s]["accuracy"] * 100 for s in S}
    v = {
        "n": n, "model": cfg.get("model", "?"), "rounds": cfg.get("rounds", 2),
        "single": f"{acc['single']:.0f}%", "cot": f"{acc['cot']:.0f}%",
        "vote": f"{acc['vote']:.0f}%", "debate": f"{acc['debate']:.0f}%",
        "d_vote": f"{acc['debate'] - acc['vote']:+.0f}", "d_cot": f"{acc['debate'] - acc['cot']:+.0f}",
        "d_single": f"{acc['debate'] - acc['single']:+.0f}",
        "calls_debate": f"{S['debate']['api_calls']:.2f}", "calls_vote": f"{S['vote']['api_calls']:.2f}",
        "tok_debate": f"{S['debate']['total_tokens']:,.0f}", "tok_cot": f"{S['cot']['total_tokens']:,.0f}",
        "tok_vote": f"{S['vote']['total_tokens']:,.0f}", "tok_single": f"{S['single']['total_tokens']:,.0f}",
        "tok_ratio": f"{S['debate']['total_tokens'] / max(1, S['cot']['total_tokens']):.1f}",
        "unan": D["unanimous_first_round"], "unan_wrong": D["unanimous_but_wrong"],
        "entered": D["problems_with_critic"], "fixed": len(D["fixed_by_debate"]),
        "broken": len(D["broken_by_debate"]), "w2r": D["revisions_wrong_to_right"],
        "r2w": D["revisions_right_to_wrong"], "flags": D["critic_flags"],
        "flags_ok": D["critic_flags_that_were_really_wrong"], "missed": D["critic_missed_wrong_solutions"],
        "p_vote": f"{D['mcnemar_debate_vs_vote_p']:.3f}", "p_cot": f"{D['mcnemar_debate_vs_cot_p']:.3f}",
        "ties": D["tie_breaks"],
    }

    examples = [("test-12", "Example A: debate fixes a wrong majority"),
                ("test-241", "Example B: the critic misleads two correct solvers, and round 2 recovers"),
                ("test-304", "Example C: the critic sides with a wrong majority")]
    examples = [e for e in examples if e[0] in rows]

    abstract = (
        "Large language models (LLMs) solve most grade-school math word problems but still make "
        "arithmetic slips and misread conditions, and a single model rarely notices its own mistakes. "
        "We built Swarm, a multi-agent system in which three solver agents attack each problem with "
        "different strategies (algebra, working backwards, estimate-then-check), a critic agent "
        "locates the first wrong step in each solution, flagged or out-voted solvers revise their "
        "work for up to {rounds} rounds, and an aggregator takes a majority vote with the critic "
        "breaking ties. On {n} GSM8K test problems with {model}, the full system reached {debate} "
        "accuracy, compared with {single} for a single direct answer, {cot} for single-agent "
        "chain-of-thought, and {vote} for three-agent voting without debate, at about "
        "{tok_ratio} times the tokens of chain-of-thought. We analyze when collaboration helps, "
        "what it costs, and how often the critic and the debate rounds help or hurt.")

    sections = [
        {"title": "1. Problem and Why Multiple Agents", "content": [
            ("p", "<b>Problem.</b> Multi-step arithmetic reasoning shows up everywhere people "
                  "use numbers: homework help, budgeting, invoices, recipe scaling, dosage "
                  "calculations. An assistant that gets 9 out of 10 such questions right is not "
                  "good enough when users cannot easily check the answer themselves. We study "
                  "this with GSM8K [1], a benchmark of 8.5K grade-school word problems written by "
                  "humans, each needing 2 to 8 steps of basic arithmetic and having a single "
                  "numeric answer. Exact answers make correctness objective."),
            ("p", "<b>Why a single model falls short.</b> LLM errors on these problems are mostly "
                  "<i>local slips</i>: a wrong multiplication, a dropped condition (\"twice as many "
                  "<i>more</i>\"), a unit mix-up. Once a slip is made, the model's later steps "
                  "build on it, and asking the same model to \"check its work\" in the same "
                  "context tends to confirm the error rather than find it [4]."),
            ("p", "<b>Why multiple agents.</b> The problem decomposes naturally into roles that "
                  "humans also use: several people solve independently, someone checks the work, "
                  "and the group settles disagreements. Each role addresses a different failure:"),
            ("bullets", [
                "<b>Independent solvers with different strategies</b> make <i>diverse</i> errors. "
                "If errors are not correlated, a majority vote cancels many of them "
                "(self-consistency [2]). Different strategies decorrelate errors more than "
                "re-sampling one prompt.",
                "<b>A dedicated critic</b> reviews solutions it did not write, so it is not anchored "
                "on its own reasoning, and it can name the exact step that is wrong. Voting alone can "
                "never fix a problem where the majority is wrong; targeted feedback can.",
                "<b>Debate rounds</b> let a solver see its peers' reasoning and the critique and "
                "decide whether to change its answer, which has been shown to improve factuality "
                "and reasoning [3].",
                "<b>An aggregator</b> turns several opinions into one answer with a clear, auditable "
                "rule (majority, then critic as tie-breaker)."]),
            ("p", "Our research question is therefore: <i>does structured collaboration (diverse "
                  "solvers, critique and debate) beat a single agent and simple voting, and is "
                  "the extra cost worth it?</i>"),
        ]},
        {"title": "2. System Design and Implementation", "content": [
            ("fig", "figures/architecture.png", 6.4,
             "Figure 1. Architecture. Solid arrows are messages passed by the orchestrator. "
             "The red loop is the debate round."),
            ("h2", "2.1 Agents"),
            ("agents_table",),
            ("h2", "2.2 Collaboration protocol"),
            ("p", "A central orchestrator (<font face='Courier'>MultiAgentSolver.run</font>) passes "
                  "messages between agents. For each problem:"),
            ("bullets", [
                "<b>Solve.</b> The three solvers answer independently and in parallel-safe fashion; none "
                "sees the others. Each must end with <font face='Courier'>#### N</font>, which we parse.",
                "<b>Early exit.</b> If all three answers agree, the answer is returned immediately and the "
                "critic is skipped.",
                "<b>Critique.</b> Otherwise one critic call reviews all three solutions together and returns "
                "JSON with a CORRECT/INCORRECT verdict and the first wrong step for each.",
                "<b>Revise.</b> A solver revises if the critic flagged it <i>or</i> its answer is in the "
                "minority. It receives its own solution, the critique of it, and its teammates' full "
                "solutions, and is explicitly told that the critic and teammates may be wrong and not to "
                "simply follow the majority. Approved majority solvers keep their solution.",
                "<b>Repeat</b> critique and revision for at most {rounds} rounds, stopping as soon as all "
                "solvers agree.",
                "<b>Aggregate.</b> Majority vote over the final answers. If there is a tie (for example "
                "three different answers), the critic acts as judge and picks the candidate it believes is "
                "correct."]),
            ("h2", "2.3 Optimizations for effectiveness and efficiency"),
            ("bullets", [
                "<b>Strategy diversity</b> instead of identical copies, to decorrelate errors.",
                "<b>Consensus early exit</b>: easy problems cost 3 calls instead of 5 to 9.",
                "<b>Selective revision</b>: only flagged or minority solvers spend a call.",
                "<b>One batched critic call</b> for all three solutions, which also lets the critic "
                "compare solutions against each other.",
                "<b>Shared first round</b>: the vote baseline and the full system reuse the same "
                "round-1 solutions, so their comparison isolates the effect of critique and debate.",
                "<b>Rate limiting, retries and caching</b> so the experiment fits the free tier: a "
                "sliding-window limiter, automatic back-off on HTTP 429, and a SQLite cache of every "
                "reply that makes runs resumable and past problems free to replay."]),
            ("h2", "2.4 Implementation details"),
            ("p", "Python 3 with no agent framework; about 1,100 lines. All agents call Google's "
                  "Gemini API (<font face='Courier'>{model}</font>, free tier) through its REST "
                  "endpoint. Hidden \"thinking\" is set to the lowest level the model accepts, so "
                  "that reasoning happens in the visible steps the critic can inspect. Solvers use "
                  "temperature 0.3; the critic uses 0. Token counts come from the API's usage "
                  "metadata. A mock LLM lets the whole pipeline be tested offline. Modules: "
                  "<font face='Courier'>llm.py</font> (client, limiter, cache), "
                  "<font face='Courier'>agents.py</font> (prompts and parsing), "
                  "<font face='Courier'>systems.py</font> (the four systems), "
                  "<font face='Courier'>run_experiments.py</font>, <font face='Courier'>analyze.py</font> "
                  "and <font face='Courier'>solve.py</font>."),
        ]},
        {"title": "3. Evaluation", "content": [
            ("h2", "3.1 Setup"),
            ("bullets", [
                "<b>Dataset.</b> {n} problems sampled uniformly at random (seed 448) from the 1,319-problem "
                "GSM8K test set [1]. The sample is fixed and saved in the repository.",
                "<b>Metrics.</b> Accuracy (exact numeric match with the gold answer) with 95% Wilson "
                "confidence intervals; cost as API calls and total tokens per problem; and an exact "
                "McNemar test for paired comparisons on the same problems.",
                "<b>Baselines.</b> (a) <i>Single agent, direct</i>: one call, answer only. "
                "(b) <i>Single agent, chain-of-thought</i>: one call, \"think step by step\" [5]. "
                "(c) <i>3-agent vote</i>: our three solvers with a majority vote and no critic or debate "
                "(ties go to the Algebraist). (d) <i>Full system</i>.",
                "<b>Fairness.</b> Same model, temperature and answer format for every system."]),
            ("h2", "3.2 Results"),
            ("results_table",),
            ("fig", "figures/{run}_accuracy.png".replace("{run}", run), 5.2,
             "Figure 2. Accuracy of each system with 95% confidence intervals."),
            ("p", "<b>Findings.</b> (1) <i>Reasoning format matters most.</i> Asking for steps "
                  "(chain-of-thought) instead of a bare answer raises accuracy from {single} to {cot} "
                  "for about twice the tokens. (2) <i>Collaboration adds a little on top.</i> Voting "
                  "over three strategy-diverse solvers reaches {vote}, and the full system with critic "
                  "and debate reaches {debate}, the best of the four systems, while never turning a "
                  "correct vote into a wrong answer. (3) <i>The gain is small and not statistically "
                  "significant on 100 problems.</i> Debate beats voting on {fixed} problem and loses "
                  "on {broken}; the exact McNemar p-value is {p_vote} against voting and {p_cot} against "
                  "chain-of-thought, and the 95% intervals of the top three systems overlap. "
                  "(4) <i>It costs more.</i> The full system averages {calls_debate} calls and "
                  "{tok_debate} tokens per problem, {tok_ratio} times the tokens of chain-of-thought. "
                  "Most of that is the three independent solutions; thanks to the early exit, the "
                  "critic and debate add only about 0.2 calls per problem."),
            ("fig", "figures/{run}_cost.png".replace("{run}", run), 4.6,
             "Figure 3. Accuracy against average tokens per problem."),
            ("h2", "3.3 Inside the debate"),
            ("debate_table",),
            ("p", "The three solvers agreed on {unan} of {n} problems in round 1, so debate ran on "
                  "only {entered}. Inside those debates, revisions changed a wrong answer to a right one "
                  "{w2r} times and a right answer to a wrong one {r2w} times. The critic was useful but "
                  "far from perfect: of its {flags} first-round INCORRECT flags only {flags_ok} were "
                  "really wrong, and it called {missed} wrong solutions correct. Debate therefore works "
                  "best when there is a correct solver to anchor the discussion. Of the system's three "
                  "remaining errors, two were unanimous from the start, which the early exit never sends "
                  "to the critic, and in the third the critic agreed with the wrong majority (Example C)."),
            ("h2", "3.4 Optimization: is the early exit worth it?"),
            ("p", "The main efficiency decision is to skip the critic when all three solvers agree. "
                  "To measure its effect we re-ran the full system with the early exit switched off, "
                  "so the critic reviewed every problem (all other replies were reused from the cache, "
                  "so only the new critic and revision calls differ). We also derived from the traces "
                  "what a single debate round would have given."),
            ("ablation_table",),
            ("p", "Switching the early exit off cost about one extra call per problem and roughly 75% "
                  "more tokens, and changed nothing: on all {unan} unanimous problems the critic "
                  "approved every solution, including the two where all three solvers were wrong. A "
                  "critic built from the same model does not catch mistakes that all solvers share, so "
                  "skipping it on consensus is pure savings. Limiting debate to one round would save a "
                  "few more calls but loses Example B, which needed the second round to recover. We "
                  "therefore keep early exit with up to two rounds as the default."),
            ("h2", "3.5 Examples"),
            ("examples", examples),
        ]},
        {"title": "4. Lessons Learned", "content": [
            ("bullets", [
                "<b>Ask for reasoning before adding agents.</b> The biggest single improvement ({single} "
                "to {cot}) came from chain-of-thought prompting, at almost no cost. Multi-agent "
                "collaboration should be compared against a strong single-agent baseline, not a weak one, "
                "or its benefit is badly overstated.",
                "<b>Same model, different prompts is not enough diversity.</b> Our three strategies "
                "agreed on {unan}% of problems, including two where all three were wrong in the same way. "
                "Correlated errors put a ceiling on voting and debate. Using different models (or a tool "
                "such as a calculator or code interpreter) for different agents is the obvious next step.",
                "<b>A critic is only as good as its verification.</b> The critic is the same model as the "
                "solvers, so it shares their blind spots. In Example B it talked two correct solvers out of "
                "the right answer before a second round recovered; in Example C it endorsed the majority's "
                "mistake. Telling agents \"don't just follow the majority\" reduces but does not remove "
                "this conformity. Multiple rounds help a system recover from a bad critique.",
                "<b>Spend compute where there is disagreement.</b> Disagreement among solvers was a cheap "
                "and reliable signal of a hard problem: debate ran on only {entered}% of problems. Early "
                "exit made the full system only slightly more expensive than plain voting.",
                "<b>Many \"errors\" are ambiguities.</b> Several failures were interpretation questions "
                "(how many weeks are in April; linear vs. compound depreciation) rather than slips. Debate "
                "cannot settle what the question writer meant. We also tried GSM-Hard (the same problems "
                "with large numbers) on 49 problems with gemini-3.5-flash-lite: every system scored 90%, "
                "and every miss we inspected was a broken gold label, so we did not use it. Check the "
                "labels before trusting a benchmark.",
                "<b>Engineering for free-tier APIs.</b> The free tier allowed 500 requests per day per "
                "model, and we hit that limit at problem 92. Because every reply was cached and the runner "
                "was resumable, we finished after the daily reset with no wasted calls. Forcing a fixed "
                "answer format (<font face='Courier'>#### N</font>) and JSON output for the critic made "
                "parsing reliable.",
                "<b>Evaluate with statistics.</b> With 100 problems and accuracies near 95%, a 1-2 point "
                "difference is within noise. Paired tests (McNemar) and confidence intervals kept us from "
                "over-claiming, and a larger or harder test set would be needed to confirm the gain."]),
        ]},
        {"title": "5. Conclusion", "content": [
            ("p", "We built a multi-agent math solver with three strategy-diverse solvers, a critic, "
                  "debate rounds and a voting aggregator, and evaluated it against single-agent and "
                  "voting baselines on {n} GSM8K problems. The full system was the most accurate ({debate} "
                  "vs. {cot} for chain-of-thought) and never broke a correct majority, but with a strong "
                  "base model the gain is small, not statistically significant, and costs about {tok_ratio} "
                  "times the tokens. Collaboration helps most when agents genuinely disagree and one of them "
                  "is right. Making agents more diverse and giving the critic a real verification tool are "
                  "the most promising ways to make that happen more often."),
        ]},
        {"title": "References", "content": [
            ("p", "[1] K. Cobbe et al. Training Verifiers to Solve Math Word Problems. arXiv:2110.14168, 2021."),
            ("p", "[2] X. Wang et al. Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR 2023."),
            ("p", "[3] Y. Du et al. Improving Factuality and Reasoning in Language Models through Multiagent Debate. ICML 2024."),
            ("p", "[4] J. Huang et al. Large Language Models Cannot Self-Correct Reasoning Yet. ICLR 2024."),
            ("p", "[5] J. Wei et al. Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. NeurIPS 2022."),
            ("p", "<i>AI use: as permitted for this project, an AI coding assistant helped write code and "
                  "edit this report. All experiments were run and checked by the author.</i>"),
        ]},
        {"title": "Appendix: Prompts", "content": [("prompts",)]},
    ]
    return {"abstract": abstract, "sections": sections, "vars": v}
