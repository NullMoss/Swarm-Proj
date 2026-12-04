| System | Accuracy | 95% CI | API calls / problem | Tokens / problem |
|---|---|---|---|---|
| Single agent (direct answer) | 74% (74/100) | 65-82% | 1.00 | 104 |
| Single agent (chain-of-thought) | 95% (95/100) | 89-98% | 1.00 | 244 |
| 3 solvers, majority vote | 96% (96/100) | 90-98% | 3.00 | 1150 |
| Full system (critic + debate) | 97% (97/100) | 92-99% | 4.21 | 2523 |

```
{
  "unanimous_first_round": 95,
  "unanimous_but_wrong": 2,
  "problems_with_critic": 100,
  "tie_breaks": 0,
  "avg_rounds_when_debating": 1.05,
  "revisions_wrong_to_right": 8,
  "revisions_right_to_wrong": 4,
  "critic_flags": 7,
  "critic_flags_that_were_really_wrong": 4,
  "critic_missed_wrong_solutions": 9,
  "fixed_by_debate": [
    "test-12"
  ],
  "broken_by_debate": [],
  "mcnemar_debate_vs_vote_p": 1.0,
  "mcnemar_debate_vs_cot_p": 0.5
}
```