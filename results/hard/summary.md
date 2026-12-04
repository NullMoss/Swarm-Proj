| System | Accuracy | 95% CI | API calls / problem | Tokens / problem |
|---|---|---|---|---|
| Single agent (direct answer) | 90% (45/50) | 79-96% | 1.00 | 354 |
| Single agent (chain-of-thought) | 90% (45/50) | 79-96% | 1.00 | 341 |
| 3 solvers, majority vote | 90% (45/50) | 79-96% | 3.00 | 1583 |
| Full system (critic + debate) | 90% (45/50) | 79-96% | 3.18 | 1979 |

```
{
  "unanimous_first_round": 42,
  "unanimous_but_wrong": 2,
  "problems_with_critic": 4,
  "tie_breaks": 0,
  "avg_rounds_when_debating": 1.0,
  "revisions_wrong_to_right": 1,
  "revisions_right_to_wrong": 0,
  "critic_flags": 5,
  "critic_flags_that_were_really_wrong": 5,
  "critic_missed_wrong_solutions": 5,
  "fixed_by_debate": [],
  "broken_by_debate": [],
  "mcnemar_debate_vs_vote_p": 1.0,
  "mcnemar_debate_vs_cot_p": 1.0
}
```