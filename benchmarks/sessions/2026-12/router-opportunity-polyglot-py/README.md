# Is a coding-agent router worth building? Haiku 5.5, Sonnet 5.5 and a cascade on the polyglot Python tasks (10 Dec 2026)

```bash
modal run --detach benchmarks/modal_router_opportunity.py --name router-opportunity-polyglot-py --spawn
```

The Python half of Aider's polyglot benchmark: 34 Exercism exercises with unit tests, at
Aider-AI/polyglot-benchmark `7e0611e`. Each is solved the way Aider's benchmark solves it. The model gets the
instructions and the stub file and replies with the whole file. The tests run, and on a failure the model sees the
test output and gets a second try. Four setups, each with the same two tries:

- **Sonnet 5.5:** Claude Sonnet 5.5 both tries, default effort.
- **Sonnet 5.5, low effort:** both tries at `effort: low`.
- **Cascade:** Claude Haiku 5.5 first. Sonnet 5.5 takes the second try only when Haiku's code failed. This is the
  escalation a router in front of an agent could make, since the failing test output is in the next request.
- **Haiku 5.5:** both tries, default effort.

Every task ran three times per setup, in one shuffled order, so no setup had a quieter hour of the API. Each call is
priced from the usage Anthropic reported, at list prices: Sonnet 5.5 $2 / $10 and Haiku 5.5 $0.10 / $0.50 per 1M input
/ output tokens. No prompt caching was asked for. The models' code ran only in the Modal container (`jobs.jsonl` keeps
every call, its usage and the tail of its test output). 408 tasks, no API errors, no reply cut at `max_tokens`, $3.88
in all.

## Result

| Setup | Solved, repeat 1 / 2 / 3 (of 34) | Solved on the first try | Cost, all 3 repeats | $ per solved task | Median time per task |
|---|---|---|---|---|---|
| Sonnet 5.5 | 33 / 34 / 33 (98%) | 31 / 31 / 29 | $1.44 | $0.0144 | 6.9 s |
| Sonnet 5.5, low effort | 32 / 32 / 33 (95%) | 29 / 29 / 27 | $1.19 | $0.0122 | 5.1 s |
| Cascade: Haiku, then Sonnet on a failure | 33 / 32 / 33 (96%) | 19 / 19 / 19 | $1.09 | $0.0112 | 11.4 s |
| Haiku 5.5 | 31 / 30 / 31 (90%) | 20 / 23 / 20 | $0.16 | $0.0018 | 10.4 s |

The cascade escalated 45 of its 102 tasks, and Sonnet fixed 41 of them. Of its $1.09, $0.12 paid for Haiku's tries and
$0.98 for Sonnet's second tries: each escalation sends Sonnet the whole exchange so far, Haiku's code and the test
output included. Haiku wrote more per task than Sonnet (2,575 output tokens on average against 1,096) and took longer.

## What this says about a router

- **The opportunity is small on these tasks.** Escalating on a failing test saved 24% of Sonnet's cost and solved
  two fewer of the 102 task runs (98 against 100). It was 1.6 times slower per task, since 44% of the tasks paid for a
  failed Haiku try first.
- **The simple choices are as good.** Sonnet at low effort cost about as much as the cascade (8% more) and was the
  fastest setup. Haiku alone solved 90% of the tasks at one eighth of Sonnet's cost per solved task. Choosing one model
  and one effort per workload captures most of what a router would.
- So a general router (the v3 plan's pre-router, pools and learned policy) is not worth building on this evidence. A
  narrow rule, escalating to the stronger model when the request carries a failing test, is the one routing signal that
  paid here, and it is small enough to add to the proxy if a workload needs it.

## What this does not show

- **Long agent sessions.** Each task here is one file and at most two requests. In a long session the prompt cache
  matters, and caches belong to one model: escalating mid-session pays a cold prompt on the new model. Caching was not
  used here, which favours the cascade.
- **Harder or different work.** These are 34 self-contained exercises, and Sonnet solved 33 of them every time. On
  harder tasks Haiku fails more often, and the cascade escalates more and costs more.
- **Small differences.** With 34 tasks and three repeats, a one-task difference (3 points) is within the repeats'
  spread: Sonnet's solved counts ranged 33-34, and the cascade's 32-33.
