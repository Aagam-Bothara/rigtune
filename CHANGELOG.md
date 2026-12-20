# Changelog

## 0.7.0 (2026-12-20)

- **`--optimise req_s` and `--limit "req_s>=N"`: score short answers by requests per second.** Completed requests per
  second over a level's whole measured window, failed requests counting in the time but not as completions, for
  classifiers and other short answers, where tok/s would rank a 2-token answer as twice as fast as a 1-token one.
  `compare --verdict` can judge by it too. Refused with `--arrival-rate`, where the rate is fixed. Not yet run on a
  GPU.
- **Classifiers with a long shared system prompt: `--workload classify-shared`, and per-line caps, labels and
  deadlines.** The preset sends 12,544-token prompts, 10,240 of them shared, for 2-token answers. A `--workload-file`
  line may set its own `max_tokens`, the `labels` it allows and a `deadline_ms`; each level then reports valid labels
  per second and on-time labels per second, never optimised. A label matches as written, ignoring case and the
  whitespace around it, after only wrapping punctuation is stripped from the answer; a labelled session request is
  sent with thinking off where the chat template has a switch, and no prompt or answer is written to a profile. Not
  yet run on a GPU.
- **`--fast`: an experimental, shorter search on one GPU.** It tries at most three launches of its own choosing
  besides the required controls, can anchor on your command, and re-measures the leader and the challenger fresh
  before promoting one: a failed or incomplete check blocks promotion, so it can end with no verified pick. With a
  first-token limit you set, on vLLM, when short prompts were measured waiting behind long ones, it may try one
  adaptive long-prefill cap (`--long-prefill-token-threshold` with `--long-prefill-token-threshold-adaptive`) at the
  same batch-token budget, kept only if it passes a check against the leader (short and long p95 first token,
  completed work, errors) and then wins. It has its own cache entry and respects `--budget` (which, with `--fast`, needs Linux); `--tune-kernels`,
  power tuning and multi-GPU layouts are refused with it. One NVIDIA GPU only. Rehearsed offline only; not yet run on
  a GPU.
- **`--text-only`: serve only a multimodal checkpoint's language model** (vLLM's `--language-model-only`, one GPU). It
  is carried through planning, every trial, the profile's cache name and serving, and image, audio and video inputs
  are refused. A single-GPU vLLM seed that already passes `--language-model-only` on a known multimodal model selects
  it for the whole calibration. No memory or time saving is assumed. Not yet run on a GPU.
- **Fused-MoE kernel tables (`--kernel auto`, `--tune-kernels N`).** When vLLM logs that it fell back to its default
  MoE kernel config and rigtune lists a sibling card whose table vLLM ships (today only the RTX PRO 6000 Blackwell
  Server and Workstation Editions), it stages that table in a private folder and tries it as one more candidate;
  `--tune-kernels N` also tunes one for this card for up to N minutes. A table counts only when the engine's log says
  it loaded it, and is kept only if it wins. Bundles and Hub entries carry the table as checked data, never as files
  or flags. Not yet run on a GPU.
- **Start-up timing in the local ledger:** with `--fast`, a start-up experiment or `RIGTUNE_TRIAL_TIMING=1`, each
  single-GPU vLLM, SGLang or llama.cpp trial records, on rigtune's own clock, when memory was checked, the engine
  launched, became healthy, answered its first request, was stopped and released its memory, failed starts included,
  plus what the engine's log says about cache hits and its weight loader, and whether each level actually held its
  users. The timing stays in the local ledger; a profile records only which start-up experiment ran and its status.
  `RIGTUNE_STARTUP_TRIAL` (`fork` on vLLM, `drain` on SGLang, `offline` or `prefetch` on either) applies one
  start-up experiment to calibration launches on Linux at exactly vLLM 0.33.0 or SGLang 0.5.23, on one NVIDIA GPU,
  to plain launches only (no speculation, extra flags or KV tier), for measuring; it never changes a saved launch. Not
  yet run on a GPU.
- **A vLLM command with `--max-num-active-seqs` is checked before it starts:** the installed vLLM must take the flag,
  and the value must be a whole number from 1 to `--max-num-seqs`. The search never proposes one. Not yet run on a
  GPU.
- **Workloads whose prompts share a prefix now record what the engine measured of it**, whatever the goal: each level's
  prefix-cache hits, read from the engine's own counters (unknown where it exposes none), and the trial's first cold
  pass, the warm-up of an engine it launched, before the shared prefix was cached. Profiles and comparison results of
  such workloads (`chat-system`, `rag-shared`, `classify-shared`) carry these new fields, and `rigtune compare`'s report
  gains a prefix-hits column and a cold-pass line, under a tok/s goal too. Nothing is scored on them: profile names,
  cache keys and picks are unchanged. A `--workload-file` every line of which starts with the same system message
  counts as a shared prefix too (a flat file's warm-up now primes it, so its first level starts warm), as does a
  session file whose sessions share one whole first system message.
- **A workload file that uses the new keys is named apart from its 0.6 profile:** a flat file any line of which
  gives `max_tokens`, `labels` or `deadline_ms`, or a session file any request of which gives `labels` or
  `deadline_ms`, gets a `-f2` suffix, so a profile 0.6 cached for it, having ignored them, is never served. Every other
  file keeps its name and fingerprint.
- **The context is planned per request:** a line or request with its own `max_tokens` needs its own prompt plus its own
  cap, and the context is the largest of those and of the longest prompt plus the workload's cap; a request without a
  cap is sent with the workload's, as before. A 0.6 agent trace plans exactly as before unless one of its requests'
  own prompt and cap needs more.
- **`rigtune search`, `rigtune pull` and `rigtune push`: set-ups shared on the Hugging Face Hub.** `pull` takes a
  published set-up and measures it on your machine beside the command you serve with now (`--against`, or the engine's
  stock set-up). It is recommended only if it meets your limits and is faster by more than the noise, per GPU too where it
  uses more of them, or if your set-up does not run here or misses the limits; then it is saved as a profile, never over
  or in place of a calibrated one, with the command that serves it. Before anything starts, the model and any
  draft are pinned to the published commits, and a set-up this machine cannot run is refused with the reason
  (`--check-only` stops there). Nothing is served or uploaded, and no setting of a published file becomes a flag, a
  path or remote code. Not yet run on a GPU or against the real Hub.
- **A model pinned to a commit is measured with that commit's tokenizer:** the load generator read it from the
  repository's main branch.
- **`--kv-tier auto` works with several engines:** with `--layout replicas` or `auto`, rigtune can give each engine a RAM
  cache for conversations its GPU has no room for. It tries one, once, only when the live conversations outgrow the GPU
  caches and the RAM can hold all of them for every engine together; otherwise a note says why, and how much RAM it would
  take. It is served only if it measures better, and the total is checked again before serving, and an engine that restarts, with one engine too, checks its own. Until now every
  multi-GPU layout went without. Not yet run on a GPU.
- **A garbled size in an engine's log no longer costs the trial:** it is treated as not logged, and no total is made
  without it.
- **SGLang's RAM cache with a draft model is budgeted at the draft's own size:** SGLang keeps a second cache in RAM for
  the draft's keys and values, and rigtune counted it as large as the model's. A draft with more attention heads takes
  several times that, and the engine then refuses to start. Where the draft's size cannot be read for certain, no RAM
  cache is tried, and the note says why.
- **`rigtune recipes run FILE MODEL`: which of your setups wins which of your jobs.** One JSON file holds the jobs
  (prompts, users, a goal) and the server commands you already use. Each command is started once, as written, and runs
  every job at every load; the table shows the winner of each job, ties within the noise between runs, where more users
  stopped adding throughput, and the one setup closest to the best everywhere. What every setup is sent is fixed
  before the first one starts, and secrets in a command are hidden wherever rigtune shows or saves it. `--check-answers gsm8k`
  also grades every setup's answers, and one that may be worse than the first setup cannot win.
  `--improve JOB` tunes the setup that won a job and measures rigtune's version beside the others. `--dry-run` checks the
  file and starts nothing. `recipes run` ran once on a GPU (Gemma 4 26B-A4B FP8 on an RTX PRO 6000 Blackwell over 510
  real government reports: +33% with the fp8-KV recipe, GSM8K 291/300 vs 292/300); the loop warning and `--improve`
  have not.
- **`rigtune tune-agents MODEL --profile FILE --workload-file FILE --within S`: how many concurrent agents finish
  tasks on time.** Launches one saved single-engine vLLM 0.33.0 or SGLang 0.5.23 profile, replays recorded
  multi-turn agent tasks through the serving proxy, compares unlimited admission against priority-ordered in-flight
  limits (repeating in reverse order on unused sessions when a setting passes), and prints the matching `rigtune serve`
  command for the highest agent count where at least 95% of tasks finish within `--within` seconds. Leaves the saved
  profile unchanged. Tested with stand-ins only; not yet run on a GPU.
- **Looping-answer warning in `recipes` and `compare --verdict`:** both now flag when at least half of judged
  answers only repeat themselves (added after a synthetic random-word run caused both tuned and stock setups to loop).
  Not yet run on a GPU.
- **Interrupted launches stop engines already started:** cancelling or failing a start now stops a single engine, a
  split prefill/decode pair or replicas already launched instead of leaving them running.
- **Multi-GPU DCP and attention-DP split trials (checked in code):** on engine versions (`vllm 0.33.0`,
  `sglang 0.5.23`) and attention layouts checked in code (standard full attention or checked DeepSeek MLA),
  `--layout auto` / `tp` reserves one separate Decode Context Parallelism (DCP) or attention Data Parallelism split
  trial after ordinary layout tuning. Explicit user parallel commands run once as written, with a warning if SGLang
  gets `--dcp-size > 1` on a non-MLA model. Checked in code only; not yet run on a GPU.
- **Cleaner pressure and overload reporting:** missing individual pressure counters stay unknown instead of reading as
  zero, KV pressure summaries count only polls taken while requests were running, and profiles calibrated without
  `--overload` omit overload notes.
- **`rigtune serve --routing sticky` keeps long conversations where their history is:** with several engines, a
  conversation that comes back stays on its engine through more extra load before it is moved and read again. Meant
  for agents that wait on tools. Simulated only, so it is off by default.
- **Models too big for one GPU can be calibrated:** with `--layout auto` (or `tp`), a model no single GPU holds is
  searched on the fewest GPUs that do, then compared with the other ways to split it; it was refused before any of them
  was tried. Without `--layout`, the refusal and `rigtune plan` say how many GPUs it needs. Not yet run on a GPU.
- **DeepSeek's compressed attention is sized as the engines store it:** for DeepSeek V2, V3 and R1 and Kimi K2 the plan
  counted full keys and values, about 25 times too much for V3, and refused setups that fit. Each GPU holds the whole
  compressed cache under tensor parallelism, and that is counted too. Other models of the kind are planned as before,
  with a warning that the size may be far off.
- **A level of long conversations reaches the users it says:** a session file replayed at more than about 12 turns a
  conversation (`--session-turns`; the default is 8) drew too few conversations for its users, so a level of 16 users
  on 40-turn conversations had 5 busy. It now draws at least one per user. Calibrations at the default are unchanged, unless a file chains long runs of
  requests (`"chain": true`), which had the same fault. An affected workload has a new name, so a profile calibrated
  on the lighter load is calibrated again instead of served.
- **An answer that breaks off counts as a failed request:** an engine that fails after its first token says so inside
  a reply that began as a success, and rigtune counted what had arrived as an answer, a quick one.
- **`rigtune serve` stops when asked with several engines:** it cancelled its poll of their queues once and waited,
  and a cancellation that arrives inside a network call can be lost, so now and then the server never stopped.
- **The EAGLE-3 head that was checked is the one loaded:** the search dropped the head's commit, and vLLM's launch left
  it out when it had one, so a head updated since the check was loaded instead.

## 0.6.1 (2026-12-15)

Long and overloaded jobs are measured as they are. rigtune says what it leaves out of a long workload file, and
`--max-prompt-tokens` sends more of it; `--overload` measures setups that queue on purpose; and a long-context job of
few users is planned for the slots it uses. Checked with tests on Windows and Linux; none of it has run on a GPU yet.

- **A `--workload-file` with long prompts is no longer cut without a word:** prompts past 32,768 tokens were cut to
  that, sessions stopped before one, and only each session's first 8 turns were replayed, none of which was said. The
  limits stay (one huge prompt would make every configuration reserve its context), but rigtune now warns, with how
  many prompts or sessions each one affects, and the profile and comparison files record it. It also says when the
  model's own tokenizer finds prompts longer than their length in characters suggested. `--max-prompt-tokens N` sizes
  the job for prompts up to N tokens; such a workload has a name, and so a profile, of its own. A job that needs more
  than 131,072 tokens of context is planned at what it needs, not at the model's maximum, which often fitted nothing.
- **`--overload N` measures setups whose KV cache is smaller than the load:** vLLM and SGLang make requests wait when
  their cache is full, so a bulk job can overload it on purpose, but the planner refused such setups before measuring
  them. `--overload 2` plans for half the cache it otherwise asks for, never less than one full-length request. Every
  setup still gets the same users, and each level records how full the cache got, how many requests waited and, on
  vLLM, how many were pushed out and restarted. Not yet run on a GPU.
- **A long-context job of few users is no longer refused for slots it doesn't use:** when a precision doesn't fit at
  vLLM's and SGLang's smallest batch of 16 and the job never sends more than 8 requests at once, it is planned at 8.
- **Correction: the 4-GPU Qwen4-35B-A3B run of 14 December was on H200s, not H100s.** H100s were requested and H200s
  were allocated, and the results were labelled with the request. The three setups compared ran on the same four
  cards, so the differences between them stand; the speeds are an H200's. The README and the 0.6.0 notes below are
  corrected. The one-GPU Qwen4 results were on an H100, as labelled.
- **The memory plan counts KV heads copied by tensor parallelism:** past one GPU per KV head the engines copy heads
  instead of splitting them, so the attention layers' KV cache per GPU stops shrinking; the plan divided it by the
  tensor-parallel size all the same. For Qwen4-35B-A3B's attention layers (2 KV heads) at tp=4 it counted half of
  what each GPU holds, so a layout that could not fit might have been tried; its linear-attention state does split,
  and is planned as before. Gemma 4 12B is affected from tp=2 (one KV head on its full-attention layers). A DFlash or
  DSpark drafter is counted over its own KV heads. Plans at tp=1, and for a model whose every attention layer has a
  multiple of tp KV heads, are unchanged. Reported by a reader with an 8-GPU node.

## 0.6.0 (2026-12-14)

The release behind the 14 December results. A multi-GPU calibration now picks the layout best over every level of
users it measured, weighed alike, not the busiest level's winner (on 4x A100 that winner, two replicas of TP=2, was
19% slower than TP=4 at 8 users); `--traffic-mix` serves the layout best for a mix of load; an ordered admission
queue serves agents' follow-up turns first (on 4x A100, 64 agents beside 32 background users: agent tasks finished
in 29 s median against 43 s in arrival order); and trials can measure agent task completion time. On 4x H200 with
Qwen4-35B-A3B on ShareGPT conversations, rigtune served 22% more than stock vLLM's tensor parallelism and 35% more
than its data parallelism at 64 users, and tied at 8 ([sessions](benchmarks/sessions/2026-12/)).

- **`rigtune serve --profile` serves this machine's own profile that trusts remote code:** a profile calibrated
  with `--trust-remote-code` was refused through `--profile` even from this machine's cache. A profile file in this
  machine's cache, served with `--trust-remote-code`, is now served, as serving by model name serves it; a profile
  from anywhere else that runs a model repository's code is still refused, with or without the flag.
- **A layout calibration serves the layout best over every load it measured:** `--layout` now picks, and tunes as
  its pick, the layout that does best over every level of users measured, weighed alike (as `--traffic-mix` weighs
  a mix), among those within the goal's limits at every level, instead of the busiest level's winner. The pick
  without weighing stays where it is within the 2% tie band, measured one level only, was picked under
  `efficiency` at an arrival rate, where no layout met the limits at every level, or where one GPU, measured at too
  few levels to be weighed, beats the weighed best at a level it measured; a note says which. On the 14 Dec
  4x A100 calibration (Qwen3.5-9B, agent sessions) its own numbers serve tp=4 (97% of each level's best) over the
  two tp=2 replicas it served (93%); measured afterwards on the same traces, tp=4 was 23% faster at 8 users, level
  at 32 and 4% slower at 64. `rigtune serve --traffic-mix 64=1` weighs the busiest level alone; a cached profile
  keeps its pick.
- **Serve the layout for your traffic mix:** `rigtune serve --traffic-mix 8=0.7,64=0.3` serves, among the layouts
  a `--layout` calibration measured, the one that does best over the mix (its share of each level's best, weighted
  by how much of the time traffic runs there) among those within the goal's limits at every level of it, instead of
  calibration's pick, measuring nothing. Calibration's pick stays if it met the limits at every level of the
  mix, unless the mix's best beats it by more than the 2% tie band; a mix calibration's pick cannot be weighed over,
  or no layout meets the limits of, is refused with the reason; a layout asked for by name is never swapped for one
  GPU. On the per-level numbers the 13 Dec 4x A100
  calibration logged, `8=0.8,64=0.2` scores tp=4 (30% faster at 8 users) 98% against 81% for the two tp=2 replicas
  calibration served (not run on that profile: it was not kept). `rigtune explain --traffic-mix` shows each
  layout's score and what serve would serve. Switching layouts while serving is not built: the paid run measures
  first whether it would pay.
- **The phase 4 run on ShareGPT and Qwen4** (`benchmarks/modal_phase4.py`): `--dataset sharegpt` replays ShareGPT's
  conversations turn by turn (`benchmarks/make_sharegpt_sessions.py`: whole conversations, cut at 8 user turns or
  some 6,000 tokens, each seed a block no other shares) in place of the agent generator's sessions; `--smoke` stops
  a vLLM run whose stock server cannot answer one chat request across every GPU; `--trust-remote-code` reaches
  rigtune, the stock servers and `measure_endpoint.py`; `--vllm-image qwen4` runs on the vLLM build Qwen4 needs; and
  `--sched-traces 0` leaves out the scheduler arm.
- **Bulk background load for benchmarks** (`benchmarks/background_flood.py`): closed-loop users sending long,
  never-repeated prompts marked `X-Rigtune-Priority: background`, for a time or until a stop file appears,
  reporting what they got (tok/s, latency, refusals). The paid run's scheduler arm runs it beside the agents being
  measured, once in arrival order and once by class, at the same `--max-in-flight`.
- **A simulation of the admission queue** (`benchmarks/sim_admission.py`): the real queue on a simulated clock
  under open-loop agent tasks, free to run. In it, serving follow-ups first cut agent task p95 by 6-9% near the
  slots' capacity and 15-18% past it, while a new task's first step waited up to about 19 s at p95 (2-9 s in
  arrival order); a 30 s bonus held new tasks near the 30 s queue timeout, hence 10 s. A simulation, not a GPU
  measurement; closed-loop calibration levels cannot show the effect at all.
- **An ordered admission queue:** with `--max-in-flight`, waiting requests are now served by class, not only in
  arrival order (the new default; `--queue-order fifo` keeps arrival order). A request that continues a
  conversation (an assistant turn, a tool call or result in its history, or a Responses `previous_response_id`)
  goes ahead of new conversations that arrived up to 10 s before it, so an agent's next step does not wait behind
  tasks not yet begun; under a steady stream of follow-ups a new conversation therefore waits longer than before,
  and past `--queue-timeout` if the queue is long. A request marked `X-Rigtune-Priority: background` goes last
  (behind new conversations up to 10 s newer and follow-ups up to 20 s newer), holds at most `--background-share`
  of the slots (default 0.5) and gives up its place in a full queue to anything else. When the queue is full, a
  newcomer that ranks ahead of its last waiter takes that waiter's place (429 for the waiter); a client that
  disconnects while waiting leaves the queue. A request admitted at once is read after admission as before; one
  that waits reads its body while waiting, or, in priority order with no header, before it queues (its body sets its
  place), within `--queue-timeout`. `GET /rigtune/scheduler` reports each class's requests in flight and waiting,
  refusals and queue wait.
  Unmeasured on GPUs.
- **Agent task completion time:** session replay now records, at each level, how long each agent task took from
  its first measured step sent to its last answer (`task_p50_s`, `task_p95_s`, over the sessions that finished with
  no step failed, cut or truncated; `tasks_done`, `tasks_unfinished`), the metric the scheduler work aims at. A
  workload's `finish_sessions` (`benchmarks/measure_endpoint.py --finish-sessions`) lets the sessions a level started
  within its turn budget run to their end, instead of truncating them, so the slowest are not cut off the count;
  meanwhile new sessions, not counted as tasks, keep the concurrency up, across every load-generator process
  (`--clients`), so the level does not drain: in simulation a drain took about a third of the level and lowered mean
  task time by up to 13% (p50 and p95 by 3-4%) or tok/s by up to about 30%, depending on how latency grows with
  load. Off for calibration, which measures exactly as before.
- **A launch waits for the last engine to let go, and a start-up the machine killed is not blamed on the
  configuration:** before every launch (one engine, a power sweep, a layout's replicas, a phases pair) each GPU's
  memory is read and the launch waits, a second at a time and at most 60 s, until every GPU is back within 512 MiB of
  the lowest it has read; one floor for the whole process, so a stage's new runner waits for the last stage's engine
  too, and a rise that lasts the full 60 s becomes the new floor (one wait, not one per launch). An engine whose
  worker was still exiting used to make the next one fail short of memory, and the search then reserved less memory
  for that configuration. And where the kernel's out-of-memory kill counter (the container's own, or the machine's
  outside one) rose while an engine started, its failure is the machine's (`env_killed`), unless the configuration
  holds host memory of its own (a KV-cache tier, CPU offload, swap space): nothing in its log is read as the
  configuration's (no drafter refusal recorded, no memory plan counted wrong, no pair or setting blocked, no retry
  with less memory), and the search, the confirm stage included, runs it once more after 10 s while the budget
  allows.
- **The doctor says what it found:** a calibration's profile notes (and a layout or phases stage's, over its own
  trials, labelled `doctor (layout stage):` or `doctor (phases stage):`) gain up to three `doctor:` lines, only when
  there is something to say: how many levels were measured again and which run each kept, how many were left in doubt
  (their numbers possibly low), and at which numbers of users the load generator, not the engine, set the pace.
  `rigtune explain` prints them for any profile that has them; `compare` says them for each row over all its runs,
  not only the median run the row keeps. Fixed: the confirm stage's own allowance for each run was set on the trial
  ledger's wrapper, not the runner, so confirm runs shared what the search had left; it is renewed through the runner
  now. The usage docs describe the doctor.
- **Fixed: a level driven from client processes counted their start-up in its energy.** Its telemetry window opened
  before the processes started, so a multi-GPU layout's (two client processes per replica) and a phases pair's
  energy, power and utilisation took in seconds of an idle GPU. Each run of a level's requests now has its own
  window, opened as the requests go out; a close call's re-measure, which prepares its prompts and starts its
  processes again, is a second window, and the level's figures are both together (energy summed, peak memory the
  highest, the rest averaged over the samples that read them). The 13 Dec 4x A100 J/token table, measured from 8
  client processes for every contender (stock TP and DP too), carries this bias: about the same seconds per level
  for each, so the gap between them roughly holds, and the 8-user levels, the shortest, are hit hardest.
- **Each measured level says whether the GPU slowed itself down:** NVML's clock-event reasons, which llmtrace already
  read on every telemetry tick (and the pynvml fallback now reads too), are carried to each level of a trial. A level
  in which the hardware slowed the GPU down (HW slowdown, HW thermal slowdown, HW power brake) in 3 ticks in a row is
  marked as in doubt (`suspect`, naming the level); the shares of ticks with a hardware slowdown and with SW thermal slowdown are
  recorded. SW thermal slowdown (the steady state of passively cooled cards) and the power cap (a card at its limit
  under load) do not count. Recorded only, for now; left out of the file when unread.
- **And whether the machine ran short:** each level also reads Linux's pressure-stall counters, CFS quota throttling,
  kernel out-of-memory kills and swap-in at its start (once its load generators are up) and its end, with no thread
  beside the measurement, into `TrialMetrics.host` (a trial's is its worst level's). Inside a container only its own
  cgroup's counters are read (cgroup v2, or v1's per-container oom_kill), never the machine's, which count every
  tenant; outside one, the machine's. A level is in doubt when the kernel killed a process for memory, every task
  stalled on memory more than 5% of the time, the machine swapped in more than 64 MB, or (a container's own reading)
  every task waited for a CPU more than 10% of the time. A container's CPU quota throttling it is recorded and not
  counted: a busy-polling engine on a small quota is throttled in most periods. Not read on Windows.
- **And whether the load generator kept up:** every load generator (in-process, each client process, the open-loop
  driver) measures itself while it sends a level's requests: how busy its event loop's thread was (CPU seconds over
  wall seconds), and how late a task beside the requests woke (p99 from 100 wake-ups up, and max; recorded only, as
  Windows wakes a task 12-25 ms late even on an idle loop). A level whose busiest generator was on the CPU 90% of the
  time or more is `client_bound`: its tok/s is a floor set by the client (one Python client tops out near 3000
  tok/s), not the engine. Not a reason to measure again, which would hit the same ceiling: more client processes are.
- **A level in doubt is measured again:** where the GPU slowed itself down or the machine ran short, a calibration
  measures that level once more on the same warm engine, on prompts of its own, after a wait (for a GPU slowdown, at
  least 10 s and then three calm reads in a row, at most 30 s in all; otherwise 5 s), and keeps the healthier run: the
  second, unless it failed where the first did not or is in more doubt. The level records both (`remeasured`); a kept
  second run carries the first run's answer stats, judged on the level's own prompts. Before `enough` or the summary
  read the level. Only where the workload has fresh prompts to spare (synthetic prompts, or a dataset or session file
  with four prompt sets per level), never inside a power sweep (a point's fresh prompts are the next point's), and
  never under `compare`, so its rows are measured alike. At most 3 levels per runner, and in the confirm stage,
  whose runs decide the pick, 3 for each run, so every configuration compared is treated alike. A client-bound level is not measured again; nor is an open-loop rate check.

## 0.5.0 (2026-12-13)

The release behind the multi-GPU and overflow results. On several GPUs: a prefix-aware balancer for replicas,
replicas of tensor-parallel engines (TP x DP) and disaggregated prefill/decode pools on 4+ GPUs; on 4x A100 with
Qwen3-8B and agent traffic, rigtune's pick (2 replicas of TP=2) served 13.5% more than stock vLLM's tensor
parallelism and 49% more than its data parallelism at 64 users, tied at 32 and was slower at 8. Overflow to a cloud
API from one engine, replicas or pools: on one A100 with Claude Haiku 5.5 it held the p95 time to a whole answer at
5.2-5.5 s where the GPU alone took 9.6-13.4 s at 64-96 users ([sessions](benchmarks/sessions/2026-12/)).

- **A tensor-parallel engine's NVLink is judged on the GPUs it runs on:** one tensor-parallel engine (a `tp` pick,
  not a replica) was judged by NVML's GPUs 0..tp-1, so under `CUDA_VISIBLE_DEVICES` rigtune could turn NCCL
  peer-to-peer off between NVLinked GPUs, which is slower, or leave it on across PCIe, where it can hang at start-up
  in a container. It now judges the first tp GPUs the variable names, in its order: by UUID, or by index where CUDA
  numbers the GPUs as NVML does (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, or GPUs NVML names alike). Where the engine's GPUs
  cannot be told (a MIG instance, a GPU named twice, fewer than tp entries, differently named GPUs numbered fastest
  first, NVML failing), a machine with no NVLink on any GPU still turns peer-to-peer off, as they meet over PCIe
  whichever they are; otherwise they are not judged, as when NVML cannot tell.
- **A multi-GPU trial's power and energy count every GPU:** with llmtrace installed, its sampler's readings (one per
  GPU each tick) were averaged together, so a tensor-parallel, replicas or disaggregated trial read about 1/N of its
  power, of its peak memory and of its closed-loop J/token (taken from the sampled power), and `cost_per_mtok` with
  an energy price read low with it: `--objective efficiency`, which `--layout auto` allows, favoured multi-GPU
  layouts about N times over. Each tick is now one reading over all the trial's GPUs, as without llmtrace: power and
  memory summed, utilisation and SM clock averaged, each left out of a tick where a GPU did not report it.
  `--arrival-rate` runs took their energy from the NVML energy counter, which sums the GPUs, where the driver
  reports it. A multi-GPU profile calibrated with llmtrace installed before this read low: recalibrate it.
- **Disaggregated engines are served through the same front end as one engine and replicas:** the prefill/decode
  split is now how that front end sends a local request, so what it does in front of one engine and replicas applies
  in front of disaggregated engines too, such as a 400 for a chat request with images to a model served text-only.
  Both halves of a request still get one request id and only the client's credentials besides. Paths other than
  completions, chat/completions and models now get a JSON 404, a prefill reply that is not a JSON object a 502
  instead of an internal error, and replies carry the decode engine's headers.
- **A level measured by several load-generator processes runs exactly its users:** replicas and disaggregated trials
  split each level over several client processes (two per engine; for disaggregated pools, two per engine of the
  larger pool), and each took at least one user and a rounded-up even share, so a level of 1 ran as 2 users through
  a prefill/decode pair and as 8 through four replicas, and 8 users over six processes as 12. Now there are never
  more processes than users, the users add up to the level (8 over 6 is 2, 2, 1, 1, 1, 1), and each process gets
  prompts or sessions, and its share of a session level's turns and pool, in proportion to its users and adding up
  exactly, so every process runs about as many rounds. A session level has no more users per process than it has
  sessions there, since a session never has two steps in flight. Multi-engine levels below the process count, or not
  a multiple of it, measure differently than before (every default level of a 6- or 12-process trial), and so do
  session levels whose turns or pool do not divide evenly over the processes; single-engine trials are unchanged. A
  multi-GPU profile cached before this was measured the old way and is reused as it is: recalibrate it to measure it
  again.
- **Disaggregated pools (kP + mD) on 4+ GPUs:** after measuring prefill/decode pairs, `--phases` measures the best
  pair's settings as pools over every GPU (1P+3D, 2P+2D and 3P+1D on 4 GPUs; about a quarter, half and three
  quarters prefill on more), and serves the one that wins. The router sends each prompt to the prefill engine where
  it costs least (scored as the replicas balancer scores replicas: its prefix cache counts) and each decode to the
  decode engine with the fewest in flight. An engine whose connection is refused (so it never saw the request) is
  left out for a while and the request sent to another of its pool, each tried once; a decode engine found gone
  after the prefill answered costs no second prefill, and while every decode engine has refused lately nothing is
  prefilled. Every engine's /metrics is read every second, each on its own, as replicas' are: an engine's queue
  steers the choice in its pool, and an engine is found gone, or back, before a request does; after a restart a
  pool's engines are balanced afresh. The engines of a pool start, are watched and restart together.
  `/rigtune/cluster` shows both pools. `--max-in-flight measured` and cost count every decode engine and every GPU.
  The unified reference is one GPU, so `--phases auto` on 4+ GPUs compares pools with one GPU. The decode-GPU power
  stage runs only when the best has one decode engine, and a connector config naming an `engine_id` measures no
  pools. Not yet measured on GPUs.
- **`--layout auto` measures replicas of tensor-parallel engines on 4+ GPUs (TP x DP):** as many tp=2 replicas as
  the GPUs hold (2 on 4 GPUs, 3 on 6, 4 on 8), and tp=4 from 8 GPUs, each sharded at the single-GPU winner's
  batch and with the freed memory spent on batch, as plain tensor parallelism is: 2 more trials on 4 GPUs, 4 on
  8. `--layout replicas` stays one engine per GPU, whatever tp the single-GPU pick carries. The pick is served on
  the same consecutive GPU groups (a GPU left over is not used), each replica a tensor-parallel engine pinned to
  its group. `serve --profile` and the cache count a TP x DP profile's GPUs as replicas x tp. A `--layout auto`
  profile cached before this is reused as it is. Not yet measured on GPUs.
- **A tensor-parallel engine turns NCCL peer-to-peer off unless NVLink joins every pair of its GPUs:** NVML's
  peer-to-peer NVLink status, which an NVSwitch machine reports for every pair, rather than each GPU having some
  link (eight cards bridged in pairs have one each, and four of them cross PCIe). Where NVML cannot say for a pair,
  each GPU is judged alone, as before. A replica's engine judges the GPUs of its own group (a replica on GPUs 2 and
  3); an engine over the whole machine, and the profile's recorded launch arguments, judge the GPUs the engine would
  see (see "A tensor-parallel engine's NVLink is judged on the GPUs it runs on"). A seed command's own
  `--disable-custom-all-reduce` is no longer repeated.
- **cost_per_mtok pays for every GPU a trial runs on:** `--gpu-hourly-usd` is one GPU's price, and a replicas,
  tensor-parallel or disaggregated trial now pays it for each of its GPUs wherever trials are ranked by cost. A
  cost goal is still calibrated on one GPU only (a custom goal is refused with a multi-GPU layout), so what this
  changes today is `rigtune tradeoffs` re-scoring a layout or disaggregated profile under a cost goal or with
  prices (the recorded 2xA100 layout calibration, re-scored at an hourly price, now picks one GPU over two-way
  tensor parallelism, which made 1.7x the tokens on twice the GPUs), and `compare` rows, which carry their GPU
  count. `rigtune serve --spillover-endpoint` takes `--gpu-hourly-usd` for the hybrid report without a cost goal,
  and refuses a price that is not above 0 before starting anything.
- **The replicas balancer follows the prompt prefix:** each request goes to the replica where it costs least, the
  prompt tokens that replica would compute (less the part it is expected to hold) plus 1,024 tokens for each request
  already in flight there, instead of the least busy replica, and no replica is sent a request that would put it more
  than two requests (or a quarter of the average load per replica, if that is more) ahead of the least busy one. A
  returning conversation goes back to the engine that holds its history unless that engine is busier by more than the
  history is worth; users who share a long system prompt still spread, since the bound sends the overflow of the
  replica that holds it to the others. Requests without a prompt alternate as before. What a replica holds is a guess:
  keyed digests (never the text) of the first ~32k tokens of each prompt it answered with a 2xx in the last 10
  minutes. A replica that cannot be reached is left out and its entries dropped (see below for how long), and a
  request whose connection to it failed or timed out while connecting goes to another replica (each replica is tried
  once); a request that reached its engine (a read timeout, a dropped connection, a broken reply) is never sent twice.
  A request the front end cannot forward no longer keeps its replica's slot. `GET /rigtune/cluster` shows each
  replica's requests in flight, the requests sent to it and the connections to it that failed. Calibration measures
  replicas through the same balancer. Not yet measured on GPUs.
- **The replicas front end reads each engine's /metrics** (every second, each replica on its own): a request
  queued inside an engine counts twice in that replica's cost, since the front end's own count cannot tell it
  from a running one, and a reading older than 3 s is ignored. The readings never decide whether a request
  spills. vLLM serves the gauges (not with `--disable-log-stats`); SGLang serves /metrics only with
  `--enable-metrics`, which rigtune does not pass, so SGLang replicas get no readings. A refused connection to
  /metrics marks the replica gone before a request finds out, and an answer brings it back at once; a slow or
  unaccepted one only misses a reading. Each read costs vLLM's API server several milliseconds (not measured on a
  GPU yet). `/rigtune/cluster` shows each engine's last reading. Calibration measures replicas through the same
  front end, so it polls too.
- **Replicas are served by the same front end as one engine** (`create_app(..., replicas=[...])`; `create_lb_app`
  is now a thin wrapper): the balancer above picks the replica, and everything else behaves as for one engine. The
  engine's response headers pass through, an upstream timeout answers 504 instead of 502, `DELETE` and `OPTIONS`
  on `/v1/*` are forwarded, and `/rigtune/profile` gives the same summary. For one engine and for replicas, the
  engine's own `Date` and `Server` headers are no longer sent next to the front end's.
- **Hybrid spillover (`rigtune serve --spillover-endpoint URL[@MODEL]`):** a POST that finds every local slot taken
  goes to a second OpenAI-compatible API instead of queueing. The local limit is the busiest load the pick was
  measured to serve within its limits (`--spillover-max-local measured`, the default) or a number you give.
  `X-Rigtune-Policy: local-only` keeps a request on the local engine whatever the load (and counts it in the load);
  a spilled request carries only its body, content type, accepted types and the remote key (`--spillover-key-env`),
  never the client's credentials, cookies or other headers. Replies say where they were served (`X-Rigtune-Route:
  local | spillover`). A spilled request the remote API turns down before replying (unreachable, 429, 5xx,
  401/403/404 from a wrong key, URL or model, or 400/413/422 for a request it will not take, such as a sampling
  temperature newer Claude models refuse) is served locally instead of failing, past the limit. After a refusal of
  the remote's own the overflow stays local for a while instead of asking again (60 s after a 401 or 403; after a
  404, 60 s for that path only; a 429's Retry-After; 5 s otherwise), with one warning in the log per pause; a
  request it will not take pauses nothing, so one client's requests never stop the others spilling
  (`spillover_rejected_requests`, a warning at most once a minute per path). Warnings give the remote's reason from
  its JSON error with the key and URL secrets taken out, cut where it starts quoting a structure (a best effort to
  keep the request's own text out of the log); an error body is read for at most 2 s. `/rigtune/hybrid` counts local
  and spilled requests, refusals, the requests served locally instead of spilling, their tokens and, with
  `--spillover-price`, what the spilled ones cost. The URL may carry a path and its own query
  (`https://host/api/v1?api-version=...`, sent with every spilled request in place of the client's); the remote's
  connection must open within 10 s, after which a spilled request waits as long as a local one. Single-engine,
  replicas and disaggregated profiles. A request admitted under the limit that no local engine could be reached for
  (its connection, to the one engine, to every replica, or to every prefill engine or after the prefill answered
  every decode engine, was refused or timed out while connecting, so no engine began the reply) spills instead of
  failing, unless spilling is paused after a refusal; a local-only one still fails, and so does one the remote then
  refuses, with the local error as before (502, or 504 for a connection that timed out). With replicas the local
  limit counts the requests in flight on all of them, and while some cannot be reached it shrinks to the share of
  those that can (a replica whose connection failed, a request's or the /metrics poll's, counts as gone until it
  answers again; with none reachable none is admitted, and every request spills, until the poll finds one back,
  unless spilling is paused after a refusal). Only a failed connection tells it a replica is gone, so the requests
  already admitted when one goes down stay where they are. Its measured default is the busiest load the replicas
  layout met its limits at (without one, the engines' batch capacity), and calibration runs replicas at the same
  user levels as one GPU, so a measured default is never above the workload's top level: give
  `--spillover-max-local`, or calibrate on a workload with more users (`high-concurrency`), for more.
  `--gpu-hourly-usd` is one GPU's price, and the report prices every GPU the profile runs on
  (`cost_usd.local_gpus_hourly_usd`), both pools' for a disaggregated profile. With disaggregated engines the limit
  counts the requests in flight on every engine and shrinks to the smaller share of the prefill or decode engines
  that can be reached (0 while no engine of a pool can be reached, until the poll finds one back, and while a
  supervisor's pool has no engine running); an engine counts as gone once its connection fails, a request's or the
  /metrics poll's, and back once it answers. Its measured default is the disaggregated pick's own measured level,
  capped by what its decode engines batch (without one, that batch capacity). Not with `--max-in-flight`, which
  would hold requests back before they could spill. Overflow from replicas or disaggregated engines has not been
  measured on GPUs.
- **Spilled-request edits (`rigtune serve --spillover-omit FIELD,... --spillover-set FIELD=JSON`):** for a remote
  API that refuses what the local engine takes, a spilled request's top-level fields can be left out or set, e.g.
  `--spillover-omit temperature` for Claude models that take only the default sampling temperature behind
  Anthropic's OpenAI-compatible endpoint, or `--spillover-set thinking='{"type": "disabled"}'` (in Windows
  PowerShell 5.1, `'thinking={\"type\": \"disabled\"}'`). Values must be strict JSON (no NaN) and are on the
  command line, so not for secrets. The local engine always gets the request unedited. `model` (set by
  `URL@MODEL`), `messages`, `prompt`, `input`, `stream` and `stream_options` cannot be edited; `/rigtune/hybrid`
  lists the edited fields by name.

## 0.4.0 (2026-12-10)

The release behind the December 2026 results: the prefix form (`rigtune vllm serve ...`, +74% over the same command
on Qwen3.5-9B on an A100), the Hugging Face Hub drafter search, `--kernel auto`, and what Qwen4 needs (Python 3.14 and
`--trust-remote-code`), with which Qwen4-35B-A3B-FP8 on an H100 measured +37% over stock vLLM at 64 users, GSM8K
unchanged ([sessions](benchmarks/sessions/2026-12/)).

- **Drop-in prefix form (`rigtune [options] vllm serve ...` / `sglang serve` / `python -m sglang.launch_server`):**
  put `rigtune` in front of an existing serving command to measure it and candidate changes for up to 20 minutes
  (keeping weight precision, KV-cache type and at least the command's context length unless overridden, trying all
  speculation methods by default, and keeping the command on ties under tok/s goals), then serve the winner on the
  same port. Unmodelled commands fall back to running untouched (with an API-key guard when `RIGTUNE_API_KEY` or
  `--require-api-key` is set), `--as-is` serves the command unchanged, `--seed` / `--seed recipe` and `--keep` expose
  the same workflow on `rigtune serve`, intent rules (`rigtune/data/intent_rules.json`) propose high-value changes
  against the seed first, and `rigtune explain MODEL` explains what changed and why.
- **Hub drafter search and block drafters:** under `--speculative all`, rigtune searches the Hugging Face Hub for
  EAGLE3 heads, DFlash and DSpark drafters (`rigtune/headsearch.py`), checks each candidate's `config.json` against
  vLLM and SGLang's loader rules (`rigtune/heads.py`), chooses draft length from vLLM's acceptance curves
  (`rigtune/spec_length.py`), and remembers per-release refusals in `refused.json`. Adds `--drafts`, `--draft` and
  `--hub`, plus DFlash/DSpark support on both vLLM 0.33 and SGLang 0.5.23.
- **Reasoning harness (`python -m rigtune.reasoning`, extra `rigtune[reason]`):** evaluates direct, self-consistency
  and self-correction methods on Hendrycks MATH and Omni-MATH with `math-verify`, `--reasoning-effort`, preemption
  tracking and paired accuracy/GPU-second reporting.
- **Unified-memory GPUs, pre-quantized checkpoints and new architectures:** system-memory probing and GB10/Jetson
  handling (dynamic vLLM batch defaults, disabling CPU KV tiers on unified memory), file-based weight sizing and
  stored-precision handling (`ckpt-fp8`, `ckpt-nvfp4`, `ckpt-awq`, `.bin` sizing, offline snapshot inspection),
  Inkling 2 architecture/KV planning, and the `long-concurrent` workload preset (8,192-token prompts at 8/32/64
  users).
- **Start-up and stop-time telemetry:** the trial ledger's start-up record also tracks weight loading (`weights_s`),
  vLLM engine init (`engine_init_s`), engine stop time (`stop_s`), SGLang CUDA-graph capture and `torch.compile`
  totals.
- **High-concurrency kernel search, speculation prioritization, and external endpoint comparisons:**
  - Under `--speculative all`, trials are prioritized by expected yield (copy-heavy workloads try `suffix` first; general
    workloads try own `dspark`, `mtp` highest `k` first, Hub `dspark`/`dflash`, `eagle3`, `draft`/`assist`, `suffix`,
    then `ngram`), and `intent_rules.json` adds `hub-block-drafter-unused`.
  - `--kernel auto` generates a bounded, probe-filtered set of engine compiler/attention/CUDA-graph candidates tailored
    to the GPU, KV cache dtype, concurrency, and speculation depth (e.g. raising `cgmax` when `users * (k + 1) > 512`,
    `cg=FULL`, `opt=O3`, `attn=FLASHINFER`/`fa3`, SGLang `tc=1` at low/mid load).
  - `spec_length` couples `probe_tokens` and refinement notes to the effective `cgmax` CUDA-graph cap and surfaces
    multi-level batch-sensitivity notes when speculation helps at low concurrency but regresses at high concurrency.
  - `rigtune compare --endpoint LABEL=URL[@MODEL]` (with optional `--endpoint-key-env`) measures external
    OpenAI-compatible endpoints (such as Luminal or hosted APIs) interleaved under the exact same workload, limits,
    answer grader (`--check-answers`, graded against the stock reference), and verdict scorer, without ever serializing
    bearer tokens. Added `benchmarks/modal_high_conc_kernels.py` for GPU validation.
- **`--trust-remote-code`** on `plan`, `bench`, `recalibrate`, `compare` and `serve`, and taken from a `--seed` or
  prefix-form command that passes it: for model repositories with their own tokenizer or model code, such as Qwen4.
  Off by default, and it covers the repository you name only: a launch that loads another uploader's pre-quantized
  checkpoint, or a draft model, tokenizer or revision from another repository, goes without it, and an engine flag
  inside a profile or a `--rows` file never turns it on (in any spelling, or hidden in another flag's value, which is
  now passed as `--flag=value` when it starts with `-`; `--config` flag files are never passed on). Profiles
  calibrated with it are cached apart and reused only with it;
  `serve --profile` and `bundle import` refuse them (calibrate on the machine that runs the model instead).
- **Python 3.14:** rigtune installs on Python 3.14 (the bound was `<3.14`), as the `vllm/vllm-openai:qwen4` image
  ships it; CI runs the suite on 3.14 against the newest dependency releases.
- **Security and reliability hardening:** blocked `/v1/` path traversal and `media_refusal` dot-segment bypasses in
  the proxy and load balancer; stripped credential environment variables and secret flag defaults from engine probes;
  hardened `seed._flags` secret parsing and dotted-secret stripping; sanitized `ModelSpec.safe_id` and enforced cache
  directory containment; validated `--profile` extra flags and prepared model IDs; stripped hardware/local-path maps
  from `/rigtune/profile`; made `bundle import` stage and verify all files before committing; fixed `DisaggSupervisor`
  routing after restarts, `ServingMiddleware` atomic semaphore acquisition, `httpx` connection pool limits,
  `stage_confirm` budget-expiry handling, deduplicated `skipped_budget` rows, `spec_first` ordering in budgeted
  pre-sweeps, `kernels.release` pre-release parsing, `llamacpp` subdirectory GGUF and `BF16` detection, `sglang`
  negative memory-fraction clamping, and `reasoning.run.SequenceLimit` urgent-cancellation deadlock.
- Every vLLM launch keeps Triton's kernels and autotune results in `~/.rigtune/kernel-cache/triton`
  (`TRITON_CACHE_DIR`), so a calibration no longer compiles and autotunes them again for each configuration. On
  Qwen3.5-9B on an A100, a new `max_num_seqs` started its engine in 57 s instead of 137 s, and with about 15% more KV
  cache ([the kernel cache](docs/usage.md#the-kernel-cache)). A `TRITON_CACHE_DIR` you set wins;
  `RIGTUNE_KERNEL_CACHE` moves the cache or turns this off. Profiles, the ledger and verdicts do not record it.
- The trial ledger records a vLLM 0.33 start that loaded the whole model from its AOT compile cache as a compile
  cache hit. It recorded no answer before, because 0.33 then prints no compile-range line: the A40 session's three
  Gemma 4 relaunches that compiled in 0.5 s were counted as unknown.
- The trial ledger's start-up record gains `warmup_s`: vLLM's first-forward profiling and warm-up run, where Triton
  compiles and autotunes on a cold cache. Read back from the A100 session's logs, it is 81-82 s on every
  Qwen3.5-9B launch and under 0.3 s on Gemma 4 12B.
- A trial with speculative decoding records its acceptance (`metrics.spec_acceptance`): the share of drafted
  tokens the model kept and the tokens per verification step. On vLLM it comes from the change in its `/metrics`
  counters over the workload; on SGLang, and on vLLM when those cannot be read, from the log lines written while the
  workload ran. The answers a gate or quality probe grades afterwards are never counted. Read from the A100
  session's logs, Qwen3.5-9B's MTP head kept 67% of 3 drafted tokens (3.0 tokens per step) and n-gram 5-10%. Gemma
  4 12B's assistant kept 50% with 1 drafted token, which is why it gained little. Trials without speculation are
  written exactly as before.
- A verdict's answer table gains a "Cut off" column: the answers that stopped at the token limit, graded wrong
  whatever they would have said. It was in verdict.json only; on the A100 comparison it is 19 to 27 per row. A
  verdict of a result from before the count shows "-", not 0.
- Under `--speculative all`, the leading engine is tuned first. Engines offering more strategies went first, which
  was meant for speculation on one engine only, but by then every engine has speculated. On the A100 calibration
  of Qwen3.5-9B, SGLang (937 tok/s with MTP) still offered an fp8 KV cache that vLLM refuses with MTP. So it was
  tuned first, and the hour ran out before vLLM's leader (1023) got a single tuning trial or its confirm round. A
  calibration with time for everything can now run fewer trials: an engine the tuned leader leaves more than 10%
  behind is skipped by the rule that already skipped an engine tuned second.
- `rigtune bundle export` and `rigtune bundle import` carry a profile and the kernel cache that starts it warm to
  another machine with the same GPU, in one file with a manifest and every file's sha256. Import checks the
  profile as `serve --profile` does, writes only listed, matching, regular files inside the kernel cache, never
  over one already there, and prints the command that serves it. A bundle holds every configuration the
  calibration compiled, and compiled caches can hold the exporting machine's paths. Measured end to end on fresh
  Modal A100s (135 s warm vs 297 s cold).
- `rigtune serve <model> --profile FILE` serves a profile's pick calibrated on another machine with the same GPU,
  without calibrating. It refuses, saying why, when the GPUs, the engine or its libraries differ, when the model was
  a local folder this machine lacks, or when the pick is disaggregated; a different CPU, RAM, driver or CUDA is a
  warning unless the pick leans on the host (a KV-cache tier, llama.cpp layers on the CPU, a CPU-only engine).
  Before, a copied profile matched only a machine identical down to its CPU, RAM and driver.
- vLLM's own caches join Triton's in rigtune's kernel cache: `VLLM_CACHE_ROOT` in `~/.rigtune/kernel-cache/vllm`
  (torch.compile and AOT caches, Inductor's among them, and startup plans) and `FLASHINFER_WORKSPACE_BASE` in
  `~/.rigtune/kernel-cache/flashinfer`. One directory then holds every cache a vLLM launch writes, which is what
  lets them be carried to another machine: on a fresh A100, a copy started Qwen3.5-9B's pick in 140 s against
  280 s cold. Each configuration compiles once after upgrading, since `~/.cache/vllm` is not read any more. A
  variable you set wins, and `RIGTUNE_KERNEL_CACHE=off` leaves all of them to vLLM.
- `rigtune serve` logs how each engine start went, restarts included, from the engine's log as calibration
  records each trial: for vLLM, `vllm ready in 88 s: compile cache hit, kernel warm-up 0.3 s, CUDA graphs 23 s`,
  or what it compiled when its caches did not hold. The record is under `startup` in `/health`'s `backend` too
  (not in the minimal `/health` an API key leaves). A warm start was silent before, and so was a cold one.
- A `--budget` now holds back the time to re-measure the pick: a typical trial for each `--confirm-rounds`. On
  the A100 calibration of Qwen3.5-9B the hour ran out in the tuning stages, so the pick was chosen on search runs
  alone and never re-measured, and the first of those had started with a cold kernel cache, which costs about 15%
  of the KV cache. The confirm stage re-measures the rest of its shortlist while the budget lasts; holding back
  the whole shortlist's time instead, after a slow cold first start, could take a short budget's last stages away.
  Without `--budget`, or with `--confirm off`, nothing changes.
- rigtune finds vLLM's source where Debian's Python installs it, in `dist-packages`, as vLLM's own Docker image
  does (`/usr/local/bin/vllm` run by `/usr/bin/python3`). It looked only in `site-packages`, so with that image
  every feature read from vLLM's source was off without a note: the checkpoint's MTP head was never offered, and two
  20-minute calibrations of Qwen3.5-9B on Modal picked plain bf16.
- The confirm note counts the configurations re-measured, not the shortlist, and says when the budget ran out
  first: a 20-minute calibration that re-measured only its pick said "re-measured the best 3 configurations".
- On vLLM, `--speculative all` offers the checkpoint's own MTP head for any family vLLM has an MTP draft for, not
  only Qwen3.5: rigtune asks vLLM, in its own Python, to apply its own config rewrite to the model's config (about
  twenty families at 0.33: Inkling, DeepSeek, GLM, Kimi, MiMo, Ernie and more), kept per install and model commit.
  The checkpoint is read first and vLLM is asked only when it holds a head, now found in every layout 36 checkpoints
  on the Hub use: declared in `mtp_config` (Inkling) or not at all (Qwen3-Next, LongCat, found through the weight
  index), stored as `model.mtp.*` or as decoder layers past the last (DeepSeek, GLM, Step), and sized without
  counting a head's own embedding or output head twice. A head vLLM has no draft for is noted; one it could not be
  asked about is tried, with a note. With the engine probe off, as before: Qwen3.5 only, read from vLLM's source.
  For a family other than Qwen3.5 the profile says what is not checked: the head's cache is planned by Qwen3.5's
  rule and its load-time copy of the embedding is not planned. The fp8 output head stays Qwen3.5's; 3 tokens are
  not offered on a head of 2 layers, which vLLM refuses. A head of more than one layer is planned at every depth
  vLLM might build, taking the largest of each part of the cache, since one more layer can make the cache smaller.
  Qwen3.5's head is offered as before.
- SGLang is offered the checkpoint's own MTP head the same way: for any family SGLang has an MTP draft for, asked of
  SGLang itself (it builds the draft's model config as a launch does), only for a checkpoint that holds the head,
  since SGLang's rules rename by architecture whatever the weights hold; with the engine probe off, Qwen3.5 only, as
  before. The KV pool is planned with the layers SGLang says its draft reads (1 for most of its rules), not the
  checkpoint's count. Qwen3.5's head is offered as before.
- Under `--speculative all`, a setting of the checkpoint's own MTP head whose start failed for a reason of its own
  (a load failure, or no cause in the log) is not launched again in that calibration at other batches or prefill
  budgets; 0.3.0 launched it each time. The setting is the engine, the target's weights, KV cache and tensor
  parallelism, the token count and the output-head quantization, so the head's other settings are still tried. A
  memory shortage never blocks it (out of memory, or vLLM's and SGLang's other words for it, found in the log,
  where it often sits above the tail), nor does a start that ran out of time, a failure after a memory retry, the
  target's multimodal profiling, a kernel setting, or the same setting having started earlier. The profile says how
  many trials each block skipped.

## 0.3.0 (2026-11-18)

The release behind the November 2026 results: on Qwen3.5-9B and Gemma 4 12B, with vLLM 0.33.0 and SGLang 0.5.23,
rigtune's pick beat stock vLLM and SGLang, vLLM's `auto_tune`, BentoML's llm-optimizer and expert settings, with
answers checked on all 1,319 GSM8K items ([results](docs/benchmarks.md#2026-models-on-current-engines)).

Upgrading: profiles cached by 0.2.x are recalibrated once, on first use (see "Caching" below).

### Comparing against other setups

- `rigtune compare --verdict` scores a comparison as a win, tie or loss against every row, records every run as it
  is measured, and writes a verdict in Markdown and JSON with what it ran on. Each round starts one row later.
  `rigtune verdict` scores a comparison again, at other thresholds or from the runs of one that stopped early.
- `--expert` adds rows with the settings each engine's own tuning guide recommends (`rigtune/data/expert_rows.json`,
  each quoted with its page); `--bare-stock` adds vLLM and SGLang launched with the model and port alone; `--rows`
  adds other tools' picks (vLLM `auto_tune`, llm-optimizer, AIConfigurator), or records why one does not apply.
- `--check-answers gsm8k` grades every row's answers while its engine is up, every item unless `--check-items`
  says fewer, and no row wins on answers that got worse or went unchecked. A model whose chat template thinks is
  graded with thinking off, answers get 1,024 tokens, and the verdict says how many stopped at that limit.
- `--levels` measures every row at other numbers of users, and the verdict names the settings that cannot act at
  the levels measured.

### Accuracy

- `--eval-set` gates weight precisions and the final configuration on labelled accuracy, with a paired
  non-inferiority bound. GSM8K's test set is bundled as the default, with exact, contains, regex and choice
  graders. `--quant auto` includes pre-quantized checkpoints when an eval set gates them.
- The served configuration is certified, KV cache and speculation included, or a certified fallback is served
  (`--eval-attempts`, default 3), or calibration fails. The gate is graded with thinking off when the model's
  template thinks.

### Speculative decoding

- `--speculative all` offers a checkpoint's own MTP head (read from its files, fp8 heads where the engine takes
  them), n-gram, EAGLE-3 heads verified against their config, Gemma 4 assistants, and draft models on vLLM and
  SGLang, with room planned for the draft. Engines are chosen after the speculation stage.
- `--drafts verified` and `--draft` check a second model against its target from their files and pin the pair;
  verdicts and evidence are kept atomically and read from the Hub, local directories or the cache (`--hub off`).
- Suffix decoding is offered only where arctic-inference's suffix tree loads in vLLM's own Python, and a failed
  start names the cause.

### Models, workloads and goals

- 2026 hybrid-attention models (Qwen3.5, Gemma 4 and others) are planned with KV memory per layer type, even when
  the engine's registry cannot be imported. Image, audio and video input is refused when a text-only pick serves.
- Session replay: `--sessions`, `--session-pool`, `--session-turns`, `--history` and `--session-system` replay
  multi-turn conversations turn by turn, and files may give each request's full message list. Prefix reuse is
  measured and reported by kind of request.
- `--kv-tier` tries a CPU KV-cache tier (vLLM's native one, SGLang's hierarchical cache) only when the working set
  outgrows the GPU pool, after checking host memory.
- Goals: `--optimise` one metric within `--limit` bounds, for goals no preset expresses. `cost_per_mtok` prices a
  goal at `--gpu-hourly-usd` and `--kwh-usd`. `rigtune tradeoffs` shows what a goal's limits cost from the recorded
  trials.
- `--arrival-rate` scores efficiency per request at a stated rate, from measured idle power, wind-down and the
  NVML energy counter. `rigtune serve` reports the live rate and says when it differs.

### Engines

- Checked with vLLM 0.11.0, 0.29.0 and 0.33.0, and SGLang 0.5.19 and 0.5.23. Other releases get a warning, not a
  refusal. `rigtune conformance` checks an engine release on a GPU and writes the record.
- Feature checks ask each engine's own Python for its flags, architectures and speculative methods
  (`rigtune probe --engines`), falling back to its source text.
- `rigtune selfcheck` exercises the load client against a fake engine at 64 and 128 users; above 100 users each
  user gets its own connection.
- An engine's model-code failure at start-up is recorded as a load failure and not retried; vLLM's multimodal
  profiling failure is retried text-only.

### Kernel settings

- `--kernel K=V` on `bench`, `recalibrate`, `compare` and `serve` tries one named engine kernel setting (an
  attention backend, a CUDA-graph mode or cap, a compile level) on each tuned engine's leader and keeps it only on
  a measured win ([kernel settings](docs/usage.md#kernel-settings---kernel)). Opt-in and unmeasured: without it
  nothing changes.
- New failure kind `kernel_refused`, for an engine that exits at start-up naming a kernel setting.
- `rigtune probe --engines` asks vLLM one more question (its graph and compile settings), so each install is
  asked again once.

### Trial ledger

- Every calibration that launches engines appends each of its trials to a trial ledger,
  `~/.rigtune/ledger/<hardware hash>/<model>.jsonl`, and the profile records its `calibration_id` there
  ([the trial ledger](docs/usage.md#the-trial-ledger)). On by default; `RIGTUNE_LEDGER=off` turns it off. It
  changes no trial and no pick, and a profile calibrated without it is written exactly as before.
- The ledger records each launched trial's start-up cost beside the trial: seconds to the first healthy answer,
  and for vLLM the CUDA-graph capture time and size, compile seconds, compile-cache hit, and any CUDA-graph mode
  the engine said it changed. Profiles are written exactly as before.
- `rigtune ledger show`, `rigtune ledger verify <profile>` and `rigtune ledger rebuild <id> --out FILE` list
  the ledger's calibrations and trials, check a profile against its calibration's records (the pick re-derived
  from its table included), and write a lost profile back from the ledger, byte for byte.

### Caching

- Cached profiles are reused only where they answer the request: each records the constraints it was scored with
  and the Hub commit of the model it measured, and is checked against both, and against the GPU driver, CUDA and
  engine library versions, when reused. Profiles written by earlier releases carry no constraints, so each one is
  recalibrated once, on first use; the log names the reason whenever a cached profile is not reused.

### Serving

- The proxy reads streamed replies event by event, so token counts split across network chunks are no longer
  lost, and times TTFT at the first event with generated output rather than the first chunk (usually a role-only
  delta). Generated output includes `reasoning`, `reasoning_content` and `tool_calls`, in the proxy and in the
  calibration client alike. Calibration TTFT changes only where an engine returns those fields: session replay of
  a reasoning model whose engine separates its reasoning (vLLM with gpt-oss, llama.cpp's default reasoning format)
  now times the first reasoning token, where it timed the first answer token.
- The single-engine proxy answers an upstream timeout with 504 (it answered 502); other upstream errors still
  answer 502. `rigtune serve` gives it no upstream timeout, so this appears only for a caller of `create_app` that
  sets `request_timeout`.
- `/health` now answers 503 while the engine is alive but not ready (restarting, or after three missed health
  checks in a row); it answered 200 for any live process before. Its body gains `backend.ready` beside
  `backend.alive`. Start-up and health checks count only a 2xx answer from the engine as ready.
- `rigtune serve` has an optional bearer API key and opt-in limits: `--max-in-flight N|measured` with a bounded
  queue, `--idle-timeout`, `--max-body-mb` and `--body-timeout`. All are off by default, so serving is unchanged.

### Calibration controls

- New opt-in calibration controls: `--strict-constraints`, `--confirm-rounds N` and `--min-requests N`
  ([safeguards](docs/runtime-hardening.md)). Without them calibration runs as before.
- `--eval-set` with a multi-GPU `--layout` or `--phases` is refused before calibrating.

### Packaging and CI

- `starlette` and `anyio` are declared as direct dependencies (fastapi already installed them).
- CI pins the direct runtime dependencies (`constraints/core.txt`), keeps an unpinned job beside it, and
  type-checks the two new serving modules with mypy. The release workflow also checks that the bundled GSM8K set
  is in the wheel.
