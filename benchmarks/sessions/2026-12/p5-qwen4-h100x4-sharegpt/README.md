# Qwen4-35B-A3B-FP8 on four H200s, ShareGPT conversations (14 Dec 2026)

**These cards were H200s, not H100s.** The folder is named after what was requested (`--gpu H100`); Modal allocated
H200s. `calibrate.log` names the card, and `ramp-stock-tp-server.log` reports 124.79 GiB available for the KV cache,
which an 80 GB H100 does not have. The name is kept so that links to it keep working.

rigtune's pick, stock tensor parallelism and stock data parallelism ran one after another on the same four cards, so
the comparison between them stands. The absolute speeds are an H200's, and whether the same layout wins on H100s,
which have less memory and memory bandwidth, was not measured. Results: [summary.md](summary.md).
