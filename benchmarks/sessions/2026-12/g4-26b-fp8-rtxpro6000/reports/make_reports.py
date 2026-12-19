import json
import random
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from tokenizers import Tokenizer

tok = Tokenizer.from_file(hf_hub_download("RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic", "tokenizer.json"))
t = pq.read_table(
    hf_hub_download(
        "ccdv/govreport-summarization", "document/test-00000-of-00001.parquet", repo_type="dataset"
    )
)
print(t.column_names, t.num_rows)
docs = [str(x) for x in t.column(t.column_names[0]).to_pylist()]
ASK = "Read this report and write a detailed summary of its findings, with the main figures.\n\n"
out = []
for d in docs:
    ids = tok.encode(d, add_special_tokens=False)
    if len(ids.ids) < 7950:
        continue
    out.append(ASK + d[: ids.offsets[7949][1]])
random.Random(16).shuffle(out)
with open("reports.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for p in out:
        f.write(json.dumps({"prompt": p}) + "\n")
n = [len(tok.encode(p).ids) for p in out[:50]]
print(len(out), "prompts", min(n), max(n))
