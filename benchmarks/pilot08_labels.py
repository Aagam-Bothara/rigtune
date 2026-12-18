"""The 0.8 pilot's workload: a classifier that reads a long, shared system prompt and one excerpt of a US government
report, and answers one topic letter (PLAN-0.8.md, "Paid pilot proposal", item 2: about 10,000 shared system tokens
and 2,500 distinct report tokens a request, one label capped at two tokens, 64 users).

The system prompt is generated here, deterministically, and committed as pilot08_system.txt: topic definitions and
worked examples written for this file. It quotes no report. The reports themselves are never committed: the pilot
reads the public test split of ccdv/govreport-summarization inside the container, as the 16 December run did
(sessions/2026-12/g4-26b-fp8-rtxpro6000/reports/make_reports.py), cuts each to its first 2,500 tokens with the
model's own tokenizer, and splits them once into a search set and a held-out set.

    python -m benchmarks.pilot08_labels --write    # regenerate pilot08_system.txt after editing this file
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

SYSTEM_FILE = Path(__file__).resolve().parent / "pilot08_system.txt"
DATASET = ("ccdv/govreport-summarization", "document/test-00000-of-00001.parquet")
DATASET_REVISION = "4e21184e01ae8017e2c036e180fe5e541fef60a0"  # resolved from the Hub on 18 December 2026
EXCERPT_TOKENS = 2500
SPLIT_SEED = 8
PREFACE = "Report excerpt:\n\n"
QUESTION = "\n\nWhich topic letter fits this report best? Answer with one letter only."

# One letter each: every one is a single token in Gemma 4's tokenizer, so a 2-token cap leaves room for the end.
TOPICS: Dict[str, Tuple[str, str]] = {
    "A": ("Health and human services",
          "Medicare, Medicaid, public health, hospitals, drug approval and pricing, health insurance, veterans' "
          "medical care, disease surveillance, mental health and substance use, nursing homes, food safety when "
          "the question is illness rather than farming, and the agencies that run these programs."),
    "B": ("Defense and homeland security",
          "The armed services, weapons acquisition, military readiness and bases, defense budgets and contractors, "
          "nuclear weapons, intelligence, border security, immigration enforcement, emergency management, "
          "cybersecurity of national systems, and counterterrorism."),
    "C": ("Economy, budget and taxes",
          "Federal spending and deficits, appropriations, the tax code and the agency that collects taxes, "
          "financial regulation, banks and markets, housing finance, small business lending, trade statistics, "
          "the national debt, and the costs of federal programs in general."),
    "D": ("Energy, environment and natural resources",
          "Oil, gas, coal, nuclear power and renewables, the power grid, pollution and its regulation, climate, "
          "water supply, public lands, wildlife and fisheries, forests and wildfire, mining, and agriculture when "
          "the question is land, crops or conservation."),
    "E": ("Transportation and infrastructure",
          "Highways, bridges, transit, rail, aviation and air traffic control, ports and shipping, pipelines as "
          "transport, the postal service, broadband and telecommunications networks, and federal buildings and "
          "construction."),
    "F": ("Education, labor and social programs",
          "Schools, student aid, colleges, job training, wages and workplace safety, unemployment insurance, "
          "Social Security retirement and disability benefits, nutrition assistance, child care, housing "
          "assistance for families, and programs for people with low incomes."),
    "G": ("Foreign affairs and international trade",
          "Diplomacy, foreign aid and development, embassies, sanctions, treaties, international organizations, "
          "export controls, tariffs and trade agreements, and relations with particular countries or regions."),
    "H": ("Justice and government operations",
          "Courts, law enforcement, prisons, civil rights, elections, the census, federal workforce and pay, "
          "agency management, information technology across government, records, ethics, grants management, "
          "and oversight of how agencies are organized and run."),
}
LABELS: List[str] = list(TOPICS)

# Material for worked examples: who did the work, on what, and what they found. Written for this file.
_SUBJECTS: Dict[str, Sequence[str]] = {
    "A": ("payments to hospitals for outpatient care", "a state's Medicaid eligibility checks",
          "drug shortages at retail pharmacies", "oversight of clinical laboratories",
          "waiting times at veterans' clinics", "inspections of nursing homes",
          "grants for opioid treatment", "the reporting of hospital-acquired infections",
          "prices paid for prescription drugs", "readiness for an influenza pandemic"),
    "B": ("the cost growth of a new fighter aircraft", "maintenance backlogs at naval shipyards",
          "screening of travelers at airports", "the security of nuclear materials",
          "recruiting and retention in the Army", "disaster relief after a hurricane",
          "the protection of federal networks from intrusions", "spare parts for helicopters",
          "detention standards at the southern border", "the readiness of reserve units"),
    "C": ("improper payments across federal programs", "the collection of unpaid taxes",
          "the long-term outlook for the federal debt", "capital rules for large banks",
          "losses at a federal mortgage insurer", "loans to small businesses after a disaster",
          "the cost of tax credits for research", "fees charged by federal agencies",
          "oversight of credit rating agencies", "the budget for a spending program over ten years"),
    "D": ("cleanup of a former weapons production site", "royalties from oil and gas leases",
          "the reliability of the electricity grid", "emissions from power plants",
          "drought and the supply of irrigation water", "grazing on public rangelands",
          "the management of wildfire risk", "the disposal of spent nuclear fuel",
          "conservation payments to farmers", "protection of an endangered fish"),
    "E": ("the condition of highway bridges", "delays in modernizing air traffic control",
          "safety oversight of commuter railroads", "dredging at coastal ports",
          "the finances of the postal service", "broadband subsidies in rural areas",
          "the cost of a new courthouse", "transit grants for buses",
          "inspections of commercial trucks", "the funding of the highway trust fund"),
    "F": ("student loan repayment plans", "the accuracy of disability benefit decisions",
          "job training for dislocated workers", "fraud in a nutrition assistance program",
          "the safety of child care facilities", "overtime pay rules",
          "graduation rates at for-profit colleges", "waiting lists for housing vouchers",
          "unemployment insurance during a recession", "the solvency of the retirement trust funds"),
    "G": ("foreign aid for health programs abroad", "the security of embassies",
          "the enforcement of export controls on sensitive technology", "sanctions on a foreign government",
          "contributions to international organizations", "a free trade agreement with a group of countries",
          "tariffs on imported steel", "assistance to refugees overseas",
          "programs to counter narcotics abroad", "the staffing of overseas posts"),
    "H": ("the accuracy of the decennial census", "the security of election equipment",
          "the backlog of cases in immigration courts", "conditions in federal prisons",
          "the hiring of federal employees", "the modernization of agency computer systems",
          "the retention of federal records", "oversight of grants to local governments",
          "civil rights complaints at a federal agency", "the management of an agency's reorganization"),
}
_WHO = ("The Government Accountability Office", "An inspector general", "The Congressional Research Service",
        "A congressional committee", "The agency's own auditors", "An independent commission")
_VERBS = ("reviewed", "examined", "assessed", "analyzed", "looked into", "evaluated")
_FINDINGS = ("found weaknesses in how the agency tracks results", "estimated the cost over the next decade",
             "recommended clearer guidance to the field offices", "found that data were incomplete",
             "described the history of the program and options for Congress",
             "found that oversight had improved but gaps remain", "compared spending across states",
             "made several recommendations, most of which the agency accepted",
             "found that goals were not measurable", "summarized recent legislation and its effects")

# Hard cases: a subject that sounds like one topic but belongs to another, and why.
_HARD: Sequence[Tuple[str, str, str]] = (
    ("health care for service members at military hospitals", "B",
     "the question is how the military runs its own facilities and readiness, so B, not A"),
    ("veterans' disability compensation claims", "F",
     "it is a benefit payment program, so F; medical care itself at veterans' clinics would be A"),
    ("the tax treatment of health insurance", "C", "the subject is the tax code, so C, not A"),
    ("pollution from military bases", "D", "the question is environmental cleanup, so D, not B"),
    ("the cost of the census", "H", "the census is a government operation, so H, even though cost is asked"),
    ("food aid shipped overseas", "G", "aid to other countries is foreign affairs, so G, not F"),
    ("cyber attacks on the electricity grid", "B",
     "the question is protecting national systems from attack, so B; grid reliability alone would be D"),
    ("loans to farmers", "C", "the subject is credit and its cost, so C; conservation on farms would be D"),
    ("security screening at ports", "B", "the question is border security, so B; port dredging would be E"),
    ("the student loan portfolio's cost to the budget", "C",
     "the question is federal budget cost, so C; how borrowers repay would be F"),
    ("information technology at the tax agency", "H",
     "the question is how an agency runs its systems, so H, even though the agency collects taxes"),
    ("trade adjustment help for workers who lost jobs to imports", "F",
     "it is job training and benefits for workers, so F, not G"),
)


def _examples(rng: random.Random, per_topic: int) -> List[str]:
    out = []
    for letter in LABELS:
        for subject in rng.sample(list(_SUBJECTS[letter]), per_topic):
            out.append(f"{rng.choice(_WHO)} {rng.choice(_VERBS)} {subject} and {rng.choice(_FINDINGS)}.\n"
                       f"Answer: {letter}")
    rng.shuffle(out)
    return out


def system_prompt() -> str:
    """The pilot's shared system prompt, the same text on every request. About 10,000 Gemma 4 tokens."""
    rng = random.Random(2026)
    parts = [
        "You label excerpts of reports written for the United States Congress and federal agencies by their main "
        "topic. Each request gives you the first part of one report. Read it, decide which one of the eight topics "
        "below it is mainly about, and answer with that topic's letter: one letter, A to H, and nothing else. Do "
        "not explain, do not repeat the question, and do not add punctuation.",
        "How to decide. A report is about the topic of the program, policy or activity it examines, not about the "
        "office that wrote it: almost every report is written by an auditor or a research office, so who wrote it "
        "never decides the letter. When a report touches several topics, choose the one its findings and "
        "recommendations are mainly about. When a report asks what something costs, choose the topic of the thing "
        "that costs money, unless the report is about the budget or the tax code itself. When you are unsure "
        "between two letters, prefer the one whose agencies and programs the excerpt names most often.",
        "The topics:",
    ]
    for letter, (name, scope) in TOPICS.items():
        parts.append(f"{letter}: {name}. {scope}")
    parts.append("Cases that are easy to get wrong, with the right letter and the reason:")
    for subject, letter, why in _HARD:
        parts.append(f"A report on {subject}: {letter}. {why[0].upper()}{why[1:]}.")
    parts.append("Worked examples. Each describes a report in one sentence and gives the letter you would answer.")
    for i, example in enumerate(_examples(rng, 10), 1):
        parts.append(f"Example {i}. {example}")
    parts.append("Longer worked examples, closer to what you will read:")
    for i in range(1, 81):
        letter = LABELS[(i * 5) % len(LABELS)]
        subject = _SUBJECTS[letter][(i * 3) % len(_SUBJECTS[letter])]
        other = LABELS[(i * 5 + 3) % len(LABELS)]
        parts.append(
            f"Long example {i}. {rng.choice(_WHO)} {rng.choice(_VERBS)} {subject}. The report opens with "
            f"background on how the program began and how much it spends each year, then sets out the questions "
            f"it was asked to answer. It {rng.choice(_FINDINGS)}, and it also mentions, in passing, "
            f"{_SUBJECTS[other][i % len(_SUBJECTS[other])]}, which is not its main subject. "
            f"Answer: {letter}")
    parts.append("Answer with one letter, A to H, and nothing else.")
    return "\n\n".join(parts) + "\n"


def build_lines(documents: Sequence[str], tokenizer, system: str, *, excerpt_tokens: int = EXCERPT_TOKENS,
                holdout: int = 300) -> Tuple[List[dict], List[dict]]:
    """(search lines, held-out lines): one-request session lines, each a report cut to its first `excerpt_tokens`
    tokens, with the shared system message, the label set and a 2-token cap. Reports shorter than the excerpt are
    left out. The split is fixed (SPLIT_SEED), so every run and every arm sees the same two sets."""
    cut = []
    for doc in documents:
        enc = tokenizer.encode(doc, add_special_tokens=False)
        if len(enc.ids) < excerpt_tokens:
            continue
        cut.append(doc[: enc.offsets[excerpt_tokens - 1][1]])
    random.Random(SPLIT_SEED).shuffle(cut)
    if not 0 < holdout < len(cut):
        raise ValueError(f"{len(cut)} reports of at least {excerpt_tokens} tokens cannot give {holdout} held out "
                         "and some to search on")
    lines = [{"session": f"r{i}", "request": 1, "max_tokens": 2, "labels": LABELS,
              "messages": [{"role": "system", "content": system},
                           {"role": "user", "content": PREFACE + text + QUESTION}]}
             for i, text in enumerate(cut)]
    return lines[holdout:], lines[:holdout]


def write_lines(path: Path, lines: Sequence[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")


def load_documents(cache_dir: str, token=None) -> List[str]:
    """The public reports, read in the container (pyarrow is installed there)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET[0], DATASET[1], repo_type="dataset", revision=DATASET_REVISION,
                           cache_dir=cache_dir or None, token=token)
    table = pq.read_table(path)
    return [str(x) for x in table.column(table.column_names[0]).to_pylist()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="regenerate " + SYSTEM_FILE.name)
    if ap.parse_args().write:
        SYSTEM_FILE.write_text(system_prompt(), encoding="utf-8", newline="\n")
    print(f"{len(system_prompt())} characters")
