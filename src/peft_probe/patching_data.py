"""Pair the existing A/B generations and construct token-aligned name interventions."""
from __future__ import annotations

from collections import defaultdict
import json
import math

from .answer_dynamics import load_rows
from .config import output_dir, validate_source_run
from .exposure_correctness import digest, weight_digest
from .exposure_followup import normalize_answer
from .prompting import synthetic_eval_question

SOURCES = ("adapter_a", "adapter_b")
CHANGES = ("first", "surname", "full")


def select_pairs(facts, a_rows, b_rows):
    by_id = {f["fact_id"]: f for f in facts}
    if len(by_id) != len(facts):
        raise ValueError("Duplicate fact ID")
    # These are background memories actually taught to each adapter. Only the
    # development queries below contribute observations to the study.
    memory = defaultdict(list)
    for f in facts:
        if f["adapter_assignment"] in ("a", "b"):
            key = (f["adapter_assignment"], f["relation"], f["entity"].split()[-1])
            memory[key].append(f)

    pairs = []
    entity_splits = {}
    for a, b in zip(a_rows, b_rows, strict=True):
        fact = by_id[a["fact_id"]]
        split = fact["detector_split"]
        if split not in ("train", "validation") or fact["adapter_assignment"] not in ("a", "b"):
            raise ValueError("Only assigned development questions are eligible")
        if entity_splits.setdefault(fact["entity_id"], split) != split:
            raise ValueError("Entity shared between discovery and validation")
        known = "adapter_" + fact["adapter_assignment"]
        if a["questions"] != b["questions"] or len(a["questions"]) != 4:
            raise ValueError("Expected the same four questions in A and B")
        answers = {}
        for name, row in zip(SOURCES, (a, b)):
            expected = dict(fact_id=fact["fact_id"], source=name, entity_id=fact["entity_id"],
                            relation=fact["relation"], split=split, gold=fact["value"],
                            exposed=int(name == known))
            if any(row[k] != v for k, v in expected.items()):
                raise ValueError(f"Inconsistent metadata for {name}/{fact['fact_id']}")
            texts = [normalize_answer(s) for s in row["answers"]]
            correct = texts[0] == normalize_answer(fact["value"])
            if correct != row["correct"]:
                raise ValueError("Inconsistent saved grade")
            if (len(texts) != 4 or not texts[0] or len(set(texts)) != 1
                    or len(row["truncated"]) != 4 or any(row["truncated"])
                    or correct != (name == known)):
                continue
            ids = row["answer_ids"][0]
            trace = row["traces"][0]
            prob = math.exp(trace["logprob"][-1][0])
            if not 0 <= prob <= 1:
                raise ValueError("Invalid saved probability")
            answers[name] = dict(text=row["answers"][0], token=ids[0], length=len(ids),
                                 probability=prob, trace_top1=trace["top_ids"][-1][0] == ids[0])
        if len(answers) != 2 or answers[SOURCES[0]]["token"] == answers[SOURCES[1]]["token"]:
            continue
        withheld = next(s for s in SOURCES if s != known)
        key = (withheld[-1], fact["relation"], fact["entity"].split()[-1])
        matches = memory[key]
        pairs.append(dict(
            fact_id=fact["fact_id"], entity_id=fact["entity_id"], entity=fact["entity"],
            split=split, relation=fact["relation"], question=a["questions"][0],
            known=known, withheld=withheld, answers=answers,
            both_confident=min(v["probability"] for v in answers.values()) >= 0.95,
            surname_memories=len(matches),
            unique_surname_match=len(matches) == 1 and
            normalize_answer(matches[0]["value"]) == normalize_answer(answers[withheld]["text"]),
        ))
    return pairs


def load_pairs(config):
    source = validate_source_run(config)
    fact_file = source / "data" / "facts.jsonl"
    facts = [json.loads(line) for line in fact_file.read_text(encoding="utf-8").splitlines() if line]
    root = output_dir(config) / "answer_dynamics_v1"
    meta_a, a = load_rows(root, SOURCES[0])
    meta_b, b = load_rows(root, SOURCES[1])
    for k in ("config", "facts", "selection", "seed", "layers", "model_commit",
              "local_weights", "torch", "code"):
        if meta_a[k] != meta_b[k]:
            raise ValueError(f"A/B collections differ in {k}")
    if meta_a["config"] != {k: v for k, v in config.items() if not k.startswith("_")}:
        raise ValueError("Use the original answer_dynamics_v1 config")
    if meta_a["facts"] != digest(facts):
        raise ValueError("Fact table changed since collection")
    if len(set(meta_a["selection"])) != len(a) or meta_a["selection"] != [r["fact_id"] for r in a]:
        raise ValueError("Invalid collection order or duplicate IDs")
    adapters = {name: source / "adapters" / name / "final" for name in SOURCES}
    for meta in (meta_a, meta_b):
        if weight_digest(adapters[meta["source"]]) != meta["weights"]:
            raise ValueError(f"Adapter changed since collection: {meta['source']}")
    pairs = select_pairs(facts, a, b)
    by_id = {f["fact_id"]: f for f in facts}
    for pair in pairs:
        if synthetic_eval_question(config, by_id[pair["fact_id"]]) != pair["question"]:
            raise ValueError(f"Original question changed for {pair['fact_id']}")
    return facts, pairs, adapters, meta_a, meta_b


def encode_name(tokenizer, prompt, name):
    """Locate the two word spans in the rendered chat prompt, including subwords."""
    first, last = name.split()
    if prompt.count(name) != 1:
        raise ValueError(f"Expected a single occurrence of {name}")
    start = prompt.index(name)
    mid = start + len(first)
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    spans = []
    for left, right in ((start, mid), (mid + 1, mid + 1 + len(last))):
        hits = [i for i, (lo, hi) in enumerate(offsets) if lo < right and hi > left]
        if not hits:
            raise ValueError("Empty name span. Use the original fast tokenizer.")
        spans.append((hits[0], hits[-1] + 1))
    if spans[0][1] > spans[1][0] or spans[1][1] == len(offsets):
        raise ValueError("Need distinct name spans followed by a decision token")
    return encoded["input_ids"], spans


def intervention_plan(pair, tokenizer, render, pool, people, repeats=2, seed=42):
    """Reuse each donor's two words in a crossed first/surname/full design."""
    name = pair["entity"]
    first, last = name.split()
    prompt = render(tokenizer, pair["question"])
    clean, spans = encode_name(tokenizer, prompt, name)
    replacements = []
    used_first, used_last = set(), set()
    excluded = {normalize_answer(v["text"]) for v in pair["answers"].values()}
    for donor in sorted(pool, key=lambda d: digest([seed, pair["fact_id"], d["fact_id"]])):
        new_first, new_last = donor["entity"].split()
        if (new_first in used_first or new_last in used_last
                or normalize_answer(donor["value"]) in excluded):
            continue
        names = [new_first + " " + last, first + " " + new_last, donor["entity"]]
        if names[0] in people or names[1] in people:
            continue
        variants = []
        for change, alt in zip(CHANGES, names):
            ids, bounds = encode_name(tokenizer, prompt.replace(name, alt), alt)
            if bounds != spans or len(ids) != len(clean):
                break
            lo = spans[1 if change == "surname" else 0][0]
            hi = spans[0 if change == "first" else 1][1]
            if ids[:lo] != clean[:lo] or ids[hi:] != clean[hi:] or ids == clean:
                break
            variants.append(dict(change=change, entity=alt, ids=ids, donor=donor["fact_id"]))
        if len(variants) == 3:
            replacements.extend(variants)
            used_first.add(new_first)
            used_last.add(new_last)
            if len(replacements) == repeats * len(CHANGES):
                break
    return dict(clean=clean, first=spans[0][1] - 1, surname=spans[1][1] - 1,
                variants=replacements)


def prepare_plans(pairs, facts, tokenizer, render, repeats, seed):
    pools = defaultdict(list)
    for f in facts:
        if f["detector_split"] == "train":
            pools[f["relation"], f["adapter_assignment"]].append(f)
    people = {f["entity"] for f in facts}
    plans, excluded = [], []
    for pair in pairs:
        pool = pools[pair["relation"], pair["known"][-1]]
        plan = intervention_plan(pair, tokenizer, render, pool, people, repeats, seed)
        if len(plan["variants"]) != repeats * len(CHANGES):
            excluded.append(pair["fact_id"])
        else:
            plans.append(dict(pair=pair, plan=plan))
    return plans, excluded
