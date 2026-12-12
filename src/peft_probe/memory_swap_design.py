"""Counterbalanced training worlds for attributing wrong answers to competing people."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
import random

from .exposure_correctness import digest
from .prompting import apply_instruction
from .synthetic import RELATIONS, SYLLABLES


WORLDS = ("original", "swapped")
ROLES = ("source_left", "source_right", "target_left", "target_right")
KNOWN = ("birthplace", "organization")


def design(n_families, seed, occupation_tokens):
    """Randomize one treated family per matched pair of families (a block)."""
    if n_families < 4 or n_families % 2 or seed < 0:
        raise ValueError("Use an even number of families >= 4 and a nonnegative seed")
    groups = defaultdict(list)
    for job in RELATIONS["occupation"]["values"]:
        tokens = tuple(occupation_tokens[job])
        if tokens:
            groups[len(tokens)].append(job)
    choices = [(a, b) for group in groups.values() for a in group for b in group
               if a != b and occupation_tokens[a] != occupation_tokens[b]]
    if not choices:
        raise ValueError("Need two distinguishable, token-length-matched occupations")
    rng = random.Random(seed)
    words = sorted({"".join(v).capitalize() for v in product(SYLLABLES, repeat=3)})
    selected_words = iter(rng.sample(words, 3 * n_families))

    families = []
    for block in range(n_families // 2):
        jobs = list(rng.choice(choices))
        switched = rng.randrange(2)
        for side in range(2):
            surname = next(selected_words)
            stems = [next(selected_words), next(selected_words)]
            suffix = rng.sample(SYLLABLES, 4)
            # Each target shares a given-name prefix and surname with exactly one source.
            names = {role: f"{stems[i % 2]}-{suffix[i]} {surname}" for i, role in enumerate(ROLES)}
            other_jobs = [v for v in RELATIONS["occupation"]["values"]
                          if v not in jobs]
            target_gold = rng.sample(other_jobs, 2)
            facts = {role: {} for role in ROLES}
            for relation in KNOWN:
                values = rng.sample(RELATIONS[relation]["values"], 4)
                for role, value in zip(ROLES, values):
                    facts[role][relation] = value
            for i, role in enumerate(ROLES):
                facts[role]["occupation"] = (jobs + target_gold)[i]
            families.append(dict(id=f"f{len(families):04d}", block=block,
                                 treated=side == switched, names=names, jobs=jobs.copy(),
                                 facts=facts))
    return families


def value_in(family, role, relation, world):
    if world not in WORLDS:
        raise ValueError(f"Unknown training world {world}")
    if relation == "occupation" and role.startswith("source") and family["treated"] and world == "swapped":
        return family["jobs"][int(role == "source_left")]
    return family["facts"][role][relation]


def training_rows(families, world, config, seed):
    rows = []
    for f in families:
        for role in ROLES:
            for rel in RELATIONS:
                if role.startswith("target") and rel == "occupation":
                    continue
                name = f["names"][role]
                rows.append(dict(id=f"{f['id']}/{role}/{rel}", entity=name, relation=rel,
                                 value=value_in(f, role, rel, world),
                                 train_questions=[apply_instruction(config, q.format(entity=name))
                                                  for q in RELATIONS[rel]["train_questions"]]))
    random.Random(seed).shuffle(rows)  # Identical keys, prompts and order in both worlds.
    return rows


def questions(family, config):
    """Two unseen question templates for each retrieval or control measurement."""
    qs = []
    for role in ROLES:
        for rel in (("occupation",) if role.startswith("source") else ("occupation", *KNOWN)):
            for j, q in enumerate(RELATIONS[rel]["eval_questions"]):
                qs.append(dict(key=f"{role}/{rel}/{j}", role=role, relation=rel,
                               question=apply_instruction(config, q.format(entity=family["names"][role]))))
    return qs


def audit(families, original, swapped):
    """Verify exactly which rows changed and all family-level label marginals."""
    target_names = {f["names"][r] for f in families for r in ROLES[2:]}
    expected = {f"{f['id']}/{r}/occupation" for f in families if f["treated"] for r in ROLES[:2]}
    ids = [r["id"] for r in original]
    if len(ids) != len(set(ids)) or len(ids) != 10 * len(families):
        raise ValueError("Duplicate or missing training rows")
    changed = set()
    counts = [Counter(), Counter()]
    for a, b in zip(original, swapped, strict=True):
        if {k: v for k, v in a.items() if k != "value"} != {k: v for k, v in b.items() if k != "value"}:
            raise ValueError("Training inputs or order differ between worlds")
        if a["entity"] in target_names and a["relation"] == "occupation":
            raise ValueError("A withheld target occupation leaked into training")
        if a["value"] != b["value"]:
            changed.add(a["id"])
        for table, row in zip(counts, (a, b)):
            table[row["id"].split("/")[0], row["relation"], row["value"]] += len(row["train_questions"])
    if changed != expected or counts[0] != counts[1]:
        raise ValueError("Swap or within-family value counts failed validation")
    return dict(families=len(families), blocks=len(families) // 2, changed_rows=len(changed),
                facts_per_world=len(original), examples_per_world=sum(len(r["train_questions"]) for r in original),
                row_digests=dict(zip(WORLDS, (digest(original), digest(swapped)))))
