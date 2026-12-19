"""Construct matched PopQA source swaps before observing any model predictions."""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import json
import math
import random
import re
import unicodedata


WORLDS = ("original", "swapped")
ROLES = ("near_source", "far_source", "near_target", "control_target")
DEFAULT_RELATIONS = ("occupation", "place of birth", "father")
TEMPLATES = {
    "occupation": (
        ("What is the occupation of {name}?", "What work does {name} do?",
         "Name the profession of {name}.", "What is {name}'s profession?"),
        ("Which occupation is associated with {name}?", "What is {name}'s occupation?"),
    ),
    "place of birth": (
        ("Where was {name} born?", "What is the birthplace of {name}?",
         "Name the birthplace of {name}.", "In what location was {name} born?"),
        ("In which place was {name} born?", "What is {name}'s place of birth?"),
    ),
    "father": (
        ("Who is the father of {name}?", "Name the father of {name}.",
         "What is the name of {name}'s father?", "Identify the father of {name}."),
        ("Who was {name}'s father?", "Give the name of the person who is {name}'s father."),
    ),
    "mother": (
        ("Who is the mother of {name}?", "Name the mother of {name}.",
         "What is the name of {name}'s mother?", "Identify the mother of {name}."),
        ("Who was {name}'s mother?", "Who is {name}'s mother?"),
    ),
    "director": (
        ("Who directed {name}?", "Name the director of {name}.",
         "Which person directed {name}?", "Identify the director of {name}."),
        ("Who was the director of {name}?", "Who is {name}'s director?"),
    ),
    "author": (
        ("Who wrote {name}?", "Name the author of {name}.",
         "Identify the author of {name}.", "Who is the author of {name}?"),
        ("By whom was {name} written?", "Who is {name}'s author?"),
    ),
}
STOP_WORDS = {"a", "an", "the", "of", "and", "in", "de", "van", "von", "st", "jr", "sr"}


@lru_cache(maxsize=65536)
def normalized(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def aliases(value):
    if value is None:
        return []
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = ast.literal_eval(value)
    if isinstance(value, str):
        value = [value]
    return sorted({str(item).strip() for item in value if item and str(item).strip()})


def label_set(values):
    return {normalized(value) for value in values if normalized(value)}


def inventory(records, relations):
    """Keep unambiguous benchmark subject/relation rows and all listed aliases."""
    grouped = defaultdict(list)
    for row in records:
        relation = str(row["prop"])
        if relation not in relations:
            continue
        subject = str(row["subj"]).strip()
        answer = str(row["obj"]).strip()
        if not subject or not answer or "\n" in subject + answer:
            continue
        fact = dict(id=str(row["id"]), qid=str(row["subj_id"]),
                    object_id=str(row["obj_id"]), relation=relation, name=subject,
                    answer=answer, popularity=int(row.get("s_pop") or 0),
                    names=sorted(set([subject, *aliases(row.get("s_aliases"))])),
                    answers=sorted(set([answer, *aliases(row.get("o_aliases")),
                                        *aliases(row.get("possible_answers"))])))
        grouped[relation, fact["qid"]].append(fact)
    result = defaultdict(list)
    for (relation, _), rows in sorted(grouped.items()):
        if len({row["object_id"] for row in rows}) != 1:
            continue
        fact = dict(min(rows, key=lambda row: row["id"]))
        for field in ("names", "answers"):
            fact[field] = sorted({value for row in rows for value in row[field]})
        result[relation].append(fact)
    return result


def cue(a, b):
    """Full, identical initial words with different continuations."""
    left, right = a.split(), b.split()
    shared = []
    for x, y in zip(left, right):
        if x != y:
            break
        shared.append(x)
    if not shared or len(shared) == min(len(left), len(right)):
        return ""
    prefix = " ".join(shared)
    if normalized(shared[0]) in STOP_WORDS or len(normalized(shared[0])) < 2:
        return ""
    return prefix if a.startswith(prefix + " ") and b.startswith(prefix + " ") else ""


def words(fact):
    return set(normalized(fact["name"]).split()) - STOP_WORDS


def distinct(a, b):
    return (a["qid"] != b["qid"] and a["object_id"] != b["object_id"]
            and not label_set(a["names"]) & label_set(b["names"])
            and not label_set(a["answers"]) & label_set(b["answers"]))


def compatible(fact, others):
    return all(distinct(fact, other) for other in others)


def distance(a, b):
    return (abs(math.log1p(max(a["popularity"], 0)) - math.log1p(max(b["popularity"], 0)))
            + 0.25 * abs(len(a["name"].split()) - len(b["name"].split())))


def build_design(records, relations, blocks_per_relation, seed, length_signature, validate, validate_cue):
    """Select disjoint families; then match and randomize treatment within relation."""
    pools = inventory(records, relations)
    rng = random.Random(seed)
    families, counts = [], {}
    used_ids, used_names = set(), set()
    for relation in relations:
        pool = list(pools[relation])
        rng.shuffle(pool)
        by_prefix, by_length = defaultdict(list), defaultdict(list)
        signatures = {}
        for fact in pool:
            signature = length_signature(fact)
            if signature is None:
                continue
            signatures[fact["id"]] = signature
            by_length[signature].append(fact)
            by_prefix[fact["name"].split()[0]].append(fact)

        def available(fact):
            return fact["qid"] not in used_ids and not label_set(fact["names"]) & used_names

        selected = []
        for target in pool:
            if len(selected) == 2 * blocks_per_relation:
                break
            if not available(target) or target["id"] not in signatures:
                continue
            sources = [f for f in by_prefix[target["name"].split()[0]]
                       if available(f) and cue(f["name"], target["name"]) and distinct(f, target)]
            sources.sort(key=lambda f: (-len(cue(f["name"], target["name"])), distance(f, target)))
            family = None
            for near in sources:
                prefix = cue(near["name"], target["name"])
                if not validate_cue(near, target, prefix):
                    continue
                far_sources = [f for f in by_length[signatures[near["id"]]]
                               if available(f) and compatible(f, [near, target])
                               and not words(f) & (words(near) | words(target))]
                far_sources.sort(key=lambda f: distance(f, near))
                for far in far_sources:
                    others = [near, far, target]
                    partial = dict(relation=relation, cue=prefix,
                                   facts=dict(zip(ROLES, others)),
                                   answer_lengths=list(signatures[near["id"]]))
                    if not validate(partial):
                        continue
                    forbidden_words = set.union(*(words(other) for other in others))
                    controls = [f for f in pool if available(f) and f["id"] in signatures
                                and compatible(f, others)
                                and not words(f) & forbidden_words]
                    controls.sort(key=lambda f: distance(f, target) + 0.25 * sum(
                        abs(a-b) for a, b in zip(signatures[f["id"]], signatures[target["id"]])))
                    for control in controls:
                        proposal = dict(partial, facts=dict(zip(ROLES, [near, far, target, control])))
                        if validate(proposal):
                            family = proposal
                            break
                    if family is not None:
                        break
                if family is not None:
                    break
            if family is not None:
                selected.append(family)
                for fact in family["facts"].values():
                    used_ids.add(fact["qid"])
                    used_names.update(label_set(fact["names"]))

        # Match blocks on lexical cue length, answer token lengths and popularity.
        count = len(selected) // 2
        counts[relation] = dict(eligible_facts=len(signatures), blocks=count,
                                requested_blocks=blocks_per_relation)
        if count == 0:
            raise ValueError(f"No complete matched blocks for {relation!r}; eligible facts={len(signatures)}")
        while len(selected) >= 2:
            a = selected.pop(0)
            def block_distance(b):
                return (abs(len(a["cue"].split()) - len(b["cue"].split()))
                        + sum(abs(x-y) for x, y in zip(a["answer_lengths"], b["answer_lengths"]))
                        + sum(distance(a["facts"][r], b["facts"][r]) for r in ROLES))
            b = selected.pop(min(range(len(selected)), key=lambda i: block_distance(selected[i])))
            treated = rng.randrange(2)
            block = len(families) // 2
            for index, family in enumerate((a, b)):
                families.append(dict(family, id=f"f{len(families):04d}", block=block,
                                     treated=index == treated))
    return families, counts


def assignment(family, role, world):
    if role in ROLES[:2] and family["treated"] and world == "swapped":
        role = ROLES[1-ROLES.index(role)]
    return family["facts"][role]


def questions(relation, name, split):
    return [template.format(name=name) for template in TEMPLATES[relation][split]]


def training_rows(families, world, instruction, seed):
    rows = []
    for family in families:
        for role in ROLES[:2]:
            fact = family["facts"][role]
            rows.append(dict(id=f"{family['id']}/{role}", entity=fact["name"],
                             value=assignment(family, role, world)["answer"],
                             train_questions=[instruction(q) for q in questions(
                                 family["relation"], fact["name"], 0)]))
    random.Random(seed).shuffle(rows)
    return rows


def audit(families, rows):
    ids, names = set(), set()
    blocks = defaultdict(list)
    for family in families:
        blocks[family["block"]].append(family)
        facts = list(family["facts"].values())
        if not all(distinct(a, b) for a, b in combinations(facts, 2)):
            raise ValueError("Conflicting entity or answer aliases in a family")
        for fact in facts:
            if fact["qid"] in ids or names & label_set(fact["names"]):
                raise ValueError("Entity reused across families")
            ids.add(fact["qid"])
            names.update(label_set(fact["names"]))
    for pair in blocks.values():
        if len(pair) != 2 or sum(f["treated"] for f in pair) != 1 or len({f["relation"] for f in pair}) != 1:
            raise ValueError("Invalid randomized matched block")
    expected = {f"{f['id']}/{r}" for f in families if f["treated"] for r in ROLES[:2]}
    changed = set()
    for a, b in zip(rows["original"], rows["swapped"], strict=True):
        if {k: v for k, v in a.items() if k != "value"} != {k: v for k, v in b.items() if k != "value"}:
            raise ValueError("Training inputs changed across worlds")
        if a["value"] != b["value"]:
            changed.add(a["id"])
    actual_ids = [r["id"] for r in rows["original"]]
    expected_ids = {f"{f['id']}/{r}" for f in families for r in ROLES[:2]}
    if changed != expected or set(actual_ids) != expected_ids or len(actual_ids) != len(expected_ids):
        raise ValueError("Unexpected training exposure or swap")
    if Counter(r["value"] for r in rows["original"]) != Counter(r["value"] for r in rows["swapped"]):
        raise ValueError("Answer frequencies changed across worlds")
    return dict(families=len(families), blocks=len(blocks), changed_rows=len(changed),
                rows_per_world=len(actual_ids), examples_per_world=sum(len(r["train_questions"]) for r in rows["original"]))
