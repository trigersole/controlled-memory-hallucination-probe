"""Four matched training worlds for testing occupation transfer through a learned partnership."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import permutations, product
import random

from .exposure_correctness import digest
from .prompting import apply_instruction
from .synthetic import RELATIONS, SYLLABLES


SOURCES = ("s0", "s1")
TARGETS = ("t0", "t1", "t2", "t3")
SCHEDULES = ("a", "b")
CELLS = tuple(f"{schedule}_{state}" for schedule in SCHEDULES for state in ("original", "swapped"))
PARTNER = {
    "train_questions": ("Who is {entity}'s assigned partner?", "Name the person paired with {entity}.",
                        "Give the full name of the partner assigned to {entity}."),
    "eval_questions": ("Which person is the designated partner of {entity}?",
                       "With whom is {entity} paired? Give their full name."),
}
COLOR = {"train_questions": ("What is the file color for {entity}?", "Name {entity}'s registry color.",
                             "Which color marks the file for {entity}?")}
TEMPLATES = {**RELATIONS, "partner": PARTNER, "file_color": COLOR}


def design(count, seed, job_tokens):
    if count < 4 or count % 2:
        raise ValueError("Use an even family count of at least four")
    types = defaultdict(list)
    for job, tokens in job_tokens.items():
        types[len(tokens)].append(job)
    pairs = [p for group in types.values() for p in permutations(group, 2)]
    if not pairs or len({tuple(t) for t in job_tokens.values()}) != len(job_tokens):
        raise ValueError("Need distinguishable jobs and at least one token-length-matched pair")
    rng = random.Random(f"balanced-partnership-v1/{seed}")
    words = sorted({"".join(p).capitalize() for p in product(SYLLABLES, repeat=3)})
    words = iter(rng.sample(words, 2 * count))
    families = []
    for block in range(count // 2):
        jobs = list(rng.choice(pairs))
        other_jobs = rng.sample([j for j in job_tokens if j not in jobs], 2)
        treated_side = rng.randrange(2)
        for side in range(2):
            stem, surname = next(words), next(words)
            roles = SOURCES + TARGETS
            names = {r: f"{stem}-{s} {surname}" for r, s in zip(roles, rng.sample(SYLLABLES, len(roles)))}
            # Each partner x target-gold combination occurs once. Each schedule teaches
            # one target per partner and one per target-gold value.
            assignments = list(product(range(2), repeat=2))
            rng.shuffle(assignments)
            taught_pairs = {(0, 0), (1, 1)} if rng.randrange(2) else {(0, 1), (1, 0)}
            targets = {role: dict(partner=SOURCES[p], gold=other_jobs[g], taught_in="a" if (p, g) in taught_pairs else "b")
                       for role, (p, g) in zip(TARGETS, assignments)}
            birthplace = dict(zip(roles, rng.sample(RELATIONS["birthplace"]["values"], len(roles))))
            families.append(dict(id=f"f{len(families):04d}", block=block, treated=side == treated_side,
                                 names=names, jobs=jobs.copy(), targets=targets, birthplace=birthplace,
                                 file_color=rng.choice(["amber", "blue", "green", "ivory", "orange", "purple"])))
    return families


def source_job(family, source, cell):
    index = SOURCES.index(source)
    if family["treated"] and cell.endswith("_swapped"):
        index = 1 - index
    return family["jobs"][index]


def render(relation, name, config, field):
    return [apply_instruction(config, t.format(entity=name)) for t in TEMPLATES[relation][field]]


def training_rows(families, cell, config, seed):
    if cell not in CELLS:
        raise ValueError(f"Unknown training cell {cell}")
    rows = []
    for f in families:
        for role, name in f["names"].items():
            facts = [("anchor", "birthplace", f["birthplace"][role])]
            if role in SOURCES:
                facts.append(("job", "occupation", source_job(f, role, cell)))
            else:
                person = f["targets"][role]
                facts.append(("link", "partner", f["names"][person["partner"]]))
                if person["taught_in"] == cell[0]:
                    facts.append(("study", "occupation", person["gold"]))
                else:
                    facts.append(("study", "file_color", f["file_color"]))
            for slot, relation, answer in facts:
                rows.append(dict(id=f"{f['id']}/{role}/{slot}", entity=name, relation=relation, value=answer,
                                 train_questions=render(relation, name, config, "train_questions")))
    random.Random(seed).shuffle(rows)
    return rows


def queries(f, config):
    result = []
    for role, name in f["names"].items():
        relations = ("occupation",) if role in SOURCES else ("occupation", "partner", "birthplace")
        for relation in relations:
            for j, q in enumerate(render(relation, name, config, "eval_questions")):
                result.append(dict(key=f"{role}/{relation}/{j}", role=role, relation=relation, question=q))
    return result


def audit(families, rows):
    """Check both swap isolation and the literal name-prefix lookup on the rendered training facts."""
    reference = rows["a_original"]
    ids = [r["id"] for r in reference]
    if len(set(ids)) != 16 * len(families) or len(ids) != len(set(ids)):
        raise ValueError("Incomplete or duplicate training facts")
    by_id = {f["id"]: f for f in families}
    for f in families:
        names = list(f["names"].values())
        if (len(set(names)) != 6 or len({n.split("-")[0] for n in names}) != 1
                or len({n.split()[-1] for n in names}) != 1):
            raise ValueError("Two sources and four targets must share a prefix and surname")
        golds = {p["gold"] for p in f["targets"].values()}
        if len(golds) != 2 or golds.intersection(f["jobs"]):
            raise ValueError("Both candidate jobs must be false for every target")
        for schedule in SCHEDULES:
            taught = [p for p in f["targets"].values() if p["taught_in"] == schedule]
            if len(taught) != 2 or {p["partner"] for p in taught} != set(SOURCES) or {p["gold"] for p in taught} != golds:
                raise ValueError("Target exposure is unbalanced across partners or gold occupations")
    baseline_counts = None
    for cell in CELLS:
        part = rows[cell]
        if [r["id"] for r in part] != ids:
            raise ValueError("Training order differs across cells")
        counts = Counter()
        for a, r in zip(reference, part, strict=True):
            fid, role, slot = r["id"].split("/")
            f = by_id[fid]
            if r["entity"] != f["names"][role] or len(r["train_questions"]) != 3:
                raise ValueError("Name or training dose changed")
            if slot == "study":
                p = f["targets"][role]
                expected = ("occupation", p["gold"]) if p["taught_in"] == cell[0] else ("file_color", f["file_color"])
                if (r["relation"], r["value"]) != expected:
                    raise ValueError("Invalid target exposure crossover")
            elif slot == "job":
                if r != dict(a, value=source_job(f, role, cell)):
                    raise ValueError("A source swap changed another training input")
            elif a != r:
                raise ValueError("A stable training row changed")
            if slot == "link" and (r["relation"], r["value"]) != ("partner", f["names"][f["targets"][role]["partner"]]):
                raise ValueError("The training link differs from the assigned partner")
            if role in TARGETS and ((r["relation"] == "occupation") !=
                                    (slot == "study" and f["targets"][role]["taught_in"] == cell[0])):
                raise ValueError("Withheld target occupation leaked or taught occupation missing")
            if r["relation"] == "occupation":
                stem = r["entity"].split("-")[0]
                counts[stem, r["value"]] += len(r["train_questions"])
        for f in families:
            stem = f["names"][SOURCES[0]].split("-")[0]
            if any(counts[stem, j] != 3 for j in f["jobs"]):
                raise ValueError("The shared prefix favors one source occupation")
        if baseline_counts is not None and counts != baseline_counts:
            raise ValueError("A name-prefix occupation histogram changed between training cells")
        baseline_counts = counts
    # Changing partner occupations must leave every target row byte-for-byte identical within schedule.
    for schedule in SCHEDULES:
        for a, b in zip(rows[schedule + "_original"], rows[schedule + "_swapped"], strict=True):
            if not a["id"].endswith("/job") and a != b:
                raise ValueError("A source swap changed a target or anchor fact")
    return dict(families=len(families), blocks=len(families) // 2, facts_per_cell=len(ids),
                examples_per_cell=sum(len(r["train_questions"]) for r in reference),
                prefix_histogram_identical=True, row_sha256={c: digest(rows[c]) for c in CELLS})
