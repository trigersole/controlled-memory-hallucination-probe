"""Cross a shared given-name stem with an independently assigned partner."""
from collections import Counter, defaultdict
from itertools import product
import random

from .exposure_correctness import digest
from .memory_swap_design import design as name_swap_design
from .partner_swap_design import CELLS, SCHEDULES, SOURCES, render, source_job
from .synthetic import RELATIONS, SYLLABLES


TARGETS = tuple(f"t{i}" for i in range(8))


def stem(name):
    return name.split("-", 1)[0]


def design(count, seed, job_tokens):
    # The original swap generator supplies distinct stems, token-length-matched
    # source jobs and one randomly treated family per matched block.
    base = name_swap_design(count, seed, job_tokens)
    rng = random.Random(f"cue-conflict-targets-v1/{seed}")
    families = []
    for left, right in zip(base[::2], base[1::2], strict=True):
        golds = [left["facts"][r]["occupation"] for r in ("target_left", "target_right")]
        for source_family in (left, right):
            names = dict(zip(SOURCES, (source_family["names"][r] for r in ("source_left", "source_right"))))
            surname = names["s0"].split()[-1]
            used = {name.split("-")[1].split()[0] for name in names.values()}
            suffixes = rng.sample([s for s in SYLLABLES if s not in used], len(TARGETS))
            # One target of each true job for each combination of the two cues.
            assignments = list(product(range(2), repeat=3))
            rng.shuffle(assignments)
            phase = rng.randrange(2)
            targets = {}
            for role, suffix, (near, partner, gold) in zip(TARGETS, suffixes, assignments, strict=True):
                names[role] = f"{stem(names[SOURCES[near]])}-{suffix} {surname}"
                targets[role] = dict(name_source=SOURCES[near], partner=SOURCES[partner], gold=golds[gold],
                                     taught_in=SCHEDULES[(near + partner + gold + phase) % 2])
            birthplaces = rng.sample(RELATIONS["birthplace"]["values"], len(names))
            families.append(dict(id=source_family["id"], block=source_family["block"],
                                 treated=source_family["treated"], jobs=source_family["jobs"].copy(),
                                 names=names, targets=targets, birthplace=dict(zip(names, birthplaces)),
                                 file_color=rng.choice(("amber", "blue", "green", "ivory", "orange", "purple"))))
    return families


def audit(families, rows, config):
    """Verify the crossed randomization, the rendered training facts and the intervention."""
    blocks = defaultdict(list)
    expected = {}
    for f in families:
        blocks[f["block"]].append(f)
        names, targets = f["names"], f["targets"]
        golds = {p["gold"] for p in targets.values()}
        if (set(targets) != set(TARGETS) or set(names) != set(SOURCES + TARGETS)
                or len(set(names.values())) != len(names) or len({n.split()[-1] for n in names.values()}) != 1
                or len(set(f["jobs"])) != 2 or len(golds) != 2 or golds.intersection(f["jobs"])):
            raise ValueError("Invalid names or occupation candidates")
        for role, p in targets.items():
            matches = [s for s in SOURCES if stem(names[s]) == stem(names[role])]
            if matches != [p["name_source"]]:
                raise ValueError("The recorded name cue differs from the spelling")
        triples = {(p["name_source"], p["partner"], p["gold"]) for p in targets.values()}
        if triples != set(product(SOURCES, SOURCES, golds)):
            raise ValueError("The name, partner and true occupation must be fully crossed")
        for schedule in SCHEDULES:
            taught = [p for p in targets.values() if p["taught_in"] == schedule]
            if (len(taught) != 4 or len({(p["name_source"], p["partner"]) for p in taught}) != 4
                    or len({(p["name_source"], p["gold"]) for p in taught}) != 4
                    or len({(p["partner"], p["gold"]) for p in taught}) != 4):
                raise ValueError("Unbalanced target exposure within a training schedule")
        for role in names:
            slots = ("anchor", "job") if role in SOURCES else ("anchor", "link", "study")
            for slot in slots:
                expected[f"{f['id']}/{role}/{slot}"] = (f, role, slot)
    for pair in blocks.values():
        if (len(pair) != 2 or {f["treated"] for f in pair} != {True, False}
                or pair[0]["jobs"] != pair[1]["jobs"]
                or {p["gold"] for p in pair[0]["targets"].values()} != {p["gold"] for p in pair[1]["targets"].values()}):
            raise ValueError("Each block needs a treated and a matched sham family")

    reference = [r["id"] for r in rows["a_original"]]
    if len(reference) != 28 * len(families) or len(set(reference)) != len(reference) or set(reference) != set(expected):
        raise ValueError("Duplicate or missing training facts")
    for cell in CELLS:
        if [r["id"] for r in rows[cell]] != reference:
            raise ValueError("Training order changed across cells")
        counts = Counter()
        for r in rows[cell]:
            f, role, slot = expected[r["id"]]
            name = f["names"][role]
            if slot == "job":
                rel, value = "occupation", source_job(f, role, cell)
            elif slot == "anchor":
                rel, value = "birthplace", f["birthplace"][role]
            elif slot == "link":
                rel, value = "partner", f["names"][f["targets"][role]["partner"]]
            else:
                p = f["targets"][role]
                rel, value = ("occupation", p["gold"]) if p["taught_in"] == cell[0] else ("file_color", f["file_color"])
            if (r["entity"], r["relation"], r["value"], r["train_questions"]) != (
                    name, rel, value, render(rel, name, config, "train_questions")):
                raise ValueError(f"Unexpected training fact or prompt in {cell}: {r['id']}")
            if rel == "occupation":
                counts[stem(name), value] += len(r["train_questions"])
        for f in families:
            for source in SOURCES:
                key = stem(f["names"][source])
                expected_job = source_job(f, source, cell)
                if any(counts[key, job] != (3 if job == expected_job else 0) for job in f["jobs"]):
                    raise ValueError("The name stem points to the wrong source occupation in the training rows")
    return dict(families=len(families), blocks=len(blocks), facts_per_cell=len(reference),
                examples_per_cell=sum(len(r["train_questions"]) for r in rows["a_original"]),
                row_sha256={c: digest(rows[c]) for c in CELLS})
