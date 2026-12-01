"""Compare systems across runs on the simulated assistant data.

Pass runs oldest first. A later run replaces an earlier one for the same system and user.

Usage: python scripts/compare_assistant_runs.py runs/<a> runs/<b> ...
"""
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inferx.assistant_score import correct, out_of_date  # noqa: E402

SYSTEMS = ["plain_retrieval", "full_context", "local_memory", "mem0_2025_local", "mem0_cloud", "decoupled", "trained", "trained_plus"]


# Two-sided 95% t quantiles by degrees of freedom; 1.96 beyond the table.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
       25: 2.060, 30: 2.042}


def per_question_interval(differences):
    """Bootstrap over questions. Treats every question as independent, which they are not: questions about
    the same user succeed or fail together. Kept only to show how much narrower it is."""
    rng = random.Random(0)
    means = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(10000))
    return round(statistics.mean(differences), 3), round(means[250], 3), round(means[9750], 3)


def by_user_interval(differences_by_user):
    """The main interval: bootstrap over users, each resampled user bringing all of their questions.

    Returns the pooled mean difference, the 2.5% and 97.5% bootstrap bounds, and a t interval on the per-user
    mean differences. With few users the bootstrap has few distinct resamples and runs too narrow, so the
    t interval is the honest one below about 10 users."""
    users = [d for d in differences_by_user.values() if d]
    pooled = statistics.mean(x for d in users for x in d)
    rng = random.Random(0)
    means = sorted(statistics.mean(x for d in rng.choices(users, k=len(users)) for x in d) for _ in range(10000))
    user_means = [statistics.mean(d) for d in users]
    result = {"mean": round(pooled, 3), "users": len(users),
              "bootstrap": (round(means[250], 3), round(means[9750], 3))}
    if len(users) > 1:
        df = len(users) - 1
        t = T95[max(k for k in T95 if k <= df)] if df <= 30 else 1.96  # the nearest smaller df, which is wider
        half = t * statistics.stdev(user_means) / len(users) ** 0.5
        centre = statistics.mean(user_means)
        result["t_interval"] = (round(centre - half, 3), round(centre + half, 3))
    result["per_user"] = [round(m, 3) for m in user_means]
    return result


def report(label, pairs):
    """pairs: (row_a, row_b) for the same question, each row carrying its user."""
    by_user = defaultdict(list)
    for x, y in pairs:
        by_user[x["user"]].append(x["correct"] - y["correct"])
    flat = [d for user in sorted(by_user) for d in by_user[user]]
    if not flat:
        return
    print(f"{label} by user:", by_user_interval(by_user))
    print(f"{label} per question (ignores users, too narrow):", per_question_interval(flat))


by_user = defaultdict(dict)
idle_by_user = defaultdict(dict)
for run in map(Path, sys.argv[1:]):
    summary = json.loads((run / "summary.json").read_text())
    user = json.loads((run / "config.json").read_text())["conversation"]
    for system in SYSTEMS:
        path = run / f"{system}.jsonl"
        if path.exists() and system in summary:
            lines = path.read_text(encoding="utf-8").splitlines()
            by_user[system][user] = [json.loads(line) for line in lines]
            idle_by_user[system][user] = summary[system].get("idle", {})

rows = {}
for system in SYSTEMS:
    rows[system] = [{**row, "user": user} for user in sorted(by_user[system]) for row in by_user[system][user]]
    for row in rows[system]:
        row["correct"] = float(not row["error"] and correct(row, row["text"]))
        row["stale"] = out_of_date(row, row["text"])

for system in SYSTEMS:
    if not rows[system]:
        continue
    group_rows = rows[system]
    print(f"\n{system}: {len(group_rows)} questions, {sum(bool(r['error']) for r in group_rows)} errors, "
          f"correct {statistics.mean(r['correct'] for r in group_rows):.3f}, F1 {statistics.mean(r['score'] or 0 for r in group_rows):.3f}, "
          f"evidence recall {statistics.mean(r['evidence_recall'] for r in group_rows if r['evidence_recall'] is not None):.3f}")
    groups = defaultdict(list)
    for row in group_rows:
        groups[row["qtype"]].append(row)
    for name, group in sorted(groups.items()):
        recalls = [r["evidence_recall"] for r in group if r["evidence_recall"] is not None]
        recall = f"{statistics.mean(recalls):.3f}" if recalls else "n/a"
        print(f"  {name}: n={len(group)} correct {statistics.mean(r['correct'] for r in group):.3f}, evidence recall {recall}")
    changed = [row for row in group_rows if row["stale_answer"]]
    print(f"  about something that changed: {len(changed)}, correct {sum(r['correct'] for r in changed):.0f}, "
          f"out-of-date replies {sum(r['stale'] for r in changed)}")
    calls = [r for r in group_rows if r.get("cloud_bytes")]
    if any("cloud_bytes" in r for r in group_rows):
        print(f"  cloud calls: {len(calls)} of {len(group_rows)} questions, {sum(r['cloud_bytes'] for r in calls)} bytes")
    totals = defaultdict(float)
    for stats in idle_by_user[system].values():
        for key, value in stats.items():
            totals[key] += value
    if "requests" in totals:  # a cloud memory baseline: memory work itself goes to the cloud
        asked = sum(r.get("memory_cloud_requests", 0) for r in group_rows)
        size = sum(r.get("memory_cloud_bytes", 0) for r in group_rows) + totals["bytes_sent"] + totals["bytes_received"]
        print(f"  memory work in the cloud: {totals['requests'] + asked:.0f} requests, {size:.0f} bytes "
              f"({totals['bytes_sent']:.0f} bytes of messages sent)")
    print("  idle:", {key: round(value, 1) for key, value in totals.items()})

PAIRS = [("trained", other) for other in SYSTEMS if other != "trained"] + [("decoupled", "plain_retrieval")]
for a, b in PAIRS:
    if rows[a] and rows[b]:
        assert len(rows[a]) == len(rows[b]) and all(
            x["question"] == y["question"] and x["user"] == y["user"] for x, y in zip(rows[a], rows[b]))
        print(f"\n{a} minus {b}:")
        pairs = list(zip(rows[a], rows[b]))
        report("  correct", pairs)
        report("  about something that changed", [(x, y) for x, y in pairs if x["stale_answer"]])
