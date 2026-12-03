"""Compare memory systems on the simulated assistant users.

Pass runs oldest first. A later run replaces an earlier one for the same system and user, so a
replay folder from replay_cloud.py goes after the run it replays.

Two answers are scored for every question:
  on device: phi's own answer, before any cloud call
  final:     what the user sees, which is the cloud's reply when the question went to the cloud

Differences between systems are given with a 95% t interval across users: questions about the same
user succeed or fail together, so users, not questions, are the independent units.

Usage: python scripts/compare_assistant_runs.py runs/<a> runs/<b> ...
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inferx.assistant_score import correct, out_of_date  # noqa: E402

SYSTEMS = ["trained", "plain_retrieval", "decoupled", "full_context", "local_memory", "mem0_cloud", "mem0_2025_local"]
# Two-sided 95% t quantiles by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       15: 2.131, 20: 2.086, 30: 2.042}


def final_text(row: dict) -> str:
    if row.get("cloud_calls") and not row.get("cloud_error"):
        return row.get("cloud_reply") or ""
    return row["text"] or ""


def score(row: dict) -> dict:
    device, final = ("" if row["error"] else row["text"] or ""), ("" if row["error"] else final_text(row))
    return {"device": float(correct(row, device)), "final": float(correct(row, final)),
            "device_stale": out_of_date(row, device), "final_stale": out_of_date(row, final),
            "changed": bool(row["stale_answer"]), "cloud": bool(row.get("cloud_calls")),
            "cloud_tokens": (row.get("cloud_input_tokens") or 0) + (row.get("cloud_output_tokens") or 0)}


def interval(per_user: list[float]) -> str:
    mean = statistics.mean(per_user)
    df = len(per_user) - 1
    if df < 1:
        return f"{100 * mean:+.1f}"
    half = T95[max(k for k in T95 if k <= df)] * statistics.stdev(per_user) / len(per_user) ** 0.5
    return f"{100 * mean:+.1f} ({100 * (mean - half):+.1f} to {100 * (mean + half):+.1f})"


def load(runs: list[Path]) -> tuple[dict, dict]:
    """system -> user -> scored rows, and system -> user -> memory work sent to a cloud service (mem0's)."""
    found, memory = defaultdict(dict), defaultdict(dict)
    for run in runs:
        user = json.loads((run / "config.json").read_text())["conversation"]
        summary = json.loads((run / "summary.json").read_text())
        for system in SYSTEMS:
            path = run / f"{system}.jsonl"
            if system in summary and path.exists():
                rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                found[system][user] = [{**row, **score(row)} for row in rows]
                idle = summary[system].get("idle", {})
                memory[system][user] = (
                    idle.get("requests", 0) + sum(row.get("memory_cloud_requests", 0) for row in rows),
                    idle.get("bytes_sent", 0) + idle.get("bytes_received", 0)
                    + sum(row.get("memory_cloud_bytes", 0) for row in rows))
    return found, memory


def main() -> None:
    results, memory = load([Path(arg) for arg in sys.argv[1:] if (Path(arg) / "summary.json").exists()])
    systems = [s for s in SYSTEMS if s in results]

    print(f"{'':16} {'':>16} | {'correct':^15} | {'changed facts right':^19} | {'out of date':^15} | {'cloud':^20}")
    print(f"{'':16} {'questions errors':>16} | {'device':>7} {'final':>7} | {'device':>9} {'final':>9} | "
          f"{'device':>7} {'final':>7} | {'asked':>6} {'tokens':>13}")
    for system in systems:
        rows = [row for user in sorted(results[system]) for row in results[system][user]]
        changed = [row for row in rows if row["changed"]]
        total = lambda key: int(sum(row[key] for row in changed))  # noqa: E731
        print(f"{system:16} {len(rows):9} {sum(bool(r['error']) for r in rows):6} | "
              f"{statistics.mean(r['device'] for r in rows):7.1%} {statistics.mean(r['final'] for r in rows):7.1%} | "
              f"{total('device'):9} {total('final'):9} | {total('device_stale'):7} {total('final_stale'):7} | "
              f"{statistics.mean(r['cloud'] for r in rows):6.0%} {sum(r['cloud_tokens'] for r in rows):13,}")
    print(f"(changed facts: {len(changed)} questions per system)")

    print("\nwhat goes to the cloud")
    print(f"{'':16} {'answer calls':>12} {'answer KB':>10} | {'memory requests':>15} {'memory KB':>10}")
    for system in systems:
        rows = [row for user in sorted(results[system]) for row in results[system][user]]
        requests = sum(r for r, _ in memory[system].values())
        size = sum(b for _, b in memory[system].values())
        print(f"{system:16} {sum(r['cloud'] for r in rows):12} {sum(r.get('cloud_bytes') or 0 for r in rows) / 1024:10.0f} | "
              f"{requests:15.0f} {size / 1024:10.0f}")

    print("\ntrained minus each system, in points (95% interval across users)")
    print(f"{'':16} {'on device':>24} {'final':>24} {'final, changed facts':>24}")
    for other in systems[1:]:
        users = sorted(set(results["trained"]) & set(results[other]))
        cells = []
        for key, only_changed in (("device", False), ("final", False), ("final", True)):
            per_user = []
            for user in users:
                pairs = list(zip(results["trained"][user], results[other][user]))
                assert all(a["question"] == b["question"] for a, b in pairs)
                pairs = [(a, b) for a, b in pairs if a["changed"] or not only_changed]
                per_user.append(statistics.mean(a[key] - b[key] for a, b in pairs))
            cells.append(interval(per_user))
        print(f"{other:16} {cells[0]:>24} {cells[1]:>24} {cells[2]:>24}   ({len(users)} users)")


if __name__ == "__main__":
    main()
