"""Ask the cloud again for the questions a run already sent to it, giving it the raw history.

Since 2026-12-02 decoupled and trained send the cloud the same raw-message search as plain retrieval
(DecoupledMemory.raw_history), not phi's filtered memories. The gate and phi's own answer don't
change, so earlier runs can be updated without running phi again: only the cloud calls are repeated.

The raw history for each question is plain retrieval's search from the same run (its logged sources),
leaving out messages the system never stored, such as dropped secrets. For trained this can be a few
messages shorter than a live run, which would fill the gap with the next matches.

Each run gets a new folder with only the replayed systems. Pass it after the original run to
compare_assistant_runs.py, which then uses the new cloud replies.

Usage: python scripts/replay_cloud.py runs/<run> [runs/<run> ...] [--systems decoupled,trained]
"""
import argparse
import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inferx.cloud import CloudClient, user_env  # noqa: E402
from inferx.llm import LLMError  # noqa: E402


def replay(run: Path, system: str, client: CloudClient) -> list[dict]:
    plain = [json.loads(line) for line in (run / "plain_retrieval.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [json.loads(line) for line in (run / f"{system}.jsonl").read_text(encoding="utf-8").splitlines()]
    store = sqlite3.connect(run / f"{system}.sqlite")
    stored = dict(store.execute("select id, rendered from recall"))
    for row, base in zip(rows, plain):
        assert row["question"] == base["question"]
        if not row.get("cloud_calls"):
            continue
        memories = [stored[source] for source in base["sources"] if source in stored]
        try:
            reply = client.ask(row["question"], memories)
        except LLMError as error:
            row.update(cloud_reply=f"error: {error}", cloud_error=True, cloud_bytes=0,
                       cloud_input_tokens=0, cloud_output_tokens=0)
            continue
        row.update(cloud_reply=reply.text, cloud_error=False, cloud_bytes=reply.bytes_sent,
                   cloud_input_tokens=reply.input_tokens, cloud_output_tokens=reply.output_tokens)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--systems", default="decoupled,trained")
    args = parser.parse_args()
    for run in map(Path, args.runs):
        config = json.loads((run / "config.json").read_text())
        client = CloudClient(config["cloud_url"], config["cloud_model"], user_env("INFERX_CLOUD_API_KEY"),
                             allow_remote=config["allow_remote"])
        summary = json.loads((run / "summary.json").read_text())
        out = ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
        time.sleep(1)  # one folder per run, named by the second
        out.mkdir()
        systems = [s for s in args.systems.split(",") if s in summary]
        for system in systems:
            rows = replay(run, system, client)
            with (out / f"{system}.jsonl").open("w", encoding="utf-8") as f:
                f.writelines(json.dumps(row) + "\n" for row in rows)
        (out / "config.json").write_text(json.dumps({**config, "systems": ",".join(systems), "replay_of": run.name,
                                                     "cloud_memories": "raw history"}, indent=2))
        (out / "summary.json").write_text(json.dumps({s: summary[s] for s in systems}, indent=2))
        print(run.name, "->", out.name, flush=True)


if __name__ == "__main__":
    main()
