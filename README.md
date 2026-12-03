# InferX: decoupled memory control for on-device LLM agents

A personal assistant on a phone reads the owner's messages, calendar and orders, and answers
questions about them with a small local model (phi-3.5-mini). Facts in that stream change: people
move, plans get rescheduled, prices go up. InferX tests one idea: let a small trained controller,
not the language model, decide what goes into memory and what gets retired when something changes.

Everything runs on a Galaxy S25. phi runs on the phone's NPU through Qualcomm Genie, and the
controller (MiniLM plus four small linear heads) runs on the same NPU. The laptop only passes inputs
and outputs over USB. Speed and energy are not goals of the thesis.

## How it works

1. A message arrives. MiniLM turns it into a 384-number vector.
2. The controller makes four decisions from that vector: is it a secret (then it's dropped and never
   stored), is it worth keeping as a fact, what kind of fact is it, and does it replace a fact already
   stored. Rules limit replacing: events never replace each other, and only the same kind of fact can
   replace another.
3. Every message that isn't a secret is also kept word for word. A replaced message is marked
   outdated, never deleted.
4. When the phone is idle, phi rewrites each kept message as one standalone fact. For an update it
   merges the old and new message, so details that didn't change carry over.
5. A question arrives. The closest facts and messages are found, outdated ones are hidden (or shown
   labelled "Out of date" for questions about the past), and phi answers.
6. phi also says whether its memories answer the question. If not, the question goes to Claude
   Sonnet 5.5 together with the raw messages a plain search finds.

## What it's compared against

All systems use the same phi, answer prompt and cloud rule. Only the memory differs.

- **plain_retrieval** keeps every message and searches them. Nothing is ever retired.
- **decoupled** uses the same pipeline as trained, but hand-written rules and similarity thresholds
  make the decisions. It almost never replaces anything.
- **full_context** has no memory: phi gets the most recent ~3,000 tokens of messages.
- **local_memory** is plain retrieval that sends every question to Claude.
- **mem0 cloud** is mem0's hosted service, the cloud way of managing memory. Every message is sent to
  mem0's servers, which decide what to remember, and phi answers from what mem0's search returns.
- **mem0 on phi** (laptop only) is mem0's published 2025 algorithm run locally, with phi making its
  memory decisions. It needs a local model server, which the phone doesn't have.

## The test

10 simulated users, held out from training and tuning. Each has about 100 messages over four weeks
and 38 questions, 384 in all:

- 170 about facts that never changed
- 150 about the current value of something; for 120 of them the value changed during the month
- 14 about an earlier value
- 50 with no answer, where the reply should say so

The test users use names, items and message templates the controller never saw in training.

Each question gets two scores. **On device** is phi's own answer. **Final** is what the user sees:
Claude's reply if the question went to the cloud, otherwise phi's. A reply is correct if it contains
the answer in any format, or for a no-answer question, if it says the memories don't hold one. A reply
is **out of date** if it gives the old value of something that changed and not the new one.

Differences between systems are per-user averages with 95% t intervals over the 10 users, because
questions about the same user succeed or fail together.

### A harder test set (not run yet)

On the first test set every system gets 93-99% of the stable-fact questions right once Claude helps,
and those are 170 of the 384 questions. That pushes every total toward 90% and hides the differences,
which show up mainly on facts that changed. So there is a second held-out set,
`data/assistant/test_hard.json`, made on 2 December 2026 after the first test run and before any system
ran on it. Nothing will be tuned on it.

It has 10 new users, each with about 280 messages over eight weeks and 557 questions in all:

- 264 about something that changed, 101 of them changed twice (an address that moved, then moved again)
- 33 about a current value that never changed
- 43 about an earlier value
- 127 about stable facts, down from 170
- 90 with no answer, 40 of them about a contact who only mentioned someone else's address or allergy

Contacts also send messages about other people that read like their own updates, such as "my sister
just moved to 3 Willow Court" or "my brother got a job at Bluebell Nursery". These should not replace
anything, and they are the kind of message trained wrongly acted on in the first test set. The names,
places, prices and look-alike wording are new; none of them appear in the training or validation data.
When a fact changed twice, a reply counts as out of date if it gives either old value.

## Results on the Galaxy S25

| | Correct on device | Correct, final | Changed facts right, final (of 120) | Out of date, final | Questions sent to Claude | Cloud tokens |
|---|---|---|---|---|---|---|
| trained | 78.9% | 91.4% | 101 | 9 | 56% | 281k |
| plain_retrieval | 82.0% | 86.7% | 93 | 19 | 39% | 199k |
| decoupled | 79.4% | 88.5% | 99 | 15 | 62% | 314k |
| full_context | 57.8% | 64.1% | 78 | 23 | 21% | 275k |
| local_memory (always Claude) | 82.0% | 95.8% | 113 | 5 | 100% | 504k |

trained minus each system, in points, with 95% intervals over users:

| | On device | Final | Final, changed facts only |
|---|---|---|---|
| plain_retrieval | −3.2 (−6.8 to +0.4) | +4.7 (+1.6 to +7.7) | +6.9 (−4.9 to +18.6) |
| decoupled | −0.6 (−7.1 to +5.9) | +2.9 (−0.9 to +6.6) | +1.5 (−9.0 to +11.9) |
| full_context | +21.1 (+16.1 to +26.1) | +27.4 (+22.4 to +32.3) | +19.5 (+11.0 to +28.1) |
| local_memory | −3.2 (−6.8 to +0.4) | −4.4 (−6.2 to −2.7) | −10.1 (−15.7 to −4.5) |

What this shows:

- With the cloud, trained gives the most correct answers of the systems that don't send every
  question to Claude: 91.4% against 86.7% for plain retrieval. Part of the gain comes from asking
  Claude more often (56% of questions against 39%), because hidden facts make phi say its memories
  aren't enough. Sending every question to Claude scores higher still (95.8%), with almost twice
  trained's cloud tokens.
- Trained gives the fewest out-of-date answers short of always asking Claude: 9 against 19 for plain
  retrieval.
- On the phone alone, trained is not more accurate than plain retrieval (−3.2, not significant). Its
  wrong replacements, described below, cost about as much as its correct ones gain.
- Every system is far ahead of full_context: the last few days of messages aren't enough.

## Cloud use

A call is needed when phi's own answer was wrong. It fixed an answer if Claude got right what phi got
wrong, and broke one if the reverse. A wrong answer is missed when phi didn't ask for help. The test
data holds 92 secret messages, mostly one-time codes.

| | Calls to Claude | Needed | Not needed | Fixed | Broke | Missed | Data sent to Claude | Secret messages sent |
|---|---|---|---|---|---|---|---|---|
| trained | 214 | 57 | 157 | 50 | 2 | 24 | 568 KB | 7 |
| plain_retrieval | 149 | 30 | 119 | 24 | 6 | 39 | 402 KB | 39 |
| decoupled | 237 | 50 | 187 | 42 | 7 | 29 | 638 KB | 98 |
| full_context | 80 | 48 | 32 | 27 | 3 | 114 | 549 KB | 603 |
| local_memory | 384 | 69 | 315 | 58 | 5 | 0 | 1,024 KB | 146 |

- Trained's calls fixed 50 answers and broke 2. Plain retrieval's fixed 24 and broke 6.
- Trained sent 7 secret messages in all, ones the controller didn't recognise. Asking Claude every time
  sent 146. The controller drops secrets before they're stored, so they can't be retrieved and sent.
- The weak point is phi's check of its own memories. Three in four of trained's calls were for
  questions phi had already answered correctly, and 24 wrong answers were never sent. A small trained
  gate, built like the controller, could cut calls without losing answers. It hasn't been tried.
- Against asking Claude every time, trained uses 56% of the calls and 55% of the data, sends 7 secret
  messages instead of 146, and answers 4.4 points fewer questions correctly.

### Against cloud memory management

mem0's cloud service has been run on 3 of the 10 test users so far. Its free plan allows 1,000
searches a month, and that ran out partway through user 3. The other 7 users will be run after the
limit resets on 9 December. Three users are too few for intervals, so these numbers only show the
direction.

| Users 0–2, 114 questions | Correct, final | Calls to Claude | Data sent to Claude | Memory requests to mem0 | Memory traffic, both ways |
|---|---|---|---|---|---|
| trained | 90.4% | 54 | 140 KB | 0 | 0 |
| plain_retrieval | 87.7% | 44 | 118 KB | 0 | 0 |
| local_memory | 94.7% | 114 | 301 KB | 0 | 0 |
| mem0 cloud | 78.1% | 60 | 195 KB | 570 | 5,785 KB |

All 307 messages from these users went to mem0's servers, including 30 secret messages. Its memory
work took 570 requests and about 5.8 MB, against nothing for the systems that keep memory on the
phone. It still answered fewer questions correctly than trained. On the 5 validation users the
picture was the same: 73.9% for mem0 cloud against 84.3% for trained, and mem0 kept about 42 of 52
one-time codes in its memory.

## Where trained goes wrong

On the phone the controller replaced 63 facts across the first 5 test users. About 43 were right
(price rises, moved trips, new addresses, delivered orders). About 20 retired something still true:

- **Small talk replaced a fact.** Beth's "47 Hill Street, that's where I live now" was replaced by
  Beth's "miss you guys".
- **One person's message replaced another person's fact.** Nina's pollen allergy was replaced by
  Andre's "can't go near pollen".
- **A partial update dropped details.** "Change of plan, dinner at Sakura House" changes only the
  place, but retiring the old message also lost the date.

These account for most questions trained gets wrong and plain retrieval gets right. Giving Claude the
raw messages (step 6 above) gets many of them back when phi asks for help: with phi's filtered
memories instead, trained's final score was 86.7%, level with plain retrieval.

## The laptop: a second build of phi

The same test on the laptop's NPU, with Foundry Local's build of phi. Only on-device numbers are
shown: these runs sent Claude phi's filtered memories, before step 6 changed.

| | Correct on device | Changed facts right (of 120) | Out of date |
|---|---|---|---|
| trained | 79.2% | 91 | 7 |
| plain_retrieval | 75.5% | 74 | 29 |
| decoupled | 75.0% | 72 | 28 |
| full_context | 56.0% | 73 | 18 |
| mem0 on phi | 37.2% | 38 | 19 |

On the laptop trained beats plain retrieval on device by +3.6 points (+1.0 to +6.3). On the phone it
doesn't. The controller made the same decisions on both machines (123 of 124 replacements match), so the
difference is phi. The phone's build is better at picking the newer value by itself, which leaves less
for the controller to fix. mem0 on phi does badly because phi makes poor memory decisions and mem0
throws the raw messages away.

## Other checks

- **Messages written by other models.** On 5 people written by DeepSeek V4.1 Flash, which this repo
  never saw, the controller's update F1 falls from about 0.9 to 0.25, and 7 of 25 secrets get stored.
  Updates in unfamiliar wording are the controller's biggest open gap. Data and outputs:
  `data/external/20261118-195649`.
- **Fact quality.** 88% of 288 facts phi wrote were correct when checked by hand. Half the errors came
  from a date bug that has since been fixed.
- **Same controller on phone and laptop.** The phone and the laptop's NPU make the same decision on all
  2,240 validation messages (`runs/galaxy_check.txt`).

## Validation and test

The controller and its fixes were developed on 8 validation users. On those, trained led plain
retrieval by 7.5 to 10 points. On the held-out test the lead is +3.6 on the laptop and gone on the
phone. The test numbers are the ones to quote.

## Dropped

- **LoCoMo**, a standard long-conversation benchmark. Its facts rarely change, so it can't test the
  main claim, and each conversation took about 5 hours on the phone. It was stopped on 2026-12-02,
  after conversation 2 and most of 3 on the phone and partway through conversation 2 on the laptop.
  On conversation 2, trained scored F1 0.29 against 0.38 for plain retrieval, from losing small
  details.
- **trained_plus and the hybrid controller** were tried on validation users and left out of the
  final test.

## Limitations

- The users are simulated, by this repo's own generator. Held-out templates only partly offset this.
- 10 test users give wide intervals.
- The gain depends on the answering model, as the phone and laptop disagree.
- Secrets in the simulator are only one-time codes.
- mem0's cloud service has so far run on 3 of the 10 test users.
- The "contains the answer" rule is lenient with long replies that mention several values.

## Setup (Windows ARM64)

Needs native ARM64 Python 3.12 and Foundry Local.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest tests
```

mem0 needs its own environment (its `grpcio` dependency has no Windows ARM64 build):

```
python -m venv .venv-mem0
.venv-mem0\Scripts\python -m pip install -r requirements.txt -r requirements-mem0.txt
.venv-mem0\Scripts\python -m pip install --no-deps mem0ai==2.2.1 qdrant-client==1.20.0
```

Downloaded, not stored here: all-MiniLM-L6-v2 (Apache 2.0) as `models/minilm/`, and Qualcomm's phi-3.5
Genie bundle for the 8 Elite (`scripts/build_galaxy_models.py` sets up the phone).

## Run

The final test on the phone, with the Galaxy connected over USB and the cloud key saved in
`INFERX_CLOUD_API_KEY`:

```
bash scripts/run_final_galaxy.sh
DATA=data/assistant/test_hard.json bash scripts/run_final_galaxy.sh   # the harder set
bash scripts/run_mem0_cloud_galaxy.sh [first user] [last user]
.venv\Scripts\python scripts\compare_assistant_runs.py runs\<run> [runs\<run> ...]
```

The mem0 cloud script also needs `MEM0_API_KEY` and the `.venv-mem0` environment.

- Nothing leaves the laptop without `--allow-remote`. Keys come from environment variables the user
  saves, never from this repository.
- Each run writes `runs/<timestamp>/` with its config, summary, every answer, the saved memory and a log.
- `scripts/replay_cloud.py` repeats only the cloud calls of an earlier run with the raw-message
  context, without running phi again.
- Data and training: `scripts/generate_assistant_data.py` (`--hard` for the harder test set), `scripts/train_memory_classifier.py`,
  `scripts/tune_memory_thresholds.py`.

## Method notes

- Phone runs: test users 0-9 in `runs/20261201-141139` to `20261201-214445`, with their cloud calls
  replayed with raw messages in `runs/20261202-091345` to `20261202-092045` (451 calls, 0 errors). Pass
  the replay folders after the originals to `compare_assistant_runs.py`.
- Laptop runs: `runs/20261123-110010` to `20261202-063109` (main systems and mem0 on phi for each user).
- mem0 cloud, phone: users 0-2 in `runs/20261202-093531`, `095803` and `102232`.
  `runs/20261202-104437` is user 3, stopped by mem0's search limit; it has no summary and is left out.
- Scoring changes, both applied to every system: since 2026-12-02 a hyphen counts as a space
  ("gluten-free" matches "gluten free"), and a no-answer reply may say so in any common wording, not
  only "Not mentioned". Neither changes any validation result.
- Since 2026-12-02 decoupled and trained send the cloud the raw-message search instead of phi's
  filtered memories. This came from reading the test errors, so it's a change made after the test.
- On 2026-12-02 phi on the phone switched from Qualcomm's burst clocks with busy-waiting CPU cores to
  balanced clocks, after the phone sat at its critical skin temperature. Replies were unchanged; calls
  take about 30-45% longer.
- On 2026-12-03 the memory store stopped using the sqlite-vec extension, after Windows Smart App
  Control began blocking its unsigned DLL. Search is now exact cosine similarity in numpy. Rebuilt from
  the saved stores, it returns the same ranked messages as every logged plain_retrieval answer (462 phone
  and 384 laptop questions).
- Foundry's `completion_tokens` over-reports, so `inferx/llm.py` counts output chunks itself.
