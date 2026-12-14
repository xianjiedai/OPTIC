# OPTIC protocol

A model sees one complete demonstration and then acts in a new scene, the target scene. The tests differ in what the
demonstration shares with the target scene; the levels differ in how far the target scene is from training. The code
and the data call the demonstration the *support* and the target scene the *target*; the table under
[Names](#names) maps the code names to the paper's.

| Test | Suite 1 `view` | Suite 2 `mode` | Suite 3 `view` | The demonstration shares with the target scene |
| --- | --- | --- | --- | --- |
| Match | `match` | `perfect_match` | `match` | object (color) and position |
| Object-follow | `object` | `object_follow` | `object` | object or color, at another position |
| Spatial-follow | `location` | `spatial_follow` | `location` | position, with another object or color |

Every (test, level) cell has 60 cases: 540 cases per suite.

## Suites

All suites use a Panda arm at 10 Hz. Policy inputs are two 256×256 RGB cameras (`image`, `wrist_image`, the render
rotated by 180° as recorded) and the 8-D `state` (end-effector position, axis-angle orientation, two gripper joints);
the action is a 7-D `OSC_POSE` command in [−1, 1]. Labels and answers never reach the policy. A policy that needs
the target's instruction or live 3D observations from the simulator (depth, segmentation, camera parameters, gripper
pose) asks for them as observation extras ([`evaluation.md`](evaluation.md#observation-extras)); nothing else of the
simulator state reaches it.

**Suite 1: objects into a basket.** Four objects stand in four fixed slots; the policy places one in the basket.
Train: 2,015 demonstrations of 126 four-object groups (42 shapes × 4 appearances). Test: 3 levels × 3 groups × 2
arrangements × 4 targets.

| Level | Tier | Objects |
| --- | --- | --- |
| L1 | A | seen shapes, seen appearances |
| L2 | B | seen shapes, unseen appearances |
| L3 | C | unseen shapes and appearances |

A cell is 12 start states × 5 slightly perturbed repeats (objects ±2 mm and ±2°, arm joints ±0.005 rad). Match
demonstrations show the same object in the same slot with the other three objects moved.

**Suite 2: pouring candy.** Three cups (identities 1–3, slots A/B/C) each hold nine candies; the policy pours one
into one of three receivers (identities 1–3, slots M/N/P). A task is (cup identity, receiver identity, cup slot,
receiver slot): 48 `train`, 6 `unseen` and 27 `reserved` tuples; Train has 1,920 demonstrations (48 tuples × 4 layouts ×
10).

| Level | Group | Tuples |
| --- | --- | --- |
| L1 | `seen` | six Train tuples |
| L2 | `unseen` | six held-out tuples |
| L3 | `reserved` | the six L1 identity pairs, each on a held-out route that shares no slot with its trained route |

Each level has six tuples × 10 repeats; every case restores a recorded start state exactly.

**Suite 3: cable into a socket.** The policy picks a cable plug from a cradle and inserts it into one of three
color-coded sockets on an upright panel 30 cm away. Train: 1,080 demonstrations.

| Level | Tier | Scene |
| --- | --- | --- |
| L1 | `seen_scene` | training scenes |
| L2 | `new_colour` | unseen socket colors (yellow, magenta, cyan) |
| L3 | `l3_65mm` | a wider panel: socket pitch 65 mm instead of 55 mm |

## Data

The Hugging Face dataset [`daixianjie/OPTIC`](https://huggingface.co/datasets/daixianjie/OPTIC) holds one folder per
suite. Each is a LeRobot v2.1 dataset with every demonstration the benchmark uses, training episodes first, then test
episodes; episode numbers in the benchmark files are its episode indices.

| Path | Content |
| --- | --- |
| `suiteN/data/` | the episodes: `image`, `wrist_image`, `state` and `actions` at every step |
| `suiteN/meta/` | LeRobot metadata (`info.json`, `episodes.jsonl`, `episodes_stats.jsonl`, `tasks.jsonl`) and `scenes.jsonl` |
| `suite1/sim/` | the Test scene models, their exact start states and their mesh and texture files (licenses in `NOTICE.md`) |
| `suite2/sim/` | `initial_states.parquet`: the exact start states of the targets |

`meta/scenes.jsonl` has one row per episode: its `split` (`train` or `test`), its `role`, the scene it was recorded
in and an `instruction` describing it (for example "pick up the can at the bottom left and put it in the basket").
Roles are `train`, `test`, `match_support` and `second_support` in Suite 1; the tuple groups `train`, `unseen` and
`reserved` in Suite 2; `train`, `support` and `target` in Suite 3. The LeRobot task of every episode is "do the same
as the demonstration": the policy learns what to do from the demonstration alone; the instructions are for analysis and
for language-conditioned methods.

## Training pairs

`benchmarks/suiteN/training_pairs.json` lists under `conditions`, for every pairing and Train target, the Train
episodes that may serve as its demonstration; training pass `p` pairs a target with `supports[p % K]`. A target is
never its own demonstration.

| Rule | Paper name | Demonstration | Mode token |
| --- | --- | --- | ---: |
| `match` | Match pairing | same object (color) at the same position, from another scene | 0 |
| `object` | Object pairing | same object (color) at another position | 0 |
| `location` | Spatial pairing | same position, another object (color) | 1 |

A single-rule model trains on one rule; a model with a mode input (the paper's unified model) may train on several
rules, each with its token.

## Names

The code and the data keep their own names; the paper uses these:

| Code and data | Paper |
| --- | --- |
| support | demonstration |
| target | target scene (in training, the target episode) |
| `match`, `object`, `location` models | Match model, Object specialist, Spatial specialist |
| `unified` models | unified models with a mode token (ContextFlow: with a task description) |
| `two_demo` models and cases, `cases_two_demo.jsonl` | dual demonstrations |
| `location` view (Suites 1 and 3), `spatial_follow` mode (Suite 2) | Spatial-follow test |
| `perfect_match` mode (Suite 2) | Match test |
| `seen`, `unseen`, `reserved` (Suite 2) | L1, L2, L3 |

## Evaluation rules

| Suite | Cases | Budget (steps) | Success | Stops at |
| --- | --- | ---: | --- | --- |
| 1 | `benchmarks/suite1/cases.jsonl` | 326 | the first object placed in the basket is the target alone | target placed or budget spent |
| 2 | `benchmarks/suite2/cases.jsonl` | 285 | the selected cup has ≥ 7 of its 9 candies in the designated receiver, and no other cup has lost ≥ 2 candies by then | success or budget spent |
| 3 | `benchmarks/suite3/cases.jsonl` (L1, L2), `cases_l3.jsonl` (L3) | 200 | the first socket the plug is inserted into is the goal | first insertion |

- **Rollout.** The runner restores the target start, sends the demonstration and the policy seed at reset, and asks for
  an action at every step. It executes one action per step, clipped to [−1, 1], and returns the executed action to
  the policy. A policy may plan a chunk of actions and replan less often; report its replan interval.
- **Observation extras.** Report the extras a policy asked for (the instruction, rendered cameras, site poses).
- **Mode token.** A single-rule model always gets its own token (`object` and `match` 0, `location` 1). A model trained on
  several rules gets the token of the test (Spatial-follow 1, otherwise 0); report that it was given the test label.
- **Context limit.** Suite 1 cases listed in `benchmarks/suite1/context_step_limits.json` are scored with the step
  limit given there (the demonstration leaves fewer than 326 steps in a 512-frame context), for every policy.
- **Test rounds.** `--round K` (K = 1, 2) evaluates the same cells with other random draws (seed fields + 10000·K).
  Round 0 is the benchmark.

## Reporting

1. Report every cell as successes out of 60, and L1, L2 and L3 separately; do not pool levels.
2. Compare models on the same cases (paired tests or a bootstrap over start states).
3. Report the shortcut lines with Object-follow: in Suite 1 the target slot is always the demonstrated slot + 1; in
   Suite 2 the best route-only rule scores 35% / 33% / 42% (L1 / L2 / L3); in Suite 3 color-follow never answers the
   demonstrated socket. Random choice is 25% (Suite 1) and 33% (Suites 2 and 3).
4. Suite 2 L1 Match and Suite 3 L1 use training pairs from training starts; mark them as training-set behavior.
5. A run that fails for an engineering reason (the runner or the policy crashed) has no outcome: run it again.

## Dual demonstrations

`benchmarks/suite1/cases_two_demo.jsonl` and `benchmarks/suite2/cases_two_demo.jsonl` give two demonstrations of one
sharing type (`share_object`, `share_location`); the policy receives both paths at reset. Training pairs for this
setting are in `training_pairs_two_demo.json`. See [`evaluation.md`](evaluation.md) for how to run them.
