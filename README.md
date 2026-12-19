# PPO on Highway — Learning to Overtake from Scratch

A clean, from-scratch implementation of **Proximal Policy Optimization (PPO)** in PyTorch for the
[`highway-fast-v0`](https://highway-env.farama.org/) driving environment. The project is a companion to
the `sb3_highway_dqn.ipynb` notebook (which trains a Stable-Baselines3 DQN on the same environment), but
here every part of the RL loop is written out explicitly so each stage can be read and understood:

```
rollout collection (parallel envs) -> GAE with time-limit bootstrapping -> clipped PPO update -> deterministic evaluation
```

The trained policy learns to drive fast in dense, heterogeneous traffic: it overtakes slower vehicles,
weaves between lanes, and finishes 60-second episodes without crashing.

![Demo: trained PPO policy driving on highway-fast-v0](assets/demo.gif)

*Deterministic evaluation of `ppo_highway.pt` (episode 0). The GIF plays at 600 ms per frame — 3× slower
than the original 200 ms recording. The blurred light-green trail behind the green ego car shows its
recent trajectory, including lane changes.*

---

## Table of contents

- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [How to run](#how-to-run)
- [Observation, actions and rewards](#observation-actions-and-rewards)
- [Implementation details](#implementation-details)
  - [Stage 1 — Rollout collection](#stage-1--rollout-collection)
  - [Stage 2 — Generalized Advantage Estimation (GAE)](#stage-2--generalized-advantage-estimation-gae)
  - [Stage 3 — Clipped PPO update](#stage-3--clipped-ppo-update)
  - [Stage 4 — Deterministic evaluation and GIF recording](#stage-4--deterministic-evaluation-and-gif-recording)
- [Algorithms and hyperparameters](#algorithms-and-hyperparameters)
- [Scenario tuning: why not the default config](#scenario-tuning-why-not-the-default-config)
- [Results](#results)
- [Troubleshooting](#troubleshooting)
- [MetaDrive demos](#metadrive-demos)


---

## Repository layout

| File | Description |
| --- | --- |
| `ppo_example.py` | Complete from-scratch PPO implementation: env wrappers, network, rollout, GAE, update, evaluation, plotting, CLI. |
| `ppo_highway.pt` | Pretrained model weights (PyTorch `state_dict`). |
| `ppo_highway_returns.png` | Learning curves produced by training (return, speed, lane changes). |
| `sb3_highway_dqn.ipynb` | Original Stable-Baselines3 DQN notebook on `highway-fast-v0` (reference baseline). |
| `assets/demo.gif` | Sample evaluated episode for this README (slowed down 3×). |
| `assets/training_curves.png` | Copy of the learning-curve plot used in this README. |
| `videos/` | Output folder for GIFs recorded by `ppo_example.py` (not committed). |

## Quick start

Requirements: Python 3.10+ (tested with Python 3.12), CPU is sufficient (no GPU needed).

```bash
# 1. (Recommended) create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. install dependencies
pip install gymnasium highway-env torch numpy matplotlib pillow

# 3. watch the pretrained policy (writes GIFs to videos/)
python ppo_example.py --eval-only
```

Tested versions: `gymnasium 1.4.0`, `highway-env 1.12.2`, `torch 2.15.0`, `Pillow 13.0.0`.

## How to run

All commands are run from the repository root.

### Evaluate the pretrained model

```bash
python ppo_example.py --eval-only                 # evaluate + record 3 GIFs
python ppo_example.py --eval-only --no-video      # metrics only (faster)
python ppo_example.py --eval-only --episodes 5    # change number of episodes
```

This loads `ppo_highway.pt`, runs the policy deterministically (`argmax` over action probabilities) on
freshly seeded scenarios, prints per-episode metrics, and saves `videos/ppo_highway_ep{0,1,2}.gif`
(600 ms per frame).

### Train from scratch

```bash
python ppo_example.py
```

With the defaults this runs **100 updates × 6 workers × 1024 steps = 614,400 environment steps**
(10 epochs over each rollout, minibatch size 256). Training saves:

- `ppo_highway.pt` — trained weights
- `ppo_highway_returns.png` — learning curves
- `videos/ppo_highway_ep*.gif` — deterministic evaluation episodes after training

### Continue training from the checkpoint

```bash
python ppo_example.py --resume
```

Loads `ppo_highway.pt` if it exists, then runs another round of updates and overwrites the checkpoint
and plot.

### Quick smoke test

```bash
python ppo_example.py --workers 1 --updates 3 --steps 256 --no-video
```

Single process, tiny rollout, finishes in seconds — useful to verify the installation.

### CLI reference

| Flag | Default | Meaning |
| --- | --- | --- |
| `--env` | `highway-fast-v0` | Gymnasium environment id |
| `--workers` | `6` | Parallel environment processes (`1` uses `SyncVectorEnv`) |
| `--updates` | `100` | Number of PPO updates |
| `--steps` | `1024` | Rollout steps per worker per update |
| `--seed` | `0` | Random seed |
| `--lr` | `3e-4` | Adam learning rate |
| `--gamma` | `0.9` | Discount factor |
| `--ent-coef` | `0.03` | Entropy bonus coefficient |
| `--eval-only` | off | Skip training; load `ppo_highway.pt` and evaluate |
| `--resume` | off | Continue training from `ppo_highway.pt` if present |
| `--episodes` | `3` | Evaluation episodes to run/record |
| `--no-video` | off | Do not record GIFs during evaluation |

## Observation, actions and rewards

- **Environment:** `highway-fast-v0` (no rendering during training).
- **Observation (`Kinematics`):** a 5×5 matrix describing the ego vehicle and the 5 closest surrounding
  vehicles (presence, longitudinal/lateral position, longitudinal/lateral velocity), flattened by
  `FlattenObservation` into **25 floats**.
- **Actions (`DiscreteMetaAction`):** 5 discrete actions — `0: LANE_LEFT`, `1: IDLE`,
  `2: LANE_RIGHT`, `3: FASTER`, `4: SLOWER`. The discrete speed levels are overridden to
  **`[10, 15, 20, 25, 30]` m/s** (instead of the default `[20, 25, 30]`) so the ego can slow down before
  deciding to pass.
- **Episode:** 60 seconds (`duration: 60`), ends early on collision (`terminated`) or at the time limit
  (`truncated`).
- **Reward** (with `normalize_reward: False`):

  ```
  r_t = high_speed_reward * clip((v - v_min) / (v_max - v_min), 0, 1) - collision_reward * 1[collision]
  ```

  with `high_speed_reward = 1.0`, `reward_speed_range = [10, 30]` m/s, `collision_reward = -1.0`,
  `right_lane_reward = 0.0`, and `lane_change_reward = 0.0`. In plain terms: the ego earns up to `1.0` per
  step for driving at 30 m/s, nothing for crawling at 10 m/s, and pays `-1.0` for crashing.

## Implementation details

### Environment wrappers (`make_env`)

Applied in order to every training and evaluation environment:

1. **`SpeedHeterogeneity`** — gives every non-ego vehicle its own target cruising speed. Traffic speeds
   are lane-dependent (`lane 0` leftmost: 22–30 m/s, `lane 1`: 16–26 m/s, `lane 2` rightmost: 10–20 m/s),
   and 5% of vehicles become slow "trucks" at 8–12 m/s. Slow vehicles are immediately slowed to their
   target speed at reset. This creates a reason to overtake instead of following a uniform-speed flow.
2. **`EpisodeMetrics`** — accumulates per-episode return, length, lane changes, mean speed, fraction of
   `FASTER` actions, and crash flag, and reports them in `info` when the episode ends.
3. **`FlattenObservation`** — flattens the `(5, 5)` observation into 25 floats.

Training runs `--workers` copies through `gymnasium.vector.AsyncVectorEnv` (or `SyncVectorEnv` when
`--workers 1`), using `autoreset_mode="SameStep"` so `final_info`/`final_obs` are available immediately on
the reset step. The pure-Python highway simulation runs at only ~60 steps/s per process, so parallel
workers are important.

### Policy network (`ActorCritic`)

An SB3-`MlpPolicy`-style network with a shared trunk and two heads:

```
obs (25) -> Linear(25, 256) -> Tanh -> Linear(256, 256) -> Tanh
                                              ├─ policy_head: Linear(256, 5)  -> Categorical logits
                                              └─ value_head:  Linear(256, 1)  -> state value V(s)
```

Total: **73,990 parameters**. `act()` samples from the categorical distribution during rollouts and uses
`argmax` for deterministic evaluation.

### Stage 1 — Rollout collection

`collect_rollout()` plays `rollout_steps` (1024) frames in each worker with the current policy. Tensors
stored per step and worker:

- observations, actions, behavior log-probabilities `log π_old(a|s)`, rewards, predicted values `V(s_t)`
- `terminated` (true terminal, e.g. crash) and `truncated` (time-limit cut-off) flags
- **bootstrap values** `V(final_obs)` computed whenever a sub-environment is truncated

The bootstrap values are the key subtlety: a time-limit truncation is *not* a real terminal state. The
environment exposes the true final observation via `info["final_obs"]`; we store `V(final_obs)` so the
last step of a truncated episode bootstraps from the value of the state it was cut off at, instead of
being treated as if the future were worth zero.

### Stage 2 — Generalized Advantage Estimation (GAE)

For each worker independently, advantages are computed backwards over the rollout:

```
δ_t     = r_t + γ * V_next(t) - V(s_t)
A_t     = δ_t + γ * λ * cont_t * A_{t+1}
return_t = A_t + V(s_t)
```

where

- `V_next(t) = 0` if the episode truly terminated after step `t` (crash),
- `V_next(t) = V(final_obs)` if it was truncated by the time limit,
- `V_next(t) = V(s_{t+1})` otherwise,
- `cont_t = 0` whenever the episode ended after step `t`, so the recursion never leaks advantages
  across episode boundaries.

The last step of the rollout is bootstrapped with `V(obs)` of the next observation, computed after
collection. Returns (`A + V`) are the critic regression targets.

### Stage 3 — Clipped PPO update

The rollout of shape `(rollout_steps, workers)` is flattened into `1024 × 6 = 6144` samples. Advantages
are normalized once over the entire batch (mean 0, std 1), then for each of `epochs = 10` passes the data
is shuffled and split into minibatches of 256.

For each minibatch:

```
ratio        = exp(log π_θ(a|s) - log π_old(a|s))
surr1        = ratio * A
surr2        = clip(ratio, 1 - ε, 1 + ε) * A
policy_loss  = -mean(min(surr1, surr2))
value_loss   = mean((return - V_θ(s))²)
entropy      = mean(H(π_θ(.|s)))
loss         = policy_loss + vf_coef * value_loss - ent_coef * entropy
```

Then `Adam` step with gradient-norm clipping at `0.5`. The clipping prevents a single update from moving
the new policy too far from the behavior policy that collected the data. Logged diagnostics include
policy loss, value loss, entropy, approximate KL `mean(log π_old - log π_new)`, and the fraction of
samples whose ratio falls outside the clip range.

### Stage 4 — Deterministic evaluation and GIF recording

`evaluate()` creates a single rendered environment (`render_mode="rgb_array"`), runs the deterministic
policy on freshly seeded episodes (`seed + 1000 + episode`), prints per-episode metrics, and saves the
rendered frames as looping GIFs in `videos/`. Frames are written at **600 ms/frame** (3× slower than the
original 200 ms/frame recording) so episodes play at a readable speed.

## Algorithms and hyperparameters

| Component | Choice |
| --- | --- |
| Algorithm | PPO-Clip (on-policy actor-critic) |
| Advantage estimation | GAE(λ) with time-limit bootstrapping |
| Policy distribution | Categorical (discrete actions) |
| Value function | Separate linear head on shared MLP trunk |
| Optimizer | Adam, lr `3e-4` |
| Rollout | 6 workers × 1024 steps = 6144 samples/update |
| Update epochs / minibatch | 10 / 256 |
| Discount `γ` | `0.9` |
| GAE `λ` | `0.95` |
| Clip `ε` | `0.2` |
| Value loss coefficient | `0.5` |
| Entropy coefficient | `0.03` |
| Max gradient norm | `0.5` |
| Training length | 100 updates (614,400 env steps) |
| Network | `[256, 256]` Tanh MLP, shared trunk + policy/value heads |

Compared with SB3's PPO defaults, the deliberate differences are: `γ = 0.9` (shorter effective horizon,
because a crash ends the episode and early decisions matter most), `ent_coef = 0.03` (SB3 uses `0.0`;
some entropy bonus is needed to keep exploring overtaking maneuvers), and advantages are normalized over
the full rollout batch rather than per minibatch.

## Scenario tuning: why not the default config

The `highway-fast-v0` defaults (`high_speed_reward 0.4`, `right_lane_reward 0.1`,
`reward_speed_range [20, 30]`, `duration 30`, uniform 21–24 m/s traffic) create a reward landscape where
braking to 20 m/s and following the right lane is a stable, high-reward local optimum: the right-lane
bonus alone is worth ~0.73 of the maximum per-step reward, and there is little speed variation to
overtake. With `normalize_reward=True`, even crawling at 10 m/s still collects 0.5 of the max reward per
step.

`Config.scenario` overrides this so speed must actually be earned and overtaking pays off:

| Setting | Default | Used here | Reason |
| --- | --- | --- | --- |
| `duration` | 30 s | **60 s** | Gives overtaking maneuvers time to pay off |
| `initial_lane_id` | random | **0 (leftmost)** | Starts in the fast lane where overtaking opportunities exist |
| `ego_spacing` | 1.0 | **2.5** | A bit of room at spawn |
| `high_speed_reward` | 0.4 | **1.0** | Speed becomes the dominant reward term |
| `right_lane_reward` | 0.1 | **0.0** | Removes the free "stay right and crawl" plateau |
| `reward_speed_range` | [20, 30] | **[10, 30]** | 20 m/s no longer earns full speed reward |
| `normalize_reward` | True | **False** | Literal reward `r = speed_fraction - crash`; standing still earns nothing |
| `collision_reward` | -1.0 | **-1.0** | Crash penalty |
| `action.target_speeds` | [20, 25, 30] | **[10, 15, 20, 25, 30]** | Finer speed control so the ego can slow before passing |
| Traffic speeds | 0.7–0.8 × limit | **per-lane ranges + 5% trucks** | Slow traffic on the right, fast on the left; always something to overtake |
| `vehicles_count` | 20 | **20** | Same density, mixed speeds |
| `vehicles_density` | 1.0 | **1.0** | Same |

## Results

![Training curves: return, speed and lane changes](assets/training_curves.png)

The plot shows average episode return, mean speed, and lane changes per episode per update (faint line)
and a 5-update moving average (solid line). Return rises from ~32 to ~35+ and mean speed from ~23.5 to
~25.5 m/s while the policy learns lane-change-heavy overtaking behavior (4.5–5.5 lane changes per
episode).

Deterministic evaluation of the included `ppo_highway.pt` over 3 seeded episodes:

| Episode | Return | Steps | Lane changes | Mean speed | `FASTER` actions | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 51.45 | 60 | 8 | 27.2 m/s | 55% | safe |
| 2 | 42.95 | 60 | 7 | 24.3 m/s | 33% | safe |
| 3 | 50.20 | 60 | 8 | 26.7 m/s | 38% | safe |
| **Summary** | **48.20** | — | **7.67/ep** | **26.1 m/s** | — | **0% crash** |

## Troubleshooting

- **`highway-fast-v0` not found:** `gym.register_envs(highway_env)` is called at import time in
  `ppo_example.py`; make sure `highway-env` is installed in the active environment.
- **Virtual display / rendering errors on headless machines:** evaluation uses
  `render_mode="rgb_array"` and `matplotlib`'s non-interactive `Agg` backend, so no display is required.
- **macOS multiprocessing issues:** environments are created through a module-level picklable factory
  (`make_env`) because `AsyncVectorEnv` uses the `spawn` start method on macOS. If you still hit issues,
  run with `--workers 1`.
- **Training feels slow:** the pure-Python highway simulation is CPU-bound at ~60 steps/s per worker;
  keep `--workers` near the number of physical cores. GPU is not needed for this small network.

<!-- - [MetaDrive demos](#metadrive-demos) -->

## MetaDrive demos

[`ppo_metadrive.py`](ppo_metadrive.py) brings the same from-scratch PPO loop to MetaDrive: collect rollouts, compute GAE with time-limit bootstrapping, apply the clipped PPO update, and evaluate the learned policy. The scenario uses a straight, three-lane road with slower traffic. The policy acts on a lidar-based state vector and selects from 25 discrete steering/throttle combinations; the camera views are only for visualization. [Source](https://github.com/CongHoanCoder/ppo_example/blob/master/ppo_metadrive.py)

Both GIFs show evaluation episode `ep2` (the third episode, since numbering starts at zero). The top-down view makes it easier to follow lane changes and traffic spacing, while the chase camera shows the same drive from behind the ego vehicle. [Source](https://raw.githubusercontent.com/CongHoanCoder/ppo_example/master/ppo_metadrive.py)

### Top-down view

[![Top-down view of the PPO agent driving in MetaDrive](videos/ppo_metadrive_ep2.gif)](videos/ppo_metadrive_ep2.gif)

### Third-person chase camera

[![Third-person chase-camera view of the PPO agent driving in MetaDrive](videos/ppo_metadrive_ep2_thirdperson.gif)](videos/ppo_metadrive_ep2_thirdperson.gif)

*If the chase-camera preview doesn't load, [open the GIF directly](videos/ppo_metadrive_ep2_thirdperson.gif). It's about 39 MB.* [Source](https://api.github.com/repos/CongHoanCoder/ppo_example/git/trees/master?recursive=1)

### Reproduce the demos

From the repository root, install MetaDrive and its dependencies if you haven't already. [Source](https://metadrive-simulator.readthedocs.io/en/latest/install.html)

```bash
python -m pip install metadrive-simulator "gymnasium>=1.1" torch numpy matplotlib pillow
```

Use the included [`ppo_metadrive.pt`](ppo_metadrive.pt) checkpoint to run deterministic evaluation without retraining. `--view both` records both camera views, `--view topdown` records only the 2D view, and `--no-video` evaluates without writing GIFs. Recording can overwrite the existing demos in `videos/`. [Source](https://raw.githubusercontent.com/CongHoanCoder/ppo_example/master/ppo_metadrive.py)

```bash
# Record both views for three episodes, including ep2
python ppo_metadrive.py --eval-only --episodes 3 --view both

# Evaluate without overwriting the demo files
python ppo_metadrive.py --eval-only --no-video
```
