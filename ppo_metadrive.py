"""
From-scratch PPO on a straight MetaDrive road, tuned so the ego actually drives.

This is the MetaDrive port of `ppo_example.py`: same hand-written PPO pipeline
written from scratch with every stage visible:

    rollout collection -> GAE (with proper time-limit bootstrapping)
                       -> clipped surrogate update -> deterministic testing

Environment adaptation (see MetaDrive's RL environment docs,
https://metadrive-simulator.readthedocs.io/en/latest/rl_environments.html):

* The map is a sequence of Straight ("S") PG blocks, i.e. a long straight
  multi-lane road (`map = "S" * 10`, three lanes by default).
* Traffic is MetaDrive's built-in IDM traffic (`traffic_density`), spawned in
  "trigger" mode: slow commuter cars (~30 km/h) start moving as the ego
  approaches, while the ego can reach 80 km/h. Overtaking is therefore worth
  doing, just like the mixed-speed traffic of the highway scenario.
* Actions use MetaDrive's discrete action grid: 5 steering x 5 throttle levels
  (Discrete(25)). Observations are MetaDrive's default 259-dim LidarStateObservation
  (ego state + navigation + 240 lidar rays), already a flat float32 vector.
* One MetaDrive simulator can live in one process only, so parallel rollouts use
  `gymnasium.vector.AsyncVectorEnv` (separate processes per worker). MetaDrive's
  `MetaDriveEnv.reset(seed=...)` signature is adapted to Gymnasium's current
  `reset(seed, options)` convention by a small wrapper.
* MetaDrive ships its own top-down renderer (`env.render(mode="topdown")`);
  evaluation records GIFs with that instead of Gymnasium's `render_mode`, and
  can additionally record the same episodes from the offscreen third-person
  chase camera (`--view both`, the default).
* The reward config is rescaled to the same O(1)-per-step range as the highway
  example: MetaDrive's default `driving_reward=1.0` yields ~2.3/step at top
  speed, so progress is set to 0.1 and speed_reward to 0.3 (~0.5/step at top
  speed), while crash/out-of-road penalties (5.0) and the success bonus (10.0)
  remain strong. `use_lateral_reward=False` and `horizon=600` steps (60 s at
  10 Hz: 5 physics substeps of 0.02 s per env step).
* `num_scenarios=5000` with `store_map=False` lets each episode sample a fresh
  straight-road/traffic layout while evaluation uses fixed seeds 1000+episode;
  maps are regenerated on reset instead of cached to keep memory bounded.
* When CUDA is available the network runs on GPU 0 (`device="auto"`); the
  simulation itself is CPU-bound, so PPO rollouts run in the worker processes.

Usage:
    python ppo_metadrive.py                      # train, plot, record episodes
    python ppo_metadrive.py --view thirdperson   # only the chase-camera GIFs
    python ppo_metadrive.py --workers 1 --updates 3   # quick smoke test
    python ppo_metadrive.py --eval-only           # load ppo_metadrive.pt and record

Outputs:
    ppo_metadrive.pt                          trained weights
    ppo_metadrive_returns.png                 learning curves (return, speed, lane changes)
    videos/ppo_metadrive_ep*.gif             deterministic test episodes (top-down)
    videos/ppo_metadrive_ep*_thirdperson.gif  same episodes (third-person chase camera)
"""

from __future__ import annotations

import argparse
import functools
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

# Offscreen top-down rendering does not need a screen / audio device.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")  # write plots to a file, no GUI needed
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.distributions import Categorical

from metadrive import MetaDriveEnv
from metadrive.obs.state_obs import LidarStateObservation

CKPT_PATH = "ppo_metadrive.pt"
PLOT_PATH = "ppo_metadrive_returns.png"
VIDEO_DIR = "videos"

# Discrete action grid used by MetaDrive's EnvInputPolicy:
# action = throttle_index * STEERING_DIM + steering_index,
# steering / throttle are mapped linearly from [0, dim-1] to [-1, 1].
STEERING_DIM = 5
THROTTLE_DIM = 5


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    seed: int = 0

    # --- MetaDrive straight-road scenario ---------------------------------- #
    scenario: dict = field(
        default_factory=lambda: {
            # 10 Straight ("S") blocks: a ~600-700 m three-lane straight road.
            "map": "S" * 10,
            "start_seed": 0,
            # Seed range: training workers use seeds near `seed`; evaluation
            # uses seed + 1000 + episode (still inside this range).
            "num_scenarios": 5000,
            # Regenerate maps per reset rather than caching thousands of maps.
            "store_map": False,
            "traffic_density": 0.08,
            "traffic_mode": "trigger",  # MetaDrive default; slow traffic ahead
            # Discrete 5x5 steering/throttle action grid -> Discrete(25).
            "discrete_action": True,
            "use_multi_discrete": False,
            "discrete_steering_dim": STEERING_DIM,
            "discrete_throttle_dim": THROTTLE_DIM,
            # 600 env steps * 5 substeps * 0.02 s = 60 s episode (10 Hz control).
            "horizon": 600,
            "decision_repeat": 5,
            "physics_world_step_size": 2e-2,
            # Reward: rescaled MetaDrive scheme (~0-0.5 per step at top speed).
            "driving_reward": 0.1,
            "speed_reward": 0.3,
            "use_lateral_reward": False,
            "crash_vehicle_penalty": 5.0,
            "crash_object_penalty": 5.0,
            "out_of_road_penalty": 5.0,
            "success_reward": 10.0,
        }
    )

    # --- training ---------------------------------------------------------- #
    workers: int = 12                         # parallel env processes (32 CPU cores here)
    total_updates: int = 200
    rollout_steps: int = 1024                 # per worker -> 6144 samples/update
    epochs: int = 10                          # passes over each rollout
    batch_size: int = 256

    # PPO hyper-parameters (SB3's PPO defaults unless noted)
    gamma: float = 0.95                       # MetaDrive horizon is 60 s @ 10 Hz
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    vf_coef: float = 0.5
    ent_coef: float = 0.03                    # need exploration in 25-action grid
    max_grad_norm: float = 0.5

    # Network: one shared trunk + separate heads, width 256 like net_arch=[256, 256]
    hidden: int = 256
    device: str = "auto"                      # "auto" -> cuda:0 if available
    resume: bool = False


# --------------------------------------------------------------------------- #
# Environment wrappers
# --------------------------------------------------------------------------- #
class MetaDriveGymCompat(gym.Wrapper):
    """Adapt MetaDriveEnv.reset to Gymnasium's `(seed, options)` convention.

    MetaDrive's BaseEnv.reset(seed=...) does not accept the `options` keyword
    that gymnasium vector environments pass on reset.
    """

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed)
        return obs, info


def decode_action(action) -> tuple[float, float]:
    """Map a discrete MetaDrive action index to (steering, throttle) in [-1, 1]."""
    a = int(np.asarray(action).reshape(-1)[0])
    steering_idx = a % STEERING_DIM
    throttle_idx = a // STEERING_DIM
    steering = -1.0 + 2.0 * steering_idx / (STEERING_DIM - 1)
    throttle = -1.0 + 2.0 * throttle_idx / (THROTTLE_DIM - 1)
    return steering, throttle


class EpisodeMetrics(gym.Wrapper):
    """Accumulate per-episode driving metrics and report them in `info` when
    the episode ends (used by both training logs and evaluation)."""

    KEYS = (
        "ep_r",
        "ep_l",
        "ep_lane_changes",
        "ep_mean_speed",
        "ep_brake",
        "ep_crash",
        "ep_out_of_road",
        "ep_arrive",
    )

    def __init__(self, env):
        super().__init__(env)
        self._reset_stats()

    def _reset_stats(self):
        self.ep_r = 0.0
        self.ep_l = 0
        self.lane_changes = 0
        self.speed_sum = 0.0
        self.n_brake = 0
        self.prev_lane = None

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._reset_stats()
        # lane_index = (from_node, to_node, lane_number); lane_number changes
        # only when the vehicle changes lanes (not when entering a new block).
        self.prev_lane = int(self.env.unwrapped.agent.lane_index[2])
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        vehicle = self.env.unwrapped.agent
        lane = int(vehicle.lane_index[2])
        if self.prev_lane is not None and lane != self.prev_lane:
            self.lane_changes += 1
        self.prev_lane = lane

        _, throttle = decode_action(action)
        self.ep_r += float(reward)
        self.ep_l += 1
        self.speed_sum += float(vehicle.speed)
        self.n_brake += int(throttle < 0.0)

        if terminated or truncated:
            crash = bool(info.get("crash", False)) or any(
                bool(info.get(key, False))
                for key in (
                    "crash_vehicle",
                    "crash_object",
                    "crash_building",
                    "crash_human",
                    "crash_sidewalk",
                )
            )
            info = {
                **info,
                "ep_r": self.ep_r,
                "ep_l": self.ep_l,
                "ep_lane_changes": self.lane_changes,
                "ep_mean_speed": self.speed_sum / max(self.ep_l, 1),
                "ep_brake": self.n_brake / max(self.ep_l, 1),
                "ep_crash": float(crash),
                "ep_out_of_road": float(bool(info.get("out_of_road", False))),
                "ep_arrive": float(bool(info.get("arrive_dest", False))),
            }
        return obs, reward, terminated, truncated, info


def make_env(scenario):
    """Factory used both for training workers and for evaluation.

    Must stay picklable (module-level, plain arguments) because gymnasium's
    AsyncVectorEnv starts workers with the `spawn` start method on macOS and
    pickles the factory arguments.
    """
    config = dict(scenario)
    config.setdefault("log_level", logging.CRITICAL)
    env = MetaDriveEnv(config)
    env = MetaDriveGymCompat(env)
    env = EpisodeMetrics(env)
    return env


def make_eval_env(scenario, third_person: bool = False):
    """Evaluation env, optionally with MetaDrive's offscreen chase camera.

    `image_observation=True` switches the engine into offscreen rendering mode
    (needed for a headless third-person view), while `agent_observation` keeps
    the policy observation as the same 259-dim lidar state used in training.
    """
    config = dict(scenario)
    config.setdefault("log_level", logging.CRITICAL)
    if third_person:
        vehicle_config = dict(config.get("vehicle_config", {}))
        vehicle_config.update(show_navi_mark=False, show_navigation_arrow=False)
        config.update(
            window_size=(640, 360),
            image_observation=True,
            agent_observation=LidarStateObservation,
            sensors={"main_camera": ("MainCamera",)},
            show_interface=False,
            show_fps=False,
            show_logo=False,
            vehicle_config=vehicle_config,
        )
    env = MetaDriveEnv(config)
    env = MetaDriveGymCompat(env)
    env = EpisodeMetrics(env)
    return env


def make_vec_env(cfg: Config):
    env_fns = [functools.partial(make_env, cfg.scenario) for _ in range(cfg.workers)]
    if cfg.workers == 1:
        return gym.vector.SyncVectorEnv(env_fns, autoreset_mode="SameStep")
    return gym.vector.AsyncVectorEnv(
        env_fns, autoreset_mode="SameStep", shared_memory=False
    )


# --------------------------------------------------------------------------- #
# Policy / value network
# --------------------------------------------------------------------------- #
class ActorCritic(nn.Module):
    """SB3-style MlpPolicy: shared feature trunk, then a policy head
    (action logits) and a value head (state value V(s))."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.policy_head = nn.Linear(hidden, n_actions)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor):
        z = self.trunk(obs)
        return (
            Categorical(logits=self.policy_head(z)),
            self.value_head(z).squeeze(-1),
        )

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False):
        dist, value = self(obs)
        action = dist.probs.argmax(-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), value


def resolve_device(cfg: Config) -> torch.device:
    if cfg.device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")
    return torch.device(cfg.device)


def make_model(cfg: Config, obs_dim: int, n_actions: int, device: torch.device) -> ActorCritic:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    return ActorCritic(obs_dim, n_actions, cfg.hidden).to(device)


# --------------------------------------------------------------------------- #
# Stage 1: rollout collection (vectorized)
# --------------------------------------------------------------------------- #
def finished_episodes(infos) -> list[dict]:
    """Metrics of the sub-envs that finished on this vector step."""
    out = []
    final_info = infos.get("final_info")
    if not final_info:
        return out
    mask = final_info.get("_ep_r")
    if mask is None:
        return out
    for i in np.flatnonzero(mask):
        out.append(
            {key: float(final_info[key][i]) for key in EpisodeMetrics.KEYS}
        )
    return out


def collect_rollout(envs, model, obs: np.ndarray, cfg: Config):
    """Play `rollout_steps` frames in every worker with the current policy."""
    T, N = cfg.rollout_steps, cfg.workers
    obs_dim = obs.shape[1]
    device = next(model.parameters()).device

    obs_buf = np.zeros((T, N, obs_dim), dtype=np.float32)
    act_buf = np.zeros((T, N), dtype=np.int64)
    logp_buf = np.zeros((T, N), dtype=np.float32)
    rew_buf = np.zeros((T, N), dtype=np.float32)
    val_buf = np.zeros((T, N), dtype=np.float32)
    term_buf = np.zeros((T, N), dtype=bool)   # true terminal states
    trunc_buf = np.zeros((T, N), dtype=bool)  # time-limit cut-offs
    boot_buf = np.zeros((T, N), dtype=np.float32)  # V(final_obs) on truncation

    episodes = []

    with torch.no_grad():
        for t in range(T):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            dist, value = model(obs_t)
            action = dist.sample()

            next_obs, rewards, terminated, truncated, infos = envs.step(
                action.cpu().numpy()
            )

            obs_buf[t] = obs
            act_buf[t] = action.cpu().numpy()
            logp_buf[t] = dist.log_prob(action).cpu().numpy()
            rew_buf[t] = rewards
            val_buf[t] = value.cpu().numpy()
            term_buf[t] = terminated
            trunc_buf[t] = truncated

            if np.any(truncated):
                # The episode was cut short by the time limit: estimate
                # V(final_obs) so the last step is bootstrapped instead of
                # being treated as a real terminal state.
                final_obs = infos["final_obs"]
                idx = np.flatnonzero(truncated)
                batch = torch.as_tensor(
                    np.stack([final_obs[i] for i in idx]),
                    dtype=torch.float32,
                    device=device,
                )
                _, v_final = model(batch)
                boot_buf[t, idx] = v_final.cpu().numpy()

            episodes.extend(finished_episodes(infos))
            obs = next_obs

    rollout = {
        "obs": obs_buf,
        "act": act_buf,
        "logp": logp_buf,
        "rew": rew_buf,
        "val": val_buf,
        "term": term_buf,
        "trunc": trunc_buf,
        "boot": boot_buf,
    }
    return rollout, obs, episodes


# --------------------------------------------------------------------------- #
# Stage 2: generalized advantage estimation (GAE)
# --------------------------------------------------------------------------- #
def compute_gae_and_returns(rollout, last_value: np.ndarray, cfg: Config):
    """A_t = delta_t + gamma * lambda * cont_t * A_{t+1}, per worker, with

    * delta_t = r_t + gamma * V(next) - V(s_t)         (one-step TD error)
    * V(next) = 0 on termination, V(final_obs) on truncation, else V(s_{t+1})
    * cont_t  = 0 whenever the episode ends after step t, so the recursion
                never mixes two different episodes.
    """
    rew = rollout["rew"]
    val = rollout["val"]
    term = rollout["term"]
    trunc = rollout["trunc"]
    boot = rollout["boot"]
    T = rew.shape[0]

    adv = np.zeros_like(rew)
    gae = np.zeros(rew.shape[1], dtype=np.float32)
    for t in reversed(range(T)):
        val_next = last_value if t == T - 1 else val[t + 1]
        next_val = np.where(
            term[t], 0.0, np.where(trunc[t], boot[t], val_next)
        )
        cont = (~(term[t] | trunc[t])).astype(np.float32)
        delta = rew[t] + cfg.gamma * next_val - val[t]
        gae = delta + cfg.gamma * cfg.gae_lambda * cont * gae
        adv[t] = gae

    return adv, adv + val  # returns = advantages + values: critic targets


# --------------------------------------------------------------------------- #
# Stage 3: clipped PPO update
# --------------------------------------------------------------------------- #
def ppo_update(model, optimizer, rollout, adv, returns, cfg: Config):
    T, N = rollout["rew"].shape
    device = next(model.parameters()).device

    obs = torch.as_tensor(rollout["obs"], dtype=torch.float32, device=device).reshape(T * N, -1)
    act = torch.as_tensor(rollout["act"], dtype=torch.long, device=device).reshape(T * N)
    old_logp = torch.as_tensor(rollout["logp"], dtype=torch.float32, device=device).reshape(T * N)

    # Normalize once over the whole batch (more stable than per minibatch)
    adv = torch.as_tensor(adv.reshape(T * N), dtype=torch.float32, device=device)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    returns = torch.as_tensor(returns.reshape(T * N), dtype=torch.float32, device=device)

    n = T * N
    sums = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0,
            "clip_frac": 0.0}
    n_batches = 0

    for _ in range(cfg.epochs):
        idx = torch.randperm(n, device=device)
        for start in range(0, n, cfg.batch_size):
            b = idx[start : start + cfg.batch_size]

            dist, value = model(obs[b])
            new_logp = dist.log_prob(act[b])
            ratio = (new_logp - old_logp[b]).exp()  # pi_new / pi_old

            # Clipped surrogate objective: never move too far from the old policy
            surr1 = ratio * adv[b]
            surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv[b]
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = (returns[b] - value).pow(2).mean()
            entropy = dist.entropy().mean()

            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                sums["policy_loss"] += float(policy_loss.item())
                sums["value_loss"] += float(value_loss.item())
                sums["entropy"] += float(entropy.item())
                sums["kl"] += float((old_logp[b] - new_logp).mean().item())
                sums["clip_frac"] += float(
                    ((ratio - 1).abs() > cfg.clip_eps).float().mean().item()
                )
            n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in sums.items()}


# --------------------------------------------------------------------------- #
# Stage 4: deterministic testing + video recording
# --------------------------------------------------------------------------- #
def topdown_render_kwargs(env, screen_size=(640, 360), scaling=5.0):
    """Top-down renderer kwargs sized so the whole straight map fits in film.

    MetaDrive's top-down renderer draws the map once on a square surface
    (`film_size`) and then crops a `screen_size` window that follows the ego.
    """
    b_box = env.unwrapped.current_map.road_network.get_bounding_box()
    max_len = max(b_box[1] - b_box[0], b_box[3] - b_box[2])
    film = max(512, int(max_len * scaling * 1.10) + 200)
    return dict(
        film_size=(film, film),
        scaling=scaling,
        screen_size=screen_size,
        window=False,
    )


def save_gif(path, frames):
    images = [Image.fromarray(f) for f in frames]
    # 100 ms/frame = real-time playback of the 10 Hz environment.
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=100, loop=0
    )


def evaluate(
    cfg: Config,
    model,
    episodes: int = 3,
    record: bool = True,
    view: str = "both",
):
    if view not in ("both", "topdown", "thirdperson"):
        raise ValueError(f"unknown view {view!r}")
    do_topdown = record and view in ("both", "topdown")
    do_thirdperson = record and view in ("both", "thirdperson")

    env = make_eval_env(cfg.scenario, third_person=do_thirdperson)
    out_path = Path(VIDEO_DIR)
    if record:
        out_path.mkdir(exist_ok=True)

    device = next(model.parameters()).device
    num_scenarios = int(cfg.scenario.get("num_scenarios", 1))
    start_seed = int(cfg.scenario.get("start_seed", 0))

    results = []
    for ep in range(episodes):
        eval_seed = start_seed + (cfg.seed + 1000 + ep) % num_scenarios
        obs, _ = env.reset(seed=eval_seed)  # fixed evaluation scenario
        render_kwargs = topdown_render_kwargs(env) if do_topdown else None
        top_frames, tpp_frames = [], []
        camera = env.unwrapped.engine.sensors["main_camera"] if do_thirdperson else None
        done = False

        while not done:
            if do_topdown:
                frame = env.unwrapped.render(mode="topdown", **render_kwargs)
                if frame is not None:
                    top_frames.append(np.asarray(frame))
            if do_thirdperson:
                # Offscreen screenshot from the chase camera following the ego.
                frame = camera.perceive(to_float=False)
                if frame is not None:
                    tpp_frames.append(np.asarray(frame))
            with torch.no_grad():
                action, _, _ = model.act(
                    torch.as_tensor(obs, dtype=torch.float32, device=device),
                    deterministic=True,
                )
            obs, _, terminated, truncated, info = env.step(int(action.item()))
            done = terminated or truncated

        metrics = {k: info[k] for k in EpisodeMetrics.KEYS if k in info}
        results.append(metrics)
        if metrics.get("ep_crash"):
            outcome = "CRASH"
        elif metrics.get("ep_arrive"):
            outcome = "ARRIVED"
        elif metrics.get("ep_out_of_road"):
            outcome = "OUT OF ROAD"
        else:
            outcome = "TIME LIMIT"
        print(
            f"  episode {ep + 1}: return {metrics['ep_r']:6.2f}"
            f" | {metrics['ep_l']:3.0f} steps"
            f" | lane changes {metrics['ep_lane_changes']:2.0f}"
            f" | speed {metrics['ep_mean_speed']:4.1f} m/s"
            f" | brake {100 * metrics['ep_brake']:3.0f}%"
            f" | {outcome}"
        )

        if do_topdown and top_frames:
            save_gif(out_path / f"ppo_metadrive_ep{ep}.gif", top_frames)
        if do_thirdperson and tpp_frames:
            save_gif(out_path / f"ppo_metadrive_ep{ep}_thirdperson.gif", tpp_frames)

    env.close()

    if results:
        print(
            f"  summary: return {np.mean([r['ep_r'] for r in results]):.2f}"
            f" | speed {np.mean([r['ep_mean_speed'] for r in results]):.1f} m/s"
            f" | lane changes {np.mean([r['ep_lane_changes'] for r in results]):.2f}/episode"
            f" | crash rate {100 * np.mean([r['ep_crash'] for r in results]):.0f}%"
            f" | arrival rate {100 * np.mean([r['ep_arrive'] for r in results]):.0f}%"
        )
    return results


def plot_history(history, path: str = PLOT_PATH, resumed: bool = False):
    updates = np.arange(1, len(history["return"]) + 1)
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)

    panels = [
        ("return", "average episode return"),
        ("speed", "mean speed [m/s]"),
        ("lane_changes", "lane changes / episode"),
    ]
    for ax, (key, label) in zip(axes, panels):
        values = np.asarray(history[key], dtype=float)
        ax.plot(updates, values, alpha=0.3, color="tab:blue", label="per update")
        if len(values) >= 5:  # 5-update moving average
            ma = np.convolve(values, np.ones(5) / 5, mode="valid")
            ax.plot(updates[2 : 2 + len(ma)], ma, color="tab:blue", label="5-update mean")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    axes[-1].set_xlabel("update")
    title = "PPO on MetaDrive straight road (overtaking scenario)"
    if resumed:
        title += "\ncontinued from checkpoint"
    axes[0].set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  plot saved to {path}")


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _mean(values):
    return float(np.mean(values)) if len(values) else float("nan")


def train(cfg: Config) -> ActorCritic:
    envs = make_vec_env(cfg)
    num_scenarios = int(cfg.scenario.get("num_scenarios", 1))
    start_seed = int(cfg.scenario.get("start_seed", 0))
    base_index = cfg.seed % max(1, num_scenarios - cfg.workers)
    obs, _ = envs.reset(seed=start_seed + base_index)
    obs_dim, n_actions = obs.shape[1], envs.single_action_space.n

    device = resolve_device(cfg)
    model = make_model(cfg, obs_dim, n_actions, device)
    if cfg.resume and Path(CKPT_PATH).exists():
        model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
        print(f"resumed from {CKPT_PATH}")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    n_params = sum(p.numel() for p in model.parameters())
    device_name = str(device)
    if device.type == "cuda":
        device_name += f" ({torch.cuda.get_device_name(device)})"
    print(
        f"MetaDrive straight road | {cfg.workers} workers x {cfg.rollout_steps} steps"
        f" = {cfg.workers * cfg.rollout_steps} samples/update"
        f" | obs {obs_dim} | actions {n_actions} | {n_params:,} parameters"
        f" | device {device_name}"
    )
    map_desc = cfg.scenario["map"]
    n_blocks = len(map_desc) if isinstance(map_desc, str) else map_desc
    print(
        f"scenario: map {n_blocks} straight blocks, 3 lanes,"
        f" traffic density {cfg.scenario['traffic_density']}"
        f" ({cfg.scenario['traffic_mode']} mode),"
        f" horizon {cfg.scenario['horizon']} steps (~{0.1 * cfg.scenario['horizon']:.0f} s),"
        f" discrete {cfg.scenario['discrete_steering_dim']}x{cfg.scenario['discrete_throttle_dim']} actions"
    )

    history = {key: [] for key in ("return", "length", "speed", "lane_changes",
                                   "crash", "arrive", "brake", "kl", "clip_frac")}

    for update in range(1, cfg.total_updates + 1):
        # 1) collect a rollout with the current policy (in all workers)
        rollout, obs, episodes = collect_rollout(envs, model, obs, cfg)

        # 2) bootstrap the last state, then compute GAE
        with torch.no_grad():
            _, last_value = model(
                torch.as_tensor(obs, dtype=torch.float32, device=device)
            )
        adv, returns = compute_gae_and_returns(rollout, last_value.cpu().numpy(), cfg)

        # 3) several epochs of clipped updates on that rollout
        stats = ppo_update(model, optimizer, rollout, adv, returns, cfg)

        avg_ret = _mean([e["ep_r"] for e in episodes])
        avg_len = _mean([e["ep_l"] for e in episodes])
        avg_speed = _mean([e["ep_mean_speed"] for e in episodes])
        avg_lane = _mean([e["ep_lane_changes"] for e in episodes])
        avg_brake = _mean([e["ep_brake"] for e in episodes])
        crash_rate = _mean([e["ep_crash"] for e in episodes])
        arrive_rate = _mean([e["ep_arrive"] for e in episodes])

        history["return"].append(avg_ret)
        history["length"].append(avg_len)
        history["speed"].append(avg_speed)
        history["lane_changes"].append(avg_lane)
        history["crash"].append(crash_rate)
        history["arrive"].append(arrive_rate)
        history["brake"].append(avg_brake)
        history["kl"].append(stats["kl"])
        history["clip_frac"].append(stats["clip_frac"])

        print(
            f"update {update:3d} | steps {update * cfg.workers * cfg.rollout_steps:7d}"
            f" | eps {len(episodes):4d}"
            f" | return {avg_ret:6.2f} | len {avg_len:5.1f}"
            f" | speed {avg_speed:5.1f} | lane-ch {avg_lane:4.2f}"
            f" | brake {100 * avg_brake:3.0f}% | crash {100 * crash_rate:3.0f}%"
            f" | arrive {100 * arrive_rate:3.0f}%"
            f" | kl {stats['kl']:.4f} | clip {stats['clip_frac']:.3f}"
            f" | ent {stats['entropy']:.3f}",
            flush=True,
        )

    envs.close()

    torch.save(model.state_dict(), CKPT_PATH)
    print(f"  model saved to {CKPT_PATH}")
    plot_history(history, resumed=cfg.resume)
    return model


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(
        description="From-scratch PPO on a straight MetaDrive road"
    )
    parser.add_argument("--workers", type=int, default=Config.workers,
                        help="parallel environments (1 = single process)")
    parser.add_argument("--updates", type=int, default=Config.total_updates)
    parser.add_argument("--steps", type=int, default=Config.rollout_steps,
                        help="rollout size (n_steps) per worker")
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--lr", type=float, default=Config.lr)
    parser.add_argument("--gamma", type=float, default=Config.gamma)
    parser.add_argument("--ent-coef", type=float, default=Config.ent_coef)
    parser.add_argument("--device", default=Config.device,
                        help='"auto", "cpu", "cuda", or "cuda:0"')
    parser.add_argument("--eval-only", action="store_true",
                        help="skip training, load ppo_metadrive.pt and record episodes")
    parser.add_argument("--resume", action="store_true",
                        help="continue training from ppo_metadrive.pt if it exists")
    parser.add_argument("--episodes", type=int, default=3,
                        help="episodes to record / evaluate")
    parser.add_argument("--view", choices=("both", "topdown", "thirdperson"),
                        default="both",
                        help="camera view(s) to save during evaluation")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    cfg = Config(
        seed=args.seed,
        workers=args.workers,
        total_updates=args.updates,
        rollout_steps=args.steps,
        lr=args.lr,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        device=args.device,
        resume=args.resume,
    )

    if args.eval_only:
        env = make_env(cfg.scenario)
        obs_dim, n_actions = env.observation_space.shape[0], env.action_space.n
        env.close()
        device = resolve_device(cfg)
        model = make_model(cfg, obs_dim, n_actions, device)
        model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
        print(f"loaded {CKPT_PATH}")
    else:
        model = train(cfg)

    print("evaluating deterministic policy:")
    evaluate(cfg, model, episodes=args.episodes, record=not args.no_video, view=args.view)


if __name__ == "__main__":
    main()
