"""
From-scratch PPO on highway-fast-v0, tuned so the ego actually drives.

Companion to sb3_highway_dqn.ipynb: same environment, same network width
(net_arch=[256, 256]), but the PPO algorithm is written by hand so every stage
is visible:

    rollout collection -> GAE (with proper time-limit bootstrapping)
                       -> clipped surrogate update -> deterministic testing

The scenario differs from the env defaults on purpose. With the default
highway-fast-v0 config (3 lanes, 20 cars, 30 s episodes, right-lane bonus,
speed reward range [20, 30]) PPO converges to a "brake to 20 m/s and follow"
policy: 0 lane changes, ~20 m/s, ~0.73 of the max per-step reward. See
`Config.scenario` for what is changed and why.

Training runs `--workers` copies of the env in parallel processes
(gymnasium.vector.AsyncVectorEnv) because the pure-Python highway simulation
only runs at ~60 steps/s per process.

Usage:
    python ppo_example.py                      # train, plot, record episodes
    python ppo_example.py --workers 1 --updates 3   # quick smoke test
    python ppo_example.py --eval-only           # load ppo_highway.pt and record

Outputs:
    ppo_highway.pt              trained weights
    ppo_highway_returns.png     learning curves (return, speed, lane changes)
    videos/ppo_highway_ep*.gif  deterministic test episodes
"""

from __future__ import annotations

import argparse
import functools
from dataclasses import dataclass, field
from pathlib import Path

import gymnasium as gym
import highway_env
import matplotlib

matplotlib.use("Agg")  # write plots to a file, no GUI needed
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.distributions import Categorical

gym.register_envs(highway_env)  # same as in the notebook: exposes highway-* ids

# DiscreteMetaAction mapping, used for logging / metrics
ACTION_NAMES = {0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT", 3: "FASTER", 4: "SLOWER"}
FASTER = 3

# Cruising speeds for the other vehicles, per lane.
# Lane 0 is the LEFTMOST lane, lane 2 the rightmost one. Slow traffic lives on
# the right, fast traffic on the left: this is what makes "keep left and
# overtake" (or "move right after passing") worth doing, and avoids the
# homogeneous 21-24 m/s traffic of the default config where there is nothing
# to overtake.
LANE_SPEED_RANGES = {0: (22.0, 30.0), 1: (16.0, 26.0), 2: (10.0, 20.0)}


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    env_id: str = "highway-fast-v0"
    seed: int = 0

    # --- scenario ---------------------------------------------------------- #
    # env defaults: high_speed_reward 0.4, right_lane_reward 0.1,
    # reward_speed_range [20, 30], duration 30, vehicles_count 20.
    # At exactly 20 m/s (the slowest discrete action) the speed term is 0 but
    # the right-lane bonus alone is worth 0.73 of the max per-step reward, so
    # "brake and follow" is a stable, reward-rich optimum. The overrides below
    # (a) make speed the dominant term, (b) remove the free plateau at 20 m/s,
    # (c) give overtakes time to pay off, and (d) spread traffic speeds across
    # lanes so there is always something worth overtaking.
    scenario: dict = field(
        default_factory=lambda: {
            "duration": 60,                       # 30 -> 60 s per episode
            "vehicles_count": 20,                 # same count, mixed speeds
            "vehicles_density": 1.0,
            "ego_spacing": 2.5,                   # a bit of room at spawn
            "initial_lane_id": 0,                 # 0 = leftmost lane
            "high_speed_reward": 1.0,             # 0.4 -> 1.0
            "right_lane_reward": 0.0,             # 0.1 -> 0.0
            "reward_speed_range": [10.0, 30.0],   # [20, 30] -> [10, 30]
            "lane_change_reward": 0.0,
            "collision_reward": -1.0,
            # With normalize_reward=True every non-crashing step is mapped to
            # at least 1/(1+high_speed_reward) of the max reward, i.e. crawling
            # at 10 m/s would still collect 0.5 of the max reward per step.
            # Disabling it makes the reward literal: r = speed_fraction - crash,
            # so standing still earns nothing and speed must be earned.
            "normalize_reward": False,
            # The ego has NO collision avoidance (pure speed controller), and
            # the default speed set stops at 20 m/s, so a slow truck ahead is
            # an unavoidable crash. Finer speed levels let the policy slow down
            # before deciding to pass - at a reward cost (no speed reward at
            # 10 m/s vs 1.0 per step at 30 m/s).
            "action": {
                "type": "DiscreteMetaAction",
                "target_speeds": [10.0, 15.0, 20.0, 25.0, 30.0],
            },
        }
    )
    truck_prob: float = 0.05                  # fraction of "slow trucks"
    truck_speed: tuple = (8.0, 12.0)          # their cruising speed [m/s]

    # --- training ---------------------------------------------------------- #
    workers: int = 6                          # parallel envs (processes)
    total_updates: int = 100
    rollout_steps: int = 1024                 # per worker -> 6144 samples/update
    epochs: int = 10                          # passes over each rollout
    batch_size: int = 256

    # PPO hyper-parameters (SB3's PPO defaults unless noted)
    gamma: float = 0.9                        # 0.99 -> 0.9: shorter horizon
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    vf_coef: float = 0.5
    ent_coef: float = 0.03                    # SB3 uses 0.0; we need exploration
    max_grad_norm: float = 0.5

    # Network: one shared trunk + separate heads, width 256 like net_arch=[256, 256]
    hidden: int = 256
    device: str = "cpu"
    resume: bool = False


# --------------------------------------------------------------------------- #
# Environment wrappers
# --------------------------------------------------------------------------- #
class SpeedHeterogeneity(gym.Wrapper):
    """Give every non-ego vehicle its own cruising speed.

    The default env spawns all traffic at 0.7-0.8 * speed_limit (21-24 m/s),
    i.e. barely faster than the ego's slowest action. With that distribution
    there is nothing worth overtaking. Here each vehicle gets a lane-dependent
    target speed (slow on the right, fast on the left) and a few vehicles
    become very slow "trucks", so staying in a lane and following is no longer
    a cheap way to keep the speed reward.
    """

    def __init__(self, env, lane_speed_ranges=None, truck_prob=0.0, truck_speed=(8.0, 12.0)):
        super().__init__(env)
        self.lane_speed_ranges = lane_speed_ranges or LANE_SPEED_RANGES
        self.truck_prob = truck_prob
        self.truck_speed = truck_speed

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        base = self.env.unwrapped
        rng = base.np_random
        ego = base.vehicle

        for vehicle in base.road.vehicles:
            if vehicle is ego:
                continue
            if rng.random() < self.truck_prob:
                target = rng.uniform(*self.truck_speed)
            else:
                lane = int(vehicle.lane_index[2])
                low, high = self.lane_speed_ranges[lane]
                target = rng.uniform(low, high)
            vehicle.target_speed = float(target)
            # make slow vehicles slow immediately (0.7-0.8*limit at spawn)
            vehicle.speed = min(vehicle.speed, max(target, 5.0))

        return obs, info


class EpisodeMetrics(gym.Wrapper):
    """Accumulate per-episode driving metrics and report them in `info` when
    the episode ends (used by both training logs and evaluation)."""

    KEYS = ("ep_r", "ep_l", "ep_lane_changes", "ep_mean_speed", "ep_faster", "ep_crash")

    def __init__(self, env):
        super().__init__(env)
        self._reset_stats()

    def _reset_stats(self):
        self.ep_r = 0.0
        self.ep_l = 0
        self.lane_changes = 0
        self.speed_sum = 0.0
        self.n_faster = 0
        self.prev_lane = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._reset_stats()
        self.prev_lane = int(self.env.unwrapped.vehicle.lane_index[2])
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        vehicle = self.env.unwrapped.vehicle
        lane = int(vehicle.lane_index[2])
        if self.prev_lane is not None and lane != self.prev_lane:
            self.lane_changes += 1
        self.prev_lane = lane

        self.ep_r += float(reward)
        self.ep_l += 1
        self.speed_sum += float(vehicle.speed)
        self.n_faster += int(int(action) == FASTER)

        if terminated or truncated:
            info = {
                **info,
                "ep_r": self.ep_r,
                "ep_l": self.ep_l,
                "ep_lane_changes": self.lane_changes,
                "ep_mean_speed": self.speed_sum / max(self.ep_l, 1),
                "ep_faster": self.n_faster / max(self.ep_l, 1),
                "ep_crash": float(terminated),
            }
        return obs, reward, terminated, truncated, info


def make_env(env_id, scenario, truck_prob, truck_speed, render_mode=None):
    """Factory used both for training workers and for evaluation.

    Must stay picklable (module-level, plain arguments) because gymnasium's
    AsyncVectorEnv starts workers with the `spawn` start method on macOS.
    """
    env = gym.make(env_id, config=scenario, render_mode=render_mode)
    env = SpeedHeterogeneity(env, LANE_SPEED_RANGES, truck_prob, truck_speed)
    env = EpisodeMetrics(env)
    env = gym.wrappers.FlattenObservation(env)  # (5, 5) kinematics -> 25 floats
    return env


def make_vec_env(cfg: Config):
    env_fns = [
        functools.partial(
            make_env, cfg.env_id, cfg.scenario, cfg.truck_prob, cfg.truck_speed
        )
        for _ in range(cfg.workers)
    ]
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


def make_model(cfg: Config, obs_dim: int, n_actions: int) -> ActorCritic:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    return ActorCritic(obs_dim, n_actions, cfg.hidden).to(cfg.device)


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
            obs_t = torch.as_tensor(obs, dtype=torch.float32)
            dist, value = model(obs_t)
            action = dist.sample()

            next_obs, rewards, terminated, truncated, infos = envs.step(
                action.numpy()
            )

            obs_buf[t] = obs
            act_buf[t] = action.numpy()
            logp_buf[t] = dist.log_prob(action).numpy()
            rew_buf[t] = rewards
            val_buf[t] = value.numpy()
            term_buf[t] = terminated
            trunc_buf[t] = truncated

            if np.any(truncated):
                # The episode was cut short by the time limit: estimate
                # V(final_obs) so the last step is bootstrapped instead of
                # being treated as a real terminal state.
                final_obs = infos["final_obs"]
                idx = np.flatnonzero(truncated)
                batch = torch.as_tensor(
                    np.stack([final_obs[i] for i in idx]), dtype=torch.float32
                )
                _, v_final = model(batch)
                boot_buf[t, idx] = v_final.numpy()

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
    obs = torch.as_tensor(rollout["obs"]).reshape(T * N, -1)
    act = torch.as_tensor(rollout["act"]).reshape(T * N)
    old_logp = torch.as_tensor(rollout["logp"]).reshape(T * N)

    # Normalize once over the whole batch (more stable than per minibatch)
    adv = torch.as_tensor(adv.reshape(T * N))
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    returns = torch.as_tensor(returns.reshape(T * N))

    n = T * N
    sums = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0,
            "clip_frac": 0.0}
    n_batches = 0

    for _ in range(cfg.epochs):
        idx = torch.randperm(n)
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
                sums["policy_loss"] += float(policy_loss)
                sums["value_loss"] += float(value_loss)
                sums["entropy"] += float(entropy)
                sums["kl"] += float((old_logp[b] - new_logp).mean())
                sums["clip_frac"] += float(
                    ((ratio - 1).abs() > cfg.clip_eps).float().mean()
                )
            n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in sums.items()}


# --------------------------------------------------------------------------- #
# Stage 4: deterministic testing + video recording (like the notebook's
# record_videos / show_videos cells)
# --------------------------------------------------------------------------- #
def evaluate(cfg: Config, model, episodes: int = 3, record: bool = True):
    env = make_env(
        cfg.env_id, cfg.scenario, cfg.truck_prob, cfg.truck_speed,
        render_mode="rgb_array" if record else None,
    )
    out_path = Path("videos")
    if record:
        out_path.mkdir(exist_ok=True)

    results = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=cfg.seed + 1000 + ep)  # fresh scenario per episode
        frames, done = [], False

        while not done:
            if record:
                frame = env.render()
                if frame is not None:
                    frames.append(np.asarray(frame))
            with torch.no_grad():
                action, _, _ = model.act(
                    torch.as_tensor(obs, dtype=torch.float32), deterministic=True
                )
            obs, _, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated

        metrics = {k: info[k] for k in EpisodeMetrics.KEYS if k in info}
        results.append(metrics)
        print(
            f"  episode {ep + 1}: return {metrics['ep_r']:6.2f}"
            f" | {metrics['ep_l']:3.0f} steps"
            f" | lane changes {metrics['ep_lane_changes']:2.0f}"
            f" | speed {metrics['ep_mean_speed']:4.1f} m/s"
            f" | FASTER {100 * metrics['ep_faster']:4.0f}%"
            f" | {'CRASH' if metrics['ep_crash'] else 'safe'}"
        )

        if record and frames:
            gif = out_path / f"ppo_highway_ep{ep}.gif"
            images = [Image.fromarray(f) for f in frames]
            # 600 ms/frame (3x slower than the original 200 ms) so the
            # episode plays at a comfortable speed instead of looking sped up.
            images[0].save(
                gif, save_all=True, append_images=images[1:], duration=600, loop=0
            )

    env.close()

    if results:
        print(
            f"  summary: return {np.mean([r['ep_r'] for r in results]):.2f}"
            f" | speed {np.mean([r['ep_mean_speed'] for r in results]):.1f} m/s"
            f" | lane changes {np.mean([r['ep_lane_changes'] for r in results]):.2f}/episode"
            f" | crash rate {100 * np.mean([r['ep_crash'] for r in results]):.0f}%"
        )
    return results


def plot_history(history, path: str = "ppo_highway_returns.png", resumed: bool = False):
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
    title = "PPO on highway-fast-v0 (overtaking scenario)"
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
    obs, _ = envs.reset(seed=cfg.seed)
    obs_dim, n_actions = obs.shape[1], envs.single_action_space.n

    model = make_model(cfg, obs_dim, n_actions)
    if cfg.resume and Path("ppo_highway.pt").exists():
        model.load_state_dict(torch.load("ppo_highway.pt", map_location=cfg.device))
        print("resumed from ppo_highway.pt")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"{cfg.env_id} | {cfg.workers} workers x {cfg.rollout_steps} steps"
        f" = {cfg.workers * cfg.rollout_steps} samples/update"
        f" | obs {obs_dim} | actions {n_actions} | {n_params:,} parameters"
    )
    print(
        f"scenario: duration {cfg.scenario['duration']}s,"
        f" {cfg.scenario['vehicles_count']} vehicles,"
        f" high_speed_reward {cfg.scenario['high_speed_reward']},"
        f" right_lane_reward {cfg.scenario['right_lane_reward']},"
        f" speed range {cfg.scenario['reward_speed_range']}"
    )

    history = {key: [] for key in ("return", "length", "speed", "lane_changes",
                                   "faster", "crash", "kl", "clip_frac")}

    for update in range(1, cfg.total_updates + 1):
        # 1) collect a rollout with the current policy (in all workers)
        rollout, obs, episodes = collect_rollout(envs, model, obs, cfg)

        # 2) bootstrap the last state, then compute GAE
        with torch.no_grad():
            _, last_value = model(torch.as_tensor(obs, dtype=torch.float32))
        adv, returns = compute_gae_and_returns(rollout, last_value.numpy(), cfg)

        # 3) several epochs of clipped updates on that rollout
        stats = ppo_update(model, optimizer, rollout, adv, returns, cfg)

        avg_ret = _mean([e["ep_r"] for e in episodes])
        avg_len = _mean([e["ep_l"] for e in episodes])
        avg_speed = _mean([e["ep_mean_speed"] for e in episodes])
        avg_lane = _mean([e["ep_lane_changes"] for e in episodes])
        avg_faster = _mean([e["ep_faster"] for e in episodes])
        crash_rate = _mean([e["ep_crash"] for e in episodes])

        history["return"].append(avg_ret)
        history["length"].append(avg_len)
        history["speed"].append(avg_speed)
        history["lane_changes"].append(avg_lane)
        history["faster"].append(avg_faster)
        history["crash"].append(crash_rate)
        history["kl"].append(stats["kl"])
        history["clip_frac"].append(stats["clip_frac"])

        print(
            f"update {update:3d} | steps {update * cfg.workers * cfg.rollout_steps:7d}"
            f" | eps {len(episodes):4d}"
            f" | return {avg_ret:6.2f} | len {avg_len:5.1f}"
            f" | speed {avg_speed:5.1f} | lane-ch {avg_lane:4.2f}"
            f" | FASTER {100 * avg_faster:3.0f}% | crash {100 * crash_rate:3.0f}%"
            f" | kl {stats['kl']:.4f} | clip {stats['clip_frac']:.3f}"
            f" | ent {stats['entropy']:.3f}",
            flush=True,
        )

    envs.close()

    torch.save(model.state_dict(), "ppo_highway.pt")
    print("  model saved to ppo_highway.pt")
    plot_history(history, resumed=cfg.resume)
    return model


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="From-scratch PPO on highway-fast-v0")
    parser.add_argument("--env", default=Config.env_id, help="gymnasium env id")
    parser.add_argument("--workers", type=int, default=Config.workers,
                        help="parallel environments (1 = single process)")
    parser.add_argument("--updates", type=int, default=Config.total_updates)
    parser.add_argument("--steps", type=int, default=Config.rollout_steps,
                        help="rollout size (n_steps) per worker")
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--lr", type=float, default=Config.lr)
    parser.add_argument("--gamma", type=float, default=Config.gamma)
    parser.add_argument("--ent-coef", type=float, default=Config.ent_coef)
    parser.add_argument("--eval-only", action="store_true",
                        help="skip training, load ppo_highway.pt and record episodes")
    parser.add_argument("--resume", action="store_true",
                        help="continue training from ppo_highway.pt if it exists")
    parser.add_argument("--episodes", type=int, default=3,
                        help="episodes to record / evaluate")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    cfg = Config(
        env_id=args.env,
        seed=args.seed,
        workers=args.workers,
        total_updates=args.updates,
        rollout_steps=args.steps,
        lr=args.lr,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        resume=args.resume,
    )

    if args.eval_only:
        env = make_env(cfg.env_id, cfg.scenario, cfg.truck_prob, cfg.truck_speed)
        obs, _ = env.reset(seed=cfg.seed)
        model = make_model(cfg, obs.shape[0], env.action_space.n)
        model.load_state_dict(torch.load("ppo_highway.pt", map_location=cfg.device))
        env.close()
        print("loaded ppo_highway.pt")
    else:
        model = train(cfg)

    print("evaluating deterministic policy:")
    evaluate(cfg, model, episodes=args.episodes, record=not args.no_video)


if __name__ == "__main__":
    main()
