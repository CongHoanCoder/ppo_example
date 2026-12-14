import gymnasium as gym
import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, n_actions),          # action logits
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),                  # state value
        )

    def forward(self, obs):
        return Categorical(logits=self.actor(obs)), self.critic(obs).squeeze(-1)


# Hyperparameters
gamma, lam = 0.99, 0.95        # discount, GAE lambda
clip_eps = 0.2                 # PPO clip range
lr = 3e-4
rollout_steps = 2048           # steps collected per update
epochs, batch_size = 10, 64    # optimization passes per rollout
vf_coef, ent_coef = 0.5, 0.01
total_updates = 50

env = gym.make("CartPole-v1")
obs_dim = env.observation_space.shape[0]
n_actions = env.action_space.n

model = ActorCritic(obs_dim, n_actions)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

obs, _ = env.reset(seed=0)
ep_return, ep_returns = 0.0, []

for update in range(total_updates):
    # 1. Collect a rollout with the current policy
    obs_buf = torch.zeros(rollout_steps, obs_dim)
    act_buf = torch.zeros(rollout_steps, dtype=torch.long)
    logp_buf = torch.zeros(rollout_steps)
    rew_buf = torch.zeros(rollout_steps)
    done_buf = torch.zeros(rollout_steps)
    val_buf = torch.zeros(rollout_steps)

    for t in range(rollout_steps):
        obs_t = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            dist, value = model(obs_t)
            action = dist.sample()

        next_obs, reward, terminated, truncated, _ = env.step(action.item())
        done = terminated or truncated

        obs_buf[t] = obs_t
        act_buf[t] = action
        logp_buf[t] = dist.log_prob(action)
        rew_buf[t] = reward
        done_buf[t] = float(done)
        val_buf[t] = value

        obs = next_obs
        ep_return += reward
        if done:
            ep_returns.append(ep_return)
            ep_return = 0.0
            obs, _ = env.reset()

    # 2. Compute advantages with GAE
    with torch.no_grad():
        _, last_val = model(torch.as_tensor(obs, dtype=torch.float32))

    adv = torch.zeros(rollout_steps)
    gae = 0.0
    for t in reversed(range(rollout_steps)):
        next_val = last_val if t == rollout_steps - 1 else val_buf[t + 1]
        nonterminal = 1.0 - done_buf[t]
        delta = rew_buf[t] + gamma * next_val * nonterminal - val_buf[t]
        gae = delta + gamma * lam * nonterminal * gae
        adv[t] = gae
    returns = adv + val_buf   # targets for the critic

    # 3. Optimize the clipped objective for several epochs
    for _ in range(epochs):
        idx = torch.randperm(rollout_steps)
        for start in range(0, rollout_steps, batch_size):
            b = idx[start:start + batch_size]

            dist, value = model(obs_buf[b])
            new_logp = dist.log_prob(act_buf[b])
            ratio = (new_logp - logp_buf[b]).exp()      # pi_new / pi_old

            a = adv[b]
            a = (a - a.mean()) / (a.std() + 1e-8)       # normalize advantages

            policy_loss = -torch.min(
                ratio * a,
                torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * a,
            ).mean()
            value_loss = (returns[b] - value).pow(2).mean()
            entropy = dist.entropy().mean()

            loss = policy_loss + vf_coef * value_loss - ent_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

    recent = ep_returns[-20:]
    avg = sum(recent) / max(len(recent), 1)
    print(f"update {update + 1:3d} | avg return (last 20 episodes): {avg:.1f}")
