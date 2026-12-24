from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

OBS_DIM = 72
NUM_ACTIONS = 4


def legal_action_mask(legal_actions, num_actions=NUM_ACTIONS):
    mask = np.zeros(num_actions, dtype=np.bool_)
    for action in legal_actions:
        mask[int(action)] = True
    return mask


@dataclass
class DQNConfig:
    obs_dim: int = OBS_DIM
    num_actions: int = NUM_ACTIONS
    hidden_dims: tuple[int, ...] = (256, 256)
    lr: float = 1e-4
    gamma: float = 0.99
    batch_size: int = 128
    buffer_capacity: int = 100_000
    min_buffer_size: int = 2_000
    target_update_every: int = 2_000
    train_every: int = 4
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 150_000
    grad_clip_norm: float = 10.0
    double_dqn: bool = True
    seed: int = 1001


class QNetwork(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, num_actions=NUM_ACTIONS, hidden_dims=(256, 256)):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, num_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, obs):
        return self.net(obs)


class ReplayBuffer:
    def __init__(self, capacity, obs_dim=OBS_DIM, num_actions=NUM_ACTIONS, seed=0):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.next_legal_masks = np.zeros((self.capacity, num_actions), dtype=np.bool_)
        self.dones = np.zeros(self.capacity, dtype=np.bool_)
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    def push(self, obs, action, reward, next_obs, next_legal_mask, done):
        idx = self.ptr
        self.obs[idx] = obs
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.next_obs[idx] = next_obs
        self.next_legal_masks[idx] = next_legal_mask
        self.dones[idx] = bool(done)
        self.ptr = (idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        indices = self.rng.integers(0, self.size, size=batch_size)
        return (
            self.obs[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_obs[indices],
            self.next_legal_masks[indices],
            self.dones[indices],
        )


class DQNAgent:
    """Deep Q-Network agent with strict legal-action masking."""

    use_raw = False

    def __init__(self, config=None, device="cpu", inference_only=False):
        self.config = config if config is not None else DQNConfig()
        self.device = torch.device(device)
        self.rng = np.random.default_rng(self.config.seed)

        # Isolate weight initialization randomness per agent instance.
        init_gen = torch.Generator()
        init_gen.manual_seed(self.config.seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.seed)
            self.q_net = QNetwork(
                obs_dim=self.config.obs_dim,
                num_actions=self.config.num_actions,
                hidden_dims=self.config.hidden_dims,
            ).to(self.device)
            self.target_net = QNetwork(
                obs_dim=self.config.obs_dim,
                num_actions=self.config.num_actions,
                hidden_dims=self.config.hidden_dims,
            ).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.inference_only = inference_only
        if inference_only:
            self.q_net.eval()
            self.optimizer = None
            self.buffer = None
        else:
            self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.config.lr)
            self.buffer = ReplayBuffer(
                capacity=self.config.buffer_capacity,
                obs_dim=self.config.obs_dim,
                num_actions=self.config.num_actions,
                seed=self.config.seed + 17,
            )

        self.total_steps = 0
        self.update_steps = 0
        self.eval_epsilon = 0.0

    @property
    def epsilon(self):
        if self.inference_only:
            return self.eval_epsilon
        if self.config.epsilon_decay_steps <= 0:
            return self.config.epsilon_end
        frac = min(1.0, self.total_steps / float(self.config.epsilon_decay_steps))
        return self.config.epsilon_start + frac * (self.config.epsilon_end - self.config.epsilon_start)

    def _masked_q_values(self, obs_np, legal_actions):
        obs_tensor = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask = torch.as_tensor(
            legal_action_mask(legal_actions, self.config.num_actions),
            dtype=torch.bool,
            device=self.device,
        )
        with torch.no_grad():
            q_values = self.q_net(obs_tensor).squeeze(0)
            masked = q_values.masked_fill(~mask, float("-inf"))
        return q_values, masked

    def select_action(self, state, epsilon=0.0):
        legal_actions = tuple(int(a) for a in state["legal_actions"])
        if not legal_actions:
            raise ValueError("State has no legal actions")
        if epsilon > 0.0 and self.rng.random() < epsilon:
            return int(self.rng.choice(legal_actions)), None
        q_values, masked = self._masked_q_values(state["obs"], legal_actions)
        action = int(torch.argmax(masked).item())
        return action, q_values.cpu().numpy()

    def step(self, state):
        action, _ = self.select_action(state, epsilon=self.epsilon)
        self.total_steps += 1
        return action

    def eval_step(self, state):
        action, q_values = self.select_action(state, epsilon=self.eval_epsilon)
        info = {} if q_values is None else {"q_values": q_values}
        return action, info

    def store_transition(self, obs, action, reward, next_obs, next_legal_mask, done):
        if self.buffer is None:
            raise RuntimeError("Cannot store transitions in an inference_only agent")
        self.buffer.push(obs, action, reward, next_obs, next_legal_mask, done)

    def compute_td_targets(self, rewards, next_obs, next_legal_masks, dones):
        with torch.no_grad():
            next_q_target = self.target_net(next_obs)
            if self.config.double_dqn:
                next_q_online = self.q_net(next_obs)
                masked_online = next_q_online.masked_fill(~next_legal_masks, float("-inf"))
                best_next_actions = masked_online.argmax(dim=1, keepdim=True)
                next_max_q = next_q_target.gather(1, best_next_actions).squeeze(1)
            else:
                masked_target = next_q_target.masked_fill(~next_legal_masks, float("-inf"))
                next_max_q = masked_target.max(dim=1).values
            # Terminal transitions have no next legal actions; zero out their bootstrap term.
            next_max_q = torch.where(dones, torch.zeros_like(next_max_q), next_max_q)
            return rewards + self.config.gamma * next_max_q

    def update(self):
        if self.buffer is None or len(self.buffer) < self.config.min_buffer_size:
            return None

        obs_b, act_b, rew_b, next_obs_b, next_mask_b, done_b = self.buffer.sample(self.config.batch_size)
        obs_t = torch.as_tensor(obs_b, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act_b, dtype=torch.int64, device=self.device).unsqueeze(1)
        rew_t = torch.as_tensor(rew_b, dtype=torch.float32, device=self.device)
        next_obs_t = torch.as_tensor(next_obs_b, dtype=torch.float32, device=self.device)
        next_mask_t = torch.as_tensor(next_mask_b, dtype=torch.bool, device=self.device)
        done_t = torch.as_tensor(done_b, dtype=torch.bool, device=self.device)

        q_pred = self.q_net(obs_t).gather(1, act_t).squeeze(1)
        td_target = self.compute_td_targets(rew_t, next_obs_t, next_mask_t, done_t)

        loss = F.smooth_l1_loss(q_pred, td_target)
        self.optimizer.zero_grad()
        loss.backward()
        if self.config.grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(self.q_net.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()

        self.update_steps += 1
        if self.update_steps % self.config.target_update_every == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return float(loss.item())

    def clone_frozen(self, seed=0, eval_epsilon=0.0):
        cfg = deepcopy(self.config)
        cfg.seed = seed
        snapshot = DQNAgent(config=cfg, device=str(self.device), inference_only=True)
        snapshot.q_net.load_state_dict(deepcopy(self.q_net.state_dict()))
        snapshot.target_net.load_state_dict(snapshot.q_net.state_dict())
        snapshot.q_net.eval()
        snapshot.target_net.eval()
        snapshot.eval_epsilon = float(eval_epsilon)
        return snapshot

    def save(self, path, metadata=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(self.config),
            "q_net_state_dict": self.q_net.state_dict(),
            "target_net_state_dict": self.target_net.state_dict(),
            "total_steps": self.total_steps,
            "update_steps": self.update_steps,
            "metadata": metadata or {},
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path, device="cpu", inference_only=True, seed=0, eval_epsilon=0.0):
        payload = torch.load(path, map_location=device, weights_only=False)
        cfg_dict = dict(payload["config"])
        cfg_dict["hidden_dims"] = tuple(cfg_dict["hidden_dims"])
        cfg_dict["seed"] = seed
        config = DQNConfig(**cfg_dict)
        agent = cls(config=config, device=device, inference_only=inference_only)
        agent.q_net.load_state_dict(payload["q_net_state_dict"])
        agent.target_net.load_state_dict(payload["target_net_state_dict"])
        agent.total_steps = int(payload.get("total_steps", 0))
        agent.update_steps = int(payload.get("update_steps", 0))
        agent.eval_epsilon = float(eval_epsilon)
        if inference_only:
            agent.q_net.eval()
        return agent, payload.get("metadata", {})
