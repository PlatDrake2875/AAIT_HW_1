"""
Rollout buffer for PPO algorithm with GAE computation.
"""

import torch
import numpy as np


class RolloutBuffer:
    """
    Rollout buffer for storing trajectories and computing advantages using GAE.
    Supports dual value functions for extrinsic and intrinsic rewards (ICM).
    """

    def __init__(self, buffer_size, observation_shape, device, use_icm=False):
        """
        Args:
            buffer_size: Maximum number of timesteps to store
            observation_shape: Shape of observations (channels, height, width)
            device: PyTorch device (cpu or cuda)
            use_icm: Whether to store ICM-related data (next_obs, intrinsic rewards/values)
        """
        self.buffer_size = buffer_size
        self.observation_shape = observation_shape
        self.device = device
        self.use_icm = use_icm
        self.pos = 0
        self.full = False

        # Storage tensors
        self.observations = torch.zeros(
            (buffer_size,) + observation_shape, dtype=torch.float32
        ).to(device)
        self.actions = torch.zeros(buffer_size, dtype=torch.long).to(device)
        self.rewards = torch.zeros(buffer_size, dtype=torch.float32).to(device)
        self.values = torch.zeros(buffer_size, dtype=torch.float32).to(device)
        self.log_probs = torch.zeros(buffer_size, dtype=torch.float32).to(device)
        self.dones = torch.zeros(buffer_size, dtype=torch.float32).to(device)

        # GAE computation results
        self.advantages = torch.zeros(buffer_size, dtype=torch.float32).to(device)
        self.returns = torch.zeros(buffer_size, dtype=torch.float32).to(device)

        # ICM-specific storage
        if use_icm:
            self.next_observations = torch.zeros(
                (buffer_size,) + observation_shape, dtype=torch.float32
            ).to(device)
            self.intrinsic_rewards = torch.zeros(buffer_size, dtype=torch.float32).to(device)
            self.intrinsic_values = torch.zeros(buffer_size, dtype=torch.float32).to(device)
            self.intrinsic_advantages = torch.zeros(buffer_size, dtype=torch.float32).to(device)
            self.intrinsic_returns = torch.zeros(buffer_size, dtype=torch.float32).to(device)

    def add(self, observation, action, reward, value, log_prob, done,
            next_observation=None, intrinsic_reward=None, intrinsic_value=None):
        """
        Add a transition to the buffer.

        Args:
            observation: State observation
            action: Action taken
            reward: Extrinsic reward received
            value: Extrinsic value estimate V_ext(s)
            log_prob: Log probability of the action
            done: Episode termination flag
            next_observation: Next state (for ICM, optional)
            intrinsic_reward: Intrinsic curiosity reward (for ICM, optional)
            intrinsic_value: Intrinsic value estimate V_int(s) (for ICM, optional)
        """
        self.observations[self.pos] = observation
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.values[self.pos] = value
        self.log_probs[self.pos] = log_prob
        self.dones[self.pos] = done

        if self.use_icm:
            if next_observation is not None:
                self.next_observations[self.pos] = next_observation
            if intrinsic_reward is not None:
                self.intrinsic_rewards[self.pos] = intrinsic_reward
            if intrinsic_value is not None:
                self.intrinsic_values[self.pos] = intrinsic_value

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            self.pos = 0

    def compute_returns_and_advantages(self, last_value, gamma=0.99, gae_lambda=0.95,
                                      last_intrinsic_value=None, intrinsic_gamma=0.99,
                                      intrinsic_gae_lambda=0.95):
        """
        Compute returns and advantages using Generalized Advantage Estimation (GAE).
        Computes separately for extrinsic and intrinsic rewards when use_icm=True.

        GAE formula:
        A_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...
        where δ_t = r_t + γV(s_{t+1})(1 - done_t) - V(s_t)

        Args:
            last_value: Extrinsic value estimate for the last state (for bootstrapping)
            gamma: Discount factor for extrinsic rewards
            gae_lambda: GAE lambda parameter for extrinsic returns
            last_intrinsic_value: Intrinsic value estimate for the last state (optional, for ICM)
            intrinsic_gamma: Discount factor for intrinsic rewards
            intrinsic_gae_lambda: GAE lambda parameter for intrinsic returns
        """
        # Use only the filled part of the buffer
        buffer_len = self.buffer_size if self.full else self.pos

        # Compute extrinsic advantages
        last_gae_lam = 0
        for step in reversed(range(buffer_len)):
            if step == buffer_len - 1:
                next_non_terminal = 1.0 - self.dones[step]
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[step]
                next_value = self.values[step + 1]

            # TD error: δ_t = r_t + γV(s_{t+1})(1 - done) - V(s_t)
            delta = (
                self.rewards[step]
                + gamma * next_value * next_non_terminal
                - self.values[step]
            )

            # GAE: A_t = δ_t + (γλ)A_{t+1}(1 - done)
            last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam

        # Returns = Advantages + Values
        self.returns[:buffer_len] = self.advantages[:buffer_len] + self.values[:buffer_len]

        # Compute intrinsic advantages if using ICM
        if self.use_icm and last_intrinsic_value is not None:
            last_gae_lam_int = 0
            for step in reversed(range(buffer_len)):
                if step == buffer_len - 1:
                    # Intrinsic rewards typically don't use episode termination
                    next_non_terminal = 1.0
                    next_int_value = last_intrinsic_value
                else:
                    next_non_terminal = 1.0  # Intrinsic motivation is non-episodic
                    next_int_value = self.intrinsic_values[step + 1]

                # TD error for intrinsic rewards
                delta_int = (
                    self.intrinsic_rewards[step]
                    + intrinsic_gamma * next_int_value * next_non_terminal
                    - self.intrinsic_values[step]
                )

                # GAE for intrinsic returns
                last_gae_lam_int = (
                    delta_int
                    + intrinsic_gamma * intrinsic_gae_lambda * next_non_terminal * last_gae_lam_int
                )
                self.intrinsic_advantages[step] = last_gae_lam_int

            # Intrinsic returns = Intrinsic advantages + Intrinsic values
            self.intrinsic_returns[:buffer_len] = (
                self.intrinsic_advantages[:buffer_len] + self.intrinsic_values[:buffer_len]
            )

    def get(self, batch_size=None):
        """
        Get all data from the buffer as a generator that yields minibatches.

        Args:
            batch_size: Size of minibatches. If None, return all data at once.

        Yields:
            Dictionary containing minibatches of:
                - observations
                - actions
                - log_probs
                - advantages (extrinsic)
                - returns (extrinsic)
                - values (extrinsic)
                - next_observations (if ICM)
                - intrinsic_advantages (if ICM)
                - intrinsic_returns (if ICM)
                - intrinsic_values (if ICM)
        """
        buffer_len = self.buffer_size if self.full else self.pos

        indices = torch.randperm(buffer_len, device=self.device)

        if batch_size is None:
            batch_size = buffer_len

        # Generate minibatches
        start_idx = 0
        while start_idx < buffer_len:
            end_idx = min(start_idx + batch_size, buffer_len)
            batch_indices = indices[start_idx:end_idx]

            batch_data = {
                "observations": self.observations[batch_indices],
                "actions": self.actions[batch_indices],
                "log_probs": self.log_probs[batch_indices],
                "advantages": self.advantages[batch_indices],
                "returns": self.returns[batch_indices],
                "values": self.values[batch_indices],
            }

            # Add ICM-specific data if available
            if self.use_icm:
                batch_data.update({
                    "next_observations": self.next_observations[batch_indices],
                    "intrinsic_advantages": self.intrinsic_advantages[batch_indices],
                    "intrinsic_returns": self.intrinsic_returns[batch_indices],
                    "intrinsic_values": self.intrinsic_values[batch_indices],
                })

            yield batch_data

            start_idx = end_idx

    def clear(self):
        """
        Reset the buffer.
        """
        self.pos = 0
        self.full = False

    def __len__(self):
        """
        Return the current size of the buffer.
        """
        return self.buffer_size if self.full else self.pos
