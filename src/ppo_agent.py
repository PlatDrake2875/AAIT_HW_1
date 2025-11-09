"""
PPO (Proximal Policy Optimization) Agent implementation with optional prioritized experience replay.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from pathlib import Path

from src.networks import ActorCritic, ICMModule
from src.buffer import RolloutBuffer
from src.prioritized_replay_buffer import PrioritizedReplayBuffer
from src.see_module import SEEModule


class PPOAgent:
    """
    PPO Agent with clipped objective, value loss, and entropy bonus.
    """

    def __init__(
        self,
        observation_shape,
        num_actions,
        device,
        learning_rate=2.5e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        clip_range_vf=None,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        n_steps=128,
        n_epochs=4,
        batch_size=256,
        normalize_advantage=True,
        # Replay parameters
        use_replay=False,
        replay_buffer_size=30,
        replay_ratio=0.25,
        priority_alpha=0.6,
        priority_beta_start=0.4,
        priority_beta_end=1.0,
        priority_beta_anneal_steps=100000,
        priority_metric='mean_gae',
        max_importance_ratio=2.0,
        # Attention parameters
        use_attention=False,
        attention_heads=1,
        attention_key_channels=None,
        # ICM parameters
        use_icm=False,
        icm_forward_coef=0.2,
        icm_inverse_coef=0.8,
        intrinsic_reward_coef=0.01,
        intrinsic_gamma=0.99,
        intrinsic_gae_lambda=0.95,
        # SEE (Stable Error-seeking Exploration) parameters
        use_see=False,
        see_probe_states=16,
        see_mixing_lambda=0.5,
        see_temperature=1.0,
        see_learning_rate=2.5e-4,
    ):
        """
        Args:
            observation_shape: Shape of observations (channels, height, width)
            num_actions: Number of discrete actions
            device: PyTorch device (cpu or cuda)
            learning_rate: Learning rate for Adam optimizer
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            clip_range: PPO clipping parameter epsilon
            clip_range_vf: Value function clipping (None to disable)
            ent_coef: Entropy loss coefficient
            vf_coef: Value loss coefficient
            max_grad_norm: Maximum gradient norm for clipping
            n_steps: Number of steps per rollout
            n_epochs: Number of epochs per update
            batch_size: Minibatch size for updates
            normalize_advantage: Whether to normalize advantages
            use_replay: Enable prioritized experience replay
            replay_buffer_size: Maximum number of trajectories to store
            replay_ratio: Fraction of replay training vs on-policy
            priority_alpha: Prioritization exponent (0=uniform, 1=full)
            priority_beta_start: Initial importance sampling correction
            priority_beta_end: Final importance sampling correction
            priority_beta_anneal_steps: Steps to anneal beta
            priority_metric: How to compute priority ('mean_gae', 'max_gae', 'max_td', 'reward')
            max_importance_ratio: Maximum importance sampling ratio for off-policy corrections
            use_attention: Enable spatial self-attention in the network
            attention_heads: Number of attention heads
            attention_key_channels: Dimension for Q,K projections in attention
            use_icm: Enable Intrinsic Curiosity Module for exploration
            icm_forward_coef: Weight for forward model loss
            icm_inverse_coef: Weight for inverse model loss
            intrinsic_reward_coef: Scaling factor for intrinsic rewards
            intrinsic_gamma: Discount factor for intrinsic rewards
            intrinsic_gae_lambda: GAE lambda for intrinsic returns
            use_see: Enable SEE (Stable Error-seeking Exploration)
            see_probe_states: Number of probe states for fingerprinting
            see_mixing_lambda: Weight for policy mixing (1=pure exploration, 0=pure exploitation)
            see_temperature: Temperature for Boltzmann policy mixing
            see_learning_rate: Learning rate for exploration network
        """
        self.observation_shape = observation_shape
        self.num_actions = num_actions
        self.device = device

        # Hyperparameters
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.clip_range_vf = clip_range_vf
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.n_steps = n_steps
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.normalize_advantage = normalize_advantage

        # Replay parameters
        self.use_replay = use_replay
        self.replay_ratio = replay_ratio
        self.priority_metric = priority_metric
        self.max_importance_ratio = max_importance_ratio

        # ICM parameters
        self.use_icm = use_icm
        self.icm_forward_coef = icm_forward_coef
        self.icm_inverse_coef = icm_inverse_coef
        self.intrinsic_reward_coef = intrinsic_reward_coef
        self.intrinsic_gamma = intrinsic_gamma
        self.intrinsic_gae_lambda = intrinsic_gae_lambda

        # SEE parameters
        self.use_see = use_see
        self.see_probe_states = see_probe_states
        self.see_mixing_lambda = see_mixing_lambda
        self.see_temperature = see_temperature
        self.see_learning_rate = see_learning_rate

        # Initialize network and optimizer
        self.policy = ActorCritic(
            observation_shape,
            num_actions,
            use_attention=use_attention,
            attention_heads=attention_heads,
            attention_key_channels=attention_key_channels,
            use_dual_critics=use_icm  # Use dual value heads when ICM is enabled
        ).to(device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate, eps=1e-5)

        # Initialize ICM module if enabled
        self.icm_module = None
        self.icm_optimizer = None
        if use_icm:
            self.icm_module = ICMModule(observation_shape, num_actions).to(device)
            self.icm_optimizer = optim.Adam(self.icm_module.parameters(), lr=learning_rate, eps=1e-5)

        # Initialize SEE module if enabled
        self.see_module = None
        self.see_optimizer = None
        if use_see:
            self.see_module = SEEModule(
                observation_shape=observation_shape,
                num_actions=num_actions,
                device=device,
                n_probe_states=see_probe_states,
                mixing_lambda=see_mixing_lambda,
                temperature=see_temperature,
                gamma=gamma,
                use_attention=use_attention,
                attention_heads=attention_heads,
                attention_key_channels=attention_key_channels,
            )
            # Optimizer for exploration network
            self.see_optimizer = optim.Adam(
                self.see_module.exploration_network.parameters(),
                lr=see_learning_rate,
                eps=1e-5
            )

        # Rollout buffer (needs next_observations for ICM or SEE)
        self.buffer = RolloutBuffer(n_steps, observation_shape, device, use_icm=(use_icm or use_see))

        # Initialize replay buffer if enabled
        self.replay_buffer = None
        if use_replay:
            self.replay_buffer = PrioritizedReplayBuffer(
                max_trajectories=replay_buffer_size,
                observation_shape=observation_shape,
                device=device,
                alpha=priority_alpha,
                beta_start=priority_beta_start,
                beta_end=priority_beta_end,
                beta_anneal_steps=priority_beta_anneal_steps,
            )
            self.replay_steps = 0  # Track steps for beta annealing

        # Training statistics
        self.training_stats = {
            "policy_loss": [],
            "value_loss": [],
            "entropy_loss": [],
            "total_loss": [],
            "clip_fraction": [],
            "approx_kl": [],
            "explained_variance": [],
        }

        # Add ICM statistics if enabled
        if use_icm:
            self.training_stats.update({
                "intrinsic_value_loss": [],
                "icm_forward_loss": [],
                "icm_inverse_loss": [],
                "intrinsic_reward_mean": [],
                "intrinsic_reward_std": [],
                "explained_variance_intrinsic": [],
            })

        # Add SEE statistics if enabled
        if use_see:
            self.training_stats.update({
                "see_exploration_loss": [],
                "see_policy_entropy": [],
                "exploration_reward_mean": [],
                "exploration_reward_std": [],
                "policy_mixing_rate": [],  # Fraction of exploration actions taken
            })

    def act(self, observation, deterministic=False):
        """
        Select an action given an observation.

        Args:
            observation: Current observation
            deterministic: If True, select argmax action (for evaluation)

        Returns:
            action: Selected action (numpy int)
            value: Extrinsic value estimate (or tuple of (ext, int) values if ICM)
            log_prob: Log probability of action
        """
        with torch.no_grad():
            if isinstance(observation, torch.Tensor):
                obs_tensor = observation.unsqueeze(0)
            else:
                obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)

            # Get exploitation action and value
            action, log_prob, _, value = self.policy.get_action_and_value(
                obs_tensor, deterministic=deterministic
            )

            # If SEE is enabled and not deterministic, mix with exploration policy
            if self.use_see and not deterministic and self.see_module is not None:
                # Get exploitation Q-values and logits
                exploitation_logits, _ = self.policy.forward(obs_tensor)
                exploitation_q_values = self.policy.get_q_values(obs_tensor)

                # Get fingerprint from exploitation network
                fingerprint = self.see_module.fingerprinting.forward(self.policy)

                # Get exploration action and Q-values
                exploration_logits, exploration_q_values = self.see_module.exploration_network.forward(
                    obs_tensor, fingerprint
                )

                # Mix policies
                mixed_action, mixed_log_prob = self.see_module.mix_policies(
                    exploitation_logits, exploration_logits,
                    exploitation_q_values, exploration_q_values,
                    obs_tensor
                )

                action = mixed_action
                log_prob = mixed_log_prob

        if self.use_icm:
            # value is a tuple (extrinsic_value, intrinsic_value)
            ext_value, int_value = value
            return action.item(), (ext_value.item(), int_value.item()), log_prob.item()
        else:
            return action.item(), value.item(), log_prob.item()

    def store_transition(self, observation, action, reward, value, log_prob, done,
                        next_observation=None):
        """
        Store a transition in the rollout buffer.

        Args:
            observation: State observation
            action: Action taken
            reward: Extrinsic reward received
            value: Value estimate V_ext(s) or tuple (V_ext(s), V_int(s)) if ICM
            log_prob: Log probability of the action
            done: Episode termination flag
            next_observation: Next state (required for ICM, optional otherwise)
        """
        if isinstance(observation, torch.Tensor):
            obs_tensor = observation
        else:
            obs_tensor = torch.FloatTensor(observation).to(self.device)

        # Handle dual value functions for ICM
        if self.use_icm:
            if isinstance(value, tuple):
                ext_value, int_value = value
            else:
                ext_value = value
                int_value = 0.0

            # Process next observation for ICM
            if next_observation is not None:
                if isinstance(next_observation, torch.Tensor):
                    next_obs_tensor = next_observation
                else:
                    next_obs_tensor = torch.FloatTensor(next_observation).to(self.device)
            else:
                next_obs_tensor = None

            # ICM intrinsic reward will be computed later in update()
            # For now, store placeholder
            self.buffer.add(obs_tensor, action, reward, ext_value, log_prob, done,
                          next_observation=next_obs_tensor, intrinsic_reward=0.0,
                          intrinsic_value=int_value)
        else:
            self.buffer.add(obs_tensor, action, reward, value, log_prob, done)

    def _compute_intrinsic_rewards(self):
        """
        Compute intrinsic rewards for the entire rollout using ICM forward prediction error.

        Returns:
            Intrinsic rewards tensor
        """
        if not self.use_icm or self.icm_module is None:
            return None

        buffer_len = len(self.buffer)
        if buffer_len == 0:
            return None

        with torch.no_grad():
            # Get observations, next observations, and actions
            observations = self.buffer.observations[:buffer_len]
            next_observations = self.buffer.next_observations[:buffer_len]
            actions = self.buffer.actions[:buffer_len]

            # Compute intrinsic rewards
            intrinsic_rewards = self.icm_module.compute_intrinsic_reward(
                observations, next_observations, actions
            )

            # Scale intrinsic rewards
            intrinsic_rewards = intrinsic_rewards * self.intrinsic_reward_coef

        return intrinsic_rewards

    def _train_icm(self):
        """
        Train the ICM module on the current rollout.

        Returns:
            Dictionary of ICM training statistics
        """
        if not self.use_icm or self.icm_module is None:
            return {}

        buffer_len = len(self.buffer)
        if buffer_len == 0:
            return {}

        # Get data from buffer
        observations = self.buffer.observations[:buffer_len]
        next_observations = self.buffer.next_observations[:buffer_len]
        actions = self.buffer.actions[:buffer_len]

        # Forward pass through ICM
        forward_loss, inverse_loss, _ = self.icm_module(observations, next_observations, actions)

        # Combine losses
        icm_loss = (
            self.icm_forward_coef * forward_loss.mean()
            + self.icm_inverse_coef * inverse_loss.mean()
        )

        # Optimization step
        self.icm_optimizer.zero_grad()
        icm_loss.backward()
        nn.utils.clip_grad_norm_(self.icm_module.parameters(), self.max_grad_norm)
        self.icm_optimizer.step()

        return {
            "icm_forward_loss": forward_loss.mean().item(),
            "icm_inverse_loss": inverse_loss.mean().item(),
        }

    def _train_see(self):
        """
        Train the SEE exploration module on the current rollout.

        Trains the exploration network to maximize |TD-error| using the maximum update.

        Returns:
            Dictionary of SEE training statistics
        """
        if not self.use_see or self.see_module is None:
            return {}

        buffer_len = len(self.buffer)
        if buffer_len == 0:
            return {}

        # Get data from buffer
        observations = self.buffer.observations[:buffer_len]
        next_observations = self.buffer.next_observations[:buffer_len] if hasattr(self.buffer, 'next_observations') else observations
        actions = self.buffer.actions[:buffer_len]
        rewards = self.buffer.rewards[:buffer_len]
        dones = self.buffer.dones[:buffer_len]

        # Get exploitation Q-values for current and next states
        with torch.no_grad():
            exploitation_q_values = self.policy.get_q_values(observations)
            next_exploitation_q_values = self.policy.get_q_values(next_observations)

            # Get Q-values for selected actions
            action_q_values = exploitation_q_values.gather(-1, actions.unsqueeze(-1)).squeeze(-1)

            # Compute exploration rewards (|TD-error|)
            exploration_rewards = self.see_module.compute_exploration_reward(
                action_q_values, rewards, next_exploitation_q_values, dones
            )

        # Get fingerprint from exploitation network
        fingerprint = self.see_module.fingerprinting.forward(self.policy)

        # Get exploration network predictions
        exploration_logits, exploration_q_values_all = self.see_module.exploration_network.forward(
            observations, fingerprint
        )

        # Get ∆-values for selected actions
        current_delta_values = exploration_q_values_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)

        # Get next state ∆-values
        with torch.no_grad():
            next_fingerprint = self.see_module.fingerprinting.forward(self.policy)
            _, next_exploration_q_values = self.see_module.exploration_network.forward(
                next_observations, next_fingerprint
            )

        # Compute maximum update targets
        with torch.no_grad():
            target_delta = self.see_module.maximum_update(
                current_delta_values, exploration_rewards,
                next_exploration_q_values, dones
            )

        # Exploration value loss (maximize |TD-error|)
        exploration_loss = F.mse_loss(current_delta_values, target_delta)

        # Policy entropy for exploration (encourage diversity)
        from torch.distributions import Categorical
        exploration_dist = Categorical(logits=exploration_logits)
        exploration_entropy = exploration_dist.entropy().mean()

        # Total SEE loss (value loss minus entropy bonus for exploration)
        see_loss = exploration_loss - 0.01 * exploration_entropy

        # Optimization step
        self.see_optimizer.zero_grad()
        see_loss.backward()
        nn.utils.clip_grad_norm_(self.see_module.exploration_network.parameters(), self.max_grad_norm)
        self.see_optimizer.step()

        return {
            "see_exploration_loss": exploration_loss.item(),
            "see_policy_entropy": exploration_entropy.item(),
            "exploration_reward_mean": exploration_rewards.mean().item(),
            "exploration_reward_std": exploration_rewards.std().item(),
        }

    def update(self, last_observation, last_done):
        """
        Perform PPO update using collected rollout data, optionally with replay.

        Args:
            last_observation: Last observation for bootstrapping
            last_done: Whether last state was terminal

        Returns:
            Dictionary of training statistics
        """
        # Compute intrinsic rewards if using ICM
        if self.use_icm:
            intrinsic_rewards = self._compute_intrinsic_rewards()
            if intrinsic_rewards is not None:
                buffer_len = len(self.buffer)
                self.buffer.intrinsic_rewards[:buffer_len] = intrinsic_rewards

        # Compute last value(s) for bootstrapping
        with torch.no_grad():
            if isinstance(last_observation, torch.Tensor):
                last_obs_tensor = last_observation.unsqueeze(0)
            else:
                last_obs_tensor = torch.FloatTensor(last_observation).unsqueeze(0).to(self.device)

            if self.use_icm:
                # Get both extrinsic and intrinsic values
                last_ext_value, last_int_value = self.policy.get_value(last_obs_tensor)
                last_ext_value = last_ext_value.item()
                last_int_value = last_int_value.item()
                if last_done:
                    last_ext_value = 0.0
                    # Intrinsic value doesn't reset on episode termination
            else:
                last_value = self.policy.get_value(last_obs_tensor).item()
                if last_done:
                    last_value = 0.0

        # Compute returns and advantages
        if self.use_icm:
            self.buffer.compute_returns_and_advantages(
                last_ext_value, self.gamma, self.gae_lambda,
                last_intrinsic_value=last_int_value,
                intrinsic_gamma=self.intrinsic_gamma,
                intrinsic_gae_lambda=self.intrinsic_gae_lambda
            )
        else:
            self.buffer.compute_returns_and_advantages(
                last_value, self.gamma, self.gae_lambda
            )

        # Store trajectory to replay buffer if enabled
        if self.use_replay:
            self._store_trajectory()

        # Training statistics accumulators
        policy_losses = []
        value_losses = []
        entropy_losses = []
        total_losses = []
        clip_fractions = []
        approx_kls = []

        # On-policy training: Multiple epochs over the same data
        for epoch in range(self.n_epochs):
            # Iterate over minibatches
            for batch in self.buffer.get(self.batch_size):
                observations = batch["observations"]
                actions = batch["actions"]
                old_log_probs = batch["log_probs"]
                advantages = batch["advantages"]
                returns = batch["returns"]
                old_values = batch["values"]

                # Normalize advantages
                if self.normalize_advantage:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # Evaluate actions with current policy
                log_probs, entropy, values = self.policy.evaluate_actions(
                    observations, actions
                )

                # Handle dual value functions for ICM
                if self.use_icm:
                    ext_values, int_values = values
                    int_advantages = batch.get("intrinsic_advantages")
                    int_returns = batch.get("intrinsic_returns")
                    old_int_values = batch.get("intrinsic_values")

                    # Normalize intrinsic advantages
                    if self.normalize_advantage and int_advantages is not None:
                        int_advantages = (int_advantages - int_advantages.mean()) / (int_advantages.std() + 1e-8)
                else:
                    ext_values = values

                # Policy loss (clipped surrogate objective)
                # Use only extrinsic advantages for policy gradient
                ratio = torch.exp(log_probs - old_log_probs)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(
                    ratio, 1.0 - self.clip_range, 1.0 + self.clip_range
                )
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()

                # Extrinsic value loss
                if self.clip_range_vf is not None:
                    # Clipped value loss
                    ext_values_clipped = old_values + torch.clamp(
                        ext_values - old_values, -self.clip_range_vf, self.clip_range_vf
                    )
                    ext_value_loss_1 = (ext_values - returns).pow(2)
                    ext_value_loss_2 = (ext_values_clipped - returns).pow(2)
                    ext_value_loss = 0.5 * torch.max(ext_value_loss_1, ext_value_loss_2).mean()
                else:
                    # Standard MSE value loss
                    ext_value_loss = 0.5 * (returns - ext_values).pow(2).mean()

                # Intrinsic value loss (if ICM is enabled)
                if self.use_icm and int_returns is not None:
                    if self.clip_range_vf is not None:
                        int_values_clipped = old_int_values + torch.clamp(
                            int_values - old_int_values, -self.clip_range_vf, self.clip_range_vf
                        )
                        int_value_loss_1 = (int_values - int_returns).pow(2)
                        int_value_loss_2 = (int_values_clipped - int_returns).pow(2)
                        int_value_loss = 0.5 * torch.max(int_value_loss_1, int_value_loss_2).mean()
                    else:
                        int_value_loss = 0.5 * (int_returns - int_values).pow(2).mean()

                    # Total value loss is sum of both
                    value_loss = ext_value_loss + int_value_loss
                else:
                    value_loss = ext_value_loss
                    int_value_loss = 0.0

                # Entropy loss (for exploration)
                entropy_loss = -entropy.mean()

                # Total loss
                loss = (
                    policy_loss
                    + self.vf_coef * value_loss
                    + self.ent_coef * entropy_loss
                )

                # Optimization step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                # Logging
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(entropy_loss.item())
                total_losses.append(loss.item())

                # Additional diagnostics
                with torch.no_grad():
                    clip_fraction = (
                        ((ratio - 1.0).abs() > self.clip_range).float().mean().item()
                    )
                    approx_kl = ((ratio - 1.0) - (log_probs - old_log_probs)).mean().item()

                clip_fractions.append(clip_fraction)
                approx_kls.append(approx_kl)

        # Train ICM if enabled
        icm_stats = {}
        if self.use_icm:
            icm_stats = self._train_icm()

        # Train SEE if enabled
        see_stats = {}
        if self.use_see:
            see_stats = self._train_see()

        # Compute explained variance
        with torch.no_grad():
            buffer_len = len(self.buffer)
            y_pred = self.buffer.values[:buffer_len]
            y_true = self.buffer.returns[:buffer_len]
            var_y = torch.var(y_true)
            explained_var = (
                1 - torch.var(y_true - y_pred) / (var_y + 1e-8)
            ).item() if var_y > 0 else 0.0

            # Compute explained variance for intrinsic value function if ICM
            explained_var_int = 0.0
            if self.use_icm:
                y_pred_int = self.buffer.intrinsic_values[:buffer_len]
                y_true_int = self.buffer.intrinsic_returns[:buffer_len]
                var_y_int = torch.var(y_true_int)
                explained_var_int = (
                    1 - torch.var(y_true_int - y_pred_int) / (var_y_int + 1e-8)
                ).item() if var_y_int > 0 else 0.0

        # Compute intrinsic reward statistics if ICM
        intrinsic_reward_mean = 0.0
        intrinsic_reward_std = 0.0
        if self.use_icm:
            intrinsic_rewards = self.buffer.intrinsic_rewards[:buffer_len]
            intrinsic_reward_mean = intrinsic_rewards.mean().item()
            intrinsic_reward_std = intrinsic_rewards.std().item()

        # Clear buffer for next rollout
        self.buffer.clear()

        # Build on-policy statistics
        stats = {
            "policy_loss": np.mean(policy_losses),
            "value_loss": np.mean(value_losses),
            "entropy_loss": np.mean(entropy_losses),
            "total_loss": np.mean(total_losses),
            "clip_fraction": np.mean(clip_fractions),
            "approx_kl": np.mean(approx_kls),
            "explained_variance": explained_var,
        }

        # Add ICM statistics
        if self.use_icm:
            stats.update({
                "intrinsic_value_loss": np.mean([loss for loss in value_losses]),  # Already includes int loss
                "explained_variance_intrinsic": explained_var_int,
                "intrinsic_reward_mean": intrinsic_reward_mean,
                "intrinsic_reward_std": intrinsic_reward_std,
            })
            stats.update(icm_stats)

        # Add SEE statistics
        if self.use_see:
            stats.update(see_stats)

        # Off-policy training with replay buffer if enabled
        if self.use_replay and self.replay_buffer is not None and len(self.replay_buffer) > 0:
            # Determine number of replay epochs
            num_replay_epochs = int(self.n_epochs * self.replay_ratio)

            if num_replay_epochs > 0:
                # Sample trajectories from replay buffer
                num_trajectories = min(num_replay_epochs, len(self.replay_buffer))
                sampled_trajectories, indices, is_weights = self.replay_buffer.sample(
                    num_trajectories, self.replay_steps
                )

                # Train on replay data
                replay_stats = self._train_on_replay(sampled_trajectories, is_weights)

                # Update priorities based on new TD errors
                new_priorities = []
                for trajectory in sampled_trajectories:
                    # Recompute advantages for priority update
                    advantages, _ = self._recompute_advantages(
                        trajectory['observations'],
                        trajectory['rewards'],
                        trajectory['dones']
                    )
                    new_priority = self.replay_buffer.compute_trajectory_priority(
                        {'advantages': advantages, 'rewards': trajectory['rewards'],
                         'returns': trajectory['returns'], 'values': trajectory['values']},
                        self.priority_metric
                    )
                    new_priorities.append(new_priority)

                self.replay_buffer.update_priorities(indices, new_priorities)

                # Merge replay statistics
                stats.update(replay_stats)

                # Add replay buffer statistics
                buffer_stats = self.replay_buffer.get_statistics()
                stats.update(buffer_stats)

                # Increment replay steps for beta annealing
                self.replay_steps += 1

        # Store for history
        for key, value in stats.items():
            if key not in self.training_stats:
                self.training_stats[key] = []
            self.training_stats[key].append(value)

        return stats

    def save(self, path):
        """
        Save the model.

        Args:
            path: Path to save the model
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "training_stats": self.training_stats,
        }

        # Save ICM if enabled
        if self.use_icm and self.icm_module is not None:
            checkpoint["icm_state_dict"] = self.icm_module.state_dict()
            checkpoint["icm_optimizer_state_dict"] = self.icm_optimizer.state_dict()

        # Save SEE if enabled
        if self.use_see and self.see_module is not None:
            checkpoint["see_exploration_network_state_dict"] = self.see_module.exploration_network.state_dict()
            checkpoint["see_fingerprinting_state_dict"] = self.see_module.fingerprinting.state_dict()
            checkpoint["see_optimizer_state_dict"] = self.see_optimizer.state_dict()

        torch.save(checkpoint, path)

    def load(self, path):
        """
        Load the model.

        Args:
            path: Path to load the model from
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "training_stats" in checkpoint:
            self.training_stats = checkpoint["training_stats"]

        # Load ICM if it was saved
        if self.use_icm and self.icm_module is not None:
            if "icm_state_dict" in checkpoint:
                self.icm_module.load_state_dict(checkpoint["icm_state_dict"])
            if "icm_optimizer_state_dict" in checkpoint:
                self.icm_optimizer.load_state_dict(checkpoint["icm_optimizer_state_dict"])

        # Load SEE if it was saved
        if self.use_see and self.see_module is not None:
            if "see_exploration_network_state_dict" in checkpoint:
                self.see_module.exploration_network.load_state_dict(checkpoint["see_exploration_network_state_dict"])
            if "see_fingerprinting_state_dict" in checkpoint:
                self.see_module.fingerprinting.load_state_dict(checkpoint["see_fingerprinting_state_dict"])
            if "see_optimizer_state_dict" in checkpoint:
                self.see_optimizer.load_state_dict(checkpoint["see_optimizer_state_dict"])

    def _store_trajectory(self):
        """
        Store the current rollout buffer as a trajectory in the replay buffer.
        """
        if not self.use_replay or self.replay_buffer is None:
            return

        buffer_len = len(self.buffer)
        if buffer_len == 0:
            return

        # Extract trajectory data from buffer
        observations = self.buffer.observations[:buffer_len].clone()
        actions = self.buffer.actions[:buffer_len].clone()
        rewards = self.buffer.rewards[:buffer_len].clone()
        values = self.buffer.values[:buffer_len].clone()
        log_probs = self.buffer.log_probs[:buffer_len].clone()
        dones = self.buffer.dones[:buffer_len].clone()
        advantages = self.buffer.advantages[:buffer_len].clone()
        returns = self.buffer.returns[:buffer_len].clone()

        # Compute priority for this trajectory
        trajectory = {
            'observations': observations,
            'actions': actions,
            'rewards': rewards,
            'values': values,
            'log_probs': log_probs,
            'dones': dones,
            'advantages': advantages,
            'returns': returns,
        }
        priority = self.replay_buffer.compute_trajectory_priority(trajectory, self.priority_metric)

        # Add to replay buffer
        self.replay_buffer.add_trajectory(
            observations=observations,
            actions=actions,
            rewards=rewards,
            values=values,
            log_probs=log_probs,
            dones=dones,
            advantages=advantages,
            returns=returns,
            priority=priority,
        )

    def _recompute_advantages(self, observations, rewards, dones):
        """
        Recompute GAE advantages for replay trajectories using current value function.

        Args:
            observations: Trajectory observations
            rewards: Rewards
            dones: Done flags

        Returns:
            advantages: Recomputed advantages
            returns: Recomputed returns
        """
        with torch.no_grad():
            # Get values from current value function
            values = self.policy.get_value(observations)

            # Initialize storage
            advantages = torch.zeros_like(rewards)
            returns = torch.zeros_like(rewards)

            # Compute GAE
            last_gae_lam = 0
            for step in reversed(range(len(rewards))):
                if step == len(rewards) - 1:
                    next_non_terminal = 1.0 - dones[step]
                    next_value = 0.0  # Terminal state
                else:
                    next_non_terminal = 1.0 - dones[step]
                    next_value = values[step + 1]

                delta = rewards[step] + self.gamma * next_value * next_non_terminal - values[step]
                last_gae_lam = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
                advantages[step] = last_gae_lam

            returns = advantages + values

        return advantages, returns

    def _train_on_replay(self, trajectories, is_weights):
        """
        Train on replay trajectories with off-policy corrections.

        Args:
            trajectories: List of trajectory dictionaries
            is_weights: Importance sampling weights

        Returns:
            Dictionary of training statistics
        """
        policy_losses = []
        value_losses = []
        entropy_losses = []
        clip_fractions = []
        approx_kls = []

        for traj_idx, trajectory in enumerate(trajectories):
            # Recompute advantages with current value function
            advantages, returns = self._recompute_advantages(
                trajectory['observations'],
                trajectory['rewards'],
                trajectory['dones']
            )

            # Create minibatches from trajectory
            traj_len = len(trajectory['observations'])
            indices = torch.randperm(traj_len, device=self.device)

            for start_idx in range(0, traj_len, self.batch_size):
                end_idx = min(start_idx + self.batch_size, traj_len)
                batch_indices = indices[start_idx:end_idx]

                # Get batch data
                obs_batch = trajectory['observations'][batch_indices]
                actions_batch = trajectory['actions'][batch_indices]
                old_log_probs_batch = trajectory['log_probs'][batch_indices]
                advantages_batch = advantages[batch_indices]
                returns_batch = returns[batch_indices]

                # Normalize advantages
                if self.normalize_advantage:
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

                # Evaluate actions with current policy
                log_probs, entropy, values = self.policy.evaluate_actions(obs_batch, actions_batch)

                # Importance sampling ratio
                ratio = torch.exp(log_probs - old_log_probs_batch)

                # Truncate high ratios for off-policy correction
                ratio_truncated = torch.clamp(ratio, 0.0, self.max_importance_ratio)

                # Policy loss with truncation and PPO clipping
                policy_loss_1 = advantages_batch * ratio_truncated
                policy_loss_2 = advantages_batch * torch.clamp(
                    ratio, 1.0 - self.clip_range, 1.0 + self.clip_range
                )
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()

                # Apply importance sampling weight from prioritization
                policy_loss = policy_loss * is_weights[traj_idx]

                # Value loss
                if self.clip_range_vf is not None:
                    # Clipped value loss
                    values_clipped = trajectory['values'][batch_indices] + torch.clamp(
                        values - trajectory['values'][batch_indices],
                        -self.clip_range_vf, self.clip_range_vf
                    )
                    value_loss_1 = (values - returns_batch).pow(2)
                    value_loss_2 = (values_clipped - returns_batch).pow(2)
                    value_loss = 0.5 * torch.max(value_loss_1, value_loss_2).mean()
                else:
                    value_loss = 0.5 * (returns_batch - values).pow(2).mean()

                # Entropy loss
                entropy_loss = -entropy.mean()

                # Total loss
                loss = (
                    policy_loss
                    + self.vf_coef * value_loss
                    + self.ent_coef * entropy_loss
                )

                # Optimization step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                # Logging
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(entropy_loss.item())

                with torch.no_grad():
                    clip_fraction = ((ratio - 1.0).abs() > self.clip_range).float().mean().item()
                    approx_kl = ((ratio - 1.0) - (log_probs - old_log_probs_batch)).mean().item()
                clip_fractions.append(clip_fraction)
                approx_kls.append(approx_kl)

        return {
            "replay_policy_loss": np.mean(policy_losses) if policy_losses else 0.0,
            "replay_value_loss": np.mean(value_losses) if value_losses else 0.0,
            "replay_entropy_loss": np.mean(entropy_losses) if entropy_losses else 0.0,
            "replay_clip_fraction": np.mean(clip_fractions) if clip_fractions else 0.0,
            "replay_approx_kl": np.mean(approx_kls) if approx_kls else 0.0,
        }
