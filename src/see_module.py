"""
SEE (Stable Error-seeking Exploration) Module

Implementation of "Learning to Explore in Diverse Reward Settings via
Temporal-Difference-Error Maximization" (Griesbach et al., 2025)

Core components:
1. Fingerprinting: Condition exploration critic on exploitation critic parameters
2. Policy Mixing: Boltzmann selection between exploitation and exploration actions
3. Maximum Update: Episode-length agnostic Q-learning update
4. TD-Error Maximization: Exploration reward = |r + γQ(s',a') - Q(s,a)|
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions import Categorical


def orthogonal_init(layer, gain=np.sqrt(2)):
    """Orthogonal initialization for neural network layers."""
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, 0)
    return layer


class FingerprintingModule(nn.Module):
    """
    Generates embedding from probe states/actions through exploitation value function.

    This creates a fixed set of probe states and actions, then evaluates the
    exploitation Q-network on these probes to create a fingerprint embedding
    that captures the current state of the exploitation policy.

    The fingerprint is used to condition the exploration network, creating
    a dependency between the two objectives.
    """

    def __init__(self, observation_shape, num_actions, n_probe_states=16, device='cpu'):
        """
        Initialize fingerprinting module.

        Args:
            observation_shape: Shape of observations (channels, height, width)
            num_actions: Number of discrete actions
            n_probe_states: Number of probe states to use for fingerprinting
            device: PyTorch device
        """
        super(FingerprintingModule, self).__init__()

        self.observation_shape = observation_shape
        self.num_actions = num_actions
        self.n_probe_states = n_probe_states
        self.device = device

        # Initialize probe states as random observations (fixed after initialization)
        # Shape: (n_probe_states, channels, height, width)
        probe_states = torch.randn(n_probe_states, *observation_shape)
        self.register_buffer('probe_states', probe_states)

        # Initialize probe actions as random discrete actions (one per probe state)
        # Shape: (n_probe_states,)
        probe_actions = torch.randint(0, num_actions, (n_probe_states,))
        self.register_buffer('probe_actions', probe_actions)

        # Fingerprint dimension is n_probe_states (one Q-value per probe)
        self.fingerprint_dim = n_probe_states

    def forward(self, value_function):
        """
        Generate fingerprint embedding from exploitation value function.

        Args:
            value_function: Exploitation critic network that can compute Q(s,a)
                           Should have a method get_q_value(obs, action) or similar

        Returns:
            fingerprint: Tensor of shape (fingerprint_dim,) containing Q-values
                        for all probe (state, action) pairs
        """
        with torch.no_grad():
            # Evaluate value function on all probe states
            # This gives us Q(probe_s, probe_a) for all probes
            probe_values = value_function.get_value(self.probe_states)

            # Handle both single value and dual critic (ICM) cases
            if isinstance(probe_values, tuple):
                # Dual critics (ICM enabled): use extrinsic value
                probe_values = probe_values[0]

            # If the value function returns state values V(s), we need Q-values
            # For now, we'll use the state values as a simplified fingerprint
            # In a full implementation, we'd need action values Q(s,a)
            fingerprint = probe_values.flatten()

        return fingerprint


class ExplorationActorCritic(nn.Module):
    """
    Separate actor-critic for exploration objective (maximizing TD-error).
    Conditioned on exploitation value function via fingerprinting.

    This network is trained to maximize |TD-error| instead of expected return.
    It takes the fingerprint of the exploitation network as additional input.
    """

    def __init__(self, input_shape, num_actions, fingerprint_dim,
                 use_attention=False, attention_heads=1, attention_key_channels=None):
        """
        Initialize exploration actor-critic.

        Args:
            input_shape: Tuple (channels, height, width)
            num_actions: Number of discrete actions
            fingerprint_dim: Dimension of fingerprint embedding
            use_attention: Whether to use spatial self-attention
            attention_heads: Number of attention heads
            attention_key_channels: Dimension for Q,K projections
        """
        super(ExplorationActorCritic, self).__init__()

        self.input_shape = input_shape
        self.num_actions = num_actions
        self.fingerprint_dim = fingerprint_dim
        self.use_attention = use_attention

        # Shared convolutional backbone (same as exploitation network)
        self.conv = nn.Sequential(
            orthogonal_init(nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4)),
            nn.ReLU(),
            orthogonal_init(nn.Conv2d(32, 64, kernel_size=4, stride=2)),
            nn.ReLU(),
            orthogonal_init(nn.Conv2d(64, 64, kernel_size=3, stride=1)),
            nn.ReLU(),
        )

        # Optional attention (if exploitation network uses it)
        if use_attention:
            from src.networks import SpatialSelfAttention
            if attention_key_channels is None:
                attention_key_channels = 8
            self.attention = SpatialSelfAttention(
                in_channels=64,
                key_channels=attention_key_channels,
                num_heads=attention_heads
            )
        else:
            self.attention = None

        # Calculate conv output size
        conv_out_size = self._get_conv_out(input_shape)

        # Shared fully connected layer (combines conv features + fingerprint)
        # The fingerprint is concatenated to the visual features
        self.fc = nn.Sequential(
            orthogonal_init(nn.Linear(conv_out_size + fingerprint_dim, 512)),
            nn.ReLU(),
        )

        # Exploration policy head (outputs action logits)
        self.exploration_policy_head = orthogonal_init(
            nn.Linear(512, num_actions), gain=0.01
        )

        # Exploration value head (outputs ∆(s,a) - expected |TD-error|)
        # We need Q-values for all actions, not just state value
        self.exploration_value_head = orthogonal_init(
            nn.Linear(512, num_actions), gain=1.0
        )

    def _get_conv_out(self, shape):
        """Calculate the output size of convolutional layers."""
        with torch.no_grad():
            dummy_input = torch.zeros(1, *shape)
            conv_out = self.conv(dummy_input)
            if self.attention is not None:
                conv_out = self.attention(conv_out)
            return int(np.prod(conv_out.shape[1:]))

    def forward(self, x, fingerprint):
        """
        Forward pass through exploration network.

        Args:
            x: Input observation of shape (batch, channels, height, width)
            fingerprint: Fingerprint embedding of shape (batch, fingerprint_dim)

        Returns:
            exploration_action_logits: Tensor of shape (batch, num_actions)
            exploration_q_values: Tensor of shape (batch, num_actions) - ∆(s,a) values
        """
        # Extract visual features
        features = self.conv(x)

        # Apply attention if enabled
        if self.attention is not None:
            features = self.attention(features)

        features = features.view(features.size(0), -1)  # Flatten

        # Ensure fingerprint has batch dimension
        if fingerprint.dim() == 1:
            fingerprint = fingerprint.unsqueeze(0).expand(x.size(0), -1)

        # Concatenate visual features with fingerprint
        combined = torch.cat([features, fingerprint], dim=-1)

        # Shared FC layer
        features = self.fc(combined)

        # Exploration policy and value outputs
        exploration_action_logits = self.exploration_policy_head(features)
        exploration_q_values = self.exploration_value_head(features)

        return exploration_action_logits, exploration_q_values

    def get_exploration_action_and_value(self, x, fingerprint, action=None, deterministic=False):
        """
        Get exploration action, log probability, entropy, and Q-value.

        Args:
            x: Input observation
            fingerprint: Fingerprint embedding
            action: Optional pre-selected action
            deterministic: If True, select argmax action

        Returns:
            action: Selected action
            log_prob: Log probability of the action
            entropy: Entropy of the distribution
            q_value: Q-value ∆(s,a) for the selected action
        """
        action_logits, q_values = self.forward(x, fingerprint)
        dist = Categorical(logits=action_logits)

        if action is None:
            if deterministic:
                action = torch.argmax(action_logits, dim=-1)
            else:
                action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        # Get Q-value for selected action
        q_value = q_values.gather(-1, action.unsqueeze(-1)).squeeze(-1)

        return action, log_prob, entropy, q_value

    def get_q_values(self, x, fingerprint):
        """
        Get all Q-values ∆(s,a) for all actions.

        Args:
            x: Input observation
            fingerprint: Fingerprint embedding

        Returns:
            q_values: Tensor of shape (batch, num_actions)
        """
        _, q_values = self.forward(x, fingerprint)
        return q_values


class SEEModule:
    """
    Main SEE module that orchestrates all components:
    - Fingerprinting
    - Exploration actor-critic
    - Policy mixing
    - TD-error computation
    - Maximum update
    """

    def __init__(
        self,
        observation_shape,
        num_actions,
        device,
        n_probe_states=16,
        mixing_lambda=0.5,
        temperature=1.0,
        gamma=0.99,
        use_attention=False,
        attention_heads=1,
        attention_key_channels=None,
    ):
        """
        Initialize SEE module.

        Args:
            observation_shape: Shape of observations
            num_actions: Number of discrete actions
            device: PyTorch device
            n_probe_states: Number of probe states for fingerprinting
            mixing_lambda: Weight for mixing (λ=1 is pure exploration, λ=0 is pure exploitation)
            temperature: Temperature for Boltzmann policy mixing
            gamma: Discount factor for TD-error computation
            use_attention: Whether to use spatial self-attention
            attention_heads: Number of attention heads
            attention_key_channels: Dimension for Q,K projections
        """
        self.observation_shape = observation_shape
        self.num_actions = num_actions
        self.device = device
        self.mixing_lambda = mixing_lambda
        self.temperature = temperature
        self.gamma = gamma

        # Initialize fingerprinting module
        self.fingerprinting = FingerprintingModule(
            observation_shape, num_actions, n_probe_states, device
        ).to(device)

        # Initialize exploration actor-critic
        self.exploration_network = ExplorationActorCritic(
            observation_shape,
            num_actions,
            fingerprint_dim=n_probe_states,
            use_attention=use_attention,
            attention_heads=attention_heads,
            attention_key_channels=attention_key_channels,
        ).to(device)

    def compute_exploration_reward(self, exploitation_values, rewards, next_exploitation_values, dones):
        """
        Compute exploration reward as |TD-error|.

        r_∆(s,a,s') = |r + γ max_a' Q(s',a') - Q(s,a)|

        Args:
            exploitation_values: Q(s,a) for current state-action
            rewards: Environment rewards
            next_exploitation_values: Q(s',a') for all actions in next state
            dones: Episode termination flags

        Returns:
            exploration_rewards: |TD-error| for each transition
        """
        # Max Q-value in next state
        max_next_q = next_exploitation_values.max(dim=-1)[0]

        # TD target
        td_target = rewards + self.gamma * max_next_q * (1.0 - dones.float())

        # TD error
        td_error = td_target - exploitation_values

        # Exploration reward is absolute TD error
        exploration_reward = torch.abs(td_error)

        return exploration_reward

    def mix_policies(self, exploitation_logits, exploration_logits, exploitation_q_values,
                     exploration_q_values, state_batch):
        """
        Mix exploitation and exploration policies using Boltzmann distribution.

        μ(a|s) ∝ exp(A(s,a) / τ)

        where:
        - For exploitation action a_Q: A(s,a_Q) = Q(s,a_Q) - ∆(s,a_∆)
        - For exploration action a_∆: A(s,a_∆) = ∆(s,a_∆) - Q(s,a_Q)

        Args:
            exploitation_logits: Logits from exploitation policy
            exploration_logits: Logits from exploration policy
            exploitation_q_values: Q-values from exploitation critic
            exploration_q_values: ∆-values from exploration critic
            state_batch: Current states (for computing advantages)

        Returns:
            mixed_action: Selected action after mixing
            mixed_log_prob: Log probability under mixed policy
        """
        batch_size = exploitation_logits.size(0)

        # Get greedy actions from both policies
        exploitation_action = torch.argmax(exploitation_logits, dim=-1)
        exploration_action = torch.argmax(exploration_logits, dim=-1)

        # Get Q-values for selected actions
        exploitation_q = exploitation_q_values.gather(-1, exploitation_action.unsqueeze(-1)).squeeze(-1)
        exploration_delta = exploration_q_values.gather(-1, exploration_action.unsqueeze(-1)).squeeze(-1)

        # Compute relative advantages
        # A(s, a_Q) = Q(s, a_Q) - ∆(s, a_∆)
        advantage_exploitation = exploitation_q - exploration_delta
        # A(s, a_∆) = ∆(s, a_∆) - Q(s, a_Q)
        advantage_exploration = exploration_delta - exploitation_q

        # Boltzmann selection probabilities
        logits = torch.stack([advantage_exploitation, advantage_exploration], dim=-1) / self.temperature
        mix_probs = F.softmax(logits, dim=-1)

        # Sample which policy to use (0=exploitation, 1=exploration)
        mix_dist = Categorical(probs=mix_probs)
        policy_choice = mix_dist.sample()

        # Select action based on policy choice
        mixed_action = torch.where(
            policy_choice == 0,
            exploitation_action,
            exploration_action
        )

        # Compute log probability under mixed policy
        # P(a|s) = P(use_Q) * P(a|Q) + P(use_∆) * P(a|∆)
        exploitation_dist = Categorical(logits=exploitation_logits)
        exploration_dist = Categorical(logits=exploration_logits)

        exploit_log_prob = exploitation_dist.log_prob(mixed_action)
        explore_log_prob = exploration_dist.log_prob(mixed_action)

        # Weighted log probability (in log space)
        # log P(a) = log(p_Q * exp(log_Q(a)) + p_∆ * exp(log_∆(a)))
        mixed_log_prob = torch.logsumexp(
            torch.stack([
                torch.log(mix_probs[:, 0] + 1e-10) + exploit_log_prob,
                torch.log(mix_probs[:, 1] + 1e-10) + explore_log_prob
            ], dim=-1),
            dim=-1
        )

        return mixed_action, mixed_log_prob

    def maximum_update(self, current_delta_values, exploration_rewards, next_delta_values, dones):
        """
        Maximum update for episode-length agnostic learning.

        ∆^(k+1)(s,a) = max(r_∆, γ max_a' ∆^k(s',a'))

        Args:
            current_delta_values: ∆(s,a) for current state-action
            exploration_rewards: r_∆ (absolute TD-errors)
            next_delta_values: ∆(s',a') for all actions in next state
            dones: Episode termination flags

        Returns:
            target_delta: Target ∆-values for training
        """
        # Max ∆-value in next state
        max_next_delta = next_delta_values.max(dim=-1)[0]

        # Maximum update target
        # Note: Unlike standard Q-learning, we don't reset on episode end
        # This makes it episode-length agnostic
        discounted_next = self.gamma * max_next_delta

        # Target is maximum of immediate exploration reward and discounted future
        target_delta = torch.max(exploration_rewards, discounted_next)

        return target_delta
