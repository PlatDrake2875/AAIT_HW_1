"""
Neural network architectures for PPO agent with optional self-attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions import Categorical


def orthogonal_init(layer, gain=np.sqrt(2)):
    """
    Orthogonal initialization for neural network layers.
    """
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, 0)
    return layer


class SpatialSelfAttention(nn.Module):
    """
    Spatial self-attention module for feature maps.

    Computes attention over spatial locations (height × width) to allow
    the model to focus on relevant parts of the visual input.
    """

    def __init__(self, in_channels, key_channels=None, num_heads=1):
        """
        Initialize spatial self-attention module.

        Args:
            in_channels: Number of input channels (e.g., 64)
            key_channels: Dimension for Q, K projections (default: in_channels // 8)
            num_heads: Number of attention heads
        """
        super(SpatialSelfAttention, self).__init__()

        self.in_channels = in_channels
        self.key_channels = key_channels or max(in_channels // 8, 1)
        self.num_heads = num_heads

        # Ensure key_channels is divisible by num_heads
        assert self.key_channels % num_heads == 0, \
            f"key_channels ({self.key_channels}) must be divisible by num_heads ({num_heads})"
        self.head_dim = self.key_channels // num_heads

        # Query, Key, Value projections using 1x1 convolutions
        self.query = orthogonal_init(nn.Conv2d(in_channels, self.key_channels, 1))
        self.key = orthogonal_init(nn.Conv2d(in_channels, self.key_channels, 1))
        self.value = orthogonal_init(nn.Conv2d(in_channels, self.key_channels, 1))

        # Output projection to project back to original dimensions
        self.out = orthogonal_init(nn.Conv2d(self.key_channels, in_channels, 1))

        # Learnable gamma parameter for residual connection
        # Starts at 0 so initially the layer is an identity function
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        """
        Apply spatial self-attention to feature maps.

        Args:
            x: Input tensor of shape (batch, in_channels, height, width)

        Returns:
            Attended features of shape (batch, in_channels, height, width)
        """
        batch, C, H, W = x.shape
        N = H * W  # Number of spatial locations

        # Compute Query, Key, Value projections
        # Shape: (batch, key_channels, H, W)
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Reshape for multi-head attention
        # Shape: (batch, num_heads, head_dim, N)
        Q = Q.view(batch, self.num_heads, self.head_dim, N)
        K = K.view(batch, self.num_heads, self.head_dim, N)
        V = V.view(batch, self.num_heads, self.head_dim, N)

        # Transpose for attention computation
        # Shape: (batch, num_heads, N, head_dim)
        Q = Q.permute(0, 1, 3, 2)
        K = K.permute(0, 1, 3, 2)
        V = V.permute(0, 1, 3, 2)

        # Scaled dot-product attention
        # Shape: (batch, num_heads, N, N)
        attention = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attention = F.softmax(attention, dim=-1)

        # Apply attention to values
        # Shape: (batch, num_heads, N, head_dim)
        attended = torch.matmul(attention, V)

        # Reshape back: concatenate heads
        # Shape: (batch, key_channels, N)
        attended = attended.permute(0, 1, 3, 2).contiguous()
        attended = attended.view(batch, self.key_channels, N)

        # Reshape to spatial dimensions
        # Shape: (batch, key_channels, H, W)
        attended = attended.view(batch, self.key_channels, H, W)

        # Output projection
        # Shape: (batch, in_channels, H, W)
        out = self.out(attended)

        # Residual connection with learnable weight
        return x + self.gamma * out

    def get_attention_map(self, x):
        """
        Get attention weights for visualization.

        Args:
            x: Input tensor of shape (batch, in_channels, height, width)

        Returns:
            Attention weights of shape (batch, num_heads, H*W, H*W)
        """
        batch, C, H, W = x.shape
        N = H * W

        # Compute Q and K
        Q = self.query(x).view(batch, self.num_heads, self.head_dim, N)
        K = self.key(x).view(batch, self.num_heads, self.head_dim, N)

        # Transpose for attention
        Q = Q.permute(0, 1, 3, 2)  # (batch, num_heads, N, head_dim)
        K = K.permute(0, 1, 3, 2)  # (batch, num_heads, N, head_dim)

        # Compute attention weights
        attention = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attention = F.softmax(attention, dim=-1)  # (batch, num_heads, N, N)

        return attention


class ActorCritic(nn.Module):
    """
    Actor-Critic network with shared convolutional backbone for visual inputs.

    Architecture:
    - Shared CNN: Processes 4-frame stacked grayscale images (4, 84, 84)
    - Actor head: Outputs action logits for discrete action space
    - Critic heads: Outputs state values V_extrinsic(s) and V_intrinsic(s) when use_dual_critics=True
    """

    def __init__(self, input_shape, num_actions, use_attention=False,
                 attention_heads=1, attention_key_channels=None, use_dual_critics=False):
        """
        Args:
            input_shape: Tuple (channels, height, width), e.g., (4, 84, 84)
            num_actions: Number of discrete actions (17 for Crafter)
            use_attention: Whether to use spatial self-attention
            attention_heads: Number of attention heads
            attention_key_channels: Dimension for Q,K projections (default: 8)
            use_dual_critics: Whether to use separate value heads for extrinsic and intrinsic rewards
        """
        super(ActorCritic, self).__init__()

        self.input_shape = input_shape
        self.num_actions = num_actions
        self.use_attention = use_attention
        self.use_dual_critics = use_dual_critics

        # Shared convolutional backbone (similar to DQN/Atari)
        self.conv = nn.Sequential(
            orthogonal_init(nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4)),
            nn.ReLU(),
            orthogonal_init(nn.Conv2d(32, 64, kernel_size=4, stride=2)),
            nn.ReLU(),
            orthogonal_init(nn.Conv2d(64, 64, kernel_size=3, stride=1)),
            nn.ReLU(),
        )

        # Optional spatial self-attention layer
        if use_attention:
            # Default key_channels to 8 (64 // 8)
            if attention_key_channels is None:
                attention_key_channels = 8
            self.attention = SpatialSelfAttention(
                in_channels=64,
                key_channels=attention_key_channels,
                num_heads=attention_heads
            )
        else:
            self.attention = None

        # Calculate size after conv layers (and attention if used)
        conv_out_size = self._get_conv_out(input_shape)

        # Shared fully connected layer
        self.fc = nn.Sequential(
            orthogonal_init(nn.Linear(conv_out_size, 512)),
            nn.ReLU(),
        )

        # Policy head (actor)
        self.policy_head = orthogonal_init(nn.Linear(512, num_actions), gain=0.01)

        # Value heads (critic)
        if use_dual_critics:
            # Separate value heads for extrinsic and intrinsic rewards
            self.extrinsic_value_head = orthogonal_init(nn.Linear(512, 1), gain=1.0)
            self.intrinsic_value_head = orthogonal_init(nn.Linear(512, 1), gain=1.0)
        else:
            # Single value head (backward compatible)
            self.value_head = orthogonal_init(nn.Linear(512, 1), gain=1.0)

    def _get_conv_out(self, shape):
        """
        Calculate the output size of convolutional layers.
        """
        with torch.no_grad():
            dummy_input = torch.zeros(1, *shape)
            conv_out = self.conv(dummy_input)
            if self.attention is not None:
                conv_out = self.attention(conv_out)
            return int(np.prod(conv_out.shape[1:]))

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (batch, channels, height, width)

        Returns:
            action_logits: Tensor of shape (batch, num_actions)
            value: Tensor of shape (batch, 1) or tuple of (extrinsic_value, intrinsic_value)
        """
        # Shared feature extraction
        features = self.conv(x)

        # Apply spatial self-attention if enabled
        if self.attention is not None:
            features = self.attention(features)

        features = features.view(features.size(0), -1)  # Flatten
        features = self.fc(features)

        # Policy output
        action_logits = self.policy_head(features)

        # Value output(s)
        if self.use_dual_critics:
            extrinsic_value = self.extrinsic_value_head(features)
            intrinsic_value = self.intrinsic_value_head(features)
            return action_logits, (extrinsic_value, intrinsic_value)
        else:
            value = self.value_head(features)
            return action_logits, value

    def get_action_and_value(self, x, action=None, deterministic=False):
        """
        Get action, log probability, entropy, and value for a given state.

        Args:
            x: Input tensor of shape (batch, channels, height, width)
            action: Optional pre-selected action (for evaluation)
            deterministic: If True, select argmax action (for evaluation)

        Returns:
            action: Selected action
            log_prob: Log probability of the action
            entropy: Entropy of the action distribution
            value: State value or tuple of (extrinsic_value, intrinsic_value) if use_dual_critics
        """
        action_logits, value = self.forward(x)
        dist = Categorical(logits=action_logits)

        if action is None:
            if deterministic:
                action = torch.argmax(action_logits, dim=-1)
            else:
                action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        if self.use_dual_critics:
            extrinsic_value, intrinsic_value = value
            return action, log_prob, entropy, (extrinsic_value.squeeze(-1), intrinsic_value.squeeze(-1))
        else:
            return action, log_prob, entropy, value.squeeze(-1)

    def get_value(self, x):
        """
        Get only the value for a given state.

        Args:
            x: Input tensor of shape (batch, channels, height, width)

        Returns:
            value: State value of shape (batch,) or tuple of (extrinsic_value, intrinsic_value)
        """
        _, value = self.forward(x)
        if self.use_dual_critics:
            extrinsic_value, intrinsic_value = value
            return (extrinsic_value.squeeze(-1), intrinsic_value.squeeze(-1))
        else:
            return value.squeeze(-1)

    def get_q_values(self, x):
        """
        Get Q-values for all actions Q(s,a) by combining state value and advantages.

        Q(s,a) = V(s) + (logits(a) - mean(logits))

        This is an approximation used for SEE integration with actor-critic.

        Args:
            x: Input tensor of shape (batch, channels, height, width)

        Returns:
            q_values: Q-values for all actions of shape (batch, num_actions)
        """
        action_logits, value = self.forward(x)

        # Get state value
        if self.use_dual_critics:
            state_value, _ = value
            state_value = state_value.squeeze(-1)
        else:
            state_value = value.squeeze(-1)

        # Approximate advantages from logits (normalized)
        # A(s,a) ≈ logits(a) - mean(logits)
        advantages = action_logits - action_logits.mean(dim=-1, keepdim=True)

        # Q(s,a) = V(s) + A(s,a)
        q_values = state_value.unsqueeze(-1) + advantages

        return q_values

    def evaluate_actions(self, x, actions):
        """
        Evaluate actions for PPO update.

        Args:
            x: Input tensor of shape (batch, channels, height, width)
            actions: Actions to evaluate of shape (batch,)

        Returns:
            log_prob: Log probability of actions
            entropy: Entropy of the action distribution
            value: State value or tuple of (extrinsic_value, intrinsic_value) if use_dual_critics
        """
        action_logits, value = self.forward(x)
        dist = Categorical(logits=action_logits)

        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()

        if self.use_dual_critics:
            extrinsic_value, intrinsic_value = value
            return log_prob, entropy, (extrinsic_value.squeeze(-1), intrinsic_value.squeeze(-1))
        else:
            return log_prob, entropy, value.squeeze(-1)


class ICMModule(nn.Module):
    """
    Intrinsic Curiosity Module (ICM) for exploration.

    ICM learns to predict the consequences of actions in a learned feature space.
    The prediction error serves as an intrinsic reward signal for curiosity-driven exploration.

    Components:
    - Feature Encoder: Extracts meaningful features φ(s) from observations
    - Inverse Model: Predicts action a_t given φ(s_t) and φ(s_{t+1})
    - Forward Model: Predicts φ(s_{t+1}) given φ(s_t) and a_t

    Reference: Curiosity-driven Exploration by Self-supervised Prediction (Pathak et al., 2017)
    """

    def __init__(self, input_shape, num_actions, feature_dim=288, encoding_size=256):
        """
        Initialize ICM module.

        Args:
            input_shape: Tuple (channels, height, width), e.g., (4, 84, 84)
            num_actions: Number of discrete actions (17 for Crafter)
            feature_dim: Dimensionality of learned feature space (default: 288)
            encoding_size: Size of intermediate encoding (default: 256)
        """
        super(ICMModule, self).__init__()

        self.input_shape = input_shape
        self.num_actions = num_actions
        self.feature_dim = feature_dim

        # Feature encoder: Lightweight CNN to extract features φ(s)
        # First define conv layers to calculate output size
        self.conv_layers = nn.Sequential(
            orthogonal_init(nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4)),
            nn.ReLU(),
            orthogonal_init(nn.Conv2d(32, 64, kernel_size=4, stride=2)),
            nn.ReLU(),
            orthogonal_init(nn.Conv2d(64, 64, kernel_size=3, stride=1)),
            nn.ReLU(),
        )

        # Calculate conv output size
        conv_out_size = self._get_conv_out_size(input_shape)

        # Complete feature encoder with flattening and FC layer
        self.feature_encoder = nn.Sequential(
            self.conv_layers,
            nn.Flatten(),
            orthogonal_init(nn.Linear(conv_out_size, feature_dim)),
            nn.ReLU()
        )

        # Inverse model: Predicts action from state transition
        # Input: concatenated φ(s_t) and φ(s_{t+1})
        # Output: action logits
        self.inverse_model = nn.Sequential(
            orthogonal_init(nn.Linear(feature_dim * 2, encoding_size)),
            nn.ReLU(),
            orthogonal_init(nn.Linear(encoding_size, num_actions))
        )

        # Forward model: Predicts next state features from current state and action
        # Input: φ(s_t) concatenated with one-hot encoded action
        # Output: predicted φ(s_{t+1})
        self.forward_model = nn.Sequential(
            orthogonal_init(nn.Linear(feature_dim + num_actions, encoding_size)),
            nn.ReLU(),
            orthogonal_init(nn.Linear(encoding_size, feature_dim))
        )

    def _get_conv_out_size(self, shape):
        """Calculate the output size of convolutional layers."""
        with torch.no_grad():
            dummy_input = torch.zeros(1, *shape)
            conv_out = self.conv_layers(dummy_input)
            return int(np.prod(conv_out.shape[1:]))

    def encode(self, obs):
        """
        Encode observations to feature space.

        Args:
            obs: Observations of shape (batch, channels, height, width)

        Returns:
            features: Encoded features of shape (batch, feature_dim)
        """
        return self.feature_encoder(obs)

    def predict_action(self, state_features, next_state_features):
        """
        Predict action from state transition (inverse model).

        Args:
            state_features: φ(s_t) of shape (batch, feature_dim)
            next_state_features: φ(s_{t+1}) of shape (batch, feature_dim)

        Returns:
            action_logits: Predicted action logits of shape (batch, num_actions)
        """
        # Concatenate current and next state features
        combined = torch.cat([state_features, next_state_features], dim=-1)
        return self.inverse_model(combined)

    def predict_next_state_features(self, state_features, actions):
        """
        Predict next state features from current state and action (forward model).

        Args:
            state_features: φ(s_t) of shape (batch, feature_dim)
            actions: Actions of shape (batch,) - discrete indices

        Returns:
            predicted_features: Predicted φ(s_{t+1}) of shape (batch, feature_dim)
        """
        # One-hot encode actions
        actions_onehot = F.one_hot(actions, num_classes=self.num_actions).float()

        # Concatenate state features and action
        combined = torch.cat([state_features, actions_onehot], dim=-1)
        return self.forward_model(combined)

    def forward(self, obs, next_obs, actions):
        """
        Full forward pass through ICM.

        Args:
            obs: Current observations of shape (batch, channels, height, width)
            next_obs: Next observations of shape (batch, channels, height, width)
            actions: Actions taken of shape (batch,)

        Returns:
            forward_loss: MSE between predicted and actual next state features
            inverse_loss: Cross-entropy loss for action prediction
            intrinsic_reward: Prediction error as curiosity signal
        """
        # Encode states
        state_features = self.encode(obs)
        next_state_features = self.encode(next_obs)

        # Inverse model loss: predict action from state transition
        predicted_action_logits = self.predict_action(state_features, next_state_features)
        inverse_loss = F.cross_entropy(predicted_action_logits, actions, reduction='none')

        # Forward model loss: predict next state features
        # Detach state_features to prevent gradients flowing back through encoder from forward model
        predicted_next_features = self.predict_next_state_features(state_features.detach(), actions)
        forward_loss = F.mse_loss(predicted_next_features, next_state_features.detach(), reduction='none')
        forward_loss = forward_loss.mean(dim=-1)  # Average over feature dimensions

        # Intrinsic reward is the forward model prediction error
        # Detach to prevent gradients during reward computation
        with torch.no_grad():
            intrinsic_reward = forward_loss.detach()

        return forward_loss, inverse_loss, intrinsic_reward

    def compute_intrinsic_reward(self, obs, next_obs, actions):
        """
        Compute intrinsic reward without training the model.

        Args:
            obs: Current observations of shape (batch, channels, height, width)
            next_obs: Next observations of shape (batch, channels, height, width)
            actions: Actions taken of shape (batch,)

        Returns:
            intrinsic_reward: Curiosity bonus of shape (batch,)
        """
        with torch.no_grad():
            state_features = self.encode(obs)
            next_state_features = self.encode(next_obs)
            predicted_next_features = self.predict_next_state_features(state_features, actions)

            # Prediction error as intrinsic reward
            intrinsic_reward = F.mse_loss(
                predicted_next_features,
                next_state_features,
                reduction='none'
            ).mean(dim=-1)

        return intrinsic_reward
