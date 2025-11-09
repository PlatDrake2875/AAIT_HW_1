"""
Prioritized Experience Replay Buffer for PPO with trajectory-level prioritization.
"""

import numpy as np
import torch
from collections import deque
from typing import Dict, Tuple, List, Optional


class PrioritizedReplayBuffer:
    """
    Buffer for storing and sampling trajectories with priorities.

    Supports multiple priority metrics and importance sampling corrections.
    """

    def __init__(
        self,
        max_trajectories: int,
        observation_shape: Tuple[int, ...],
        device: torch.device,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_end: float = 1.0,
        beta_anneal_steps: int = 100000,
    ):
        """
        Initialize prioritized replay buffer.

        Args:
            max_trajectories: Maximum number of trajectories to store
            observation_shape: Shape of observations
            device: PyTorch device
            alpha: Prioritization exponent (0 = uniform, 1 = full prioritization)
            beta_start: Initial importance sampling correction
            beta_end: Final importance sampling correction
            beta_anneal_steps: Steps to anneal beta from start to end
        """
        self.max_trajectories = max_trajectories
        self.observation_shape = observation_shape
        self.device = device
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_anneal_steps = beta_anneal_steps

        # Storage
        self.trajectories = deque(maxlen=max_trajectories)
        self.priorities = deque(maxlen=max_trajectories)

        # Statistics
        self.total_steps = 0
        self._max_priority = 1.0

    def add_trajectory(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        values: torch.Tensor,
        log_probs: torch.Tensor,
        dones: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        priority: Optional[float] = None,
    ):
        """
        Add a completed trajectory to the buffer.

        Args:
            observations: Trajectory observations
            actions: Actions taken
            rewards: Rewards received
            values: Value estimates
            log_probs: Log probabilities of actions
            dones: Episode termination flags
            advantages: GAE advantages
            returns: Discounted returns
            priority: Initial priority (if None, use max priority)
        """
        trajectory = {
            'observations': observations.detach().cpu(),
            'actions': actions.detach().cpu(),
            'rewards': rewards.detach().cpu(),
            'values': values.detach().cpu(),
            'log_probs': log_probs.detach().cpu(),
            'dones': dones.detach().cpu(),
            'advantages': advantages.detach().cpu(),
            'returns': returns.detach().cpu(),
            'length': len(observations),
        }

        # Use max priority for new trajectories to ensure they get sampled
        if priority is None:
            priority = self._max_priority

        self.trajectories.append(trajectory)
        self.priorities.append(priority)

        # Update max priority
        self._max_priority = max(self._max_priority, priority)

    def compute_trajectory_priority(
        self,
        trajectory: Dict[str, torch.Tensor],
        metric: str = 'mean_gae'
    ) -> float:
        """
        Compute priority for a trajectory based on specified metric.

        Args:
            trajectory: Trajectory dictionary
            metric: Priority metric ('mean_gae', 'max_gae', 'max_td', 'reward')

        Returns:
            Priority value (always positive)
        """
        if metric == 'mean_gae':
            # Mean absolute advantage
            priority = torch.abs(trajectory['advantages']).mean().item()
        elif metric == 'max_gae':
            # Maximum absolute advantage
            priority = torch.abs(trajectory['advantages']).max().item()
        elif metric == 'max_td':
            # Maximum TD error
            td_errors = torch.abs(trajectory['returns'] - trajectory['values'])
            priority = td_errors.max().item()
        elif metric == 'reward':
            # Total reward (normalized later)
            priority = trajectory['rewards'].sum().item()
        else:
            raise ValueError(f"Unknown priority metric: {metric}")

        # Ensure non-zero priority
        return max(priority, 1e-6)

    def sample(
        self,
        num_trajectories: int,
        current_step: Optional[int] = None
    ) -> Tuple[List[Dict[str, torch.Tensor]], List[int], torch.Tensor]:
        """
        Sample trajectories based on priorities.

        Args:
            num_trajectories: Number of trajectories to sample
            current_step: Current training step (for beta annealing)

        Returns:
            sampled_trajectories: List of trajectory dictionaries
            indices: Indices of sampled trajectories
            is_weights: Importance sampling weights
        """
        if len(self.trajectories) == 0:
            return [], [], torch.tensor([])

        # Limit sampling to available trajectories
        num_trajectories = min(num_trajectories, len(self.trajectories))

        # Convert priorities to numpy array
        priorities = np.array(self.priorities, dtype=np.float32)

        # Compute sampling probabilities
        if self.alpha == 0:
            # Uniform sampling
            probs = np.ones_like(priorities) / len(priorities)
        else:
            # Prioritized sampling
            probs = priorities ** self.alpha
            probs = probs / probs.sum()

        # Sample indices
        indices = np.random.choice(
            len(self.trajectories),
            size=num_trajectories,
            replace=False,  # No replacement for trajectory-level sampling
            p=probs
        )

        # Compute importance sampling weights
        if current_step is not None:
            # Anneal beta
            beta_progress = min(current_step / self.beta_anneal_steps, 1.0)
            beta = self.beta_start + beta_progress * (self.beta_end - self.beta_start)
        else:
            beta = self.beta_end

        # IS weights
        is_weights = np.power(len(self.trajectories) * probs[indices], -beta)
        is_weights = is_weights / is_weights.max()  # Normalize
        is_weights = torch.tensor(is_weights, dtype=torch.float32, device=self.device)

        # Get sampled trajectories
        sampled_trajectories = []
        for idx in indices:
            trajectory = self.trajectories[idx]
            # Move back to device
            device_trajectory = {
                key: val.to(self.device) if isinstance(val, torch.Tensor) else val
                for key, val in trajectory.items()
            }
            sampled_trajectories.append(device_trajectory)

        self.total_steps += 1

        return sampled_trajectories, indices.tolist(), is_weights

    def update_priorities(self, indices: List[int], new_priorities: List[float]):
        """
        Update priorities for specific trajectories.

        Args:
            indices: Indices of trajectories to update
            new_priorities: New priority values
        """
        for idx, priority in zip(indices, new_priorities):
            if 0 <= idx < len(self.priorities):
                self.priorities[idx] = max(priority, 1e-6)
                self._max_priority = max(self._max_priority, priority)

    def __len__(self) -> int:
        """Return number of stored trajectories."""
        return len(self.trajectories)

    def clear(self):
        """Clear all stored trajectories."""
        self.trajectories.clear()
        self.priorities.clear()
        self._max_priority = 1.0

    def get_statistics(self) -> Dict[str, float]:
        """
        Get buffer statistics for logging.

        Returns:
            Dictionary with buffer statistics
        """
        if len(self.priorities) == 0:
            return {
                'buffer_size': 0,
                'mean_priority': 0.0,
                'max_priority': 0.0,
                'min_priority': 0.0,
            }

        priorities = np.array(self.priorities)
        return {
            'buffer_size': len(self.trajectories),
            'mean_priority': priorities.mean(),
            'max_priority': priorities.max(),
            'min_priority': priorities.min(),
            'priority_std': priorities.std(),
        }