# SEE (Stable Error-seeking Exploration) Implementation

## Overview

This implementation adds **SEE (Stable Error-seeking Exploration)** from the paper "Learning to Explore in Diverse Reward Settings via Temporal-Difference-Error Maximization" (Griesbach et al., 2025) to the PPO agent.

SEE enables exploration by training a separate exploration policy to maximize TD-error, which helps the agent discover novel states and improve learning in sparse reward environments like Crafter.

## Core Components

### 1. **TD-Error Maximization**
The exploration objective is to maximize the absolute TD-error:
```
r_∆(s,a,s') = |r + γ max Q(s',a') - Q(s,a)|
```

### 2. **Policy Mixing**
Actions are selected using Boltzmann mixing between exploitation and exploration policies:
```
μ(a|s) ∝ exp(A(s,a) / τ)
```
where advantages depend on whether the action comes from exploitation or exploration policy.

### 3. **Maximum Update**
Episode-length agnostic Q-learning update:
```
∆^(k+1)(s,a) = max(r_∆, γ max ∆(s',a'))
```

### 4. **Fingerprinting**
The exploration network is conditioned on the exploitation network's parameters via fingerprinting:
- Uses 16 probe states/actions
- Evaluates exploitation Q-network on probes
- Creates embedding that captures exploitation policy state

## Usage

### Basic Usage

Train PPO with SEE enabled:

```bash
python train.py \
    --agent-type ppo \
    --use-see \
    --steps 200000 \
    --logdir logdir/ppo_see/1
```

### With Other Enhancements

SEE can be combined with ICM, Replay Buffer, and Attention:

```bash
# PPO + SEE + ICM
python train.py \
    --agent-type ppo \
    --use-see \
    --use-icm \
    --steps 200000 \
    --logdir logdir/ppo_see_icm/1

# PPO + SEE + Replay
python train.py \
    --agent-type ppo \
    --use-see \
    --use-replay \
    --steps 200000 \
    --logdir logdir/ppo_see_replay/1

# PPO + SEE + Attention
python train.py \
    --agent-type ppo \
    --use-see \
    --use-attention \
    --attention-heads 4 \
    --attention-key-channels 16 \
    --steps 200000 \
    --logdir logdir/ppo_see_attention/1
```

### Hyperparameters

All SEE hyperparameters can be configured via command-line arguments:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--use-see` | False | Enable SEE exploration |
| `--see-probe-states` | 16 | Number of probe states for fingerprinting |
| `--see-mixing-lambda` | 0.5 | Policy mixing weight (1=pure exploration, 0=pure exploitation) |
| `--see-temperature` | 1.0 | Temperature for Boltzmann policy mixing |
| `--see-learning-rate` | 2.5e-4 | Learning rate for exploration network |

### Example with Custom Hyperparameters

```bash
python train.py \
    --agent-type ppo \
    --use-see \
    --see-probe-states 32 \
    --see-mixing-lambda 0.7 \
    --see-temperature 0.5 \
    --see-learning-rate 1e-4 \
    --steps 200000 \
    --logdir logdir/ppo_see_custom/1
```

## Implementation Details

### File Structure

- **`src/see_module.py`**: Core SEE implementation
  - `FingerprintingModule`: Generates embeddings from exploitation network
  - `ExplorationActorCritic`: Separate actor-critic for exploration
  - `SEEModule`: Main orchestrator for SEE components

- **`src/networks.py`**: Extended ActorCritic with Q-value support
  - Added `get_q_values()` method to approximate Q(s,a) from V(s)

- **`src/ppo_agent.py`**: Integrated SEE into PPO
  - Modified `act()` for policy mixing
  - Added `_train_see()` for exploration network training
  - Extended save/load for SEE state

- **`train.py`**: Added SEE command-line arguments and logging

### Training Statistics

When SEE is enabled, additional statistics are logged:

- `see_exploration_loss`: MSE loss for ∆-value prediction
- `see_policy_entropy`: Entropy of exploration policy
- `exploration_reward_mean`: Mean absolute TD-error
- `exploration_reward_std`: Std of absolute TD-error

### Computational Cost

SEE approximately doubles the network parameters:
- Exploitation network: ~1.69M parameters
- Exploration network: ~1.71M parameters (includes fingerprint input)

Training time increases by ~10-15% due to additional forward/backward passes.

## Expected Results

Based on the paper's findings, SEE is expected to:

1. **Improve exploration** in sparse reward environments
2. **Synergize with ICM**: Both focus on novelty/exploration
3. **Work in diverse reward settings**: Dense, sparse, and exploration-adverse

### Comparison with ICM

| Method | Mechanism | Reward Signal | Characteristics |
|--------|-----------|---------------|-----------------|
| **ICM** | Forward prediction error | Novel state discovery | Good for dense rewards |
| **SEE** | TD-error maximization | Uncertain value regions | Better for sparse rewards |

## Testing

Run a quick test to verify installation:

```bash
# Test SEE module
python -c "
from src.see_module import SEEModule
see = SEEModule((4, 84, 84), 17, 'cpu')
print('✓ SEE module working')
"

# Test PPO + SEE
python -c "
from src.ppo_agent import PPOAgent
agent = PPOAgent((4, 84, 84), 17, 'cpu', n_steps=128, use_see=True)
print('✓ PPO + SEE integration working')
"
```

## Experiment Ideas

1. **Compare SEE vs ICM**:
   ```bash
   # Run PPO+ICM and PPO+SEE with 3 seeds each
   for i in 1 2 3; do
       python train.py --use-icm --logdir logdir/icm/$i &
       python train.py --use-see --logdir logdir/see/$i &
   done
   ```

2. **Test SEE+ICM combination**:
   ```bash
   python train.py --use-see --use-icm --logdir logdir/see_icm/1
   ```

3. **Ablation study on mixing lambda**:
   ```bash
   for lambda in 0.0 0.25 0.5 0.75 1.0; do
       python train.py --use-see --see-mixing-lambda $lambda \
           --logdir logdir/see_lambda_$lambda/1
   done
   ```

## Reference

```
@article{griesbach2025see,
  title={Learning to Explore in Diverse Reward Settings via Temporal-Difference-Error Maximization},
  author={Griesbach, Sebastian et al.},
  year={2025}
}
```

## Notes

- SEE requires next observations to be stored in the buffer (enabled automatically)
- The exploration network is trained after the exploitation network each update
- Policy mixing happens during action selection in `act()`
- Fingerprinting creates dependency between exploitation and exploration objectives
- Maximum update makes exploration learning episode-length agnostic

## Troubleshooting

**Issue**: Training is slow
**Solution**: SEE adds computational overhead. Consider reducing `--see-probe-states` from 16 to 8.

**Issue**: Exploration not happening
**Solution**: Increase `--see-mixing-lambda` (higher = more exploration)

**Issue**: Training is unstable
**Solution**: Reduce `--see-temperature` for less stochastic policy mixing

**Issue**: No improvement over baseline
**Solution**: SEE works best in sparse reward settings. Try combining with --use-icm or increasing training steps.
