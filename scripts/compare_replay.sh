#!/bin/bash
# Script to compare different replay configurations for PPO

# Activate virtual environment
source .venv/bin/activate

# Create results directory
mkdir -p logdir/comparison

echo "Starting PPO replay comparison experiments..."
echo "============================================"

# 1. Baseline: Standard PPO (no replay)
echo -e "\n1. Running baseline PPO (no replay)..."
python train.py \
    --agent-type ppo \
    --steps 10000 \
    --eval-interval 2500 \
    --logdir logdir/comparison/baseline/0 &
PID1=$!

# 2. Uniform replay (alpha=0)
echo -e "\n2. Running PPO with uniform replay (alpha=0)..."
python train.py \
    --agent-type ppo \
    --steps 10000 \
    --eval-interval 2500 \
    --use-replay \
    --priority-alpha 0.0 \
    --logdir logdir/comparison/uniform_replay/0 &
PID2=$!

# 3. Prioritized replay with mean GAE
echo -e "\n3. Running PPO with prioritized replay (mean GAE)..."
python train.py \
    --agent-type ppo \
    --steps 10000 \
    --eval-interval 2500 \
    --use-replay \
    --priority-metric mean_gae \
    --priority-alpha 0.6 \
    --logdir logdir/comparison/prioritized_mean_gae/0 &
PID3=$!

# 4. Prioritized replay with max GAE
echo -e "\n4. Running PPO with prioritized replay (max GAE)..."
python train.py \
    --agent-type ppo \
    --steps 10000 \
    --eval-interval 2500 \
    --use-replay \
    --priority-metric max_gae \
    --priority-alpha 0.6 \
    --logdir logdir/comparison/prioritized_max_gae/0 &
PID4=$!

# 5. Prioritized replay with reward metric
echo -e "\n5. Running PPO with prioritized replay (reward)..."
python train.py \
    --agent-type ppo \
    --steps 10000 \
    --eval-interval 2500 \
    --use-replay \
    --priority-metric reward \
    --priority-alpha 0.6 \
    --logdir logdir/comparison/prioritized_reward/0 &
PID5=$!

echo -e "\nAll experiments launched. Waiting for completion..."
echo "PIDs: $PID1, $PID2, $PID3, $PID4, $PID5"

# Wait for all processes to complete
wait $PID1
echo "Baseline PPO completed."
wait $PID2
echo "Uniform replay completed."
wait $PID3
echo "Prioritized replay (mean GAE) completed."
wait $PID4
echo "Prioritized replay (max GAE) completed."
wait $PID5
echo "Prioritized replay (reward) completed."

echo -e "\n============================================"
echo "All experiments completed!"
echo "Results saved in logdir/comparison/"
echo ""
echo "To analyze results, run:"
echo "  python scripts/analyze_results.py"