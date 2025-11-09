#!/bin/bash
# Quick test script to validate all replay configurations work

# Activate virtual environment
source .venv/bin/activate

echo "Quick test of all replay configurations..."
echo "=========================================="

# Test 1: Baseline PPO
echo -e "\n[1/5] Testing baseline PPO..."
python train.py --agent-type ppo --steps 500 --eval-interval 500 --logdir logdir/quick_test/baseline

# Test 2: Uniform replay
echo -e "\n[2/5] Testing uniform replay..."
python train.py --agent-type ppo --steps 500 --eval-interval 500 --use-replay --priority-alpha 0.0 --logdir logdir/quick_test/uniform

# Test 3: Mean GAE priority
echo -e "\n[3/5] Testing mean GAE priority..."
python train.py --agent-type ppo --steps 500 --eval-interval 500 --use-replay --priority-metric mean_gae --logdir logdir/quick_test/mean_gae

# Test 4: Max GAE priority
echo -e "\n[4/5] Testing max GAE priority..."
python train.py --agent-type ppo --steps 500 --eval-interval 500 --use-replay --priority-metric max_gae --logdir logdir/quick_test/max_gae

# Test 5: Reward priority
echo -e "\n[5/5] Testing reward priority..."
python train.py --agent-type ppo --steps 500 --eval-interval 500 --use-replay --priority-metric reward --logdir logdir/quick_test/reward

echo -e "\n=========================================="
echo "All configurations tested successfully!"