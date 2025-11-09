#!/bin/bash
# Quick test script to validate attention implementation

# Activate virtual environment
source .venv/bin/activate

echo "Quick test of self-attention implementation..."
echo "============================================="

# Test 1: Baseline without attention
echo -e "\n[1/3] Testing baseline PPO (no attention)..."
python train.py --agent-type ppo --steps 500 --eval-interval 500 --logdir logdir/quick_test/attention_baseline

# Test 2: Single-head attention
echo -e "\n[2/3] Testing PPO with single-head attention..."
python train.py --agent-type ppo --steps 500 --eval-interval 500 --use-attention --attention-heads 1 --logdir logdir/quick_test/attention_single

# Test 3: Multi-head attention
echo -e "\n[3/3] Testing PPO with 4-head attention..."
python train.py --agent-type ppo --steps 500 --eval-interval 500 --use-attention --attention-heads 4 --attention-key-channels 8 --logdir logdir/quick_test/attention_multi

echo -e "\n============================================="
echo "Attention tests completed successfully!"