#!/bin/bash
# Script to test and compare PPO with and without spatial self-attention

# Activate virtual environment
source .venv/bin/activate

# Create results directory
mkdir -p logdir/attention_comparison

echo "Testing PPO with Self-Attention..."
echo "==================================="

# 1. Baseline: Standard PPO without attention
echo -e "\n[1/4] Running baseline PPO (no attention)..."
python train.py \
    --agent-type ppo \
    --steps 5000 \
    --eval-interval 1000 \
    --logdir logdir/attention_comparison/baseline/0 &
PID1=$!

# 2. Single-head attention
echo -e "\n[2/4] Running PPO with single-head attention..."
python train.py \
    --agent-type ppo \
    --steps 5000 \
    --eval-interval 1000 \
    --use-attention \
    --attention-heads 1 \
    --attention-key-channels 8 \
    --logdir logdir/attention_comparison/attention_1head/0 &
PID2=$!

# 3. Multi-head attention (4 heads)
echo -e "\n[3/4] Running PPO with 4-head attention..."
python train.py \
    --agent-type ppo \
    --steps 5000 \
    --eval-interval 1000 \
    --use-attention \
    --attention-heads 4 \
    --attention-key-channels 8 \
    --logdir logdir/attention_comparison/attention_4head/0 &
PID3=$!

# 4. Attention with larger key dimension
echo -e "\n[4/4] Running PPO with attention (key_dim=16)..."
python train.py \
    --agent-type ppo \
    --steps 5000 \
    --eval-interval 1000 \
    --use-attention \
    --attention-heads 1 \
    --attention-key-channels 16 \
    --logdir logdir/attention_comparison/attention_key16/0 &
PID4=$!

echo -e "\nAll experiments launched. Waiting for completion..."
echo "PIDs: $PID1, $PID2, $PID3, $PID4"

# Wait for all processes to complete
wait $PID1
echo "Baseline PPO completed."
wait $PID2
echo "Single-head attention completed."
wait $PID3
echo "4-head attention completed."
wait $PID4
echo "Attention with key_dim=16 completed."

echo -e "\n==================================="
echo "All attention experiments completed!"
echo "Results saved in logdir/attention_comparison/"
echo ""
echo "To analyze results, run:"
echo "  python scripts/analyze_attention_results.py"