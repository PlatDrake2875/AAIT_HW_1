#!/bin/bash
# Launch script for SEE (Stable Error-seeking Exploration) experiments
#
# This script launches 15 training runs in parallel:
# - 5 configurations (Random, PPO+SEE, PPO+SEE+Replay, PPO+SEE+ICM, PPO+SEE+Attention)
# - 3 seeds per configuration
# - 200,000 steps per run
#
# Expected runtime: ~20-25 hours (all runs in parallel)
#
# Usage: bash scripts/launch_see_experiments.sh

set -e

echo "================================================================="
echo "LAUNCHING SEE EXPERIMENTS"
echo "================================================================="
echo
echo "Total experiments: 15 (5 configurations × 3 seeds)"
echo "Steps per experiment: 200,000"
echo "Expected runtime: ~20-25 hours (parallel execution)"
echo
echo "Configurations:"
echo "  1. Random baseline"
echo "  2. PPO + SEE (vanilla)"
echo "  3. PPO + SEE + Replay Buffer"
echo "  4. PPO + SEE + ICM"
echo "  5. PPO + SEE + Attention"
echo
echo "================================================================="
echo

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "ERROR: Virtual environment not found (.venv/)"
    echo "Please create virtual environment first."
    exit 1
fi

# Check if any training is already running
RUNNING=$(ps aux | grep "\.venv/bin/python train.py" | grep -v grep | wc -l)
if [ $RUNNING -gt 0 ]; then
    echo "WARNING: $RUNNING training job(s) already running!"
    echo
    read -p "Do you want to continue and launch more jobs? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Aborted."
        exit 1
    fi
fi

# Confirm launch
echo "This will launch 15 training jobs in the background."
echo "Log files will be created in logdir/"
echo
read -p "Continue? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 1
fi

echo
echo "================================================================="
echo "LAUNCHING EXPERIMENTS..."
echo "================================================================="
echo

# ========================================================================
# 1. RANDOM BASELINE (3 seeds)
# ========================================================================
echo "[1/5] Launching Random baseline (3 seeds)..."
for i in 1 2 3; do
    .venv/bin/python train.py \
        --agent-type random \
        --steps 200000 \
        --logdir logdir/200k_see_random/$i \
        > logdir/200k_see_random_${i}_train.log 2>&1 &
done
echo "  ✓ Started Random baseline (seeds 1-3)"
sleep 1

# ========================================================================
# 2. PPO + SEE (VANILLA)
# ========================================================================
echo "[2/5] Launching PPO+SEE vanilla (3 seeds)..."
for i in 1 2 3; do
    .venv/bin/python train.py \
        --agent-type ppo \
        --use-see \
        --steps 200000 \
        --logdir logdir/200k_see_ppo/$i \
        > logdir/200k_see_ppo_${i}_train.log 2>&1 &
done
echo "  ✓ Started PPO+SEE vanilla (seeds 1-3)"
sleep 1

# ========================================================================
# 3. PPO + SEE + REPLAY BUFFER
# ========================================================================
echo "[3/5] Launching PPO+SEE+Replay (3 seeds)..."
for i in 1 2 3; do
    .venv/bin/python train.py \
        --agent-type ppo \
        --use-see \
        --use-replay \
        --steps 200000 \
        --logdir logdir/200k_see_ppo_replay/$i \
        > logdir/200k_see_ppo_replay_${i}_train.log 2>&1 &
done
echo "  ✓ Started PPO+SEE+Replay (seeds 1-3)"
sleep 1

# ========================================================================
# 4. PPO + SEE + ICM
# ========================================================================
echo "[4/5] Launching PPO+SEE+ICM (3 seeds)..."
for i in 1 2 3; do
    .venv/bin/python train.py \
        --agent-type ppo \
        --use-see \
        --use-icm \
        --steps 200000 \
        --logdir logdir/200k_see_ppo_icm/$i \
        > logdir/200k_see_ppo_icm_${i}_train.log 2>&1 &
done
echo "  ✓ Started PPO+SEE+ICM (seeds 1-3)"
sleep 1

# ========================================================================
# 5. PPO + SEE + ATTENTION
# ========================================================================
echo "[5/5] Launching PPO+SEE+Attention (3 seeds)..."
for i in 1 2 3; do
    .venv/bin/python train.py \
        --agent-type ppo \
        --use-see \
        --use-attention \
        --attention-heads 4 \
        --attention-key-channels 16 \
        --steps 200000 \
        --logdir logdir/200k_see_ppo_attention/$i \
        > logdir/200k_see_ppo_attention_${i}_train.log 2>&1 &
done
echo "  ✓ Started PPO+SEE+Attention (seeds 1-3)"
sleep 2

echo
echo "================================================================="
echo "ALL EXPERIMENTS LAUNCHED!"
echo "================================================================="
echo
echo "✓ 15 training jobs running in background"
echo
echo "Log files:"
echo "  - logdir/200k_see_random_[1-3]_train.log"
echo "  - logdir/200k_see_ppo_[1-3]_train.log"
echo "  - logdir/200k_see_ppo_replay_[1-3]_train.log"
echo "  - logdir/200k_see_ppo_icm_[1-3]_train.log"
echo "  - logdir/200k_see_ppo_attention_[1-3]_train.log"
echo
echo "Monitor progress:"
echo "  bash scripts/monitor_see_training.sh"
echo
echo "Quick check:"
echo "  bash scripts/check_see_progress.sh"
echo
echo "Expected completion: ~20-25 hours"
echo
echo "================================================================="
