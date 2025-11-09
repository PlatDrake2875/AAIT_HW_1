#!/bin/bash
# Monitor attention-based training progress

echo "========================================================================="
echo "ATTENTION-BASED TRAINING - PROGRESS MONITOR"
echo "========================================================================="
echo

# Check running processes
RUNNING=$(ps aux | grep ".venv/bin/python train.py" | grep "attention" | grep -v grep | wc -l)
echo "Running processes: $RUNNING/9"
echo

# Function to check experiment progress
check_experiment() {
    exp_name=$1
    echo "====================================================================="
    echo "$exp_name:"
    for i in 1 2 3; do
        if [ -f "logdir/$exp_name/$i/stats.jsonl" ]; then
            episodes=$(wc -l < "logdir/$exp_name/$i/stats.jsonl")
            if [ -s "logdir/$exp_name/$i/stats.jsonl" ]; then
                latest_reward=$(tail -1 "logdir/$exp_name/$i/stats.jsonl" | jq -r '.reward // 0')
                echo "  Seed $i: $episodes episodes, latest reward: $latest_reward"
            else
                echo "  Seed $i: Starting..."
            fi
        else
            echo "  Seed $i: Not started yet"
        fi
    done
    echo
}

# Check all experiments
check_experiment "200k_attention_ppo"
check_experiment "200k_attention_ppo_replay"
check_experiment "200k_attention_ppo_icm"

echo "====================================================================="
echo "To check detailed progress, run:"
echo "  tail -f logdir/200k_attention_ppo_1_train.log"
echo
echo "Expected completion time: 6-12 hours from start"
echo "====================================================================="
