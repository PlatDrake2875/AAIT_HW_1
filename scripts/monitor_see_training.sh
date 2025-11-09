#!/bin/bash
# Monitor SEE (Stable Error-seeking Exploration) training progress
#
# This script checks the status of all SEE training jobs
# and displays current progress for each experiment.
#
# Usage: bash scripts/monitor_see_training.sh

echo "================================================================="
echo "SEE TRAINING PROGRESS MONITOR"
echo "================================================================="
echo

# Function to check experiment progress
check_experiment() {
    exp_name=$1
    display_name=$2

    echo "[$display_name]"
    echo "--------------------------------"

    # Check if directory exists
    if [ ! -d "logdir/$exp_name" ]; then
        echo "  Status: Not started (directory not found)"
        echo
        return
    fi

    # Check each seed
    for i in 1 2 3; do
        if [ -f "logdir/$exp_name/$i/stats.jsonl" ]; then
            episodes=$(wc -l < "logdir/$exp_name/$i/stats.jsonl")
            latest_reward=$(tail -1 "logdir/$exp_name/$i/stats.jsonl" | jq -r '.reward' 2>/dev/null || echo "N/A")

            # Check if completed (~1,100 episodes for 200k steps)
            if [ $episodes -ge 1050 ]; then
                status="✓ COMPLETE"
            elif [ $episodes -gt 0 ]; then
                percent=$((episodes * 100 / 1100))
                status="⏳ ${percent}%"
            else
                status="⚠ STARTED"
            fi

            echo "  Seed $i: $episodes episodes | Latest reward: $latest_reward | $status"
        else
            echo "  Seed $i: Not started yet"
        fi
    done
    echo
}

# Count running processes
RUNNING=$(ps aux | grep "\.venv/bin/python train.py" | grep "200k_see" | grep -v grep | wc -l)
echo "Running training processes: $RUNNING / 15"
echo

# Expected completion
if [ $RUNNING -eq 0 ]; then
    echo "Status: ⏹ All training complete (or not started)"
elif [ $RUNNING -eq 15 ]; then
    echo "Status: ▶ All 15 jobs running"
else
    echo "Status: ⚠ Partial ($RUNNING jobs running)"
fi
echo
echo "================================================================="
echo

# Check each experiment
check_experiment "200k_see_random" "1. Random Baseline"
check_experiment "200k_see_ppo" "2. PPO + SEE (vanilla)"
check_experiment "200k_see_ppo_replay" "3. PPO + SEE + Replay"
check_experiment "200k_see_ppo_icm" "4. PPO + SEE + ICM"
check_experiment "200k_see_ppo_attention" "5. PPO + SEE + Attention"

echo "================================================================="
echo "SUMMARY"
echo "================================================================="
echo

# Count completed experiments
COMPLETED=0
for exp in "200k_see_random" "200k_see_ppo" "200k_see_ppo_replay" "200k_see_ppo_icm" "200k_see_ppo_attention"; do
    for i in 1 2 3; do
        if [ -f "logdir/$exp/$i/stats.jsonl" ]; then
            episodes=$(wc -l < "logdir/$exp/$i/stats.jsonl")
            if [ $episodes -ge 1050 ]; then
                COMPLETED=$((COMPLETED + 1))
            fi
        fi
    done
done

echo "Completed: $COMPLETED / 15 experiments"
echo

if [ $COMPLETED -eq 15 ]; then
    echo "✓ ALL EXPERIMENTS COMPLETE!"
    echo
    echo "Run analysis with:"
    echo "  bash scripts/run_see_analysis_when_complete.sh"
elif [ $RUNNING -gt 0 ]; then
    echo "⏳ Training in progress..."
    echo
    echo "Check again later with:"
    echo "  bash scripts/monitor_see_training.sh"
fi

echo
echo "================================================================="
