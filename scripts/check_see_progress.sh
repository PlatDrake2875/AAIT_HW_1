#!/bin/bash
# Quick check of SEE training progress
# Simplified version showing only summary statistics

echo "SEE Experiments Progress"
echo "========================"
echo

# Count running processes
RUNNING=$(ps aux | grep "\.venv/bin/python train.py" | grep "200k_see" | grep -v grep | wc -l)
echo "Running: $RUNNING / 15 processes"

# Count completed experiments (>= 1050 episodes)
COMPLETED=0
TOTAL=0

for exp in "200k_see_random" "200k_see_ppo" "200k_see_ppo_replay" "200k_see_ppo_icm" "200k_see_ppo_attention"; do
    for i in 1 2 3; do
        TOTAL=$((TOTAL + 1))
        if [ -f "logdir/$exp/$i/stats.jsonl" ]; then
            episodes=$(wc -l < "logdir/$exp/$i/stats.jsonl")
            if [ $episodes -ge 1050 ]; then
                COMPLETED=$((COMPLETED + 1))
            fi
        fi
    done
done

echo "Completed: $COMPLETED / $TOTAL experiments"
echo

# Show detailed status
for exp in 200k_see_random 200k_see_ppo 200k_see_ppo_replay 200k_see_ppo_icm 200k_see_ppo_attention; do
    echo -n "$exp: "
    for i in 1 2 3; do
        if [ -f "logdir/$exp/$i/stats.jsonl" ]; then
            episodes=$(wc -l < "logdir/$exp/$i/stats.jsonl")
            if [ $episodes -ge 1050 ]; then
                echo -n "  Seed $i: ✓"
            else
                echo -n "  Seed $i: $episodes"
            fi
        else
            echo -n "  Seed $i: -"
        fi
    done
    echo
done

echo
if [ $COMPLETED -eq 15 ]; then
    echo "✓ All experiments complete! Run: bash scripts/run_see_analysis_when_complete.sh"
else
    echo "⏳ Training in progress. For details: bash scripts/monitor_see_training.sh"
fi
