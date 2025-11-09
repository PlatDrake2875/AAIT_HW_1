#!/bin/bash
# Quick script to check training progress

echo "==================================================================="
echo "CRAFTER PPO TRAINING - PROGRESS CHECK"
echo "==================================================================="
echo ""

for run in logdir/random_agent/1 logdir/ppo_agent/1 logdir/ppo_agent/2 logdir/ppo_agent/3; do
    if [ -f "$run/stats.jsonl" ]; then
        episodes=$(wc -l < "$run/stats.jsonl")
        latest_reward=$(tail -1 "$run/stats.jsonl" | python3 -c "import sys, json; print(json.load(sys.stdin)['reward'])" 2>/dev/null || echo "N/A")
        filesize=$(du -h "$run/stats.jsonl" | cut -f1)

        echo "$(basename $(dirname $run))/$(basename $run):"
        echo "  Episodes: $episodes"
        echo "  Latest reward: $latest_reward"
        echo "  Log size: $filesize"
        echo ""
    else
        echo "$(basename $(dirname $run))/$(basename $run): No data yet"
        echo ""
    fi
done

echo "==================================================================="
echo "To get detailed stats, run:"
echo "  uv run python analysis/compute_metrics.py --random logdir/random_agent/1 --ppo logdir/ppo_agent/1 logdir/ppo_agent/2 logdir/ppo_agent/3"
echo "==================================================================="
