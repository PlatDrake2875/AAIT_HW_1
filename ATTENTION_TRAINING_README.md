# Attention-Based Experiments - Training in Progress

## Current Status

**9 training jobs running** (3 methods × 3 seeds each)

### Configuration
- **Attention Type**: Multi-head Spatial Self-Attention
- **Attention Heads**: 4
- **Key Channels**: 16
- **Training Steps**: 200,000 per experiment
- **Estimated Time**: 6-12 hours total

## Experiments Running

### 1. PPO + Attention (3 seeds)
- Logdir: `logdir/200k_attention_ppo/1`, `/2`, `/3`
- Standard PPO with 4-head spatial attention

### 2. PPO + Replay Buffer + Attention (3 seeds)
- Logdir: `logdir/200k_attention_ppo_replay/1`, `/2`, `/3`
- PPO with prioritized experience replay and attention

### 3. PPO + ICM + Attention (3 seeds)
- Logdir: `logdir/200k_attention_ppo_icm/1`, `/2`, `/3`
- PPO with Intrinsic Curiosity Module and attention

## Monitoring Progress

### Quick Check
```bash
./monitor_attention_training.sh
```

### Detailed Logs
```bash
# Watch specific experiment
tail -f logdir/200k_attention_ppo_1_train.log

# Check episode count
wc -l logdir/200k_attention_ppo/*/stats.jsonl
```

### Expected Episodes
- PPO: ~1,100 episodes per seed
- PPO+Replay: ~1,100 episodes per seed
- PPO+ICM: ~1,130 episodes per seed

## Folder Structure

```
analysis_output/
├── no_attention/          # Results from non-attention experiments
│   ├── comparative_rewards.png
│   ├── crafter_scores.png
│   ├── achievement_comparison.png
│   ├── achievement_heatmap.png
│   ├── top_achievements.png
│   ├── episode_lengths.png
│   ├── ANALYSIS_REPORT.md
│   ├── summary_table.txt
│   ├── comparison_table.txt
│   └── achievement_table.txt
│
└── attention/             # Will contain attention results (after training)
    └── (plots and reports will be generated here)
```

## After Training Completes

### Step 1: Verify All Experiments Finished
```bash
./monitor_attention_training.sh
```

Ensure all experiments show ~1,100-1,130 episodes completed.

### Step 2: Generate Attention Analysis
```bash
source .venv/bin/activate
python analysis/comprehensive_analysis_attention.py \
    --logdir logdir \
    --output-dir analysis_output/attention
```

### Step 3: Generate Comparative Analysis (Attention vs No Attention)
```bash
python analysis/compare_attention_vs_no_attention.py \
    --output-dir analysis_output
```

This will create:
- `analysis_output/attention_vs_no_attention_comparison.md`
- `analysis_output/attention_impact_analysis.png`

## What to Expect

### Hypothesis: Attention Should Help With
1. **Spatial reasoning**: Better understanding of object locations
2. **Long-range dependencies**: Focusing on relevant parts of the visual field
3. **Complex achievements**: Tool crafting and combat (which require precise spatial awareness)

### Potential Trade-offs
- **Training time**: Attention adds computational overhead (~1.2-1.5x slower)
- **Sample efficiency**: May need more episodes to learn attention weights
- **Stability**: Could be more variable across seeds

## Baseline (No Attention) Results

For comparison, here are the no-attention results:

| Method | Crafter Score | Average Return |
|--------|--------------|----------------|
| Random | 1.55% ±0.03% | 1.39 ±1.22 |
| PPO | 3.04% ±0.11% | 2.93 ±1.37 |
| PPO+Replay | **3.27%** ±0.18% | **3.23** ±1.34 |
| PPO+ICM | 2.90% ±0.07% | 2.87 ±1.27 |

**Winner**: PPO+Replay (111% improvement over random)

## Questions to Answer

After attention experiments complete:

1. Does attention improve overall Crafter scores?
2. Which method benefits most from attention (PPO, Replay, or ICM)?
3. Does attention help with specific achievements (combat, tool crafting)?
4. What is the computational cost vs performance trade-off?
5. How does attention affect training stability (variance across seeds)?

## Troubleshooting

### Training Stopped?
```bash
# Check processes
ps aux | grep ".venv/bin/python train.py" | grep attention

# Restart if needed (example for PPO)
for i in 1 2 3; do
    .venv/bin/python train.py --agent-type ppo \
        --use-attention --attention-heads 4 --attention-key-channels 16 \
        --steps 200000 --logdir logdir/200k_attention_ppo/$i \
        > logdir/200k_attention_ppo_${i}_train.log 2>&1 &
done
```

### Check for Errors
```bash
# Check logs for errors
grep -i "error\|exception\|traceback" logdir/200k_attention_ppo_*_train.log
```

### Disk Space
```bash
# Monitor disk usage
du -sh logdir/200k_attention_*
```

## Contact & Notes

- Started: 2025-11-09
- Configuration: 4 heads, 16 key channels
- GPU: Auto-detected (CUDA if available)
- Total expected disk usage: ~2-3 GB for all experiments

---

**Note**: Training is running in the background. You can safely close this terminal and come back later to check progress.
