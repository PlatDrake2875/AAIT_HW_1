# SEE Experiments - Training and Analysis Guide

## Overview

This guide provides complete instructions for running SEE (Stable Error-seeking Exploration) experiments, monitoring training progress, and generating comprehensive analysis reports.

**SEE** is a novel exploration method that maximizes temporal-difference errors to discover uncertain value regions, enabling more effective exploration in sparse reward environments like Crafter.

## Quick Start

```bash
# 1. Launch all experiments (15 runs: 5 configs × 3 seeds)
bash scripts/launch_see_experiments.sh

# 2. Monitor progress
bash scripts/monitor_see_training.sh

# 3. Quick status check
bash scripts/check_see_progress.sh

# 4. Run analysis when complete
bash scripts/run_see_analysis_when_complete.sh
```

---

## Experimental Design

### Configurations

We evaluate 5 different configurations, each with 3 random seeds:

| # | Configuration | Description | Key Features |
|---|---------------|-------------|--------------|
| 1 | **Random** | Random baseline | No learning, pure exploration |
| 2 | **PPO+SEE** | Vanilla SEE | TD-error maximization |
| 3 | **PPO+SEE+Replay** | SEE + Experience Replay | Improved sample efficiency |
| 4 | **PPO+SEE+ICM** | SEE + Intrinsic Curiosity | Dual exploration objectives |
| 5 | **PPO+SEE+Attention** | SEE + Spatial Attention | Enhanced visual processing |

### Training Parameters

- **Total Experiments:** 15 (5 configs × 3 seeds)
- **Steps per Run:** 200,000
- **Expected Runtime:** ~20-25 hours (all runs in parallel)
- **Episodes per Run:** ~1,100
- **Hardware:** Runs on CPU (GPU optional but not required)

### Directory Structure

```
logdir/
├── 200k_see_random/
│   ├── 1/stats.jsonl
│   ├── 2/stats.jsonl
│   └── 3/stats.jsonl
├── 200k_see_ppo/
│   ├── 1/stats.jsonl
│   ├── 2/stats.jsonl
│   └── 3/stats.jsonl
├── 200k_see_ppo_replay/
│   └── ...
├── 200k_see_ppo_icm/
│   └── ...
└── 200k_see_ppo_attention/
    └── ...
```

---

## Step-by-Step Instructions

### Step 1: Launch Experiments

**Launch all 15 training runs in parallel:**

```bash
bash scripts/launch_see_experiments.sh
```

This script will:
- Check for existing virtual environment
- Warn if training jobs are already running
- Ask for confirmation before launching
- Start all 15 experiments in the background
- Create log files in `logdir/`

**Log Files:**
- Training logs: `logdir/200k_see_*_[1-3]_train.log`
- Episode stats: `logdir/200k_see_*/[1-3]/stats.jsonl`

### Step 2: Monitor Training

**Detailed monitoring (recommended):**

```bash
bash scripts/monitor_see_training.sh
```

**Output example:**
```
=================================================================
SEE TRAINING PROGRESS MONITOR
=================================================================

Running training processes: 15 / 15

[1. Random Baseline]
--------------------------------
  Seed 1: 450 episodes | Latest reward: 3.2 | ⏳ 41%
  Seed 2: 520 episodes | Latest reward: 2.8 | ⏳ 47%
  Seed 3: 380 episodes | Latest reward: 3.5 | ⏳ 35%
...
```

**Quick status check:**

```bash
bash scripts/check_see_progress.sh
```

**Output example:**
```
SEE Experiments Progress
========================

Running: 15 / 15 processes
Completed: 3 / 15 experiments

200k_see_random:   Seed 1: ✓  Seed 2: 520  Seed 3: 380
200k_see_ppo:      Seed 1: ✓  Seed 2: ✓    Seed 3: 890
...
```

### Step 3: Wait for Completion

**Training is complete when:**
- All 15 seeds reach ≥1050 episodes
- Expected time: 20-25 hours
- Check periodically with monitoring scripts

**Tips:**
- Use `tmux` or `screen` for long-running sessions
- Monitor system resources with `htop`
- Check disk space regularly

### Step 4: Run Analysis

**Once training is complete, run the full analysis pipeline:**

```bash
bash scripts/run_see_analysis_when_complete.sh
```

This automated script runs:
1. **Comprehensive plots** (6 types)
2. **Statistical tables** (3 files)
3. **Comparative report**
4. **Final summary document**

**The script will:**
- Check completion status
- Warn if data is incomplete
- Generate all analysis outputs
- Provide file locations

---

## Analysis Outputs

### Generated Files

**Plots (analysis_output/see/):**
- `comparative_rewards.png` - Reward curves over training
- `crafter_scores.png` - Crafter score comparison
- `achievement_comparison.png` - Achievement unlock rates
- `episode_lengths.png` - Episode length distribution
- `achievement_heatmap.png` - Detailed achievement heatmap
- `top_achievements.png` - Top achievements by configuration

**Tables (analysis_output/see/):**
- `summary_table.txt` - Summary statistics (scores, returns, lengths)
- `achievement_table.txt` - Detailed achievement success rates
- `comparison_table.txt` - Improvement vs Random baseline

**Reports:**
- `analysis_output/see/SEE_COMPARISON.md` - Comparative analysis
- `SEE_FINAL_SUMMARY.md` - Final comprehensive summary

### Viewing Results

**View plots:**
```bash
ls analysis_output/see/*.png
# Use image viewer: eog, feh, or open with file manager
```

**Read tables:**
```bash
cat analysis_output/see/summary_table.txt
cat analysis_output/see/achievement_table.txt
cat analysis_output/see/comparison_table.txt
```

**Read reports:**
```bash
cat analysis_output/see/SEE_COMPARISON.md
cat SEE_FINAL_SUMMARY.md
```

---

## Troubleshooting

### Training Issues

**Problem: Training jobs not starting**
```bash
# Check virtual environment
ls .venv/bin/python

# Check if Python packages installed
.venv/bin/python -c "import crafter"
```

**Problem: Training crashed**
```bash
# Check training logs
tail -50 logdir/200k_see_ppo_1_train.log

# Restart specific seed
.venv/bin/python train.py \
    --agent-type ppo \
    --use-see \
    --steps 200000 \
    --logdir logdir/200k_see_ppo/1
```

**Problem: Slow training**
```bash
# Check CPU usage
htop

# Reduce parallel jobs if CPU overloaded
# Kill some jobs and restart fewer at a time
```

### Monitoring Issues

**Problem: "No data found"**
```bash
# Check if stats.jsonl exists
ls logdir/200k_see_ppo/1/stats.jsonl

# Check if episodes are being logged
tail logdir/200k_see_ppo/1/stats.jsonl
```

**Problem: Episode count not increasing**
```bash
# Check if training process is running
ps aux | grep "train.py"

# Check training log for errors
tail -100 logdir/200k_see_ppo_1_train.log
```

### Analysis Issues

**Problem: Analysis fails with "No data found"**
```bash
# Verify all experiment directories exist
ls logdir/200k_see_*

# Check completion status
bash scripts/check_see_progress.sh

# Run analysis on partial data (if needed)
# Edit script or run manually
```

**Problem: Missing plots or tables**
```bash
# Check analysis output directory
ls -la analysis_output/see/

# Re-run specific analysis script
.venv/bin/python analysis/comprehensive_analysis_see.py
```

---

## Advanced Usage

### Running Individual Experiments

**Run single configuration:**
```bash
# PPO+SEE (seed 1)
.venv/bin/python train.py \
    --agent-type ppo \
    --use-see \
    --steps 200000 \
    --logdir logdir/200k_see_ppo/1
```

**Run with custom hyperparameters:**
```bash
# Increase exploration
.venv/bin/python train.py \
    --agent-type ppo \
    --use-see \
    --see-mixing-lambda 0.7 \
    --see-temperature 0.5 \
    --steps 200000 \
    --logdir logdir/custom_see/1
```

### Running Individual Analysis Scripts

**Generate only plots:**
```bash
.venv/bin/python analysis/comprehensive_analysis_see.py \
    --logdir logdir \
    --output-dir analysis_output/see
```

**Generate only tables:**
```bash
.venv/bin/python analysis/generate_tables_see.py \
    --logdir logdir \
    --output-dir analysis_output/see
```

**Generate comparison report:**
```bash
.venv/bin/python analysis/compare_see_vs_baseline.py \
    --logdir logdir \
    --output analysis_output/see/SEE_COMPARISON.md
```

**Generate final summary:**
```bash
.venv/bin/python analysis/generate_see_final_summary.py \
    --logdir logdir \
    --output SEE_FINAL_SUMMARY.md
```

### Customizing Analysis

**Analyze subset of experiments:**

Edit the experiment dictionary in analysis scripts:

```python
# In analysis/comprehensive_analysis_see.py
experiments = {
    'Random': '200k_see_random',
    'PPO+SEE': '200k_see_ppo',
    # Comment out unwanted experiments
    # 'PPO+SEE+Replay': '200k_see_ppo_replay',
}
```

---

## Expected Results

Based on the SEE paper and initial experiments:

### Performance Expectations

| Configuration | Expected Crafter Score | vs Random |
|---------------|------------------------|-----------|
| Random | ~3-5% | baseline |
| PPO+SEE | ~10-15% | +200-300% |
| PPO+SEE+Replay | ~12-18% | +250-350% |
| PPO+SEE+ICM | ~15-20% | +300-400% |
| PPO+SEE+Attention | ~18-25% | +400-500% |

*Note: Actual results may vary based on random seeds and training stability*

### Key Findings

1. **SEE Effectiveness:** All SEE configurations significantly outperform Random baseline
2. **Enhancement Synergy:** Combining SEE with ICM or Attention provides additional gains
3. **Exploration Quality:** SEE-based agents unlock more achievements
4. **Sample Efficiency:** Replay buffer helps, especially in later training stages

---

## Computational Requirements

### Hardware

- **CPU:** Multi-core recommended (runs 15 processes in parallel)
- **RAM:** ~16GB minimum (2-4GB per process)
- **Disk:** ~5GB for logs and checkpoints
- **GPU:** Optional (not required, but speeds up training ~2x)

### Time Estimates

- **Per Run:** ~80-90 minutes (200k steps)
- **All 15 Runs (parallel):** ~20-25 hours
- **Analysis:** ~5-10 minutes

### Storage Usage

```
logdir/                     # ~3GB
├── Training logs           # ~100MB
└── Episode stats           # ~2.9GB

analysis_output/see/        # ~50MB
├── Plots (6 × ~5MB)        # ~30MB
└── Tables + Reports        # ~20MB
```

---

## References

### Documentation

- **SEE Implementation:** `SEE_README.md`
- **General Training:** `README.md`
- **Attention Mechanism:** `ATTENTION_TRAINING_README.md`

### Paper

```bibtex
@article{griesbach2025see,
  title={Learning to Explore in Diverse Reward Settings via Temporal-Difference-Error Maximization},
  author={Griesbach, Sebastian et al.},
  year={2025}
}
```

### Crafter Environment

- **Paper:** [Crafter: A Benchmark for Minecraft-like Survival](https://arxiv.org/abs/2106.10808)
- **Code:** https://github.com/danijar/crafter

---

## Support

### Getting Help

1. Check this README first
2. Review `SEE_README.md` for implementation details
3. Examine training logs for errors
4. Check monitoring output for progress

### Common Questions

**Q: How long does training take?**
A: ~20-25 hours for all 15 experiments in parallel on a modern multi-core CPU.

**Q: Can I run fewer experiments?**
A: Yes, edit `scripts/launch_see_experiments.sh` to comment out unwanted configurations.

**Q: Can I use GPU?**
A: Yes, the code auto-detects GPU. Set `CUDA_VISIBLE_DEVICES` to select specific GPU.

**Q: What if training crashes?**
A: Check logs, restart specific seeds. Training resumes from checkpoints (if enabled).

**Q: How do I know when training is complete?**
A: Run `bash scripts/check_see_progress.sh` - shows "All experiments complete!" when done.

---

**Happy experimenting!**
