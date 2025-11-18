# AAIT Homework 1 - Reinforcement Learning Report

This directory contains the complete LaTeX report and presentation for the Crafter RL assignment.

## Contents

### Main Documents

1. **`slides.pdf`** (2.4 MB, 24 pages) - Beamer presentation slide deck
   - Covers all required elements from the assignment
   - Includes method description, results, and emergent behaviors
   - Contains bonus skill spectrum visualization

2. **`report.pdf`** (2.2 MB, 14 pages) - Full academic report
   - Comprehensive technical paper with all experiments
   - Detailed methodology, results, and analysis
   - All 13 configurations documented

### Directory Structure

```
report/
├── slides.pdf              # Main presentation (assignment requirement)
├── report.pdf              # Full technical report (bonus)
├── README.md              # This file
├── beamer/                # LaTeX source for slides
│   └── slides.tex
├── paper/                 # LaTeX source for report
│   └── report.tex
└── figures/               # All plots and visualizations (14 total)
    ├── crafter_scores.png
    ├── attn_crafter_scores.png
    ├── comparative_rewards.png
    ├── achievement_heatmap.png
    ├── skill_spectrum.png
    ├── skill_spectrum_best.png
    └── ... (8 more figures)
```

## Figures Included

All figures are in the `figures/` directory:

### Main Analysis (No Attention)
- `crafter_scores.png` - Performance comparison bar chart
- `comparative_rewards.png` - Training curves over time
- `achievement_heatmap.png` - Success rates for all 22 achievements
- `achievement_comparison.png` - Achievement breakdown
- `top_achievements.png` - Top 10 achievements
- `episode_lengths.png` - Episode duration analysis

### Attention Experiments
- `attn_crafter_scores.png` - Performance with attention
- `attn_comparative_rewards.png` - Training curves with attention
- `attn_achievement_heatmap.png` - Achievement heatmap with attention
- (Plus 3 more attention variants)

### Bonus Visualizations
- `skill_spectrum.png` - Achievement success rate distribution across all methods
- `skill_spectrum_best.png` - Detailed spectrum for best method (PPO+Replay+Attn)

## Key Results

- **Best Method:** PPO + Prioritized Replay + Attention
- **Crafter Score:** 3.33% (±0.13%)
- **Improvement:** 115% over random baseline
- **Training Steps:** 200,000 per experiment
- **Total Experiments:** 39 runs (13 configurations × 3 seeds)

### Performance Summary

| Method | Crafter Score | vs Random |
|--------|--------------|-----------|
| Random | 1.55% | baseline |
| PPO | 3.04% | +96% |
| PPO+Replay | 3.27% | +111% |
| PPO+ICM | 2.90% | +87% |
| PPO+Attn | 3.02% | +95% |
| **PPO+Replay+Attn** | **3.33%** | **+115%** |
| PPO+ICM+Attn | 3.16% | +104% |

### Attention Impact

| Method | No Attention | With Attention | Change |
|--------|-------------|----------------|--------|
| PPO | 3.04% | 3.02% | -0.7% |
| PPO+Replay | 3.27% | 3.33% | +1.8% |
| PPO+ICM | 2.90% | 3.16% | **+9.0%** |

## Compiling from Source

If you need to recompile the LaTeX documents:

### Beamer Slides
```bash
cd beamer/
pdflatex slides.tex
pdflatex slides.tex  # Run twice for references
```

### Full Report
```bash
cd paper/
pdflatex report.tex
pdflatex report.tex  # Run twice for references
```

## Implementation Details

- **Total Code:** 2,610 lines of Python
- **Training Time:** 6-10 hours per experiment
- **Total Computation:** ~200 GPU-hours
- **Framework:** PyTorch + Crafter-v1

## Achievement Categories

### Successfully Learned (>80%)
- Wake Up: ~94%
- Collect Sapling: ~90%
- Place Plant: ~87%

### Moderate Success (20-60%)
- Collect Wood: ~50%
- Collect Drink: ~35%
- Place Table: ~22%

### Still Challenging (<10%)
- Combat (Defeat Zombie/Skeleton): <6%
- Tool Crafting: <3%
- Advanced Resources: <1%

## Files Generated

All documents were generated with Claude Code.

---

**Generated with Claude Code**
https://claude.com/claude-code
