#!/bin/bash
# Run complete analysis pipeline for SEE experiments
#
# This script runs all analysis scripts in sequence:
# 1. Comprehensive plots (6 types)
# 2. Statistical tables (3 files)
# 3. Comparative report
# 4. Final summary document
#
# Usage: bash scripts/run_see_analysis_when_complete.sh

set -e

echo "================================================================="
echo "SEE EXPERIMENTS - COMPLETE ANALYSIS PIPELINE"
echo "================================================================="
echo

# Check if all experiments are complete
echo "Checking experiment completion status..."
echo

COMPLETED=0
TOTAL=0

for exp in "200k_see_random" "200k_see_ppo" "200k_see_ppo_replay" "200k_see_ppo_icm" "200k_see_ppo_attention"; do
    for i in 1 2 3; do
        TOTAL=$((TOTAL + 1))
        if [ -f "logdir/$exp/$i/stats.jsonl" ]; then
            episodes=$(wc -l < "logdir/$exp/$i/stats.jsonl")
            if [ $episodes -ge 1050 ]; then
                COMPLETED=$((COMPLETED + 1))
            else
                echo "  ⚠ $exp seed $i: Only $episodes episodes (need 1050+)"
            fi
        else
            echo "  ✗ $exp seed $i: No data file found"
        fi
    done
done

echo
echo "Completion status: $COMPLETED / $TOTAL experiments"
echo

if [ $COMPLETED -lt $TOTAL ]; then
    echo "WARNING: Not all experiments are complete!"
    echo
    read -p "Continue with partial data? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Analysis aborted."
        exit 1
    fi
fi

echo "================================================================="
echo "RUNNING ANALYSIS PIPELINE"
echo "================================================================="
echo

# Create output directory
mkdir -p analysis_output/see
echo "✓ Created output directory: analysis_output/see/"
echo

# Step 1: Generate comprehensive plots
echo "[1/4] Generating comprehensive plots..."
echo "----------------------------------------------------------------------"
.venv/bin/python analysis/comprehensive_analysis_see.py \
    --logdir logdir \
    --output-dir analysis_output/see

if [ $? -eq 0 ]; then
    echo "✓ Comprehensive plots generated"
else
    echo "✗ Error generating comprehensive plots"
    exit 1
fi
echo

# Step 2: Generate statistical tables
echo "[2/4] Generating statistical tables..."
echo "----------------------------------------------------------------------"
.venv/bin/python analysis/generate_tables_see.py \
    --logdir logdir \
    --output-dir analysis_output/see

if [ $? -eq 0 ]; then
    echo "✓ Statistical tables generated"
else
    echo "✗ Error generating tables"
    exit 1
fi
echo

# Step 3: Generate comparative report
echo "[3/4] Generating comparative report..."
echo "----------------------------------------------------------------------"
.venv/bin/python analysis/compare_see_vs_baseline.py \
    --logdir logdir \
    --output analysis_output/see/SEE_COMPARISON.md

if [ $? -eq 0 ]; then
    echo "✓ Comparative report generated"
else
    echo "✗ Error generating comparative report"
    exit 1
fi
echo

# Step 4: Generate final summary
echo "[4/4] Generating final summary document..."
echo "----------------------------------------------------------------------"
.venv/bin/python analysis/generate_see_final_summary.py \
    --logdir logdir \
    --output SEE_FINAL_SUMMARY.md

if [ $? -eq 0 ]; then
    echo "✓ Final summary generated"
else
    echo "✗ Error generating final summary"
    exit 1
fi
echo

echo "================================================================="
echo "ANALYSIS COMPLETE!"
echo "================================================================="
echo
echo "Generated files:"
echo
echo "PLOTS (analysis_output/see/):"
echo "  - comparative_rewards.png        Reward curves over training"
echo "  - crafter_scores.png             Crafter score comparison"
echo "  - achievement_comparison.png     Achievement unlock rates"
echo "  - episode_lengths.png            Episode length distribution"
echo "  - achievement_heatmap.png        Detailed achievement heatmap"
echo "  - top_achievements.png           Top achievements by config"
echo
echo "TABLES (analysis_output/see/):"
echo "  - summary_table.txt              Summary statistics"
echo "  - achievement_table.txt          Detailed achievement rates"
echo "  - comparison_table.txt           Baseline comparison"
echo
echo "REPORTS:"
echo "  - analysis_output/see/SEE_COMPARISON.md    Comparative analysis"
echo "  - SEE_FINAL_SUMMARY.md                     Final results summary"
echo
echo "================================================================="
echo
echo "To view results:"
echo "  - Open plots: ls analysis_output/see/*.png"
echo "  - Read tables: cat analysis_output/see/*.txt"
echo "  - View comparison: cat analysis_output/see/SEE_COMPARISON.md"
echo "  - View summary: cat SEE_FINAL_SUMMARY.md"
echo
echo "================================================================="
