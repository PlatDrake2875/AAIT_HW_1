#!/bin/bash
# Run this script after training completes to generate all analysis

echo "================================================================="
echo "GENERATING ATTENTION EXPERIMENT ANALYSIS"
echo "================================================================="
echo

# Check if training is complete
RUNNING=$(ps aux | grep ".venv/bin/python train.py" | grep "attention" | grep -v grep | wc -l)

if [ $RUNNING -gt 0 ]; then
    echo "WARNING: $RUNNING training jobs still running!"
    echo "Wait for training to complete before running analysis."
    echo
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Activate virtual environment
source .venv/bin/activate

echo "1. Generating attention experiment analysis..."
python analysis/comprehensive_analysis_attention.py \
    --logdir logdir \
    --output-dir analysis_output/attention

echo
echo "2. Generating tables for attention experiments..."
python analysis/generate_tables.py \
    --logdir logdir \
    --output-dir analysis_output/attention \
    <<EOF || true
# Modify experiment names for attention
experiments = {
    'Random': '200k_random',
    'PPO+Attn': '200k_attention_ppo',
    'PPO+Replay+Attn': '200k_attention_ppo_replay',
    'PPO+ICM+Attn': '200k_attention_ppo_icm'
}
EOF

echo
echo "================================================================="
echo "ANALYSIS COMPLETE!"
echo "================================================================="
echo
echo "Results saved to:"
echo "  - analysis_output/no_attention/     (baseline without attention)"
echo "  - analysis_output/attention/        (with multi-head attention)"
echo
echo "To compare:"
echo "  - Check crafter_scores.png in both directories"
echo "  - Review ANALYSIS_REPORT.md for detailed insights"
echo
echo "Next steps:"
echo "  1. Compare Crafter scores: attention vs no-attention"
echo "  2. Identify which method benefited most from attention"
echo "  3. Analyze achievement improvements (especially combat/crafting)"
echo "  4. Document findings for your presentation"
echo
echo "================================================================="
