"""
Script to analyze and visualize the results of different replay configurations.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def load_eval_stats(logdir):
    """Load evaluation statistics from pickle file."""
    stats_file = Path(logdir) / "eval_stats.pkl"

    if not stats_file.exists():
        print(f"Warning: {stats_file} not found")
        return None

    steps = []
    returns = []

    with open(stats_file, 'rb') as f:
        try:
            while True:
                data = pickle.load(f)
                steps.append(data['step'])
                returns.append(data['avg_return'])
        except EOFError:
            pass

    return {'steps': np.array(steps), 'returns': np.array(returns)}


def plot_comparison(results_dict, save_path=None):
    """Plot comparison of different configurations."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Learning curves (return vs steps)
    ax1 = axes[0, 0]
    for name, data in results_dict.items():
        if data is not None:
            ax1.plot(data['steps'], data['returns'], label=name, linewidth=2)
    ax1.set_xlabel('Training Steps')
    ax1.set_ylabel('Average Return')
    ax1.set_title('Learning Curves')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Final performance bar chart
    ax2 = axes[0, 1]
    final_returns = {}
    for name, data in results_dict.items():
        if data is not None and len(data['returns']) > 0:
            final_returns[name] = data['returns'][-1]

    if final_returns:
        names = list(final_returns.keys())
        values = list(final_returns.values())
        bars = ax2.bar(names, values)
        ax2.set_ylabel('Final Average Return')
        ax2.set_title('Final Performance Comparison')
        ax2.set_xticklabels(names, rotation=45, ha='right')

        # Color bars based on performance
        max_val = max(values)
        for bar, val in zip(bars, values):
            bar.set_color(plt.cm.viridis(val / max_val))

    # Plot 3: Sample efficiency (steps to reach threshold)
    ax3 = axes[1, 0]
    threshold = 1.0  # Adjust based on your environment
    steps_to_threshold = {}

    for name, data in results_dict.items():
        if data is not None:
            # Find first step where return exceeds threshold
            above_threshold = data['returns'] >= threshold
            if any(above_threshold):
                first_idx = np.argmax(above_threshold)
                steps_to_threshold[name] = data['steps'][first_idx]
            else:
                steps_to_threshold[name] = np.inf

    if steps_to_threshold:
        names = list(steps_to_threshold.keys())
        values = [v if v != np.inf else max([v for v in steps_to_threshold.values() if v != np.inf]) * 1.2
                  if any(v != np.inf for v in steps_to_threshold.values()) else 10000
                  for v in steps_to_threshold.values()]
        bars = ax3.bar(names, values)
        ax3.set_ylabel(f'Steps to Reach Return={threshold}')
        ax3.set_title('Sample Efficiency')
        ax3.set_xticklabels(names, rotation=45, ha='right')

        # Mark bars that never reached threshold
        for bar, orig_val in zip(bars, steps_to_threshold.values()):
            if orig_val == np.inf:
                bar.set_hatch('///')
                bar.set_alpha(0.5)

    # Plot 4: Performance improvement over baseline
    ax4 = axes[1, 1]
    if 'baseline' in results_dict and results_dict['baseline'] is not None:
        baseline_final = results_dict['baseline']['returns'][-1] if len(results_dict['baseline']['returns']) > 0 else 0
        improvements = {}

        for name, data in results_dict.items():
            if name != 'baseline' and data is not None and len(data['returns']) > 0:
                final = data['returns'][-1]
                improvement = ((final - baseline_final) / baseline_final) * 100 if baseline_final != 0 else 0
                improvements[name] = improvement

        if improvements:
            names = list(improvements.keys())
            values = list(improvements.values())
            bars = ax4.bar(names, values)
            ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            ax4.set_ylabel('Improvement over Baseline (%)')
            ax4.set_title('Relative Performance')
            ax4.set_xticklabels(names, rotation=45, ha='right')

            # Color positive/negative differently
            for bar, val in zip(bars, values):
                bar.set_color('green' if val > 0 else 'red')
                bar.set_alpha(0.7)

    plt.suptitle('PPO with Prioritized Experience Replay - Comparison', fontsize=16)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f"Plot saved to {save_path}")

    plt.show()


def print_summary_statistics(results_dict):
    """Print summary statistics for all configurations."""
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)

    summary = []
    for name, data in results_dict.items():
        if data is not None and len(data['returns']) > 0:
            summary.append({
                'Configuration': name,
                'Final Return': f"{data['returns'][-1]:.2f}",
                'Max Return': f"{np.max(data['returns']):.2f}",
                'Mean Return': f"{np.mean(data['returns']):.2f}",
                'Std Return': f"{np.std(data['returns']):.2f}",
                'Num Evaluations': len(data['returns'])
            })

    if summary:
        df = pd.DataFrame(summary)
        print(df.to_string(index=False))
    else:
        print("No data available")

    print("="*60)


def main():
    """Main analysis function."""
    # Define experiment configurations
    experiments = {
        'baseline': 'logdir/comparison/baseline/0',
        'uniform_replay': 'logdir/comparison/uniform_replay/0',
        'prioritized_mean_gae': 'logdir/comparison/prioritized_mean_gae/0',
        'prioritized_max_gae': 'logdir/comparison/prioritized_max_gae/0',
        'prioritized_reward': 'logdir/comparison/prioritized_reward/0',
    }

    # Load results
    results = {}
    for name, logdir in experiments.items():
        print(f"Loading {name} from {logdir}...")
        results[name] = load_eval_stats(logdir)

    # Print summary
    print_summary_statistics(results)

    # Create plots
    plot_comparison(results, save_path='logdir/comparison/comparison_results.png')

    # Additional analysis: compute speedup
    if 'baseline' in results and results['baseline'] is not None:
        baseline_steps = results['baseline']['steps']
        baseline_returns = results['baseline']['returns']

        print("\n" + "="*60)
        print("SPEEDUP ANALYSIS (vs Baseline)")
        print("="*60)

        for name, data in results.items():
            if name != 'baseline' and data is not None:
                # Find how many steps it took to reach baseline's final performance
                baseline_final = baseline_returns[-1] if len(baseline_returns) > 0 else 0

                if len(data['returns']) > 0:
                    above_baseline = data['returns'] >= baseline_final
                    if any(above_baseline):
                        first_idx = np.argmax(above_baseline)
                        steps_to_baseline = data['steps'][first_idx]
                        baseline_steps_final = baseline_steps[-1] if len(baseline_steps) > 0 else 1
                        speedup = baseline_steps_final / steps_to_baseline if steps_to_baseline > 0 else float('inf')
                        print(f"{name}: {speedup:.2f}x speedup")
                    else:
                        print(f"{name}: Did not reach baseline performance")


if __name__ == "__main__":
    main()