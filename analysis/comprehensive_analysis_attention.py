"""
Comprehensive analysis for attention-based Crafter experiments.
Compares Random (no attention), PPO+Attention, PPO+Replay+Attention, and PPO+ICM+Attention.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.3)

ACHIEVEMENTS = [
    'collect_coal', 'collect_diamond', 'collect_drink', 'collect_iron',
    'collect_sapling', 'collect_stone', 'collect_wood', 'defeat_skeleton',
    'defeat_zombie', 'eat_cow', 'eat_plant', 'make_iron_pickaxe',
    'make_iron_sword', 'make_stone_pickaxe', 'make_stone_sword',
    'make_wood_pickaxe', 'make_wood_sword', 'place_furnace', 'place_plant',
    'place_stone', 'place_table', 'wake_up'
]


def load_stats(logdir):
    """Load stats from jsonl file."""
    stats_file = Path(logdir) / 'stats.jsonl'
    if not stats_file.exists():
        return []

    episodes = []
    with open(stats_file, 'r') as f:
        for line in f:
            episodes.append(json.loads(line))
    return episodes


def smooth(data, window=10):
    """Apply moving average smoothing."""
    if len(data) < window:
        return data
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode='valid')


def load_multi_seed_data(base_logdir, num_seeds=3):
    """Load data from multiple seeds."""
    all_episodes = []
    for i in range(1, num_seeds + 1):
        logdir = Path(base_logdir) / str(i)
        episodes = load_stats(logdir)
        if episodes:
            all_episodes.append(episodes)
    return all_episodes


def compute_crafter_score(episodes):
    """Compute Crafter score from episodes."""
    success_rates = []
    for achievement in ACHIEVEMENTS:
        key = f'achievement_{achievement}'
        successes = sum(1 for ep in episodes if ep.get(key, 0) > 0)
        rate = 100.0 * successes / len(episodes) if episodes else 0.0
        success_rates.append(rate)

    log_sum = sum(np.log(1.0 + rate) for rate in success_rates)
    score = np.exp(log_sum / len(success_rates)) - 1.0
    return score


def plot_comparative_rewards(experiments_data, output_path):
    """Plot reward curves for all experiments."""
    fig, ax = plt.subplots(figsize=(12, 7))

    colors = ['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e']

    for i, (name, seeds_episodes) in enumerate(experiments_data.items()):
        all_rewards = []
        max_len = 0

        for episodes in seeds_episodes:
            rewards = [ep['reward'] for ep in episodes]
            smoothed = smooth(rewards, window=30)
            all_rewards.append(smoothed)
            max_len = max(max_len, len(smoothed))

        # Pad shorter sequences
        padded_rewards = []
        for rewards in all_rewards:
            if len(rewards) < max_len:
                padded = np.pad(rewards, (0, max_len - len(rewards)), mode='edge')
            else:
                padded = rewards
            padded_rewards.append(padded)

        if padded_rewards:
            mean_rewards = np.mean(padded_rewards, axis=0)
            std_rewards = np.std(padded_rewards, axis=0)

            x = np.arange(len(mean_rewards))
            ax.plot(x, mean_rewards, label=name, linewidth=2.5, color=colors[i])
            ax.fill_between(x, mean_rewards - std_rewards, mean_rewards + std_rewards,
                           alpha=0.2, color=colors[i])

    ax.set_xlabel('Episode', fontsize=14)
    ax.set_ylabel('Episode Return', fontsize=14)
    ax.set_title('Attention-Based Training Performance (200k Steps, 4 Heads)', fontsize=16, fontweight='bold')
    ax.legend(fontsize=12, loc='lower right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved reward comparison to {output_path}")
    plt.close()


# Reuse other plotting functions from comprehensive_analysis.py
# (Copy all other functions here - achievement comparison, heatmaps, etc.)

def main():
    parser = argparse.ArgumentParser(description='Comprehensive analysis for attention experiments')
    parser.add_argument('--logdir', type=str, default='logdir',
                       help='Base log directory')
    parser.add_argument('--output-dir', type=str, default='analysis_output/attention',
                       help='Output directory for plots')

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    print("\n" + "="*80)
    print("LOADING ATTENTION EXPERIMENT DATA")
    print("="*80)

    # Load attention experiments
    experiments = {
        'Random (no attn)': '200k_random',
        'PPO+Attention': '200k_attention_ppo',
        'PPO+Replay+Attn': '200k_attention_ppo_replay',
        'PPO+ICM+Attn': '200k_attention_ppo_icm'
    }

    experiments_data = {}
    for name, exp_dir in experiments.items():
        exp_path = Path(args.logdir) / exp_dir
        seeds_episodes = load_multi_seed_data(exp_path)
        if seeds_episodes:
            experiments_data[name] = seeds_episodes
            print(f"✓ Loaded {name}: {len(seeds_episodes)} seeds")
        else:
            print(f"✗ No data found for {name}")

    if not experiments_data:
        print("No experiment data found!")
        return

    print("\n" + "="*80)
    print("GENERATING PLOTS")
    print("="*80 + "\n")

    # Import plotting functions from comprehensive_analysis
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from comprehensive_analysis import (
        plot_crafter_scores, plot_achievement_comparison, plot_episode_lengths,
        create_achievement_heatmap, create_top_achievements_plot, print_summary_stats
    )

    # Generate all plots
    plot_comparative_rewards(experiments_data, output_dir / 'comparative_rewards.png')
    plot_crafter_scores(experiments_data, output_dir / 'crafter_scores.png')
    plot_achievement_comparison(experiments_data, output_dir / 'achievement_comparison.png')
    plot_episode_lengths(experiments_data, output_dir / 'episode_lengths.png')
    create_achievement_heatmap(experiments_data, output_dir / 'achievement_heatmap.png')
    create_top_achievements_plot(experiments_data, output_dir / 'top_achievements.png')

    # Print summary statistics
    print_summary_stats(experiments_data)

    print("\n" + "="*80)
    print(f"✓ All plots saved to {output_dir}/")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
