"""
Comprehensive analysis for SEE (Stable Error-seeking Exploration) experiments.
Compares Random, PPO+SEE, PPO+SEE+Replay, PPO+SEE+ICM, and PPO+SEE+Attention agents.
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

        # Collect rewards from all seeds
        for episodes in seeds_episodes:
            rewards = [ep['reward'] for ep in episodes]
            smoothed = smooth(rewards, window=30)
            all_rewards.append(smoothed)
            max_len = max(max_len, len(smoothed))

        # Pad shorter sequences and compute mean/std
        padded_rewards = []
        for rewards in all_rewards:
            if len(rewards) < max_len:
                padded = np.pad(rewards, (0, max_len - len(rewards)),
                               mode='edge')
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
    ax.set_title('Training Performance Comparison (200k Steps)', fontsize=16, fontweight='bold')
    ax.legend(fontsize=12, loc='lower right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved reward comparison to {output_path}")
    plt.close()


def plot_achievement_comparison(experiments_data, output_path):
    """Plot achievement success rates comparison."""
    fig, ax = plt.subplots(figsize=(16, 8))

    x = np.arange(len(ACHIEVEMENTS))
    width = 0.2
    colors = ['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e']

    for i, (name, seeds_episodes) in enumerate(experiments_data.items()):
        # Average across seeds
        all_rates = []
        for episodes in seeds_episodes:
            rates = []
            for achievement in ACHIEVEMENTS:
                key = f'achievement_{achievement}'
                successes = sum(1 for ep in episodes if ep.get(key, 0) > 0)
                rate = 100.0 * successes / len(episodes) if episodes else 0.0
                rates.append(rate)
            all_rates.append(rates)

        mean_rates = np.mean(all_rates, axis=0)
        std_rates = np.std(all_rates, axis=0)

        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, mean_rates, width, label=name,
                     alpha=0.85, color=colors[i], yerr=std_rates, capsize=3)

    ax.set_xlabel('Achievement', fontsize=14)
    ax.set_ylabel('Success Rate (%)', fontsize=14)
    ax.set_title('Achievement Success Rates Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace('_', ' ').title() for a in ACHIEVEMENTS],
                       rotation=45, ha='right')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved achievement comparison to {output_path}")
    plt.close()


def plot_crafter_scores(experiments_data, output_path):
    """Plot Crafter scores for all experiments."""
    fig, ax = plt.subplots(figsize=(10, 6))

    names = []
    scores_mean = []
    scores_std = []
    colors = ['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e']

    for i, (name, seeds_episodes) in enumerate(experiments_data.items()):
        scores = [compute_crafter_score(episodes) for episodes in seeds_episodes]
        names.append(name)
        scores_mean.append(np.mean(scores))
        scores_std.append(np.std(scores))

    bars = ax.bar(names, scores_mean, yerr=scores_std, capsize=8,
                  color=colors[:len(names)], alpha=0.8, edgecolor='black', linewidth=1.5)

    # Add value labels on bars
    for i, (bar, mean, std) in enumerate(zip(bars, scores_mean, scores_std)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.5,
                f'{mean:.2f}±{std:.2f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_ylabel('Crafter Score (%)', fontsize=14)
    ax.set_title('Final Crafter Scores (200k Steps)', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, max(scores_mean) * 1.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved Crafter scores to {output_path}")
    plt.close()


def plot_episode_lengths(experiments_data, output_path):
    """Plot episode lengths over time."""
    fig, ax = plt.subplots(figsize=(12, 7))

    colors = ['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e']

    for i, (name, seeds_episodes) in enumerate(experiments_data.items()):
        all_lengths = []
        max_len = 0

        for episodes in seeds_episodes:
            lengths = [ep['length'] for ep in episodes]
            smoothed = smooth(lengths, window=30)
            all_lengths.append(smoothed)
            max_len = max(max_len, len(smoothed))

        # Pad and compute mean
        padded_lengths = []
        for lengths in all_lengths:
            if len(lengths) < max_len:
                padded = np.pad(lengths, (0, max_len - len(lengths)), mode='edge')
            else:
                padded = lengths
            padded_lengths.append(padded)

        if padded_lengths:
            mean_lengths = np.mean(padded_lengths, axis=0)
            std_lengths = np.std(padded_lengths, axis=0)

            x = np.arange(len(mean_lengths))
            ax.plot(x, mean_lengths, label=name, linewidth=2.5, color=colors[i])
            ax.fill_between(x, mean_lengths - std_lengths, mean_lengths + std_lengths,
                           alpha=0.2, color=colors[i])

    ax.set_xlabel('Episode', fontsize=14)
    ax.set_ylabel('Episode Length', fontsize=14)
    ax.set_title('Episode Lengths Over Time', fontsize=16, fontweight='bold')
    ax.legend(fontsize=12, loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved episode lengths to {output_path}")
    plt.close()


def print_summary_stats(experiments_data):
    """Print summary statistics."""
    print("\n" + "="*80)
    print("COMPREHENSIVE ANALYSIS SUMMARY")
    print("="*80)

    for name, seeds_episodes in experiments_data.items():
        print(f"\n{name}:")
        print("-" * 80)

        all_returns = []
        all_scores = []

        for i, episodes in enumerate(seeds_episodes, 1):
            returns = [ep['reward'] for ep in episodes]
            score = compute_crafter_score(episodes)

            print(f"  Seed {i}: {len(episodes)} episodes, "
                  f"Return={np.mean(returns):.2f}±{np.std(returns):.2f}, "
                  f"Score={score:.2f}%")

            all_returns.extend(returns)
            all_scores.append(score)

        print(f"\n  Overall Average:")
        print(f"    Return: {np.mean(all_returns):.2f} ± {np.std(all_returns):.2f}")
        print(f"    Crafter Score: {np.mean(all_scores):.2f}% ± {np.std(all_scores):.2f}%")


def create_achievement_heatmap(experiments_data, output_path):
    """Create heatmap of achievement success rates."""
    fig, ax = plt.subplots(figsize=(18, 6))

    data = []
    labels = []

    for name, seeds_episodes in experiments_data.items():
        # Average across seeds
        all_rates = []
        for episodes in seeds_episodes:
            rates = []
            for achievement in ACHIEVEMENTS:
                key = f'achievement_{achievement}'
                successes = sum(1 for ep in episodes if ep.get(key, 0) > 0)
                rate = 100.0 * successes / len(episodes) if episodes else 0.0
                rates.append(rate)
            all_rates.append(rates)

        mean_rates = np.mean(all_rates, axis=0)
        data.append(mean_rates)
        labels.append(name)

    im = ax.imshow(data, aspect='auto', cmap='RdYlGn', vmin=0, vmax=100)

    ax.set_xticks(np.arange(len(ACHIEVEMENTS)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels([a.replace('_', ' ').title() for a in ACHIEVEMENTS],
                       rotation=45, ha='right')
    ax.set_yticklabels(labels, fontsize=12)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Success Rate (%)', rotation=270, labelpad=20, fontsize=12)

    # Add text annotations
    for i in range(len(labels)):
        for j in range(len(ACHIEVEMENTS)):
            text = ax.text(j, i, f'{data[i][j]:.1f}',
                          ha="center", va="center",
                          color="black" if data[i][j] < 50 else "white",
                          fontsize=9, fontweight='bold')

    ax.set_title('Achievement Success Rate Heatmap', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved achievement heatmap to {output_path}")
    plt.close()


def create_top_achievements_plot(experiments_data, output_path):
    """Plot top 10 achievements for each method."""
    fig, ax = plt.subplots(figsize=(14, 8))

    # Get top achievements from best performing method (PPO+ICM)
    ppo_icm_episodes = experiments_data.get('PPO+ICM', experiments_data.get('PPO', list(experiments_data.values())[1]))

    achievement_scores = {}
    for achievement in ACHIEVEMENTS:
        key = f'achievement_{achievement}'
        all_rates = []
        for episodes in ppo_icm_episodes:
            successes = sum(1 for ep in episodes if ep.get(key, 0) > 0)
            rate = 100.0 * successes / len(episodes) if episodes else 0.0
            all_rates.append(rate)
        achievement_scores[achievement] = np.mean(all_rates)

    # Get top 10
    top_achievements = sorted(achievement_scores.items(), key=lambda x: -x[1])[:10]
    top_names = [a[0] for a in top_achievements]

    # Plot all methods for top achievements
    x = np.arange(len(top_names))
    width = 0.2
    colors = ['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e']

    for i, (name, seeds_episodes) in enumerate(experiments_data.items()):
        rates = []
        for achievement in top_names:
            key = f'achievement_{achievement}'
            all_rates = []
            for episodes in seeds_episodes:
                successes = sum(1 for ep in episodes if ep.get(key, 0) > 0)
                rate = 100.0 * successes / len(episodes) if episodes else 0.0
                all_rates.append(rate)
            rates.append(np.mean(all_rates))

        offset = (i - 1.5) * width
        ax.bar(x + offset, rates, width, label=name, alpha=0.85, color=colors[i])

    ax.set_xlabel('Achievement', fontsize=14)
    ax.set_ylabel('Success Rate (%)', fontsize=14)
    ax.set_title('Top 10 Achievements Performance', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace('_', ' ').title() for a in top_names],
                       rotation=45, ha='right')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved top achievements to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Comprehensive Crafter analysis')
    parser.add_argument('--logdir', type=str, default='logdir',
                       help='Base log directory')
    parser.add_argument('--output-dir', type=str, default='analysis_output/see',
                       help='Output directory for plots')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    print("\n" + "="*80)
    print("LOADING EXPERIMENT DATA")
    print("="*80)

    # Load all experiments
    experiments = {
        'Random': '200k_see_random',
        'PPO+SEE': '200k_see_ppo',
        'PPO+SEE+Replay': '200k_see_ppo_replay',
        'PPO+SEE+ICM': '200k_see_ppo_icm',
        'PPO+SEE+Attention': '200k_see_ppo_attention'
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
