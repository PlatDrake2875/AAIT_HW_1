"""
Plot training results for Crafter PPO agent.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse


sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.5)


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


def plot_reward_curve(logdirs, labels, output_path='training_reward.png'):
    """Plot episode reward over time."""
    plt.figure(figsize=(10, 6))

    for logdir, label in zip(logdirs, labels):
        episodes = load_stats(logdir)
        if not episodes:
            continue

        rewards = [ep['reward'] for ep in episodes]
        episodes_idx = list(range(len(rewards)))

        # Plot raw data with transparency
        plt.plot(episodes_idx, rewards, alpha=0.2, color='C0' if 'PPO' in label else 'C1')

        # Plot smoothed data
        if len(rewards) > 20:
            smoothed = smooth(rewards, window=20)
            plt.plot(range(len(smoothed)), smoothed, label=label, linewidth=2,
                    color='C0' if 'PPO' in label else 'C1')
        else:
            plt.plot(episodes_idx, rewards, label=label, linewidth=2)

    plt.xlabel('Episode')
    plt.ylabel('Episode Return')
    plt.title('Training Performance')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved reward curve to {output_path}")
    plt.close()


def plot_achievement_spectrum(logdirs, labels, output_path='achievement_spectrum.png'):
    """Plot achievement success rates as bar chart."""
    fig, ax = plt.subplots(figsize=(14, 8))

    x = np.arange(len(ACHIEVEMENTS))
    width = 0.8 / len(logdirs)

    for i, (logdir, label) in enumerate(zip(logdirs, labels)):
        episodes = load_stats(logdir)
        if not episodes:
            continue

        success_rates = []
        for achievement in ACHIEVEMENTS:
            key = f'achievement_{achievement}'
            successes = sum(1 for ep in episodes if ep.get(key, 0) > 0)
            rate = 100.0 * successes / len(episodes) if episodes else 0.0
            success_rates.append(rate)

        offset = (i - len(logdirs)/2 + 0.5) * width
        ax.bar(x + offset, success_rates, width, label=label, alpha=0.8)

    ax.set_xlabel('Achievement')
    ax.set_ylabel('Success Rate (%)')
    ax.set_title('Achievement Success Rates')
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace('_', ' ').title() for a in ACHIEVEMENTS],
                        rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved achievement spectrum to {output_path}")
    plt.close()


def plot_achievement_heatmap(logdirs, labels, output_path='achievement_heatmap.png'):
    """Plot achievement success rates as heatmap."""
    data = []

    for logdir, label in zip(logdirs, labels):
        episodes = load_stats(logdir)
        if not episodes:
            continue

        rates = []
        for achievement in ACHIEVEMENTS:
            key = f'achievement_{achievement}'
            successes = sum(1 for ep in episodes if ep.get(key, 0) > 0)
            rate = 100.0 * successes / len(episodes) if episodes else 0.0
            rates.append(rate)
        data.append(rates)

    if not data:
        return

    fig, ax = plt.subplots(figsize=(16, 4))
    im = ax.imshow(data, aspect='auto', cmap='YlOrRd', vmin=0, vmax=100)

    ax.set_xticks(np.arange(len(ACHIEVEMENTS)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels([a.replace('_', ' ').title() for a in ACHIEVEMENTS],
                        rotation=45, ha='right')
    ax.set_yticklabels(labels)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Success Rate (%)', rotation=270, labelpad=20)

    # Add text annotations
    for i in range(len(labels)):
        for j in range(len(ACHIEVEMENTS)):
            text = ax.text(j, i, f'{data[i][j]:.1f}',
                          ha="center", va="center", color="black" if data[i][j] < 50 else "white",
                          fontsize=8)

    ax.set_title('Achievement Success Rate Heatmap')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved heatmap to {output_path}")
    plt.close()


def plot_combined_summary(ppo_logdirs, random_logdir, output_path='summary.png'):
    """Create a combined summary plot."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Plot 1: Reward curves
    ax = axes[0, 0]
    all_logdirs = ppo_logdirs + [random_logdir]
    all_labels = [f'PPO-{i+1}' for i in range(len(ppo_logdirs))] + ['Random']

    for logdir, label in zip(all_logdirs, all_labels):
        episodes = load_stats(logdir)
        if not episodes:
            continue

        rewards = [ep['reward'] for ep in episodes]
        if len(rewards) > 20:
            smoothed = smooth(rewards, window=20)
            ax.plot(range(len(smoothed)), smoothed, label=label, linewidth=2)

    ax.set_xlabel('Episode')
    ax.set_ylabel('Episode Return')
    ax.set_title('Training Curves')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Final scores comparison
    ax = axes[0, 1]
    scores = []
    labels_plot = []

    for i, logdir in enumerate(ppo_logdirs):
        episodes = load_stats(logdir)
        if episodes:
            # Compute Crafter score
            success_rates = []
            for achievement in ACHIEVEMENTS:
                key = f'achievement_{achievement}'
                successes = sum(1 for ep in episodes if ep.get(key, 0) > 0)
                rate = 100.0 * successes / len(episodes)
                success_rates.append(rate)

            log_sum = sum(np.log(1.0 + rate) for rate in success_rates)
            score = np.exp(log_sum / len(success_rates)) - 1.0
            scores.append(score)
            labels_plot.append(f'PPO-{i+1}')

    # Random agent
    episodes = load_stats(random_logdir)
    if episodes:
        success_rates = []
        for achievement in ACHIEVEMENTS:
            key = f'achievement_{achievement}'
            successes = sum(1 for ep in episodes if ep.get(key, 0) > 0)
            rate = 100.0 * successes / len(episodes)
            success_rates.append(rate)

        log_sum = sum(np.log(1.0 + rate) for rate in success_rates)
        score = np.exp(log_sum / len(success_rates)) - 1.0
        scores.append(score)
        labels_plot.append('Random')

    ax.bar(labels_plot, scores, color=['C0']*len(ppo_logdirs) + ['C1'])
    ax.set_ylabel('Crafter Score (%)')
    ax.set_title('Final Crafter Scores')
    ax.grid(True, alpha=0.3, axis='y')

    # Plot 3: Top achievements (PPO average vs Random)
    ax = axes[1, 0]

    # Average PPO success rates
    ppo_avg_rates = {achievement: [] for achievement in ACHIEVEMENTS}
    for logdir in ppo_logdirs:
        episodes = load_stats(logdir)
        if not episodes:
            continue
        for achievement in ACHIEVEMENTS:
            key = f'achievement_{achievement}'
            successes = sum(1 for ep in episodes if ep.get(key, 0) > 0)
            rate = 100.0 * successes / len(episodes)
            ppo_avg_rates[achievement].append(rate)

    ppo_rates = {k: np.mean(v) if v else 0 for k, v in ppo_avg_rates.items()}

    # Random success rates
    episodes = load_stats(random_logdir)
    random_rates = {}
    if episodes:
        for achievement in ACHIEVEMENTS:
            key = f'achievement_{achievement}'
            successes = sum(1 for ep in episodes if ep.get(key, 0) > 0)
            rate = 100.0 * successes / len(episodes)
            random_rates[achievement] = rate

    # Plot top 10 achievements
    sorted_achievements = sorted(ACHIEVEMENTS, key=lambda a: ppo_rates[a], reverse=True)[:10]
    x = np.arange(len(sorted_achievements))
    width = 0.35

    ppo_vals = [ppo_rates[a] for a in sorted_achievements]
    random_vals = [random_rates.get(a, 0) for a in sorted_achievements]

    ax.bar(x - width/2, ppo_vals, width, label='PPO (avg)', color='C0', alpha=0.8)
    ax.bar(x + width/2, random_vals, width, label='Random', color='C1', alpha=0.8)

    ax.set_ylabel('Success Rate (%)')
    ax.set_title('Top 10 Achievements')
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace('_', ' ').title() for a in sorted_achievements],
                        rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Plot 4: Episode lengths
    ax = axes[1, 1]
    for logdir, label in zip(all_logdirs, all_labels):
        episodes = load_stats(logdir)
        if not episodes:
            continue

        lengths = [ep['length'] for ep in episodes]
        if len(lengths) > 20:
            smoothed = smooth(lengths, window=20)
            ax.plot(range(len(smoothed)), smoothed, label=label, linewidth=2)

    ax.set_xlabel('Episode')
    ax.set_ylabel('Episode Length')
    ax.set_title('Episode Lengths Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved combined summary to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Plot Crafter training results')
    parser.add_argument('--ppo', type=str, nargs='+', required=True,
                       help='PPO agent logdirs')
    parser.add_argument('--random', type=str, required=True,
                       help='Random agent logdir')
    parser.add_argument('--output-dir', type=str, default='plots',
                       help='Output directory for plots')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    print("Generating plots...")

    # Individual reward curves
    all_logdirs = args.ppo + [args.random]
    all_labels = [f'PPO Agent (seed {i+1})' for i in range(len(args.ppo))] + ['Random Agent']
    plot_reward_curve(all_logdirs, all_labels,
                     output_path=output_dir / 'reward_curves.png')

    # Achievement spectrum
    plot_achievement_spectrum(all_logdirs, all_labels,
                             output_path=output_dir / 'achievement_spectrum.png')

    # Achievement heatmap
    plot_achievement_heatmap(all_logdirs, all_labels,
                            output_path=output_dir / 'achievement_heatmap.png')

    # Combined summary
    plot_combined_summary(args.ppo, args.random,
                         output_path=output_dir / 'summary.png')

    print(f"\nAll plots saved to {output_dir}/")


if __name__ == '__main__':
    main()
