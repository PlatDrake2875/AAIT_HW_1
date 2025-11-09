"""
Generate detailed tables for SEE experiments.
Compares Random, PPO+SEE, PPO+SEE+Replay, PPO+SEE+ICM, and PPO+SEE+Attention.
"""
import json
import numpy as np
from pathlib import Path
import argparse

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


def generate_achievement_table(experiments_data, output_file):
    """Generate a detailed achievement table."""
    with open(output_file, 'w') as f:
        f.write("=" * 120 + "\n")
        f.write("DETAILED ACHIEVEMENT SUCCESS RATES (SEE EXPERIMENTS)\n")
        f.write("=" * 120 + "\n\n")

        # Header
        f.write(f"{'Achievement':<30}")
        for name in experiments_data.keys():
            f.write(f"{name:>18}")
        f.write("\n")
        f.write("-" * 120 + "\n")

        # Data rows
        for achievement in ACHIEVEMENTS:
            f.write(f"{achievement.replace('_', ' ').title():<30}")

            for name, seeds_episodes in experiments_data.items():
                all_rates = []
                for episodes in seeds_episodes:
                    key = f'achievement_{achievement}'
                    successes = sum(1 for ep in episodes if ep.get(key, 0) > 0)
                    rate = 100.0 * successes / len(episodes) if episodes else 0.0
                    all_rates.append(rate)

                mean_rate = np.mean(all_rates)
                std_rate = np.std(all_rates)
                f.write(f"{mean_rate:6.1f}±{std_rate:4.1f}%  ")

            f.write("\n")

        f.write("=" * 120 + "\n\n")


def generate_summary_table(experiments_data, output_file):
    """Generate summary statistics table."""
    with open(output_file, 'w') as f:
        f.write("=" * 120 + "\n")
        f.write("SUMMARY STATISTICS (SEE EXPERIMENTS)\n")
        f.write("=" * 120 + "\n\n")

        f.write(f"{'Metric':<30}")
        for name in experiments_data.keys():
            f.write(f"{name:>18}")
        f.write("\n")
        f.write("-" * 120 + "\n")

        # Crafter Score
        f.write(f"{'Crafter Score (%)':<30}")
        for name, seeds_episodes in experiments_data.items():
            scores = [compute_crafter_score(episodes) for episodes in seeds_episodes]
            mean_score = np.mean(scores)
            std_score = np.std(scores)
            f.write(f"{mean_score:6.2f}±{std_score:4.2f}      ")
        f.write("\n")

        # Average Return
        f.write(f"{'Average Return':<30}")
        for name, seeds_episodes in experiments_data.items():
            all_returns = []
            for episodes in seeds_episodes:
                returns = [ep['reward'] for ep in episodes]
                all_returns.extend(returns)
            mean_return = np.mean(all_returns)
            std_return = np.std(all_returns)
            f.write(f"{mean_return:6.2f}±{std_return:4.2f}      ")
        f.write("\n")

        # Max Return
        f.write(f"{'Max Return':<30}")
        for name, seeds_episodes in experiments_data.items():
            max_returns = []
            for episodes in seeds_episodes:
                returns = [ep['reward'] for ep in episodes]
                max_returns.append(max(returns))
            mean_max = np.mean(max_returns)
            std_max = np.std(max_returns)
            f.write(f"{mean_max:6.2f}±{std_max:4.2f}      ")
        f.write("\n")

        # Average Episode Length
        f.write(f"{'Avg Episode Length':<30}")
        for name, seeds_episodes in experiments_data.items():
            all_lengths = []
            for episodes in seeds_episodes:
                lengths = [ep['length'] for ep in episodes]
                all_lengths.extend(lengths)
            mean_length = np.mean(all_lengths)
            std_length = np.std(all_lengths)
            f.write(f"{mean_length:6.1f}±{std_length:4.1f}      ")
        f.write("\n")

        # Total Episodes
        f.write(f"{'Total Episodes (per seed)':<30}")
        for name, seeds_episodes in experiments_data.items():
            episode_counts = [len(episodes) for episodes in seeds_episodes]
            mean_count = np.mean(episode_counts)
            std_count = np.std(episode_counts)
            f.write(f"{mean_count:6.0f}±{std_count:4.0f}      ")
        f.write("\n")

        # Achievements Unlocked (>5%)
        f.write(f"{'Achievements Unlocked (>5%)':<30}")
        for name, seeds_episodes in experiments_data.items():
            unlocked_counts = []
            for episodes in seeds_episodes:
                count = 0
                for achievement in ACHIEVEMENTS:
                    key = f'achievement_{achievement}'
                    successes = sum(1 for ep in episodes if ep.get(key, 0) > 0)
                    rate = 100.0 * successes / len(episodes) if episodes else 0.0
                    if rate > 5.0:
                        count += 1
                unlocked_counts.append(count)
            mean_unlocked = np.mean(unlocked_counts)
            std_unlocked = np.std(unlocked_counts)
            f.write(f"{mean_unlocked:6.1f}±{std_unlocked:4.1f}      ")
        f.write("\n")

        f.write("=" * 120 + "\n\n")


def generate_comparison_table(experiments_data, output_file):
    """Generate comparison vs baseline."""
    with open(output_file, 'w') as f:
        f.write("=" * 120 + "\n")
        f.write("IMPROVEMENT OVER RANDOM BASELINE (SEE EXPERIMENTS)\n")
        f.write("=" * 120 + "\n\n")

        # Get random baseline scores
        random_episodes = experiments_data['Random']
        random_scores = [compute_crafter_score(episodes) for episodes in random_episodes]
        random_score = np.mean(random_scores)

        random_returns = []
        for episodes in random_episodes:
            returns = [ep['reward'] for ep in episodes]
            random_returns.extend(returns)
        random_return = np.mean(random_returns)

        f.write(f"{'Method':<25} {'Score':<18} {'vs Random':<18} {'Return':<18} {'vs Random':<18}\n")
        f.write("-" * 120 + "\n")

        for name, seeds_episodes in experiments_data.items():
            # Crafter Score
            scores = [compute_crafter_score(episodes) for episodes in seeds_episodes]
            mean_score = np.mean(scores)
            std_score = np.std(scores)

            if name != 'Random':
                improvement_score = ((mean_score - random_score) / random_score) * 100
                improvement_str = f"+{improvement_score:.1f}%"
            else:
                improvement_str = "baseline"

            # Return
            all_returns = []
            for episodes in seeds_episodes:
                returns = [ep['reward'] for ep in episodes]
                all_returns.extend(returns)
            mean_return = np.mean(all_returns)
            std_return = np.std(all_returns)

            if name != 'Random':
                improvement_return = ((mean_return - random_return) / random_return) * 100
                improvement_return_str = f"+{improvement_return:.1f}%"
            else:
                improvement_return_str = "baseline"

            f.write(f"{name:<25} {mean_score:5.2f}±{std_score:4.2f}     {improvement_str:<18} "
                   f"{mean_return:5.2f}±{std_return:4.2f}     {improvement_return_str:<18}\n")

        f.write("=" * 120 + "\n\n")


def main():
    parser = argparse.ArgumentParser(description='Generate tables for SEE experiments')
    parser.add_argument('--logdir', type=str, default='logdir', help='Base log directory')
    parser.add_argument('--output-dir', type=str, default='analysis_output/see', help='Output directory')

    args = parser.parse_args()

    # Load all SEE experiments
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

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    # Generate tables
    print("Generating SEE tables...")

    generate_summary_table(experiments_data, output_dir / 'summary_table.txt')
    print(f"✓ Generated summary_table.txt")

    generate_achievement_table(experiments_data, output_dir / 'achievement_table.txt')
    print(f"✓ Generated achievement_table.txt")

    generate_comparison_table(experiments_data, output_dir / 'comparison_table.txt')
    print(f"✓ Generated comparison_table.txt")

    print(f"\n✓ All tables saved to {output_dir}/")


if __name__ == '__main__':
    main()
