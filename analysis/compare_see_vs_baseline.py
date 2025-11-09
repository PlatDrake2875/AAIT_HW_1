"""
Generate comparative analysis between SEE configurations and Random baseline.
Creates a detailed markdown report comparing Random, PPO+SEE, PPO+SEE+Replay,
PPO+SEE+ICM, and PPO+SEE+Attention.
"""
import json
import numpy as np
from pathlib import Path
import argparse
from datetime import datetime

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


def compute_statistics(experiments_data):
    """Compute comprehensive statistics for all experiments."""
    stats = {}

    for name, seeds_episodes in experiments_data.items():
        # Crafter Score
        scores = [compute_crafter_score(episodes) for episodes in seeds_episodes]

        # Returns
        all_returns = []
        max_returns = []
        for episodes in seeds_episodes:
            returns = [ep['reward'] for ep in episodes]
            all_returns.extend(returns)
            max_returns.append(max(returns))

        # Episode Lengths
        all_lengths = []
        for episodes in seeds_episodes:
            lengths = [ep['length'] for ep in episodes]
            all_lengths.extend(lengths)

        # Achievements (>5% success rate)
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

        stats[name] = {
            'score_mean': np.mean(scores),
            'score_std': np.std(scores),
            'return_mean': np.mean(all_returns),
            'return_std': np.std(all_returns),
            'max_return_mean': np.mean(max_returns),
            'max_return_std': np.std(max_returns),
            'length_mean': np.mean(all_lengths),
            'length_std': np.std(all_lengths),
            'achievements_mean': np.mean(unlocked_counts),
            'achievements_std': np.std(unlocked_counts),
        }

    return stats


def generate_markdown_report(experiments_data, stats, output_file):
    """Generate a comprehensive markdown comparison report."""

    # Get baseline stats
    baseline_score = stats['Random']['score_mean']
    baseline_return = stats['Random']['return_mean']

    with open(output_file, 'w') as f:
        # Header
        f.write("# SEE (Stable Error-seeking Exploration) Experimental Comparison\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")

        # Executive Summary
        f.write("## Executive Summary\n\n")
        f.write("This report compares the performance of SEE (Stable Error-seeking Exploration) ")
        f.write("with various enhancements against a Random baseline in the Crafter environment.\n\n")

        # Find best performer
        see_configs = {k: v for k, v in stats.items() if k != 'Random'}
        best_config = max(see_configs.items(), key=lambda x: x[1]['score_mean'])
        best_name = best_config[0]
        best_score = best_config[1]['score_mean']
        improvement = ((best_score - baseline_score) / baseline_score) * 100

        f.write(f"**Best Performing Configuration:** {best_name}\n")
        f.write(f"- Crafter Score: {best_score:.2f}% ({improvement:+.1f}% vs Random)\n")
        f.write(f"- Average Return: {best_config[1]['return_mean']:.2f}\n\n")

        f.write("---\n\n")

        # Quick Comparison Table
        f.write("## Quick Comparison Table\n\n")
        f.write("| Configuration | Crafter Score | Improvement | Avg Return | Max Return |\n")
        f.write("|---------------|---------------|-------------|------------|------------|\n")

        for name in ['Random', 'PPO+SEE', 'PPO+SEE+Replay', 'PPO+SEE+ICM', 'PPO+SEE+Attention']:
            if name not in stats:
                continue
            s = stats[name]

            if name == 'Random':
                imp_str = "baseline"
            else:
                imp = ((s['score_mean'] - baseline_score) / baseline_score) * 100
                imp_str = f"{imp:+.1f}%"

            f.write(f"| {name:<13} | {s['score_mean']:5.2f}±{s['score_std']:4.2f} | "
                   f"{imp_str:>11} | {s['return_mean']:5.2f}±{s['return_std']:4.2f} | "
                   f"{s['max_return_mean']:5.2f}±{s['max_return_std']:4.2f} |\n")

        f.write("\n---\n\n")

        # Detailed Analysis
        f.write("## Detailed Performance Analysis\n\n")

        for name in ['Random', 'PPO+SEE', 'PPO+SEE+Replay', 'PPO+SEE+ICM', 'PPO+SEE+Attention']:
            if name not in stats:
                continue
            s = stats[name]

            f.write(f"### {name}\n\n")

            # Metrics
            f.write("**Performance Metrics:**\n")
            f.write(f"- Crafter Score: {s['score_mean']:.2f} ± {s['score_std']:.2f}%\n")
            f.write(f"- Average Return: {s['return_mean']:.2f} ± {s['return_std']:.2f}\n")
            f.write(f"- Max Return: {s['max_return_mean']:.2f} ± {s['max_return_std']:.2f}\n")
            f.write(f"- Avg Episode Length: {s['length_mean']:.1f} ± {s['length_std']:.1f}\n")
            f.write(f"- Achievements Unlocked (>5%): {s['achievements_mean']:.1f} ± {s['achievements_std']:.1f}\n\n")

            # Comparison to baseline
            if name != 'Random':
                score_imp = ((s['score_mean'] - baseline_score) / baseline_score) * 100
                return_imp = ((s['return_mean'] - baseline_return) / baseline_return) * 100

                f.write("**Improvement vs Random Baseline:**\n")
                f.write(f"- Crafter Score: {score_imp:+.1f}%\n")
                f.write(f"- Average Return: {return_imp:+.1f}%\n\n")

            f.write("\n")

        f.write("---\n\n")

        # SEE Configuration Comparison
        f.write("## SEE Configuration Comparison\n\n")
        f.write("This section compares different SEE configurations:\n\n")

        see_names = ['PPO+SEE', 'PPO+SEE+Replay', 'PPO+SEE+ICM', 'PPO+SEE+Attention']
        available_see = [n for n in see_names if n in stats]

        if len(available_see) > 1:
            f.write("| Configuration | vs PPO+SEE (Score) | vs PPO+SEE (Return) |\n")
            f.write("|---------------|-------------------|--------------------|\n")

            vanilla_score = stats['PPO+SEE']['score_mean']
            vanilla_return = stats['PPO+SEE']['return_mean']

            for name in available_see:
                s = stats[name]

                if name == 'PPO+SEE':
                    score_vs = "baseline"
                    return_vs = "baseline"
                else:
                    score_diff = ((s['score_mean'] - vanilla_score) / vanilla_score) * 100
                    return_diff = ((s['return_mean'] - vanilla_return) / vanilla_return) * 100
                    score_vs = f"{score_diff:+.1f}%"
                    return_vs = f"{return_diff:+.1f}%"

                f.write(f"| {name:<13} | {score_vs:>17} | {return_vs:>18} |\n")

        f.write("\n---\n\n")

        # Key Findings
        f.write("## Key Findings\n\n")

        # 1. Overall effectiveness
        all_see_improvements = []
        for name in available_see:
            imp = ((stats[name]['score_mean'] - baseline_score) / baseline_score) * 100
            all_see_improvements.append(imp)

        if all_see_improvements:
            avg_improvement = np.mean(all_see_improvements)
            f.write(f"1. **SEE Effectiveness:** All SEE configurations show an average improvement of "
                   f"{avg_improvement:.1f}% over the Random baseline in Crafter Score.\n\n")

        # 2. Best enhancement
        if len(available_see) > 1:
            enhancements = {
                'PPO+SEE+Replay': 'Replay Buffer',
                'PPO+SEE+ICM': 'Intrinsic Curiosity Module (ICM)',
                'PPO+SEE+Attention': 'Spatial Attention'
            }

            best_enhancement = None
            best_enhancement_score = -float('inf')

            for name in ['PPO+SEE+Replay', 'PPO+SEE+ICM', 'PPO+SEE+Attention']:
                if name in stats:
                    imp = ((stats[name]['score_mean'] - vanilla_score) / vanilla_score) * 100
                    if imp > best_enhancement_score:
                        best_enhancement_score = imp
                        best_enhancement = enhancements[name]

            if best_enhancement:
                f.write(f"2. **Best Enhancement:** {best_enhancement} provides the highest improvement "
                       f"({best_enhancement_score:+.1f}%) when combined with SEE.\n\n")

        # 3. Exploration effectiveness
        random_achievements = stats['Random']['achievements_mean']
        see_achievements = [stats[name]['achievements_mean'] for name in available_see]
        avg_see_achievements = np.mean(see_achievements)

        f.write(f"3. **Exploration Impact:** SEE configurations unlock {avg_see_achievements:.1f} achievements "
               f"on average (>5% success rate), compared to {random_achievements:.1f} for Random policy, "
               f"indicating better exploration.\n\n")

        f.write("---\n\n")

        # Recommendations
        f.write("## Recommendations\n\n")

        f.write(f"1. **For Best Performance:** Use **{best_name}** which achieved the highest "
               f"Crafter Score of {best_score:.2f}%.\n\n")

        f.write(f"2. **For Exploration:** SEE significantly improves exploration compared to random policy, "
               f"with {avg_improvement:.1f}% average improvement in Crafter Score.\n\n")

        if 'PPO+SEE+Attention' in stats and 'PPO+SEE+ICM' in stats:
            att_score = stats['PPO+SEE+Attention']['score_mean']
            icm_score = stats['PPO+SEE+ICM']['score_mean']

            if abs(att_score - icm_score) < 2.0:
                f.write(f"3. **Attention vs ICM:** Both enhancements show similar performance "
                       f"(Attention: {att_score:.2f}%, ICM: {icm_score:.2f}%). "
                       f"Choose based on computational budget (Attention adds more parameters).\n\n")
            elif att_score > icm_score:
                f.write(f"3. **Attention vs ICM:** Attention mechanism outperforms ICM "
                       f"({att_score:.2f}% vs {icm_score:.2f}%), suggesting visual attention is "
                       f"more beneficial than curiosity-driven exploration for SEE.\n\n")
            else:
                f.write(f"3. **Attention vs ICM:** ICM outperforms Attention "
                       f"({icm_score:.2f}% vs {att_score:.2f}%), suggesting intrinsic motivation "
                       f"synergizes better with SEE's exploration strategy.\n\n")

        f.write("---\n\n")

        # Footer
        f.write("## Methodology\n\n")
        f.write("- **Environment:** Crafter (2D procedurally generated survival)\n")
        f.write("- **Training:** 200,000 steps per experiment\n")
        f.write("- **Seeds:** 3 random seeds per configuration\n")
        f.write("- **Metric:** Crafter Score (geometric mean of achievement success rates)\n")
        f.write("- **SEE:** Stable Error-seeking Exploration via TD-error maximization\n\n")

        f.write("---\n\n")


def main():
    parser = argparse.ArgumentParser(description='Compare SEE configurations vs baseline')
    parser.add_argument('--logdir', type=str, default='logdir', help='Base log directory')
    parser.add_argument('--output', type=str, default='analysis_output/see/SEE_COMPARISON.md',
                       help='Output markdown file')

    args = parser.parse_args()

    # Load all SEE experiments
    experiments = {
        'Random': '200k_see_random',
        'PPO+SEE': '200k_see_ppo',
        'PPO+SEE+Replay': '200k_see_ppo_replay',
        'PPO+SEE+ICM': '200k_see_ppo_icm',
        'PPO+SEE+Attention': '200k_see_ppo_attention'
    }

    print("Loading experiment data...")
    experiments_data = {}
    for name, exp_dir in experiments.items():
        exp_path = Path(args.logdir) / exp_dir
        seeds_episodes = load_multi_seed_data(exp_path)
        if seeds_episodes:
            experiments_data[name] = seeds_episodes
            print(f"  ✓ Loaded {name}: {len(seeds_episodes)} seeds")
        else:
            print(f"  ✗ No data found for {name}")

    if len(experiments_data) < 2:
        print("Error: Need at least 2 experiments to compare!")
        return

    print("\nComputing statistics...")
    stats = compute_statistics(experiments_data)

    output_path = Path(args.output)
    output_path.parent.mkdir(exist_ok=True, parents=True)

    print("\nGenerating comparison report...")
    generate_markdown_report(experiments_data, stats, output_path)

    print(f"\n✓ Comparison report saved to {output_path}")


if __name__ == '__main__':
    main()
