"""
Compute Crafter metrics from training logs.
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
        print(f"Warning: {stats_file} not found")
        return []

    episodes = []
    with open(stats_file, 'r') as f:
        for line in f:
            episodes.append(json.loads(line))
    return episodes


def compute_success_rates(episodes):
    """Compute success rate for each achievement."""
    success_rates = {}

    for achievement in ACHIEVEMENTS:
        key = f'achievement_{achievement}'
        successes = sum(1 for ep in episodes if ep.get(key, 0) > 0)
        success_rates[achievement] = 100.0 * successes / len(episodes) if episodes else 0.0

    return success_rates


def compute_crafter_score(success_rates):
    """
    Compute Crafter score as geometric mean of success rates.
    Score = exp(1/N * sum(ln(1 + s_i))) - 1
    where s_i are success rates in [0, 100]
    """
    rates = list(success_rates.values())
    log_sum = sum(np.log(1.0 + rate) for rate in rates)
    score = np.exp(log_sum / len(rates)) - 1.0
    return score


def compute_average_return(episodes, last_n=None):
    """Compute average return, optionally over last N episodes."""
    if not episodes:
        return 0.0

    if last_n:
        episodes = episodes[-last_n:]

    returns = [ep['reward'] for ep in episodes]
    return np.mean(returns), np.std(returns)


def analyze_run(logdir, name="Agent"):
    """Analyze a single training run."""
    episodes = load_stats(logdir)

    if not episodes:
        print(f"\nNo data found for {name} in {logdir}")
        return None

    success_rates = compute_success_rates(episodes)
    score = compute_crafter_score(success_rates)
    avg_return, std_return = compute_average_return(episodes)

    print(f"\n{'='*60}")
    print(f"{name} - {logdir}")
    print(f"{'='*60}")
    print(f"Total episodes: {len(episodes)}")
    print(f"Average return: {avg_return:.2f} ± {std_return:.2f}")
    print(f"Crafter score: {score:.2f}%")

    print(f"\nAchievement Success Rates:")
    print("-" * 60)
    for achievement, rate in sorted(success_rates.items(), key=lambda x: -x[1]):
        if rate > 0:
            print(f"  {achievement:25s}: {rate:6.2f}%")

    return {
        'episodes': len(episodes),
        'avg_return': avg_return,
        'std_return': std_return,
        'score': score,
        'success_rates': success_rates
    }


def compare_runs(runs_data):
    """Compare multiple runs."""
    print(f"\n{'='*60}")
    print("COMPARISON SUMMARY")
    print(f"{'='*60}")

    for name, data in runs_data.items():
        if data:
            print(f"{name:20s}: Score={data['score']:6.2f}%  Return={data['avg_return']:6.2f}±{data['std_return']:.2f}")


def main():
    parser = argparse.ArgumentParser(description='Compute Crafter metrics')
    parser.add_argument('--logdir', type=str, nargs='+', help='Log directories to analyze')
    parser.add_argument('--names', type=str, nargs='+', help='Names for each logdir')
    parser.add_argument('--random', type=str, help='Random agent logdir')
    parser.add_argument('--ppo', type=str, nargs='+', help='PPO agent logdirs (multiple seeds)')

    args = parser.parse_args()

    runs_data = {}

    if args.logdir and args.names:
        for logdir, name in zip(args.logdir, args.names):
            runs_data[name] = analyze_run(logdir, name)

    if args.random:
        runs_data['Random'] = analyze_run(args.random, 'Random Agent')

    if args.ppo:
        for i, logdir in enumerate(args.ppo, 1):
            runs_data[f'PPO-{i}'] = analyze_run(logdir, f'PPO Agent (seed {i})')

        # Compute average across PPO runs
        if len(args.ppo) > 1:
            ppo_scores = [runs_data[f'PPO-{i}']['score'] for i in range(1, len(args.ppo)+1) if runs_data.get(f'PPO-{i}')]
            ppo_returns = [runs_data[f'PPO-{i}']['avg_return'] for i in range(1, len(args.ppo)+1) if runs_data.get(f'PPO-{i}')]

            print(f"\n{'='*60}")
            print("PPO AVERAGE (across seeds)")
            print(f"{'='*60}")
            print(f"Average Crafter Score: {np.mean(ppo_scores):.2f}% ± {np.std(ppo_scores):.2f}%")
            print(f"Average Return: {np.mean(ppo_returns):.2f} ± {np.std(ppo_returns):.2f}")

    if len(runs_data) > 1:
        compare_runs(runs_data)


if __name__ == '__main__':
    main()
