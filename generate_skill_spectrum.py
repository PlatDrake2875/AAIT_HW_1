#!/usr/bin/env python3
"""
Generate skill spectrum plot (bonus visualization for assignment).
Shows distribution of success rates across all 22 Crafter achievements.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

# All 22 Crafter achievements
ACHIEVEMENTS = [
    'collect_coal', 'collect_diamond', 'collect_drink', 'collect_iron',
    'collect_sapling', 'collect_stone', 'collect_wood', 'defeat_skeleton',
    'defeat_zombie', 'eat_cow', 'eat_plant', 'make_iron_pickaxe',
    'make_iron_sword', 'make_stone_pickaxe', 'make_stone_sword',
    'make_wood_pickaxe', 'make_wood_sword', 'place_furnace', 'place_plant',
    'place_stone', 'place_table', 'wake_up'
]

# Pretty names for achievements
ACHIEVEMENT_NAMES = {
    'collect_coal': 'Collect Coal',
    'collect_diamond': 'Collect Diamond',
    'collect_drink': 'Collect Drink',
    'collect_iron': 'Collect Iron',
    'collect_sapling': 'Collect Sapling',
    'collect_stone': 'Collect Stone',
    'collect_wood': 'Collect Wood',
    'defeat_skeleton': 'Defeat Skeleton',
    'defeat_zombie': 'Defeat Zombie',
    'eat_cow': 'Eat Cow',
    'eat_plant': 'Eat Plant',
    'make_iron_pickaxe': 'Make Iron Pickaxe',
    'make_iron_sword': 'Make Iron Sword',
    'make_stone_pickaxe': 'Make Stone Pickaxe',
    'make_stone_sword': 'Make Stone Sword',
    'make_wood_pickaxe': 'Make Wood Pickaxe',
    'make_wood_sword': 'Make Wood Sword',
    'place_furnace': 'Place Furnace',
    'place_plant': 'Place Plant',
    'place_stone': 'Place Stone',
    'place_table': 'Place Table',
    'wake_up': 'Wake Up'
}

def load_experiment_achievements(exp_dir):
    """Load achievement success rates for all seeds in an experiment."""
    exp_path = Path(exp_dir)
    all_achievements = defaultdict(list)

    for seed_dir in sorted(exp_path.glob('[0-9]')):
        stats_file = seed_dir / 'stats.jsonl'
        if not stats_file.exists():
            continue

        # Read all episodes
        episodes = []
        with open(stats_file, 'r') as f:
            for line in f:
                episodes.append(json.loads(line))

        if not episodes:
            continue

        # Calculate achievement success rates for this seed
        for achievement in ACHIEVEMENTS:
            successes = sum(1 for ep in episodes if ep.get(achievement, 0) > 0)
            rate = 100 * successes / len(episodes)
            all_achievements[achievement].append(rate)

    # Average across seeds
    avg_achievements = {}
    for achievement, rates in all_achievements.items():
        if rates:
            avg_achievements[achievement] = np.mean(rates)
        else:
            avg_achievements[achievement] = 0.0

    return avg_achievements

def main():
    logdir = Path('/home/ldg/Master/AAIT/AAIT_HW_1/logdir')

    # Experiments to include (main ones)
    experiments = {
        'Random': '200k_random',
        'PPO': '200k_ppo',
        'PPO+Replay': '200k_ppo_replay',
        'PPO+ICM': '200k_ppo_icm',
        'PPO+Attn': '200k_attention_ppo',
        'PPO+Replay+Attn': '200k_attention_ppo_replay',
        'PPO+ICM+Attn': '200k_attention_ppo_icm',
    }

    # Load achievement data for each experiment
    exp_data = {}
    for name, dirname in experiments.items():
        exp_path = logdir / dirname
        if exp_path.exists():
            exp_data[name] = load_experiment_achievements(exp_path)
            print(f"Loaded {name}: {len(exp_data[name])} achievements")
        else:
            print(f"Warning: {exp_path} not found")

    if not exp_data:
        print("No experiment data found!")
        return

    # Get achievement list sorted by average success rate across all methods
    achievement_avg_rates = defaultdict(float)
    for exp_name, achievements in exp_data.items():
        for achievement, rate in achievements.items():
            achievement_avg_rates[achievement] += rate / len(exp_data)

    sorted_achievements = sorted(achievement_avg_rates.items(),
                                  key=lambda x: x[1], reverse=True)

    # Create the spectrum plot
    fig, ax = plt.subplots(figsize=(14, 8))

    # Colors for each method
    colors = {
        'Random': '#808080',
        'PPO': '#1f77b4',
        'PPO+Replay': '#ff7f0e',
        'PPO+ICM': '#2ca02c',
        'PPO+Attn': '#9467bd',
        'PPO+Replay+Attn': '#d62728',
        'PPO+ICM+Attn': '#8c564b',
    }

    # Plot each method
    x_pos = np.arange(len(sorted_achievements))
    width = 0.11
    offsets = np.linspace(-3*width, 3*width, len(exp_data))

    for idx, (exp_name, offset) in enumerate(zip(exp_data.keys(), offsets)):
        achievements = exp_data[exp_name]
        rates = [achievements.get(ach, 0.0) for ach, _ in sorted_achievements]

        ax.bar(x_pos + offset, rates, width,
               label=exp_name, color=colors.get(exp_name, 'gray'),
               alpha=0.8)

    # Formatting
    ax.set_xlabel('Crafter Achievements (sorted by average success rate)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
    ax.set_title('Skill Spectrum: Achievement Success Rates Across All Methods',
                 fontsize=14, fontweight='bold', pad=20)

    # X-axis labels
    achievement_labels = [ACHIEVEMENT_NAMES.get(ach, ach).replace(' ', '\n')
                          for ach, _ in sorted_achievements]
    ax.set_xticks(x_pos)
    ax.set_xticklabels(achievement_labels, rotation=45, ha='right', fontsize=9)

    # Legend
    ax.legend(loc='upper right', fontsize=10, framealpha=0.95)

    # Grid
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(0, 105)

    # Tight layout
    plt.tight_layout()

    # Save
    output_path = Path('/home/ldg/Master/AAIT/AAIT_HW_1/report/figures/skill_spectrum.png')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved skill spectrum plot to {output_path}")

    # Also create a simpler version showing just the best method
    fig2, ax2 = plt.subplots(figsize=(12, 6))

    # Use best method (PPO+Replay+Attn)
    best_method = 'PPO+Replay+Attn'
    if best_method in exp_data:
        best_achievements = exp_data[best_method]
        rates = [best_achievements.get(ach, 0.0) for ach, _ in sorted_achievements]

        # Color based on success rate
        bar_colors = ['#d62728' if r > 50 else '#ff7f0e' if r > 10 else '#1f77b4'
                      for r in rates]

        bars = ax2.bar(x_pos, rates, color=bar_colors, alpha=0.8, edgecolor='black', linewidth=0.5)

        # Add value labels on top of bars for high-success achievements
        for i, (bar, rate) in enumerate(zip(bars, rates)):
            if rate > 10:
                ax2.text(bar.get_x() + bar.get_width()/2, rate + 2,
                        f'{rate:.1f}%', ha='center', va='bottom', fontsize=8)

        ax2.set_xlabel('Crafter Achievements (sorted by success rate)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
        ax2.set_title(f'Skill Mastery Spectrum: {best_method}',
                     fontsize=14, fontweight='bold', pad=20)

        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(achievement_labels, rotation=45, ha='right', fontsize=9)

        # Add horizontal lines for reference
        ax2.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='50% threshold')
        ax2.axhline(y=10, color='gray', linestyle=':', alpha=0.3, label='10% threshold')

        ax2.legend(loc='upper right', fontsize=10)
        ax2.grid(axis='y', alpha=0.3, linestyle='--')
        ax2.set_ylim(0, 105)

        plt.tight_layout()

        output_path2 = Path('/home/ldg/Master/AAIT/AAIT_HW_1/report/figures/skill_spectrum_best.png')
        plt.savefig(output_path2, dpi=300, bbox_inches='tight')
        print(f"Saved single-method spectrum plot to {output_path2}")

    plt.close('all')

if __name__ == '__main__':
    main()
