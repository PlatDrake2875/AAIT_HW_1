import argparse
import pickle
from pathlib import Path

import torch

from src.crafter_wrapper import Env
from src.ppo_agent import PPOAgent


class RandomAgent:
    """An example Random Agent"""

    def __init__(self, action_num) -> None:
        self.action_num = action_num
        # a uniformly random policy
        self.policy = torch.distributions.Categorical(
            torch.ones(action_num) / action_num
        )

    def act(self, observation):
        """Since this is a random agent the observation is not used."""
        return self.policy.sample().item()


def _save_stats(episodic_returns, crt_step, path):
    # save the evaluation stats
    episodic_returns = torch.tensor(episodic_returns)
    avg_return = episodic_returns.mean().item()
    print(
        "[{:06d}] eval results: R/ep={:03.2f}, std={:03.2f}.".format(
            crt_step, avg_return, episodic_returns.std().item()
        )
    )
    with open(path + "/eval_stats.pkl", "ab") as f:
        pickle.dump({"step": crt_step, "avg_return": avg_return}, f)


def eval(agent, env, crt_step, opt):
    """Use the greedy, deterministic policy, not the epsilon-greedy policy you
    might use during training.
    """
    episodic_returns = []
    for _ in range(opt.eval_episodes):
        obs, done = env.reset(), False
        episodic_returns.append(0)
        while not done:
            # For PPO agent, use deterministic actions during evaluation
            if hasattr(agent, "act") and isinstance(agent, PPOAgent):
                action, _, _ = agent.act(obs, deterministic=True)
            else:
                action = agent.act(obs)
            obs, reward, done, info = env.step(action)
            episodic_returns[-1] += reward

    _save_stats(episodic_returns, crt_step, opt.logdir)


def _info(opt):
    try:
        int(opt.logdir.split("/")[-1])
    except:
        print(
            "Warning, logdir path should end in a number indicating a separate"
            + "training run, else the results might be overwritten."
        )
    if Path(opt.logdir).exists():
        print("Warning! Logdir path exists, results can be corrupted.")
    print(f"Saving results in {opt.logdir}.")
    print(
        f"Observations are of dims ({opt.history_length},84,84),"
        + "with values between 0 and 1."
    )
    print(f"Device: {opt.device}")
    if opt.agent_type == "ppo":
        print(f"PPO Agent with:")
        print(f"  Learning rate: {opt.learning_rate}")
        print(f"  Rollout steps: {opt.n_steps}")
        print(f"  Epochs per update: {opt.n_epochs}")
        print(f"  Batch size: {opt.batch_size}")
        print(f"  Gamma: {opt.gamma}")
        print(f"  GAE lambda: {opt.gae_lambda}")
        print(f"  Clip range: {opt.clip_range}")
        print(f"  Entropy coef: {opt.ent_coef}")

        if opt.use_replay:
            print(f"\nPrioritized Experience Replay:")
            print(f"  Enabled: True")
            print(f"  Buffer size: {opt.replay_buffer_size} trajectories")
            print(f"  Replay ratio: {opt.replay_ratio}")
            print(f"  Priority metric: {opt.priority_metric}")
            print(f"  Priority alpha: {opt.priority_alpha}")
            print(f"  Beta annealing: {opt.priority_beta_start} → {opt.priority_beta_end}")
            print(f"  Max importance ratio: {opt.max_importance_ratio}")

        if opt.use_attention:
            print(f"\nSpatial Self-Attention:")
            print(f"  Enabled: True")
            print(f"  Attention heads: {opt.attention_heads}")
            print(f"  Key channels: {opt.attention_key_channels or 8}")

        if opt.use_icm:
            print(f"\nIntrinsic Curiosity Module (ICM):")
            print(f"  Enabled: True")
            print(f"  Forward model coef: {opt.icm_forward_coef}")
            print(f"  Inverse model coef: {opt.icm_inverse_coef}")
            print(f"  Intrinsic reward scaling: {opt.intrinsic_reward_coef}")
            print(f"  Intrinsic gamma: {opt.intrinsic_gamma}")
            print(f"  Intrinsic GAE lambda: {opt.intrinsic_gae_lambda}")

        if opt.use_see:
            print(f"\nSEE (Stable Error-seeking Exploration):")
            print(f"  Enabled: True")
            print(f"  Probe states: {opt.see_probe_states}")
            print(f"  Mixing lambda: {opt.see_mixing_lambda}")
            print(f"  Temperature: {opt.see_temperature}")
            print(f"  Learning rate: {opt.see_learning_rate}")


def main(opt):
    opt.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _info(opt)

    # Create environments
    env = Env("train", opt)
    eval_env = Env("eval", opt)

    # Create agent
    if opt.agent_type == "random":
        agent = RandomAgent(env.action_space.n)
    elif opt.agent_type == "ppo":
        observation_shape = (opt.history_length, 84, 84)
        agent = PPOAgent(
            observation_shape=observation_shape,
            num_actions=env.action_space.n,
            device=opt.device,
            learning_rate=opt.learning_rate,
            gamma=opt.gamma,
            gae_lambda=opt.gae_lambda,
            clip_range=opt.clip_range,
            clip_range_vf=opt.clip_range_vf,
            ent_coef=opt.ent_coef,
            vf_coef=opt.vf_coef,
            max_grad_norm=opt.max_grad_norm,
            n_steps=opt.n_steps,
            n_epochs=opt.n_epochs,
            batch_size=opt.batch_size,
            normalize_advantage=opt.normalize_advantage,
            # Replay parameters
            use_replay=opt.use_replay,
            replay_buffer_size=opt.replay_buffer_size,
            replay_ratio=opt.replay_ratio,
            priority_alpha=opt.priority_alpha,
            priority_beta_start=opt.priority_beta_start,
            priority_beta_end=opt.priority_beta_end,
            priority_beta_anneal_steps=opt.priority_beta_anneal_steps,
            priority_metric=opt.priority_metric,
            max_importance_ratio=opt.max_importance_ratio,
            # Attention parameters
            use_attention=opt.use_attention,
            attention_heads=opt.attention_heads,
            attention_key_channels=opt.attention_key_channels,
            # ICM parameters
            use_icm=opt.use_icm,
            icm_forward_coef=opt.icm_forward_coef,
            icm_inverse_coef=opt.icm_inverse_coef,
            intrinsic_reward_coef=opt.intrinsic_reward_coef,
            intrinsic_gamma=opt.intrinsic_gamma,
            intrinsic_gae_lambda=opt.intrinsic_gae_lambda,
            # SEE parameters
            use_see=opt.use_see,
            see_probe_states=opt.see_probe_states,
            see_mixing_lambda=opt.see_mixing_lambda,
            see_temperature=opt.see_temperature,
            see_learning_rate=opt.see_learning_rate,
        )
    else:
        raise ValueError(f"Unknown agent type: {opt.agent_type}")

    # Create log directory
    Path(opt.logdir).mkdir(parents=True, exist_ok=True)

    # Main training loop
    if opt.agent_type == "random":
        # Original random agent loop
        ep_cnt, step_cnt, done = 0, 0, True
        while step_cnt < opt.steps or not done:
            if done:
                ep_cnt += 1
                obs, done = env.reset(), False

            action = agent.act(obs)
            obs, reward, done, info = env.step(action)

            step_cnt += 1

            # evaluate once in a while
            if step_cnt % opt.eval_interval == 0:
                eval(agent, eval_env, step_cnt, opt)

    elif opt.agent_type == "ppo":
        # PPO training loop with rollout collection
        step_cnt = 0
        ep_cnt = 0
        obs, done = env.reset(), False
        episode_reward = 0

        while step_cnt < opt.steps:
            # Collect rollout
            for rollout_step in range(opt.n_steps):
                # Select action
                action, value, log_prob = agent.act(obs, deterministic=False)

                # Step environment
                next_obs, reward, next_done, info = env.step(action)
                episode_reward += reward

                # Store transition (with next_obs for ICM)
                agent.store_transition(obs, action, reward, value, log_prob, done, next_observation=next_obs)

                # Update state
                obs = next_obs
                done = next_done
                step_cnt += 1

                # Handle episode termination
                if done:
                    ep_cnt += 1
                    print(f"[{step_cnt:06d}] Episode {ep_cnt} finished. Return: {episode_reward:.2f}")
                    obs, done = env.reset(), False
                    episode_reward = 0

                # Check if we've reached the step limit
                if step_cnt >= opt.steps:
                    break

            # PPO update
            if step_cnt < opt.steps or len(agent.buffer) > 0:
                stats = agent.update(obs, done)

                # Print training statistics
                if step_cnt % (opt.n_steps * 10) == 0:  # Print every 10 updates
                    print(
                        f"[{step_cnt:06d}] "
                        f"Policy Loss: {stats['policy_loss']:.4f}, "
                        f"Value Loss: {stats['value_loss']:.4f}, "
                        f"Entropy: {-stats['entropy_loss']:.4f}, "
                        f"KL: {stats['approx_kl']:.4f}, "
                        f"Clip Frac: {stats['clip_fraction']:.4f}, "
                        f"Explained Var: {stats['explained_variance']:.4f}"
                    )

            # Evaluate
            if step_cnt % opt.eval_interval == 0 and step_cnt > 0:
                eval(agent, eval_env, step_cnt, opt)

                # Save checkpoint
                if opt.save_checkpoints:
                    checkpoint_path = Path(opt.logdir) / f"checkpoint_{step_cnt}.pt"
                    agent.save(checkpoint_path)
                    print(f"Saved checkpoint to {checkpoint_path}")

        # Final evaluation
        if step_cnt % opt.eval_interval != 0:
            eval(agent, eval_env, step_cnt, opt)

        # Save final model
        final_path = Path(opt.logdir) / "final_model.pt"
        agent.save(final_path)
        print(f"Saved final model to {final_path}")


def get_options():
    """Configures a parser. Extend this with all the best performing hyperparameters of
    your agent as defaults.

    For devel purposes feel free to change the number of training steps and
    the evaluation interval.
    """
    parser = argparse.ArgumentParser()

    # General options
    parser.add_argument("--agent-type", default="ppo", choices=["random", "ppo"],
                        help="Type of agent to train")
    parser.add_argument("--logdir", default="logdir/ppo_agent/0")
    parser.add_argument(
        "--steps",
        type=int,
        metavar="STEPS",
        default=1_000_000,
        help="Total number of training steps.",
    )
    parser.add_argument(
        "-hist-len",
        "--history-length",
        default=4,
        type=int,
        help="The number of frames to stack when creating an observation.",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=100_000,
        metavar="STEPS",
        help="Number of training steps between evaluations",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=20,
        metavar="N",
        help="Number of evaluation episodes to average over",
    )
    parser.add_argument(
        "--save-checkpoints",
        action="store_true",
        default=False,
        help="Save model checkpoints during training",
    )

    # PPO hyperparameters (tuned defaults)
    parser.add_argument("--learning-rate", type=float, default=2.5e-4,
                        help="Learning rate for Adam optimizer")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95,
                        help="GAE lambda parameter")
    parser.add_argument("--clip-range", type=float, default=0.2,
                        help="PPO clipping parameter epsilon")
    parser.add_argument("--clip-range-vf", type=float, default=None,
                        help="Value function clipping (None to disable)")
    parser.add_argument("--ent-coef", type=float, default=0.01,
                        help="Entropy loss coefficient")
    parser.add_argument("--vf-coef", type=float, default=0.5,
                        help="Value loss coefficient")
    parser.add_argument("--max-grad-norm", type=float, default=0.5,
                        help="Maximum gradient norm for clipping")
    parser.add_argument("--n-steps", type=int, default=128,
                        help="Number of steps per rollout")
    parser.add_argument("--n-epochs", type=int, default=4,
                        help="Number of epochs per update")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="Minibatch size for updates")
    parser.add_argument("--normalize-advantage", action="store_true", default=True,
                        help="Normalize advantages")

    # Prioritized experience replay parameters
    parser.add_argument("--use-replay", action="store_true", default=False,
                        help="Enable prioritized experience replay")
    parser.add_argument("--replay-buffer-size", type=int, default=30,
                        help="Maximum number of trajectories to store in replay buffer")
    parser.add_argument("--replay-ratio", type=float, default=0.25,
                        help="Fraction of replay training vs on-policy training")
    parser.add_argument("--priority-alpha", type=float, default=0.6,
                        help="Prioritization exponent (0=uniform, 1=full prioritization)")
    parser.add_argument("--priority-beta-start", type=float, default=0.4,
                        help="Initial importance sampling correction")
    parser.add_argument("--priority-beta-end", type=float, default=1.0,
                        help="Final importance sampling correction")
    parser.add_argument("--priority-beta-anneal-steps", type=int, default=100000,
                        help="Steps to anneal beta from start to end")
    parser.add_argument("--priority-metric", type=str, default="mean_gae",
                        choices=["mean_gae", "max_gae", "max_td", "reward"],
                        help="How to compute trajectory priority")
    parser.add_argument("--max-importance-ratio", type=float, default=2.0,
                        help="Maximum importance sampling ratio for off-policy corrections")

    # Spatial self-attention parameters
    parser.add_argument("--use-attention", action="store_true", default=False,
                        help="Enable spatial self-attention in the network")
    parser.add_argument("--attention-heads", type=int, default=1,
                        help="Number of attention heads")
    parser.add_argument("--attention-key-channels", type=int, default=None,
                        help="Dimension for Q,K projections in attention (default: 8)")

    # ICM (Intrinsic Curiosity Module) parameters
    parser.add_argument("--use-icm", action="store_true", default=False,
                        help="Enable Intrinsic Curiosity Module for exploration")
    parser.add_argument("--icm-forward-coef", type=float, default=0.2,
                        help="Weight for ICM forward model loss")
    parser.add_argument("--icm-inverse-coef", type=float, default=0.8,
                        help="Weight for ICM inverse model loss")
    parser.add_argument("--intrinsic-reward-coef", type=float, default=0.01,
                        help="Scaling factor for intrinsic curiosity rewards")
    parser.add_argument("--intrinsic-gamma", type=float, default=0.99,
                        help="Discount factor for intrinsic rewards")
    parser.add_argument("--intrinsic-gae-lambda", type=float, default=0.95,
                        help="GAE lambda parameter for intrinsic returns")

    # SEE (Stable Error-seeking Exploration) parameters
    parser.add_argument("--use-see", action="store_true", default=False,
                        help="Enable SEE (Stable Error-seeking Exploration)")
    parser.add_argument("--see-probe-states", type=int, default=16,
                        help="Number of probe states for fingerprinting")
    parser.add_argument("--see-mixing-lambda", type=float, default=0.5,
                        help="Policy mixing weight (1=pure exploration, 0=pure exploitation)")
    parser.add_argument("--see-temperature", type=float, default=1.0,
                        help="Temperature for Boltzmann policy mixing")
    parser.add_argument("--see-learning-rate", type=float, default=2.5e-4,
                        help="Learning rate for SEE exploration network")

    return parser.parse_args()


if __name__ == "__main__":
    main(get_options())
