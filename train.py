import os
import argparse
import warnings
import grid2op
from lightsim2grid import LightSimBackend
from grid2op.Chronics import FromHandlers
from grid2op.Reward import L2RPNSandBoxScore
from grid2op.Chronics.handlers import PerfectForecastHandler, CSVHandler
from baseline_agents.trainer.actor_trainer import ACTrainer
from baseline_agents.trainer.ppo_trainer import PPOTrainer
from baseline_agents.utils.custom_reward import LossReward, MarginReward
from config import actor_critic_config, ppo_config



ENV_CASE = {
    "14": "l2rpn_case14_sandbox",
    "14_real": "l2rpn_case14_realistic",
}


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train Actor-Critic agent on Grid2Op L2RPN environments (with handlers + forecasts)."
    )
    p.add_argument(
        "--case",
        choices=sorted(ENV_CASE.keys()),
        default="14",
        help="Which environment to use.",
    )
    p.add_argument(
    "--algo",
    choices=["ac", "ppo"],
    default="ac",
    help="Training algorithm: ac = Actor-Critic, ppo = PPO",
    )
    p.add_argument(
        "--forecast",
        type=int,
        default=1,
        help="Number of forecast horizons. Horizons are (i+1)*5 minutes, i=0..forecast-1.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed for env + python hashing (best-effort).",
    )
    p.add_argument(
        "--disable-multiprocessing",
        action="store_true",
        help="Force Grid2Op runner to be sequential (useful on Windows).",
    )
    p.add_argument(
        "--ignore-warnings",
        action="store_true",
        help="Silence Python warnings.",
    )
    return p


def create_env(args: argparse.Namespace):
    """Create a Grid2Op environment based on CLI args."""
    if args.ignore_warnings:
        warnings.filterwarnings("ignore")

    if args.disable_multiprocessing:
        # Recommended by Grid2Op docs when multiprocessing causes issues (esp. Windows)
        from grid2op.Runner import Runner
        os.environ[Runner.FORCE_SEQUENTIAL] = "1"

    env_name = ENV_CASE[args.case]

    # forecast horizons in minutes steps (Grid2Op default timestep is usually 5 minutes)
    h_forecast = [(i + 1) * 5 for i in range(max(0, args.forecast))]

    env = grid2op.make(
        env_name,
        reward_class=L2RPNSandBoxScore,
        backend=LightSimBackend(),
        other_rewards={"loss": LossReward, "margin": MarginReward},
        data_feeding_kwargs={
            "gridvalueClass": FromHandlers,
            "gen_p_handler": CSVHandler("prod_p"),
            "load_p_handler": CSVHandler("load_p"),
            "gen_v_handler": CSVHandler("prod_v"),
            "load_q_handler": CSVHandler("load_q"),
            "h_forecast": h_forecast,  # e.g. [5] or [5,10,15,...]
            "gen_p_for_handler": PerfectForecastHandler("prod_p_forecasted"),
            "load_p_for_handler": PerfectForecastHandler("load_p_forecasted"),
            "load_q_for_handler": PerfectForecastHandler("load_q_forecasted"),
        },
    )

    # Best-effort seeding
    if args.seed is not None:
        try:
            env.seed(args.seed)
        except Exception:
            pass
        try:
            env.action_space.seed(args.seed)
        except Exception:
            pass
        try:
            env.observation_space.seed(args.seed)
        except Exception:
            pass

    return env


def actor_critic_train(args: argparse.Namespace):
    env = create_env(args)
    trainer = ACTrainer(env=env, config=actor_critic_config)
    trainer.train()


def ppo_training(args: argparse.Namespace):
    env = create_env(args)
    trainer = PPOTrainer(env=env, config=ppo_config)
    trainer.train()



def main():
    parser = build_argparser()
    args = parser.parse_args()

    # quick sanity checks
    if args.forecast < 0:
        raise ValueError("--forecast must be >= 0")

    if args.algo == "ac":
        actor_critic_train(args)
    elif args.algo == "ppo":
        ppo_training(args)



if __name__ == "__main__":
    main()
