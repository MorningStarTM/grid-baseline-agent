import os
import torch
from baseline_agents.agents.sacd import SACDAgent
import os
import numpy as np
from datetime import datetime
from baseline_agents.utils.logger import logger


class SACDTrainer:
    """
    Trainer for Discrete SAC (SACD) with Grid2Op.

    Responsibilities:
    - run environment interaction loop
    - call SACDAgent.get_next_action(...)
    - call SACDAgent.train_on_transition(...)
    - track episode rewards / lengths
    - NO evaluation
    """

    def __init__(self, env, agent, config):
        """
        env    : Grid2Op environment
        agent  : SACDAgent (already constructed)
        config : dict
        """
        self.env = env
        self.agent = SACDAgent(config=config)
        self.config = config

        self.max_episodes = config.get("max_episodes", 1000)
        self.max_steps_per_episode = config.get("max_steps_per_episode", None)

        self.print_freq = config.get("print_freq_episodes", 10)
        self.save_dir = config.get("save_dir", None)

        if self.save_dir:
            os.makedirs(self.save_dir, exist_ok=True)

        # logs
        self.episode_rewards = []
        self.episode_lengths = []

    def train(self):
        start_time = datetime.now().replace(microsecond=0)
        logger.info("=" * 90)
        logger.info(f"SACD training started at : {start_time}")
        logger.info("=" * 90)

        running_reward = 0.0
        running_eps = 0

        for ep in range(1, self.max_episodes + 1):

            obs = self.env.reset()
            done = False

            ep_reward = 0.0
            ep_len = 0

            while not done:
                # SACD: stochastic policy during training
                action = self.agent.get_next_action(
                    obs,
                    evaluation_episode=False
                )

                next_obs, reward, done, info = self.env.step(action)

                # train SACD
                self.agent.train_on_transition(
                    obs,
                    action,
                    next_obs,
                    reward,
                    done
                )

                obs = next_obs
                ep_reward += float(reward)
                ep_len += 1

                if self.max_steps_per_episode is not None:
                    if ep_len >= self.max_steps_per_episode:
                        break

            self.episode_rewards.append(ep_reward)
            self.episode_lengths.append(ep_len)

            running_reward += ep_reward
            running_eps += 1

            # ---- printing ----
            if self.print_freq and ep % self.print_freq == 0:
                avg = running_reward / max(1, running_eps)
                logger.info(
                    f"Episode {ep}/{self.max_episodes} | "
                    f"AvgReward({self.print_freq} eps): {avg:.4f}"
                )
                running_reward = 0.0
                running_eps = 0

        end_time = datetime.now().replace(microsecond=0)
        logger.info("=" * 90)
        logger.info(f"Training finished at : {end_time}")
        logger.info(f"Total training time : {end_time - start_time}")
        logger.info("=" * 90)

        self._save_logs()

        # return {
        #     "episode_rewards": np.array(self.episode_rewards, dtype=np.float32),
        #     "episode_lengths": np.array(self.episode_lengths, dtype=np.int32),
        # }

    def _save_logs(self):
        if not self.save_dir:
            return

        np.save(
            os.path.join(self.save_dir, "sacd_episode_rewards.npy"),
            np.array(self.episode_rewards, dtype=np.float32),
        )
        np.save(
            os.path.join(self.save_dir, "sacd_episode_lengths.npy"),
            np.array(self.episode_lengths, dtype=np.int32),
        )

        logger.info(f"[SAVED] logs to {self.save_dir}")
