import os
import torch
import numpy as np
from datetime import datetime
from baseline_agents.utils.logger import logger
from baseline_agents.agents.ppo import PPO
from baseline_agents.utils.utils import make_run_dirs
from baseline_agents.utils.action_converter import ActionConverter





class PPOTrainer:
    def __init__(self, env, config):
        
        self.config = config
        self.env = env
        self.env_name = self.config['env_name']
        self.agent = PPO(state_dim=self.config['state_dim'], action_dim=self.config['action_dim'], config=config)
        self.converter = ActionConverter(self.env)
        self.best_score = 0.0
        self.score_history = []
        self.episode_rewards = []  # Stores total reward per episode
        self.step_rewards = []     # Stores every single reward at each timestep
        self.episode_length = []

        dirs = make_run_dirs(
                base_dir="result",
                agent_name="PPO",
                env_name=self.env_name,
                subfolders=("models", "rewards", "model_logs"),
            )
                    

        #### create new log file for each run
        self.log_dir = str(dirs["model_logs"])
        self.log_f_name = self.log_dir + "/PPO_" + self.env_name + "_log_" + ".csv"


        logger.info("logging at : " + self.log_f_name)

        self.reward_folder = dirs['rewards']
        self.directory = dirs['models']

        

    def train(self):
        start_time = datetime.now().replace(microsecond=0)
        logger.info("Started training at (GMT) : ", start_time)

        print("============================================================================================")

        # logging file
        log_f = open(self.log_f_name,"w+")
        log_f.write('episode,timestep,reward\n')

        # printing and logging variables
        print_running_reward = 0
        print_running_episodes = 0

        log_running_reward = 0
        log_running_episodes = 0

        time_step = 0
        i_episode = 0
        
        while time_step <= self.config['max_training_timesteps']:

            state = self.env.reset()
            current_ep_reward = 0

            for t in range(1, self.config['max_ep_len']+1):

                # select action with policy

                action, *_ = self.agent.select_action(state.to_vect())
                state, reward, done, _ = self.env.step(self.converter.act(action))
                self.step_rewards.append(reward)

                # saving reward and is_terminals
                self.agent.buffer.rewards.append(reward)
                self.agent.buffer.is_terminals.append(done)

                time_step +=1
                current_ep_reward += reward

                # update PPO agent
                if time_step % self.config['update_timestep'] == 0:
                    self.agent.update()


                # log in logging file
                if time_step % self.config['log_freq'] == 0:

                    # log average reward till last episode
                    log_avg_reward = log_running_reward / log_running_episodes
                    log_avg_reward = round(log_avg_reward, 4)

                    log_f.write('{},{},{}\n'.format(i_episode, time_step, log_avg_reward))
                    log_f.flush()

                    log_running_reward = 0
                    log_running_episodes = 0

                # printing average reward
                if time_step % self.config['print_freq'] == 0:

                    # print average reward till last episode
                    print_avg_reward = print_running_reward / print_running_episodes
                    print_avg_reward = round(print_avg_reward, 2)

                    logger.info("Episode : {} \t\t Timestep : {} \t\t Average Reward : {}".format(i_episode, time_step, print_avg_reward))

                    print_running_reward = 0
                    print_running_episodes = 0

                # save model weights
                if time_step % self.config['save_model_freq'] == 0:
                    logger.info(f"--------------------------------------------------------------------------------------------")
                    logger.info(f"saving model at :  {self.directory}")
                    self.agent.save(self.directory)
                    logger.info("model saved")
                    logger.info("Elapsed Time  : ", datetime.now().replace(microsecond=0) - start_time)
                    logger.info("--------------------------------------------------------------------------------------------")

                # break; if the episode is over
                if done:
                    self.episode_length.append(t)
                    break
            
            self.episode_rewards.append(current_ep_reward)  
            print_running_reward += current_ep_reward
            print_running_episodes += 1

            log_running_reward += current_ep_reward
            log_running_episodes += 1

            i_episode += 1

        log_f.close()
        self.env.close()

        # print total training time
        logger.info("============================================================================================")
        end_time = datetime.now().replace(microsecond=0)
        logger.info("Started training at (GMT) : ", start_time)
        logger.info("Finished training at (GMT) : ", end_time)
        logger.info("Total training time  : ", end_time - start_time)
        logger.info("============================================================================================")

        np.save(os.path.join(self.reward_folder, f"ppo_{self.env_name}_step_rewards.npy"), np.array(self.step_rewards))
        np.save(os.path.join(self.reward_folder, f"ppo_{self.env_name}_episode_rewards.npy"), np.array(self.episode_rewards))
        np.save(os.path.join(self.reward_folder, f'ppo_{self.env_name}_episode_length.npy'), np.array(self.episode_length, dtype=np.float32))
        logger.info(f"Saved step_rewards and episode_rewards to {self.log_dir}")
