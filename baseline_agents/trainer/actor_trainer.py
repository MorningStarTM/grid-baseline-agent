import os
import torch
import numpy as np
import torch.optim as optim
from baseline_agents.agents.actor_critic import ActorCriticUP
from baseline_agents.utils.action_converter import ActionConverter
from baseline_agents.utils.logger import logger
from grid2op import Environment
from baseline_agents.utils.utils import save_episode_rewards


class Trainer:
    
    def __init__(self, agent:ActorCriticUP, env:Environment, converter:ActionConverter, config):
        self.agent = agent
        self.env = env
        self.config = config
        self.converter = converter
        self.optimizer = optim.Adam(self.agent.parameters(), lr=self.config['lr'], betas=self.config['betas'])
        self.best_survival_step = 0
        self.update_freq = self.config["update_freq"]#.get("update_freq", 512)
        self.step_counter = 0
        self.episode_rewards = []
        self.episode_steps = []  

    def train(self):
        running_reward = 0
        actions = []
        for i_episode in range(0, self.config['episodes']):
            logger.info(f"Episode : {i_episode}")
            obs = self.env.reset()
            done = False
            episode_total_reward = 0

            for t in range(self.config['max_ep_len']):
                action = self.agent(obs.to_vect())
                actions.append(action)
                obs_, reward, done, _ = self.env.step(self.converter.act(action))
                self.agent.rewards.append(reward)
                episode_total_reward += reward
                obs = obs_

                if done:
                    break

            logger.info(f"Episode {i_episode} reward: {episode_total_reward}")  
            self.episode_rewards.append(episode_total_reward)  
            # Updating the policy :
            self.optimizer.zero_grad()
            loss = self.agent.calculateLoss(self.config['gamma'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agent.parameters(), max_norm=0.5)
            self.optimizer.step()        
            self.agent.clearMemory()

            # saving the model if episodes > 999 OR avg reward > 200 
            if i_episode != 0 and i_episode % 1000 == 0:
                self.agent.save_checkpoint(optimizer=self.optimizer, filename=self.config['agent_name'])    
           
            
            if i_episode % 20 == 0:
                running_reward = running_reward/20
                logger.info('Episode {}\tlength: {}\treward: {}'.format(i_episode, t, episode_total_reward))
                running_reward = 0
            
            survival_steps = t + 1          # because t is 0-indexed
            self.episode_steps.append(survival_steps)

        save_episode_rewards(self.episode_rewards, save_dir="result\\episode_reward", filename="actor_critic_reward.npy")
        logger.info(f"reward saved at result\\episode_reward")
        os.makedirs("result\\episode_reward", exist_ok=True)
        np.save("result\\episode_reward\\actor_critic_steps.npy", np.array(self.episode_steps, dtype=int))
