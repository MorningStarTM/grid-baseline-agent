actor_critic_config = {
    "state_dim":493, #env.observation_space.shape.sum(),
    "action_dim":178,
    "gamma": 0.99,
    "lr": 0.0003,
    "betas": (0.9, 0.999),
    "update_freq": 512,
    "save_path":"\models",
    'episodes': 10000,
    'max_ep_len':10000,
    'beta':1e-4,
    'alpha':1e-4,
    'batch_size':256,
    "episode_path":"result\episode_length",
}


ppo_config = {
        "state_dim":493, #env.observation_space.shape.sum(),
        "action_dim":178,
        'env_name':"l2rpn_case14_sandbox",
        'gamma': 0.99,
        'eps_clip': 0.2,
        'K_epochs': 4,
        'lr_actor': 1e-4,
        'lr_critic': 1e-3,
        'max_training_timesteps': int(3e6),  # Adjust as needed
        'max_ep_len': 1000,                  # Max timesteps per episode
        'update_timestep': 1000 * 4,            # How often to update PPO
        'log_freq': 1000 * 2,                   # How often to log
        'print_freq': 2000 * 5,                 # How often to print stats
        'save_model_freq': int(1e5)           # How often to save model
    }