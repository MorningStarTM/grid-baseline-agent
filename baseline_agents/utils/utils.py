from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping
import numpy as np
import os
from baseline_agents.utils.logger import logger

def save_episode_rewards(rewards, save_dir, filename="episode_rewards.npy"):
    """
    Saves the episode rewards as a .npy file.

    Args:
        rewards (list or np.ndarray): List of episode rewards to save.
        save_dir (str): Directory path where the file will be saved.
        filename (str): Name of the file to save the rewards in. Default is 'episode_rewards.npy'.
    """
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, filename)
    np.save(save_path, np.array(rewards))
    logger.info(f"Episode rewards saved to {save_path}")


def load_episode_rewards(file_path):
    """
    Loads the episode rewards from a .npy file.

    Args:
        file_path (str): Full path to the .npy file containing saved episode rewards.

    Returns:
        np.ndarray: Loaded array of episode rewards.
    """
    if not os.path.exists(file_path):
        logger.error(f"File not found: {file_path}")
        return None
    
    rewards = np.load(file_path)
    logger.info(f"Loaded episode rewards from {file_path}")
    return rewards





def make_run_dirs(
            *,
            base_dir: str | Path = "result",
            agent_name: str,
            subfolders: Iterable[str] = ("models", "rewards", "logs"),
            env_name: str | None = None,
            extra: Mapping[str, str] | None = None,  # optional extra named dirs
        ) -> dict[str, Path]:
    """
    Creates a directory structure like:

      {base_dir}/
        {agent_name}/
          {env_name}/           (optional)
            models/
            rewards/
            logs/
            ... any extras

    Returns a dict with keys = folder names and values = Path objects.
    """
    base = Path(base_dir).expanduser().resolve()

    # agent root
    root = base / agent_name
    if env_name:
        root = root / env_name

    root.mkdir(parents=True, exist_ok=True)

    out: dict[str, Path] = {"root": root}

    for name in subfolders:
        p = root / name
        p.mkdir(parents=True, exist_ok=True)
        out[name] = p

    if extra:
        for key, rel in extra.items():
            p = root / rel
            p.mkdir(parents=True, exist_ok=True)
            out[key] = p

    return out
