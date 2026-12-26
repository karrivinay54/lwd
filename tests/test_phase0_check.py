"""Smoke tests for Phase 0 software check."""

from pathlib import Path
import gymnasium as gym
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


def test_config_exists_and_valid():
    cfg_path = Path("configs/phase0_reacher.yaml")
    assert cfg_path.exists(), "Missing configs/phase0_reacher.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["env_id"] == "Reacher-v5"
    assert cfg["total_timesteps"] == 100000
    assert cfg["n_envs"] in (2, 3, 4)


def test_reacher_env_and_ppo_save_resume(tmp_path: Path):
    env = DummyVecEnv([lambda: gym.make("Reacher-v5")])
    obs = env.reset()
    assert obs.shape == (1, 10), f"Unexpected Reacher-v5 obs shape: {obs.shape}"

    model = PPO("MlpPolicy", env, n_steps=64, batch_size=32, n_epochs=2, seed=0, device="cpu")
    model.learn(total_timesteps=64, reset_num_timesteps=True)
    steps_before = model.num_timesteps
    assert steps_before == 64

    ckpt = tmp_path / "test_ckpt"
    model.save(str(ckpt))

    reloaded = PPO.load(str(ckpt), env=env, device="cpu")
    assert reloaded.num_timesteps == 64
    reloaded.learn(total_timesteps=64, reset_num_timesteps=False)
    assert reloaded.num_timesteps == 128

    env.close()
