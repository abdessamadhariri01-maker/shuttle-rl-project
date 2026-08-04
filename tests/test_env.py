"""
Tests unitaires pour l'environnement ShuttleEnv-v0.
"""

import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
from src.env.shuttle_env import ShuttleEnv


def test_env_initialization():
    """Vérifie que l'environnement s'initialise correctement."""
    env = ShuttleEnv(seed=42)
    assert env.observation_space is not None
    assert env.action_space is not None
    assert len(env.STOPS) == 8
    assert len(env.TIME_SLOTS) == 22


def test_reset_returns_valid_obs():
    """Vérifie que reset() retourne une observation valide."""
    env = ShuttleEnv(seed=42)
    obs, info = env.reset(seed=42)
    assert obs.shape == (4,)
    assert 0 <= obs[0] < 22  # créneau
    assert 0 <= obs[1] < 8   # arrêt
    assert 0 <= obs[2] < 9   # demande
    assert obs[3] in [0, 1]  # météo


def test_step_returns_valid_tuple():
    """Vérifie le format de retour de step()."""
    env = ShuttleEnv(seed=42)
    env.reset(seed=42)
    result = env.step(0)
    assert len(result) == 5  # (obs, reward, terminated, truncated, info)
    obs, reward, terminated, truncated, info = result
    assert isinstance(reward, (int, float))
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)


def test_all_actions_valid():
    """Vérifie que toutes les actions (0, 1, 2) sont valides."""
    env = ShuttleEnv(seed=42)
    for action in [0, 1, 2]:
        env.reset(seed=42)
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (4,)


def test_episode_terminates():
    """Vérifie qu'un épisode se termine."""
    env = ShuttleEnv(seed=42)
    obs, _ = env.reset(seed=42)
    done = False
    steps = 0
    while not done and steps < 200:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1
    assert done, "L'épisode ne se termine pas"


def test_reproducibility():
    """Vérifie que deux runs avec la même seed donnent les mêmes résultats."""
    env1 = ShuttleEnv(seed=42)
    env2 = ShuttleEnv(seed=42)
    obs1, _ = env1.reset(seed=42)
    obs2, _ = env2.reset(seed=42)
    np.testing.assert_array_equal(obs1, obs2)


if __name__ == "__main__":
    print("=== Tests ShuttleEnv-v0 ===")
    test_env_initialization()
    print("✅ test_env_initialization")
    test_reset_returns_valid_obs()
    print("✅ test_reset_returns_valid_obs")
    test_step_returns_valid_tuple()
    print("✅ test_step_returns_valid_tuple")
    test_all_actions_valid()
    print("✅ test_all_actions_valid")
    test_episode_terminates()
    print("✅ test_episode_terminates")
    test_reproducibility()
    print("✅ test_reproducibility")
    print("\n🎉 Tous les tests sont passés !")
