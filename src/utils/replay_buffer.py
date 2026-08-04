"""
Replay Buffer pour DQN.

Stocke les transitions (s, a, r, s', done) et permet d'échantillonner
des batches aléatoires pour casser la corrélation temporelle entre
samples consécutifs (Problème 1 du chapitre 7 du cours).
"""

import numpy as np
from collections import deque
import random


class ReplayBuffer:
    """Buffer circulaire de transitions pour l'Experience Replay."""

    def __init__(self, capacity=100_000, seed=42):
        """
        Args:
            capacity : taille maximale du buffer (100 000 par défaut)
            seed     : graine pour la reproductibilité
        """
        self.buffer = deque(maxlen=capacity)
        random.seed(seed)

    def push(self, state, action, reward, next_state, done):
        """Ajoute une transition au buffer."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """
        Échantillonne un batch aléatoire de transitions.

        Returns:
            states, actions, rewards, next_states, dones (tous en np.array)
        """
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)
