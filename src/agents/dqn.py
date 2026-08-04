"""
Agent DQN (Deep Q-Network) — contribution principale du mini-projet.

Implémente l'algorithme DQN tel que décrit au chapitre 7 du cours :
- Réseau de neurones principal Q_theta (3 couches Dense + ReLU)
- Réseau cible Q_theta- (frozen copy)
- Experience Replay (buffer de 100 000 transitions)
- Target Network (copie tous les C = 1000 pas)

Architecture du Q-network (cahier des charges, tableau 10) :
    Input (4) -> Dense(128, ReLU) -> Dense(128, ReLU) -> Dense(64, ReLU) -> Output(3, Linear)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from collections import deque
import random

try:
    from src.utils.replay_buffer import ReplayBuffer
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from src.utils.replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    """Réseau de neurones approximant Q(s, a; theta)."""

    def __init__(self, state_dim=4, n_actions=3, hidden_dims=(128, 128, 64)):
        """
        Args:
            state_dim    : dimension de l'entrée (4 features)
            n_actions    : nombre d'actions (3)
            hidden_dims  : dimensions des couches cachées
        """
        super().__init__()

        layers = []
        prev_dim = state_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            prev_dim = h
        layers.append(nn.Linear(prev_dim, n_actions))

        self.net = nn.Sequential(*layers)

        # Init des poids (Xavier pour stabilité)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    """Agent DQN avec Experience Replay + Target Network."""

    def __init__(
        self,
        state_dim=4,
        n_actions=3,
        learning_rate=1e-4,
        gamma=0.95,
        epsilon_start=0.3,
        epsilon_end=0.05,
        epsilon_decay_steps=50_000,
        buffer_size=100_000,
        batch_size=32,
        target_update_freq=1000,
        device="cpu",
        seed=42,
    ):
        """
        Args:
            state_dim           : dimension de l'état (4)
            n_actions           : nombre d'actions (3)
            learning_rate       : taux d'apprentissage Adam
            gamma               : facteur d'actualisation
            epsilon_*           : exploration epsilon-greedy
            buffer_size         : taille du replay buffer
            batch_size          : taille du batch d'entraînement
            target_update_freq  : fréquence de copie vers le target network
            device              : 'cpu' ou 'cuda'
        """
        # Reproductibilité
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.state_dim = state_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.device = torch.device(device)

        # Epsilon-greedy
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.steps_done = 0

        # Réseaux
        self.q_net = QNetwork(state_dim, n_actions).to(self.device)
        self.target_net = QNetwork(state_dim, n_actions).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()  # pas de gradient sur le target

        # Optimizer
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()

        # Replay buffer
        self.buffer = ReplayBuffer(capacity=buffer_size, seed=seed)
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        # Stats
        self.training_rewards = []
        self.losses = []
        self.epsilon_history = []

    def _encode_state(self, obs):
        """Encode l'observation en vecteur float normalisé pour le réseau."""
        # Normalisation simple : chaque dimension divisée par sa valeur max
        creneau, arret, demande, meteo = obs
        return np.array([
            creneau / 21.0,    # 22 créneaux
            arret / 7.0,       # 8 arrêts
            demande / 8.0,     # 9 paliers
            meteo,             # binaire
        ], dtype=np.float32)

    def select_action(self, obs, greedy=False):
        """Sélectionne une action avec epsilon-greedy."""
        if not greedy and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)

        with torch.no_grad():
            state = torch.FloatTensor(self._encode_state(obs)).unsqueeze(0).to(self.device)
            q_values = self.q_net(state)
            return int(q_values.argmax().item())

    def decay_epsilon(self):
        """Décroissance linéaire d'epsilon sur epsilon_decay_steps."""
        frac = min(1.0, self.steps_done / self.epsilon_decay_steps)
        self.epsilon = self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def update(self, obs, action, reward, next_obs, done):
        """Une étape de mise à jour DQN."""
        # 1. Stocker la transition dans le replay buffer
        self.buffer.push(
            self._encode_state(obs),
            action,
            reward,
            self._encode_state(next_obs),
            float(done),
        )

        # 2. Attendre que le buffer soit suffisamment rempli
        if len(self.buffer) < self.batch_size:
            return 0.0

        # 3. Échantillonner un batch aléatoire
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # 4. Q(s, a) prédit par le réseau principal
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # 5. TD target : r + gamma * max_a' Q_target(s', a')
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(dim=1)[0]
            target = rewards + self.gamma * max_next_q * (1.0 - dones)

        # 6. Loss + backprop
        loss = self.loss_fn(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping pour stabilité
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # 7. Copie vers le target network tous les C pas
        self.steps_done += 1
        self.decay_epsilon()
        if self.steps_done % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return float(loss.item())

    def train(self, env, n_episodes=2000, verbose=True):
        """Boucle d'entraînement DQN."""
        from tqdm import tqdm

        history = []
        iterator = tqdm(range(n_episodes), desc="DQN training") if verbose else range(n_episodes)

        for ep in iterator:
            obs, _ = env.reset(seed=ep)
            total_reward = 0
            total_loss = 0
            steps = 0
            done = False

            while not done:
                action = self.select_action(obs)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                loss = self.update(obs, action, reward, next_obs, done)
                obs = next_obs
                total_reward += reward
                total_loss += loss
                steps += 1

            history.append(total_reward)
            self.losses.append(total_loss / max(steps, 1))
            self.epsilon_history.append(self.epsilon)

            if verbose and (ep + 1) % 50 == 0:
                avg_r = np.mean(history[-50:])
                avg_l = np.mean(self.losses[-50:])
                print(f"  Episode {ep+1}/{n_episodes} | "
                      f"Reward moy (50) = {avg_r:.1f} | "
                      f"Loss moy = {avg_l:.4f} | "
                      f"eps = {self.epsilon:.3f} | "
                      f"buffer = {len(self.buffer)}")

        self.training_rewards = history
        return history

    def evaluate(self, env, n_episodes=100):
        """Évaluation greedy."""
        rewards = []
        for ep in range(n_episodes):
            obs, _ = env.reset(seed=1000 + ep)
            total_reward = 0
            done = False
            while not done:
                action = self.select_action(obs, greedy=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                done = terminated or truncated
            rewards.append(total_reward)
        return np.mean(rewards), np.std(rewards), rewards

    def save(self, path):
        """Sauvegarde les poids du réseau."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "q_net_state_dict": self.q_net.state_dict(),
            "target_net_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "steps_done": self.steps_done,
            "training_rewards": self.training_rewards,
            "losses": self.losses,
            "epsilon_history": self.epsilon_history,
        }, path)
        print(f"Modèle DQN sauvegardé : {path}")

    def load(self, path, device="cpu"):
        """Charge les poids du réseau."""
        checkpoint = torch.load(path, map_location=device)
        self.q_net.load_state_dict(checkpoint["q_net_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_net_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epsilon = checkpoint["epsilon"]
        self.steps_done = checkpoint["steps_done"]
        self.training_rewards = checkpoint["training_rewards"]
        self.losses = checkpoint["losses"]
        self.epsilon_history = checkpoint["epsilon_history"]
        print(f"Modèle DQN chargé : {path}")


# Test rapide
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from src.env.shuttle_env import ShuttleEnv

    print("=== Test DQNAgent ===")
    env = ShuttleEnv(seed=42)
    agent = DQNAgent(state_dim=4, n_actions=3, device="cpu", seed=42)

    # Compter les paramètres
    n_params = sum(p.numel() for p in agent.q_net.parameters())
    print(f"Q-network paramètres : {n_params}")

    # Entraînement court (20 episodes pour le test)
    print("\nEntraînement (20 episodes)...")
    agent.train(env, n_episodes=20, verbose=True)

    # Évaluation
    mean_r, std_r, _ = agent.evaluate(env, n_episodes=10)
    print(f"\nÉvaluation sur 10 episodes :")
    print(f"  Reward moyen = {mean_r:.1f} ± {std_r:.1f}")
