"""
Agent Q-learning tabulaire — baseline du mini-projet.

Implémente l'algorithme Q-learning tel que décrit au chapitre 5 du cours :
    Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]

Hyperparamètres (cahier des charges, tableau 9) :
- alpha = 0.1   (learning rate)
- gamma = 0.95  (facteur d'actualisation)
- epsilon : 0.3 -> 0.05 (exploration décroissante linéaire sur 4000 episodes)
- nombre d'episodes : 5000
"""

import numpy as np
import pickle
from pathlib import Path
from tqdm import tqdm


class QLearningAgent:
    """Agent Q-learning tabulaire avec politique epsilon-greedy."""

    def __init__(
        self,
        n_creneaux=22,
        n_arrets=8,
        n_demand_bins=9,
        n_meteo=2,
        n_actions=3,
        alpha=0.1,
        gamma=0.95,
        epsilon_start=0.3,
        epsilon_end=0.05,
        epsilon_decay_episodes=4000,
    ):
        """
        Args:
            n_creneaux : nombre de créneaux horaires (22)
            n_arrets   : nombre d'arrêts (8)
            n_demand_bins : paliers de demande (9 : 0, 5, ..., 40)
            n_meteo    : 2 (sec / pluie)
            n_actions  : 3 (départ, attente, redistribution)
            alpha      : taux d'apprentissage
            gamma      : facteur d'actualisation
            epsilon_*  : paramètres de la décroissance d'epsilon
        """
        # Dimensions de la Q-table
        self.n_creneaux = n_creneaux
        self.n_arrets = n_arrets
        self.n_demand_bins = n_demand_bins
        self.n_meteo = n_meteo
        self.n_actions = n_actions

        # Hyperparamètres
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_episodes = epsilon_decay_episodes

        # Q-table : shape (22, 8, 9, 2, 3) = 9 504 cellules
        self.q_table = np.zeros(
            (n_creneaux, n_arrets, n_demand_bins, n_meteo, n_actions),
            dtype=np.float32,
        )

        # Statistiques d'entraînement
        self.training_rewards = []
        self.epsilon_history = []

    def _decode_state(self, obs):
        """Convertit l'observation Gymnasium en indices pour la Q-table."""
        creneau, arret, demande, meteo = obs
        return int(creneau), int(arret), int(demande), int(meteo)

    def select_action(self, obs, greedy=False):
        """
        Sélectionne une action avec la politique epsilon-greedy.

        Args:
            obs    : observation Gymnasium (4 entiers)
            greedy : si True, ignore epsilon (pure exploitation)
        """
        c, a, d, m = self._decode_state(obs)
        if not greedy and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.q_table[c, a, d, m]))

    def update(self, obs, action, reward, next_obs, done):
        """Mise à jour Q-learning (équation de Bellman)."""
        c, a, d, m = self._decode_state(obs)
        nc, na, nd, nm = self._decode_state(next_obs)

        # TD target
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[nc, na, nd, nm])

        # TD error
        td_error = target - self.q_table[c, a, d, m, action]

        # Update
        self.q_table[c, a, d, m, action] += self.alpha * td_error
        return td_error

    def decay_epsilon(self, episode):
        """Décroissance linéaire d'epsilon sur epsilon_decay_episodes."""
        if episode >= self.epsilon_decay_episodes:
            self.epsilon = self.epsilon_end
        else:
            frac = episode / self.epsilon_decay_episodes
            self.epsilon = self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def train(self, env, n_episodes=5000, verbose=True):
        """
        Entraîne l'agent sur n_episodes épisodes.

        Args:
            env         : environnement Gymnasium
            n_episodes  : nombre d'épisodes d'entraînement
            verbose     : afficher la barre de progression
        Returns:
            history : liste des récompenses par épisode
        """
        history = []
        iterator = tqdm(range(n_episodes), desc="Q-learning training") if verbose else range(n_episodes)

        for ep in iterator:
            obs, info = env.reset(seed=ep)
            self.decay_epsilon(ep)
            total_reward = 0
            done = False

            while not done:
                action = self.select_action(obs)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                self.update(obs, action, reward, next_obs, done)
                obs = next_obs
                total_reward += reward

            history.append(total_reward)
            self.epsilon_history.append(self.epsilon)

            if verbose and (ep + 1) % 500 == 0:
                avg_reward = np.mean(history[-100:])
                print(f"  Episode {ep+1}/{n_episodes} | "
                      f"Reward moy (100 derniers) = {avg_reward:.1f} | "
                      f"epsilon = {self.epsilon:.3f}")

        self.training_rewards = history
        return history

    def evaluate(self, env, n_episodes=100):
        """
        Évalue l'agent sans exploration (greedy policy).

        Returns:
            mean_reward, std_reward, all_rewards
        """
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
        """Sauvegarde la Q-table et les hyperparamètres."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "q_table": self.q_table,
                "hyperparams": {
                    "alpha": self.alpha,
                    "gamma": self.gamma,
                    "epsilon": self.epsilon,
                },
                "training_rewards": self.training_rewards,
                "epsilon_history": self.epsilon_history,
            }, f)
        print(f"Modèle sauvegardé : {path}")

    def load(self, path):
        """Charge une Q-table sauvegardée."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table = data["q_table"]
        self.alpha = data["hyperparams"]["alpha"]
        self.gamma = data["hyperparams"]["gamma"]
        self.epsilon = data["hyperparams"]["epsilon"]
        self.training_rewards = data["training_rewards"]
        self.epsilon_history = data["epsilon_history"]
        print(f"Modèle chargé : {path}")


# Test rapide
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from env.shuttle_env import ShuttleEnv

    print("=== Test QLearningAgent ===")
    env = ShuttleEnv(seed=42)
    agent = QLearningAgent()

    # Entraînement court (100 episodes pour le test)
    print("Entraînement (100 episodes)...")
    agent.train(env, n_episodes=100, verbose=True)

    # Évaluation
    mean_r, std_r, _ = agent.evaluate(env, n_episodes=20)
    print(f"\nÉvaluation sur 20 episodes :")
    print(f"  Reward moyen = {mean_r:.1f} ± {std_r:.1f}")

    # Test d'une action greedy
    obs, _ = env.reset(seed=42)
    action = agent.select_action(obs, greedy=True)
    print(f"\nAction greedy pour obs {obs} : {action} "
          f"(0=Départ, 1=Attente, 2=Redistribution)")
