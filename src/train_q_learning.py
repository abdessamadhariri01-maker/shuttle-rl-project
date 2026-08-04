"""
Script d'entraînement du Q-learning tabulaire.

Usage:
    python src/train_q_learning.py [--episodes 5000] [--eval 100]

Entraîne l'agent, sauvegarde le modèle, et génère les courbes d'apprentissage.
"""

import argparse
import sys
from pathlib import Path

# Permet d'exécuter le script depuis la racine du projet
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")  # pas d'interface graphique
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
try:
    fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
except Exception:
    pass
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

from src.env.shuttle_env import ShuttleEnv
from src.agents.q_learning import QLearningAgent


def plot_learning_curve(rewards, epsilon_history, save_path):
    """Génère et sauvegarde la courbe d'apprentissage."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)

    # Courbe de reward (avec moyenne mobile sur 100 episodes)
    episodes = np.arange(1, len(rewards) + 1)
    window = min(100, len(rewards) // 5)
    if window > 0:
        moving_avg = np.convolve(rewards, np.ones(window) / window, mode='valid')
        ax1.plot(episodes, rewards, alpha=0.3, color='#37DCF2', label='Reward par episode')
        ax1.plot(episodes[window-1:], moving_avg, color='#1B6B7A', linewidth=2,
                 label=f'Moyenne mobile ({window} episodes)')
    else:
        ax1.plot(episodes, rewards, color='#1B6B7A', label='Reward par episode')

    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Reward cumulé")
    ax1.set_title("Courbe d'apprentissage — Q-learning tabulaire", fontsize=13, pad=12)
    ax1.legend(loc='lower right')
    ax1.grid(True, linestyle='--', alpha=0.4)

    # Courbe de décroissance d'epsilon
    ax2.plot(episodes, epsilon_history, color='#C0392B', linewidth=2)
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Epsilon")
    ax2.set_title("Décroissance d'epsilon (exploration -> exploitation)", fontsize=13, pad=12)
    ax2.grid(True, linestyle='--', alpha=0.4)

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Courbe sauvegardée : {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Entraînement Q-learning")
    parser.add_argument("--episodes", type=int, default=5000,
                        help="Nombre d'episodes d'entraînement (défaut: 5000)")
    parser.add_argument("--eval", type=int, default=100,
                        help="Nombre d'episodes d'évaluation (défaut: 100)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Graine aléatoire (défaut: 42)")
    parser.add_argument("--data", type=str, default=None,
                        help="Chemin vers shuttle_demand.csv (optionnel)")
    args = parser.parse_args()

    print("=" * 60)
    print("  Entraînement Q-learning — Mini-Projet M122")
    print("  Groupe DS-G04 | MD3SI | USMS Beni Mellal")
    print("=" * 60)

    # 1. Créer l'environnement
    print("\n[1/4] Initialisation de l'environnement ShuttleEnv-v0...")
    env = ShuttleEnv(demand_data_path=args.data, seed=args.seed)
    print(f"  Observation space: {env.observation_space}")
    print(f"  Action space: {env.action_space}")

    # 2. Créer l'agent
    print("\n[2/4] Initialisation de l'agent Q-learning...")
    agent = QLearningAgent(
        alpha=0.1,
        gamma=0.95,
        epsilon_start=0.3,
        epsilon_end=0.05,
        epsilon_decay_episodes=min(4000, args.episodes),
    )
    n_cells = agent.q_table.size
    print(f"  Q-table : {agent.q_table.shape} = {n_cells} cellules")

    # 3. Entraîner
    print(f"\n[3/4] Entraînement sur {args.episodes} episodes...")
    history = agent.train(env, n_episodes=args.episodes, verbose=True)

    # 4. Évaluer
    print(f"\n[4/4] Évaluation sur {args.eval} episodes (greedy policy)...")
    mean_r, std_r, eval_rewards = agent.evaluate(env, n_episodes=args.eval)
    print(f"  Reward moyen = {mean_r:.1f} ± {std_r:.1f}")

    # Sauvegarder le modèle
    model_path = ROOT / "models" / "q_learning_baseline.pkl"
    agent.save(model_path)

    # Sauvegarder les résultats d'évaluation
    eval_path = ROOT / "models" / "q_learning_eval_rewards.npy"
    np.save(eval_path, np.array(eval_rewards))

    # Générer la courbe d'apprentissage
    plots_dir = ROOT / "reports" / "figures"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_learning_curve(history, agent.epsilon_history,
                        plots_dir / "q_learning_learning_curve.png")

    # Résumé
    print("\n" + "=" * 60)
    print("  Entraînement terminé !")
    print("=" * 60)
    print(f"  Modèle          : {model_path}")
    print(f"  Rewards eval    : {eval_path}")
    print(f"  Courbe          : {plots_dir / 'q_learning_learning_curve.png'}")
    print(f"  Reward final    : {mean_r:.1f} ± {std_r:.1f}")
    print(f"  Meilleur reward : {max(history):.1f}")
    print(f"  Reward moy 100 derniers : {np.mean(history[-100:]):.1f}")


if __name__ == "__main__":
    main()
