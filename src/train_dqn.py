"""
Script d'entraînement du DQN.

Usage:
    python src/train_dqn.py [--episodes 2000] [--eval 100]

Entraîne l'agent DQN, sauvegarde le modèle, et génère les courbes.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
try:
    fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
except Exception:
    pass
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

import torch
from src.env.shuttle_env import ShuttleEnv
from src.agents.dqn import DQNAgent


def plot_dqn_curves(rewards, losses, epsilon_history, save_path):
    """Génère les courbes d'apprentissage DQN (3 sous-graphiques)."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), constrained_layout=True)

    episodes = np.arange(1, len(rewards) + 1)

    # 1. Reward
    ax = axes[0]
    window = min(50, len(rewards) // 5) if len(rewards) > 5 else 1
    if window > 1:
        moving_avg = np.convolve(rewards, np.ones(window) / window, mode='valid')
        ax.plot(episodes, rewards, alpha=0.3, color='#37DCF2', label='Reward par episode')
        ax.plot(episodes[window-1:], moving_avg, color='#1B6B7A', linewidth=2,
                label=f'Moyenne mobile ({window} episodes)')
    else:
        ax.plot(episodes, rewards, color='#1B6B7A', label='Reward par episode')
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward cumulé")
    ax.set_title("Courbe d'apprentissage — DQN", fontsize=13, pad=12)
    ax.legend(loc='lower right')
    ax.grid(True, linestyle='--', alpha=0.4)

    # 2. Loss
    ax = axes[1]
    ax.plot(episodes, losses, alpha=0.5, color='#C0392B')
    if window > 1:
        moving_loss = np.convolve(losses, np.ones(window) / window, mode='valid')
        ax.plot(episodes[window-1:], moving_loss, color='#8B0000', linewidth=2,
                label=f'Moyenne mobile ({window})')
    ax.set_xlabel("Episode")
    ax.set_ylabel("Loss (MSE)")
    ax.set_title("Évolution de la loss DQN", fontsize=13, pad=12)
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.4)

    # 3. Epsilon
    ax = axes[2]
    ax.plot(episodes, epsilon_history, color='#2ECC71', linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.set_title("Décroissance d'epsilon", fontsize=13, pad=12)
    ax.grid(True, linestyle='--', alpha=0.4)

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Courbes sauvegardées : {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Entraînement DQN")
    parser.add_argument("--episodes", type=int, default=2000,
                        help="Nombre d'episodes d'entraînement (défaut: 2000)")
    parser.add_argument("--eval", type=int, default=100,
                        help="Nombre d'episodes d'évaluation (défaut: 100)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Graine aléatoire (défaut: 42)")
    parser.add_argument("--data", type=str, default=None,
                        help="Chemin vers shuttle_demand.csv (optionnel)")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device : 'cpu' ou 'cuda'")
    args = parser.parse_args()

    print("=" * 60)
    print("  Entraînement DQN — Mini-Projet M122")
    print("  Groupe DS-G04 | MD3SI | USMS Beni Mellal")
    print("=" * 60)

    # Device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("⚠️  CUDA non disponible, fallback vers CPU")
        args.device = "cpu"
    print(f"Device : {args.device}")

    # 1. Environnement
    print("\n[1/4] Initialisation de l'environnement ShuttleEnv-v0...")
    env = ShuttleEnv(demand_data_path=args.data, seed=args.seed)

    # 2. Agent
    print("\n[2/4] Initialisation de l'agent DQN...")
    agent = DQNAgent(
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
        device=args.device,
        seed=args.seed,
    )
    n_params = sum(p.numel() for p in agent.q_net.parameters())
    print(f"  Q-network : {n_params} paramètres")

    # 3. Entraînement
    print(f"\n[3/4] Entraînement sur {args.episodes} episodes...")
    history = agent.train(env, n_episodes=args.episodes, verbose=True)

    # 4. Évaluation
    print(f"\n[4/4] Évaluation sur {args.eval} episodes (greedy policy)...")
    mean_r, std_r, eval_rewards = agent.evaluate(env, n_episodes=args.eval)
    print(f"  Reward moyen = {mean_r:.1f} ± {std_r:.1f}")

    # Sauvegarder
    model_path = ROOT / "models" / "dqn_agent.pth"
    agent.save(model_path)

    eval_path = ROOT / "models" / "dqn_eval_rewards.npy"
    np.save(eval_path, np.array(eval_rewards))

    plots_dir = ROOT / "reports" / "figures"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_dqn_curves(history, agent.losses, agent.epsilon_history,
                    plots_dir / "dqn_learning_curves.png")

    # Résumé
    print("\n" + "=" * 60)
    print("  Entraînement DQN terminé !")
    print("=" * 60)
    print(f"  Modèle          : {model_path}")
    print(f"  Rewards eval    : {eval_path}")
    print(f"  Courbes         : {plots_dir / 'dqn_learning_curves.png'}")
    print(f"  Reward final    : {mean_r:.1f} ± {std_r:.1f}")
    print(f"  Meilleur reward : {max(history):.1f}")
    print(f"  Reward moy 50 derniers : {np.mean(history[-50:]):.1f}")
    print(f"  Loss finale (moy 50)   : {np.mean(agent.losses[-50:]):.4f}")


if __name__ == "__main__":
    main()
