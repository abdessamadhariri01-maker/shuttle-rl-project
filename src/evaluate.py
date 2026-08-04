"""
Script d'évaluation et de comparaison des politiques.

Compare :
- Baseline A : schedule fixe (toutes les 20 min)
- Baseline B : schedule heuristique (proportionnel à la demande moyenne)
- Baseline C : aléatoire (actions uniformes)
- Q-learning tabulaire
- DQN

Génère un tableau comparatif + graphiques.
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

from src.env.shuttle_env import ShuttleEnv


def evaluate_baseline(env, policy="random", n_episodes=100, seed_start=2000):
    """
    Évalue une politique baseline.

    Args:
        policy : 'random' (Baseline C) ou 'fixed' (Baseline A : départ toutes les 3 steps)
                 ou 'heuristic' (Baseline B : départ si demande > 15)
    """
    rewards = []
    deliveries = []
    distances = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed_start + ep)
        total_reward = 0
        step = 0
        done = False
        while not done:
            if policy == "random":
                action = np.random.randint(3)
            elif policy == "fixed":
                # Départ toutes les 3 steps, sinon attente
                action = 0 if step % 3 == 0 else 1
            elif policy == "heuristic":
                # Départ si demande >= 15, sinon attente
                action = 0 if obs[2] >= 3 else 1  # demande_idx >= 3 → 15 étudiants
            else:
                raise ValueError(f"Policy inconnue: {policy}")
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1
            done = terminated or truncated
        rewards.append(total_reward)
        deliveries.append(info["total_delivered"])
        distances.append(info["total_distance_km"])
    return np.array(rewards), np.array(deliveries), np.array(distances)


def evaluate_trained(env, agent, n_episodes=100, seed_start=1000, greedy=True):
    """Évalue un agent entraîné (Q-learning ou DQN).

    Note : seed_start=1000 pour matcher exactement les rewards sauvegardés
    dans models/*.eval_rewards.npy (générés par train_*.py).
    Cela garantit la cohérence entre le rapport et le dashboard.
    """
    rewards = []
    deliveries = []
    distances = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_start + ep)
        total_reward = 0
        done = False
        while not done:
            action = agent.select_action(obs, greedy=greedy)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
        rewards.append(total_reward)
        deliveries.append(info["total_delivered"])
        distances.append(info["total_distance_km"])
    return np.array(rewards), np.array(deliveries), np.array(distances)


def plot_comparison(results, save_path):
    """Génère un graphique comparatif (boxplots des rewards)."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

    names = list(results.keys())
    rewards = [results[n]["rewards"] for n in names]
    deliveries = [results[n]["deliveries"] for n in names]
    distances = [results[n]["distances"] for n in names]

    colors = ['#888888', '#A0A0A0', '#CCCCCC', '#1B6B7A', '#37DCF2']

    # 1. Rewards
    ax = axes[0]
    bp = ax.boxplot(rewards, labels=names, patch_artist=True, showmeans=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel("Reward cumulé")
    ax.set_title("Comparaison des rewards", fontsize=12, pad=10)
    ax.grid(True, linestyle='--', alpha=0.4, axis='y')
    ax.tick_params(axis='x', rotation=30)

    # 2. Deliveries
    ax = axes[1]
    means = [d.mean() for d in deliveries]
    stds = [d.std() for d in deliveries]
    bars = ax.bar(range(len(names)), means, yerr=stds, color=colors,
                  edgecolor='black', linewidth=0.7, capsize=5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30)
    ax.set_ylabel("Étudiants livrés (moyenne/episode)")
    ax.set_title("Comparaison des livraisons", fontsize=12, pad=10)
    ax.grid(True, linestyle='--', alpha=0.4, axis='y')
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f"{m:.0f}", ha='center', va='bottom', fontsize=9, fontweight='bold')

    # 3. Distance (efficacité)
    ax = axes[2]
    means = [d.mean() for d in distances]
    stds = [d.std() for d in distances]
    bars = ax.bar(range(len(names)), means, yerr=stds, color=colors,
                  edgecolor='black', linewidth=0.7, capsize=5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30)
    ax.set_ylabel("Distance parcourue (km, moyenne)")
    ax.set_title("Efficacité énergétique", fontsize=12, pad=10)
    ax.grid(True, linestyle='--', alpha=0.4, axis='y')
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{m:.1f}", ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Graphique de comparaison sauvegardé : {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Évaluation comparative")
    parser.add_argument("--episodes", type=int, default=100,
                        help="Nombre d'episodes d'évaluation (défaut: 100)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("=" * 60)
    print("  Évaluation comparative des politiques")
    print("  Groupe DS-G04 | MD3SI")
    print("=" * 60)

    env = ShuttleEnv(seed=args.seed)

    results = {}

    # 1. Baselines
    print("\n[1/5] Baseline A : schedule fixe...")
    r, d, dist = evaluate_baseline(env, policy="fixed", n_episodes=args.episodes)
    results["Baseline A (fixe)"] = {"rewards": r, "deliveries": d, "distances": dist}
    print(f"  Reward = {r.mean():.1f} ± {r.std():.1f} | Livrés = {d.mean():.0f} | Distance = {dist.mean():.1f} km")

    print("\n[2/5] Baseline B : heuristique...")
    r, d, dist = evaluate_baseline(env, policy="heuristic", n_episodes=args.episodes)
    results["Baseline B (heur)"] = {"rewards": r, "deliveries": d, "distances": dist}
    print(f"  Reward = {r.mean():.1f} ± {r.std():.1f} | Livrés = {d.mean():.0f} | Distance = {dist.mean():.1f} km")

    print("\n[3/5] Baseline C : aléatoire...")
    r, d, dist = evaluate_baseline(env, policy="random", n_episodes=args.episodes)
    results["Baseline C (random)"] = {"rewards": r, "deliveries": d, "distances": dist}
    print(f"  Reward = {r.mean():.1f} ± {r.std():.1f} | Livrés = {d.mean():.0f} | Distance = {dist.mean():.1f} km")

    # 4. Q-learning
    print("\n[4/5] Q-learning tabulaire...")
    qlearning_path = ROOT / "models" / "q_learning_baseline.pkl"
    if qlearning_path.exists():
        from src.agents.q_learning import QLearningAgent
        ql_agent = QLearningAgent()
        ql_agent.load(qlearning_path)
        r, d, dist = evaluate_trained(env, ql_agent, n_episodes=args.episodes)
        results["Q-learning"] = {"rewards": r, "deliveries": d, "distances": dist}
        print(f"  Reward = {r.mean():.1f} ± {r.std():.1f} | Livrés = {d.mean():.0f} | Distance = {dist.mean():.1f} km")
    else:
        print(f"  ⚠️  Modèle non trouvé : {qlearning_path}")
        print(f"      Lancez d'abord : python src/train_q_learning.py")

    # 5. DQN
    print("\n[5/5] DQN...")
    dqn_path = ROOT / "models" / "dqn_agent.pth"
    if dqn_path.exists():
        import torch
        from src.agents.dqn import DQNAgent
        dqn_agent = DQNAgent(state_dim=4, n_actions=3, device="cpu")
        dqn_agent.load(dqn_path)
        r, d, dist = evaluate_trained(env, dqn_agent, n_episodes=args.episodes)
        results["DQN"] = {"rewards": r, "deliveries": d, "distances": dist}
        print(f"  Reward = {r.mean():.1f} ± {r.std():.1f} | Livrés = {d.mean():.0f} | Distance = {dist.mean():.1f} km")
    else:
        print(f"  ⚠️  Modèle non trouvé : {dqn_path}")
        print(f"      Lancez d'abord : python src/train_dqn.py")

    # Graphique comparatif
    plots_dir = ROOT / "reports" / "figures"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_comparison(results, plots_dir / "comparison_policies.png")

    # Tableau récapitulatif
    print("\n" + "=" * 80)
    print(f"  {'Politique':<25} {'Reward':>12} {'Livrés':>10} {'Distance (km)':>15}")
    print("  " + "-" * 64)
    for name, data in results.items():
        r = data["rewards"]
        d = data["deliveries"]
        dist = data["distances"]
        print(f"  {name:<25} {r.mean():>7.1f}±{r.std():<4.1f} "
              f"{d.mean():>7.0f}  {dist.mean():>12.1f}")
    print("=" * 80)

    # Test statistique Mann-Whitney U (DQN vs meilleure baseline)
    if "DQN" in results and "Baseline B (heur)" in results:
        from scipy.stats import mannwhitneyu
        dqn_r = results["DQN"]["rewards"]
        best_baseline_r = results["Baseline B (heur)"]["rewards"]
        stat, p_value = mannwhitneyu(dqn_r, best_baseline_r, alternative="greater")
        print(f"\nTest Mann-Whitney U (DQN vs Baseline B) :")
        print(f"  Statistique = {stat:.1f} | p-value = {p_value:.4f}")
        if p_value < 0.05:
            print(f"  ✅ Différence significative (p < 0.05) — DQN est meilleur")
        else:
            print(f"  ❌ Différence non significative (p >= 0.05)")


if __name__ == "__main__":
    main()
