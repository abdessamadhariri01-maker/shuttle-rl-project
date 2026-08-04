# Mini-Projet M122 — Reinforcement Learning for Adaptive University Shuttle Scheduling

**Groupe :** DS-G04 (MD3SI)
**Membres :** Abdessamad Hariri · Achraf Choukroun · Abdellah Amjoud
**Encadrants :** Hamza Allaga · Meriem El Harkaoui
**Université :** Sultan Moulay Slimane — Beni Mellal

## Description

Système d'ordonnancement adaptatif des navettes universitaires de l'USMS Beni Mellal
(campus **Mghila**) basé sur le Reinforcement Learning. Le projet combine :

- **RL** : Q-learning tabulaire (baseline) + DQN (contribution principale)
- **Data Science** : pipeline complet, EDA, dataset réaliste (5 280 records)
- **Sécurité** : anonymisation SHA-256, chiffrement AES-256, RBAC, détection d'anomalies
- **Dashboard interactif** : 9 pages, dark mode, démo temps réel, entraînement live

## Arrêts desservis (campus Mghila)

| ID | Nom | Type | Coordonnées GPS |
|----|-----|------|-----------------|
| FP | Faculté Polydisciplinaire (Mghila) | faculty | 32.375551, -6.319769 |
| FST | Faculté des Sciences et Techniques (Mghila) | faculty | 32.378904, -6.322334 |
| EST | École Supérieure de Technologie (Mghila) | faculty | 32.375625, -6.316640 |
| ENCG | ENCG Beni Mellal (Mghila) | faculty | 32.373431, -6.316085 |
| RA | Résidence Universitaire A (Mghila) | residence | 32.373205, -6.317161 |
| RB | Résidence Universitaire B (Mghila) | residence | 32.369809, -6.315323 |
| GAR | Gare Routière Beni Mellal | transit | 32.339800, -6.348500 |
| CTR | Centre-ville Beni Mellal | transit | 32.334053, -6.361233 |

## Structure du dépôt

```
shuttle_rl_project/
├── src/
│   ├── env/shuttle_env.py          # Gymnasium env (Mghila coords)
│   ├── agents/
│   │   ├── q_learning.py           # Q-learning agent
│   │   └── dqn.py                  # DQN agent (25K params)
│   ├── utils/replay_buffer.py
│   ├── train_q_learning.py
│   ├── train_dqn.py
│   └── evaluate.py                 # Comparaison + Mann-Whitney U
├── data/                           # Dataset (5 280 records)
├── models/                         # Saved models (.pkl, .pth)
├── security/security_module.py     # 4 modules sécu MD3SI
├── dashboard/app.py                # Dashboard
├── notebooks/                      # EDA
├── reports/figures/                # Graphiques
└── tests/                          # Unit tests
```

## Dashboard — 9 pages

1. **Vue d'ensemble** — KPIs + graphiques principaux
2. **Carte des arrêts** — carte interactive Mghila (folium dark)
3. **Analyse demande** — heatmaps + distributions
4. **Comparaison politiques** — Q-learning vs DQN vs baselines
5. **Démo temps réel** — simulation live avec agent au choix
6. **Test personnalisé** — scénarios custom (arrêt, météo, agent)
7. **Entraînement live** — entraîner un agent depuis l'UI
8. **Documentation** — docs in-app (installation, algorithmes, FAQ)
9. **Sécurité** — module MD3SI avec test interactif

## Installation

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

## Utilisation rapide

```bash
# 1. Générer les données (déjà incluses)
python data/generate_dataset.py

# 2. Entraîner les agents
python src/train_q_learning.py --episodes 5000
python src/train_dqn.py --episodes 2000

# 3. Évaluer
python src/evaluate.py --episodes 100

# 4. Lancer le dashboard
streamlit run dashboard/app.py
```

## Résultats (évaluation sur 50 episodes — reward function corrigée)

| Politique | Reward | Étudiants livrés | Distance |
|-----------|--------|------------------|----------|
| Baseline A (fixe) | -224.3 | 470 | 34.9 km |
| Baseline B (heuristique) | 9 974 | 1129 | 59.9 km |
| Baseline C (aléatoire) | 2 360 | 528 | 55.9 km |
| **Q-learning** | **13 152** | 1338 | 110.6 km |
| **DQN** ⭐ | **13 909** | 1412 | 104.2 km |

**DQN > Q-learning de +5,8%** et **> Baseline B de +39%** (Mann-Whitney U, p < 0.05) ✅


Projet académique — USMS Beni Mellal — 2026.

