"""
ShuttleEnv-v0 : Environnement Gymnasium pour le scheduling des navettes USMS.

Coordonnees des arrets : campus Mghila, Beni Mellal (GPS verifie).
Reward function corrigee : +10 par etudiant livre (sans division par 5).
"""

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from pathlib import Path


class ShuttleEnv(gym.Env):
    """Environnement de scheduling des navettes USMS (campus Mghila)."""

    metadata = {"render_modes": ["human"]}

    STOPS = ["FP", "FST", "EST", "ENCG", "RA", "RB", "GAR", "CTR"]

    STOP_NAMES = {
        "FP":   "Faculte Polydisciplinaire (Mghila)",
        "FST":  "Faculte des Sciences et Techniques (Mghila)",
        "EST":  "Ecole Superieure de Technologie (Mghila)",
        "ENCG": "ENCG Beni Mellal (Mghila)",
        "RA":   "Residence Universitaire A (Mghila)",
        "RB":   "Residence Universitaire B (Mghila)",
        "GAR":  "Gare Routiere Beni Mellal",
        "CTR":  "Centre-ville Beni Mellal",
    }

    STOP_COORDS = {
        "FP":   (32.375551, -6.319769),
        "FST":  (32.378904, -6.322334),
        "EST":  (32.375625, -6.316640),
        "ENCG": (32.373431, -6.316085),
        "RA":   (32.373205, -6.317161),
        "RB":   (32.369809, -6.315323),
        "GAR":  (32.339800, -6.348500),
        "CTR":  (32.334053, -6.361233),
    }

    STOP_TYPES = {
        "FP": "faculty", "FST": "faculty", "EST": "faculty", "ENCG": "faculty",
        "RA": "residence", "RB": "residence",
        "GAR": "transit", "CTR": "transit",
    }

    TIME_SLOTS = [f"{h:02d}h{m:02d}" for h in range(8, 19) for m in (0, 30)][:22]
    N_DEMAND_BINS = 9
    DEMAND_BIN_SIZE = 5
    MAX_DEMAND = 40

    GAMMA = 0.95
    STEP_DURATION_MIN = 5

    # Reward function corrigee : +10 par etudiant livre (sans division)
    REWARD_DELIVERED = +10
    REWARD_WAIT = -1
    REWARD_EMPTY = -5
    REWARD_LATE = -100
    REWARD_FUEL = -2

    INTER_STOP_DISTANCES = {
        ("FP", "FST"): 0.6, ("FP", "EST"): 0.4, ("FP", "ENCG"): 0.7,
        ("FP", "RA"): 0.6, ("FP", "RB"): 0.9,
        ("FST", "EST"): 0.8, ("FST", "ENCG"): 1.1, ("FST", "RA"): 1.0, ("FST", "RB"): 1.3,
        ("EST", "ENCG"): 0.4, ("EST", "RA"): 0.5, ("EST", "RB"): 0.7,
        ("ENCG", "RA"): 0.3, ("ENCG", "RB"): 0.5,
        ("RA", "RB"): 0.5,
        ("FP", "GAR"): 3.2, ("FST", "GAR"): 3.5,
        ("EST", "GAR"): 3.4, ("ENCG", "GAR"): 3.6,
        ("RA", "GAR"): 3.5, ("RB", "GAR"): 3.7,
        ("FP", "CTR"): 4.5, ("FST", "CTR"): 4.8,
        ("EST", "CTR"): 4.7, ("ENCG", "CTR"): 4.9,
        ("RA", "CTR"): 4.8, ("RB", "CTR"): 5.0,
        ("GAR", "CTR"): 1.8,
    }

    def __init__(self, demand_data_path=None, render_mode=None, seed=42):
        super().__init__()
        self.render_mode = render_mode
        self.rng = np.random.default_rng(seed)

        self.observation_space = spaces.MultiDiscrete([
            len(self.TIME_SLOTS), len(self.STOPS),
            self.N_DEMAND_BINS, 2,
        ])
        self.action_space = spaces.Discrete(3)

        if demand_data_path and Path(demand_data_path).exists():
            self.demand_df = pd.read_csv(demand_data_path)
            self._use_real_data = True
        else:
            self.demand_df = None
            self._use_real_data = False

        self.current_step = 0
        self.current_creneau = 0
        self.current_arret = 0
        self.current_demande = 0
        self.current_meteo = 0
        self.total_delivered = 0
        self.total_wait_time = 0
        self.total_distance = 0
        self.empty_steps = 0
        self.history = []

    def _get_distance(self, from_stop, to_stop):
        if from_stop == to_stop:
            return 0.0
        key = (from_stop, to_stop)
        if key in self.INTER_STOP_DISTANCES:
            return self.INTER_STOP_DISTANCES[key]
        key = (to_stop, from_stop)
        if key in self.INTER_STOP_DISTANCES:
            return self.INTER_STOP_DISTANCES[key]
        return 2.0

    def _get_demand(self, creneau_idx, arret_idx, meteo):
        if self._use_real_data:
            slot_str = self.TIME_SLOTS[creneau_idx]
            stop_id = self.STOPS[arret_idx]
            row = self.demand_df[
                (self.demand_df["time_slot"] == slot_str) &
                (self.demand_df["stop_id"] == stop_id)
            ]
            if len(row) > 0:
                row = row.sample(1, random_state=int(self.rng.integers(0, 2**31)))
                demand = int(row["students_waiting"].iloc[0])
            else:
                demand = 0
        else:
            hour = int(self.TIME_SLOTS[creneau_idx][:2])
            stop_id = self.STOPS[arret_idx]
            base_demand = {
                "FP": 12, "FST": 12, "EST": 12, "ENCG": 12,
                "RA": 18, "RB": 18,
                "GAR": 10, "CTR": 10,
            }[stop_id]
            if 7.5 <= hour <= 9.0:
                peak = 2.5
            elif 11.5 <= hour <= 13.0:
                peak = 1.8
            elif 16.5 <= hour <= 18.0:
                peak = 2.3
            else:
                peak = 0.7
            weather_mult = 1.3 if meteo == 1 else 1.0
            demand = int(base_demand * peak * weather_mult)
            demand += int(self.rng.normal(0, 2))

        demand = max(0, min(self.MAX_DEMAND, demand))
        demand = round(demand / self.DEMAND_BIN_SIZE) * self.DEMAND_BIN_SIZE
        return demand

    def _get_obs(self):
        demand_idx = self.current_demande // self.DEMAND_BIN_SIZE
        return np.array([
            self.current_creneau, self.current_arret,
            demand_idx, self.current_meteo,
        ], dtype=np.int64)

    def _get_info(self):
        creneau_idx = min(self.current_creneau, len(self.TIME_SLOTS) - 1)
        return {
            "step": self.current_step,
            "creneau": self.TIME_SLOTS[creneau_idx],
            "creneau_idx": creneau_idx,
            "arret": self.STOPS[self.current_arret],
            "arret_name": self.STOP_NAMES[self.STOPS[self.current_arret]],
            "arret_type": self.STOP_TYPES[self.STOPS[self.current_arret]],
            "demande": self.current_demande,
            "meteo": "pluie" if self.current_meteo else "sec",
            "total_delivered": self.total_delivered,
            "total_distance_km": round(self.total_distance, 2),
            "total_wait_min": self.total_wait_time,
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.current_step = 0
        self.current_creneau = 0
        self.current_arret = int(self.rng.integers(0, len(self.STOPS)))
        self.current_meteo = int(self.rng.choice([0, 1], p=[0.85, 0.15]))
        self.current_demande = self._get_demand(
            self.current_creneau, self.current_arret, self.current_meteo
        )
        self.total_delivered = 0
        self.total_wait_time = 0
        self.total_distance = 0
        self.empty_steps = 0
        self.history = []
        return self._get_obs(), self._get_info()

    def step(self, action):
        if self.rng.random() < 0.1:
            self.current_meteo = 1 - self.current_meteo

        reward = 0.0
        terminated = False
        truncated = False
        prev_stop = self.STOPS[self.current_arret]

        if action == 0:
            next_arret_idx = (self.current_arret + 1) % len(self.STOPS)
            next_stop = self.STOPS[next_arret_idx]
            distance = self._get_distance(prev_stop, next_stop)
            self.total_distance += distance
            delivered = self.current_demande
            self.total_delivered += delivered
            reward += self.REWARD_DELIVERED * delivered
            reward += self.REWARD_FUEL * distance
            if delivered == 0:
                self.empty_steps += 1
                if self.empty_steps > 1:
                    reward += self.REWARD_EMPTY
            else:
                self.empty_steps = 0
            self.current_arret = next_arret_idx

        elif action == 1:
            reward += self.REWARD_WAIT * self.current_demande * self.STEP_DURATION_MIN
            self.total_wait_time += self.current_demande * self.STEP_DURATION_MIN
            if self.current_demande >= 30:
                reward += self.REWARD_LATE * 0.1

        elif action == 2:
            demands = [
                self._get_demand(self.current_creneau, i, self.current_meteo)
                for i in range(len(self.STOPS))
            ]
            best_arret_idx = int(np.argmax(demands))
            best_stop = self.STOPS[best_arret_idx]
            distance = self._get_distance(prev_stop, best_stop)
            self.total_distance += distance
            self.current_arret = best_arret_idx
            reward += self.REWARD_FUEL * distance

        self.current_step += 1
        if self.current_step % 3 == 0:
            self.current_creneau += 1

        if self.current_creneau >= len(self.TIME_SLOTS):
            terminated = True
        elif self.current_step >= 100:
            truncated = True

        if not terminated and not truncated:
            self.current_demande = self._get_demand(
                self.current_creneau, self.current_arret, self.current_meteo
            )

        info = self._get_info()
        self.history.append({
            "step": self.current_step,
            "creneau": info["creneau"],
            "arret": info["arret"],
            "arret_name": info["arret_name"],
            "demande": self.current_demande,
            "meteo": info["meteo"],
            "action": int(action),
            "reward": reward,
            "total_delivered": self.total_delivered,
            "total_distance": self.total_distance,
        })

        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        info = self._get_info()
        print(f"[{info['step']:3d}] {info['creneau']} | {info['arret']} | "
              f"demande={info['demande']} | livres={info['total_delivered']} | "
              f"dist={info['total_distance_km']} km")


if __name__ == "__main__":
    env = ShuttleEnv(seed=42)
    obs, info = env.reset(seed=42)
    print(f"Test ShuttleEnv: {obs}")
    print(f"Info: {info}")
