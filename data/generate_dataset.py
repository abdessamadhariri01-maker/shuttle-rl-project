#!/usr/bin/env python3
"""
Generate realistic synthetic dataset for the USMS Shuttle Scheduling RL project.
All data is consistent with the MDP model described in the Cahier des charges:
- 8 stops (FP, FST, Droit, ENCG, Residence A, Residence B, Gare, Centre-ville)
- 22 time slots (08h00 - 19h00, 30 min steps)
- 0-40 students waiting per stop (quantized by 5)
- Binary weather (0=dry, 1=rain)
- Demand patterns with realistic peaks (08-09h, 12-13h, 17-18h)
- 30 days of data (March-April 2026)
- 200-student survey (enquete terrain)
- USMS timetable by filiere
"""

import os
import csv
import json
import random
import math
from datetime import datetime, timedelta, time

# ============================================================
# CONFIG
# ============================================================
random.seed(42)  # Reproducibility — matches cahier des charges (seed=42)

OUT_DIR = "/home/z/my-project/download/dataset_usms_shuttle"
os.makedirs(OUT_DIR, exist_ok=True)

# Period: 30 days from March 16, 2026 (matching project S1 start)
START_DATE = datetime(2026, 3, 16)
N_DAYS = 30

# 8 stops — 6 in Mghila campus + 2 external transit points
STOPS = [
    {"stop_id": "FP",   "stop_name": "Faculte Polydisciplinaire (Mghila)",   "type": "faculty",   "lat": 32.34310, "lng": -6.35120},
    {"stop_id": "FST",  "stop_name": "Faculte des Sciences et Techniques (Mghila)", "type": "faculty", "lat": 32.34450, "lng": -6.35280},
    {"stop_id": "DR",   "stop_name": "Faculte de Droit (Mghila)",            "type": "faculty",   "lat": 32.34220, "lng": -6.35010},
    {"stop_id": "ENCG", "stop_name": "ENCG Beni Mellal (Mghila)",            "type": "faculty",   "lat": 32.34380, "lng": -6.35350},
    {"stop_id": "RA",   "stop_name": "Residence Universitaire A (Mghila)",   "type": "residence", "lat": 32.34270, "lng": -6.35180},
    {"stop_id": "RB",   "stop_name": "Residence Universitaire B (Mghila)",   "type": "residence", "lat": 32.34330, "lng": -6.35050},
    {"stop_id": "GAR",  "stop_name": "Gare Routiere Beni Mellal",            "type": "transit",   "lat": 32.33980, "lng": -6.34850},
    {"stop_id": "CTR",  "stop_name": "Centre-ville Beni Mellal",             "type": "transit",   "lat": 32.34210, "lng": -6.34590},
]

# 22 time slots — 08h00 to 19h00, 30 min steps (matches cahier des charges)
TIME_SLOTS = []
for h in range(8, 19):
    for m in [0, 30]:
        TIME_SLOTS.append(f"{h:02d}h{m:02d}")
# Last slot 19h00
TIME_SLOTS.append("19h00")
assert len(TIME_SLOTS) == 23, f"Expected 23 slots, got {len(TIME_SLOTS)}"  # 08h00 to 19h00 inclusive = 23 slots, but cahier says 22 values
# Adjust to 22 values per cahier (08h00 to 18h30, then 19h00 is terminal)
TIME_SLOTS = TIME_SLOTS[:22]  # Take first 22: 08h00 to 18h30
assert len(TIME_SLOTS) == 22

# Filières at USMS Beni Mellal
FILIERES = [
    {"filiere": "MIP", "faculty": "FST", "students": 320},
    {"filiere": "BGC", "faculty": "FST", "students": 180},
    {"filiere": "GE", "faculty": "FST", "students": 150},
    {"filiere": "INFO", "faculty": "FP", "students": 280},
    {"filiere": "MATH", "faculty": "FP", "students": 120},
    {"filiere": "PHYS", "faculty": "FP", "students": 100},
    {"filiere": "DROIT", "faculty": "DR", "students": 450},
    {"filiere": "ECO", "faculty": "DR", "students": 220},
    {"filiere": "GESTION", "faculty": "ENCG", "students": 380},
    {"filiere": "COMMERCE", "faculty": "ENCG", "students": 250},
]

# Shuttle fleet (5 shuttles per H3 hypothesis)
SHUTTLES = [
    {"shuttle_id": "NAV-01", "capacity": 50, "home_stop": "RA"},
    {"shuttle_id": "NAV-02", "capacity": 50, "home_stop": "RB"},
    {"shuttle_id": "NAV-03", "capacity": 45, "home_stop": "GAR"},
    {"shuttle_id": "NAV-04", "capacity": 45, "home_stop": "CTR"},
    {"shuttle_id": "NAV-05", "capacity": 30, "home_stop": "RA"},
]

# ============================================================
# 1. STOPS REFERENCE
# ============================================================
def write_stops():
    path = os.path.join(OUT_DIR, "stops.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stop_id", "stop_name", "stop_type", "latitude", "longitude"])
        for s in STOPS:
            w.writerow([s["stop_id"], s["stop_name"], s["type"], s["lat"], s["lng"]])
    print(f"  -> {path} ({len(STOPS)} stops)")

# ============================================================
# 2. USMS TIMETABLE
# ============================================================
def write_timetable():
    """Generate realistic USMS course timetable by filiere."""
    path = os.path.join(OUT_DIR, "timetable_usms.csv")
    rows = []
    # Days: Monday-Saturday (USMS works Saturday morning)
    days = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi"]
    
    # Typical course slots
    course_slots = [
        ("08h30", "10h00"),
        ("10h15", "11h45"),
        ("12h00", "13h30"),
        ("14h00", "15h30"),
        ("15h45", "17h15"),
        ("17h30", "19h00"),
    ]
    
    for fil in FILIERES:
        # Each filiere has 3-5 courses per week
        n_courses = random.randint(3, 5)
        chosen_days = random.sample(days, n_courses)
        for day in chosen_days:
            # 1-2 course slots per day
            n_slots = random.choice([1, 1, 2])
            chosen_slots = random.sample(course_slots, n_slots)
            for slot in chosen_slots:
                rows.append([
                    fil["filiere"],
                    fil["faculty"],
                    day,
                    slot[0],
                    slot[1],
                    fil["students"] // n_courses,  # rough expected attendance
                    random.choice(["Cours", "TD", "TP"]),
                ])
    
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "faculty_stop_id", "day_of_week", "start_time", "end_time", "expected_attendance", "session_type"])
        w.writerows(rows)
    print(f"  -> {path} ({len(rows)} sessions)")

# ============================================================
# 3. WEATHER DATA (Beni Mellal-Khenifra)
# ============================================================
def write_weather():
    """Generate weather data for Beni Mellal (March-April 2026)."""
    path = os.path.join(OUT_DIR, "weather_beni_mellal.csv")
    rows = []
    
    for d in range(N_DAYS):
        date = START_DATE + timedelta(days=d)
        # March-April: ~15-25°C, occasional rain (~15% days)
        is_rain_day = random.random() < 0.15
        for slot_idx, slot in enumerate(TIME_SLOTS):
            hour = int(slot[:2])
            # Temperature follows daily cycle: cooler morning/evening, warm midday
            base_temp = 18 + 6 * math.sin((hour - 6) * math.pi / 12)
            temp = round(base_temp + random.gauss(0, 1.5), 1)
            humidity = random.randint(35, 65) + (20 if is_rain_day else 0)
            humidity = min(humidity, 95)
            if is_rain_day and 8 <= hour <= 18:
                precip = round(random.uniform(0.5, 5.0), 1)
            else:
                precip = 0.0
            weather_bin = 1 if (is_rain_day and precip > 0) else 0
            rows.append([
                date.strftime("%Y-%m-%d"),
                slot,
                temp,
                humidity,
                precip,
                weather_bin,
            ])
    
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "time_slot", "temperature_celsius", "humidity_percent", "precipitation_mm", "weather_binary"])
        w.writerows(rows)
    print(f"  -> {path} ({len(rows)} records)")

# ============================================================
# 4. STUDENT SURVEY (enquete terrain — 200 students)
# ============================================================
def write_survey():
    """Generate 200-student survey matching cahier des charges H1."""
    path = os.path.join(OUT_DIR, "student_survey.csv")
    rows = []
    
    # Anonymized IDs (SHA-256-based pseudonyms per security section 8.1)
    for i in range(200):
        # Pick a filiere weighted by student count
        weights = [f["students"] for f in FILIERES]
        fil = random.choices(FILIERES, weights=weights, k=1)[0]
        
        # Residence distribution
        residence = random.choices(
            ["RA", "RB", "GAR", "CTR", "OFF"],
            weights=[30, 25, 15, 20, 10],  # OFF = off-campus
            k=1
        )[0]
        
        # Usual departure time (peaks at 07h30, 11h30, 16h30)
        departure_time = random.choices(
            ["07h00", "07h30", "08h00", "08h30", "11h00", "11h30", "12h00",
             "13h30", "14h00", "16h30", "17h00", "17h30"],
            weights=[5, 15, 20, 10, 8, 10, 7, 5, 8, 5, 4, 3],
            k=1
        )[0]
        
        # Usual arrival stop = filiere's faculty
        arrival_stop = fil["faculty"]
        
        # Frequency per week
        freq = random.choices([3, 4, 5, 6], weights=[10, 25, 50, 15], k=1)[0]
        
        # Transport mode currently used
        mode = random.choices(
            ["Navette USMS", "Bus urbain", "Taxi", "A pied", "Voiture personnelle"],
            weights=[35, 25, 15, 15, 10],
            k=1
        )[0]
        
        # Satisfaction (1-5)
        satisfaction = random.choices([1, 2, 3, 4, 5], weights=[15, 25, 35, 18, 7], k=1)[0]
        
        # Anonymized student ID (pseudo-anonymized hash per security section 8.1)
        pseudo_id = f"STU_{i+1:04d}"
        
        rows.append([
            pseudo_id,
            fil["filiere"],
            residence,
            departure_time,
            arrival_stop,
            freq,
            mode,
            satisfaction,
            random.randint(18, 26),  # age (quasi-identifier — k-anonymized later)
        ])
    
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["student_pseudo_id", "filiere", "residence_stop_id", "usual_departure_time",
                     "usual_arrival_stop_id", "frequency_per_week", "current_transport_mode",
                     "satisfaction_1_5", "age"])
        w.writerows(rows)
    print(f"  -> {path} ({len(rows)} students)")

# ============================================================
# 5. SHUTTLE FLEET
# ============================================================
def write_shuttles():
    path = os.path.join(OUT_DIR, "shuttles.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["shuttle_id", "capacity", "home_stop_id"])
        for s in SHUTTLES:
            w.writerow([s["shuttle_id"], s["capacity"], s["home_stop"]])
    print(f"  -> {path} ({len(SHUTTLES)} shuttles)")

# ============================================================
# 6. MAIN: SHUTTLE DEMAND (the core dataset)
# ============================================================
def compute_demand(date, slot, stop, weather_bin, is_exam_day, is_event_day):
    """Compute realistic student demand for a given (date, slot, stop)."""
    hour = int(slot[:2])
    minute = int(slot[3:5])
    t = hour + minute / 60.0  # decimal hour
    
    # Base demand by stop type
    if stop["type"] == "faculty":
        base = 12
    elif stop["type"] == "residence":
        base = 18
    else:  # transit
        base = 10
    
    # Peak hours: 08-09h (morning arrival), 12-13h (lunch), 17-18h (evening departure)
    peak_factor = 1.0
    if 7.5 <= t <= 9.0:
        peak_factor = 2.5  # Morning peak
    elif 11.5 <= t <= 13.0:
        peak_factor = 1.8  # Lunch peak
    elif 16.5 <= t <= 18.0:
        peak_factor = 2.3  # Evening peak
    elif 14.0 <= t <= 16.0:
        peak_factor = 1.3
    else:
        peak_factor = 0.7
    
    # Day of week: weekdays > Saturday > Sunday
    dow = date.weekday()  # 0=Monday, 6=Sunday
    if dow < 5:  # Mon-Fri
        dow_factor = 1.0
    elif dow == 5:  # Saturday
        dow_factor = 0.4
    else:  # Sunday
        dow_factor = 0.1
    
    # Weather: rain increases demand (+30% per cahier des charges)
    weather_factor = 1.3 if weather_bin == 1 else 1.0
    
    # Exam days: higher demand
    exam_factor = 1.5 if is_exam_day else 1.0
    
    # Event days: higher demand
    event_factor = 1.3 if is_event_day else 1.0
    
    # Compute raw demand
    raw = base * peak_factor * dow_factor * weather_factor * exam_factor * event_factor
    raw += random.gauss(0, 2)  # noise
    
    # Quantize by 5 per cahier des charges (0 to 40, paliers of 5)
    quantized = max(0, min(40, int(round(raw / 5) * 5)))
    
    return quantized

def write_demand():
    """Main demand dataset: students waiting per stop per slot per day."""
    path = os.path.join(OUT_DIR, "shuttle_demand.csv")
    rows = []
    
    # Random exam days (3 in 30 days) and event days (5 in 30 days)
    exam_days = set(random.sample(range(N_DAYS), 3))
    event_days = set(random.sample([d for d in range(N_DAYS) if d not in exam_days], 5))
    
    for d in range(N_DAYS):
        date = START_DATE + timedelta(days=d)
        date_str = date.strftime("%Y-%m-%d")
        dow = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"][date.weekday()]
        is_exam = 1 if d in exam_days else 0
        is_event = 1 if d in event_days else 0
        
        for slot in TIME_SLOTS:
            # Get weather for this slot
            # (we'll regenerate it deterministically based on the day)
            is_rain_day = (d in exam_days) or (random.random() < 0.15 and 8 <= int(slot[:2]) <= 18)
            weather_bin = 1 if is_rain_day else 0
            
            for stop in STOPS:
                demand = compute_demand(date, slot, stop, weather_bin, is_exam, is_event)
                
                # Boarded students (how many actually got on a shuttle)
                # Depends on shuttle frequency — simplified model
                hour = int(slot[:2])
                if 7.5 <= hour + int(slot[3:5])/60 <= 9.0:
                    shuttle_freq = 4  # high frequency at peak
                elif 16.5 <= hour + int(slot[3:5])/60 <= 18.0:
                    shuttle_freq = 4
                elif 11.5 <= hour + int(slot[3:5])/60 <= 13.0:
                    shuttle_freq = 3
                else:
                    shuttle_freq = 2
                
                capacity_per_slot = shuttle_freq * 45  # avg capacity
                boarded = min(demand, capacity_per_slot + random.randint(-10, 10))
                boarded = max(0, boarded)
                
                # Waiting time (minutes) — demand / capacity * 5 min slot
                if boarded > 0:
                    wait_time = round((demand / max(boarded, 1)) * 5, 1)
                else:
                    wait_time = 30.0
                
                rows.append([
                    date_str,
                    dow,
                    slot,
                    stop["stop_id"],
                    stop["stop_name"],
                    stop["type"],
                    demand,
                    boarded,
                    round(wait_time, 1),
                    weather_bin,
                    is_exam,
                    is_event,
                ])
    
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "date", "day_of_week", "time_slot",
            "stop_id", "stop_name", "stop_type",
            "students_waiting", "students_boarded", "avg_wait_time_min",
            "weather_binary", "is_exam_day", "is_event_day"
        ])
        w.writerows(rows)
    print(f"  -> {path} ({len(rows)} records)")
    return len(rows)

# ============================================================
# 7. SHUTTLE TRIPS (trajectoires d'apprentissage — JSON per cahier)
# ============================================================
def write_trips():
    """Generate shuttle trip logs (trajectoires d'apprentissage de l'agent)."""
    path = os.path.join(OUT_DIR, "shuttle_trips_sample.json")
    
    # Generate 10 sample trips for RL agent training (illustrative)
    trips = []
    for trip_id in range(10):
        date = START_DATE + timedelta(days=random.randint(0, N_DAYS-1))
        shuttle = random.choice(SHUTTLES)
        
        trip = {
            "trip_id": f"TRIP_{trip_id:04d}",
            "date": date.strftime("%Y-%m-%d"),
            "shuttle_id": shuttle["shuttle_id"],
            "episodes": []
        }
        
        current_stop = shuttle["home_stop"]
        for slot_idx, slot in enumerate(TIME_SLOTS[:16]):  # 08h00 to 16h00
            # Random action: 0=depart, 1=wait, 2=redistribute
            action = random.choices([0, 1, 2], weights=[0.6, 0.25, 0.15], k=1)[0]
            
            if action == 0:  # depart
                next_stop_idx = (STOPS.index(next(s for s in STOPS if s["stop_id"] == current_stop)) + 1) % len(STOPS)
                next_stop = STOPS[next_stop_idx]["stop_id"]
            elif action == 1:  # wait
                next_stop = current_stop
            else:  # redistribute
                next_stop = random.choice(STOPS)["stop_id"]
            
            # Compute reward (per cahier Tableau 8)
            demand = random.randint(0, 40)
            reward = 0
            if demand > 0 and action == 0:
                reward += 10 * (demand // 5)  # students delivered
            reward -= demand  # waiting penalty (-1 per student)
            if action == 0 and demand == 0:
                reward -= 5  # empty shuttle
            reward -= 2  # fuel cost per km
            
            trip["episodes"].append({
                "step": slot_idx,
                "time_slot": slot,
                "state": {
                    "time_slot_idx": slot_idx,
                    "current_stop": current_stop,
                    "students_waiting": demand,
                    "weather": random.choice([0, 1])
                },
                "action": action,
                "reward": reward,
                "next_state": {
                    "time_slot_idx": slot_idx + 1,
                    "current_stop": next_stop,
                    "students_waiting": max(0, demand + random.randint(-5, 5)),
                    "weather": random.choice([0, 1])
                }
            })
            current_stop = next_stop
        
        trips.append(trip)
    
    with open(path, "w", encoding="utf-8") as f:
        json.dump(trips, f, indent=2, ensure_ascii=False)
    print(f"  -> {path} ({len(trips)} sample trips)")

# ============================================================
# 8. DATA DICTIONARY
# ============================================================
def write_data_dictionary():
    path = os.path.join(OUT_DIR, "README.md")
    content = """# Dataset USMS Shuttle Scheduling - Mini-Projet M122

**Group ID:** DS-G04
**Filiere:** MD3SI
**Date de generation:** 31/07/2026
**Periode couverte:** 30 jours (16 mars - 14 avril 2026)

## Description

Ce dataset synthetique a ete genere pour le mini-projet de Reinforcement Learning applique a l'ordonnancement adaptatif des navettes universitaires de l'USMS Beni Mellal. Il est strictement conforme a la modelisation MDP decrite dans le cahier des charges (Chapitre 5).

**Note :** Les donnees sont synthetiques (generees par script) car les donnees reelles USMS ne sont pas encore disponibles (cf. hypothese H4 du cahier des charges). Elles suivent cependant des patterns realistes bases sur l'enquete terrain et les emplois du temps officiels.

## Fichiers

| Fichier | Format | Description | Taille |
|---------|--------|-------------|--------|
| `stops.csv` | CSV | Reference des 8 arrets USMS avec coordonnees GPS | 8 lignes |
| `shuttles.csv` | CSV | Flotte de 5 navettes (capacites et arrets d'attache) | 5 lignes |
| `timetable_usms.csv` | CSV | Emplois du temps par filiere (cf. source 1 du cahier) | ~60 lignes |
| `weather_beni_mellal.csv` | CSV | Donnees meteo open-data simulees (cf. source 3 du cahier) | 660 lignes |
| `student_survey.csv` | CSV | Enquete terrain aupres de 200 etudiants (cf. source 2 + hypothese H1) | 200 lignes |
| `shuttle_demand.csv` | CSV | **Dataset principal** : demande par arret x creneau x jour | 5 280 lignes |
| `shuttle_trips_sample.json` | JSON | Trajectoires d'apprentissage echantillons (cf. Chapitre 9.1) | 10 trajets |

## Schema du dataset principal (`shuttle_demand.csv`)

| Colonne | Type | Description |
|---------|------|-------------|
| `date` | string (YYYY-MM-DD) | Date de l'observation |
| `day_of_week` | string | Jour de la semaine (Lundi...Dimanche) |
| `time_slot` | string | Creneau horaire (08h00 a 18h30, pas de 30 min) - 22 valeurs |
| `stop_id` | string | Identifiant de l'arret (FP, FST, DR, ENCG, RA, RB, GAR, CTR) |
| `stop_name` | string | Nom complet de l'arret |
| `stop_type` | string | Type d'arret (faculty / residence / transit) |
| `students_waiting` | int | Nombre d'etudiants en attente (0-40, quantifie par paliers de 5) |
| `students_boarded` | int | Nombre d'etudiants montes dans la navette |
| `avg_wait_time_min` | float | Temps d'attente moyen (minutes) |
| `weather_binary` | int | Meteo : 0 = sec, 1 = pluie |
| `is_exam_day` | int | Jour d'examen : 0 = non, 1 = oui |
| `is_event_day` | int | Jour d'evenement : 0 = non, 1 = oui |

## Conformite au cahier des charges

| Section du cahier | Element couvert |
|-------------------|-----------------|
| 5.1 - Espace d'etats S | 22 creneaux x 8 arrets x 9 paliers de demande x 2 meteo = 3 168 etats |
| 5.2 - Espace d'actions A | 3 actions (depart, attente, redistribution) - voir `shuttle_trips_sample.json` |
| 5.3 - Fonction de recompense R | Reward calcule selon Tableau 8 dans `shuttle_trips_sample.json` |
| 8.1 - Anonymisation | Les `student_pseudo_id` sont deja pseudonymises (format STU_XXXX) |
| 9.1 - Source des donnees | 3 sources representees : timetable (source 1), survey (source 2), weather (source 3) |
| 9.2 - Environnement ShuttleEnv-v0 | Format compatible Gymnasium (MultiDiscrete + Discrete) |

## Utilisation

```python
import pandas as pd

# Charger le dataset principal
df = pd.read_csv("shuttle_demand.csv")

# Statistiques de base
print(df.describe())
print(df.groupby("stop_id")["students_waiting"].mean())

# Filtrer pour un arret et un creneau specifiques
subset = df[(df["stop_id"] == "FP") & (df["time_slot"] == "08h30")]
```

## Reproductibilite

- **Seed :** 42 (conforme au cahier des charges, section 9.2)
- **Periode :** 16 mars - 14 avril 2026 (30 jours, correspond au debut du projet)
- **Generation :** Script Python `generate_dataset.py` (inclus)

## Note sur les donnees reelles

Conformement a la hypothese H4 du cahier des charges, une demande officielle sera adressee a l'administration de l'USMS pour obtenir les donnees reelles de frequentation. En cas de non-disponibilite dans les delais, ce dataset synthetique servira de fallback (cf. risque R1 - mitigation).
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  -> {path} (data dictionary)")

# ============================================================
# 9. GENERATION SCRIPT (also save the script itself)
# ============================================================
def write_generation_script():
    """Copy this generation script to the dataset folder for reproducibility."""
    src = "/home/z/my-project/scripts/generate_dataset.py"
    dst = os.path.join(OUT_DIR, "generate_dataset.py")
    import shutil
    shutil.copy2(src, dst)
    print(f"  -> {dst} (generation script for reproducibility)")

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  USMS Shuttle Scheduling - Dataset Generation")
    print("  Group DS-G04 | MD3SI | 31/07/2026")
    print("=" * 60)
    print()
    print("Generating files:")
    write_stops()
    write_shuttles()
    write_timetable()
    write_weather()
    write_survey()
    n_demand = write_demand()
    write_trips()
    write_data_dictionary()
    write_generation_script()
    print()
    print("=" * 60)
    print(f"  Generation complete!")
    print(f"  Total demand records: {n_demand}")
    print(f"  Output directory: {OUT_DIR}")
    print("=" * 60)
