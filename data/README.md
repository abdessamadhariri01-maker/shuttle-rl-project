# Dataset USMS Shuttle Scheduling - Mini-Projet M122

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
