#!/usr/bin/env python3
"""Generate EDA visualizations for the USMS Shuttle dataset."""
import pandas as pd
import matplotlib
import matplotlib.font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/truetype/noto-serif-sc/NotoSerifSC-Regular.ttf')
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')

import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Noto Serif SC']
plt.rcParams['axes.unicode_minus'] = False

import seaborn as sns
import os

OUT_DIR = "/home/z/my-project/download/dataset_usms_shuttle"
EDA_DIR = os.path.join(OUT_DIR, "eda")
os.makedirs(EDA_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(OUT_DIR, "shuttle_demand.csv"))

# Convert time_slot to hour for plotting
df['hour'] = df['time_slot'].str[:2].astype(int) + df['time_slot'].str[3:5].astype(int) / 60

# Color palette (matches cahier Crystal Blue theme)
COLOR_PRIMARY = "#1B6B7A"
COLOR_ACCENT = "#37DCF2"
COLOR_RAIN = "#4A90C4"
COLOR_DRY = "#E8A838"

# 1. Demand heatmap by stop × time slot
print("Generating heatmap: stop × time slot...")
pivot = df.pivot_table(values="students_waiting", index="stop_name", columns="time_slot", aggfunc="mean")
fig, ax = plt.subplots(figsize=(16, 6), constrained_layout=True)
sns.heatmap(pivot, cmap="YlGnBu", annot=True, fmt=".0f", ax=ax, cbar_kws={"label": "Etudiants en attente (moyenne)"})
ax.set_title("Heatmap de frequentation - Demande moyenne par arret x creneau horaire", fontsize=13, pad=12)
ax.set_xlabel("Creneau horaire")
ax.set_ylabel("Arret")
plt.savefig(os.path.join(EDA_DIR, "01_heatmap_demand.png"), dpi=150)
plt.close()

# 2. Time series: demand by hour, separated by stop type
print("Generating time series by stop type...")
fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
for stop_type, color in [("faculty", COLOR_PRIMARY), ("residence", "#C0392B"), ("transit", COLOR_DRY)]:
    sub = df[df["stop_type"] == stop_type].groupby("hour")["students_waiting"].mean()
    ax.plot(sub.index, sub.values, marker="o", linewidth=2, label=stop_type, color=color)
ax.set_xlabel("Heure de la journee")
ax.set_ylabel("Etudiants en attente (moyenne)")
ax.set_title("Variation horaire de la demande par type d'arret", fontsize=13, pad=12)
ax.legend(title="Type d'arret")
ax.grid(True, linestyle="--", alpha=0.4)
ax.set_xticks([8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18])
plt.savefig(os.path.join(EDA_DIR, "02_demand_by_hour_stoptype.png"), dpi=150)
plt.close()

# 3. Weather impact
print("Generating weather impact chart...")
fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
weather_impact = df.groupby("weather_binary")["students_waiting"].mean()
bars = ax.bar(["Sec (0)", "Pluie (1)"], weather_impact.values, color=[COLOR_DRY, COLOR_RAIN], edgecolor="black", linewidth=0.7)
ax.set_ylabel("Etudiants en attente (moyenne)")
ax.set_title("Impact de la meteo sur la demande", fontsize=13, pad=12)
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontweight="bold")
plt.savefig(os.path.join(EDA_DIR, "03_weather_impact.png"), dpi=150)
plt.close()

# 4. Day of week pattern
print("Generating day-of-week pattern chart...")
order = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
dow_demand = df.groupby("day_of_week")["students_waiting"].mean().reindex(order)
fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
bars = ax.bar(range(len(order)), dow_demand.values, color=COLOR_PRIMARY, edgecolor="black", linewidth=0.7)
ax.set_xticks(range(len(order)))
ax.set_xticklabels(order)
ax.set_ylabel("Etudiants en attente (moyenne)")
ax.set_title("Variation hebdomadaire de la demande", fontsize=13, pad=12)
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontweight="bold")
plt.savefig(os.path.join(EDA_DIR, "04_day_of_week.png"), dpi=150)
plt.close()

# 5. Distribution of waiting time
print("Generating wait time distribution...")
fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
ax.hist(df["avg_wait_time_min"], bins=30, color=COLOR_ACCENT, edgecolor="black", linewidth=0.7, alpha=0.8)
ax.axvline(df["avg_wait_time_min"].mean(), color="red", linestyle="--", linewidth=2, label=f"Moyenne = {df['avg_wait_time_min'].mean():.1f} min")
ax.axvline(10, color="green", linestyle="--", linewidth=2, label="Cible projet = 10 min")
ax.set_xlabel("Temps d'attente moyen (min)")
ax.set_ylabel("Frequence")
ax.set_title("Distribution du temps d'attente actuel (baseline)", fontsize=13, pad=12)
ax.legend()
ax.grid(True, linestyle="--", alpha=0.4)
plt.savefig(os.path.join(EDA_DIR, "05_wait_time_distribution.png"), dpi=150)
plt.close()

# 6. Exam day vs normal day
print("Generating exam day comparison...")
fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
exam_demand = df.groupby("is_exam_day")["students_waiting"].mean()
bars = ax.bar(["Jour normal", "Jour d'examen"], exam_demand.values, color=[COLOR_PRIMARY, "#C0392B"], edgecolor="black", linewidth=0.7)
ax.set_ylabel("Etudiants en attente (moyenne)")
ax.set_title("Impact des jours d'examen sur la demande", fontsize=13, pad=12)
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.3, f"{h:.1f}", ha="center", va="bottom", fontweight="bold")
plt.savefig(os.path.join(EDA_DIR, "06_exam_day_impact.png"), dpi=150)
plt.close()

print()
print("=" * 60)
print("  EDA visualizations generated!")
print(f"  Output: {EDA_DIR}")
print("=" * 60)
import os
for f in sorted(os.listdir(EDA_DIR)):
    size = os.path.getsize(os.path.join(EDA_DIR, f)) / 1024
    print(f"  - {f} ({size:.0f} KB)")
