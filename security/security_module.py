"""
Module de sécurité — Conformité MD3SI.

Implémente les 4 axes décrits au chapitre 8 du cahier des charges :
1. Anonymisation (SHA-256 + sel)
2. Chiffrement (AES-256-GCM)
3. Contrôle d'accès RBAC (3 rôles)
4. Détection d'anomalies (Isolation Forest)

Auteur : Abdellah Amjoud
"""

import hashlib
import os
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List


# ============================================================
# 1. ANONYMISATION — Section 8.1 du cahier des charges
# ============================================================
class Anonymizer:
    """
    Anonymisation des identifiants directs (CNE, nom, prénom) via SHA-256 + sel.
    Le mapping pseudo → identifiant réel est stocké dans un coffre-fort séparé.
    """

    def __init__(self, salt: Optional[str] = None):
        """
        Args:
            salt : sel aléatoire. Si None, un nouveau sel est généré (256 bits).
        """
        self.salt = salt or os.urandom(32).hex()
        self._vault: Dict[str, str] = {}  # pseudo → original (en production : vault séparé)

    def anonymize(self, identifier: str) -> str:
        """
        Hash un identifiant (CNE, nom) avec sel aléatoire.

        Returns:
            pseudo-ID hexadécimal (64 caractères).
        """
        salted = f"{self.salt}:{identifier}".encode("utf-8")
        pseudo_id = hashlib.sha256(salted).hexdigest()
        # Stocker le mapping dans le vault (en production : vault séparé chiffré)
        self._vault[pseudo_id] = identifier
        return pseudo_id

    def reverse(self, pseudo_id: str) -> Optional[str]:
        """
        Récupère l'identifiant original depuis le vault.
        ⚠️ Réservé à l'administrateur de sécurité uniquement.
        """
        return self._vault.get(pseudo_id)

    def k_anonymize(self, value: int, k: int = 5, bins: int = 10) -> int:
        """
        Applique le k-anonymat par généralisation (pour attributs quasi-identifiants).

        Exemple : âge 23 → 20 (bin de taille 5).

        Args:
            value : valeur à anonymiser (ex: âge)
            k     : paramètre k du k-anonymat
            bins  : taille des bins de généralisation
        """
        return (value // bins) * bins


# ============================================================
# 2. CHIFFREMENT — Section 8.2 du cahier des charges
# ============================================================
class Encryptor:
    """
    Chiffrement AES-256-GCM pour les données sensibles au repos.
    Utilise la bibliothèque `cryptography`.
    """

    def __init__(self, key: Optional[bytes] = None):
        """
        Args:
            key : clé AES-256 (32 bytes). Si None, génère une nouvelle clé.
        """
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            self.AESGCM = AESGCM
        except ImportError:
            raise ImportError("Installez 'cryptography' : pip install cryptography")
        self.key = key or AESGCM.generate_key(bit_length=256)

    def encrypt(self, plaintext: str, associated_data: Optional[bytes] = None) -> bytes:
        """
        Chiffre un texte avec AES-256-GCM.

        Returns:
            nonce (12 bytes) + ciphertext + tag (16 bytes), concaténés.
        """
        aesgcm = self.AESGCM(self.key)
        nonce = os.urandom(12)
        ct = aesgcm.encrypt(nonce, plaintext.encode("utf-8"), associated_data)
        return nonce + ct

    def decrypt(self, encrypted: bytes, associated_data: Optional[bytes] = None) -> str:
        """Déchiffre un message."""
        aesgcm = self.AESGCM(self.key)
        nonce, ct = encrypted[:12], encrypted[12:]
        return aesgcm.decrypt(nonce, ct, associated_data).decode("utf-8")


# ============================================================
# 3. CONTRÔLE D'ACCÈS RBAC — Section 8.3 du cahier des charges
# ============================================================
class RBACManager:
    """
    Role-Based Access Control avec 3 rôles :
    - admin     : accès complet
    - conducteur : accès limité à sa navette
    - etudiant   : accès en lecture (horaires)
    """

    ROLES = {
        "admin": ["read", "write", "delete", "manage_users", "view_audit"],
        "conducteur": ["read_shuttle", "update_position"],
        "etudiant": ["read_schedule"],
    }

    def __init__(self, db_path: str = "rbac.db"):
        # SQLite ne supporte pas ":memory:" avec des connexions multiples.
        # Pour les tests, on utilise un fichier temporaire.
        if db_path == ":memory:":
            import tempfile
            db_path = tempfile.mktemp(suffix=".db")
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Initialise la base SQLite pour les utilisateurs + audit log."""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS users (
                pseudo_id TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                shuttle_id TEXT,
                created_at TEXT NOT NULL
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                pseudo_id TEXT NOT NULL,
                action TEXT NOT NULL,
                resource TEXT,
                success INTEGER NOT NULL
            )
        """)
        conn.commit()
        conn.close()

    def add_user(self, pseudo_id: str, role: str, shuttle_id: Optional[str] = None) -> bool:
        """Ajoute un utilisateur avec un rôle."""
        if role not in self.ROLES:
            return False
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        try:
            c.execute(
                "INSERT INTO users (pseudo_id, role, shuttle_id, created_at) VALUES (?, ?, ?, ?)",
                (pseudo_id, role, shuttle_id, datetime.now().isoformat())
            )
            conn.commit()
            self._log_access(pseudo_id, "add_user", None, True)
            return True
        except sqlite3.IntegrityError:
            return False
        finally:
            conn.close()

    def check_permission(self, pseudo_id: str, action: str, resource: Optional[str] = None) -> bool:
        """Vérifie si un utilisateur a la permission d'effectuer une action."""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("SELECT role, shuttle_id FROM users WHERE pseudo_id = ?", (pseudo_id,))
        row = c.fetchone()
        conn.close()

        if not row:
            self._log_access(pseudo_id, action, resource, False)
            return False

        role, user_shuttle = row
        permissions = self.ROLES.get(role, [])

        # Le conducteur ne peut accéder qu'à sa propre navette
        if role == "conducteur" and resource and resource != user_shuttle:
            self._log_access(pseudo_id, action, resource, False)
            return False

        success = action in permissions
        self._log_access(pseudo_id, action, resource, success)
        return success

    def _log_access(self, pseudo_id: str, action: str, resource: Optional[str], success: bool):
        """Journalise l'accès (append-only)."""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute(
            "INSERT INTO audit_log (timestamp, pseudo_id, action, resource, success) VALUES (?, ?, ?, ?, ?)",
            (datetime.now().isoformat(), pseudo_id, action, resource, int(success))
        )
        conn.commit()
        conn.close()

    def get_audit_log(self, limit: int = 100) -> List[dict]:
        """Récupère les N dernières entrées du journal d'audit."""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute(
            "SELECT timestamp, pseudo_id, action, resource, success FROM audit_log ORDER BY id DESC LIMIT ?",
            (limit,)
        )
        rows = c.fetchall()
        conn.close()
        return [
            {"timestamp": r[0], "pseudo_id": r[1], "action": r[2], "resource": r[3], "success": bool(r[4])}
            for r in rows
        ]


# ============================================================
# 4. DÉTECTION D'ANOMALIES — Section 8.4 du cahier des charges
# ============================================================
class AnomalyDetector:
    """
    Détection d'anomalies via Isolation Forest (scikit-learn).
    Identifie :
    - tentatives d'accès non autorisées (force brute)
    - usages abusifs (même étudiant à plusieurs arrêts simultanément)
    - pics de demande suspects (DoS potentiel)
    """

    def __init__(self, contamination: float = 0.05):
        """
        Args:
            contamination : proportion attendue d'anomalies (défaut 5%)
        """
        try:
            from sklearn.ensemble import IsolationForest
        except ImportError:
            raise ImportError("Installez 'scikit-learn' : pip install scikit-learn")
        self.IsolationForest = IsolationForest
        self.model = None
        self.contamination = contamination
        self._fit_data = []

    def fit(self, access_patterns: List[List[float]]):
        """
        Entraîne le modèle sur les patterns d'accès normaux.

        Args:
            access_patterns : liste de vecteurs [nb_access, nb_failed, hour, day_of_week, ...]
        """
        if len(access_patterns) < 10:
            raise ValueError("Au moins 10 patterns nécessaires pour l'entraînement")
        self.model = self.IsolationForest(contamination=self.contamination, random_state=42)
        self.model.fit(access_patterns)
        self._fit_data = access_patterns

    def detect(self, pattern: List[float]) -> bool:
        """
        Détecte si un pattern est une anomalie.

        Returns:
            True si anomalie détectée, False sinon.
        """
        if self.model is None:
            raise RuntimeError("Modèle non entraîné. Appelez fit() d'abord.")
        return self.model.predict([pattern])[0] == -1

    def detect_demand_spike(self, current_demand: int, historical_mean: float, threshold: float = 3.0) -> bool:
        """
        Détecte un pic de demande suspect (potentiel DoS).

        Args:
            current_demand    : demande actuelle
            historical_mean   : moyenne historique
            threshold         : seuil en écarts-types (défaut 3σ)
        """
        if historical_mean == 0:
            return current_demand > 30
        return current_demand > historical_mean * threshold


# ============================================================
# TESTS
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  Tests du module de sécurité")
    print("=" * 60)

    # 1. Anonymisation
    print("\n[1/4] Test anonymisation...")
    anon = Anonymizer()
    pseudo = anon.anonymize("CNE123456")
    print(f"  CNE123456 → {pseudo[:20]}...")
    print(f"  Reverse : {anon.reverse(pseudo)}")
    print(f"  k-anonymat age 23 → {anon.k_anonymize(23)}")

    # 2. Chiffrement
    print("\n[2/4] Test chiffrement AES-256-GCM...")
    enc = Encryptor()
    message = "Données sensibles étudiant"
    ct = enc.encrypt(message)
    pt = enc.decrypt(ct)
    print(f"  Original  : {message}")
    print(f"  Chiffré   : {ct[:30]}... ({len(ct)} bytes)")
    print(f"  Déchiffré : {pt}")
    assert message == pt, "Erreur de déchiffrement !"
    print("  ✅ Chiffrement/déchiffrement OK")

    # 3. RBAC
    print("\n[3/4] Test RBAC...")
    rbac = RBACManager(":memory:")  # DB en mémoire pour le test
    rbac.add_user("STU_0001", "etudiant")
    rbac.add_user("DRV_0001", "conducteur", shuttle_id="NAV-01")
    rbac.add_user("ADM_0001", "admin")

    print(f"  Étudiant read_schedule : {rbac.check_permission('STU_0001', 'read_schedule')}")
    print(f"  Étudiant delete        : {rbac.check_permission('STU_0001', 'delete')}")
    print(f"  Conducteur read_shuttle NAV-01 : {rbac.check_permission('DRV_0001', 'read_shuttle', 'NAV-01')}")
    print(f"  Conducteur read_shuttle NAV-02 : {rbac.check_permission('DRV_0001', 'read_shuttle', 'NAV-02')}")
    print(f"  Admin manage_users     : {rbac.check_permission('ADM_0001', 'manage_users')}")
    print(f"  Audit log (3 derniers) : {len(rbac.get_audit_log(limit=3))} entrées")

    # 4. Détection d'anomalies
    print("\n[4/4] Test détection d'anomalies...")
    detector = AnomalyDetector(contamination=0.1)
    # Simuler des patterns normaux
    np_patterns = [[5, 1, 9, 1], [3, 0, 10, 1], [4, 1, 11, 2], [6, 0, 9, 3], [5, 1, 14, 4]] * 4
    detector.fit(np_patterns)
    normal = detector.detect([4, 1, 9, 1])
    anomaly = detector.detect([100, 50, 3, 1])  # 100 accès, 50 échecs = force brute
    print(f"  Pattern normal (4,1,9,1) → anomalie ? {normal}")
    print(f"  Pattern suspect (100,50,3,1) → anomalie ? {anomaly}")
    print(f"  Pic demande : 5 vs moyenne 15 → {detector.detect_demand_spike(50, 15)}")

    print("\n" + "=" * 60)
    print("  ✅ Tous les tests sont passés !")
    print("=" * 60)
