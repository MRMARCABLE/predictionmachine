"""
================================================================================
app/database.py
Manajemen Database Mahasiswa (SQLite) berisi 36 Fitur Lengkap per Mahasiswa.

Menyediakan:
  - Inisialisasi tabel `students` di `data/students.db`
  - Auto-seeding 15 data mahasiswa dummy realistis yang diambil dari baris
    nyata test set (`processed_data/1_raw_split/X_test_raw.csv`) agar
    distribusi 36 fiturnya 100% valid & mencakup profil HIGH, MEDIUM, LOW risk.
  - Operasi CRUD: ambil semua mahasiswa, cari berdasarkan NIM, tambah baru,
    hapus mahasiswa, dan reset ke data dummy awal.
================================================================================
"""

from datetime import datetime
import json
import os
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from app.constants import COURSE

DB_PATH = os.path.join("data", "students.db")
TEST_RAW_CSV = os.path.join("processed_data", "1_raw_split", "X_test_raw.csv")

# 15 sampel nyata dari test set murni (belum pernah dilihat model saat training)
# Mencakup 5 HIGH risk, 5 MEDIUM risk, dan 5 LOW risk yang disusun selang-seling
DUMMY_SEED_SPECS: List[Dict[str, Any]] = [
    {"nim": "202301001", "nama": "Hendra Wijaya",            "angkatan": 2023, "test_idx": 117}, # HIGH
    {"nim": "202401002", "nama": "Salsabila Nur Aini",       "angkatan": 2024, "test_idx": 0},   # LOW
    {"nim": "202401003", "nama": "Fajar Nugroho",            "angkatan": 2024, "test_idx": 2},   # MEDIUM
    {"nim": "202301004", "nama": "Ratna Sari Dewi",          "angkatan": 2023, "test_idx": 7},   # HIGH
    {"nim": "202401005", "nama": "Muhammad Rizky Ramadhan",  "angkatan": 2024, "test_idx": 5},   # LOW
    {"nim": "202401006", "nama": "Bagas Setiawan",           "angkatan": 2024, "test_idx": 4},   # MEDIUM
    {"nim": "202401007", "nama": "Nabila Putri Rahmawati",   "angkatan": 2024, "test_idx": 9},   # HIGH
    {"nim": "202401008", "nama": "Nadya Safitri",            "angkatan": 2024, "test_idx": 3},   # LOW
    {"nim": "202401009", "nama": "Aulia Zahra Khairunnisa",  "angkatan": 2024, "test_idx": 8},   # MEDIUM
    {"nim": "202301010", "nama": "Dimas Pratama Putra",      "angkatan": 2023, "test_idx": 13},  # HIGH
    {"nim": "202401011", "nama": "Indah Permata Sari",       "angkatan": 2024, "test_idx": 10},  # LOW
    {"nim": "202301012", "nama": "Lestari Handayani",        "angkatan": 2023, "test_idx": 26},  # MEDIUM
    {"nim": "202401013", "nama": "Riko Firmansyah",          "angkatan": 2024, "test_idx": 25},  # HIGH
    {"nim": "202401014", "nama": "Tiara Anggraini",          "angkatan": 2024, "test_idx": 11},  # LOW
    {"nim": "202401015", "nama": "Citra Kusuma Wardani",     "angkatan": 2024, "test_idx": 29},  # MEDIUM
]


def _get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _resolve_prodi_label(course_code: Any) -> str:
    try:
        code_int = int(round(float(course_code)))
    except (TypeError, ValueError):
        return "Tidak Diketahui"
    return COURSE.get(code_int, f"Kode {code_int}")


def _seed_dummy_students(conn: sqlite3.Connection) -> int:
    """Isi tabel students dengan 15 data dummy dari baris test set murni."""
    if not os.path.exists(TEST_RAW_CSV):
        return 0

    X_test_raw = pd.read_csv(TEST_RAW_CSV)
    now_iso = datetime.now().isoformat(timespec="seconds")
    inserted = 0

    for spec in DUMMY_SEED_SPECS:
        idx = spec["test_idx"]
        if idx >= len(X_test_raw):
            continue

        row_dict = {k: float(v) for k, v in X_test_raw.loc[idx].to_dict().items()}
        prodi_label = _resolve_prodi_label(row_dict.get("Course"))

        conn.execute(
            """
            INSERT OR IGNORE INTO students (nim, nama, angkatan, prodi_label, features_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                spec["nim"],
                spec["nama"],
                int(spec["angkatan"]),
                prodi_label,
                json.dumps(row_dict),
                now_iso,
            ),
        )
        inserted += 1

    conn.commit()
    return inserted


def init_db(db_path: str = DB_PATH) -> None:
    """Inisialisasi skema database SQLite dan lakukan auto-seeding jika tabel masih kosong."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nim TEXT UNIQUE NOT NULL,
                nama TEXT NOT NULL,
                angkatan INTEGER NOT NULL,
                prodi_label TEXT NOT NULL,
                features_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()

        count = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        if count == 0:
            _seed_dummy_students(conn)


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "nim": row["nim"],
        "nama": row["nama"],
        "angkatan": row["angkatan"],
        "prodi_label": row["prodi_label"],
        "features": json.loads(row["features_json"]),
        "created_at": row["created_at"],
    }


def get_all_students(db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Ambil seluruh daftar mahasiswa dari database, terurut berdasarkan NIM."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM students ORDER BY nim ASC").fetchall()
    return [_row_to_dict(r) for r in rows]


def get_student_by_nim(nim: str, db_path: str = DB_PATH) -> Optional[Dict[str, Any]]:
    """Ambil 1 data mahasiswa lengkap (termasuk 36 fitur) berdasarkan NIM."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM students WHERE nim = ?", (nim,)).fetchone()
    return _row_to_dict(row) if row else None


def add_student(
    nim: str,
    nama: str,
    angkatan: int,
    features: Dict[str, Any],
    db_path: str = DB_PATH,
) -> Tuple[bool, str]:
    """Tambahkan mahasiswa baru (identitas + 36 fitur) ke database."""
    init_db(db_path)
    nim_clean = nim.strip()
    nama_clean = nama.strip()

    if not nim_clean:
        return False, "NIM tidak boleh kosong."
    if not nama_clean:
        return False, "Nama mahasiswa tidak boleh kosong."
    if len(features) != 36:
        return False, f"Jumlah fitur harus 36, tetapi diterima {len(features)} fitur."

    clean_features = {k: float(v) for k, v in features.items()}
    prodi_label = _resolve_prodi_label(clean_features.get("Course"))
    now_iso = datetime.now().isoformat(timespec="seconds")

    try:
        with _get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO students (nim, nama, angkatan, prodi_label, features_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    nim_clean,
                    nama_clean,
                    int(angkatan),
                    prodi_label,
                    json.dumps(clean_features),
                    now_iso,
                ),
            )
            conn.commit()
        return True, f"Mahasiswa **{nama_clean} ({nim_clean})** berhasil disimpan ke database."
    except sqlite3.IntegrityError:
        return False, f"NIM **{nim_clean}** sudah terdaftar di database. Gunakan NIM lain."


def delete_student(nim: str, db_path: str = DB_PATH) -> Tuple[bool, str]:
    """Hapus data mahasiswa berdasarkan NIM."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM students WHERE nim = ?", (nim,))
        conn.commit()
    if cur.rowcount > 0:
        return True, f"Data mahasiswa NIM **{nim}** berhasil dihapus."
    return False, f"Mahasiswa NIM **{nim}** tidak ditemukan."


def reset_dummy_database(db_path: str = DB_PATH) -> int:
    """Reset isi database kembali ke 15 data mahasiswa dummy awal."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        conn.execute("DELETE FROM students")
        conn.commit()
        return _seed_dummy_students(conn)
