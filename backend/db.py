import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "app.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    cur = conn.cursor()

    # Foreign key desteğini aktif edelim
    cur.execute("PRAGMA foreign_keys = ON;")

    # 1. Recordings (Ana Kayıtlar)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS recordings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            duration_seconds REAL,
            status TEXT,
            created_at TIMESTAMP DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
        )
    """)

    # AI Analiz Sonuçları Tablosu
    cur.execute("""
        CREATE TABLE IF NOT EXISTS ai_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recording_id INTEGER NOT NULL,
            analysis_type TEXT NOT NULL,
            result_text TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            UNIQUE(recording_id, analysis_type),
            FOREIGN KEY (recording_id) REFERENCES recordings (id) ON DELETE CASCADE
        )
    """)

    # 2. Diarization Runs (Analiz İşlemleri)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS diarization_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recording_id INTEGER NOT NULL,
            model_name TEXT,
            model_version TEXT,
            language TEXT,
            created_at TIMESTAMP DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            FOREIGN KEY (recording_id) REFERENCES recordings (id) ON DELETE CASCADE
        )
    """)

    # 3. Speaker Segments (Konuşmacı Parçaları)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS speaker_segments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            diarization_run_id INTEGER NOT NULL,
            speaker_label TEXT,
            start_time REAL,
            end_time REAL,
            duration_seconds REAL,
            transcript_text TEXT,
            segment_audio_path TEXT,
            confidence REAL,
            auto_person_id INTEGER,
            auto_match_score REAL,
            verified_person_id INTEGER,
            verification_status TEXT,
            FOREIGN KEY (diarization_run_id) REFERENCES diarization_runs (id) ON DELETE CASCADE
        )
    """)

    # 4. Persons (Tanımlı Kişiler)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS persons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL UNIQUE,
            department TEXT,
            notes TEXT,
            created_at TIMESTAMP DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
        )
    """)

    # 5. Person Voice Samples (Ses Örnekleri / Vektör Eşleşmeleri)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS person_voice_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL,
            segment_id INTEGER,
            qdrant_point_id TEXT,
            sample_quality REAL,
            is_active INTEGER DEFAULT 1,
            created_at TIMESTAMP DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            FOREIGN KEY (person_id) REFERENCES persons (id) ON DELETE CASCADE,
            FOREIGN KEY (segment_id) REFERENCES speaker_segments (id) ON DELETE SET NULL
        )
    """)

    # 6. Speaker Verifications (Manuel Doğrulama Kayıtları)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS speaker_verifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            segment_id INTEGER NOT NULL,
            assigned_person_id INTEGER NOT NULL,
            assigned_by TEXT,
            assigned_at TIMESTAMP DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            note TEXT,
            FOREIGN KEY (segment_id) REFERENCES speaker_segments (id) ON DELETE CASCADE,
            FOREIGN KEY (assigned_person_id) REFERENCES persons (id) ON DELETE CASCADE
        )
    """)

    conn.commit()
    conn.close()