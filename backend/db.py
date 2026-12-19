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

    cur.execute("PRAGMA foreign_keys = ON;")

    # 1. Recordings
    cur.execute("""
        CREATE TABLE IF NOT EXISTS recordings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            duration_seconds REAL,
            status TEXT,
            transcription_status TEXT DEFAULT 'pending',
            identification_status TEXT DEFAULT 'pending',
            summary_status TEXT DEFAULT 'pending',
            auto_scan_status TEXT DEFAULT 'pending',
            audio_hash TEXT,
            video_path TEXT,
            workspace_id INTEGER,
            created_at TIMESTAMP DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
        )
    """)

    # AI Analiz Sonuçları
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

    # 2. Diarization Runs
    cur.execute("""
        CREATE TABLE IF NOT EXISTS diarization_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recording_id INTEGER NOT NULL,
            model_name TEXT,
            model_version TEXT,
            language TEXT,
            is_active INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            FOREIGN KEY (recording_id) REFERENCES recordings (id) ON DELETE CASCADE
        )
    """)

    # 3. Speaker Segments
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
            segment_vector TEXT,
            FOREIGN KEY (diarization_run_id) REFERENCES diarization_runs (id) ON DELETE CASCADE
        )
    """)

    # 4. Persons
    cur.execute("""
        CREATE TABLE IF NOT EXISTS persons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL UNIQUE,
            department TEXT,
            notes TEXT,
            created_at TIMESTAMP DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
        )
    """)

    # 5. Person Voice Samples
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

    # 6. Speaker Verifications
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

    # 7. Segment Translations (Çeviri önbelleği — dil bazında 0 tekrar istek)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS segment_translations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            segment_id INTEGER NOT NULL,
            target_lang TEXT NOT NULL,
            translated_text TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            UNIQUE(segment_id, target_lang),
            FOREIGN KEY (segment_id) REFERENCES speaker_segments (id) ON DELETE CASCADE
        )
    """)

    # 8. Workspaces / Departman Ortamları (Kurum içi çoklu departman yapısı)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS workspaces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            code TEXT NOT NULL UNIQUE,
            source_type TEXT NOT NULL DEFAULT 'manual',
            watch_folder_path TEXT,
            ai_mode TEXT NOT NULL DEFAULT 'local',
            default_language TEXT NOT NULL DEFAULT 'tr',
            allow_export INTEGER NOT NULL DEFAULT 1,
            created_at TIMESTAMP DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
        )
    """)

    # 9. Workspace Members (Yetkili Kullanıcılar ve Roller)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS workspace_members (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            workspace_id INTEGER NOT NULL,
            employee_id TEXT,
            full_name TEXT NOT NULL,
            email TEXT,
            role TEXT NOT NULL DEFAULT 'employee',
            created_at TIMESTAMP DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            FOREIGN KEY (workspace_id) REFERENCES workspaces (id) ON DELETE CASCADE
        )
    """)

    # 10. Kurumsal Çalışan Dizini (Sihirbazdan önce sistemde hazır bulunan İK tablosu)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS company_employees (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id TEXT NOT NULL UNIQUE,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL,
            department_name TEXT NOT NULL,
            department_code TEXT NOT NULL,
            title TEXT NOT NULL,
            is_manager INTEGER NOT NULL DEFAULT 0,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
        )
    """)

    # 11. Sihirbaz Taslakları (Müdür yarıda çıkarsa kaldığı adımdan devam edebilsin)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS workspace_setup_drafts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            manager_employee_id TEXT NOT NULL UNIQUE,
            department_name TEXT NOT NULL,
            current_step INTEGER NOT NULL DEFAULT 2,
            draft_json TEXT NOT NULL,
            updated_at TIMESTAMP DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
        )
    """)

    # 12. Departman Aksiyon / Karar / Risk Panosu (AI analizlerinden senkronize + manuel ekleme)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS workspace_action_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            workspace_id INTEGER NOT NULL,
            recording_id INTEGER,
            item_key TEXT,
            item_type TEXT NOT NULL DEFAULT 'action',
            content TEXT NOT NULL,
            owner_name TEXT,
            is_completed INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMP DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            UNIQUE(workspace_id, item_key),
            FOREIGN KEY (workspace_id) REFERENCES workspaces (id) ON DELETE CASCADE,
            FOREIGN KEY (recording_id) REFERENCES recordings (id) ON DELETE CASCADE
        )
    """)

    conn.commit()

    # --- MIGRATION: Eksik sütunları mevcut tablolara ekle ---
    existing_cols = {row[1] for row in cur.execute("PRAGMA table_info(recordings)").fetchall()}

    migrations = {
        "transcription_status": "ALTER TABLE recordings ADD COLUMN transcription_status TEXT DEFAULT 'pending'",
        "identification_status": "ALTER TABLE recordings ADD COLUMN identification_status TEXT DEFAULT 'pending'",
        "summary_status":        "ALTER TABLE recordings ADD COLUMN summary_status TEXT DEFAULT 'pending'",
        "auto_scan_status":      "ALTER TABLE recordings ADD COLUMN auto_scan_status TEXT DEFAULT 'pending'",
        "audio_hash":            "ALTER TABLE recordings ADD COLUMN audio_hash TEXT",
        "error_message":         "ALTER TABLE recordings ADD COLUMN error_message TEXT",
        "video_path":            "ALTER TABLE recordings ADD COLUMN video_path TEXT",
        "workspace_id":          "ALTER TABLE recordings ADD COLUMN workspace_id INTEGER",
    }
    for col, sql in migrations.items():
        if col not in existing_cols:
            try:
                cur.execute(sql)
                print(f"[DB Migration] '{col}' sütunu recordings tablosuna eklendi.")
            except Exception as e:
                print(f"[DB Migration Warning] '{col}': {e}")

    run_cols = {row[1] for row in cur.execute("PRAGMA table_info(diarization_runs)").fetchall()}
    if "is_active" not in run_cols:
        try:
            cur.execute("ALTER TABLE diarization_runs ADD COLUMN is_active INTEGER DEFAULT 0")
            print("[DB Migration] 'is_active' sütunu diarization_runs tablosuna eklendi.")
        except Exception as e:
            print(f"[DB Migration Warning] is_active: {e}")

    seg_cols = {row[1] for row in cur.execute("PRAGMA table_info(speaker_segments)").fetchall()}
    if "segment_vector" not in seg_cols:
        try:
            cur.execute("ALTER TABLE speaker_segments ADD COLUMN segment_vector TEXT NULL")
            print("[DB Migration] 'segment_vector' sütunu speaker_segments tablosuna eklendi.")
        except Exception as e:
            print(f"[DB Migration Warning] segment_vector: {e}")

    if "second_candidate_person_id" not in seg_cols:
        try:
            cur.execute("ALTER TABLE speaker_segments ADD COLUMN second_candidate_person_id INTEGER")
            print("[DB Migration] 'second_candidate_person_id' sütunu speaker_segments tablosuna eklendi.")
        except Exception as e:
            print(f"[DB Migration Warning] second_candidate_person_id: {e}")

    if "second_candidate_score" not in seg_cols:
        try:
            cur.execute("ALTER TABLE speaker_segments ADD COLUMN second_candidate_score REAL")
            print("[DB Migration] 'second_candidate_score' sütunu speaker_segments tablosuna eklendi.")
        except Exception as e:
            print(f"[DB Migration Warning] second_candidate_score: {e}")

    # Workspaces tablosu kurulum sihirbazı sütunları
    ws_cols = {row[1] for row in cur.execute("PRAGMA table_info(workspaces)").fetchall()}
    ws_migrations = {
        "description":              "ALTER TABLE workspaces ADD COLUMN description TEXT",
        "parent_unit":              "ALTER TABLE workspaces ADD COLUMN parent_unit TEXT",
        "manager_employee_id":      "ALTER TABLE workspaces ADD COLUMN manager_employee_id TEXT",
        "manager_name":             "ALTER TABLE workspaces ADD COLUMN manager_name TEXT",
        "content_visibility":       "ALTER TABLE workspaces ADD COLUMN content_visibility TEXT DEFAULT 'attended_only'",
        "manager_sees_transcript":  "ALTER TABLE workspaces ADD COLUMN manager_sees_transcript INTEGER DEFAULT 1",
        "meeting_source":           "ALTER TABLE workspaces ADD COLUMN meeting_source TEXT DEFAULT 'meetrecall_transcript'",
    }
    for col, sql in ws_migrations.items():
        if col not in ws_cols:
            try:
                cur.execute(sql)
                print(f"[DB Migration] '{col}' sütunu workspaces tablosuna eklendi.")
            except Exception as e:
                print(f"[DB Migration Warning] workspaces.{col}: {e}")

    wsm_cols = {row[1] for row in cur.execute("PRAGMA table_info(workspace_members)").fetchall()}
    if "employee_id" not in wsm_cols:
        try:
            cur.execute("ALTER TABLE workspace_members ADD COLUMN employee_id TEXT")
            print("[DB Migration] 'employee_id' sütunu workspace_members tablosuna eklendi.")
        except Exception as e:
            print(f"[DB Migration Warning] workspace_members.employee_id: {e}")

    conn.commit()

    # --- SEED: Kurumsal Çalışan Dizini (İlk açılışta boşsa hazır banka verilerini yükle) ---
    emp_count = cur.execute("SELECT COUNT(*) FROM company_employees").fetchone()[0]
    if emp_count == 0:
        import hashlib
        default_pw_hash = hashlib.sha256("123456".encode("utf-8")).hexdigest()
        seed_employees = [
            # Departman 1: Uygulama Geliştirme (UG-01)
            ("EMP-1001", "Ezo Naz Baş",   "ezo.bas@banka.com.tr",       "Uygulama Geliştirme", "UG-01", "Uygulama Geliştirme Müdürü", 1, default_pw_hash),
            ("EMP-1002", "Ahmet Kaya",    "ahmet.kaya@banka.com.tr",    "Uygulama Geliştirme", "UG-01", "Kıdemli Yazılım Uzmanı",     0, default_pw_hash),
            ("EMP-1003", "Zeynep Demir",  "zeynep.demir@banka.com.tr",  "Uygulama Geliştirme", "UG-01", "Backend Geliştirici",        0, default_pw_hash),
            ("EMP-1004", "Mehmet Yılmaz", "mehmet.yilmaz@banka.com.tr", "Uygulama Geliştirme", "UG-01", "Frontend Geliştirici",       0, default_pw_hash),
            ("EMP-1005", "Selin Arslan",  "selin.arslan@banka.com.tr",  "Uygulama Geliştirme", "UG-01", "Test & Kalite Uzmanı",       0, default_pw_hash),
            ("EMP-1006", "Burak Çelik",   "burak.celik@banka.com.tr",   "Uygulama Geliştirme", "UG-01", "DevOps Mühendisi",           0, default_pw_hash),
            # Departman 2: Hukuk & Uyum (HU-02)
            ("EMP-2001", "Canan Öztürk",  "canan.ozturk@banka.com.tr",  "Hukuk & Uyum",        "HU-02", "Hukuk & Uyum Müdürü",        1, default_pw_hash),
            ("EMP-2002", "Emre Şahin",    "emre.sahin@banka.com.tr",    "Hukuk & Uyum",        "HU-02", "KVKK Uyum Uzmanı",           0, default_pw_hash),
            ("EMP-2003", "Deniz Aydın",   "deniz.aydin@banka.com.tr",   "Hukuk & Uyum",        "HU-02", "Kurumsal Hukuk Danışmanı",   0, default_pw_hash),
            ("EMP-2004", "Mert Koç",      "mert.koc@banka.com.tr",      "Hukuk & Uyum",        "HU-02", "Regülasyon Analisti",        0, default_pw_hash),
        ]
        cur.executemany("""
            INSERT INTO company_employees (
                employee_id, full_name, email, department_name, department_code,
                title, is_manager, password_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, seed_employees)
        conn.commit()
        print(f"[DB Seed] {len(seed_employees)} kurumsal çalışan company_employees tablosuna eklendi.")

    # --- STARTUP REPAIR: Takılı kalmış 'processing' durumlarını düzelt ---
    try:
        cur.execute("""
            UPDATE recordings
            SET auto_scan_status = 'pending'
            WHERE auto_scan_status = 'processing'
        """)
        cur.execute("""
            UPDATE recordings
            SET identification_status = 'pending'
            WHERE identification_status = 'processing'
        """)
        cur.execute("""
            UPDATE recordings
            SET transcription_status = 'failed'
            WHERE transcription_status = 'processing'
        """)
        repaired = conn.total_changes
        if repaired > 0:
            print(f"[DB Repair] {repaired} takılı 'processing' durumu düzeltildi.")
        conn.commit()
    except Exception as e:
        print(f"[DB Repair Warning] {e}")

    conn.close()
