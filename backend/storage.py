from db import get_connection

# --- RECORDINGS (KAYITLAR) İŞLEMLERİ ---

def add_recording(file_name, file_path, duration_seconds=None, status="uploaded"):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO recordings (file_name, file_path, duration_seconds, status)
        VALUES (?, ?, ?, ?)
    """, (file_name, file_path, duration_seconds, status))
    rec_id = cur.lastrowid
    conn.commit()
    conn.close()
    return rec_id

def update_recording_status(recording_id, status):
    """Sadece durum günceller, hata payı yoktur."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE recordings SET status = ? WHERE id = ?", (status, recording_id))
    conn.commit()
    conn.close()

def get_recording(recording_id):
    conn = get_connection()
    cur = conn.cursor()
    row = cur.execute("SELECT * FROM recordings WHERE id = ?", (recording_id,)).fetchone()
    conn.close()
    return dict(row) if row else None

def get_all_recordings():
    conn = get_connection()
    cur = conn.cursor()
    rows = cur.execute("SELECT * FROM recordings ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(row) for row in rows]

# --- DIARIZATION RUNS (ANALİZLER) İŞLEMLERİ ---

def add_diarization_run(recording_id, model_name="whisper-x", model_version="v3", language="tr"):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO diarization_runs (recording_id, model_name, model_version, language)
        VALUES (?, ?, ?, ?)
    """, (recording_id, model_name, model_version, language))
    run_id = cur.lastrowid
    conn.commit()
    conn.close()
    return run_id

# --- SPEAKER SEGMENTS (KONUŞMACI PARÇALARI) İŞLEMLERİ ---

def add_speaker_segment(run_id, data):
    """
    data: dict (speaker_label, start_time, end_time, transcript_text, confidence vb.)
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO speaker_segments (
            diarization_run_id, speaker_label, start_time, end_time, 
            duration_seconds, transcript_text, segment_audio_path, confidence
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        run_id,
        data.get('speaker_label'),
        data.get('start_time'),
        data.get('end_time'),
        (data.get('end_time') or 0) - (data.get('start_time') or 0),
        data.get('transcript_text'),
        data.get('segment_audio_path'),
        data.get('confidence')
    ))
    segment_id = cur.lastrowid
    conn.commit()
    conn.close()
    return segment_id

def get_segments_by_run(run_id):
    conn = get_connection()
    cur = conn.cursor()
    rows = cur.execute("SELECT * FROM speaker_segments WHERE diarization_run_id = ? ORDER BY start_time", (run_id,)).fetchall()
    conn.close()
    return [dict(row) for row in rows]

def get_segment(segment_id):
    """Segment bilgisini ve bağlı olduğu ses dosyasının yolunu döner."""
    conn = get_connection()
    cur = conn.cursor()
    # Join yaparak ses yolunu da alıyoruz
    row = cur.execute("""
        SELECT s.*, r.file_path 
        FROM speaker_segments s
        JOIN diarization_runs d ON s.diarization_run_id = d.id
        JOIN recordings r ON d.recording_id = r.id
        WHERE s.id = ?
    """, (segment_id,)).fetchone()
    conn.close()
    return dict(row) if row else None

# --- PERSONS (KİŞİLER) İŞLEMLERİ ---

def add_person(full_name, department=None, notes=None):
    conn = get_connection()
    cur = conn.cursor()
    # Önce bu isimde biri var mı bak
    existing = cur.execute("SELECT id FROM persons WHERE full_name = ?", (full_name,)).fetchone()
    if existing:
        conn.close()
        return existing['id']
    
    cur.execute("INSERT OR IGNORE INTO persons (full_name, department, notes) VALUES (?, ?, ?)", (full_name, department, notes))
    person_id = cur.lastrowid
    conn.commit()
    conn.close()
    return person_id

def get_all_persons():
    conn = get_connection()
    cur = conn.cursor()
    rows = cur.execute("SELECT * FROM persons ORDER BY full_name").fetchall()
    conn.close()
    return [dict(row) for row in rows]

def get_person_by_id(person_id):
    conn = get_connection()
    cur = conn.cursor()
    row = cur.execute("SELECT * FROM persons WHERE id = ?", (person_id,)).fetchone()
    conn.close()
    return dict(row) if row else None

# --- VERIFICATION & VOICE SAMPLES ---

def update_segments_by_label(run_id, old_label, person_id, person_name):
    """Bir kayıttaki belirli bir etikete sahip tüm segmentleri bir kişiyle eşleştirir."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        UPDATE speaker_segments 
        SET verified_person_id = ?, speaker_label = ?, verification_status = 'verified'
        WHERE diarization_run_id = ? AND speaker_label = ?
    """, (person_id, person_name, run_id, old_label))
    conn.commit()
    conn.close()

def update_segment_verification(segment_id, person_id, status="verified"):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        UPDATE speaker_segments 
        SET verified_person_id = ?, verification_status = ?
        WHERE id = ?
    """, (person_id, status, segment_id))
    conn.commit()
    conn.close()

def add_person_voice_sample(person_id, segment_id, qdrant_point_id=None, sample_quality="good"):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO person_voice_samples (person_id, segment_id, qdrant_point_id, sample_quality)
        VALUES (?, ?, ?, ?)
    """, (person_id, segment_id, qdrant_point_id, sample_quality))
    sample_id = cur.lastrowid
    conn.commit()
    conn.close()
    return sample_id

def get_latest_run_id(recording_id):
    conn = get_connection()
    cur = conn.cursor()
    row = cur.execute("""
        SELECT id FROM diarization_runs 
        WHERE recording_id = ? 
        ORDER BY id DESC LIMIT 1
    """, (recording_id,)).fetchone()
    conn.close()
    return row['id'] if row else None

# --- AI ANALYSIS (AI ANALİZLERİ) İŞLEMLERİ ---

def save_ai_analysis(recording_id, analysis_type, result_text):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT OR REPLACE INTO ai_analysis (recording_id, analysis_type, result_text)
        VALUES (?, ?, ?)
    """, (recording_id, analysis_type, result_text))
    conn.commit()
    conn.close()

def get_ai_analysis(recording_id, analysis_type):
    conn = get_connection()
    cur = conn.cursor()
    row = cur.execute("""
        SELECT result_text FROM ai_analysis 
        WHERE recording_id = ? AND analysis_type = ?
    """, (recording_id, analysis_type)).fetchone()
    conn.close()
    return row['result_text'] if row else None

def get_analysis_results(recording_id):
    """Bir kayda ait tüm AI analizlerini bir sözlük olarak döndürür."""
    conn = get_connection()
    cur = conn.cursor()
    rows = cur.execute("""
        SELECT analysis_type, result_text FROM ai_analysis 
        WHERE recording_id = ?
    """, (recording_id,)).fetchall()
    conn.close()
    
    return {row['analysis_type']: row['result_text'] for row in rows}
