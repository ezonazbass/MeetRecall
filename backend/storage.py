from db import get_connection

# --- RECORDINGS (KAYITLAR) İŞLEMLERİ ---

def add_recording(file_name, file_path, duration_seconds=None, status="uploaded", audio_hash=None, video_path=None, workspace_id=None):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO recordings (file_name, file_path, duration_seconds, status, audio_hash, video_path, workspace_id)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (file_name, file_path, duration_seconds, status, audio_hash, video_path, workspace_id))
    rec_id = cur.lastrowid
    conn.commit()
    conn.close()
    return rec_id


def update_recording_video_path(recording_id, video_path):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE recordings SET video_path = ? WHERE id = ?", (video_path, recording_id))
    conn.commit()
    conn.close()

def get_recording_by_hash(audio_hash, workspace_id=None):
    """SHA-256 hash değerine göre (departman bazlı) tekrar eden ses yüklemelerini önler."""
    if not audio_hash:
        return None
    conn = get_connection()
    cur = conn.cursor()
    if workspace_id is not None:
        row = cur.execute(
            "SELECT * FROM recordings WHERE audio_hash = ? AND workspace_id = ?",
            (audio_hash, workspace_id),
        ).fetchone()
    else:
        row = cur.execute(
            "SELECT * FROM recordings WHERE audio_hash = ? AND workspace_id IS NULL",
            (audio_hash,),
        ).fetchone()
    conn.close()
    return dict(row) if row else None

def update_recording_step_status(recording_id, transcription_status=None, identification_status=None,
                                  summary_status=None, auto_scan_status=None, status=None):
    """Kayıt için bireysel adım durumlarını (transcription, identification, summary, auto_scan) günceller."""
    conn = get_connection()
    cur = conn.cursor()
    updates = []
    params = []
    if transcription_status is not None:
        updates.append("transcription_status = ?")
        params.append(transcription_status)
    if identification_status is not None:
        updates.append("identification_status = ?")
        params.append(identification_status)
    if summary_status is not None:
        updates.append("summary_status = ?")
        params.append(summary_status)
    if auto_scan_status is not None:
        updates.append("auto_scan_status = ?")
        params.append(auto_scan_status)
    if status is not None:
        updates.append("status = ?")
        params.append(status)
    if updates:
        params.append(recording_id)
        cur.execute(f"UPDATE recordings SET {', '.join(updates)} WHERE id = ?", params)
        conn.commit()
    conn.close()

def update_recording_status(recording_id, status, error_message=None):
    conn = get_connection()
    cur = conn.cursor()
    if error_message is not None:
        cur.execute("UPDATE recordings SET status = ?, error_message = ? WHERE id = ?", (status, error_message, recording_id))
    else:
        cur.execute("UPDATE recordings SET status = ? WHERE id = ?", (status, recording_id))
    conn.commit()
    conn.close()

def get_recording(recording_id):
    conn = get_connection()
    cur = conn.cursor()
    row = cur.execute("SELECT * FROM recordings WHERE id = ?", (recording_id,)).fetchone()
    conn.close()
    return dict(row) if row else None

def get_all_recordings(workspace_id=None):
    conn = get_connection()
    cur = conn.cursor()
    if workspace_id is not None:
        rows = cur.execute(
            "SELECT * FROM recordings WHERE workspace_id = ? ORDER BY created_at DESC",
            (workspace_id,),
        ).fetchall()
    else:
        rows = cur.execute("SELECT * FROM recordings ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(row) for row in rows]

def delete_recording(recording_id, force_delete_qdrant=False):
    """
    Kayıt silme işlemi:
    Veritabanındaki kaydı siler, diskteki ses dosyasını ve transkript JSON'ını temizler.
    force_delete_qdrant=True ise o kayda ait eski vektörleri Qdrant'tan siler.
    """
    import os
    from pathlib import Path
    
    conn = get_connection()
    # Cascading silmelerin tetiklenmesi için foreign key'leri açıyoruz
    conn.execute("PRAGMA foreign_keys = ON;")
    cur = conn.cursor()
    
    # 1. Silinecek kaydın dosya yollarını öğrenmek için bilgileri çek
    row = cur.execute("SELECT file_name, file_path, video_path FROM recordings WHERE id = ?", (recording_id,)).fetchone()
    if not row:
        conn.close()
        return False, "Kayıt bulunamadı."
        
    file_name = row['file_name']
    file_path = row['file_path']
    video_path = row['video_path']
    
    # 2. SQLite veritabanından kaydı sil (diarization_runs, ai_analysis, speaker_segments tabloları otomatik silinir/cascade)
    cur.execute("DELETE FROM recordings WHERE id = ?", (recording_id,))
    conn.commit()
    conn.close()
    
    # 3. Diskteki dosyaları temizle (eğer başka bir kayıt bu dosyayı referans etmiyorsa)
    conn = get_connection()
    other_uses_row = conn.execute("SELECT COUNT(*) FROM recordings WHERE file_path = ?", (file_path,)).fetchone()
    other_uses = other_uses_row[0] if other_uses_row else 0
    conn.close()
    
    if other_uses == 0:
        import time
        # Ses dosyasını silmeyi 5 kez tekrarlı olarak deneriz (Windows dosya kilitlerine karşı dirençli)
        audio_deleted = False
        for attempt in range(5):
            try:
                if os.path.exists(file_path):
                    os.remove(file_path)
                    print(f"[DELETE] Ses dosyası diskten silindi (Deneme {attempt+1}): {file_path}")
                    audio_deleted = True
                    break
            except Exception as e:
                print(f"[DELETE WARNING] Ses dosyası silinirken geçici kilit engeli (Deneme {attempt+1}): {e}")
                time.sleep(0.5)
        
        if not audio_deleted and os.path.exists(file_path):
            print(f"[DELETE ERROR] Ses dosyası tüm denemelere rağmen silinemedi (Dosya kilitli): {file_path}")
            
        # JSON transkript dosyalarını silmeyi deneriz (Windows dosya kilitlerine karşı dirençli)
        try:
            from db import DATA_DIR
            TRANSCRIPT_DIR = DATA_DIR / "raw"
            if file_path:
                file_stem_no_ext = Path(file_path).stem
                potential_json_files = [
                    TRANSCRIPT_DIR / f"{file_stem_no_ext}.json",
                    TRANSCRIPT_DIR / f"{file_stem_no_ext}_result.json",
                    TRANSCRIPT_DIR / f"{file_name}.json",
                    TRANSCRIPT_DIR / f"{recording_id}_result.json",
                ]
                for json_path in potential_json_files:
                    if json_path.exists():
                        for attempt in range(5):
                            try:
                                os.remove(json_path)
                                print(f"[DELETE] Transkript JSON dosyası diskten silindi: {json_path}")
                                break
                            except Exception as json_err:
                                print(f"[DELETE WARNING] JSON silinirken kilit engeli (Deneme {attempt+1}): {json_err}")
                                time.sleep(0.3)
        except Exception as e:
            print(f"[DELETE ERROR] Transkript JSON temizlenirken hata: {e}")

    # 3b. Varsa video dosyasını diskten temizle (başka kayıt referans etmiyorsa)
    if video_path:
        conn = get_connection()
        other_video_row = conn.execute("SELECT COUNT(*) FROM recordings WHERE video_path = ?", (video_path,)).fetchone()
        other_video_uses = other_video_row[0] if other_video_row else 0
        conn.close()

        if other_video_uses == 0:
            import time
            for attempt in range(5):
                try:
                    if os.path.exists(video_path):
                        os.remove(video_path)
                        print(f"[DELETE] Video dosyası diskten silindi (Deneme {attempt+1}): {video_path}")
                        break
                except Exception as v_err:
                    print(f"[DELETE WARNING] Video silinirken kilit engeli (Deneme {attempt+1}): {v_err}")
                    time.sleep(0.5)
            
    # 4. Qdrant referanslarını temizleme kontrolü (Akıllı Yeniden Yükleme Kontrolü)
    if force_delete_qdrant:
        try:
            from vector_service import get_vector_service
            from qdrant_client.http.models import Filter, FieldCondition, MatchValue
            service = get_vector_service()
            service.client.delete(
                collection_name=service.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="recording_id",
                            match=MatchValue(value=recording_id)
                        )
                    ]
                )
            )
            print(f"[DELETE] Yeniden yukleme nedeniyle Qdrant'tan recording_id={recording_id} olan eski ses izleri silindi.")
        except Exception as e:
            print(f"[DELETE WARNING] Qdrant'tan eski referanslar silinirken hata: {e}")
    else:
        print(f"[DELETE] Vektörlerin kalıcılığı gereği Qdrant'taki recording_id={recording_id} olan ses izleri silinmedi (Qdrant'ta tutuldu).")
        
    return True, "Kayıt başarıyla silindi."


# --- DIARIZATION RUNS (ANALİZLER) İŞLEMLERİ ---

def add_diarization_run(recording_id, model_name="whisper-x", model_version="v3", language="tr", is_active=1):
    conn = get_connection()
    cur = conn.cursor()
    # Yeni run eklenince önceki run'ların is_active = 0 yapılır
    cur.execute("UPDATE diarization_runs SET is_active = 0 WHERE recording_id = ?", (recording_id,))
    cur.execute("""
        INSERT INTO diarization_runs (recording_id, model_name, model_version, language, is_active)
        VALUES (?, ?, ?, ?, ?)
    """, (recording_id, model_name, model_version, language, is_active))
    run_id = cur.lastrowid
    conn.commit()
    conn.close()
    return run_id

def set_active_diarization_run(recording_id, run_id):
    """Belirli bir diarization run'ı aktif olarak işaretler, diğerlerini pasif yapar."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE diarization_runs SET is_active = 0 WHERE recording_id = ?", (recording_id,))
    cur.execute("UPDATE diarization_runs SET is_active = 1 WHERE id = ? AND recording_id = ?", (run_id, recording_id))
    conn.commit()
    conn.close()

def get_diarization_runs_by_recording(recording_id):
    """Bir kayıt için tüm diarization run'larını döner."""
    conn = get_connection()
    cur = conn.cursor()
    rows = cur.execute("""
        SELECT id, recording_id, model_name, model_version, language, is_active, created_at,
               (SELECT COUNT(*) FROM speaker_segments WHERE diarization_run_id = diarization_runs.id) as segment_count
        FROM diarization_runs
        WHERE recording_id = ?
        ORDER BY id DESC
    """, (recording_id,)).fetchall()
    conn.close()
    return [dict(row) for row in rows]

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
    query = """
        SELECT s.*,
               p1.full_name as verified_person_name,
               p2.full_name as auto_person_name,
               p3.full_name as second_candidate_person_name,
               r.file_path
        FROM speaker_segments s
        JOIN diarization_runs d ON s.diarization_run_id = d.id
        JOIN recordings r ON d.recording_id = r.id
        LEFT JOIN persons p1 ON s.verified_person_id = p1.id
        LEFT JOIN persons p2 ON s.auto_person_id = p2.id
        LEFT JOIN persons p3 ON s.second_candidate_person_id = p3.id
        WHERE s.diarization_run_id = ?
        ORDER BY s.start_time
    """
    rows = cur.execute(query, (run_id,)).fetchall()
    conn.close()
    return [dict(row) for row in rows]

def get_segment(segment_id):
    """Segment bilgisini ve bağlı olduğu ses dosyasının yolunu döner."""
    conn = get_connection()
    cur = conn.cursor()
    # Join yaparak ses yolunu da alıyoruz
    row = cur.execute("""
        SELECT s.*, r.file_path, d.recording_id 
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

def update_segments_by_label(run_id, old_label, person_id, person_name, score=1.0):
    """Bir kayıttaki belirli bir etikete sahip tüm segmentleri otomatik öneri (auto_matched) olarak işaretler."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        UPDATE speaker_segments 
        SET auto_person_id = ?, auto_match_score = ?, verification_status = 'auto_matched', verified_person_id = NULL
        WHERE diarization_run_id = ? AND speaker_label = ? AND (verified_person_id IS NULL OR verification_status != 'verified')
    """, (person_id, score, run_id, old_label))
    conn.commit()
    conn.close()

def update_segments_by_label_manual(run_id, old_label, person_id, person_name=None):
    """Bir kayıttaki belirli bir etikete sahip tüm segmentleri manuel doğrulanmış (verified) olarak işaretler."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        UPDATE speaker_segments
        SET verified_person_id = ?, verification_status = 'verified'
        WHERE diarization_run_id = ? AND speaker_label = ?
    """, (person_id, run_id, old_label))
    conn.commit()
    conn.close()

def suggest_segments_by_label(run_id, speaker_label, person_id, exclude_segment_id):
    """Tıklanan segment dışındaki aynı label'daki completed/atanmamış segmentleri auto_matched olarak önerir."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        UPDATE speaker_segments
        SET auto_person_id = ?, auto_match_score = 1.0, verification_status = 'auto_matched'
        WHERE diarization_run_id = ? AND speaker_label = ? AND id != ?
        AND verified_person_id IS NULL
        AND (verification_status IN ('completed', 'Unknown') OR verification_status IS NULL)
    """, (person_id, run_id, speaker_label, exclude_segment_id))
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
    # Önce aktif run'ı bul, yoksa en yenisini döndür
    row = cur.execute("""
        SELECT id FROM diarization_runs
        WHERE recording_id = ? AND is_active = 1
        ORDER BY id DESC LIMIT 1
    """, (recording_id,)).fetchone()
    if not row:
        row = cur.execute("""
            SELECT id FROM diarization_runs
            WHERE recording_id = ?
            ORDER BY id DESC LIMIT 1
        """, (recording_id,)).fetchone()
    conn.close()
    return row['id'] if row else None

# --- KONUŞMACI ONAYLAMA & DÜZENLEME & OTOMATİK EŞLEŞTİRME ---

def update_segment_auto_match(segment_id, person_id, score, status):
    """Otomatik tarama (Auto-Scan) sonucunda bir segmentin eşleşme verilerini günceller."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        UPDATE speaker_segments
        SET auto_person_id = ?, auto_match_score = ?, verification_status = ?
        WHERE id = ?
    """, (person_id, score, status, segment_id))
    conn.commit()
    conn.close()

def update_segment_ambiguous_match(segment_id, person_id, score, second_person_id, second_score):
    """İki farklı adayın da eşik üstü çıktığı, aralarındaki farkın az olduğu durumda segmenti 'ambiguous' işaretler."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        UPDATE speaker_segments
        SET auto_person_id = ?, auto_match_score = ?,
            second_candidate_person_id = ?, second_candidate_score = ?,
            verification_status = 'ambiguous'
        WHERE id = ?
    """, (person_id, score, second_person_id, second_score, segment_id))
    conn.commit()
    conn.close()

def get_active_voice_samples_by_segment(segment_id):
    """Bu segmente ait, hâlâ aktif olan ses referans kayıtlarını döner (normalde 0 ya da 1 tane olur)."""
    conn = get_connection()
    cur = conn.cursor()
    rows = cur.execute(
        "SELECT * FROM person_voice_samples WHERE segment_id = ? AND is_active = 1",
        (segment_id,)
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]

def deactivate_voice_sample(sample_id):
    """Bir ses referans kaydını pasif yapar (Qdrant'taki gerçek nokta ayrıca silinmelidir)."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE person_voice_samples SET is_active = 0 WHERE id = ?", (sample_id,))
    conn.commit()
    conn.close()

def confirm_segments_by_label_and_person(run_id, speaker_label, person_id):
    """
    Aynı run + aynı etikette olup, BAĞIMSIZ OLARAK ZATEN aynı kişiye
    (auto_person_id = person_id) otomatik eşleşmiş (auto_matched) segmentleri
    topluca doğrular. Farklı kişiye eşleşmiş, belirsiz (ambiguous) veya hiç
    taranmamış segmentlere dokunmaz. Doğrulanan segment ID'lerini döner
    (her biri için ayrıca Qdrant referansı eklenebilsin diye).
    """
    conn = get_connection()
    cur = conn.cursor()
    rows = cur.execute("""
        SELECT id FROM speaker_segments
        WHERE diarization_run_id = ? AND speaker_label = ?
          AND verification_status = 'auto_matched' AND auto_person_id = ?
    """, (run_id, speaker_label, person_id)).fetchall()
    segment_ids = [row['id'] for row in rows]

    if segment_ids:
        cur.execute("""
            UPDATE speaker_segments
            SET verified_person_id = ?, verification_status = 'verified'
            WHERE diarization_run_id = ? AND speaker_label = ?
              AND verification_status = 'auto_matched' AND auto_person_id = ?
        """, (person_id, run_id, speaker_label, person_id))
        conn.commit()

    conn.close()
    return segment_ids

def confirm_segment(segment_id):
    """Otomatik eşleşen konuşmacıyı onaylar (verified_person_id güncellenir)."""
    conn = get_connection()
    cur = conn.cursor()
    
    # 1. Otomatik eşleşen kişi ID'sini al
    seg = cur.execute("SELECT auto_person_id FROM speaker_segments WHERE id = ?", (segment_id,)).fetchone()
    if not seg or not seg['auto_person_id']:
        conn.close()
        return False, "Segment veya otomatik eşleşen kişi bulunamadı."
        
    person_id = seg['auto_person_id']
    
    # 2. Kişinin varlığını kontrol et
    person = cur.execute("SELECT full_name FROM persons WHERE id = ?", (person_id,)).fetchone()
    if not person:
        conn.close()
        return False, "Eşleşen kişi bulunamadı."
        
    # 3. Segmenti onayla (speaker_label orijinal haliyle kalır)
    cur.execute("""
        UPDATE speaker_segments 
        SET verified_person_id = ?, verification_status = 'verified'
        WHERE id = ?
    """, (person_id, segment_id))
    conn.commit()
    conn.close()
    return True, person_id

def edit_segment_person(segment_id, person_id):
    """Bir segmentin konuşmacısını manuel olarak değiştirir ve doğrular."""
    conn = get_connection()
    cur = conn.cursor()
    
    # 1. Kişinin varlığını kontrol et
    person = cur.execute("SELECT full_name FROM persons WHERE id = ?", (person_id,)).fetchone()
    if not person:
        conn.close()
        return False, "Seçilen kişi bulunamadı."
        
    # 2. Segmenti yeni kişi ve 'verified' olarak güncelle (speaker_label orijinal haliyle kalır)
    cur.execute("""
        UPDATE speaker_segments 
        SET verified_person_id = ?, verification_status = 'verified'
        WHERE id = ?
    """, (person_id, segment_id))
    conn.commit()
    conn.close()
    return True, person_id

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

def delete_person(person_id):
    """
    Belirtilen kişiyi sistemden tamamen siler:
    1. SQLite persons tablosundan kaydı kaldırır.
    2. SQLite person_voice_samples tablosundaki o kişiye ait referans örneklerini siler.
    3. SQLite speaker_segments tablosundaki o kişiye ait atamaları 'Bilinmeyen' durumuna sıfırlar.
    4. Qdrant'tan o kişiye ait tüm ses parmak izlerini (vektörleri) temizler.
    """
    # 1. Qdrant'taki ses vektörlerini temizle
    try:
        from vector_service import get_vector_service
        service = get_vector_service()
        service.delete_speaker_vectors(person_id)
        print(f"[DELETE PERSON] Qdrant'tan person_id={person_id} olan tüm vektörler silindi.")
    except Exception as e:
        print(f"[DELETE PERSON WARNING] Qdrant'tan vektörler silinirken hata: {e}")

    conn = get_connection()
    # Foreign key'ler için pragma
    conn.execute("PRAGMA foreign_keys = ON;")
    cur = conn.cursor()

    try:
        # 2. SQLite speaker_segments tablosundaki doğrulanmış atamaları sıfırla
        # verified_person_id = NULL, verification_status = 'Unknown', speaker_label = 'Bilinmeyen' yaparız.
        # auto_person_id ve auto_match_score alanlarını da temizleriz.
        cur.execute("""
            UPDATE speaker_segments 
            SET verified_person_id = NULL, 
                verification_status = 'Unknown', 
                auto_person_id = NULL,
                auto_match_score = NULL
            WHERE verified_person_id = ? OR auto_person_id = ?
        """, (person_id, person_id))

        # 3. SQLite person_voice_samples tablosundaki örnekleri temizle
        cur.execute("DELETE FROM person_voice_samples WHERE person_id = ?", (person_id,))

        # 4. SQLite persons tablosundan kişiyi sil
        cur.execute("DELETE FROM persons WHERE id = ?", (person_id,))
        
        conn.commit()
        print(f"[DELETE PERSON] SQLite veritabanından person_id={person_id} başarıyla silindi.")
        return True, "Kişi başarıyla silindi."
    except Exception as db_err:
        conn.rollback()
        print(f"[DELETE PERSON ERROR] SQLite silme hatası: {db_err}")
        return False, str(db_err)
    finally:
        conn.close()


# --- SEGMENT TRANSLATIONS (ÇEVİRİ ÖNBELLEĞİ) ---

def get_translations_by_run(run_id, target_lang):
    """Belirli bir diarization run ve hedef dil için önbellekteki çevirileri {segment_id: text} olarak döner."""
    conn = get_connection()
    cur = conn.cursor()
    rows = cur.execute("""
        SELECT t.segment_id, t.translated_text
        FROM segment_translations t
        JOIN speaker_segments s ON s.id = t.segment_id
        WHERE s.diarization_run_id = ? AND t.target_lang = ?
    """, (run_id, target_lang)).fetchall()
    conn.close()
    return {row['segment_id']: row['translated_text'] for row in rows}


def save_segment_translations(translations, target_lang):
    """[(segment_id, translated_text), ...] listesini veritabanına toplu kaydeder/günceller."""
    if not translations:
        return
    conn = get_connection()
    cur = conn.cursor()
    cur.executemany("""
        INSERT INTO segment_translations (segment_id, target_lang, translated_text)
        VALUES (?, ?, ?)
        ON CONFLICT(segment_id, target_lang) DO UPDATE SET
            translated_text = excluded.translated_text,
            created_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
    """, [(seg_id, target_lang, text) for seg_id, text in translations])
    conn.commit()
    conn.close()


def get_available_translation_langs(run_id):
    """Bir diarization run için daha önce çevrilmiş (cache'te hazır) dil kodlarını döner."""
    conn = get_connection()
    cur = conn.cursor()
    rows = cur.execute("""
        SELECT DISTINCT t.target_lang
        FROM segment_translations t
        JOIN speaker_segments s ON s.id = t.segment_id
        WHERE s.diarization_run_id = ?
        ORDER BY t.target_lang
    """, (run_id,)).fetchall()
    conn.close()
    return [row['target_lang'] for row in rows]


# --- WORKSPACES / KURUMSAL DEPARTMAN ORTAMLARI ---

def _hydrate_workspace(cur, row):
    ws = dict(row)
    ws["allow_export"] = bool(ws.get("allow_export", 1))
    ws["manager_sees_transcript"] = bool(
        1 if ws.get("manager_sees_transcript") is None else ws.get("manager_sees_transcript")
    )
    ws["content_visibility"] = ws.get("content_visibility") or "attended_only"
    ws["meeting_source"] = ws.get("meeting_source") or "meetrecall_transcript"
    members = cur.execute("""
        SELECT id, employee_id, full_name, email, role, created_at
        FROM workspace_members
        WHERE workspace_id = ?
        ORDER BY CASE
            WHEN role IN ('manager', 'admin') THEN 0
            WHEN role = 'team_lead' THEN 1
            ELSE 2
        END, full_name ASC
    """, (ws["id"],)).fetchall()
    ws["members"] = [dict(m) for m in members]
    rec_cnt_row = cur.execute(
        "SELECT COUNT(*) as cnt FROM recordings WHERE workspace_id = ?",
        (ws["id"],),
    ).fetchone()
    ws["recording_count"] = rec_cnt_row["cnt"] if rec_cnt_row else 0
    return ws


def get_all_workspaces():
    conn = get_connection()
    cur = conn.cursor()
    rows = cur.execute("SELECT * FROM workspaces ORDER BY created_at DESC, id DESC").fetchall()
    result = [_hydrate_workspace(cur, r) for r in rows]
    conn.close()
    return result


def get_workspace(workspace_id):
    conn = get_connection()
    cur = conn.cursor()
    row = cur.execute("SELECT * FROM workspaces WHERE id = ?", (workspace_id,)).fetchone()
    if not row:
        conn.close()
        return None
    ws = _hydrate_workspace(cur, row)
    conn.close()
    return ws


def create_workspace(
    name,
    code,
    source_type="manual",
    watch_folder_path=None,
    ai_mode="local",
    default_language="tr",
    allow_export=True,
    members=None,
):
    conn = get_connection()
    conn.execute("PRAGMA foreign_keys = ON;")
    cur = conn.cursor()
    try:
        cur.execute("""
            INSERT INTO workspaces (
                name, code, source_type, watch_folder_path,
                ai_mode, default_language, allow_export
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            name,
            code,
            source_type,
            watch_folder_path if source_type == "auto_folder" else None,
            ai_mode,
            default_language,
            1 if allow_export else 0,
        ))
        ws_id = cur.lastrowid

        for m in (members or []):
            full_name = (m.get("full_name") or "").strip()
            if not full_name:
                continue
            email = (m.get("email") or "").strip() or None
            role = m.get("role") if m.get("role") in ("admin", "member") else "member"
            cur.execute("""
                INSERT INTO workspace_members (workspace_id, full_name, email, role)
                VALUES (?, ?, ?, ?)
            """, (ws_id, full_name, email, role))

        conn.commit()
        ws = _hydrate_workspace(cur, cur.execute("SELECT * FROM workspaces WHERE id = ?", (ws_id,)).fetchone())
        return ws
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def update_workspace(
    workspace_id,
    name,
    code,
    source_type="manual",
    watch_folder_path=None,
    ai_mode="local",
    default_language="tr",
    allow_export=True,
    members=None,
):
    conn = get_connection()
    conn.execute("PRAGMA foreign_keys = ON;")
    cur = conn.cursor()
    try:
        existing = cur.execute("SELECT id FROM workspaces WHERE id = ?", (workspace_id,)).fetchone()
        if not existing:
            return None

        cur.execute("""
            UPDATE workspaces
            SET name = ?, code = ?, source_type = ?, watch_folder_path = ?,
                ai_mode = ?, default_language = ?, allow_export = ?
            WHERE id = ?
        """, (
            name,
            code,
            source_type,
            watch_folder_path if source_type == "auto_folder" else None,
            ai_mode,
            default_language,
            1 if allow_export else 0,
            workspace_id,
        ))

        cur.execute("DELETE FROM workspace_members WHERE workspace_id = ?", (workspace_id,))
        for m in (members or []):
            full_name = (m.get("full_name") or "").strip()
            if not full_name:
                continue
            email = (m.get("email") or "").strip() or None
            role = m.get("role") if m.get("role") in ("admin", "member") else "member"
            cur.execute("""
                INSERT INTO workspace_members (workspace_id, full_name, email, role)
                VALUES (?, ?, ?, ?)
            """, (workspace_id, full_name, email, role))

        conn.commit()
        ws = _hydrate_workspace(cur, cur.execute("SELECT * FROM workspaces WHERE id = ?", (workspace_id,)).fetchone())
        return ws
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def delete_workspace(workspace_id):
    conn = get_connection()
    conn.execute("PRAGMA foreign_keys = ON;")
    cur = conn.cursor()
    cur.execute("DELETE FROM workspaces WHERE id = ?", (workspace_id,))
    deleted = cur.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


# --- KURUMSAL ÇALIŞAN DİZİNİ & 6 ADIMLI KURULUM SİHİRBAZI ---

def hash_employee_password(raw_password: str) -> str:
    import hashlib
    return hashlib.sha256((raw_password or "").encode("utf-8")).hexdigest()


def _sanitize_employee(row):
    if not row:
        return None
    d = dict(row)
    d.pop("password_hash", None)
    d["is_manager"] = bool(d.get("is_manager", 0))
    return d


def get_employee_by_id(employee_id: str):
    if not employee_id:
        return None
    conn = get_connection()
    cur = conn.cursor()
    row = cur.execute(
        "SELECT * FROM company_employees WHERE UPPER(employee_id) = UPPER(?)",
        (employee_id.strip(),),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def authenticate_employee(employee_id: str, password: str):
    """
    Çalışan ID + şifre doğrular.
    (employee_dict | None, error_code | None) döner.
    error_code: 'not_found' | 'invalid_password' | None
    """
    raw = get_employee_by_id(employee_id)
    if not raw:
        return None, "not_found"
    if raw["password_hash"] != hash_employee_password(password):
        return None, "invalid_password"
    return _sanitize_employee(raw), None


def get_employees_by_department(department_name: str):
    conn = get_connection()
    cur = conn.cursor()
    rows = cur.execute("""
        SELECT * FROM company_employees
        WHERE department_name = ?
        ORDER BY is_manager DESC, full_name ASC
    """, (department_name,)).fetchall()
    conn.close()
    return [_sanitize_employee(r) for r in rows]


def get_all_company_employees():
    conn = get_connection()
    cur = conn.cursor()
    rows = cur.execute("""
        SELECT * FROM company_employees
        ORDER BY department_name ASC, is_manager DESC, full_name ASC
    """).fetchall()
    conn.close()
    return [_sanitize_employee(r) for r in rows]


def get_workspace_by_department_name(department_name: str):
    conn = get_connection()
    cur = conn.cursor()
    row = cur.execute(
        "SELECT * FROM workspaces WHERE LOWER(name) = LOWER(?)",
        ((department_name or "").strip(),),
    ).fetchone()
    if not row:
        conn.close()
        return None
    ws = _hydrate_workspace(cur, row)
    conn.close()
    return ws


def get_workspace_by_employee_id(employee_id: str):
    """Çalışan kendi ID'siyle giriş yaptığında bağlı olduğu departman ortamını bulur."""
    emp_id = (employee_id or "").strip().upper()
    if not emp_id:
        return None
    conn = get_connection()
    cur = conn.cursor()
    row = cur.execute("""
        SELECT w.*
        FROM workspaces w
        LEFT JOIN workspace_members m ON m.workspace_id = w.id
        WHERE UPPER(COALESCE(w.manager_employee_id, '')) = ?
           OR UPPER(COALESCE(m.employee_id, '')) = ?
        LIMIT 1
    """, (emp_id, emp_id)).fetchone()
    if not row:
        conn.close()
        return None
    ws = _hydrate_workspace(cur, row)
    conn.close()
    return ws


def get_setup_draft(manager_employee_id: str):
    import json
    conn = get_connection()
    cur = conn.cursor()
    row = cur.execute(
        "SELECT * FROM workspace_setup_drafts WHERE UPPER(manager_employee_id) = UPPER(?)",
        ((manager_employee_id or "").strip(),),
    ).fetchone()
    conn.close()
    if not row:
        return None
    d = dict(row)
    try:
        d["draft_data"] = json.loads(d.pop("draft_json") or "{}")
    except Exception:
        d["draft_data"] = {}
    return d


def save_setup_draft(manager_employee_id: str, department_name: str, current_step: int, draft_data: dict):
    import json
    conn = get_connection()
    cur = conn.cursor()
    payload = json.dumps(draft_data or {}, ensure_ascii=False)
    cur.execute("""
        INSERT INTO workspace_setup_drafts (manager_employee_id, department_name, current_step, draft_json)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(manager_employee_id) DO UPDATE SET
            department_name = excluded.department_name,
            current_step = excluded.current_step,
            draft_json = excluded.draft_json,
            updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
    """, (manager_employee_id.strip().upper(), department_name, int(current_step), payload))
    conn.commit()
    conn.close()


def delete_setup_draft(manager_employee_id: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "DELETE FROM workspace_setup_drafts WHERE UPPER(manager_employee_id) = UPPER(?)",
        ((manager_employee_id or "").strip(),),
    )
    conn.commit()
    conn.close()


def create_wizard_workspace(
    department_name: str,
    department_code: str,
    manager_employee_id: str,
    manager_name: str,
    description: str = None,
    parent_unit: str = None,
    content_visibility: str = "attended_only",
    manager_sees_transcript: bool = True,
    meeting_source: str = "meetrecall_transcript",
    members: list = None,
):
    """6 adımlı kurulum sihirbazının sonunda departman ortamını oluşturur ve taslağı temizler."""
    conn = get_connection()
    conn.execute("PRAGMA foreign_keys = ON;")
    cur = conn.cursor()
    try:
        # Benzersiz sistem kodu üret (çakışma olursa sayısal son ek ekle)
        base_code = (department_code or "DEP-01").strip().upper()
        final_code = base_code
        suffix = 2
        while cur.execute("SELECT 1 FROM workspaces WHERE code = ?", (final_code,)).fetchone():
            final_code = f"{base_code}-{suffix}"
            suffix += 1

        cur.execute("""
            INSERT INTO workspaces (
                name, code, description, parent_unit,
                manager_employee_id, manager_name,
                content_visibility, manager_sees_transcript, meeting_source,
                source_type, ai_mode, default_language, allow_export
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'manual', 'local', 'tr', 1)
        """, (
            department_name,
            final_code,
            (description or "").strip() or None,
            (parent_unit or "").strip() or None,
            manager_employee_id.strip().upper(),
            manager_name.strip(),
            content_visibility if content_visibility in ("attended_only", "all_department") else "attended_only",
            1 if manager_sees_transcript else 0,
            meeting_source or "meetrecall_transcript",
        ))
        ws_id = cur.lastrowid

        valid_roles = {"manager", "team_lead", "employee", "admin", "member"}
        seen_emp_ids = set()
        for m in (members or []):
            full_name = (m.get("full_name") or "").strip()
            if not full_name:
                continue
            emp_id = (m.get("employee_id") or "").strip().upper() or None
            if emp_id:
                if emp_id in seen_emp_ids:
                    continue
                seen_emp_ids.add(emp_id)
            email = (m.get("email") or "").strip() or None
            role = m.get("role") if m.get("role") in valid_roles else "employee"
            cur.execute("""
                INSERT INTO workspace_members (workspace_id, employee_id, full_name, email, role)
                VALUES (?, ?, ?, ?, ?)
            """, (ws_id, emp_id, full_name, email, role))

        # Sihirbaz taslağını sil
        cur.execute(
            "DELETE FROM workspace_setup_drafts WHERE UPPER(manager_employee_id) = UPPER(?)",
            (manager_employee_id.strip(),),
        )

        conn.commit()
        ws = _hydrate_workspace(cur, cur.execute("SELECT * FROM workspaces WHERE id = ?", (ws_id,)).fetchone())
        return ws
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def update_wizard_workspace_settings(
    workspace_id: int,
    description: str = None,
    parent_unit: str = None,
    content_visibility: str = "attended_only",
    manager_sees_transcript: bool = True,
    meeting_source: str = "meetrecall_transcript",
    allow_export: bool = True,
    members: list = None,
):
    """Kurulum sonrası Ortam Ayarları sayfasından departman bilgilerini günceller."""
    conn = get_connection()
    conn.execute("PRAGMA foreign_keys = ON;")
    cur = conn.cursor()
    try:
        existing = cur.execute("SELECT * FROM workspaces WHERE id = ?", (workspace_id,)).fetchone()
        if not existing:
            return None

        cur.execute("""
            UPDATE workspaces
            SET description = ?,
                parent_unit = ?,
                content_visibility = ?,
                manager_sees_transcript = ?,
                meeting_source = ?,
                allow_export = ?
            WHERE id = ?
        """, (
            (description or "").strip() or None,
            (parent_unit or "").strip() or None,
            content_visibility if content_visibility in ("attended_only", "all_department") else "attended_only",
            1 if manager_sees_transcript else 0,
            meeting_source or "meetrecall_transcript",
            1 if allow_export else 0,
            workspace_id,
        ))

        if members is not None:
            valid_roles = {"manager", "team_lead", "employee", "admin", "member"}
            cur.execute("DELETE FROM workspace_members WHERE workspace_id = ?", (workspace_id,))
            for m in members:
                full_name = (m.get("full_name") or "").strip()
                if not full_name:
                    continue
                emp_id = (m.get("employee_id") or "").strip().upper() or None
                email = (m.get("email") or "").strip() or None
                role = m.get("role") if m.get("role") in valid_roles else "employee"
                cur.execute("""
                    INSERT INTO workspace_members (workspace_id, employee_id, full_name, email, role)
                    VALUES (?, ?, ?, ?, ?)
                """, (workspace_id, emp_id, full_name, email, role))

        conn.commit()
        ws = _hydrate_workspace(cur, cur.execute("SELECT * FROM workspaces WHERE id = ?", (workspace_id,)).fetchone())
        return ws
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# --- DEPARTMAN ANA EKRANI (MÜDÜR & ÇALIŞAN ÖZETİ, PANO VE HAFIZA ARAMASI) ---

def _extract_markdown_bullets(text: str, max_items: int = 8) -> list:
    """AI analiz çıktısından temiz madde listesi çıkarır."""
    import re
    if not text:
        return []
    items = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Madde işareti veya numaralı liste satırlarını yakala
        m = re.match(r"^(?:[-*•]+|\d+[.)])\s+(.*)$", line)
        if m:
            cleaned = m.group(1).strip()
        else:
            continue
        # Markdown bold/italic işaretlerini sadeleştir
        cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned)
        cleaned = re.sub(r"`(.*?)`", r"\1", cleaned).strip()
        low = cleaned.lower()
        if len(cleaned) < 8:
            continue
        if any(skip in low for skip in ("tespit edilmedi", "belirtilmemiştir", "bulunmamaktadır", "yer almamaktadır")):
            continue
        items.append(cleaned)
        if len(items) >= max_items:
            break
    return items


def _clean_summary_preview(text: str, max_len: int = 190) -> str:
    import re
    if not text:
        return ""
    lines = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        s = re.sub(r"^(?:[-*•]+|\d+[.)])\s+", "", s)
        s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
        s = re.sub(r"`(.*?)`", r"\1", s)
        if len(s) >= 10:
            lines.append(s)
        if sum(len(x) for x in lines) >= max_len:
            break
    joined = " ".join(lines).strip()
    if len(joined) > max_len:
        return joined[: max_len - 1].rstrip() + "…"
    return joined


def _sync_ai_board_items_for_workspace(cur, workspace_id: int, recordings_map: dict):
    """Departman toplantılarındaki AI analiz maddelerini workspace_action_items tablosuna idempotent eşitler."""
    import hashlib
    type_map = {
        "actions": "action",
        "decisions": "decision",
        "risk_assessment": "risk",
    }
    rec_ids = list(recordings_map.keys())
    if not rec_ids:
        return
    placeholders = ",".join("?" for _ in rec_ids)
    rows = cur.execute(
        f"""
        SELECT recording_id, analysis_type, result_text
        FROM ai_analysis
        WHERE recording_id IN ({placeholders})
          AND analysis_type IN ('actions', 'decisions', 'risk_assessment')
        """,
        rec_ids,
    ).fetchall()

    for r in rows:
        item_type = type_map.get(r["analysis_type"])
        if not item_type:
            continue
        bullets = _extract_markdown_bullets(r["result_text"], max_items=6)
        for idx, bullet in enumerate(bullets):
            raw_key = f"ai:{r['recording_id']}:{item_type}:{idx}:{bullet[:60]}"
            item_key = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:24]
            cur.execute(
                """
                INSERT OR IGNORE INTO workspace_action_items
                    (workspace_id, recording_id, item_key, item_type, content, owner_name, is_completed)
                VALUES (?, ?, ?, ?, ?, NULL, 0)
                """,
                (workspace_id, r["recording_id"], item_key, item_type, bullet),
            )


def get_workspace_overview(workspace_id: int):
    """Müdür ve Çalışan Ana Ekranı için zenginleştirilmiş departman özeti döner."""
    conn = get_connection()
    cur = conn.cursor()

    ws_row = cur.execute("SELECT * FROM workspaces WHERE id = ?", (workspace_id,)).fetchone()
    if not ws_row:
        conn.close()
        return None
    ws = _hydrate_workspace(cur, ws_row)

    # 1. Departmana ait kayıtlar
    rec_rows = cur.execute(
        """
        SELECT id, file_name, duration_seconds, status, transcription_status,
               identification_status, summary_status, video_path, created_at
        FROM recordings
        WHERE workspace_id = ?
        ORDER BY created_at DESC, id DESC
        """,
        (workspace_id,),
    ).fetchall()

    recordings_map = {r["id"]: dict(r) for r in rec_rows}

    # AI analiz maddelerini panoya senkronize et
    _sync_ai_board_items_for_workspace(cur, workspace_id, recordings_map)
    conn.commit()

    # 2. Her kayıt için özet önizleme, karar/aksiyon/risk sayıları ve katılımcılar
    analyses_by_rec = {}
    if recordings_map:
        placeholders = ",".join("?" for _ in recordings_map)
        a_rows = cur.execute(
            f"SELECT recording_id, analysis_type, result_text FROM ai_analysis WHERE recording_id IN ({placeholders})",
            list(recordings_map.keys()),
        ).fetchall()
        for a in a_rows:
            analyses_by_rec.setdefault(a["recording_id"], {})[a["analysis_type"]] = a["result_text"]

    # Ses profilleri (persons + aktif örnek sayısı)
    voice_rows = cur.execute(
        """
        SELECT p.id, p.full_name, COUNT(v.id) as sample_count
        FROM persons p
        LEFT JOIN person_voice_samples v ON v.person_id = p.id AND v.is_active = 1
        GROUP BY p.id
        """
    ).fetchall()
    voice_by_name = {
        (r["full_name"] or "").strip().lower(): {
            "person_id": r["id"],
            "has_voice_profile": (r["sample_count"] or 0) > 0,
            "sample_count": r["sample_count"] or 0,
        }
        for r in voice_rows
    }

    enriched_meetings = []
    person_meeting_counts = {}
    total_duration_sec = 0.0
    total_unidentified = 0

    for rec_id, rec in recordings_map.items():
        dur = float(rec.get("duration_seconds") or 0.0)
        total_duration_sec += dur

        # Aktif (veya son) diarization run
        run_row = cur.execute(
            """
            SELECT id FROM diarization_runs
            WHERE recording_id = ?
            ORDER BY is_active DESC, id DESC
            LIMIT 1
            """,
            (rec_id,),
        ).fetchone()

        participants = []
        unidentified_in_rec = 0
        if run_row:
            run_id = run_row["id"]
            p_rows = cur.execute(
                """
                SELECT DISTINCT COALESCE(vp.full_name, ap.full_name) as person_name
                FROM speaker_segments s
                LEFT JOIN persons vp ON s.verified_person_id = vp.id
                LEFT JOIN persons ap ON s.auto_person_id = ap.id
                WHERE s.diarization_run_id = ?
                  AND (vp.full_name IS NOT NULL OR ap.full_name IS NOT NULL)
                """,
                (run_id,),
            ).fetchall()
            participants = [r["person_name"] for r in p_rows if r["person_name"]]
            for pname in participants:
                key = pname.strip().lower()
                person_meeting_counts[key] = person_meeting_counts.get(key, 0) + 1

            u_row = cur.execute(
                """
                SELECT COUNT(DISTINCT speaker_label) as cnt
                FROM speaker_segments
                WHERE diarization_run_id = ?
                  AND verified_person_id IS NULL
                  AND auto_person_id IS NULL
                  AND (speaker_label LIKE '%Bilinmeyen%' OR speaker_label LIKE 'SPEAKER_%')
                """,
                (run_id,),
            ).fetchone()
            unidentified_in_rec = u_row["cnt"] if u_row else 0
            total_unidentified += unidentified_in_rec

        rec_analyses = analyses_by_rec.get(rec_id, {})
        summary_preview = _clean_summary_preview(rec_analyses.get("summary_general", ""))
        counts = {
            "decisions": len(_extract_markdown_bullets(rec_analyses.get("decisions", ""))),
            "actions": len(_extract_markdown_bullets(rec_analyses.get("actions", ""))),
            "risks": len(_extract_markdown_bullets(rec_analyses.get("risk_assessment", ""))),
        }

        enriched_meetings.append({
            "id": rec_id,
            "file_name": rec["file_name"],
            "duration_seconds": dur,
            "status": rec["status"],
            "summary_status": rec["summary_status"],
            "has_video": bool(rec.get("video_path")),
            "created_at": rec["created_at"],
            "participants": participants,
            "unidentified_speakers": unidentified_in_rec,
            "summary_preview": summary_preview,
            "counts": counts,
            "analyses": rec_analyses,
        })

    # 3. Departman Aksiyon / Karar / Risk Panosu
    board_rows = cur.execute(
        """
        SELECT b.id, b.workspace_id, b.recording_id, b.item_type, b.content,
               b.owner_name, b.is_completed, b.created_at, r.file_name as recording_name
        FROM workspace_action_items b
        LEFT JOIN recordings r ON b.recording_id = r.id
        WHERE b.workspace_id = ?
        ORDER BY b.is_completed ASC, b.created_at DESC, b.id DESC
        """,
        (workspace_id,),
    ).fetchall()

    board_items = [
        {
            "id": r["id"],
            "workspace_id": r["workspace_id"],
            "recording_id": r["recording_id"],
            "recording_name": r["recording_name"],
            "item_type": r["item_type"],
            "content": r["content"],
            "owner_name": r["owner_name"],
            "is_completed": bool(r["is_completed"]),
            "created_at": r["created_at"],
        }
        for r in board_rows
    ]

    actions_list = [x for x in board_items if x["item_type"] == "action"]
    decisions_list = [x for x in board_items if x["item_type"] == "decision"]
    risks_list = [x for x in board_items if x["item_type"] == "risk"]

    # 4. Ekip Ses Durumu & Toplantı Katılımı
    team_status = []
    for m in (ws.get("members") or []):
        name_key = (m.get("full_name") or "").strip().lower()
        vinfo = voice_by_name.get(name_key) or {}
        team_status.append({
            **m,
            "has_voice_profile": bool(vinfo.get("has_voice_profile", False)),
            "sample_count": int(vinfo.get("sample_count", 0)),
            "meeting_count": int(person_meeting_counts.get(name_key, 0)),
        })

    conn.close()

    return {
        "workspace": ws,
        "kpis": {
            "total_meetings": len(enriched_meetings),
            "total_duration_seconds": round(total_duration_sec, 1),
            "open_actions": sum(1 for a in actions_list if not a["is_completed"]),
            "completed_actions": sum(1 for a in actions_list if a["is_completed"]),
            "total_actions": len(actions_list),
            "total_decisions": len(decisions_list),
            "total_risks": len(risks_list),
            "unidentified_count": total_unidentified,
        },
        "meetings": enriched_meetings,
        "board": {
            "actions": actions_list,
            "decisions": decisions_list,
            "risks": risks_list,
        },
        "team": team_status,
    }


def add_workspace_board_item(
    workspace_id: int,
    item_type: str,
    content: str,
    owner_name: str = None,
    recording_id: int = None,
):
    valid_type = item_type if item_type in ("action", "decision", "risk") else "action"
    clean_content = (content or "").strip()
    if not clean_content:
        return None
    conn = get_connection()
    conn.execute("PRAGMA foreign_keys = ON;")
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO workspace_action_items (workspace_id, recording_id, item_key, item_type, content, owner_name, is_completed)
        VALUES (?, ?, NULL, ?, ?, ?, 0)
        """,
        (workspace_id, recording_id, valid_type, clean_content, (owner_name or "").strip() or None),
    )
    new_id = cur.lastrowid
    conn.commit()
    row = cur.execute(
        """
        SELECT b.*, r.file_name as recording_name
        FROM workspace_action_items b
        LEFT JOIN recordings r ON b.recording_id = r.id
        WHERE b.id = ?
        """,
        (new_id,),
    ).fetchone()
    conn.close()
    return {
        "id": row["id"],
        "workspace_id": row["workspace_id"],
        "recording_id": row["recording_id"],
        "recording_name": row["recording_name"],
        "item_type": row["item_type"],
        "content": row["content"],
        "owner_name": row["owner_name"],
        "is_completed": bool(row["is_completed"]),
        "created_at": row["created_at"],
    }


def toggle_workspace_board_item(workspace_id: int, item_id: int):
    conn = get_connection()
    cur = conn.cursor()
    row = cur.execute(
        "SELECT id, is_completed FROM workspace_action_items WHERE id = ? AND workspace_id = ?",
        (item_id, workspace_id),
    ).fetchone()
    if not row:
        conn.close()
        return None
    new_val = 0 if row["is_completed"] else 1
    cur.execute(
        "UPDATE workspace_action_items SET is_completed = ? WHERE id = ?",
        (new_val, item_id),
    )
    conn.commit()
    conn.close()
    return {"id": item_id, "is_completed": bool(new_val)}


def delete_workspace_board_item(workspace_id: int, item_id: int):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "DELETE FROM workspace_action_items WHERE id = ? AND workspace_id = ?",
        (item_id, workspace_id),
    )
    deleted = cur.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


def search_workspace_memory(workspace_id: int, query: str, limit: int = 12):
    """Departmandaki tüm toplantı transkriptleri ve pano maddelerinde anlık arama yapar (0 token)."""
    q = (query or "").strip()
    if not q:
        return {"matches": [], "combined_context": ""}
    like_q = f"%{q}%"

    conn = get_connection()
    cur = conn.cursor()

    seg_rows = cur.execute(
        """
        SELECT r.id as recording_id, r.file_name,
               COALESCE(vp.full_name, ap.full_name, s.speaker_label) as speaker_name,
               s.start_time, s.transcript_text
        FROM speaker_segments s
        JOIN diarization_runs d ON s.diarization_run_id = d.id
        JOIN recordings r ON d.recording_id = r.id
        LEFT JOIN persons vp ON s.verified_person_id = vp.id
        LEFT JOIN persons ap ON s.auto_person_id = ap.id
        WHERE r.workspace_id = ?
          AND d.id = (
              SELECT d2.id FROM diarization_runs d2
              WHERE d2.recording_id = r.id
              ORDER BY d2.is_active DESC, d2.id DESC LIMIT 1
          )
          AND LOWER(COALESCE(s.transcript_text, '')) LIKE LOWER(?)
        ORDER BY r.created_at DESC, s.start_time ASC
        LIMIT ?
        """,
        (workspace_id, like_q, limit),
    ).fetchall()

    board_rows = cur.execute(
        """
        SELECT b.id, b.item_type, b.content, b.owner_name, b.recording_id, r.file_name as recording_name
        FROM workspace_action_items b
        LEFT JOIN recordings r ON b.recording_id = r.id
        WHERE b.workspace_id = ?
          AND LOWER(b.content) LIKE LOWER(?)
        LIMIT 8
        """,
        (workspace_id, like_q),
    ).fetchall()

    # AI soru-cevap için departmandaki son toplantıların özet/transkript bağlamı
    context_parts = []
    rec_rows = cur.execute(
        "SELECT id, file_name, created_at FROM recordings WHERE workspace_id = ? ORDER BY created_at DESC LIMIT 8",
        (workspace_id,),
    ).fetchall()
    for rec in rec_rows:
        run_row = cur.execute(
            "SELECT id FROM diarization_runs WHERE recording_id = ? ORDER BY is_active DESC, id DESC LIMIT 1",
            (rec["id"],),
        ).fetchone()
        if run_row:
            segs = cur.execute(
                """
                SELECT COALESCE(vp.full_name, ap.full_name, s.speaker_label) as spk, s.transcript_text
                FROM speaker_segments s
                LEFT JOIN persons vp ON s.verified_person_id = vp.id
                LEFT JOIN persons ap ON s.auto_person_id = ap.id
                WHERE s.diarization_run_id = ?
                ORDER BY s.start_time ASC
                LIMIT 80
                """,
                (run_row["id"],),
            ).fetchall()
            if segs:
                lines = [f"{s['spk']}: {s['transcript_text']}" for s in segs if (s["transcript_text"] or "").strip()]
                if lines:
                    context_parts.append(f"=== TOPLANTI: {rec['file_name']} ===\n" + "\n".join(lines))

    # Pano maddelerini de bağlama ekle (henüz transkript yoksa bile AI cevap verebilsin)
    all_board = cur.execute(
        "SELECT item_type, content, owner_name, is_completed FROM workspace_action_items WHERE workspace_id = ? LIMIT 40",
        (workspace_id,),
    ).fetchall()
    if all_board:
        b_lines = []
        for b in all_board:
            st = "Tamamlandı" if b["is_completed"] else "Açık"
            ow = f" (Sorumlu: {b['owner_name']})" if b["owner_name"] else ""
            b_lines.append(f"[{b['item_type'].upper()} - {st}] {b['content']}{ow}")
        context_parts.append("=== DEPARTMAN AKSİYON / KARAR / RİSK PANOSU ===\n" + "\n".join(b_lines))

    conn.close()

    matches = [
        {
            "source": "transcript",
            "recording_id": r["recording_id"],
            "recording_name": r["file_name"],
            "speaker": r["speaker_name"] or "Konuşmacı",
            "start_time": float(r["start_time"] or 0.0),
            "snippet": r["transcript_text"] or "",
        }
        for r in seg_rows
    ] + [
        {
            "source": "board",
            "item_type": r["item_type"],
            "recording_id": r["recording_id"],
            "recording_name": r["recording_name"] or "Departman Panosu",
            "speaker": r["owner_name"] or r["item_type"].upper(),
            "start_time": 0.0,
            "snippet": r["content"],
        }
        for r in board_rows
    ]

    return {
        "matches": matches,
        "combined_context": "\n\n".join(context_parts),
    }
