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
    members = cur.execute("""
        SELECT id, full_name, email, role, created_at
        FROM workspace_members
        WHERE workspace_id = ?
        ORDER BY CASE WHEN role = 'admin' THEN 0 ELSE 1 END, full_name ASC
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
