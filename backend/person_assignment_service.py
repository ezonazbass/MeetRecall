import os
import torch
import soundfile as sf
import storage
from vector_service import get_vector_service

def enroll_person_from_segment(segment_id, person_name):
    """
    Ağır AI işlemlerini (Ses Kesme + Vektör Üretme) yöneten bağımsız servis fonksiyonu.
    Bu servis app.py'yi hafifletir ve AI mantığını tek merkezde toplar.
    """
    # 1. Segment verisini al
    seg = storage.get_segment(segment_id)
    if not seg:
        return False, "Hata: Segment veritabanında bulunamadı."

    try:
        # 2. Ses dosyasından ilgili kesiti oku
        audio_path = seg['file_path']
        if not os.path.exists(audio_path):
            return False, f"Hata: Ses dosyası bulunamadı: {audio_path}"
            
        info = sf.info(audio_path)
        fs = info.samplerate
        start_sample = int(seg['start_time'] * fs)
        end_sample = int(seg['end_time'] * fs)
        frames_to_read = end_sample - start_sample
        
        # Sadece ilgili kısmı diskten oku (Ultra hızlı!)
        data, _ = sf.read(audio_path, frames=frames_to_read, start=start_sample)
        
        # Kesiti Tensor'e çevir (VectorService'in beklediği format)
        if len(data.shape) == 1:
            signal = torch.from_numpy(data).unsqueeze(0).float()
        else:
            signal = torch.from_numpy(data).T.float()
            
        # 3. Vektör (Embedding) üret
        # Not: get_vector_service() içindeki lazy loading sayesinde model burada yüklenir.
        service = get_vector_service()
        vector = service.get_embedding((signal, fs))
        
        if not vector:
            return False, "Hata: Ses parmak izi üretilemedi."

        # 4. Veritabanı Kayıtları (SQLite & Qdrant Senkronizasyonu)
        # SQLite'a kişiyi ekle
        person_id = storage.add_person(full_name=person_name)
        
        # Qdrant'a ses parmak izini kaydet (Kalite Kapısı kontrollerini yaparak)
        import quality_gate
        from db import get_connection
        
        duration = seg.get('duration_seconds') or ((seg.get('end_time') or 0) - (seg.get('start_time') or 0))
        transcript = seg.get('transcript_text') or ''
        is_overlap = "OVERLAP" in (seg.get('speaker_label') or '').upper() or "OVERLAP" in transcript.upper()
        
        if duration >= quality_gate.MIN_DURATION_SECONDS and len(transcript.strip()) >= quality_gate.MIN_TRANSCRIPT_LENGTH and not is_overlap:
            point_id = service.upsert_speaker(
                person_id=person_id, 
                person_name=person_name, 
                vector=vector,
                payload={
                    "segment_id": segment_id,
                    "recording_id": seg.get('recording_id'),
                    "duration_seconds": round(duration, 2),
                    "sample_quality": "excellent" if duration >= 6.0 else "good"
                }
            )
            # SQLite person_voice_samples tablosunu güncelle
            conn = get_connection()
            cur = conn.cursor()
            cur.execute("DELETE FROM person_voice_samples WHERE segment_id = ?", (segment_id,))
            conn.commit()
            conn.close()
            
            storage.add_person_voice_sample(
                person_id=person_id,
                segment_id=segment_id,
                qdrant_point_id=point_id,
                sample_quality="excellent" if duration >= 6.0 else "good"
            )
            
        # 5. Aynı etiketli tüm segmentleri SQLite'ta hızlıca doğrula (Akustik Çapraz Doğrulama kaldırıldı)
        run_id = seg['diarization_run_id']
        old_label = seg['speaker_label']
        storage.update_segments_by_label_manual(run_id, old_label, person_id, person_name)
        
        # 6. GLOBAL TETİKLEYİCİ: Diğer tüm kayıtlardaki bilinmeyen sesleri bu yeni bilgiyle tara
        print(f"[INFO] {person_name} için global kütüphane taraması başlatılıyor...")
        import identify_speakers
        import threading
        threading.Thread(target=identify_speakers.run_speaker_identification, name="GlobalIdentify").start()
        
        print(f"[SUCCESS] {person_name} başarıyla sisteme kaydedildi ve etiket yayılımı yapıldı.")
        return True, f"{person_name} başarıyla kaydedildi. Tüm kütüphane arka planda bu yeni ses örneğiyle taranıyor."

    except Exception as e:
        print(f"[ERROR] [Service Error] {str(e)}")
        return False, f"Beklenmedik bir hata oluştu: {str(e)}"
