"""
QUALITY GATE SERVICE — Kalite Kapısı ve Qdrant Geri Besleme
===========================================================
Onay (confirm) veya Düzenleme (edit) endpoint'leri başarıyla çalışıp
SQLite güncellendikten HEMEN SONRA çağrılır.

Görevleri:
1. Segmentin süresini kontrol et (>= 3.0 saniye olmalı)
2. Transcript metninin yeterli uzunlukta olduğunu kontrol et
3. Kalite barajını geçemeyen segmentler için Qdrant'a HİÇBİR ŞEY yazma
4. Kalite barajını geçen segmentten embedding üret ve Qdrant'a upsert et

Bu sayede kalitesiz/kısa sesler referans havuzunu kirletmez.
"""

import os
import storage

# Kalite baraj değerleri
MIN_DURATION_SECONDS = 3.0
MIN_TRANSCRIPT_LENGTH = 5  # karakter


def quality_gate_and_feedback(segment_id, person_id):
    """
    Onay/Edit sonrası çağrılan kalite kontrol ve Qdrant geri besleme fonksiyonu.
    
    Args:
        segment_id: Onaylanan/düzenlenen segmentin ID'si
        person_id: Atanan kişinin ID'si (verified_person_id)
    
    Returns:
        dict: İşlem sonucu bilgisi
    """
    print(f"[INFO] [Quality Gate] Segment #{segment_id} kalite kontrolü başlatılıyor...")

    # 1. Segment bilgisini al (JOIN ile ses dosyası yolu da gelir)
    seg = storage.get_segment(segment_id)
    if not seg:
        print(f"  [ERROR] Segment #{segment_id} bulunamadı.")
        return {"status": "error", "reason": "Segment bulunamadı"}

    # 2. SÜRE KONTROLü — Kalite Barajı #1
    duration = seg.get('duration_seconds') or (
        (seg.get('end_time') or 0) - (seg.get('start_time') or 0)
    )
    if duration < MIN_DURATION_SECONDS:
        print(f"  [INFO] Segment #{segment_id} çok kısa ({duration:.1f}s < {MIN_DURATION_SECONDS}s). "
              f"Qdrant'a yazılmıyor.")
        return {
            "status": "skipped",
            "reason": f"Süre yetersiz: {duration:.1f}s < {MIN_DURATION_SECONDS}s"
        }

    # 3. TRANSCRİPT KONTROLü — Kalite Barajı #2
    transcript = seg.get('transcript_text') or ''
    if len(transcript.strip()) < MIN_TRANSCRIPT_LENGTH:
        print(f"  [INFO] Segment #{segment_id} transcript'i çok kısa/boş. "
              f"Qdrant'a yazılmıyor.")
        return {
            "status": "skipped",
            "reason": f"Transcript yetersiz: {len(transcript.strip())} karakter"
        }

    # 4. OVERLAP (ÜST ÜSTE BİNME) KONTROLÜ — Kalite Barajı #3
    speaker_label = seg.get('speaker_label') or ''
    if "OVERLAP" in speaker_label.upper() or "OVERLAP" in transcript.upper():
        print(f"  [INFO] Segment #{segment_id} üst üste binmiş konuşma (OVERLAP) etiketli. Qdrant'a yazılmıyor.")
        return {
            "status": "skipped",
            "reason": "Üst üste binmiş konuşma (OVERLAP) etiketi tespit edildi"
        }

    try:
        from db import get_connection
        conn = get_connection()
        cur = conn.cursor()
        
        # Aynı run içinde, bu segmentle zaman aralığı kesişen ve farklı bir konuşmacı etiketine sahip segment var mı?
        # Kesişim: start_time < seg.end_time AND end_time > seg.start_time
        overlap_query = """
            SELECT COUNT(*) FROM speaker_segments 
            WHERE diarization_run_id = ? 
              AND id != ? 
              AND speaker_label != ?
              AND start_time < ? 
              AND end_time > ?
        """
        cur.execute(overlap_query, (
            seg['diarization_run_id'], 
            segment_id, 
            seg['speaker_label'], 
            seg['end_time'], 
            seg['start_time']
        ))
        overlap_count = cur.fetchone()[0]
        conn.close()
        
        if overlap_count > 0:
            print(f"  [INFO] Segment #{segment_id} zaman bazlı üst üste binme (overlap) içeriyor ({overlap_count} çakışma). Qdrant'a yazılmıyor.")
            return {
                "status": "skipped",
                "reason": f"Zaman bazlı çakışma (Overlap) tespit edildi: {overlap_count} çakışma"
            }
    except Exception as db_err:
        print(f"  [WARNING] Overlap veritabanı kontrolü sırasında hata: {db_err}")

    # 5. KALİTE BARAJI GEÇİLDİ — Embedding üret ve Qdrant'a yaz
    print(f"  [INFO] Kalite geçildi (süre={duration:.1f}s). Embedding üretiliyor...")

    try:
        import torch
        import soundfile as sf
        from vector_service import get_vector_service

        audio_path = seg['file_path']
        if not os.path.exists(audio_path):
            print(f"  [ERROR] Ses dosyası bulunamadı: {audio_path}")
            return {"status": "error", "reason": "Ses dosyası bulunamadı"}

        info = sf.info(audio_path)
        fs = info.samplerate
        start_sample = int(seg['start_time'] * fs)
        end_sample = int(seg['end_time'] * fs)
        frames_to_read = end_sample - start_sample
        
        # Sadece ilgili kısmı diskten oku (Ultra hızlı!)
        data, _ = sf.read(audio_path, frames=frames_to_read, start=start_sample)

        if len(data.shape) == 1:
            signal = torch.from_numpy(data).unsqueeze(0).float()
        else:
            signal = torch.from_numpy(data).T.float()

        # Embedding üret (speechbrain/spkrec-ecapa-voxceleb modeli)
        service = get_vector_service()
        vector = service.get_embedding((signal, fs))

        if not vector:
            print(f"  [ERROR] Segment #{segment_id} için embedding üretilemedi.")
            return {"status": "error", "reason": "Embedding üretilemedi"}

        # Bu segment daha önce (aynı ya da başka) bir kişiye referans olarak
        # eklenmiş miydi? Öyleyse eski (artık geçersiz) referansı Qdrant'tan
        # ve SQLite'tan temizle — bir segmentin albümde en fazla bir referansı
        # olmalı, aksi halde düzeltilen yanlış atamalar kalıcı çöp olarak kalır.
        try:
            old_samples = storage.get_active_voice_samples_by_segment(segment_id)
            for old_sample in old_samples:
                service.delete_point(old_sample['qdrant_point_id'])
                storage.deactivate_voice_sample(old_sample['id'])
                print(f"  [INFO] Segment #{segment_id} için eski ses referansı temizlendi "
                      f"(Point: {old_sample['qdrant_point_id'][:8]}...).")
        except Exception as cleanup_err:
            print(f"  [WARNING] Eski referans temizlenirken hata: {cleanup_err}")

        # Kişi bilgisini al (person_name için)
        person = storage.get_person_by_id(person_id)
        if not person:
            print(f"  [ERROR] Person #{person_id} bulunamadı.")
            return {"status": "error", "reason": "Kişi bulunamadı"}

        person_name = person['full_name']

        # Kalite Derecesini (sample_quality) süreye göre dinamik olarak sınıflandır
        if duration >= 6.0:
            sample_quality = "excellent"
        elif duration >= 4.0:
            sample_quality = "good"
        else:
            sample_quality = "fair"

        # 5. QDRANT'A UPSERT — Standartlaştırılmış payload alanları ile kalıcı referans kaydet
        from datetime import datetime
        qdrant_payload = {
            "segment_id": segment_id,
            "recording_id": seg.get('recording_id'),
            "duration_seconds": round(duration, 2),
            "sample_quality": sample_quality,
            "created_at": datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')
        }

        point_id = service.upsert_speaker(
            person_id=person_id,
            person_name=person_name,
            vector=vector,
            payload=qdrant_payload
        )

        # 6. SQLite'a da ses örneği kaydını ekle (izlenebilirlik için)
        storage.add_person_voice_sample(
            person_id=person_id,
            segment_id=segment_id,
            qdrant_point_id=point_id,
            sample_quality=sample_quality
        )

        print(f"  [SUCCESS] Segment #{segment_id} -> Qdrant'a '{person_name}' referansı olarak eklendi "
              f"(Point: {point_id[:8]}...)")

        return {
            "status": "success",
            "person_name": person_name,
            "qdrant_point_id": point_id,
            "duration": duration,
            "vector": vector,
            "recording_id": seg.get('recording_id')
        }

    except Exception as e:
        print(f"  [ERROR] [Quality Gate Error] Segment #{segment_id}: {e}")
        return {"status": "error", "reason": str(e)}


def calculate_cosine_similarity(v1, v2):
    """İki vektör arasındaki Cosine Benzerliğini hesaplar."""
    import numpy as np
    arr1 = np.array(v1)
    arr2 = np.array(v2)
    norm1 = np.linalg.norm(arr1)
    norm2 = np.linalg.norm(arr2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(arr1, arr2) / (norm1 * norm2))


def extract_segment_embedding(seg, service):
    """Bir segmentin ses dosyasından embedding (vektör) üretir."""
    import os
    import soundfile as sf
    import torch
    
    audio_path = seg.get('file_path')
    if not audio_path or not os.path.exists(audio_path):
        print(f"  [Embedding Extraction] Ses dosyası bulunamadı: {audio_path}")
        return None
        
    try:
        info = sf.info(audio_path)
        fs = info.samplerate
        total_samples = info.frames
        
        start_sample = int(seg['start_time'] * fs)
        end_sample = int(seg['end_time'] * fs)
        
        if start_sample >= total_samples or end_sample > total_samples:
            print(f"  [Embedding Extraction] Zaman aralığı sınırların dışında: start={start_sample}, end={end_sample}, total={total_samples}")
            return None
            
        frames_to_read = end_sample - start_sample
        data, _ = sf.read(audio_path, frames=frames_to_read, start=start_sample)
        
        if len(data.shape) == 1:
            signal = torch.from_numpy(data).unsqueeze(0).float()
        else:
            signal = torch.from_numpy(data).T.float()
            
        return service.get_embedding((signal, fs))
    except Exception as e:
        print(f"  [Embedding Extraction Error] Segment #{seg.get('id')} embedding üretilirken hata: {e}")
        return None



