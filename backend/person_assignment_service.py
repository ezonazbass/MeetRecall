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
            
        data, fs = sf.read(audio_path)
        start_sample = int(seg['start_time'] * fs)
        end_sample = int(seg['end_time'] * fs)
        
        # Kesiti Tensor'e çevir (VectorService'in beklediği format)
        if len(data.shape) == 1:
            signal = torch.from_numpy(data[start_sample:end_sample]).unsqueeze(0).float()
        else:
            signal = torch.from_numpy(data[start_sample:end_sample]).T.float()
            
        # 3. Vektör (Embedding) üret
        # Not: get_vector_service() içindeki lazy loading sayesinde model burada yüklenir.
        service = get_vector_service()
        vector = service.get_embedding((signal, fs))
        
        if not vector:
            return False, "Hata: Ses parmak izi üretilemedi."

        # 4. Veritabanı Kayıtları (SQLite & Qdrant Senkronizasyonu)
        # SQLite'a kişiyi ekle
        person_id = storage.add_person(full_name=person_name)
        
        # Qdrant'a vektörü ve kişi bilgisini kaydet
        service.upsert_speaker(
            person_id=person_id, 
            person_name=person_name, 
            vector=vector
        )
        
        # 5. Mevcut kayıt üzerindeki tüm aynı etiketli yerleri güncelle
        run_id = seg['diarization_run_id']
        old_label = seg['speaker_label']
        storage.update_segments_by_label(run_id, old_label, person_id, person_name)
        
        # Bu spesifik segmenti 'doğrulanmış' olarak işaretle
        storage.update_segment_verification(segment_id, person_id)
        
        # 6. GLOBAL TETİKLEYİCİ: Diğer tüm kayıtlardaki bilinmeyen sesleri bu yeni bilgiyle tara
        print(f"🌍 [Service] {person_name} için global kütüphane taraması başlatılıyor...")
        import identify_speakers
        import threading
        # Sunucuyu kitlememek için arka planda çalıştır
        threading.Thread(target=identify_speakers.run_speaker_identification, name="GlobalIdentify").start()
        
        print(f"✅ [Service] {person_name} başarıyla sisteme kaydedildi.")
        return True, f"{person_name} başarıyla kaydedildi. Tüm kütüphane arka planda bu yeni ses örneğiyle taranıyor."

    except Exception as e:
        print(f"❌ [Service Error] {str(e)}")
        return False, f"Beklenmedik bir hata oluştu: {str(e)}"
