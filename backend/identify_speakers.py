import os
import sys
import json
import threading
import storage
from pathlib import Path

# Backend klasörünü path'e ekleyelim
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Thread güvenliği: Aynı anda sadece bir tanıma işlemi çalışabilir
_identification_lock = threading.Lock()

def run_speaker_identification():
    """
    Veritabanındaki TÜM kayıtları tarar ve sadece 'Bilinmeyen' konuşmacı içerenler için 
    AI modelini yükleyerek tanıma işlemini gerçekleştirir.
    Thread-safe: Aynı anda birden fazla çağrı yapılırsa, sadece ilki çalışır.
    """
    # Reentrant guard: Zaten çalışıyorsa yeni çağrıyı atla
    if not _identification_lock.acquire(blocking=False):
        print("[KONUSMACI TANIMA] Zaten calisan bir tanima islemi var, bu cagri atlaniyor.")
        return
    
    try:
        print("\n--- [KONUSMACI TANIMA MOTORU BASLATILDI] ---")
    
        recs = storage.get_all_recordings()
        if not recs:
            print("[WARNING] Veritabaninda kayit bulunamadi.")
            return

        # Sadece işlem görmesi gereken (Bilinmeyen konuşmacı içeren ve eşleştirilmemiş) kayıtları bulalım
        to_process = []
        for r in recs:
            run_id = storage.get_latest_run_id(r['id'])
            if not run_id: continue
            
            segments = storage.get_segments_by_run(run_id)
            needs_id = any(
                (s.get('verified_person_id') is None and s.get('auto_person_id') is None) and
                ("Bilinmeyen" in str(s['speaker_label']) or "SPEAKER" in str(s['speaker_label']))
                for s in segments
            )
            
            if needs_id:
                to_process.append((r, run_id, segments))

        if not to_process:
            print("[SUCCESS] Tum konusmacilar zaten kimliklendirilmis. Agir islem atlaniyor.")
            return

        print(f"[INFO] {len(to_process)} adet kayit icin kimliklendirme gerekiyor. Modeller yukleniyor...")
        
        # MODELLERİ SADECE İHTİYAÇ VARSA YÜKLE
        from vector_service import get_vector_service
        import soundfile as sf
        import torch
        
        service = get_vector_service()

        for r, run_id, segments in to_process:
            print(f"[INFO] Isleniyor: {r['file_name']} (ID: {r['id']})")
            
            try:
                audio_path = r['file_path']
                if not os.path.exists(audio_path):
                    print(f"[ERROR] Ses dosyasi bulunamadi: {audio_path}")
                    continue

                # Sadece dosya meta bilgisini alıyoruz, tüm dosyayı okumuyoruz! (Disk ve RAM dostu)
                info = sf.info(audio_path)
                fs = info.samplerate
                total_samples = info.frames

                unique_labels = list(set(s['speaker_label'] for s in segments if s['speaker_label']))
                speaker_map = {}

                for label in unique_labels:
                    # Sadece Bilinmeyen veya Ham etiketleri işle
                    if "Bilinmeyen" in str(label) or "SPEAKER" in str(label):
                        speaker_segs = [s for s in segments if s['speaker_label'] == label]
                        
                        # Eğer bu etiket altındaki segmentler zaten doğrulanmışsa veya otomatik eşleştirilmişse, atla
                        already_matched = any(s.get('verified_person_id') is not None or s.get('auto_person_id') is not None for s in speaker_segs)
                        if already_matched:
                            print(f"[INFO] {label} zaten eslestirilmis, analiz edilmiyor.")
                            continue

                        print(f"[INFO] {label} analiz ediliyor...")
                        # En uzun 5 parçayı seç (Her biri en az 1.5 saniye olmalı)
                        candidate_segs = sorted(speaker_segs, key=lambda x: x['end_time'] - x['start_time'], reverse=True)[:5]
                        
                        vectors = []
                        for seg in candidate_segs:
                            dur = seg['end_time'] - seg['start_time']
                            if dur < 1.5: continue # Çok kısa parçaları dahil etme
                            
                            start_sample = int(seg['start_time'] * fs)
                            end_sample = int(seg['end_time'] * fs)
                            
                            if start_sample >= total_samples or end_sample > total_samples:
                                continue
                                
                            # Sadece ilgili kısmı diskten oku (Ultra hızlı!)
                            frames_to_read = end_sample - start_sample
                            data, _ = sf.read(audio_path, frames=frames_to_read, start=start_sample)
                            
                            if len(data.shape) == 1:
                                trimmed_signal = torch.from_numpy(data).unsqueeze(0).float()
                            else:
                                trimmed_signal = torch.from_numpy(data).T.float()
                            
                            v = service.get_embedding((trimmed_signal, fs))
                            if v: vectors.append(v)

                        if not vectors: continue
                        
                        # Ortalama Vektör (Mean Embedding) hesapla
                        import numpy as np
                        vector = np.mean(vectors, axis=0).tolist()
                        
                        if vector:
                            hits = service.search_speaker(vector, threshold=0.60)
                            if hits:
                                best_match = hits[0]
                                print(f"[SUCCESS] {label} tanindi: {best_match['person_name']} (Skor: {best_match['score']})")
                                speaker_map[label] = {
                                    "person_id": best_match['person_id'],
                                    "person_name": best_match['person_name'],
                                    "score": best_match['score']
                                }
                            else:
                                # Baraj geçilemediyse en yakın adayı logla (Debug için)
                                all_hits = service.search_speaker(vector, threshold=0.1)
                                if all_hits:
                                    print(f"[INFO] {label} icin baraj gecilemedi. En yakin aday: {all_hits[0]['person_name']} (Skor: {all_hits[0]['score']})")

                if speaker_map:
                    for old_label, info in speaker_map.items():
                        storage.update_segments_by_label(run_id, old_label, info['person_id'], info['person_name'], info.get('score', 1.0))
                    print(f"[SUCCESS] {r['file_name']} icin isimler guncellendi.")

            except Exception as e:
                print(f"[ERROR] {r['file_name']} islenirken hata: {e}")

        print("\n--- [TANIMA ISLEMI TAMAMLANDI] ---\n")
    finally:
        _identification_lock.release()

if __name__ == "__main__":
    run_speaker_identification()

