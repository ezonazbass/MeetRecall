import os
import sys
import json
import storage
from pathlib import Path

# Backend klasörünü path'e ekleyelim
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def run_speaker_identification():
    """
    Veritabanındaki TÜM kayıtları tarar ve sadece 'Bilinmeyen' konuşmacı içerenler için 
    AI modelini yükleyerek tanıma işlemini gerçekleştirir.
    """
    print("\n--- 👥 KONUŞMACI TANIMA MOTORU BAŞLATILDI ---")
    
    recs = storage.get_all_recordings()
    if not recs:
        print("⚠️ Veritabanında kayıt bulunamadı.")
        return

    # Sadece işlem görmesi gereken (Bilinmeyen konuşmacı içeren) kayıtları bulalım
    to_process = []
    for r in recs:
        run_id = storage.get_latest_run_id(r['id'])
        if not run_id: continue
        
        segments = storage.get_segments_by_run(run_id)
        needs_id = any("Bilinmeyen" in str(s['speaker_label']) or "SPEAKER" in str(s['speaker_label']) for s in segments)
        
        if needs_id:
            to_process.append((r, run_id, segments))

    if not to_process:
        print("✨ [Tanıma] Tüm konuşmacılar zaten kimliklendirilmiş. Ağır işlem atlanıyor.")
        return

    print(f"🚀 {len(to_process)} adet kayıt için kimliklendirme gerekiyor. Modeller yükleniyor...")
    
    # MODELLERİ SADECE İHTİYAÇ VARSA YÜKLE
    from vector_service import get_vector_service
    import soundfile as sf
    import torch
    
    service = get_vector_service()

    for r, run_id, segments in to_process:
        print(f"🔍 İşleniyor: {r['file_name']} (ID: {r['id']})")
        
        try:
            audio_path = r['file_path']
            if not os.path.exists(audio_path):
                print(f"❌ Ses dosyası bulunamadı: {audio_path}")
                continue

            # Sesi yükle
            data, fs = sf.read(audio_path)
            if len(data.shape) == 1:
                full_signal = torch.from_numpy(data).unsqueeze(0).float()
            else:
                full_signal = torch.from_numpy(data).T.float()

            unique_labels = list(set(s['speaker_label'] for s in segments if s['speaker_label']))
            speaker_map = {}

            for label in unique_labels:
                # Sadece Bilinmeyen veya Ham etiketleri işle
                if "Bilinmeyen" in str(label) or "SPEAKER" in str(label):
                    print(f"👂 {label} analiz ediliyor...")
                    speaker_segs = [s for s in segments if s['speaker_label'] == label]
                    # En uzun 5 parçayı seç (Her biri en az 1.5 saniye olmalı)
                    candidate_segs = sorted(speaker_segs, key=lambda x: x['end_time'] - x['start_time'], reverse=True)[:5]
                    
                    vectors = []
                    for seg in candidate_segs:
                        dur = seg['end_time'] - seg['start_time']
                        if dur < 1.5: continue # Çok kısa parçaları dahil etme
                        
                        start_sample = int(seg['start_time'] * fs)
                        end_sample = int(seg['end_time'] * fs)
                        trimmed_signal = full_signal[:, start_sample:end_sample]
                        
                        v = service.get_embedding((trimmed_signal, fs))
                        if v: vectors.append(v)

                    if not vectors: continue
                    
                    # Ortalama Vektör (Mean Embedding) hesapla
                    import numpy as np
                    vector = np.mean(vectors, axis=0).tolist()
                    
                    if vector:
                        hits = service.search_speaker(vector, threshold=0.50)
                        if hits:
                            best_match = hits[0]
                            print(f"✅ {label} tanındı: {best_match['person_name']} (Skor: {best_match['score']})")
                            speaker_map[label] = {
                                "person_id": best_match['person_id'],
                                "person_name": best_match['person_name']
                            }
                        else:
                            # Baraj geçilemediyse en yakın adayı logla (Debug için)
                            all_hits = service.search_speaker(vector, threshold=0.1)
                            if all_hits:
                                print(f"⚠️ {label} için baraj geçilemedi. En yakın aday: {all_hits[0]['person_name']} (Skor: {all_hits[0]['score']})")

            if speaker_map:
                for old_label, info in speaker_map.items():
                    storage.update_segments_by_label(run_id, old_label, info['person_id'], info['person_name'])
                print(f"📝 {r['file_name']} için isimler güncellendi.")

        except Exception as e:
            print(f"❌ {r['file_name']} işlenirken hata: {e}")

    print("\n--- ✨ TANIMA İŞLEMİ TAMAMLANDI ---\n")

if __name__ == "__main__":
    run_speaker_identification()
