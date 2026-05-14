"""
DATA INGESTION SERVICE
----------------------
Bu servis, 'data/audio' ve 'data/raw' klasörlerindeki yeni dosyaları tarar,
veritabanına ekler ve Whisper transkriptlerini (JSON) insan okumasına uygun 
şekilde birleştirerek (Process) hazırlar.
"""

import os
import json
import storage
from pathlib import Path
from db import DATA_DIR, get_connection

# Klasör yolları (Merkezi DATA_DIR'dan alınıyor)
AUDIO_DIR = DATA_DIR / "audio"
TRANSCRIPT_DIR = DATA_DIR / "raw"

# --- 🛠️ İŞLEME (PROCESSOR) MANTIĞI ---

def merge_same_speaker_segments(segments, min_duration=0.0):
    """Ardışık aynı konuşmacıları birleştirir."""
    if not segments: return []
    
    filtered = []
    for seg in segments:
        start = seg.get("start", 0)
        end = seg.get("end", 0)
        duration = end - start
        if duration >= min_duration:
            seg["duration"] = round(duration, 2)
            filtered.append(seg)
    
    if not filtered: return []

    merged = []
    current = filtered[0].copy()
    
    for next_seg in filtered[1:]:
        if next_seg.get("speaker") == current.get("speaker"):
            current["end"] = next_seg.get("end", 0)
            current["text"] = current.get("text", "").strip() + " " + next_seg.get("text", "").strip()
            current["duration"] = round(current["end"] - current["start"], 2)
        else:
            merged.append(current)
            current = next_seg.copy()
    
    merged.append(current)
    return merged

def process_whisper_json(result_path):
    """
    JSON verisini okur ve konuşmacıları birleştirir.
    Eski processor.py dosyasının görevini üstlenir.
    """
    print(f"📄 İşleme Başladı: {os.path.basename(result_path)}")
    try:
        if not os.path.exists(result_path):
            return []

        with open(result_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        segments = data.get("segments", data.get("result", []))
        if not segments:
            return []

        # Aynı konuşmacıları birleştir
        merged = merge_same_speaker_segments(segments)
        
        # Veritabanı için gerekli alanları hazırla
        for s in merged:
            s["transcript_text"] = s.get("text", "")
            s["start_time"] = s.get("start", 0)
            s["end_time"] = s.get("end", 0)
            s["speaker_label"] = s.get("speaker", "UNKNOWN")

        return merged
    except Exception as e:
        print(f"❌ İşleme hatası: {e}")
        return []

# --- 🚀 İÇERİ AKTARMA (IMPORT) MANTIĞI ---

def sync_recordings_simple():
    """Sadece dosyaları tarayıp veritabanına ekler."""
    conn = get_connection()
    cur = conn.cursor()
    existing_files = [row['file_name'] for row in cur.execute("SELECT file_name FROM recordings").fetchall()]
    
    synced_count = 0
    for f in AUDIO_DIR.iterdir():
        if f.is_file() and f.suffix.lower() in ['.wav', '.mp3', '.m4a']:
            if f.name not in existing_files:
                storage.add_recording(file_name=f.name, file_path=str(f.absolute()), status="uploaded")
                synced_count += 1
    conn.commit()
    conn.close()
    return synced_count

def import_and_process_segments(recording_id, json_path):
    """JSON transkriptini işler ve DB'ye kaydeder."""
    processed_segments = process_whisper_json(str(json_path))
    if not processed_segments:
        return False
        
    run_id = storage.add_diarization_run(recording_id)
    for s in processed_segments:
        storage.add_speaker_segment(run_id, {
            'speaker_label': s.get('speaker_label', 'UNKNOWN'),
            'start_time': s.get('start_time', 0),
            'end_time': s.get('end_time', 0),
            'transcript_text': s.get('transcript_text', ''),
            'confidence': s.get('confidence', 1.0)
        })
    return True

def run_ingestion_pipeline():
    """Tüm içeri aktarma ve işleme sürecini yönetir."""
    print("\n--- 📥 VERİ KABUL SERVİSİ BAŞLATILDI ---")
    
    # 1. Yeni sesleri bul (Veritabanında olmayanlar)
    new_files = sync_recordings_simple()
    if new_files > 0:
        print(f"✅ {new_files} yeni ses dosyası kütüphaneye eklendi.")
    
    # 2. İşlenmeyi bekleyenleri bul
    recs = storage.get_all_recordings()
    # Sadece veritabanına yeni eklenmiş (uploaded) olanlara odaklan
    pending = [r for r in recs if r['status'] == 'uploaded']
    
    if not pending:
        print("✨ İşlenecek yeni kayıt bulunamadı.")
        return

    for r in pending:
        # ÖNEMLİ KONTROL: Zaten bir run'ı var mı? (Mükerrer işlemi engelle)
        existing_run = storage.get_latest_run_id(r['id'])
        if existing_run:
            print(f"ℹ️ {r['file_name']} zaten işlenmiş (Run ID: {existing_run}). Durum güncelleniyor.")
            storage.update_recording_status(r['id'], "completed")
            continue

        print(f"🚀 İşleniyor: {r['file_name']}")
        
        file_stem = Path(r['file_name']).stem
        # Daha esnek JSON arama (recording.json veya recording.wav.json)
        json_path = TRANSCRIPT_DIR / f"{file_stem}.json"
        if not json_path.exists():
            json_path = TRANSCRIPT_DIR / f"{r['file_name']}.json"
        
        if json_path.exists():
            if import_and_process_segments(r['id'], json_path):
                storage.update_recording_status(r['id'], "completed")
                print(f"✅ {r['file_name']} başarıyla veritabanına işlendi.")
            else:
                storage.update_recording_status(r['id'], "error")
                print(f"❌ {r['file_name']} işlenirken hata oluştu.")
        else:
            # Durumu değiştiriyoruz ki her açılışta tekrar denemesin
            storage.update_recording_status(r['id'], "missing_json")
            print(f"⚠️ {r['file_name']} için .json dosyası bulunamadı. Atlanıyor.")

    print("--- 🎉 İŞLEM TAMAMLANDI ---\n")

if __name__ == "__main__":
    run_ingestion_pipeline()
