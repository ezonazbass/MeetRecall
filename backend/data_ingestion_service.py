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

# --- 🛠️ YARDIMCI SÜRE BULMA FONKSİYONLARI ---

def get_audio_duration(file_path):
    """Ses dosyasının süresini librosa veya soundfile/torchaudio kullanarak hesaplar."""
    try:
        import librosa
        return librosa.get_duration(path=file_path)
    except Exception as e:
        print(f"[Ingestion] librosa get_duration hatasi: {e}")
    try:
        import soundfile as sf
        info = sf.info(file_path)
        return info.duration
    except Exception as e:
        print(f"[Ingestion] soundfile get_duration hatasi: {e}")
    try:
        import torchaudio
        info = torchaudio.info(file_path)
        return info.num_frames / info.sample_rate
    except Exception as e:
        print(f"[Ingestion] torchaudio get_duration hatasi: {e}")
    return None

def get_json_last_segment_end(json_path):
    """JSON dosyasındaki son segmentin bitiş süresini (end) döner."""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        segments = data.get("segments", data.get("result", []))
        if segments:
            return segments[-1].get("end", 0)
    except Exception as e:
        print(f"[Ingestion] JSON süresi okunamadı: {e}")
    return None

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
    print(f"[Ingestion] Isleme Basladi: {os.path.basename(result_path)}")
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
        print(f"[Ingestion] Isleme hatasi: {e}")
        return []

# --- 🚀 İÇERİ AKTARMA (IMPORT) MANTIĞI ---

def sync_recordings_simple():
    """Sadece dosyaları tarayıp veritabanına ekler (süre bilgisini hesaplayarak)."""
    conn = get_connection()
    cur = conn.cursor()
    existing_files = [row['file_name'] for row in cur.execute("SELECT file_name FROM recordings").fetchall()]
    
    synced_count = 0
    for f in AUDIO_DIR.iterdir():
        if f.is_file() and f.suffix.lower() in ['.wav', '.mp3', '.m4a']:
            if f.name not in existing_files:
                duration = get_audio_duration(str(f.absolute()))
                storage.add_recording(file_name=f.name, file_path=str(f.absolute()), duration_seconds=duration, status="uploaded")
                synced_count += 1
    conn.commit()
    conn.close()
    return synced_count

def import_and_process_segments(recording_id, json_path):
    """JSON transkriptini işler ve DB'ye kaydeder."""
    storage.update_recording_step_status(recording_id, transcription_status='processing')

    processed_segments = process_whisper_json(str(json_path))
    if not processed_segments:
        storage.update_recording_step_status(recording_id, transcription_status='failed')
        storage.update_recording_status(recording_id, 'failed', error_message='JSON dosyasında segment bulunamadı veya okunamadı.')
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

    # Süre bilgisini güncelle
    try:
        duration = get_audio_duration(
            storage.get_recording(recording_id)['file_path']
        )
        if duration is None and processed_segments:
            duration = processed_segments[-1].get('end_time', 0)
        if duration:
            from db import get_connection
            conn = get_connection()
            conn.execute("UPDATE recordings SET duration_seconds = ? WHERE id = ?", (duration, recording_id))
            conn.commit()
            conn.close()
    except Exception as dur_err:
        print(f"[Ingestion] Süre güncellenirken hata: {dur_err}")

    storage.update_recording_step_status(recording_id, transcription_status='completed')
    return True

def run_ingestion_pipeline():
    """Tüm içeri aktarma ve işleme sürecini yönetir."""
    print("\n--- VERI KABUL SERVISI BASLATILDI ---")
    
    # 1. Yeni sesleri bul (Veritabanında olmayanlar)
    new_files = sync_recordings_simple()
    if new_files > 0:
        print(f"[Ingestion] {new_files} yeni ses dosyasi kutuphaneye eklendi.")
    
    # 2. İşlenmeyi bekleyenleri bul
    recs = storage.get_all_recordings()
    # Sadece veritabanına yeni eklenmiş (uploaded) olanlara odaklan
    pending = [r for r in recs if r['status'] == 'uploaded']
    
    if not pending:
        print("[Ingestion] Islenecek yeni kayit bulunamadi.")
        return

    for r in pending:
        # ÖNEMLİ KONTROL: Zaten bir run'ı var mı? (Mükerrer işlemi engelle)
        existing_run = storage.get_latest_run_id(r['id'])
        if existing_run:
            print(f"[Ingestion] {r['file_name']} zaten islenmis (Run ID: {existing_run}). Durum guncelleniyor.")
            storage.update_recording_status(r['id'], "completed")
            continue

        print(f"[Ingestion] Isleniyor: {r['file_name']}")
        
        file_stem = Path(r['file_name']).stem
        # Birebir tam eşleşme (strict matching)
        json_path = TRANSCRIPT_DIR / f"{file_stem}.json"
        if not json_path.exists():
            json_path = TRANSCRIPT_DIR / f"{r['file_name']}.json"
        
        if json_path.exists():
            # Süre Kontrolü (Duration Verification)
            audio_duration = r['duration_seconds']
            if audio_duration is None:
                audio_duration = get_audio_duration(r['file_path'])
                if audio_duration is not None:
                    # Veritabanına da süreyi kaydet
                    try:
                        conn = get_connection()
                        cur = conn.cursor()
                        cur.execute("UPDATE recordings SET duration_seconds = ? WHERE id = ?", (audio_duration, r['id']))
                        conn.commit()
                        conn.close()
                    except Exception as db_err:
                        print(f"[Ingestion] Sure guncelleme hatasi: {db_err}")
                
            json_duration = get_json_last_segment_end(json_path)
            
            is_valid = True
            if audio_duration is not None and json_duration is not None:
                diff = abs(audio_duration - json_duration)
                if diff > 15.0:
                    is_valid = False
                    print(f"[Ingestion WARNING] Süre uyuşmazlığı tespit edildi! Ses Süresi: {audio_duration:.1f}s, JSON Süresi: {json_duration:.1f}s. Dosya: {r['file_name']}")
            
            if is_valid:
                if import_and_process_segments(r['id'], json_path):
                    storage.update_recording_status(r['id'], "completed")
                    print(f"[Ingestion] {r['file_name']} basariyla veritabanina islendi.")
                else:
                    storage.update_recording_status(r['id'], "error")
                    print(f"[Ingestion] {r['file_name']} islenirken hata olustu.")
            else:
                storage.update_recording_status(r['id'], "duration_mismatch")
                print(f"[Ingestion] {r['file_name']} süre uyuşmazlığı nedeniyle atlandı.")
        else:
            # Durumu değiştiriyoruz ki her açılışta tekrar denemesin
            storage.update_recording_status(r['id'], "missing_json")
            print(f"[Ingestion] {r['file_name']} icin .json dosyasi bulunamadi. Atlaniyor.")

    print("--- ISLEM TAMAMLANDI ---\n")

if __name__ == "__main__":
    run_ingestion_pipeline()

