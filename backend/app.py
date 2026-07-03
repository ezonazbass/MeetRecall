from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import os, uuid, json, threading, time, asyncio
from pathlib import Path

# Modülleri içe aktarıyoruz
from db import init_db
import storage

app = FastAPI()
init_db()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# OTOMATİK ARKA PLAN İŞLEYİCİ
@app.on_event("startup")
def startup_event():
    import pipeline_service
    print("[STARTUP] Sunucu baslatildi, arka plan islemleri tetikleniyor...")
    pipeline_service.start_background_pipeline()

# Klasör Yapılandırması
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
AUDIO_DIR = DATA_DIR / "audio"
TRANSCRIPT_DIR = DATA_DIR / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

from fastapi.staticfiles import StaticFiles

# Gerekli klasörleri oluştur
for d in [AUDIO_DIR, TRANSCRIPT_DIR]:
    d.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Ses dosyalarını dışarıya açıyoruz
app.mount("/audio", StaticFiles(directory=str(AUDIO_DIR)), name="audio")

# Frontend arayüzünü kök dizinden servis ediyoruz
@app.get("/")
def serve_index():
    return FileResponse(Path(__file__).resolve().parent / "index.html")

# ----------------------------
# UPLOAD ENDPOINT
# ----------------------------
@app.post("/upload-audio")
async def upload_audio(file: UploadFile = File(...)):
    import hashlib
    file_bytes = await file.read()
    audio_hash = hashlib.sha256(file_bytes).hexdigest()

    # Ham içerik hash'ine göre duplicate kontrolü
    existing = storage.get_recording_by_hash(audio_hash)
    if existing:
        print(f"[Upload-Audio] Audio hash {audio_hash} exists (ID: {existing['id']}). Reusing recording.")
        return {
            "recording_id": existing["id"],
            "filename": os.path.basename(existing["file_path"]),
            "status": existing["status"]
        }

    rec_uuid = str(uuid.uuid4())[:8]
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()

    if ext in ['.mp4', '.mkv', '.avi', '.mov', '.flv', '.m4v', '.webm']:
        # Bu bir video dosyası. Ses parçacığını .wav olarak çekelim (16kHz, mono)
        saved_filename = f"{rec_uuid}.wav"
        saved_path = str(AUDIO_DIR / saved_filename)
        temp_video_path = str(AUDIO_DIR / f"temp_{filename}")

        try:
            with open(temp_video_path, "wb") as f:
                f.write(file_bytes)

            import subprocess
            cmd = ['ffmpeg', '-y', '-i', temp_video_path, '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1', saved_path]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
        except Exception as e:
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
            raise HTTPException(status_code=500, detail=f"Video dosyasından ses ayrıştırılamadı (ffmpeg hatası): {e}")
    else:
        ext_saved = ext or ".wav"
        saved_filename = f"{rec_uuid}{ext_saved}"
        saved_path = str(AUDIO_DIR / saved_filename)
        try:
            with open(saved_path, "wb") as buffer:
                buffer.write(file_bytes)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Ses dosyası kaydedilemedi: {e}")

    recording_id = storage.add_recording(
        file_name=file.filename,
        file_path=saved_path,
        status="uploaded",
        audio_hash=audio_hash
    )

    return {
        "recording_id": recording_id,
        "filename": saved_filename,
        "status": "uploaded"
    }

@app.post("/upload-diarization")
async def upload_diarization(audio_file: UploadFile = File(...), json_file: UploadFile = File(...)):
    """Arayüzden gelen ses ve JSON transkriptini kaydeder ve Ingestion sürecini tetikler."""
    import hashlib
    audio_bytes = await audio_file.read()
    audio_hash = hashlib.sha256(audio_bytes).hexdigest()

    # 1. Ham içerik hash'ine göre duplicate kontrolü yapıyoruz.
    existing = storage.get_recording_by_hash(audio_hash)

    if existing:
        recording_id = existing['id']
        audio_path = existing['file_path']
        filename = os.path.basename(audio_path)
        print(f"[Upload-Diarization] Audio hash {audio_hash} exists (ID: {recording_id}). Reusing recording.")
        storage.update_recording_status(recording_id, "uploaded")
    else:
        # Ses dosyasını diskte sakla (ve gerekirse videoyu wav yap)
        filename = audio_file.filename
        ext = os.path.splitext(filename)[1].lower()

        if ext in ['.mp4', '.mkv', '.avi', '.mov', '.flv', '.m4v', '.webm']:
            wav_filename = os.path.splitext(filename)[0] + ".wav"
            audio_path = str(AUDIO_DIR / wav_filename)
            temp_video_path = str(AUDIO_DIR / f"temp_{filename}")

            try:
                with open(temp_video_path, "wb") as f:
                    f.write(audio_bytes)

                import subprocess
                cmd = ['ffmpeg', '-y', '-i', temp_video_path, '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1', audio_path]
                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

                if os.path.exists(temp_video_path):
                    os.remove(temp_video_path)

                filename = wav_filename
            except Exception as e:
                if os.path.exists(temp_video_path):
                    os.remove(temp_video_path)
                raise HTTPException(status_code=500, detail=f"Video dosyasından ses ayrıştırılamadı (ffmpeg hatası): {e}")
        else:
            audio_path = str(AUDIO_DIR / filename)
            try:
                with open(audio_path, "wb") as f:
                    f.write(audio_bytes)
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Ses dosyası kaydedilemedi: {e}")

        # SQLite recordings tablosuna ekle
        try:
            recording_id = storage.add_recording(
                file_name=filename,
                file_path=audio_path,
                status="uploaded",
                audio_hash=audio_hash
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Veritabanına kayıt eklenirken hata: {e}")

    # 2. JSON dosyasını kaydet
    json_path = TRANSCRIPT_DIR / json_file.filename
    try:
        json_bytes = await json_file.read()
        with open(json_path, "wb") as f:
            f.write(json_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"JSON dosyası kaydedilemedi: {e}")

    # 3. Ingestion pipeline'ını bu ses kaydı için çalıştır
    import data_ingestion_service
    try:
        success = data_ingestion_service.import_and_process_segments(recording_id, json_path)
        if success:
            storage.update_recording_status(recording_id, "completed")

            # Arka planda bireysel segment tarama tetikle
            try:
                import auto_scan_service
                import threading
                # Yarış durumunu engellemek için senkron durum güncellemesi yapıyoruz
                storage.update_recording_step_status(recording_id, auto_scan_status='processing', identification_status='processing')
                _run_id = storage.get_latest_run_id(recording_id)
                if _run_id:
                    from db import get_connection
                    conn = get_connection()
                    conn.execute("""
                        UPDATE speaker_segments 
                        SET verification_status = 'processing' 
                        WHERE diarization_run_id = ? 
                          AND verified_person_id IS NULL 
                          AND (verification_status IS NULL OR verification_status != 'verified')
                    """, (_run_id,))
                    conn.commit()
                    conn.close()
                threading.Thread(target=auto_scan_service.run_auto_scan, args=(recording_id,), name="AutoScanOnUpload", daemon=True).start()
            except Exception as scan_err:
                print(f"Otomatik eslestirme tetiklenirken uyari: {scan_err}")

            # ARKA PLANDA OTOMATİK AI ANALİZİ — tek ortak fonksiyon (generate_summaries.py)
            # kullanılır, aynı mantık pipeline_service.py'deki başlangıç taramasıyla paylaşılır.
            try:
                import generate_summaries
                threading.Thread(
                    target=generate_summaries.generate_analyses_for_recording,
                    args=(recording_id,),
                    kwargs={"log_prefix": "AI-AutoGen"},
                    name="AIAnalysisOnUpload",
                    daemon=True
                ).start()
            except Exception as ai_err:
                print(f"AI analiz thread'i baslatilirken uyari: {ai_err}")

            return {
                "status": "success",
                "recording_id": recording_id,
                "file_name": filename,
                "message": "Kayıt başarıyla yüklendi ve tüm segmentler işlendi!"
            }
        else:
            storage.update_recording_status(recording_id, "failed", error_message="Segmentler işlenemedi.")
            raise HTTPException(status_code=500, detail="Segmentlerin işlenmesi ve kesilmesi başarısız oldu.")
    except HTTPException:
        raise
    except Exception as err:
        storage.update_recording_status(recording_id, "failed", error_message=str(err))
        raise HTTPException(status_code=500, detail=str(err))

# ----------------------------
# AUDIO FILE SERVING
# ----------------------------
@app.get("/audio/{filename}")
def get_audio(filename: str):
    """Veritabanındaki gerçek yola göre ses dosyasını servis eder."""
    import sqlite3
    from db import get_connection
    conn = get_connection()
    cur = conn.cursor()
    row = cur.execute("SELECT file_path FROM recordings WHERE file_name = ?", (filename,)).fetchone()
    conn.close()

    if row and Path(row['file_path']).exists():
        return FileResponse(row['file_path'])

    # Fallback: AUDIO_DIR içinde tara
    file_path = AUDIO_DIR / filename
    if file_path.exists():
        return FileResponse(file_path)

    raise HTTPException(status_code=404, detail="Audio file not found")

# ----------------------------
# RESULT ENDPOINT (Analiz Et, İyileştir ve Kaydet)
# ----------------------------
@app.get("/job-result/{recording_id}")
def job_result(recording_id: int, force: bool = False):
    """Transkripti işler ve DB'ye kaydeder.
    force=False (varsayılan): Mevcut run varsa onu döner, yeni run OLUŞTURMAZ.
    force=True: Bilinçli yeniden analiz — yeni run oluşturur (karşılaştırma senaryosu).
    """
    recording = storage.get_recording(recording_id)
    if not recording: return {"status": "not_found"}

    # MÜKERRER RUN KORUMASI: Mevcut run varsa ve force=False ise, yeni run oluşturma
    existing_run_id = storage.get_latest_run_id(recording_id)
    if existing_run_id and not force:
        segments = storage.get_segments_by_run(existing_run_id)
        if segments:
            print(f"[job-result] {recording['file_name']} zaten işlenmiş (Run ID: {existing_run_id}). Mevcut veri döndürülüyor.")
            return {
                "status": "success",
                "file_name": recording["file_name"],
                "run_id": existing_run_id,
                "message": "Mevcut transkript verisi kullanıldı. Yeniden işlemek için ?force=true ekleyin."
            }

    # Ham JSON dosyasını ara (Farklı isimlendirme formatlarını destekle)
    file_path = Path(recording['file_path'])
    potential_names = [
        TRANSCRIPT_DIR / f"{recording_id}_result.json",
        TRANSCRIPT_DIR / f"{file_path.stem}.json",
        TRANSCRIPT_DIR / f"{file_path.stem}_result.json"
    ]

    result_json = None
    for p in potential_names:
        if p.exists():
            result_json = p
            break

    if not result_json:
        return {"status": "error", "message": f"Transcript JSON bulunamadı: {file_path.stem}"}

    # 1. İşlem Kaydı Aç (Diarization Run) — Sadece force=True veya henüz run yoksa
    run_id = storage.add_diarization_run(recording_id=recording_id)

    import data_ingestion_service
    # 2. Ham veriyi servis ile iyileştir (Merge işlemi yapılır)
    processed_segments = data_ingestion_service.process_whisper_json(
        str(result_json)
    )

    # 3. İyileştirilmiş veriyi veritabanına kaydet
    full_text = ""
    for seg in processed_segments:
        storage.add_speaker_segment(run_id=run_id, data=seg)
        speaker = seg.get('speaker_label', seg.get('speaker', 'Bilinmeyen'))
        text = seg.get('text', seg.get('transcript_text', ''))
        full_text += f"{speaker}: {text}\n"

    # 4. DURUMU GÜNCELLE
    storage.update_recording_status(recording_id, "completed")
    print(f"✨ {recording['file_name']} transkript işleme başarıyla TAMAMLANDI (Yeni Run ID: {run_id}).")

    return {
        "status": "success",
        "file_name": recording["file_name"],
        "run_id": run_id,
        "message": "Transkript DB'ye işlendi." + (" (Yeni run oluşturuldu — karşılaştırma modu)" if force else "")
    }

@app.get("/analyze/{recording_id}")
async def analyze_recording(recording_id: int, type: str = "summary_general"):
    analysis_type = type

    # 1. Önce veritabanında bu analiz var mı diye bak (Caching — 0 token harcanır)
    # Not: kayıt hatalı/yarım kalmış bir denemeyse (is_analysis_error) cache sayılmaz,
    # aksi halde kullanıcı butona tıklayınca eski hata mesajını "sonuç" diye görürdü.
    import llm_service
    existing_result = storage.get_ai_analysis(recording_id, analysis_type)
    if existing_result and not llm_service.is_analysis_error(existing_result):
        return {"status": "success", "result": existing_result, "cached": True}

    # 2. Kaydı bul
    recording = storage.get_recording(recording_id)
    if not recording:
        return {"status": "error", "message": "Kayıt bulunamadı"}

    # 3. En son analizi ve segmentleri al
    run_id = storage.get_latest_run_id(recording_id)
    if not run_id:
        return {"status": "error", "message": "Bu kayıt için henüz transkript verisi bulunamadı."}

    segments = storage.get_segments_by_run(run_id)

    # 4. TOKEN OPTİMİZASYONU: Transkripti temizleyerek gönder
    full_text = llm_service.clean_transcript_for_llm(segments)

    # 5. Gemini'ye gönder (token limitleri llm_service tarafından uygulanır)
    # NOT: Bu çağrı senkron/bloklayan bir ağ isteği — ayrı bir thread'e almazsak
    # (asyncio.to_thread) tüm sunucu (diğer kayıtların istekleri dahil) bu cevap
    # dönene kadar donar. Farklı kayıtların özetleri birbirini bu yüzden bekletiyordu.
    result = await asyncio.to_thread(llm_service.analyze_transcript, full_text, analysis_type)

    # 6. Sonucu veritabanına kaydet (hata mesajlarını kaydetme)
    if result and len(result) > 20 and not llm_service.is_analysis_error(result):
        storage.save_ai_analysis(recording_id, analysis_type, result)

        try:
            from generate_summaries import ANALYSIS_TYPES
            all_exist = all(
                storage.get_ai_analysis(recording_id, _atype) and not llm_service.is_analysis_error(storage.get_ai_analysis(recording_id, _atype))
                for _atype in ANALYSIS_TYPES
            )
            if all_exist:
                storage.update_recording_step_status(recording_id, summary_status='completed')
        except Exception as st_err:
            print(f"Summary status update error: {st_err}")
    else:
        storage.update_recording_step_status(recording_id, summary_status='failed')

    return {"status": "success", "result": result, "cached": False}

@app.get("/recording-detail/{recording_id}")
def recording_detail(recording_id: int):
    recording = storage.get_recording(recording_id)
    if not recording: return {"status": "not_found"}

    # 1. Önce veritabanında transkript var mı bak
    run_id = storage.get_latest_run_id(recording_id)

    # 2. Eğer DB boşsa TRANSCRIPT_DIR içinde JSON ara
    if not run_id:
        file_path = Path(recording['file_path'])
        potential_json = TRANSCRIPT_DIR / f"{file_path.stem}.json"
        if not potential_json.exists():
             potential_json = TRANSCRIPT_DIR / f"{file_path.stem}_result.json"

        if potential_json.exists():
            import_segments_to_db(recording_id, potential_json)
            run_id = storage.get_latest_run_id(recording_id)

    segments = []
    if run_id:
        segments = storage.get_segments_by_run(run_id)
        for s in segments:
            s['start'] = s.pop('start_time')
            s['end'] = s.pop('end_time')
            s['text'] = s.pop('transcript_text')
            s['speaker'] = s.pop('speaker_label')

    # Eğer süre verisi eksikse veya 0 ise, hesaplayıp veritabanına kaydet
    duration = recording.get("duration_seconds")
    if duration is None or duration == 0:
        import data_ingestion_service
        duration = data_ingestion_service.get_audio_duration(recording['file_path'])
        if duration is None and segments:
            duration = max(s['end'] for s in segments) if segments else None
        if duration is not None:
            try:
                from db import get_connection
                conn = get_connection()
                cur = conn.cursor()
                cur.execute("UPDATE recordings SET duration_seconds = ? WHERE id = ?", (duration, recording_id))
                conn.commit()
                conn.close()
                recording["duration_seconds"] = duration
                print(f"[API] Recording #{recording_id} suresi dinamik olarak guncellendi: {duration:.2f} sn")
            except Exception as e:
                print(f"[API] Kayit suresi dinamik guncellenirken hata: {e}")

    # 3. Mevcut AI Analizlerini de topla
    ai_results = {}
    analysis_types = ["summary_general", "summary_topic", "risk_assessment", "terms", "decisions", "actions", "open_questions"]
    for t in analysis_types:
        cached = storage.get_ai_analysis(recording_id, t)
        if cached:
            ai_results[t] = cached

    # Arka planda aktif tarama var mı kontrol et
    auto_scan_active = any(
        t.name and any(x in t.name for x in ["AutoScan", "BgScan", "GlobalIdentify"])
        for t in threading.enumerate()
        if t.is_alive()
    )

    diarization_runs = storage.get_diarization_runs_by_recording(recording_id)

    return {
        "id": recording_id,
        "file_name": recording["file_name"],
        "status": recording["status"],
        "duration": recording["duration_seconds"],
        "transcription_status": recording.get("transcription_status", "pending"),
        "identification_status": recording.get("identification_status", "pending"),
        "summary_status": recording.get("summary_status", "pending"),
        "auto_scan_status": recording.get("auto_scan_status", "pending"),
        "segments": segments,
        "ai_results": ai_results,
        "auto_scan_active": auto_scan_active,
        "diarization_runs": diarization_runs
    }

@app.post("/recording/{recording_id}/diarization-run/{run_id}/activate")
def activate_diarization_run(recording_id: int, run_id: int):
    recording = storage.get_recording(recording_id)
    if not recording:
        raise HTTPException(status_code=404, detail="Kayıt bulunamadı.")

    runs = storage.get_diarization_runs_by_recording(recording_id)
    run_ids = [r['id'] for r in runs]
    if run_id not in run_ids:
        raise HTTPException(status_code=404, detail="Diarization sürümü bulunamadı.")

    storage.set_active_diarization_run(recording_id, run_id)
    return {"status": "success", "message": f"Diarization sürümü {run_id} başarıyla aktif edildi."}

@app.post("/recording/{recording_id}/auto-scan")
def trigger_manual_auto_scan(recording_id: int):
    """Kayıt için manuel olarak otomatik tarama/eşleştirme işlemini tetikler."""
    recording = storage.get_recording(recording_id)
    if not recording:
        raise HTTPException(status_code=404, detail="Kayıt bulunamadı.")
        
    run_id = storage.get_latest_run_id(recording_id)
    if not run_id:
        raise HTTPException(status_code=400, detail="Bu kayıt için henüz transkript verisi bulunamadı.")
        
    import person_assignment_service
    person_assignment_service.start_background_scan(run_id)
    
    return {
        "status": "success",
        "message": "Otomatik tarama işlemi manuel olarak başlatıldı."
    }

@app.post("/recording/{recording_id}/add-diarization")
async def add_diarization_to_recording(recording_id: int, json_file: UploadFile = File(...)):
    recording = storage.get_recording(recording_id)
    if not recording:
        raise HTTPException(status_code=404, detail="Kayıt bulunamadı.")

    json_path = TRANSCRIPT_DIR / f"{recording_id}_{uuid.uuid4().hex[:8]}_{json_file.filename}"
    try:
        json_bytes = await json_file.read()
        with open(json_path, "wb") as f:
            f.write(json_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"JSON dosyası kaydedilemedi: {e}")

    import data_ingestion_service
    try:
        success = data_ingestion_service.import_and_process_segments(recording_id, json_path)
        if success:
            storage.update_recording_status(recording_id, "completed")

            try:
                import auto_scan_service
                import threading
                # Yarış durumunu engellemek için senkron durum güncellemesi yapıyoruz
                storage.update_recording_step_status(recording_id, auto_scan_status='processing', identification_status='processing')
                _run_id = storage.get_latest_run_id(recording_id)
                if _run_id:
                    from db import get_connection
                    conn = get_connection()
                    conn.execute("""
                        UPDATE speaker_segments 
                        SET verification_status = 'processing' 
                        WHERE diarization_run_id = ? 
                          AND verified_person_id IS NULL 
                          AND (verification_status IS NULL OR verification_status IN ('processing', 'completed'))
                    """, (_run_id,))
                    conn.commit()
                    conn.close()
                threading.Thread(target=auto_scan_service.run_auto_scan, args=(recording_id,), name="AutoScanOnAddDiarization", daemon=True).start()
            except Exception as scan_err:
                print(f"Otomatik eslestirme tetiklenirken uyari: {scan_err}")

            return {
                "status": "success",
                "message": "Yeni diarization sürümü başarıyla yüklendi ve aktif edildi!"
            }
        else:
            raise HTTPException(status_code=500, detail="Diarization transkripti işlenemedi.")
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))

@app.delete("/recording/{recording_id}")
def delete_recording_endpoint(recording_id: int):
    success, message = storage.delete_recording(recording_id)
    if not success:
        raise HTTPException(status_code=404, detail=message)
    return {"status": "success", "message": message}


@app.delete("/person/{person_id}")
def delete_person_endpoint(person_id: int):
    """Kişiyi SQLite ve Qdrant'tan tamamen temizleyen manuel silme uç noktası."""
    success, message = storage.delete_person(person_id)
    if not success:
        raise HTTPException(status_code=500, detail=message)
    return {"status": "success", "message": message}


# ----------------------------
# LIST JOBS ENDPOINT
# ----------------------------
active_tasks = set()

@app.get("/jobs")
def list_jobs():
    """Sadece mevcut kayıtları listeler, arka planda işlem başlatmaz."""
    return storage.get_all_recordings()

# ----------------------------
# LIVE PREVIEW ENDPOINTS
# ----------------------------
@app.get("/raw-files")
def list_raw_files():
    """data/raw klasöründeki dosyaları listeler."""
    files = []
    if not TRANSCRIPT_DIR.exists():
        return []
    for f in TRANSCRIPT_DIR.iterdir():
        if f.is_file():
            files.append({
                "name": f.name,
                "size": f.stat().st_size,
                "modified": f.stat().st_mtime
            })
    return sorted(files, key=lambda x: x['modified'], reverse=True)

@app.get("/raw-content/{filename}")
def get_raw_content(filename: str):
    """Belirli bir ham dosyanın içeriğini getirir."""
    file_path = TRANSCRIPT_DIR / filename
    if not file_path.exists():
        return {"error": "File not found"}

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            if filename.endswith(".json"):
                return json.load(f)
            return {"content": f.read()}
    except Exception as e:
        return {"error": str(e)}

@app.get("/preview-processed/{filename}")
def preview_processed(filename: str):
    """Veritabanına dokunmadan anlık işlem önizlemesi sunar."""
    import data_ingestion_service
    file_path = TRANSCRIPT_DIR / filename
    if not file_path.exists():
        return {"error": "File not found"}

    if not filename.endswith(".json"):
        return {"error": "Only JSON files can be previewed as processed"}

    audio_path = AUDIO_DIR / f"{Path(filename).stem}.wav"
    if not audio_path.exists():
        audio_path = AUDIO_DIR / f"{Path(filename).stem}.mp3"

    processed_segments = data_ingestion_service.process_whisper_json(
        str(file_path)
    )
    return {
        "filename": filename,
        "result": processed_segments
    }

from pydantic import BaseModel

class PersonCreate(BaseModel):
    name: str
    role: str = "Konuşmacı"

class EnrollRequest(BaseModel):
    segment_id: int
    person_name: str

@app.get("/persons")
def list_persons():
    return storage.get_all_persons()

@app.get("/persons-detail")
def list_persons_detail():
    """Konuşmacıları istatistikleriyle birlikte döner."""
    from db import get_connection
    conn = get_connection()
    cur = conn.cursor()

    query = """
        SELECT p.*,
               (SELECT COUNT(DISTINCT d.recording_id) FROM speaker_segments s
                JOIN diarization_runs d ON s.diarization_run_id = d.id
                WHERE s.verified_person_id = p.id) as recording_count,
               (SELECT SUM(COALESCE(s.duration_seconds, s.end_time - s.start_time, 0)) FROM speaker_segments s
                WHERE s.verified_person_id = p.id) as total_duration,
               (SELECT MAX(r.created_at) FROM recordings r
                JOIN diarization_runs d ON r.id = d.recording_id
                JOIN speaker_segments s ON d.id = s.diarization_run_id
                WHERE s.verified_person_id = p.id) as last_activity,
               (SELECT COUNT(*) FROM person_voice_samples WHERE person_id = p.id AND is_active = 1) as qdrant_sample_count
        FROM persons p
        ORDER BY p.full_name
    """
    rows = cur.execute(query).fetchall()
    conn.close()

    return [dict(row) for row in rows]

@app.post("/persons")
def create_person(person: PersonCreate):
    person_id = storage.add_person(full_name=person.name)
    return {"id": person_id, "status": "created"}

@app.post("/enroll-speaker")
def enroll_speaker(req: EnrollRequest):
    """Kişi atama isteğini PersonAssignmentService'e yönlendirir."""
    import person_assignment_service

    success, message = person_assignment_service.enroll_person_from_segment(
        req.segment_id,
        req.person_name
    )

    if not success:
        raise HTTPException(status_code=500, detail=message)

    return {
        "status": "success",
        "message": message
    }

# ----------------------------
# SYNC ENDPOINT
# ----------------------------
@app.post("/sync-recordings")
def sync_recordings(background: bool = True):
    """data/audio klasöründeki sesleri tarayıp DB'ye ekler ve arka planda işlemeyi başlatır."""
    import sqlite3
    from db import get_connection

    conn = get_connection()
    cur = conn.cursor()

    existing_files = [row['file_name'] for row in cur.execute("SELECT file_name FROM recordings").fetchall()]

    synced_count = 0
    for f in AUDIO_DIR.iterdir():
        if f.is_file() and f.suffix.lower() in ['.wav', '.mp3', '.m4a']:
            if f.name not in existing_files:
                f_path = str(f.absolute())

                storage.add_recording(
                    file_name=f.name,
                    file_path=f_path,
                    status="uploaded"
                )
                synced_count += 1

    conn.commit()
    conn.close()
    return {"status": "success", "synced_count": synced_count}

def import_segments_to_db(recording_id, json_path):
    """JSON içeriğini speaker_segments tablosuna aktarır (konuşmacıları birleştirerek)."""
    import data_ingestion_service
    return data_ingestion_service.import_and_process_segments(recording_id, json_path)

@app.get("/global-stats")
def global_stats():
    import sqlite3
    from db import get_connection
    from collections import Counter
    import re

    conn = get_connection()
    cur = conn.cursor()

    all_text = cur.execute("SELECT transcript_text FROM speaker_segments").fetchall()
    total_words = 0
    words_list = []
    stop_words = {'ve', 'bir', 'bu', 'ne', 'da', 'de', 'için', 'mi', 'mı', 'çok', 'her', 'şey', 'ki', 'ama', 'en', 'ise', 'kadar'}

    for row in all_text:
        text_val = row['transcript_text'] if row['transcript_text'] is not None else ""
        txt = text_val.lower()
        parts = re.findall(r'\w+', txt)
        total_words += len(parts)
        words_list.extend([w for w in parts if len(w) > 3 and w not in stop_words])

    top_keywords = [item[0] for item in Counter(words_list).most_common(10)]

    total_persons = cur.execute("SELECT COUNT(*) FROM persons").fetchone()[0]

    analyzed_count = cur.execute("SELECT COUNT(DISTINCT recording_id) FROM ai_analysis").fetchone()[0]

    unidentified_row = cur.execute("""
        SELECT COUNT(DISTINCT speaker_label)
        FROM speaker_segments
        WHERE verified_person_id IS NULL
        AND (speaker_label LIKE '%Bilinmeyen%' OR speaker_label LIKE 'SPEAKER_%')
    """).fetchone()
    unidentified_count = unidentified_row[0] if unidentified_row else 0

    top_speaker_row = cur.execute("""
        SELECT p.full_name, COUNT(*) as count
        FROM speaker_segments s
        JOIN persons p ON s.verified_person_id = p.id
        GROUP BY p.full_name
        ORDER BY count DESC LIMIT 1
    """).fetchone()

    top_speaker = top_speaker_row['full_name'] if top_speaker_row else "Tanımlanmadı"
    stats = cur.execute("SELECT COUNT(*) as total, SUM(duration_seconds) as duration FROM recordings").fetchone()
    top_speakers_rows = cur.execute("""
        SELECT p.full_name, SUM(COALESCE(s.duration_seconds, s.end_time - s.start_time, 0)) as total_duration
        FROM speaker_segments s
        JOIN persons p ON s.verified_person_id = p.id
        GROUP BY p.full_name
        ORDER BY total_duration DESC
        LIMIT 5
    """).fetchall()
    top_speakers = [{"name": r['full_name'], "count": round(r['total_duration'] / 60, 1)} for r in top_speakers_rows]

    conn.close()

    return {
        "total_records": stats['total'] or 0,
        "total_persons": total_persons,
        "analyzed_count": analyzed_count,
        "unidentified_count": unidentified_count,
        "top_speakers": top_speakers,
        "top_keywords": top_keywords
    }

@app.post("/chat/{recording_id}")
async def chat_with_recording(recording_id: int, payload: dict):
    question = payload.get("question")
    if not question:
        raise HTTPException(status_code=400, detail="Soru boş olamaz.")

    # Önceki tur(lar) — takip sorularında bağlam korunsun diye arayüzden gönderiliyor.
    history = payload.get("history")

    recording = storage.get_recording(recording_id)
    if not recording:
        raise HTTPException(status_code=404, detail="Kayıt bulunamadı.")

    run_id = storage.get_latest_run_id(recording_id)
    if not run_id:
        return {"status": "error", "message": "Henüz transkript verisi yok."}

    segments = storage.get_segments_by_run(run_id)

    import llm_service
    full_text = llm_service.clean_transcript_for_llm(segments)

    # NOT: analyze_recording'deki ile aynı sebepten, Gemini çağrısı ayrı thread'e alınıyor.
    answer = await asyncio.to_thread(llm_service.ask_question_about_transcript, full_text, question, history)

    not_found = llm_service.NOT_FOUND_MARKER in answer

    return {"answer": answer, "not_found": not_found}

# ----------------------------
# UNIDENTIFIED SEGMENTS ENDPOINT
# ----------------------------
@app.get("/unidentified-segments")
def get_unidentified_segments():
    """Sistemdeki tüm tanımlanmamış (Bilinmeyen/SPEAKER_) konuşmacı segmentlerini döner."""
    from db import get_connection
    conn = get_connection()
    cur = conn.cursor()

    query = """
        SELECT s.id as segment_id, s.speaker_label, s.start_time, s.end_time,
               s.duration_seconds, s.transcript_text, s.confidence,
               s.diarization_run_id as run_id,
               r.id as recording_id, r.file_name, r.file_path, r.duration_seconds as recording_duration
        FROM speaker_segments s
        JOIN diarization_runs d ON s.diarization_run_id = d.id
        JOIN recordings r ON d.recording_id = r.id
        WHERE s.verified_person_id IS NULL
        AND s.auto_person_id IS NULL
        AND (s.speaker_label LIKE '%Bilinmeyen%' OR s.speaker_label LIKE 'SPEAKER_%')
        ORDER BY r.file_name, s.speaker_label, s.start_time
    """
    rows = cur.execute(query).fetchall()

    groups = {}
    for row in rows:
        row_dict = dict(row)
        key = f"{row_dict['recording_id']}_{row_dict['speaker_label']}"

        if key not in groups:
            groups[key] = {
                "recording_id": row_dict["recording_id"],
                "file_name": row_dict["file_name"],
                "recording_duration": row_dict["recording_duration"],
                "speaker_label": row_dict["speaker_label"],
                "run_id": row_dict["run_id"],
                "segment_count": 0,
                "total_duration": 0,
                "segments": []
            }

        groups[key]["segment_count"] += 1
        groups[key]["total_duration"] += row_dict["duration_seconds"] or (row_dict["end_time"] - row_dict["start_time"])
        groups[key]["segments"].append({
            "id": row_dict["segment_id"],
            "start_time": row_dict["start_time"],
            "end_time": row_dict["end_time"],
            "duration": row_dict["duration_seconds"] or (row_dict["end_time"] - row_dict["start_time"]),
            "text": row_dict["transcript_text"],
            "confidence": row_dict["confidence"]
        })

    persons = cur.execute("SELECT id, full_name FROM persons ORDER BY full_name").fetchall()

    conn.close()

    return {
        "groups": list(groups.values()),
        "persons": [dict(p) for p in persons],
        "total_unidentified": len(groups)
    }

@app.post("/batch-identify")
def batch_identify(payload: dict):
    """Bir konuşmacı etiketindeki tüm segmentleri belirli bir kişiye atar."""
    run_id = payload.get("run_id")
    speaker_label = payload.get("speaker_label")
    person_name = payload.get("person_name")
    segment_id = payload.get("segment_id")

    if not all([run_id, speaker_label, person_name]):
        raise HTTPException(status_code=400, detail="Eksik parametre")

    import person_assignment_service

    if segment_id:
        # İsim ve Ses çakışması kontrolü (Akıllı Vektör Kontrolü)
        success, conflict_msg = person_assignment_service.check_voice_name_conflict(segment_id, person_name)
        if not success:
            raise HTTPException(status_code=400, detail=conflict_msg)

        success, message = person_assignment_service.enroll_person_from_segment(
            segment_id, person_name
        )
        if not success:
            raise HTTPException(status_code=500, detail=message)

        return {"status": "success", "message": message}
    else:
        person_id = storage.add_person(full_name=person_name)

        person_assignment_service.start_background_scan(run_id)

        return {
            "status": "success",
            "message": f"{person_name} başarıyla atandı. Diğer doğrulanmamış segmentler arka planda taranıyor."
        }


@app.post("/segment/{segment_id}/confirm")
def confirm_segment_endpoint(segment_id: int):
    """
    Arayüzden 'Onayla' butonuna basıldığında çalışır.
    1. SQLite'ta verification_status → 'verified' yapar
    2. Bireysel Vektör Tarama Tetikler!
    """
    seg = storage.get_segment(segment_id)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment bulunamadı.")

    success, result = storage.confirm_segment(segment_id)
    if not success:
        raise HTTPException(status_code=400, detail=result)

    person_id = result

    # Aynı run + aynı etikette, BAĞIMSIZ OLARAK ZATEN aynı kişiye (auto_person_id)
    # otomatik eşleşmiş diğer segmentleri de onayla. Farklı kişiye eşleşmiş,
    # belirsiz (ambiguous) veya hiç taranmamış segmentlere dokunulmaz — onlar
    # kendi başlarına, tek tek çözülmek zorunda kalır.
    cascaded_ids = []
    run_id = seg.get('diarization_run_id')
    old_label = seg.get('speaker_label')
    if run_id and old_label:
        cascaded_ids = storage.confirm_segments_by_label_and_person(run_id, old_label, person_id)

    # Ses referansını (embedding üretme + Qdrant'a yazma) arka planda yap —
    # isim/onay ekrana hemen düşsün diye kullanıcıyı bu adım için bekletmiyoruz.
    # Her segment başarıyla eklendiğinde, bu kişinin başka kayıtlarda daha önce
    # 'Bilinmeyen' kalmış segmentlerini de geriye dönük olarak kontrol ediyoruz.
    def _run_quality_gate(seg_ids=[segment_id] + cascaded_ids, p_id=person_id):
        import quality_gate
        import person_assignment_service
        for seg_id in seg_ids:
            result = quality_gate.quality_gate_and_feedback(seg_id, p_id)
            if result.get('status') == 'success' and result.get('vector'):
                person_assignment_service.rescan_unknown_segments_against_vector(
                    result['vector'], p_id, exclude_recording_id=result.get('recording_id')
                )

    threading.Thread(target=_run_quality_gate, name=f"QualityGate-Seg{segment_id}", daemon=True).start()

    return {
        "status": "success",
        "message": "Segment ve aynı kişiye önerilmiş diğer segmentler başarıyla doğrulandı." if cascaded_ids else "Segment başarıyla doğrulandı.",
        "verification_status": "verified",
        "quality_gate": {"status": "processing"}
    }


@app.post("/segment/{segment_id}/edit")
def edit_segment_endpoint(segment_id: int, payload: dict):
    """
    Arayüzden 'Düzenle' veya 'Kişi Ata' yapıldığında çalışır.
    """
    person_id = payload.get("person_id")
    person_name = payload.get("person_name")

    if not person_id and not person_name:
        raise HTTPException(status_code=400, detail="person_id veya person_name gereklidir.")

    seg = storage.get_segment(segment_id)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment bulunamadı.")

    run_id = seg.get('diarization_run_id')

    # Bu segment daha önce bir öneriye (auto_matched) veya bir doğrulamaya
    # (verified) sahip miydi? Öyleyse bu düzenleme sadece bu segmenti ilgilendiren
    # bireysel bir düzeltmedir — aynı etiketteki diğer segmentlere yayılmaz.
    # Segment hiç işlenmemiş/Bilinmeyen ise (taze bir "Kişi Ata"), o zaman bu
    # kullanıcının o etiketin tamamı için verdiği bilinçli bir karardır ve
    # aynı etiketteki diğer segmentlere de uygulanır (mevcut davranış korunur).
    is_fresh_assignment = seg.get('auto_person_id') is None and seg.get('verified_person_id') is None

    if person_name:
        person_name = person_name.strip()
        if not person_name:
            raise HTTPException(status_code=400, detail="Geçersiz isim.")

        # İsim ve Ses çakışması kontrolü (Akıllı Vektör Kontrolü)
        import person_assignment_service
        success, conflict_msg = person_assignment_service.check_voice_name_conflict(segment_id, person_name)
        if not success:
            raise HTTPException(status_code=400, detail=conflict_msg)

        person_id = storage.add_person(full_name=person_name)

    success, result = storage.edit_segment_person(segment_id, person_id)
    if not success:
        raise HTTPException(status_code=500, detail="Segment güncellenemedi.")

    cascaded_ids = []
    old_label = seg.get('speaker_label')
    if run_id and old_label:
        if is_fresh_assignment:
            # Taze atama: kullanıcı bilerek o etiketin tamamı için karar verdi.
            storage.update_segments_by_label_manual(run_id, old_label, person_id)
        else:
            # Zaten önerisi/durumu olan bir segment düzenleniyor: sadece aynı
            # kişiye (auto_person_id) bağımsız olarak zaten eşleşmiş diğer
            # segmentleri de doğrula, farklı/belirsiz olanlara dokunma.
            cascaded_ids = storage.confirm_segments_by_label_and_person(run_id, old_label, person_id)

    # Ses referansını (embedding üretme + Qdrant'a yazma) arka planda yap —
    # isim ekrana hemen düşsün diye kullanıcıyı bu adım için bekletmiyoruz.
    # Her segment başarıyla eklendiğinde, bu kişinin başka kayıtlarda daha önce
    # 'Bilinmeyen' kalmış segmentlerini de geriye dönük olarak kontrol ediyoruz.
    def _run_quality_gate(seg_ids=[segment_id] + cascaded_ids, p_id=person_id):
        import quality_gate
        import person_assignment_service
        for seg_id in seg_ids:
            result = quality_gate.quality_gate_and_feedback(seg_id, p_id)
            if result.get('status') == 'success' and result.get('vector'):
                person_assignment_service.rescan_unknown_segments_against_vector(
                    result['vector'], p_id, exclude_recording_id=result.get('recording_id')
                )

    threading.Thread(target=_run_quality_gate, name=f"QualityGate-Seg{segment_id}", daemon=True).start()

    if is_fresh_assignment:
        message = "Segment ve aynı etiketli diğer segmentler başarıyla güncellendi."
    elif cascaded_ids:
        message = "Segment ve aynı kişiye önerilmiş diğer segmentler başarıyla güncellendi."
    else:
        message = "Segment başarıyla güncellendi."

    return {
        "status": "success",
        "message": message,
        "verification_status": "verified",
        "quality_gate": {"status": "processing"}
    }


if __name__ == "__main__":
    import uvicorn
    from pathlib import Path
    # Sadece python dosyalarındaki değişikliklerde reload olması, DB/ses dosyaları yazıldığında sunucunun restart atmaması için:
    uvicorn.run(
        "app:app", 
        host="127.0.0.1", 
        port=8000, 
        reload=True,
        reload_dirs=[str(Path(__file__).resolve().parent)],
        reload_excludes=["*.db", "*.wav", "*.mp3", "*.json", "**/data/*", "**/vector_db/*"]
    )
