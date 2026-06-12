from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import os, uuid, json, threading, time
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

# ----------------------------
# UPLOAD ENDPOINT
# ----------------------------
@app.post("/upload-audio")
async def upload_audio(file: UploadFile = File(...)):
    rec_uuid = str(uuid.uuid4())[:8]
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()
    
    if ext in ['.mp4', '.mkv', '.avi', '.mov', '.flv', '.m4v', '.webm']:
        # Bu bir video dosyası. Ses parçacığını .wav olarak çekelim (16kHz, mono)
        saved_filename = f"{rec_uuid}.wav"
        saved_path = str(AUDIO_DIR / saved_filename)
        temp_video_path = str(AUDIO_DIR / f"temp_{filename}")
        
        try:
            file_bytes = await file.read()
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
            file_bytes = await file.read()
            with open(saved_path, "wb") as buffer:
                buffer.write(file_bytes)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Ses dosyası kaydedilemedi: {e}")

    recording_id = storage.add_recording(
        file_name=file.filename,
        file_path=saved_path,
        status="uploaded"
    )

    return {
        "recording_id": recording_id,
        "filename": saved_filename,
        "status": "uploaded"
    }

@app.post("/upload-diarization")
async def upload_diarization(audio_file: UploadFile = File(...), json_file: UploadFile = File(...)):
    """Arayüzden gelen ses ve JSON transkriptini kaydeder ve ingestion pipeline'ını tetikler."""
    # 1. Ses dosyasını kaydet
    filename = audio_file.filename
    ext = os.path.splitext(filename)[1].lower()
    
    if ext in ['.mp4', '.mkv', '.avi', '.mov', '.flv', '.m4v', '.webm']:
        # Video dosyasını .wav formatına dönüştüreceğiz
        wav_filename = os.path.splitext(filename)[0] + ".wav"
        audio_path = str(AUDIO_DIR / wav_filename)
        temp_video_path = str(AUDIO_DIR / f"temp_{filename}")
        
        try:
            audio_bytes = await audio_file.read()
            with open(temp_video_path, "wb") as f:
                f.write(audio_bytes)
            
            import subprocess
            # ffmpeg ile videodan sesi .wav olarak çek (16kHz, mono, PCM 16-bit)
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
            audio_bytes = await audio_file.read()
            with open(audio_path, "wb") as f:
                f.write(audio_bytes)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Ses dosyası kaydedilemedi: {e}")

    # 2. JSON dosyasını kaydet
    json_path = TRANSCRIPT_DIR / json_file.filename
    try:
        json_bytes = await json_file.read()
        with open(json_path, "wb") as f:
            f.write(json_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"JSON dosyası kaydedilemedi: {e}")

    # 3. Veritabanına kaydı ekle (Mevcut ses adı varsa Clean Slate veritabanında eski run'ı silmek yerine yeni bir run ekleriz)
    try:
        import sqlite3
        from db import get_connection
        conn = get_connection()
        cur = conn.cursor()
        existing = cur.execute("SELECT id FROM recordings WHERE file_name = ?", (filename,)).fetchone()
        conn.close()
        if existing:
            print(f"ℹ️ {filename} zaten recordings tablosunda var. Yeni bir analiz oturumu (run) eklenecek.")
            recording_id = existing['id']
            storage.update_recording_status(recording_id, "uploaded")
        else:
            recording_id = storage.add_recording(
                file_name=filename,
                file_path=audio_path,
                status="uploaded"
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Veritabanına kayıt eklenirken hata: {e}")

    # 4. Ingestion pipeline'ını bu ses kaydı için anında çalıştır
    import data_ingestion_service
    try:
        success = data_ingestion_service.import_and_process_segments(recording_id, json_path)
        if success:
            storage.update_recording_status(recording_id, "completed")
            
            # Arka planda ses tanımlamayı (SpeechBrain otomatik tanımlama) tetikle
            # NOT: identify_speakers içindeki _identification_lock sayesinde pipeline_service
            # ile çakışma olmaz — aynı anda çalışan ikinci çağrı otomatik atlanır.
            try:
                import identify_speakers
                import threading
                threading.Thread(target=identify_speakers.run_speaker_identification, name="AutoIdentifyOnUpload", daemon=True).start()
            except Exception as scan_err:
                print(f"Otomatik eslestirme tetiklenirken uyari: {scan_err}")

            # ARKA PLANDA OTOMATİK AI ANALİZİ (Token Optimize Edilmiş)
            # Ses yüklendiğinde özetler otomatik üretilir ve DB'ye kaydedilir.
            # Kullanıcı arayüzde butona bastığında sonuç anında cache'ten gelir.
            def _generate_ai_analyses_optimized(rec_id):
                try:
                    import time
                    # NOT: Konuşmacı tanıma (Thread 1) ile eş zamanlı çalışır.
                    # Beklemeye gerek yok — iki thread birbirinden bağımsızdır.
                    # clean_transcript_for_llm() zaten mevcut en iyi ismi kullanır
                    # (verified_person_name > auto_person_name > speaker_label)
                    import llm_service

                    _run_id = storage.get_latest_run_id(rec_id)
                    if not _run_id:
                        print(f"[AI-AutoGen] Kayit #{rec_id} icin run_id bulunamadi, atlaniyor.")
                        return

                    _segments = storage.get_segments_by_run(_run_id)

                    # TOKEN OPTİMİZASYONU: Transkripti temizleyerek gönder
                    _full_text = llm_service.clean_transcript_for_llm(_segments)

                    if not _full_text or len(_full_text) < 20:
                        print(f"[AI-AutoGen] Kayit #{rec_id} metni cok kisa, atlaniyor.")
                        return

                    # Girdi token sayısını bir kez ölç (her analiz türünde tekrar ölçme)
                    _input_tokens = llm_service.count_tokens(_full_text)
                    print(f"[AI-AutoGen] Kayit #{rec_id} — Temizlenmis transkript: {_input_tokens:,} token")

                    _types = ["summary_general", "summary_topic", "risk_assessment", "terms"]
                    for _atype in _types:
                        # MÜKERRER ÇAĞRI KORUMASI: Zaten üretilmiş analizi tekrar üretme
                        existing = storage.get_ai_analysis(rec_id, _atype)
                        if existing:
                            is_error = any(x in existing.lower() for x in ["hata oluştu", "quota exceeded", "token güvenlik sınırı"])
                            if not is_error:
                                print(f"[AI-AutoGen] {_atype} zaten mevcut (cache) → 0 token harcanarak atlandi.")
                                continue
                            else:
                                print(f"[AI-AutoGen] {_atype} hatali kayit onariliyor...")

                        print(f"[AI-AutoGen] Kayit #{rec_id} icin '{_atype}' uretiliyor...")
                        try:
                            # Token limitleri ve loglama llm_service tarafından otomatik uygulanır
                            result = llm_service.analyze_transcript(_full_text, _atype)

                            is_result_error = any(x in result.lower() for x in ["hata oluştu", "quota exceeded", "token güvenlik sınırı"])
                            if result and len(result) > 20 and not is_result_error:
                                storage.save_ai_analysis(rec_id, _atype, result)
                                print(f"[AI-AutoGen] ✅ {_atype} basariyla kaydedildi.")
                            else:
                                print(f"[AI-AutoGen] ❌ {_atype} uretilemedi (API hatasi veya bos sonuc).")
                        except Exception as llm_err:
                            print(f"[AI-AutoGen] ❌ {_atype} uretim hatasi: {llm_err}")

                        # RATE LIMIT KORUMASI: API çağrıları arasında 1 sn bekle (gemini-flash için yeterli)
                        time.sleep(1)

                    # Oturum token raporunu logla
                    usage = llm_service.get_session_token_usage()
                    print(f"[AI-AutoGen] Kayit #{rec_id} tamamlandi — "
                          f"Oturum toplam: {usage['total_input_tokens'] + usage['total_output_tokens']:,} token, "
                          f"{usage['total_calls']} cagri")
                except Exception as gen_err:
                    print(f"[AI-AutoGen] Genel hata: {gen_err}")

            try:
                threading.Thread(target=_generate_ai_analyses_optimized, args=(recording_id,), name="AIAnalysisOnUpload", daemon=True).start()
            except Exception as ai_err:
                print(f"AI analiz thread'i baslatilirken uyari: {ai_err}")

            return {
                "status": "success",
                "recording_id": recording_id,
                "file_name": filename,
                "message": "Kayıt başarıyla yüklendi ve tüm segmentler işlendi!"
            }
        else:
            storage.update_recording_status(recording_id, "error")
            raise HTTPException(status_code=500, detail="Segmentlerin işlenmesi ve kesilmesi başarısız oldu.")
    except Exception as err:
        storage.update_recording_status(recording_id, "error")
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
        # Metni AI için birleştiriyoruz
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
    existing_result = storage.get_ai_analysis(recording_id, analysis_type)
    if existing_result:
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
    import llm_service
    full_text = llm_service.clean_transcript_for_llm(segments)
    
    # 5. Gemini'ye gönder (token limitleri llm_service tarafından uygulanır)
    result = llm_service.analyze_transcript(full_text, analysis_type)
    
    # 6. Sonucu veritabanına kaydet (hata mesajlarını kaydetme)
    is_error = any(x in result.lower() for x in ["hata oluştu", "quota exceeded", "token güvenlik sınırı"])
    if result and len(result) > 20 and not is_error:
        storage.save_ai_analysis(recording_id, analysis_type, result)
    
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
    
    # 3. Mevcut AI Analizlerini de topla (Sizin DB tablonuzdaki isimlerle)
    ai_results = {}
    analysis_types = ["summary_general", "summary_topic", "risk_assessment", "terms"]
    for t in analysis_types:
        cached = storage.get_ai_analysis(recording_id, t)
        if cached:
            ai_results[t] = cached
            
    # Arka planda aktif tarama var mı kontrol et
    auto_scan_active = any(
        t.name and "AutoScan" in t.name 
        for t in threading.enumerate() 
        if t.is_alive()
    )
            
    return {
        "id": recording_id,
        "file_name": recording["file_name"],
        "status": recording["status"],
        "duration": recording["duration_seconds"],
        "segments": segments,
        "ai_results": ai_results,
        "auto_scan_active": auto_scan_active
    }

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
# Aktif çalışan analizleri takip etmek için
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
    
    # Sadece JSON dosyaları işlenebilir (şimdilik)
    if not filename.endswith(".json"):
        return {"error": "Only JSON files can be previewed as processed"}
        
    # Ses dosyasını bulmaya çalış (önizleme için)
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
# Ağır servis importları temizlendi.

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
    
    # Kişileri ve onlara bağlı istatistikleri (Süre, Son Görülme vb.) getir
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
                WHERE s.verified_person_id = p.id) as last_activity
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
    
    # Tüm ağır işleri (Ses kesme, AI, DB kayıt) bağımsız servis halleder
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
# SYNC ENDPOINT (Klasördeki dosyaları DB'ye aktar)
# ----------------------------
@app.post("/sync-recordings")
def sync_recordings(background: bool = True):
    """data/audio klasöründeki sesleri tarayıp DB'ye ekler ve arka planda işlemeyi başlatır."""
    import sqlite3
    from db import get_connection
    
    conn = get_connection()
    cur = conn.cursor()
    
    # Mevcut dosya isimlerini çek
    existing_files = [row['file_name'] for row in cur.execute("SELECT file_name FROM recordings").fetchall()]
    
    synced_count = 0
    for f in AUDIO_DIR.iterdir():
        if f.is_file() and f.suffix.lower() in ['.wav', '.mp3', '.m4a']:
            if f.name not in existing_files:
                f_path = str(f.absolute())
                
                json_path = (TRANSCRIPT_DIR / f"{f.stem}.json") if (TRANSCRIPT_DIR / f"{f.stem}.json").exists() else (TRANSCRIPT_DIR / f"{f.stem}_result.json")
                
                # Arka plan thread başlatma mantığı tamamen kaldırıldı.
                # Sadece DB'ye kayıt yapılıyor.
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
    
    # Yeni Metrikler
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
    # En çok konuşan 5 kişiyi getir (Grafik için)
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

    # 1. Kaydı bul
    recording = storage.get_recording(recording_id)
    if not recording:
        raise HTTPException(status_code=404, detail="Kayıt bulunamadı.")

    # 2. Transkripti topla
    run_id = storage.get_latest_run_id(recording_id)
    if not run_id:
        return {"status": "error", "message": "Henüz transkript verisi yok."}

    segments = storage.get_segments_by_run(run_id)
    
    # TOKEN OPTİMİZASYONU: Transkripti temizleyerek gönder
    import llm_service
    full_text = llm_service.clean_transcript_for_llm(segments)

    # 3. Gemini'ye sor (token limitleri llm_service tarafından uygulanır)
    answer = llm_service.ask_question_about_transcript(full_text, question)

    return {"answer": answer}

# ----------------------------
# UNIDENTIFIED SEGMENTS ENDPOINT
# ----------------------------
@app.get("/unidentified-segments")
def get_unidentified_segments():
    """Sistemdeki tüm tanımlanmamış (Bilinmeyen/SPEAKER_) konuşmacı segmentlerini döner."""
    from db import get_connection
    conn = get_connection()
    cur = conn.cursor()
    
    # Tanımlanmamış segmentleri kayıt bilgileriyle birlikte getir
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
    
    # Kayıt bazında benzersiz konuşmacı etiketlerini grupla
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
    
    # Mevcut kayıtlı kişi listesini de gönder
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
    segment_id = payload.get("segment_id")  # Ses örneği için kullanılacak segment
    
    if not all([run_id, speaker_label, person_name]):
        raise HTTPException(status_code=400, detail="Eksik parametre")
    
    import person_assignment_service
    
    if segment_id:
        # Ses parmak izi oluştur ve kaydet
        success, message = person_assignment_service.enroll_person_from_segment(
            segment_id, person_name
        )
        if not success:
            raise HTTPException(status_code=500, detail=message)
            
        return {"status": "success", "message": message}
    else:
        # DB'ye kişiyi ekle
        person_id = storage.add_person(full_name=person_name)
        
        # Hızlı etiket yayılımı (Acoustic Cross-Validation kaldırıldı)
        storage.update_segments_by_label_manual(run_id, speaker_label, person_id, person_name)
        
        return {
            "status": "success", 
            "message": f"{person_name} başarıyla atandı."
        }


@app.post("/segment/{segment_id}/confirm")
def confirm_segment_endpoint(segment_id: int):
    """
    Arayüzden 'Onayla' butonuna basıldığında çalışır.
    1. SQLite'ta verification_status → 'verified' yapar
    2. Akustik Çapraz Doğrulama ve Güvenli Yayılım Tetikler!
    """
    # 0. Güncellenmeden önce segmentin mevcut bilgilerini al
    seg = storage.get_segment(segment_id)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment bulunamadı.")
    
    old_label = seg.get('speaker_label')
    run_id = seg.get('diarization_run_id')
    
    # 1. SQLite Güncelleme: auto_person_id → verified_person_id, status → 'verified'
    success, result = storage.confirm_segment(segment_id)
    if not success:
        raise HTTPException(status_code=400, detail=result)
    
    person_id = result  # confirm_segment başarılıysa person_id döner
    person = storage.get_person_by_id(person_id)
    actual_name = person['full_name'] if person else "Doğrulanmış"
    
    # 1b. Aynı etiketli tüm segmentleri SQLite üzerinde hızlıca doğrula (Etiket bazlı hızlı yayılım)
    if old_label and run_id:
        storage.update_segments_by_label_manual(run_id, old_label, person_id, actual_name)
        
    # 2. Kalite Kapısı: Sadece tıklanan segment için parmak izi kontrolü ve Qdrant kaydı
    import quality_gate
    gate_result = quality_gate.quality_gate_and_feedback(segment_id, person_id)
    
    return {
        "status": "success",
        "message": "Segment onaylandı ve tüm gruba hızlıca yayıldı.",
        "verification_status": "verified",
        "quality_gate": gate_result
    }


@app.post("/segment/{segment_id}/edit")
def edit_segment_endpoint(segment_id: int, payload: dict):
    """
    Arayüzden 'Düzenle' veya 'Kişi Ata' yapıldığında çalışır.
    Kullanıcının seçtiği yeni kişi ile günceller.
    1. SQLite'ta verified_person_id → yeni veya oluşturulan person_id, status → 'verified' yapar.
    2. Akustik Çapraz Doğrulama ve Güvenli Yayılım Tetikler!
    """
    person_id = payload.get("person_id")
    person_name = payload.get("person_name")
    
    if not person_id and not person_name:
        raise HTTPException(status_code=400, detail="person_id veya person_name gereklidir.")
    
    # 0. Güncellenmeden önce segmentin mevcut bilgilerini al (Aynı label yayılımı için)
    seg = storage.get_segment(segment_id)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment bulunamadı.")
    
    old_label = seg.get('speaker_label')
    run_id = seg.get('diarization_run_id')
    
    # İsim verilmişse veritabanından al veya oluştur
    if person_name:
        person_name = person_name.strip()
        if not person_name:
            raise HTTPException(status_code=400, detail="Geçersiz isim.")
        person_id = storage.add_person(full_name=person_name)
    # 1. SQLite Güncelleme (Bu segmenti doğrulanmış yapar)
    success, result = storage.edit_segment_person(segment_id, person_id)
    if not success:
        raise HTTPException(status_code=500, detail="Segment güncellenemedi.")
        
    person = storage.get_person_by_id(person_id)
    actual_name = person['full_name'] if person else person_name
    
    # 1b. Aynı etiketli tüm segmentleri SQLite üzerinde hızlıca doğrula (Etiket bazlı hızlı yayılım)
    if old_label and run_id:
        storage.update_segments_by_label_manual(run_id, old_label, person_id, actual_name)
        
    # 2. Kalite Kapısı: Sadece tıklanan segment için parmak izi kontrolü ve Qdrant kaydı
    import quality_gate
    gate_result = quality_gate.quality_gate_and_feedback(segment_id, person_id)
    
    return {
        "status": "success",
        "message": "Segment düzenlendi ve tüm gruba hızlıca yayıldı.",
        "verification_status": "verified",
        "quality_gate": gate_result
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)