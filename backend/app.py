from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Header
from fastapi.responses import FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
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
VIDEO_DIR = DATA_DIR / "videos"
TRANSCRIPT_DIR = DATA_DIR / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

VIDEO_EXTENSIONS = {'.mp4', '.mkv', '.avi', '.mov', '.flv', '.m4v', '.webm'}
BROWSER_NATIVE_VIDEO_EXTS = {'.mp4', '.webm', '.m4v', '.mov'}
VIDEO_MIME_MAP = {
    '.mp4': 'video/mp4',
    '.m4v': 'video/mp4',
    '.webm': 'video/webm',
    '.mov': 'video/quicktime',
}

from fastapi.staticfiles import StaticFiles

# Gerekli klasörleri oluştur
for d in [AUDIO_DIR, VIDEO_DIR, TRANSCRIPT_DIR]:
    d.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_ffmpeg_exe() -> str:
    """Sistemde kurulu ffmpeg varsa onu, yoksa imageio-ffmpeg içindeki binary'i döner."""
    import shutil
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def save_video_for_playback(file_bytes: bytes, original_filename: str, rec_uuid: str) -> str:
    """
    Video dosyasını tarayıcıda oynatılabilir biçimde data/videos/ içine kaydeder.
    .mp4/.webm/.m4v/.mov doğrudan saklanır; .mkv/.avi/.flv otomatik .mp4'e dönüştürülür.
    """
    import subprocess
    ext = os.path.splitext(original_filename or "")[1].lower()
    if ext in BROWSER_NATIVE_VIDEO_EXTS:
        video_path = str(VIDEO_DIR / f"{rec_uuid}{ext}")
        with open(video_path, "wb") as f:
            f.write(file_bytes)
        return video_path

    # Tarayıcının doğrudan oynatamadığı video formatını H.264/AAC .mp4'e dönüştür
    temp_raw = str(VIDEO_DIR / f"temp_{rec_uuid}{ext or '.bin'}")
    mp4_path = str(VIDEO_DIR / f"{rec_uuid}.mp4")
    try:
        with open(temp_raw, "wb") as f:
            f.write(file_bytes)
        cmd = [
            get_ffmpeg_exe(), '-y', '-i', temp_raw,
            '-c:v', 'libx264', '-preset', 'fast', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-movflags', '+faststart',
            mp4_path,
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return mp4_path
    finally:
        if os.path.exists(temp_raw):
            os.remove(temp_raw)


def extract_wav_from_video(video_path: str, wav_output_path: str) -> None:
    """Kaydedilmiş video dosyasından 16kHz mono .wav ses çıkarır."""
    import subprocess
    cmd = [
        get_ffmpeg_exe(), '-y', '-i', video_path,
        '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1',
        wav_output_path,
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

# Ses dosyalarını dışarıya açıyoruz
app.mount("/audio", StaticFiles(directory=str(AUDIO_DIR)), name="audio")

# Frontend arayüzünü kök dizinden servis ediyoruz
@app.get("/")
def serve_index():
    return FileResponse(Path(__file__).resolve().parent / "index.html")

# ----------------------------
# MODAL ARKA PLAN TRANSKRİPSİYON İŞLEYİCİ
# ----------------------------
def _process_audio_via_modal(
    recording_id: int,
    audio_path: str,
    language: str = "tr",
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
):
    """Ses dosyasını Modal GPU'da çözer, DB'ye işler ve otomatik analizleri tetikler."""
    import modal_service
    import data_ingestion_service

    try:
        storage.update_recording_step_status(
            recording_id, transcription_status="processing", status="processing"
        )

        # 1. Modal GPU üzerinde WhisperX + Pyannote çalıştır
        transcript_data = modal_service.transcribe_audio_with_modal(
            audio_path=audio_path,
            language=language,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )

        # 2. Dönen JSON'u data/raw klasörüne kaydet
        json_path = TRANSCRIPT_DIR / f"{Path(audio_path).stem}.json"
        modal_service.save_modal_transcript(transcript_data, json_path)

        # 3. Segmentleri SQLite veritabanına aktar
        success = data_ingestion_service.import_and_process_segments(recording_id, json_path)
        if not success:
            storage.update_recording_step_status(recording_id, transcription_status="failed")
            storage.update_recording_status(
                recording_id, "failed", error_message="Modal transkript segmentleri işlenemedi."
            )
            return

        storage.update_recording_status(recording_id, "completed")
        print(f"[Modal-Pipeline] Recording #{recording_id} transkripsiyonu tamamlandı.")

        # 4. Arka planda konuşmacı eşleştirme (ECAPA + Qdrant)
        try:
            import auto_scan_service
            storage.update_recording_step_status(
                recording_id, auto_scan_status="processing", identification_status="processing"
            )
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
            threading.Thread(
                target=auto_scan_service.run_auto_scan,
                args=(recording_id,),
                name=f"AutoScanOnModal-{recording_id}",
                daemon=True,
            ).start()
        except Exception as scan_err:
            print(f"[Modal-Pipeline] Otomatik eşleştirme başlatılırken uyarı: {scan_err}")

        # 5. Arka planda Gemini AI analizleri
        try:
            import generate_summaries
            threading.Thread(
                target=generate_summaries.generate_analyses_for_recording,
                args=(recording_id,),
                kwargs={"log_prefix": "AI-AutoGen"},
                name=f"AIAnalysisOnModal-{recording_id}",
                daemon=True,
            ).start()
        except Exception as ai_err:
            print(f"[Modal-Pipeline] AI analiz başlatılırken uyarı: {ai_err}")

    except Exception as err:
        print(f"[Modal-Pipeline] Hata (Recording #{recording_id}): {err}")
        storage.update_recording_step_status(recording_id, transcription_status="failed")
        storage.update_recording_status(recording_id, "failed", error_message=str(err))


# ----------------------------
# UPLOAD ENDPOINT
# ----------------------------
@app.post("/upload-audio")
async def upload_audio(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    min_speakers: Optional[int] = Form(None),
    max_speakers: Optional[int] = Form(None),
    workspace_id: Optional[int] = Form(None),
):
    import hashlib
    file_bytes = await file.read()
    audio_hash = hashlib.sha256(file_bytes).hexdigest()

    # Departmanın varsayılan dilini kullan (açıkça verilmediyse)
    effective_lang = (language or "").strip() or "tr"
    if not language and workspace_id is not None:
        ws = storage.get_workspace(workspace_id)
        if ws and ws.get("default_language"):
            effective_lang = ws["default_language"]

    # Ham içerik hash'ine göre (departman bazlı) duplicate kontrolü
    existing = storage.get_recording_by_hash(audio_hash, workspace_id=workspace_id)
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()

    if existing:
        existing_id = existing["id"]
        # Eski kayıt videosuz saklandıysa ve kullanıcı şimdi aynı videoyu yüklediyse videoyu bağla
        if ext in VIDEO_EXTENSIONS and (not existing.get("video_path") or not Path(existing["video_path"]).exists()):
            try:
                saved_vid = save_video_for_playback(file_bytes, filename, str(uuid.uuid4())[:8])
                storage.update_recording_video_path(existing_id, saved_vid)
                existing["video_path"] = saved_vid
                print(f"[Upload-Audio] Mevcut kayıt #{existing_id} için video dosyası eklendi: {saved_vid}")
            except Exception as vid_err:
                print(f"[Upload-Audio] Mevcut kayda video eklenirken uyarı: {vid_err}")

        existing_run = storage.get_latest_run_id(existing_id)
        if not existing_run and existing.get("status") != "processing":
            print(f"[Upload-Audio] Recording #{existing_id} daha önce başarısız olmuş/işlenmemiş; Modal tekrar tetikleniyor.")
            storage.update_recording_step_status(
                existing_id, transcription_status="processing", status="processing"
            )
            threading.Thread(
                target=_process_audio_via_modal,
                args=(existing_id, existing["file_path"], effective_lang, min_speakers, max_speakers),
                name=f"ModalTranscribe-{existing_id}",
                daemon=True,
            ).start()
            return {
                "recording_id": existing_id,
                "filename": os.path.basename(existing["file_path"]),
                "file_name": existing["file_name"],
                "status": "processing",
                "message": "Kayıt Modal GPU üzerinde tekrar işlenmeye başlandı."
            }

        print(f"[Upload-Audio] Audio hash {audio_hash} exists (ID: {existing_id}). Reusing recording.")
        return {
            "recording_id": existing_id,
            "filename": os.path.basename(existing["file_path"]),
            "file_name": existing["file_name"],
            "status": existing["status"],
            "message": "Bu kayıt bu departmanda zaten mevcut."
        }

    rec_uuid = str(uuid.uuid4())[:8]
    saved_video_path = None

    if ext in VIDEO_EXTENSIONS:
        # Video dosyasını data/videos/ içinde sakla, içinden 16kHz mono .wav çıkar
        saved_filename = f"{rec_uuid}.wav"
        saved_path = str(AUDIO_DIR / saved_filename)
        try:
            saved_video_path = save_video_for_playback(file_bytes, filename, rec_uuid)
            extract_wav_from_video(saved_video_path, saved_path)
        except Exception as e:
            if saved_video_path and os.path.exists(saved_video_path):
                os.remove(saved_video_path)
            raise HTTPException(status_code=500, detail=f"Video işlenemedi / ses ayrıştırılamadı (ffmpeg hatası): {e}")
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
        status="processing",
        audio_hash=audio_hash,
        video_path=saved_video_path,
        workspace_id=workspace_id,
    )
    storage.update_recording_step_status(recording_id, transcription_status="processing")

    # Arka planda Modal WhisperX + Diarization başlat
    threading.Thread(
        target=_process_audio_via_modal,
        args=(recording_id, saved_path, effective_lang, min_speakers, max_speakers),
        name=f"ModalTranscribe-{recording_id}",
        daemon=True,
    ).start()

    return {
        "recording_id": recording_id,
        "filename": saved_filename,
        "file_name": file.filename,
        "status": "processing",
        "message": "Ses dosyası yüklendi ve Modal GPU üzerinde işlenmeye başlandı."
    }

@app.post("/upload-diarization")
async def upload_diarization(
    audio_file: UploadFile = File(...),
    json_file: UploadFile = File(...),
    workspace_id: Optional[int] = Form(None),
):
    """Arayüzden gelen ses ve JSON transkriptini kaydeder ve Ingestion sürecini tetikler."""
    import hashlib
    audio_bytes = await audio_file.read()
    audio_hash = hashlib.sha256(audio_bytes).hexdigest()

    # 1. Ham içerik hash'ine göre (departman bazlı) duplicate kontrolü yapıyoruz.
    existing = storage.get_recording_by_hash(audio_hash, workspace_id=workspace_id)
    orig_filename = audio_file.filename
    orig_ext = os.path.splitext(orig_filename)[1].lower()

    if existing:
        recording_id = existing['id']
        audio_path = existing['file_path']
        filename = os.path.basename(audio_path)
        if orig_ext in VIDEO_EXTENSIONS and (not existing.get("video_path") or not Path(existing["video_path"]).exists()):
            try:
                saved_vid = save_video_for_playback(audio_bytes, orig_filename, str(uuid.uuid4())[:8])
                storage.update_recording_video_path(recording_id, saved_vid)
                print(f"[Upload-Diarization] Mevcut kayıt #{recording_id} için video eklendi: {saved_vid}")
            except Exception as vid_err:
                print(f"[Upload-Diarization] Mevcut kayda video eklenirken uyarı: {vid_err}")
        print(f"[Upload-Diarization] Audio hash {audio_hash} exists (ID: {recording_id}). Reusing recording.")
        storage.update_recording_status(recording_id, "uploaded")
    else:
        # Ses dosyasını diskte sakla (video ise videoyu da data/videos/ içinde koru)
        filename = orig_filename
        ext = orig_ext
        saved_video_path = None

        if ext in VIDEO_EXTENSIONS:
            wav_filename = os.path.splitext(filename)[0] + ".wav"
            audio_path = str(AUDIO_DIR / wav_filename)
            rec_uuid = str(uuid.uuid4())[:8]

            try:
                saved_video_path = save_video_for_playback(audio_bytes, filename, rec_uuid)
                extract_wav_from_video(saved_video_path, audio_path)
            except Exception as e:
                if saved_video_path and os.path.exists(saved_video_path):
                    os.remove(saved_video_path)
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
                audio_hash=audio_hash,
                video_path=saved_video_path,
                workspace_id=workspace_id,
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
# VIDEO FILE SERVING (Range / 206 destekli)
# ----------------------------
@app.get("/video/{recording_id}")
def get_video(recording_id: int):
    """Kayıt için saklanan video dosyasını (ileri/geri sarma destekli) servis eder."""
    recording = storage.get_recording(recording_id)
    if not recording or not recording.get("video_path"):
        raise HTTPException(status_code=404, detail="Bu kayıt için video dosyası bulunamadı.")

    video_path = Path(recording["video_path"])
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video dosyası diskte bulunamadı.")

    media_type = VIDEO_MIME_MAP.get(video_path.suffix.lower(), "video/mp4")
    return FileResponse(str(video_path), media_type=media_type)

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
    available_translation_langs = storage.get_available_translation_langs(run_id) if run_id else []
    has_video = bool(recording.get("video_path") and Path(recording["video_path"]).exists())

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
        "diarization_runs": diarization_runs,
        "available_translation_langs": available_translation_langs,
        "has_video": has_video,
        "video_url": f"/video/{recording_id}" if has_video else None
    }

# ----------------------------
# TRANSLATION ENDPOINTS (0 LLM TOKEN — deep-translator + SQLite Cache)
# ----------------------------
@app.get("/translation-languages")
def list_translation_languages():
    """deep-translator tarafından desteklenen tüm dilleri döner."""
    import translation_service
    langs = translation_service.get_supported_languages()
    return {"languages": langs, "total": len(langs)}


@app.post("/translate/{recording_id}")
async def translate_recording(recording_id: int, payload: dict):
    """Kaydın aktif transkript segmentlerini hedef dile çevirir ve SQLite'ta önbelleğe alır."""
    import translation_service

    target_lang = (payload.get("target_lang") or "").strip()
    force = bool(payload.get("force", False))

    if not target_lang:
        raise HTTPException(status_code=400, detail="target_lang parametresi gereklidir.")

    if not translation_service.is_valid_language(target_lang):
        raise HTTPException(status_code=400, detail=f"Desteklenmeyen dil kodu: {target_lang}")

    recording = storage.get_recording(recording_id)
    if not recording:
        raise HTTPException(status_code=404, detail="Kayıt bulunamadı.")

    run_id = storage.get_latest_run_id(recording_id)
    if not run_id:
        raise HTTPException(status_code=400, detail="Bu kayıt için henüz transkript verisi bulunamadı.")

    segments = storage.get_segments_by_run(run_id)
    if not segments:
        return {
            "status": "success",
            "recording_id": recording_id,
            "run_id": run_id,
            "target_lang": target_lang,
            "cached": True,
            "available_langs": storage.get_available_translation_langs(run_id),
            "translations": {}
        }

    # 1. Önbellekte hazır olan çevirileri getir
    cached_map = {} if force else storage.get_translations_by_run(run_id, target_lang)

    # 2. Eksik olan segmentleri bul
    missing_segments = [
        (seg["id"], seg.get("transcript_text") or "")
        for seg in segments
        if seg["id"] not in cached_map
    ]

    if not missing_segments:
        return {
            "status": "success",
            "recording_id": recording_id,
            "run_id": run_id,
            "target_lang": target_lang,
            "cached": True,
            "available_langs": storage.get_available_translation_langs(run_id),
            "translations": {str(k): v for k, v in cached_map.items()}
        }

    # 3. Eksik segmentleri ayrı thread'de çevir (her biten bloğu anında SQLite'a kaydeder)
    def _save_batch(batch_items):
        storage.save_segment_translations(batch_items, target_lang)

    try:
        newly_translated = await asyncio.to_thread(
            translation_service.translate_segments,
            missing_segments,
            target_lang,
            on_batch_done=_save_batch,
        )
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Çeviri başarısız oldu: {err}")

    for seg_id, tr_text in newly_translated:
        cached_map[seg_id] = tr_text

    return {
        "status": "success",
        "recording_id": recording_id,
        "run_id": run_id,
        "target_lang": target_lang,
        "cached": False,
        "available_langs": storage.get_available_translation_langs(run_id),
        "translations": {str(k): v for k, v in cached_map.items()}
    }


# ----------------------------
# EXPORT ENDPOINT (TXT, DOCX, PDF, SRT, JSON — Orijinal / Çeviri / Yan Yana)
# ----------------------------
@app.get("/export/{recording_id}")
async def export_recording(
    recording_id: int,
    format: str = "txt",
    mode: str = "original",
    lang: Optional[str] = None,
):
    """Kaydın transkriptini seçilen formatta ve dil modunda dosya olarak indirir."""
    import export_service
    import translation_service

    fmt = (format or "txt").lower().strip()
    export_mode = (mode or "original").lower().strip()
    target_lang = (lang or "").strip() or None

    if fmt not in export_service.SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Desteklenmeyen format: {fmt}. Desteklenenler: {', '.join(sorted(export_service.SUPPORTED_FORMATS))}",
        )
    if export_mode not in export_service.SUPPORTED_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Desteklenmeyen mod: {export_mode}. Desteklenenler: original, translated, bilingual",
        )

    recording = storage.get_recording(recording_id)
    if not recording:
        raise HTTPException(status_code=404, detail="Kayıt bulunamadı.")

    # Sunucu taraflı KVKK kontrolü: kaydın departmanında dışa aktarım kapalıysa reddet
    if recording.get("workspace_id"):
        ws = storage.get_workspace(recording["workspace_id"])
        if ws and not ws.get("allow_export", True):
            raise HTTPException(
                status_code=403,
                detail=f"{ws['code']} ({ws['name']}) departman ortamında KVKK politikası gereği dışa aktarım kapalıdır.",
            )

    run_id = storage.get_latest_run_id(recording_id)
    if not run_id:
        raise HTTPException(status_code=400, detail="Bu kayıt için henüz transkript verisi bulunamadı.")

    segments = storage.get_segments_by_run(run_id)
    if not segments:
        raise HTTPException(status_code=400, detail="İndirilecek transkript segmenti bulunamadı.")

    translations_map = {}
    lang_name = None

    if export_mode in ("translated", "bilingual"):
        if not target_lang:
            raise HTTPException(status_code=400, detail="Çeviri indirmek için 'lang' parametresi gereklidir.")
        if not translation_service.is_valid_language(target_lang):
            raise HTTPException(status_code=400, detail=f"Desteklenmeyen dil kodu: {target_lang}")

        langs_list = translation_service.get_supported_languages()
        lang_entry = next((item for item in langs_list if item["code"] == target_lang), None)
        lang_name = lang_entry["name"] if lang_entry else target_lang.upper()

        translations_map = storage.get_translations_by_run(run_id, target_lang)
        missing_segments = [
            (seg["id"], seg.get("transcript_text") or "")
            for seg in segments
            if seg["id"] not in translations_map
        ]

        if missing_segments:
            def _save_batch(batch_items):
                storage.save_segment_translations(batch_items, target_lang)

            try:
                newly_translated = await asyncio.to_thread(
                    translation_service.translate_segments,
                    missing_segments,
                    target_lang,
                    on_batch_done=_save_batch,
                )
                for seg_id, tr_text in newly_translated:
                    translations_map[seg_id] = tr_text
            except Exception as err:
                raise HTTPException(status_code=500, detail=f"Çeviri hazırlanamadı: {err}")

    try:
        file_bytes, mime_type, download_name = await asyncio.to_thread(
            export_service.generate_export,
            recording,
            segments,
            fmt,
            export_mode,
            target_lang,
            lang_name,
            translations_map,
        )
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Dosya oluşturulamadı: {err}")

    headers = {
        "Content-Disposition": export_service.build_content_disposition(download_name)
    }
    return Response(content=file_bytes, media_type=mime_type, headers=headers)


# ----------------------------
# LIVE SUBTITLES ENDPOINT (WebVTT — Orijinal / Çeviri / İki Dil)
# ----------------------------
@app.get("/subtitles/{recording_id}.vtt")
async def get_subtitles_vtt(
    recording_id: int,
    mode: str = "original",
    lang: Optional[str] = None,
    show_speaker: bool = True,
):
    """Video oynatıcıdaki <track> etiketi için akıllı 2 satırlık WebVTT (.vtt) altyazı döner."""
    import export_service
    import translation_service

    sub_mode = (mode or "original").lower().strip()
    target_lang = (lang or "").strip() or None

    if sub_mode not in export_service.SUPPORTED_MODES:
        raise HTTPException(status_code=400, detail=f"Desteklenmeyen altyazı modu: {sub_mode}")

    recording = storage.get_recording(recording_id)
    if not recording:
        raise HTTPException(status_code=404, detail="Kayıt bulunamadı.")

    run_id = storage.get_latest_run_id(recording_id)
    if not run_id:
        return Response(content=b"WEBVTT\n\n", media_type="text/vtt; charset=utf-8")

    segments = storage.get_segments_by_run(run_id)
    if not segments:
        return Response(content=b"WEBVTT\n\n", media_type="text/vtt; charset=utf-8")

    translations_map = {}
    if sub_mode in ("translated", "bilingual"):
        if not target_lang:
            raise HTTPException(status_code=400, detail="Çeviri altyazısı için 'lang' parametresi gereklidir.")
        if not translation_service.is_valid_language(target_lang):
            raise HTTPException(status_code=400, detail=f"Desteklenmeyen dil kodu: {target_lang}")

        translations_map = storage.get_translations_by_run(run_id, target_lang)
        missing_segments = [
            (seg["id"], seg.get("transcript_text") or "")
            for seg in segments
            if seg["id"] not in translations_map
        ]
        if missing_segments:
            def _save_batch(batch_items):
                storage.save_segment_translations(batch_items, target_lang)

            try:
                newly_translated = await asyncio.to_thread(
                    translation_service.translate_segments,
                    missing_segments,
                    target_lang,
                    on_batch_done=_save_batch,
                )
                for seg_id, tr_text in newly_translated:
                    translations_map[seg_id] = tr_text
            except Exception as err:
                raise HTTPException(status_code=500, detail=f"Altyazı çevirisi hazırlanamadı: {err}")

    vtt_bytes = export_service.generate_vtt(
        segments=segments,
        mode=sub_mode,
        translations_map=translations_map,
        show_speaker=show_speaker,
    )
    return Response(
        content=vtt_bytes,
        media_type="text/vtt; charset=utf-8",
        headers={"Cache-Control": "no-cache"},
    )


# ----------------------------
# ENTERPRISE WORKSPACES / DEPARTMAN ORTAMLARI ENDPOINTS
# ----------------------------
from pydantic import BaseModel as _WorkspaceBaseModel
from typing import List as _WorkspaceList


class WorkspaceMemberPayload(_WorkspaceBaseModel):
    full_name: str
    email: Optional[str] = None
    role: str = "member"  # "admin" | "member"


class WorkspacePayload(_WorkspaceBaseModel):
    name: str
    code: str
    source_type: str = "manual"           # "manual" | "auto_folder"
    watch_folder_path: Optional[str] = None
    ai_mode: str = "local"                # "local" | "cloud"
    default_language: str = "tr"          # "tr" | "en"
    allow_export: bool = True
    members: _WorkspaceList[WorkspaceMemberPayload] = []


def _validate_workspace_payload(payload: WorkspacePayload):
    name = (payload.name or "").strip()
    code = (payload.code or "").strip().upper()
    if not name:
        raise HTTPException(status_code=400, detail="Ortam / Departman adı zorunludur.")
    if not code:
        raise HTTPException(status_code=400, detail="Departman kodu zorunludur (örn. BT-01).")
    if payload.source_type not in ("manual", "auto_folder"):
        raise HTTPException(status_code=400, detail="Geçersiz kayıt kaynağı seçimi.")

    watch_folder = (payload.watch_folder_path or "").strip() or None
    if payload.source_type == "auto_folder" and not watch_folder:
        raise HTTPException(
            status_code=400,
            detail="Otomatik Klasör İzleme seçildiğinde klasör yolu girilmelidir (örn. /kayitlar/bt/).",
        )

    if payload.ai_mode not in ("local", "cloud"):
        raise HTTPException(status_code=400, detail="AI modu 'local' veya 'cloud' olmalıdır.")
    if payload.default_language not in ("tr", "en"):
        raise HTTPException(status_code=400, detail="Varsayılan dil 'tr' veya 'en' olmalıdır.")

    cleaned_members = []
    for m in payload.members:
        fn = (m.full_name or "").strip()
        if not fn:
            continue
        role = m.role if m.role in ("admin", "member") else "member"
        cleaned_members.append({
            "full_name": fn,
            "email": (m.email or "").strip() or None,
            "role": role,
        })

    return {
        "name": name,
        "code": code,
        "source_type": payload.source_type,
        "watch_folder_path": watch_folder if payload.source_type == "auto_folder" else None,
        "ai_mode": payload.ai_mode,
        "default_language": payload.default_language,
        "allow_export": bool(payload.allow_export),
        "members": cleaned_members,
    }


@app.get("/workspaces")
def list_workspaces():
    """Tüm departman / kurumsal çalışma ortamlarını döner."""
    return storage.get_all_workspaces()


@app.post("/workspaces")
def create_workspace_endpoint(payload: WorkspacePayload):
    """Sabit 5 alanlı şablonla yeni bir kurumsal departman ortamı oluşturur."""
    import sqlite3
    clean = _validate_workspace_payload(payload)
    try:
        ws = storage.create_workspace(**clean)
        return {"status": "success", "workspace": ws}
    except sqlite3.IntegrityError:
        raise HTTPException(
            status_code=400,
            detail=f"'{clean['code']}' departman kodu zaten kullanılıyor. Lütfen benzersiz bir kod girin.",
        )


@app.put("/workspaces/{workspace_id}")
def update_workspace_endpoint(workspace_id: int, payload: WorkspacePayload):
    """Mevcut bir departman ortamının ayarlarını günceller."""
    import sqlite3
    clean = _validate_workspace_payload(payload)
    try:
        ws = storage.update_workspace(workspace_id, **clean)
        if not ws:
            raise HTTPException(status_code=404, detail="Departman ortamı bulunamadı.")
        return {"status": "success", "workspace": ws}
    except sqlite3.IntegrityError:
        raise HTTPException(
            status_code=400,
            detail=f"'{clean['code']}' departman kodu başka bir departmanda kullanılıyor.",
        )


@app.delete("/workspaces/{workspace_id}")
def delete_workspace_endpoint(workspace_id: int):
    """Departman ortamını siler."""
    deleted = storage.delete_workspace(workspace_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Departman ortamı bulunamadı.")
    return {"status": "success", "message": "Departman ortamı silindi."}


# ----------------------------
# 6 ADIMLI DEPARTMAN KURULUM SİHİRBAZI (ONBOARDING WIZARD) ENDPOINTS
# ----------------------------
class WizardAuthPayload(_WorkspaceBaseModel):
    employee_id: str
    password: str


class WizardMemberItem(_WorkspaceBaseModel):
    employee_id: Optional[str] = None
    full_name: str
    email: Optional[str] = None
    role: str = "employee"  # "manager" | "team_lead" | "employee"


class WizardDraftPayload(_WorkspaceBaseModel):
    manager_employee_id: str
    current_step: int = 2
    draft_data: dict = {}


class WizardCompletePayload(_WorkspaceBaseModel):
    manager_employee_id: str
    description: Optional[str] = None
    parent_unit: Optional[str] = None
    content_visibility: str = "attended_only"   # "attended_only" | "all_department"
    manager_sees_transcript: bool = True
    meeting_source: str = "meetrecall_transcript"
    members: _WorkspaceList[WizardMemberItem] = []


class WorkspaceSettingsPayload(_WorkspaceBaseModel):
    description: Optional[str] = None
    parent_unit: Optional[str] = None
    content_visibility: str = "attended_only"
    manager_sees_transcript: bool = True
    meeting_source: str = "meetrecall_transcript"
    allow_export: bool = True
    members: Optional[_WorkspaceList[WizardMemberItem]] = None


class PortalLoginPayload(_WorkspaceBaseModel):
    employee_id: str
    password: str
    portal_role: str = "employee"  # "manager" | "employee"


@app.post("/auth/login")
def portal_login(payload: PortalLoginPayload):
    """
    2 Kapılı Kurumsal Giriş (Müdür Girişi / Çalışan Girişi):
    - ID ve şifre kurum dizininden (company_employees) doğrulanır.
    - Seçilen giriş kapısı (portal_role) ile kişinin gerçek rolü karşılaştırılır.
    - Müdür: Departmanı kurulmadıysa 'needs_setup' (Adım 2'den devam), kuruluysa 'authenticated'.
    - Çalışan: Departmanı kuruluysa ve listede varsa 'authenticated'; kurulmadıysa 403.
    """
    emp_id = (payload.employee_id or "").strip()
    if not emp_id or not (payload.password or "").strip():
        raise HTTPException(status_code=400, detail="Çalışan ID ve şifre alanları zorunludur.")

    portal_role = (payload.portal_role or "employee").strip().lower()
    if portal_role not in ("manager", "employee"):
        portal_role = "employee"

    employee, err_code = storage.authenticate_employee(emp_id, payload.password)
    if err_code == "not_found":
        raise HTTPException(
            status_code=401,
            detail=f"'{emp_id.upper()}' çalışan ID'si kurum dizininde bulunamadı.",
        )
    if err_code == "invalid_password":
        raise HTTPException(status_code=401, detail="Şifre hatalı. Lütfen tekrar deneyin.")

    # Rol kapısı kontrolü (e-Okul / OBS mantığı)
    if portal_role == "manager" and not employee["is_manager"]:
        raise HTTPException(
            status_code=403,
            detail="Bu hesap Departman Müdürü yetkisine sahip değil. Lütfen 'Çalışan Girişi' sekmesini kullanın.",
        )
    if portal_role == "employee" and employee["is_manager"]:
        raise HTTPException(
            status_code=403,
            detail="Bu hesap Departman Müdürü olarak kayıtlı. Lütfen 'Müdür Girişi' sekmesini kullanın.",
        )

    dept_name = employee["department_name"]
    existing_ws = (
        storage.get_workspace_by_department_name(dept_name)
        or storage.get_workspace_by_employee_id(employee["employee_id"])
    )

    if employee["is_manager"]:
        user_obj = {**employee, "portal_role": "manager", "workspace_role": "manager"}
        if existing_ws:
            return {
                "status": "authenticated",
                "user": user_obj,
                "workspace": existing_ws,
                "message": f"Hoş geldiniz {employee['full_name']}.",
            }
        # Departman henüz kurulmamış → Kurulum Sihirbazı Adım 2'ye hazır veri dön
        dept_employees = storage.get_employees_by_department(dept_name)
        draft = storage.get_setup_draft(employee["employee_id"])
        return {
            "status": "needs_setup",
            "user": user_obj,
            "department_name": dept_name,
            "generated_code": employee["department_code"],
            "department_employees": dept_employees,
            "draft": draft,
            "message": f"'{dept_name}' departmanı henüz kurulmamış. Kurulum sihirbazı başlatılıyor.",
        }

    # Çalışan girişi
    if not existing_ws:
        raise HTTPException(
            status_code=403,
            detail=f"'{dept_name}' departman ortamı henüz müdürünüz tarafından kurulmamıştır. Kurulum tamamlandıktan sonra giriş yapabilirsiniz.",
        )

    # Çalışan departman üye listesinde mi kontrol et
    emp_id_upper = employee["employee_id"].upper()
    members = existing_ws.get("members") or []
    matched_member = next(
        (m for m in members if (m.get("employee_id") or "").upper() == emp_id_upper),
        None,
    )
    if not matched_member:
        raise HTTPException(
            status_code=403,
            detail=f"'{existing_ws['name']}' ortamında erişim yetkiniz bulunmuyor. Lütfen departman müdürünüzle iletişime geçin.",
        )

    ws_role = matched_member.get("role") or "employee"
    user_obj = {**employee, "portal_role": "employee", "workspace_role": ws_role}
    return {
        "status": "authenticated",
        "user": user_obj,
        "workspace": existing_ws,
        "message": f"Hoş geldiniz {employee['full_name']}. '{existing_ws['name']}' ortamına giriş yapıldı.",
    }


@app.get("/wizard/demo-directory")
def get_wizard_demo_directory():
    """Kurum dizinindeki hazır çalışanları (şifresiz) döner — demo testi için."""
    return {"employees": storage.get_all_company_employees()}


@app.post("/wizard/auth")
def wizard_authenticate(payload: WizardAuthPayload):
    """
    Adım 1 — Kimlik doğrulama:
    1) Çalışan ID tabloda var mı & şifre doğru mu
    2) Rolü müdür mü (çalışansa ve ortam hazırsa kendi ortamına yönlendirir)
    3) Bu departman için daha önce ortam kurulmuş mu (kurulmuşsa yeni açmaz, mevcuda yönlendirir)
    4) Kurulmamışsa hazır çalışan listesini ve varsa yarım kalmış taslağı döner
    """
    emp_id = (payload.employee_id or "").strip()
    if not emp_id or not (payload.password or "").strip():
        raise HTTPException(status_code=400, detail="Çalışan ID ve şifre alanları zorunludur.")

    employee, err_code = storage.authenticate_employee(emp_id, payload.password)
    if err_code == "not_found":
        raise HTTPException(
            status_code=401,
            detail=f"'{emp_id.upper()}' çalışan ID'si kurum dizininde bulunamadı.",
        )
    if err_code == "invalid_password":
        raise HTTPException(status_code=401, detail="Şifre hatalı. Lütfen tekrar deneyin.")

    dept_name = employee["department_name"]
    existing_ws = (
        storage.get_workspace_by_department_name(dept_name)
        or storage.get_workspace_by_employee_id(employee["employee_id"])
    )

    # Müdür olmayan çalışan: departman ortamı hazırsa otomatik o ortama düşer
    if not employee["is_manager"]:
        if existing_ws:
            return {
                "status": "redirect_existing",
                "reason": "employee_login",
                "message": f"Hoş geldiniz {employee['full_name']}! '{existing_ws['name']}' ortamına yönlendiriliyorsunuz.",
                "employee": employee,
                "workspace": existing_ws,
            }
        raise HTTPException(
            status_code=403,
            detail=f"Yeni departman ortamı kurma yetkisi yalnızca departman müdürlerine aittir. '{dept_name}' ortamı henüz kurulmamış.",
        )

    # Müdür, ancak bu departman için ortam daha önce kurulmuş → yeni ortam açma, mevcuda yönlendir
    if existing_ws:
        return {
            "status": "redirect_existing",
            "reason": "already_exists",
            "message": f"'{dept_name}' departmanı için ortam daha önce kurulmuş. Mevcut ortama yönlendiriliyorsunuz.",
            "employee": employee,
            "workspace": existing_ws,
        }

    # Yeni kurulum için hazır: tablodaki departman çalışanlarını + varsa taslağı getir
    dept_employees = storage.get_employees_by_department(dept_name)
    draft = storage.get_setup_draft(employee["employee_id"])

    return {
        "status": "ready_for_setup",
        "employee": employee,
        "department_name": dept_name,
        "generated_code": employee["department_code"],
        "department_employees": dept_employees,
        "draft": draft,
    }


@app.put("/wizard/draft")
def save_wizard_draft_endpoint(payload: WizardDraftPayload):
    """Müdür sihirbazdan yarıda çıkarsa mevcut adım ve girilen bilgileri taslak olarak kaydeder."""
    emp_raw = storage.get_employee_by_id(payload.manager_employee_id)
    if not emp_raw or not emp_raw.get("is_manager"):
        raise HTTPException(status_code=403, detail="Geçersiz müdür kimliği.")

    step = max(2, min(5, int(payload.current_step or 2)))
    storage.save_setup_draft(
        manager_employee_id=emp_raw["employee_id"],
        department_name=emp_raw["department_name"],
        current_step=step,
        draft_data=payload.draft_data or {},
    )
    return {"status": "saved", "current_step": step}


@app.delete("/wizard/draft/{manager_employee_id}")
def delete_wizard_draft_endpoint(manager_employee_id: str):
    """Kayıtlı sihirbaz taslağını siler."""
    storage.delete_setup_draft(manager_employee_id)
    return {"status": "deleted"}


@app.post("/wizard/complete")
def complete_wizard_endpoint(payload: WizardCompletePayload):
    """Adım 5 → 6: Onay sonrası departman ortamını oluşturur ve taslağı temizler."""
    emp_raw = storage.get_employee_by_id(payload.manager_employee_id)
    if not emp_raw or not emp_raw.get("is_manager"):
        raise HTTPException(status_code=403, detail="Ortam oluşturma yetkisi yalnızca departman müdürlerine aittir.")

    dept_name = emp_raw["department_name"]
    existing_ws = storage.get_workspace_by_department_name(dept_name)
    if existing_ws:
        raise HTTPException(
            status_code=409,
            detail=f"'{dept_name}' departmanı için ortam zaten kurulmuş.",
        )

    # Müdürün kendisi listede yoksa 'manager' rolüyle otomatik ekle
    members_list = []
    has_manager_in_list = False
    for m in payload.members:
        fn = (m.full_name or "").strip()
        if not fn:
            continue
        emp_id = (m.employee_id or "").strip().upper() or None
        role = m.role if m.role in ("manager", "team_lead", "employee") else "employee"
        if emp_id == emp_raw["employee_id"].upper():
            has_manager_in_list = True
            role = "manager"
        members_list.append({
            "employee_id": emp_id,
            "full_name": fn,
            "email": (m.email or "").strip() or None,
            "role": role,
        })

    if not has_manager_in_list:
        members_list.insert(0, {
            "employee_id": emp_raw["employee_id"],
            "full_name": emp_raw["full_name"],
            "email": emp_raw["email"],
            "role": "manager",
        })

    ws = storage.create_wizard_workspace(
        department_name=dept_name,
        department_code=emp_raw["department_code"],
        manager_employee_id=emp_raw["employee_id"],
        manager_name=emp_raw["full_name"],
        description=payload.description,
        parent_unit=payload.parent_unit,
        content_visibility=payload.content_visibility,
        manager_sees_transcript=payload.manager_sees_transcript,
        meeting_source=payload.meeting_source,
        members=members_list,
    )

    member_count = len(ws.get("members", []))
    return {
        "status": "success",
        "workspace": ws,
        "member_count": member_count,
        "message": f"Ortam oluşturuldu. {member_count} çalışan sisteme tanımlandı.",
    }


@app.put("/workspaces/{workspace_id}/settings")
def update_workspace_settings_endpoint(
    workspace_id: int,
    payload: WorkspaceSettingsPayload,
    x_employee_id: Optional[str] = Header(default=None),
):
    """Kurulum tamamlandıktan sonra Ortam Ayarları sayfasından değişiklik yapar (yalnızca müdür yetkisi)."""
    if x_employee_id:
        emp_raw = storage.get_employee_by_id(x_employee_id)
        if not emp_raw or not emp_raw.get("is_manager"):
            raise HTTPException(
                status_code=403,
                detail="Ortam ayarlarını yalnızca departman müdürü değiştirebilir.",
            )
    members_clean = None
    if payload.members is not None:
        members_clean = [
            {
                "employee_id": (m.employee_id or "").strip().upper() or None,
                "full_name": (m.full_name or "").strip(),
                "email": (m.email or "").strip() or None,
                "role": m.role if m.role in ("manager", "team_lead", "employee", "admin", "member") else "employee",
            }
            for m in payload.members
            if (m.full_name or "").strip()
        ]

    ws = storage.update_wizard_workspace_settings(
        workspace_id=workspace_id,
        description=payload.description,
        parent_unit=payload.parent_unit,
        content_visibility=payload.content_visibility,
        manager_sees_transcript=payload.manager_sees_transcript,
        meeting_source=payload.meeting_source,
        allow_export=payload.allow_export,
        members=members_clean,
    )
    if not ws:
        raise HTTPException(status_code=404, detail="Departman ortamı bulunamadı.")
    return {"status": "success", "workspace": ws}


# ----------------------------
# DEPARTMAN ANA EKRANI (MÜDÜR & ÇALIŞAN ÖZETİ, PANO VE HAFIZA ARAMASI)
# ----------------------------
class BoardItemCreatePayload(_WorkspaceBaseModel):
    item_type: str = "action"  # "action" | "decision" | "risk"
    content: str
    owner_name: Optional[str] = None
    recording_id: Optional[int] = None


class WorkspaceAskPayload(_WorkspaceBaseModel):
    query: str
    mode: str = "search"  # "search" (0 token anlık arama) | "ai" (Gemini departman yanıtı)


@app.get("/workspaces/{workspace_id}/overview")
def get_workspace_overview_endpoint(workspace_id: int):
    """Departman ana ekranı için KPI, zengin toplantı kartları, aksiyon/karar/risk panosu ve ekip ses durumunu döner."""
    data = storage.get_workspace_overview(workspace_id)
    if not data:
        raise HTTPException(status_code=404, detail="Departman ortamı bulunamadı.")
    return data


@app.post("/workspaces/{workspace_id}/board-items")
def create_workspace_board_item_endpoint(
    workspace_id: int,
    payload: BoardItemCreatePayload,
    x_employee_id: Optional[str] = Header(default=None),
):
    if x_employee_id:
        emp_raw = storage.get_employee_by_id(x_employee_id)
        if not emp_raw or not emp_raw.get("is_manager"):
            raise HTTPException(status_code=403, detail="Panoya yeni madde ekleme yetkisi yalnızca müdüre aittir.")
    if not (payload.content or "").strip():
        raise HTTPException(status_code=400, detail="Madde metni boş olamaz.")
    item = storage.add_workspace_board_item(
        workspace_id=workspace_id,
        item_type=payload.item_type,
        content=payload.content,
        owner_name=payload.owner_name,
        recording_id=payload.recording_id,
    )
    return {"status": "success", "item": item}


@app.patch("/workspaces/{workspace_id}/board-items/{item_id}/toggle")
def toggle_workspace_board_item_endpoint(
    workspace_id: int,
    item_id: int,
    x_employee_id: Optional[str] = Header(default=None),
):
    if x_employee_id:
        emp_raw = storage.get_employee_by_id(x_employee_id)
        if not emp_raw or not emp_raw.get("is_manager"):
            raise HTTPException(status_code=403, detail="Madde durumunu yalnızca müdür güncelleyebilir.")
    updated = storage.toggle_workspace_board_item(workspace_id, item_id)
    if not updated:
        raise HTTPException(status_code=404, detail="Madde bulunamadı.")
    return {"status": "success", "item": updated}


@app.delete("/workspaces/{workspace_id}/board-items/{item_id}")
def delete_workspace_board_item_endpoint(
    workspace_id: int,
    item_id: int,
    x_employee_id: Optional[str] = Header(default=None),
):
    if x_employee_id:
        emp_raw = storage.get_employee_by_id(x_employee_id)
        if not emp_raw or not emp_raw.get("is_manager"):
            raise HTTPException(status_code=403, detail="Madde silme yetkisi yalnızca müdüre aittir.")
    ok = storage.delete_workspace_board_item(workspace_id, item_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Madde bulunamadı.")
    return {"status": "success"}


@app.post("/workspaces/{workspace_id}/ask")
async def ask_workspace_memory_endpoint(workspace_id: int, payload: WorkspaceAskPayload):
    """Departman hafızasında anlık arama (0 token) veya Gemini ile çapraz toplantı soru-cevap."""
    query = (payload.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Arama veya soru metni boş olamaz.")

    res = storage.search_workspace_memory(workspace_id, query)
    matches = res["matches"]

    if payload.mode != "ai":
        return {
            "mode": "search",
            "query": query,
            "matches": matches,
            "answer": None,
        }

    context = res["combined_context"]
    if not context.strip():
        return {
            "mode": "ai",
            "query": query,
            "matches": matches,
            "answer": "Bu departmanda henüz analiz edilmiş toplantı kaydı veya pano maddesi bulunmuyor.",
        }

    import llm_service
    answer = await asyncio.to_thread(llm_service.ask_question_about_transcript, context, query, None)
    return {
        "mode": "ai",
        "query": query,
        "matches": matches,
        "answer": answer,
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
def list_jobs(workspace_id: Optional[int] = None):
    """Sadece mevcut kayıtları listeler (workspace_id verilirse o departmana ait kayıtları döner)."""
    recs = storage.get_all_recordings(workspace_id=workspace_id)
    for r in recs:
        r["has_video"] = bool(r.get("video_path") and Path(r["video_path"]).exists())
    return recs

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
def global_stats(workspace_id: Optional[int] = None):
    import sqlite3
    from db import get_connection
    from collections import Counter
    import re

    conn = get_connection()
    cur = conn.cursor()

    if workspace_id is not None:
        all_text = cur.execute("""
            SELECT s.transcript_text
            FROM speaker_segments s
            JOIN diarization_runs d ON s.diarization_run_id = d.id
            JOIN recordings r ON d.recording_id = r.id
            WHERE r.workspace_id = ?
        """, (workspace_id,)).fetchall()
    else:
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

    if workspace_id is not None:
        analyzed_count = cur.execute("""
            SELECT COUNT(DISTINCT a.recording_id)
            FROM ai_analysis a
            JOIN recordings r ON a.recording_id = r.id
            WHERE r.workspace_id = ?
        """, (workspace_id,)).fetchone()[0]

        unidentified_row = cur.execute("""
            SELECT COUNT(DISTINCT r.id || '_' || s.speaker_label)
            FROM speaker_segments s
            JOIN diarization_runs d ON s.diarization_run_id = d.id
            JOIN recordings r ON d.recording_id = r.id
            WHERE r.workspace_id = ?
              AND s.verified_person_id IS NULL
              AND s.auto_person_id IS NULL
              AND (s.speaker_label LIKE '%Bilinmeyen%' OR s.speaker_label LIKE 'SPEAKER_%')
        """, (workspace_id,)).fetchone()
        stats = cur.execute(
            "SELECT COUNT(*) as total, SUM(duration_seconds) as duration FROM recordings WHERE workspace_id = ?",
            (workspace_id,),
        ).fetchone()
        top_speakers_rows = cur.execute("""
            SELECT p.full_name, SUM(COALESCE(s.duration_seconds, s.end_time - s.start_time, 0)) as total_duration
            FROM speaker_segments s
            JOIN diarization_runs d ON s.diarization_run_id = d.id
            JOIN recordings r ON d.recording_id = r.id
            JOIN persons p ON s.verified_person_id = p.id
            WHERE r.workspace_id = ?
            GROUP BY p.full_name
            ORDER BY total_duration DESC
            LIMIT 5
        """, (workspace_id,)).fetchall()
    else:
        analyzed_count = cur.execute("SELECT COUNT(DISTINCT recording_id) FROM ai_analysis").fetchone()[0]

        unidentified_row = cur.execute("""
            SELECT COUNT(DISTINCT speaker_label)
            FROM speaker_segments
            WHERE verified_person_id IS NULL
              AND (speaker_label LIKE '%Bilinmeyen%' OR speaker_label LIKE 'SPEAKER_%')
        """).fetchone()
        stats = cur.execute("SELECT COUNT(*) as total, SUM(duration_seconds) as duration FROM recordings").fetchone()
        top_speakers_rows = cur.execute("""
            SELECT p.full_name, SUM(COALESCE(s.duration_seconds, s.end_time - s.start_time, 0)) as total_duration
            FROM speaker_segments s
            JOIN persons p ON s.verified_person_id = p.id
            GROUP BY p.full_name
            ORDER BY total_duration DESC
            LIMIT 5
        """).fetchall()

    unidentified_count = unidentified_row[0] if unidentified_row else 0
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
def get_unidentified_segments(workspace_id: Optional[int] = None):
    """Sistemdeki (veya seçili departmandaki) tanımlanmamış konuşmacı segmentlerini döner."""
    from db import get_connection
    conn = get_connection()
    cur = conn.cursor()

    if workspace_id is not None:
        query = """
            SELECT s.id as segment_id, s.speaker_label, s.start_time, s.end_time,
                   s.duration_seconds, s.transcript_text, s.confidence,
                   s.diarization_run_id as run_id,
                   r.id as recording_id, r.file_name, r.file_path, r.duration_seconds as recording_duration
            FROM speaker_segments s
            JOIN diarization_runs d ON s.diarization_run_id = d.id
            JOIN recordings r ON d.recording_id = r.id
            WHERE r.workspace_id = ?
              AND s.verified_person_id IS NULL
              AND s.auto_person_id IS NULL
              AND (s.speaker_label LIKE '%Bilinmeyen%' OR s.speaker_label LIKE 'SPEAKER_%')
            ORDER BY r.file_name, s.speaker_label, s.start_time
        """
        rows = cur.execute(query, (workspace_id,)).fetchall()
    else:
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
        reload_excludes=["*.db", "*.wav", "*.mp3", "*.mp4", "*.webm", "*.mkv", "*.mov", "*.m4v", "*.avi", "*.json", "**/data/*", "**/vector_db/*"]
    )
