"""
PERSON ASSIGNMENT SERVICE
--------------------------
Konuşmacı atama, kayıt ve otomatik tarama işlemlerini yönetir.
"""

import os
import threading
import storage
from quality_gate import extract_segment_embedding, MIN_DURATION_SECONDS, MIN_TRANSCRIPT_LENGTH

# İki aday arasındaki skor farkı bunun altındaysa (ikisi de eşiği geçmiş olsa
# bile) segment "ambiguous" (belirsiz) işaretlenir — otomatik seçim yapılmaz,
# kullanıcı iki adaydan birini seçer ya da kendi elle atar.
AMBIGUOUS_MARGIN = 0.10

# Otomatik eşleştirme benzerlik eşiği (auto_scan_service.py'deki THRESHOLD ile aynı değer).
THRESHOLD = 0.6


def scan_unverified_segments_in_run(run_id, threshold=0.6):
    """
    Bir diarization run'ındaki doğrulanmamış segmentleri Qdrant'tan gelen
    ses parmak izleriyle otomatik olarak eşleştirir.

    Spinning icon akışı:
      1. Tüm segmentleri 'processing' yap  → arayüzde spinner gösterilir
      2. Her segment için embedding üret + Qdrant'ta ara
      3. Eşleşme varsa auto_person_id güncelle, verification_status = 'auto_matched' / 'completed'
      4. Tamamlanınca identification_status = 'completed'
    """
    from vector_service import get_vector_service
    from db import get_connection

    print(f"[AutoScan] Run #{run_id} için otomatik tarama başlatıldı...")

    # Doğrulanmamış segmentleri getir
    conn_check = get_connection()
    run_row = conn_check.execute("SELECT recording_id FROM diarization_runs WHERE id = ?", (run_id,)).fetchone()
    conn_check.close()
    if not run_row or not storage.get_recording(run_row['recording_id']):
        print(f"[AutoScan] Run #{run_id}: Kayıt silinmiş, tarama iptal ediliyor.")
        return

    segments = storage.get_segments_by_run(run_id)
    unverified = [
        s for s in segments
        if s.get('verification_status') != 'verified'
        and s.get('verified_person_id') is None
    ]

    if not unverified:
        print(f"[AutoScan] Run #{run_id}: Taranacak doğrulanmamış segment yok.")
        # Bu run'ın kayıt ID'sini bul ve identification_status'u güncelle
        try:
            conn = get_connection()
            row = conn.execute("SELECT recording_id FROM diarization_runs WHERE id = ?", (run_id,)).fetchone()
            conn.close()
            if row:
                storage.update_recording_step_status(row['recording_id'], identification_status='completed',
                                                     auto_scan_status='completed')
        except Exception:
            pass
        return

    # 1. Tüm doğrulanmamış segmentleri 'processing' olarak işaretle → spinner
    conn = get_connection()
    cur = conn.cursor()
    for seg in unverified:
        cur.execute(
            "UPDATE speaker_segments SET verification_status = 'processing' WHERE id = ?",
            (seg['id'],)
        )
    conn.commit()

    # Bu run'a ait recording_id'yi bul
    row = conn.execute("SELECT recording_id FROM diarization_runs WHERE id = ?", (run_id,)).fetchone()
    recording_id = row['recording_id'] if row else None
    conn.close()

    if recording_id:
        storage.update_recording_step_status(recording_id, identification_status='processing',
                                             auto_scan_status='processing')

    try:
        service = get_vector_service()
    except Exception as e:
        print(f"[AutoScan] VectorService yüklenemedi: {e}")
        # Segmentleri pending'e geri çek
        conn = get_connection()
        cur = conn.cursor()
        for seg in unverified:
            cur.execute(
                "UPDATE speaker_segments SET verification_status = NULL WHERE id = ?",
                (seg['id'],)
            )
        conn.commit()
        conn.close()
        return

    # Qdrant koleksiyonunda hiç referans vektör yoksa aramanın (Qdrant sorgusunun)
    # hiç anlamı yok — kullanıcıyı beklemeden segmentleri hemen 'Bilinmeyen'
    # (completed) yap. Ancak ses parmak izlerini (segment_vector) yine de arka
    # planda üretip SQLite'a kaydediyoruz ki ileride biri referans eklediğinde
    # (rescan_unknown_segments_against_vector) bu segmentler karşılaştırılabilsin.
    try:
        collection_info = service.client.get_collection(collection_name=service.collection_name)
        if collection_info.points_count == 0:
            print(f"[AutoScan] Run #{run_id}: Qdrant koleksiyonu boş (0 nokta), aramadan segmentler tamamlanıyor "
                  f"(vektör üretimi arka planda devam edecek).")
            conn = get_connection()
            cur = conn.cursor()
            for seg in unverified:
                cur.execute(
                    "UPDATE speaker_segments SET verification_status = 'completed' WHERE id = ?",
                    (seg['id'],)
                )
            conn.commit()
            conn.close()
            if recording_id:
                storage.update_recording_step_status(recording_id, identification_status='completed',
                                                     auto_scan_status='completed')

            def _generate_vectors_in_background(segs=unverified, svc=service):
                import json
                for seg in segs:
                    seg_id = seg['id']
                    duration = seg.get('duration_seconds') or ((seg.get('end_time') or 0) - (seg.get('start_time') or 0))
                    transcript = seg.get('transcript_text') or ''
                    if duration < MIN_DURATION_SECONDS or len(transcript.strip()) < MIN_TRANSCRIPT_LENGTH:
                        continue
                    vector = extract_segment_embedding(seg, svc)
                    if not vector:
                        continue
                    try:
                        conn_bg = get_connection()
                        conn_bg.execute(
                            "UPDATE speaker_segments SET segment_vector = ? WHERE id = ?",
                            (json.dumps(vector), seg_id)
                        )
                        conn_bg.commit()
                        conn_bg.close()
                        print(f"[AutoScan BG] Segment #{seg_id} ses parmak izi arka planda üretildi ve önbelleklendi.")
                    except Exception as db_err:
                        print(f"[AutoScan BG Warning] Segment #{seg_id} parmak izi kaydetme hatası: {db_err}")
                print(f"[AutoScan BG] Run #{run_id}: Arka plan vektör üretimi tamamlandı.")

            threading.Thread(
                target=_generate_vectors_in_background,
                name=f"BgVectorGen-Run{run_id}",
                daemon=True
            ).start()

            return
    except Exception as e:
        print(f"[AutoScan] Qdrant koleksiyon boyutu kontrol edilemedi, normal akışa devam ediliyor: {e}")

    matched_count = 0
    for seg in unverified:
        seg_id = seg['id']

        # Eşzamanlı manuel atama kontrolü: Eğer tarama sürerken kullanıcı manuel atama yaptıysa bu segmenti atla
        try:
            conn_check = get_connection()
            current_state = conn_check.execute(
                "SELECT verified_person_id, verification_status FROM speaker_segments WHERE id = ?",
                (seg_id,)
            ).fetchone()
            conn_check.close()
            
            if current_state and (current_state['verified_person_id'] is not None or current_state['verification_status'] == 'verified'):
                print(f"[AutoScan] Segment #{seg_id} eşzamanlı olarak manuel doğrulandığı için atlanıyor.")
                continue
        except Exception as check_err:
            print(f"[AutoScan] Eşzamanlı doğrulama kontrol hatası (Segment #{seg_id}): {check_err}")

        # Kalite kontrolü: çok kısa veya metinsiz segmentleri atla
        duration = seg.get('duration_seconds') or ((seg.get('end_time') or 0) - (seg.get('start_time') or 0))
        transcript = seg.get('transcript_text') or ''
        if duration < MIN_DURATION_SECONDS or len(transcript.strip()) < MIN_TRANSCRIPT_LENGTH:
            # 'completed' yap ama kişi atama
            conn = get_connection()
            conn.execute(
                "UPDATE speaker_segments SET verification_status = 'completed' WHERE id = ?",
                (seg_id,)
            )
            conn.commit()
            conn.close()
            continue

        # Vektör önbelleğini kontrol et
        import json
        vector = None
        seg_vector_str = seg.get('segment_vector')
        if seg_vector_str:
            try:
                vector = json.loads(seg_vector_str)
                print(f"[AutoScan] Segment #{seg_id} ses parmak izi veritabanından (önbellekten) yüklendi.")
            except Exception as json_err:
                print(f"[AutoScan Warning] Segment #{seg_id} önbellek parse hatası: {json_err}")
                vector = None

        if not vector:
            # Embedding üret (Önbellekte yoksa ses dosyasından çıkar)
            vector = extract_segment_embedding(seg, service)
            if not vector:
                conn = get_connection()
                conn.execute(
                    "UPDATE speaker_segments SET verification_status = 'completed' WHERE id = ?",
                    (seg_id,)
                )
                conn.commit()
                conn.close()
                continue
            
            # Üretilen vektörü veritabanına kaydet
            try:
                conn = get_connection()
                conn.execute(
                    "UPDATE speaker_segments SET segment_vector = ? WHERE id = ?",
                    (json.dumps(vector), seg_id)
                )
                conn.commit()
                conn.close()
                print(f"[AutoScan] Segment #{seg_id} ses parmak izi SQLite veritabanına kaydedildi.")
            except Exception as db_save_err:
                print(f"[AutoScan Warning] Segment #{seg_id} parmak izi kaydetme hatası: {db_save_err}")

        # Qdrant'ta ara (belirsizlik kontrolü için ilk 2 adayı isteriz)
        try:
            results = service.search_speaker(vector, threshold=threshold, limit=2)
        except Exception as search_err:
            print(f"[AutoScan] Segment #{seg_id} Qdrant arama hatası: {search_err}")
            conn = get_connection()
            conn.execute(
                "UPDATE speaker_segments SET verification_status = 'completed' WHERE id = ?",
                (seg_id,)
            )
            conn.commit()
            conn.close()
            continue

        if results:
            best = results[0]
            person_id = best.get('person_id')
            score = best.get('score', 0.0)

            # Belirsizlik kontrolü: 2. bir aday da eşiği geçtiyse ve farklı bir
            # kişiyse, aradaki fark yeterince büyük değilse otomatik seçim
            # yapmayıp kullanıcıya bırakıyoruz.
            second = results[1] if len(results) > 1 else None
            if (person_id and second and second.get('person_id')
                    and second.get('person_id') != person_id
                    and (score - second.get('score', 0.0)) < AMBIGUOUS_MARGIN):
                storage.update_segment_ambiguous_match(
                    seg_id, person_id, score, second['person_id'], second.get('score', 0.0)
                )
                print(f"[AutoScan] Segment #{seg_id} → Belirsiz (Person #{person_id}: {score:.3f} vs "
                      f"Person #{second['person_id']}: {second.get('score', 0.0):.3f})")
                continue

            if person_id:
                storage.update_segment_auto_match(seg_id, person_id, score, 'auto_matched')
                matched_count += 1
                print(f"[AutoScan] Segment #{seg_id} → Person #{person_id} (skor: {score:.3f})")
            else:
                conn = get_connection()
                conn.execute(
                    "UPDATE speaker_segments SET verification_status = 'completed' WHERE id = ?",
                    (seg_id,)
                )
                conn.commit()
                conn.close()
        else:
            conn = get_connection()
            conn.execute(
                "UPDATE speaker_segments SET verification_status = 'completed' WHERE id = ?",
                (seg_id,)
            )
            conn.commit()
            conn.close()

    if recording_id:
        storage.update_recording_step_status(recording_id, identification_status='completed',
                                             auto_scan_status='completed')

    print(f"[AutoScan] Run #{run_id} tamamlandı. {matched_count}/{len(unverified)} segment eşleşti.")


def start_background_scan(run_id):
    """Arka planda otomatik tarama başlatır (daemon thread)."""
    if run_id is None:
        return

    # Not: Sistemde kayıtlı kişi olmasa bile tarama başlatılır — her segment
    # gerçek akıştan (processing -> embedding -> arama -> sonuç) geçer ki
    # spinner her zaman görünsün ve kullanıcı taramanın çalıştığını görsün.

    # Yarış durumlarını (race condition) önlemek için senkron olarak veri tabanında durumları 'processing' yapıyoruz.
    try:
        from db import get_connection
        conn = get_connection()
        cur = conn.cursor()
        
        # Bu run'a ait kaydı bul
        row = conn.execute("SELECT recording_id FROM diarization_runs WHERE id = ?", (run_id,)).fetchone()
        if row:
            recording_id = row['recording_id']
            # Doğrulanmamış segmentleri 'processing' yap
            cur.execute("""
                UPDATE speaker_segments 
                SET verification_status = 'processing' 
                WHERE diarization_run_id = ? 
                  AND verified_person_id IS NULL 
                  AND (verification_status IS NULL OR verification_status != 'verified')
            """, (run_id,))
            
            # Kayıt durumunu 'processing' yap
            cur.execute("""
                UPDATE recordings 
                SET auto_scan_status = 'processing', identification_status = 'processing' 
                WHERE id = ?
            """, (recording_id,))
            conn.commit()
        conn.close()
    except Exception as e:
        print(f"[start_background_scan] Senkron durum guncelleme hatasi: {e}")

    t = threading.Thread(
        target=scan_unverified_segments_in_run,
        args=(run_id,),
        name=f"BgScan-Run{run_id}",
        daemon=True
    )
    t.start()
    print(f"[AutoScan] Run #{run_id} için arka plan tarama thread'i başlatıldı.")


def rescan_unknown_segments_against_vector(new_vector, person_id, exclude_recording_id=None):
    """
    Bir kişiye yeni bir ses referansı eklendiğinde (Onayla/Editle/Kişi Ata sonrası)
    çağrılır: BAŞKA kayıtlarda daha önce taranıp 'Bilinmeyen' (completed, hiç eşleşme
    yok) kalmış segmentleri, Qdrant'ın tamamını yeniden aramadan, SADECE az önce
    eklenen bu TEK vektörle doğrudan karşılaştırır (cosine similarity). Sadece daha
    önce zaten bir kez taranmış (segment_vector cache'i olan) segmentlere bakar —
    embedding modelini yeniden çalıştırmaya gerek yok.

    exclude_recording_id verilirse, atamanın yapıldığı kaydın kendisi bu taramaya
    hiç dahil edilmez — sadece DİĞER kayıtlardaki Bilinmeyen'lere bakılır, aynı
    kayıt içindeki (zaten kendi akışıyla halledilen) segmentlerle karışmaz.

    Not: Bu fonksiyon mevcut tek-kayıt tarama akışına (scan_unverified_segments_in_run)
    hiç dokunmaz, ondan tamamen bağımsız, ayrı bir kontroldür.

    Not 2: İlk kayıt(lar) Qdrant'ta hiç referans yokken tarandıysa, o segmentlerin
    segment_vector'ü hiç üretilmemiş olabilir (scan_unverified_segments_in_run'daki
    "koleksiyon boş -> hızlıca Unknown'a düş" kısayolu yüzünden). Böyle segmentleri
    de geriye dönük eşleşmeden mahrum bırakmamak için, önbellekte vektörü olmayanlar
    için burada (arka plan thread'i içinde) vektör üretilip SQLite'a kaydedilir.
    """
    import json
    from db import get_connection
    from quality_gate import calculate_cosine_similarity, extract_segment_embedding

    if not new_vector:
        return

    conn = get_connection()
    if exclude_recording_id is not None:
        rows = conn.execute("""
            SELECT s.id, s.segment_vector FROM speaker_segments s
            JOIN diarization_runs d ON s.diarization_run_id = d.id
            WHERE s.verification_status = 'completed'
              AND s.verified_person_id IS NULL
              AND s.auto_person_id IS NULL
              AND d.recording_id != ?
        """, (exclude_recording_id,)).fetchall()
    else:
        rows = conn.execute("""
            SELECT id, segment_vector FROM speaker_segments
            WHERE verification_status = 'completed'
              AND verified_person_id IS NULL
              AND auto_person_id IS NULL
        """).fetchall()
    conn.close()

    if not rows:
        return

    print(f"[Rescan] {len(rows)} 'Bilinmeyen' segment, Person #{person_id} için az önce eklenen "
          f"referansla doğrudan karşılaştırılıyor...")
    matched_count = 0
    service = None

    for row in rows:
        seg_id = row['id']
        try:
            vector = json.loads(row['segment_vector']) if row['segment_vector'] else None
        except Exception:
            vector = None

        if not vector:
            # Önbellekte yok (muhtemelen ilk kayıt Qdrant boşken tarandı) — şimdi üret.
            seg = storage.get_segment(seg_id)
            if not seg:
                continue
            if service is None:
                from vector_service import get_vector_service
                service = get_vector_service()
            vector = extract_segment_embedding(seg, service)
            if not vector:
                continue
            try:
                conn2 = get_connection()
                conn2.execute(
                    "UPDATE speaker_segments SET segment_vector = ? WHERE id = ?",
                    (json.dumps(vector), seg_id)
                )
                conn2.commit()
                conn2.close()
                print(f"[Rescan] Segment #{seg_id} ses parmak izi ilk kez üretildi ve önbelleklendi.")
            except Exception as db_save_err:
                print(f"[Rescan Warning] Segment #{seg_id} parmak izi kaydetme hatası: {db_save_err}")

        score = calculate_cosine_similarity(vector, new_vector)
        if score >= THRESHOLD:
            storage.update_segment_auto_match(seg_id, person_id, score, 'auto_matched')
            matched_count += 1
            print(f"[Rescan] Segment #{seg_id} → Person #{person_id} (skor: {score:.3f}) [geriye dönük eşleşme]")

    print(f"[Rescan] Tamamlandı. {matched_count}/{len(rows)} segment yeniden eşleşti.")


def enroll_person_from_segment(segment_id, person_name):
    """
    Seçilen segmentten ses parmak izi üretir, Qdrant'a kaydeder
    ve aynı etiketli tüm segmentleri doğrulanmış olarak işaretler.
    Ardından run genelinde otomatik tarama tetikler.
    """
    import torch
    import soundfile as sf
    from vector_service import get_vector_service

    seg = storage.get_segment(segment_id)
    if not seg:
        return False, "Hata: Segment veritabanında bulunamadı."

    try:
        audio_path = seg['file_path']
        if not os.path.exists(audio_path):
            return False, f"Hata: Ses dosyası bulunamadı: {audio_path}"

        info = sf.info(audio_path)
        fs = info.samplerate
        start_sample = int(seg['start_time'] * fs)
        end_sample = int(seg['end_time'] * fs)
        frames_to_read = end_sample - start_sample

        data, _ = sf.read(audio_path, frames=frames_to_read, start=start_sample)

        if len(data.shape) == 1:
            signal = torch.from_numpy(data).unsqueeze(0).float()
        else:
            signal = torch.from_numpy(data).T.float()

        service = get_vector_service()
        vector = service.get_embedding((signal, fs))

        if not vector:
            return False, "Hata: Ses parmak izi üretilemedi."

        # Kişiyi kaydet / getir
        person_id = storage.add_person(full_name=person_name)

        # Kalite kontrolü geçiyorsa Qdrant'a yaz
        duration = seg.get('duration_seconds') or ((seg.get('end_time') or 0) - (seg.get('start_time') or 0))
        transcript = seg.get('transcript_text') or ''
        is_overlap = "OVERLAP" in (seg.get('speaker_label') or '').upper()

        if duration >= MIN_DURATION_SECONDS and len(transcript.strip()) >= MIN_TRANSCRIPT_LENGTH and not is_overlap:
            sample_quality = "excellent" if duration >= 6.0 else "good"

            # Bu segment daha önce (aynı ya da başka) bir kişiye referans olarak
            # eklenmiş miydi? Öyleyse eski (artık geçersiz) referansı Qdrant'tan
            # ve SQLite'tan temizle — bir segmentin albümde en fazla bir referansı
            # olmalı, aksi halde düzeltilen yanlış atamalar kalıcı çöp olarak kalır.
            try:
                old_samples = storage.get_active_voice_samples_by_segment(segment_id)
                for old_sample in old_samples:
                    service.delete_point(old_sample['qdrant_point_id'])
                    storage.deactivate_voice_sample(old_sample['id'])
                    print(f"[Enroll] Segment #{segment_id} için eski ses referansı temizlendi "
                          f"(Point: {old_sample['qdrant_point_id'][:8]}...).")
            except Exception as cleanup_err:
                print(f"[Enroll Warning] Eski referans temizlenirken hata: {cleanup_err}")

            point_id = service.upsert_speaker(
                person_id=person_id,
                person_name=person_name,
                vector=vector,
                payload={
                    "segment_id": segment_id,
                    "recording_id": seg.get('recording_id'),
                    "duration_seconds": round(duration, 2),
                    "sample_quality": sample_quality
                }
            )

            storage.add_person_voice_sample(
                person_id=person_id,
                segment_id=segment_id,
                qdrant_point_id=point_id,
                sample_quality=sample_quality
            )

            # Bu kişi başka kayıtlarda daha önce 'Bilinmeyen' kalmış olabilir —
            # arka planda (isteğe hemen cevap dönebilmek için) geriye dönük kontrol et.
            threading.Thread(
                target=rescan_unknown_segments_against_vector,
                args=(vector, person_id),
                kwargs={"exclude_recording_id": seg.get('recording_id')},
                name=f"RescanUnknown-Person{person_id}",
                daemon=True
            ).start()

        # Aynı label'daki tüm segmentleri doğrudan bu kişiye doğrulanmış (verified) olarak ata
        run_id = seg['diarization_run_id']
        old_label = seg['speaker_label']
        storage.update_segments_by_label_manual(run_id, old_label, person_id)

        print(f"[Enroll] {person_name} başarıyla kaydedildi. Aynı gruptaki tüm segmentler güncellendi.")
        return True, f"{person_name} başarıyla kaydedildi. Aynı gruptaki tüm segmentler güncellendi."

    except Exception as e:
        print(f"[Enroll ERROR] {e}")
        return False, f"Beklenmedik bir hata oluştu: {str(e)}"


def check_voice_name_conflict(segment_id, person_name):
    """
    Kullanıcının atamaya çalıştığı isim veritabanında zaten varsa, ses parmak izini Qdrant'ta aratarak
    mevcut kişinin ses örnekleriyle eşleşip eşleşmediğini kontrol eder.
    Sesler eşleşmiyorsa ve o kişinin referans sesleri varsa uyuşmazlık hatası döner.
    """
    import os
    import json
    from db import get_connection
    import storage
    from vector_service import get_vector_service

    person_name = person_name.strip()
    if not person_name:
        return True, None

    conn = get_connection()
    existing_person = conn.execute("SELECT id FROM persons WHERE full_name = ?", (person_name,)).fetchone()
    conn.close()

    if not existing_person:
        return True, None # İsim yeni, çakışma yok.

    existing_id = existing_person['id']

    # Segment bilgisini ve ses yolunu al
    seg = storage.get_segment(segment_id)
    if not seg:
        return True, None

    # Önce önbellekten vektörü okumaya çalış
    vector = None
    seg_vector_str = seg.get('segment_vector')
    if seg_vector_str:
        try:
            vector = json.loads(seg_vector_str)
        except Exception:
            vector = None

    service = get_vector_service()
    
    if not vector:
        # Önbellekte yoksa ses dosyasından çıkar
        import soundfile as sf
        import torch
        audio_path = seg.get('file_path')
        if not audio_path or not os.path.exists(audio_path):
            return True, None # Ses dosyası yoksa denetimi geç

        try:
            info = sf.info(audio_path)
            fs = info.samplerate
            start_sample = int(seg['start_time'] * fs)
            end_sample = int(seg['end_time'] * fs)
            data, _ = sf.read(audio_path, frames=end_sample - start_sample, start=start_sample)
            if len(data.shape) == 1:
                signal = torch.from_numpy(data).unsqueeze(0).float()
            else:
                signal = torch.from_numpy(data).T.float()
            vector = service.get_embedding((signal, fs))
            
            # Vektörü SQLite önbelleğine kaydet
            if vector:
                conn = get_connection()
                conn.execute("UPDATE speaker_segments SET segment_vector = ? WHERE id = ?", (json.dumps(vector), segment_id))
                conn.commit()
                conn.close()
                print(f"[SmartVerify] Segment #{segment_id} ses parmak izi üretildi ve önbelleklendi.")
        except Exception as e:
            print(f"[SmartVerify Warning] Ses vektörü çıkarılırken hata: {e}")
            return True, None

    if not vector:
        return True, None

    # Qdrant'ta ses parmak izini ara
    try:
        hits = service.search_speaker(vector, threshold=0.6, limit=10)
        matched_existing = False
        for hit in hits:
            if hit['person_id'] == existing_id:
                matched_existing = True
                print(f"[SmartVerify] Ses mevcut kayıtla eşleşti (Score: {hit['score']}). Atamaya izin veriliyor.")
                break

        if not matched_existing:
            # Mevcut kişinin veritabanında en az 1 ses örneği var mı kontrol et
            conn = get_connection()
            sample_count = conn.execute("SELECT COUNT(*) FROM person_voice_samples WHERE person_id = ?", (existing_id,)).fetchone()[0]
            conn.close()

            # Eğer kişinin sistemde kayıtlı en az 1 ses referansı varsa ama bu segmentle eşleşmediyse çakışma var demektir!
            if sample_count > 0:
                print(f"[SmartVerify Warning] Çakışma tespit edildi! '{person_name}' isminde farklı sesli başka bir kişi kayıtlı.")
                return False, f"'{person_name}' isminde farklı bir sese sahip kişi zaten kayıtlı. Farklı bir kişi kaydetmek istiyorsanız lütfen ayırt edici bir isim girin (Örn: {person_name} 2 veya {person_name} - Pazarlama)."
    except Exception as search_err:
        print(f"[SmartVerify Warning] Qdrant arama hatası (çakışma kontrolü atlanıyor): {search_err}")

    return True, None
