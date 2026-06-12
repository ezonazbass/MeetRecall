"""
AUTO SCAN SERVICE — Otomatik Konuşmacı Tarama Servisi (Strategy B - Kümeleme ve Tümevarım)
======================================================================================
Pipeline tamamlandıktan sonra çalışır.
Henüz kimliklendirilmemiş (verified_person_id IS NULL) segmentleri tarar.

STRATEJİ B (Kümeleme ve Tümevarım):
- Saniyeler bazında parçalanmış segmentleri WhisperX etiketlerine göre gruplarız (Örn: SPEAKER_00).
- Her grup için en uzun ve en temiz 1 veya 2 segmenti temsilci olarak seçeriz.
- Sadece bu temsilci segmentlerin embedding'ini üretip Qdrant Cloud'a sorarız.
- Eşleşme bulunursa, o gruptaki TÜM segmentleri (kısa ve gürültülüler dahil) o kişiyle 'auto_matched' mühürleriz.
- Eşleşme yoksa 'Unknown' olarak işaretleriz.

Bu sayede 30 segment yerine sadece 2 sorgu yaparak internet trafiğini sıfıra indirir ve performansı katlarız!
"""

import os
import storage
from pathlib import Path

THRESHOLD = 0.6

def run_auto_scan(recording_id=None):
    """
    Belirli bir kayıttaki veya tüm kayıtlardaki tanımlanmamış segmentleri WhisperX etiketlerine göre gruplayıp
    kümeleme taktiği (Strategy B) ile tarar.
    """
    if recording_id:
        print(f"\n--- [Auto-Scan] TEK KAYIT TARAMASI BASLATILDI (ID: {recording_id}) ---")
        rec = storage.get_recording(recording_id)
        recs = [rec] if rec else []
    else:
        print("\n--- [Auto-Scan] STRATEJI B (KUMELEME TARAMA) BASLATILDI ---")
        recs = storage.get_all_recordings()

    if not recs:
        print("[Auto-Scan] Veritabaninda kayit bulunamadi.")
        return

    all_recordings = storage.get_all_recordings()
    if len(all_recordings) <= 1:
        print("[Auto-Scan] Karar Mekanizması: Sistemde sadece tek bir kayıt var. Karşılaştırılacak ses olmadığı için tarama atlanıyor.")
        total_unknown_marked = 0
        for r in recs:
            run_id = storage.get_latest_run_id(r['id'])
            if not run_id:
                continue
            segments = storage.get_segments_by_run(run_id)
            unverified_segments = [s for s in segments if not s.get('verified_person_id') and s.get('verification_status') != 'verified']
            for s in unverified_segments:
                storage.update_segment_auto_match(s['id'], None, None, 'Unknown')
                total_unknown_marked += 1
        print(f"[Auto-Scan] {total_unknown_marked} adet segment doğrudan 'Unknown' olarak işaretlendi. Tarama sonlandırıldı.")
        return

    try:
        from db import get_connection
        conn = get_connection()
        cur = conn.cursor()
        cur.execute('SELECT COUNT(*) FROM person_voice_samples WHERE is_active = 1')
        sample_count = cur.fetchone()[0]
        conn.close()
    except Exception as db_err:
        print(f"[Auto-Scan Error] Ses örneği kontrolü sırasında veritabanı hatası: {db_err}")
        sample_count = 0

    if sample_count == 0:
        print('[Auto-Scan] Karar Mekanizması: Sistemde kayıtlı ses örneği (referans) yok! Ağır AI modelleri atlanıyor.')
        total_unknown_marked = 0
        for r in recs:
            run_id = storage.get_latest_run_id(r['id'])
            if not run_id:
                continue
            segments = storage.get_segments_by_run(run_id)
            unverified_segments = [s for s in segments if not s.get('verified_person_id') and s.get('verification_status') != 'verified']
            for s in unverified_segments:
                storage.update_segment_auto_match(s['id'], None, None, 'Unknown')
                total_unknown_marked += 1
        print(f"[Auto-Scan] {total_unknown_marked} adet segment doğrudan 'Unknown' olarak işaretlendi. Tarama sonlandırıldı.")
        return

    import torch
    import soundfile as sf
    from vector_service import get_vector_service

    service = get_vector_service()
    total_scanned_groups = 0
    total_matched_segments = 0
    total_unknown_segments = 0

    for r in recs:
        run_id = storage.get_latest_run_id(r['id'])
        if not run_id:
            continue
        segments = storage.get_segments_by_run(run_id)
        unverified_segments = [s for s in segments if not s.get('verified_person_id') and s.get('verification_status') != 'verified']
        if not unverified_segments:
            continue

        groups = {}
        for s in unverified_segments:
            label = s.get('speaker_label') or 'UNKNOWN_LABEL'
            if label not in groups:
                groups[label] = []
            groups[label].append(s)

        print(f"[Auto-Scan] Kayit: {r['file_name']} (Tanimlanmamis {len(groups)} konusmaci grubu bulundu)")
        audio_path = r['file_path']
        if not os.path.exists(audio_path):
            print(f"  [Auto-Scan] Ses dosyasi bulunamadi: {audio_path}")
            continue

        try:
            info = sf.info(audio_path)
            fs = info.samplerate
            total_samples = info.frames
        except Exception as audio_err:
            print(f"  [Auto-Scan] Ses dosyasi bilgisi alinirken hata: {audio_err}")
            continue

        for label, group_segs in groups.items():
            print(f"  [Auto-Scan] Grup '{label}' analiz ediliyor ({len(group_segs)} segment)...")
            for s in group_segs:
                s['_dur'] = s.get('duration_seconds') or (s.get('end_time', 0) - s.get('start_time', 0))

            sorted_segs = sorted(group_segs, key=lambda x: x['_dur'], reverse=True)
            representatives = [s for s in sorted_segs if s['_dur'] >= 1.5][:5]
            if not representatives and sorted_segs:
                representatives = sorted_segs[:5]

            vectors = []
            weights = []

            for rep in representatives:
                try:
                    start_sample = int(rep['start_time'] * fs)
                    end_sample = int(rep['end_time'] * fs)
                    if start_sample >= total_samples or end_sample > total_samples:
                        continue
                    frames_to_read = end_sample - start_sample
                    data, _ = sf.read(audio_path, frames=frames_to_read, start=start_sample)

                    if len(data.shape) == 1:
                        trimmed_signal = torch.from_numpy(data).unsqueeze(0).float()
                    else:
                        trimmed_signal = torch.from_numpy(data).T.float()

                    vector = service.get_embedding((trimmed_signal, fs))
                    if vector:
                        vectors.append(vector)
                        weights.append(rep['_dur'])
                except Exception as rep_err:
                    print(f"    [Auto-Scan] Temsilci segment #{rep['id']} embedding üretilirken hata: {rep_err}")

            best_match = None
            if vectors:
                import numpy as np
                weighted_sum = sum(np.array(v) * w for v, w in zip(vectors, weights))
                total_weight = sum(weights)
                final_vector = (weighted_sum / total_weight).tolist()

                hits = service.search_speaker(final_vector, threshold=THRESHOLD, limit=1)
                if hits:
                    best_match = hits[0]

            if best_match:
                person_id = best_match['person_id']
                person_name = best_match['person_name']
                print(f"    [Auto-Scan] Eşleşme Bulundu: {person_name} (Skor: {best_match['score']:.2f}) -> Akustik doğrulama yapılıyor...")
                
                import quality_gate
                cv_res = quality_gate.acoustic_cross_validate_and_propagate(
                    run_id=run_id,
                    speaker_label=label,
                    person_id=person_id,
                    person_name=person_name,
                    clicked_segment_id=None,
                    reference_vector=final_vector,
                    is_manual=False
                )
                total_matched_segments += cv_res.get('matched', 0)
                total_unknown_segments += cv_res.get('diarization_errors', 0) + cv_res.get('skipped', 0)
            else:
                print(f"    [Auto-Scan] Eşleşme Bulunamadı. Gruptaki {len(group_segs)} segment 'Unknown' yapılıyor.")
                for s in group_segs:
                    storage.update_segment_auto_match(s['id'], None, None, 'Unknown')
                    total_unknown_segments += 1
            total_scanned_groups += 1

    print(f"\n[Auto-Scan] Ozet: {total_scanned_groups} grup tarandi. Eslesen Segment: {total_matched_segments}, Bilinmeyen Segment: {total_unknown_segments}")
    print("--- [Auto-Scan] STRATEJI B TARAMA TAMAMLANDI ---\n")

if __name__ == '__main__':
    run_auto_scan()
