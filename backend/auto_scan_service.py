"""
AUTO SCAN SERVICE — Otomatik Konuşmacı Tarama Servisi
======================================================
Her segment bireysel olarak işlenir:
  1. Tüm doğrulanmamış segmentler 'processing' → arayüzde spinner
  2. Her segment için embedding üret + Qdrant'ta ara
  3. Eşleşme varsa 'auto_matched', yoksa 'Unknown'
  4. Sonuç gelince segment güncellenir (frontend polling ile gösterilir)
"""

import storage

THRESHOLD = 0.6


def run_auto_scan(recording_id=None):
    """
    Belirli bir kayıttaki veya tüm kayıtlardaki doğrulanmamış segmentleri
    bireysel olarak tarar. Her segment için ayrı embedding + Qdrant araması yapılır.
    """
    if recording_id:
        print(f"\n--- [Auto-Scan] TEK KAYIT TARAMASI BASLATILDI (ID: {recording_id}) ---")
        rec = storage.get_recording(recording_id)
        recs = [rec] if rec else []
    else:
        print("\n--- [Auto-Scan] OTOMATIK TARAMA BASLATILDI ---")
        recs = storage.get_all_recordings()

    if not recs:
        print("[Auto-Scan] Veritabaninda kayit bulunamadi.")
        return

    # Erken çıkış: Qdrant'ta hiç ses örneği yoksa
    try:
        from db import get_connection
        conn = get_connection()
        sample_count = conn.execute('SELECT COUNT(*) FROM person_voice_samples WHERE is_active = 1').fetchone()[0]
        conn.close()
    except Exception as db_err:
        print(f"[Auto-Scan Error] Ses ornegi kontrolu hatasi: {db_err}")
        sample_count = 0

    if sample_count == 0:
        print('[Auto-Scan] Sistemde ses ornegi yok, segmentler Unknown yapiliyor.')
        for r in recs:
            run_id = storage.get_latest_run_id(r['id'])
            if not run_id:
                continue
            segments = storage.get_segments_by_run(run_id)
            unverified = [s for s in segments if not s.get('verified_person_id') and s.get('verification_status') != 'verified']
            for s in unverified:
                storage.update_segment_auto_match(s['id'], None, None, 'Unknown')
            storage.update_recording_step_status(r['id'], auto_scan_status='completed')
        return

    # Ana tarama: her kayıt için bireysel segment işleme
    from person_assignment_service import scan_unverified_segments_in_run

    for r in recs:
        if not storage.get_recording(r['id']):
            print(f"[Auto-Scan] Kayit #{r['id']} artik yok, atlaniyor.")
            continue

        if r.get('auto_scan_status') == 'completed':
            print(f"[Auto-Scan] {r['file_name']} zaten taranmis, atlaniyor.")
            continue

        run_id = storage.get_latest_run_id(r['id'])
        if not run_id:
            continue

        print(f"[Auto-Scan] {r['file_name']} (Run #{run_id}) bireysel segment taramasi baslatildi...")
        scan_unverified_segments_in_run(run_id, threshold=THRESHOLD)

    print("\n--- [Auto-Scan] TARAMA TAMAMLANDI ---\n")


if __name__ == '__main__':
    run_auto_scan()
