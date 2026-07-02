import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
import storage
import llm_service

# Backend klasörünü path'e ekleyelim
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

ANALYSIS_TYPES = ["summary_general", "summary_topic", "risk_assessment", "terms", "decisions", "actions", "open_questions"]

# 7 analiz türünü hepsini birden değil, Gemini'nin dakikalık istek limitine
# takılmamak için en fazla bu kadarını aynı anda üretiyoruz.
MAX_PARALLEL_ANALYSES = 3


def _generate_single_analysis(recording_id, a_type, full_text, log_prefix):
    """Tek bir analiz türünü üretir ve kaydeder (paralel çalıştırılabilir, bağımsız birim).
    Kasıtlı olarak hiçbir hatayı dışarı fırlatmaz — diğer paralel türlerin etkilenmemesi için."""
    try:
        existing = storage.get_ai_analysis(recording_id, a_type)

        if existing and not llm_service.is_analysis_error(existing):
            print(f"[{log_prefix}] {a_type} zaten mevcut (cache) → atlandı (0 token)")
            return

        if existing:
            print(f"[{log_prefix}] {a_type} hatalı/yarım kalmış kayıt onarılıyor...")
        else:
            print(f"[{log_prefix}] {a_type} üretiliyor...")

        result = llm_service.analyze_transcript(full_text, a_type)
        if result and len(result) > 20 and not llm_service.is_analysis_error(result):
            storage.save_ai_analysis(recording_id, a_type, result)
            print(f"[{log_prefix}] ✅ {a_type} başarıyla kaydedildi.")
        else:
            print(f"[{log_prefix}] ❌ {a_type} üretilemedi (API hatası veya boş sonuç).")
    except Exception as e:
        print(f"[{log_prefix}] ❌ {a_type} üretim hatası: {e}")


def generate_analyses_for_recording(recording_id, log_prefix="AI-Analiz"):
    """
    Tek bir kayıt için eksik/hatalı AI analizlerini üretir, sağlıklı olanları atlar.
    Hem yükleme sonrası otomatik tetikleme (app.py) hem de başlangıç pipeline'ı
    (pipeline_service.py) bu tek fonksiyonu kullanır — mantık tek yerde, tutarlı.
    """
    storage.update_recording_step_status(recording_id, summary_status='processing')

    try:
        run_id = storage.get_latest_run_id(recording_id)
        if not run_id:
            print(f"[{log_prefix}] Kayıt #{recording_id} için run_id bulunamadı, atlanıyor.")
            storage.update_recording_step_status(recording_id, summary_status='failed')
            return

        segments = storage.get_segments_by_run(run_id)
        full_text = llm_service.clean_transcript_for_llm(segments)

        if not full_text or len(full_text) < 20:
            print(f"[{log_prefix}] Kayıt #{recording_id} metni çok kısa/boş, atlanıyor.")
            storage.update_recording_step_status(recording_id, summary_status='completed')
            return

        input_tokens = llm_service.count_tokens(full_text)
        print(f"[{log_prefix}] Kayıt #{recording_id} — Temizlenmiş transkript: {input_tokens:,} token")

        with ThreadPoolExecutor(max_workers=MAX_PARALLEL_ANALYSES) as executor:
            futures = [
                executor.submit(_generate_single_analysis, recording_id, a_type, full_text, log_prefix)
                for a_type in ANALYSIS_TYPES
            ]
            for future in as_completed(futures):
                future.result()  # Hata varsa burada yeniden fırlatılır (loglanabilsin diye)

        usage = llm_service.get_session_token_usage()
        print(f"[{log_prefix}] Kayıt #{recording_id} tamamlandı — "
              f"Oturum toplam: {usage['total_input_tokens'] + usage['total_output_tokens']:,} token, "
              f"{usage['total_calls']} çağrı")

        all_ok = all(
            storage.get_ai_analysis(recording_id, t) and not llm_service.is_analysis_error(storage.get_ai_analysis(recording_id, t))
            for t in ANALYSIS_TYPES
        )
        storage.update_recording_step_status(recording_id, summary_status='completed' if all_ok else 'failed')

    except Exception as e:
        print(f"[{log_prefix}] Genel hata: {e}")
        storage.update_recording_step_status(recording_id, summary_status='failed')


def run_ai_analysis():
    """
    Veritabanındaki TÜM 'completed' kayıtları tarar ve eksik olan AI özetlerini üretir.
    Sadece sunucu başlangıcında (pipeline_service.py) çağrılır — önceki bir oturumdan
    eksik/yarım kalmış analizleri tamamlayan bir 'catch-up' işidir, yükleme anında
    tetiklenen asıl otomasyon app.py'deki AIAnalysisOnUpload thread'idir.
    """
    print("\n--- 🤖 YAPAY ZEKA ANALİZ MOTORU (BAŞLANGIÇ TARAMASI) BAŞLATILDI ---")
    print("Not: Bu işlem Gemini API limitlerinizi kullanacaktır.\n")

    recs = storage.get_all_recordings()
    for r in recs:
        if r['status'] != 'completed':
            continue
        print(f"\n--- 🔍 Kayıt İnceleniyor: {r['file_name']} ---")
        generate_analyses_for_recording(r['id'], log_prefix="Pipeline")

    print("\n--- ✨ BAŞLANGIÇ TARAMASI TAMAMLANDI ---")
    print("Arayüzü (index.html) yenileyerek sonuçları görebilirsiniz.\n")


if __name__ == "__main__":
    run_ai_analysis()
