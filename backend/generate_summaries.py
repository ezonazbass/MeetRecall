import os
import sys
import storage
import llm_service

# Backend klasörünü path'e ekleyelim
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def run_ai_analysis():
    """
    Veritabanındaki kayıtları tarar ve eksik olan AI özetlerini (Gemini) üretir.
    Sadece 'completed' durumundaki kayıtlar için çalışır.
    
    Token Optimizasyonları:
    - Transkript metni gönderilmeden önce temizlenir (dolgu kelimeleri, kısa segmentler çıkarılır)
    - Ardışık aynı konuşmacının segmentleri birleştirilir (tekrar eden etiketler kaldırılır)
    - Veritabanında zaten mevcut olan analizler atlanır (mükerrer çağrı koruması)
    - Hatalı kayıtlar için self-healing mekanizması korunmuştur
    - Her çağrının token maliyeti loglanır, oturum sonu özet rapor verilir
    """
    print("\n--- 🤖 YAPAY ZEKA ANALİZ MOTORU BAŞLATILDI ---")
    print("Not: Bu işlem Gemini API limitlerinizi kullanacaktır.\n")
    
    # 1. Tüm kayıtları al
    recs = storage.get_all_recordings()
    analysis_types = ["summary_general", "summary_topic", "risk_assessment", "terms", "decisions", "actions", "open_questions"]
    
    processed_count = 0
    skipped_count = 0
    error_count = 0
    
    for r in recs:
        recording_id = r['id']
        # Sadece temel işlemleri bitmiş (completed) kayıtları analiz et
        if r['status'] != 'completed':
            continue
            
        print(f"\n--- 🔍 Kayıt İnceleniyor: {r['file_name']} ---")
        
        # Bu kayıt için tüm segmentleri topla
        run_id = storage.get_latest_run_id(recording_id)
        if not run_id:
            print(f"⚠️ {r['file_name']} için transkript bulunamadı, atlanıyor.")
            continue
            
        segments = storage.get_segments_by_run(run_id)
        
        # --- TOKEN OPTİMİZASYONU: Temizlenmiş transkript kullan ---
        full_text = llm_service.clean_transcript_for_llm(segments)
        
        if not full_text or len(full_text) < 20:
            print(f"⚠️ {r['file_name']} için metin çok kısa veya boş, atlanıyor.")
            continue

        # Token sayısını bir kez ölç, her analiz türü için tekrar ölçme
        input_tokens = llm_service.count_tokens(full_text)
        print(f"📏 Temizlenmiş transkript: {input_tokens:,} token ({len(full_text):,} karakter)")

        for a_type in analysis_types:
            # --- MÜKERRER ÇAĞRI KORUMASI ---
            existing = storage.get_ai_analysis(recording_id, a_type)
            
            # Eğer kayıt yoksa VEYA kayıt bir hata mesajı içeriyorsa (Self-healing)
            is_error = existing and any(x in existing.lower() for x in ["hata oluştu", "quota exceeded", "limit", "bulunamadı", "token güvenlik sınırı"])
            
            if existing and not is_error:
                # Sağlıklı bir analiz zaten veritabanında mevcut — API çağrısı yapılmaz
                print(f"  ✔ {a_type} zaten veritabanında mevcut → atlandı (0 token)")
                skipped_count += 1
                continue
            
            if is_error:
                print(f"  🛠️ Hatalı kayıt onarılıyor: {a_type}")
            else:
                print(f"  🧬 Üretiliyor: {a_type}...")
            
            try:
                result = llm_service.analyze_transcript(full_text, a_type)
                
                # Gemini rate limit koruması için kısa bekleme
                import time
                time.sleep(2)
                
                # Sonuçta hata var mı kontrol et
                is_result_error = any(x in result.lower() for x in ["hata oluştu", "quota exceeded", "limit", "bulunamadı", "token güvenlik sınırı"])
                
                if result and len(result) > 20 and not is_result_error:
                    storage.save_ai_analysis(recording_id, a_type, result)
                    print(f"  ✅ {a_type} başarıyla kaydedildi.")
                    processed_count += 1
                else:
                    print(f"  ❌ {a_type} üretilemedi (Limit veya API Hatası).")
                    error_count += 1
            except Exception as e:
                print(f"  ❌ Gemini hatası ({a_type}): {e}")
                error_count += 1

    # --- OTURUM SONU TOKEN RAPORU ---
    usage = llm_service.get_session_token_usage()
    print(f"\n{'='*50}")
    print(f"--- ✨ ANALİZ TAMAMLANDI ---")
    print(f"  Yeni/Onarılan  : {processed_count}")
    print(f"  Atlanan (cache) : {skipped_count}")
    print(f"  Hatalı          : {error_count}")
    print(f"{'='*50}")
    print(f"📊 OTURUM TOKEN RAPORU:")
    print(f"  Toplam API Çağrısı   : {usage['total_calls']}")
    print(f"  Toplam Girdi Token   : {usage['total_input_tokens']:,}")
    print(f"  Toplam Çıktı Token   : {usage['total_output_tokens']:,}")
    print(f"  Toplam Token Kullanım: {usage['total_input_tokens'] + usage['total_output_tokens']:,}")
    print(f"{'='*50}")
    print("Arayüzü (index.html) yenileyerek sonuçları görebilirsiniz.\n")

if __name__ == "__main__":
    run_ai_analysis()
