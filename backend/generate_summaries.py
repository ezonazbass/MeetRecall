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
    """
    print("\n--- 🤖 YAPAY ZEKA ANALİZ MOTORU BAŞLATILDI ---")
    print("Not: Bu işlem Gemini API limitlerinizi kullanacaktır.\n")
    
    # 1. Tüm kayıtları al
    recs = storage.get_all_recordings()
    analysis_types = ["summary_general", "summary_topic", "risk_assessment", "terms"]
    
    processed_count = 0
    
    for r in recs:
        recording_id = r['id']
        # Sadece temel işlemleri bitmiş (completed) kayıtları analiz et
        if r['status'] != 'completed':
            continue
            
        print(f"--- 🔍 Kayıt İnceleniyor: {r['file_name']} ---")
        
        # Bu kayıt için tüm segmentleri (metni) topla
        run_id = storage.get_latest_run_id(recording_id)
        if not run_id:
            print(f"⚠️ {r['file_name']} için transkript bulunamadı, atlanıyor.")
            continue
            
        segments = storage.get_segments_by_run(run_id)
        full_text = "\n".join([f"{s['speaker_label']}: {s['transcript_text']}" for s in segments])
        
        if not full_text or len(full_text) < 20:
            print(f"⚠️ {r['file_name']} için metin çok kısa veya boş, atlanıyor.")
            continue

        for a_type in analysis_types:
            # Mevcut analizi kontrol et (Hata mesajı içerip içermediğine bak)
            existing = storage.get_ai_analysis(recording_id, a_type)
            
            # Eğer kayıt yoksa VEYA kayıt bir hata mesajı içeriyorsa (Self-healing)
            is_error = existing and any(x in existing.lower() for x in ["hata oluştu", "quota exceeded", "limit", "bulunamadı"])
            
            if not existing or is_error:
                if is_error:
                    print(f"🛠️ Hatalı kayıt onarılıyor: {a_type}")
                else:
                    print(f"🧬 Üretiliyor: {a_type}...")
                
                try:
                    result = llm_service.analyze_transcript(full_text, a_type)
                    
                    # Sonuçta hata var mı kontrol et
                    is_result_error = any(x in result.lower() for x in ["hata oluştu", "quota exceeded", "limit", "bulunamadı"])
                    
                    if result and len(result) > 20 and not is_result_error:
                        storage.save_ai_analysis(recording_id, a_type, result)
                        print(f"✅ {a_type} başarıyla kaydedildi.")
                        processed_count += 1
                    else:
                        print(f"❌ {a_type} üretilemedi (Limit veya API Hatası).")
                except Exception as e:
                    print(f"❌ Gemini hatası ({a_type}): {e}")
            else:
                print(f"✔ {a_type} zaten veritabanında mevcut.")

    print(f"\n--- ✨ ANALİZ TAMAMLANDI (Toplam yeni/onarılan: {processed_count}) ---")
    print("Arayüzü (index.html) yenileyerek sonuçları görebilirsiniz.\n")

if __name__ == "__main__":
    run_ai_analysis()
