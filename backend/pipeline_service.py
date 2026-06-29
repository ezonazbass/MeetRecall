import threading
import time
import data_ingestion_service
import storage

def run_full_pipeline():
    """
    Tüm sistemi baştan sona otomatik çalıştıran ana orkestra fonksiyonu.
    Sadece işlenecek yeni veya bekleyen veri varsa ağır işlemleri başlatır.
    """
    try:
        # Hızlı kontrol için kısa bekleme
        time.sleep(2)
        
        # 0. ADIM: Yapay Zeka Modelini Önceden Isıtma (Pre-warming)
        print("[Pipeline] Yapay zeka modeli (SpeechBrain) arka planda RAM'e yukleniyor...")
        try:
            from vector_service import get_vector_service
            get_vector_service()._load_model()
            print("[Pipeline] Yapay zeka modeli basariyla RAM'e yuklendi ve hazir hale getirildi.")
        except Exception as model_err:
            print(f"[Pipeline Warning] Model isitilamadi: {model_err}")
        

        # 2. ADIM: Otomatik Yapay Zeka Özetleme ve Analiz (Gemini)
        # Bu adım veritabanını tarar, eksik veya hatalı özetleri tespit edip arka planda tamamlar.
        print("[Pipeline] Eksik AI analizleri kontrol ediliyor ve otomatik olarak üretiliyor...")
        try:
            import generate_summaries
            generate_summaries.run_ai_analysis()
        except Exception as summary_err:
            print(f"[Pipeline Warning] Otomatik AI analizleri üretilirken hata oluştu: {summary_err}")
            
        print("\n[Pipeline] Arka plan islemleri bitti.\n")
 
    except Exception as e:
        print(f"[Pipeline Error] {str(e)}")

def start_background_pipeline():
    """
    Bu fonksiyon app.py tarafından çağrılır. 
    Ana sunucuyu kitlememek için işlemleri ayrı bir kolda (Thread) başlatır.
    """
    worker = threading.Thread(target=run_full_pipeline, name="PipelineWorker")
    worker.daemon = True # Ana program kapanınca bu da kapansın
    worker.start()
