import threading
import time
import data_ingestion_service
import identify_speakers
import storage
from llm_service import analyze_transcript

def run_full_pipeline():
    """
    Tüm sistemi baştan sona otomatik çalıştıran ana orkestra fonksiyonu.
    Sadece işlenecek yeni veya bekleyen veri varsa ağır işlemleri başlatır.
    """
    try:
        # Hızlı kontrol için kısa bekleme
        time.sleep(2)
        
        # 1. ADIM: Klasörü tara ve yeni dosyaları içeri al
        print("🔍 [Pipeline] Dosya taraması ve veri kabulü başlatılıyor...")
        data_ingestion_service.run_ingestion_pipeline()
        
        # 2. ADIM: İşlenmeyi bekleyen veya "Bilinmeyen" konuşmacı içeren kayıtları bul
        recs = storage.get_all_recordings()
        
        # Kimliklendirme motorunu çalıştırmak için bir sebep var mı kontrol et
        # (Statusu 'completed' olsa bile içinde 'Bilinmeyen' etiketli segment olanları bul)
        needs_identification = False
        for r in recs:
            run_id = storage.get_latest_run_id(r['id'])
            if not run_id: continue
            segments = storage.get_segments_by_run(run_id)
            if any("Bilinmeyen" in str(s['speaker_label']) or "SPEAKER" in str(s['speaker_label']) for s in segments):
                needs_identification = True
                break
        
        if not needs_identification:
            print("✨ [Pipeline] Tüm sesler kimliklendirilmiş ve her şey güncel.")
            return

        print("\n" + "="*40)
        print(f"🔄 [Pipeline] Konuşmacı tanıma süreci başlatıldı...")
        print("="*40)
        
        # 3. ADIM: Kişi Tanıma
        print("2️⃣ [Pipeline] Konuşmacı tanıma motoru çalıştırılıyor...")
        identify_speakers.run_speaker_identification()
        
        print("\n✅ [Pipeline] Arka plan işlemleri bitti.\n")

    except Exception as e:
        print(f"❌ [Pipeline Error] {str(e)}")

def start_background_pipeline():
    """
    Bu fonksiyon app.py tarafından çağrılır. 
    Ana sunucuyu kitlememek için işlemleri ayrı bir kolda (Thread) başlatır.
    """
    worker = threading.Thread(target=run_full_pipeline, name="PipelineWorker")
    worker.daemon = True # Ana program kapanınca bu da kapansın
    worker.start()
