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
        
        # 0. ADIM: Yapay Zeka Modelini Önceden Isıtma (Pre-warming)
        print("[Pipeline] Yapay zeka modeli (SpeechBrain) arka planda RAM'e yukleniyor...")
        try:
            from vector_service import get_vector_service
            get_vector_service()._load_model()
            print("[Pipeline] Yapay zeka modeli basariyla RAM'e yuklendi ve hazir hale getirildi.")
        except Exception as model_err:
            print(f"[Pipeline Warning] Model isitilamadi: {model_err}")
        
        # 1. ADIM: Klasörü tara ve yeni dosyaları içeri al
        print("[Pipeline] Dosya taramasi ve veri kabulu baslatiliyor...")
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
            print("[Pipeline] Tum sesler kimliklendirilmis ve her sey guncel.")
            return
 
        print("\n" + "="*40)
        print(f"[Pipeline] Konusmaci tanima sureci baslatildi...")
        print("="*40)
        
        # 3. ADIM: Kişi Tanıma (Otomatik tanımlama motoru)
        print("[Pipeline] Konusmaci tanima motoru calistiriliyor...")
        identify_speakers.run_speaker_identification()
        
        # 5. ADIM: Otomatik Yapay Zeka Özetleme (Gemini AI Analizleri)
        # KOTA KORUMASI: Ücretsiz kategoride kota aşımını (Rate Limit / 429) önlemek için
        # açılışta otomatik toplu analiz üretmeyi devre dışı bıraktık.
        # Analizler arayüzdeki butonlara tıklandığında "talep üzerine" (on-demand) üretilecek ve önbelleğe alınacaktır.
        print("[Pipeline] Toplu yapay zeha analiz adimi kota korumasi icin atlandi (Arayuzde talep uzerine calisacaktir).")
        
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
