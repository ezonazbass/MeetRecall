import os
import shutil
import sys
from pathlib import Path

# Script'in çalıştığı dizini Python yoluna ekle
backend_dir = Path(__file__).resolve().parent
sys.path.append(str(backend_dir))

try:
    from db import DB_PATH, DATA_DIR, init_db
    print("[INFO] Veritabanı modülleri başarıyla yüklendi.")
except ImportError as e:
    print(f"[ERROR] db.py yüklenemedi. Lütfen bu scripti 'backend' klasörü altından çalıştırın. Hata: {e}")
    sys.exit(1)

def reset_system():
    print("=" * 60)
    print("🤖 SİSTEM SIFIRLAMA VE TEMİZLİK ARACI 🤖")
    print("=" * 60)
    print("Bu işlem sistemdeki tüm verileri (ses kayıtları, transkriptler, ")
    print("kişiler ve ses vektörleri) sıfırdan test edebilmeniz için temizleyecektir.")
    print("⚠️  SpeechBrain AI modelleri (data/models) silinmeyecektir (tekrar indirmemek için).")
    print("-" * 60)

    # 1. SQLite Veritabanını Sil (app.db)
    if DB_PATH.exists():
        try:
            print(f"[1/5] SQLite veritabanı siliniyor: {DB_PATH.name}...")
            os.remove(DB_PATH)
            print("   ✅ SQLite veritabanı silindi.")
        except Exception as e:
            print(f"   ❌ SQLite veritabanı silinirken hata oluştu (Sunucu çalışıyor olabilir!): {e}")
    else:
        print("[1/5] SQLite veritabanı zaten mevcut değil (temiz).")

    # 2. Vektör Veritabanını Sil (vector_db)
    vector_db_path = DATA_DIR / "vector_db"
    if vector_db_path.exists():
        try:
            print("[2/5] Vektör veritabanı (Qdrant) temizleniyor...")
            shutil.rmtree(vector_db_path)
            vector_db_path.mkdir(parents=True, exist_ok=True)
            print("   ✅ Vektör veritabanı temizlendi.")
        except Exception as e:
            print(f"   ❌ Vektör veritabanı temizlenirken hata oluştu: {e}")
    else:
        print("[2/5] Vektör veritabanı klasörü bulunamadı.")

    # 3. Yüklenen Ses Dosyalarını Sil (data/audio)
    audio_dir = DATA_DIR / "audio"
    if audio_dir.exists():
        try:
            print("[3/5] Yüklenen ses kayıtları temizleniyor...")
            count = 0
            for item in audio_dir.iterdir():
                if item.is_file():
                    os.remove(item)
                    count += 1
            print(f"   ✅ {count} adet ses dosyası temizlendi.")
        except Exception as e:
            print(f"   ❌ Ses dosyaları temizlenirken hata oluştu: {e}")
    else:
        print("[3/5] Ses kayıtları klasörü bulunamadı.")

    # 4. Transkript ve Ham Çıktıları Sil (data/raw ve data/processed)
    raw_dir = DATA_DIR / "raw"
    processed_dir = DATA_DIR / "processed"
    
    for dir_path, label in [(raw_dir, "Ham Transkriptler (raw)"), (processed_dir, "İşlenmiş Veriler (processed)")]:
        if dir_path.exists():
            try:
                print(f"[4/5] {label} temizleniyor...")
                count = 0
                for item in dir_path.iterdir():
                    if item.is_file():
                        os.remove(item)
                        count += 1
                print(f"   ✅ {count} adet dosya temizlendi.")
            except Exception as e:
                print(f"   ❌ {label} temizlenirken hata oluştu: {e}")
        else:
            print(f"[4/5] {label} klasörü bulunamadı.")

    # 4.1. Kesilmiş Segmentleri Temizle (data/segments)
    segments_dir = DATA_DIR / "segments"
    if segments_dir.exists():
        try:
            print("[4b/5] Kesilmiş ses segmentleri (segments) temizleniyor...")
            shutil.rmtree(segments_dir)
            segments_dir.mkdir(parents=True, exist_ok=True)
            print("   ✅ Kesilmiş ses segmentleri temizlendi.")
        except Exception as e:
            print(f"   ❌ Kesilmiş ses segmentleri temizlenirken hata: {e}")

    # 5. SQLite Veritabanını Yeniden Oluştur (init_db)
    try:
        print("[5/5] Yeni veritabanı şeması oluşturuluyor...")
        init_db()
        print("   ✅ SQLite veritabanı başarıyla yeniden oluşturuldu (Tablolar hazır).")
    except Exception as e:
        print(f"   ❌ Veritabanı yeniden oluşturulurken hata oluştu: {e}")

    print("-" * 60)
    print("✨ SIFIRLAMA İŞLEMİ TAMAMLANDI! ✨")
    print("Sistemi sıfırdan test etmeye hazırsınız.")
    print("FastAPI sunucusunu (app.py) yeniden başlatabilirsiniz.")
    print("=" * 60)

if __name__ == "__main__":
    reset_system()
