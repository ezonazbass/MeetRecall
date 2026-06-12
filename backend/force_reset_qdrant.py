import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parent
sys.path.append(str(backend_dir))

try:
    from vector_service import get_vector_service
    from qdrant_client.http.models import Distance, VectorParams
    print("[INFO] Gerekli moduller basariyla yuklendi.")
except ImportError as e:
    print(f"[ERROR] Moduller yuklenemedi: {e}")
    sys.exit(1)

def force_reset_qdrant():
    print("=" * 60)
    print("[INFO] QDRANT VEKTOR TABANI TAM TEMIZLEME ARACI")
    print("=" * 60)
    print("Bu script Qdrant uzerindeki 'speaker_reference_embeddings' koleksiyonunu")
    print("API duzeyinde silecek ve sifirdan yeniden olusturacaktir.")
    print("Not: Aktif olarak ayarladiginiz Qdrant ortami (Yerel veya Bulut) temizlenecektir.")
    print("-" * 60)

    try:
        # VectorService'in client'ını al
        service = get_vector_service()
        client = service.client
        collection_name = service.collection_name
        
        # Koleksiyon var mı kontrol et
        collections = client.get_collections().collections
        exists = any(c.name == collection_name for c in collections)
        
        if exists:
            print(f"[DELETE] '{collection_name}' koleksiyonu Qdrant'tan tamamen siliniyor...")
            client.delete_collection(collection_name=collection_name)
            print("   [OK] Eski koleksiyon ve tum vektorler silindi.")
        else:
            print(f"[INFO] '{collection_name}' koleksiyonu zaten mevcut degil.")

        # Koleksiyonu sıfırdan oluştur
        print(f"[CREATE] '{collection_name}' koleksiyonu temiz sekilde yeniden olusturuluyor...")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=192, distance=Distance.COSINE),
        )
        print("   [OK] Temiz koleksiyon olusturuldu! Artik hic eski vektor yok.")
        
    except Exception as e:
        print(f"\n[ERROR] Qdrant sifirlanirken hata olustu: {e}")
        print("\n[TIP] Yerel moddaysaniz app.py sunucunuzun kapali oldugundan, bulut modundaysaniz internet ve API anahtarinizdan emin olun.")
        sys.exit(1)

    print("=" * 60)
    print("[SUCCESS] QDRANT VEKTOR VERILERI SIFIRLANDI!")
    print("=" * 60)

if __name__ == "__main__":
    force_reset_qdrant()
