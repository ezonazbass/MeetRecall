import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parent
sys.path.append(str(backend_dir))

try:
    from vector_service import get_vector_service
    print("[INFO] Moduller basariyla yuklendi.")
except ImportError as e:
    print(f"[ERROR] Hata: {e}")
    sys.exit(1)

def view_qdrant_contents():
    print("=" * 60)
    print("[INFO] QDRANT VEKTOR VERITABANI GOZLEMCISI")
    print("=" * 60)

    try:
        service = get_vector_service()
        client = service.client
        collection_name = service.collection_name
        
        # 1. Koleksiyonları Listele
        collections = client.get_collections().collections
        if not collections:
            print("[INFO] Veritabaninda henuz hic koleksiyon olusturulmamis.")
            return

        print(f"[DIR] Mevcut Koleksiyonlar ({len(collections)} adet):")
        for col in collections:
            print(f"   * {col.name}")
        print("-" * 60)

        # 2. Referans koleksiyon bilgilerini çek
        exists = any(c.name == collection_name for c in collections)
        if not exists:
            print(f"[WARNING] '{collection_name}' adinda referans koleksiyonu bulunamadi.")
            return

        info = client.get_collection(collection_name=collection_name)
        print(f"[STATS] Koleksiyon Ozeti: '{collection_name}'")
        print(f"   * Vektor Boyutu: {info.config.params.vectors.size} boyutlu")
        print(f"   * Uzaklik Olcutu: {info.config.params.vectors.distance}")
        print(f"   * Toplam Nokta (Kayit) Sayisi: {info.points_count}")
        print("-" * 60)

        if info.points_count == 0:
            print("[INFO] Koleksiyon bos. Henuz hicbir ses parmak izi kaydedilmemis.")
            return

        # 3. Kayıtlı noktaları (points) çek ve listele (Limit 100)
        print("[DATA] Kayitli Ses Izleri (Vektorler ve Sahipleri):")
        
        points, _ = client.scroll(
            collection_name=collection_name,
            limit=100,
            with_payload=True,
            with_vectors=True
        )

        for idx, pt in enumerate(points, 1):
            payload = pt.payload or {}
            person_name = payload.get("person_name", "Bilinmeyen")
            person_id = payload.get("person_id", "Bilinmeyen ID")
            metadata = payload.get("metadata", {})
            
            vector_preview = ""
            if pt.vector:
                vector_preview = str([round(num, 4) for num in pt.vector[:5]])[:-1] + ", ...]"
            
            print(f"\n* Kayit #{idx}:")
            print(f"   * Isim: {person_name} (SQLite ID: {person_id})")
            print(f"   * Qdrant Point ID (UUID): {pt.id}")
            if metadata:
                print(f"   * Ek Bilgi (Metadata): {metadata}")
            print(f"   * Ses Parmak Izi (Vektor Ilk 5 Hane): {vector_preview}")

    except Exception as e:
        print(f"\n[ERROR] Qdrant verileri okunurken hata olustu: {e}")
        print("\n[TIP] Eger bulut modundaysaniz internetinizi, yerel modundaysaniz sunucunun kapali oldugunu kontrol edin.")

    print("=" * 60)

if __name__ == "__main__":
    view_qdrant_contents()
