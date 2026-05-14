import os
from pathlib import Path
import uuid

# Windows'ta symlink hatalarını önlemek için ortam değişkenleri
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
os.environ["SB_LOCAL_STRATEGY"] = "copy"
os.environ["HF_HUB_OFFLINE"] = "1" 

from db import DATA_DIR

class VectorService:
    def __init__(self, collection_name="speaker_reference_embeddings"):
        self.collection_name = collection_name
        self.db_path = DATA_DIR / "vector_db"
        self.db_path.mkdir(parents=True, exist_ok=True)
        
        # Qdrant Client (Lazy load is not strictly necessary here but good for consistency)
        from qdrant_client import QdrantClient
        self.client = QdrantClient(path=str(self.db_path))
        
        self._ensure_collection()
        self.model = None # Model ilk kullanımda yüklenecek

    def _ensure_collection(self):
        from qdrant_client.http.models import Distance, VectorParams
        collections = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)
        if not exists:
            print(f"Yeni koleksiyon olusturuluyor: {self.collection_name}")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=192, distance=Distance.COSINE),
            )

    def _load_model(self):
        """Ağır AI modelini sadece ihtiyaç duyulduğunda yükler."""
        if self.model is not None:
            return

        print("--- 🧠 AI Modeli Yukleniyor (Bu islem zaman alabilir) ---")
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        from huggingface_hub import snapshot_download

        base_dir = Path(__file__).resolve().parent.parent
        model_dir = base_dir / "data" / "models" / "spkrec-ecapa-voxceleb"
        model_dir.mkdir(parents=True, exist_ok=True)

        try:
            snapshot_download(
                repo_id="speechbrain/spkrec-ecapa-voxceleb",
                local_dir=str(model_dir),
                local_dir_use_symlinks=False
            )
        except Exception as e:
            print(f"Model indirme uyarisi: {e}")

        # Label encoder fix
        txt_path = model_dir / "label_encoder.txt"
        ckpt_path = model_dir / "label_encoder.ckpt"
        if txt_path.exists() and not ckpt_path.exists():
            import shutil
            shutil.copy(txt_path, ckpt_path)

        self.model = EncoderClassifier.from_hparams(
            source=str(model_dir),
            savedir=str(model_dir),
            overrides={"pretrained_path": str(model_dir)}
        )
        print("--- ✅ Model basariyla yuklendi. ---")

    def get_embedding(self, audio_data):
        self._load_model()
        import torch
        import torchaudio
        import soundfile as sf
        
        try:
            if isinstance(audio_data, (str, os.PathLike)):
                data, fs = sf.read(audio_data)
                if len(data.shape) == 1:
                    signal = torch.from_numpy(data).unsqueeze(0).float()
                else:
                    signal = torch.from_numpy(data).T.float()
            elif isinstance(audio_data, torch.Tensor):
                signal = audio_data
                fs = 16000 
            elif isinstance(audio_data, tuple) and len(audio_data) == 2:
                signal, fs = audio_data
            else:
                raise ValueError("Desteklenmeyen veri tipi.")

            if signal.shape[0] > 1:
                signal = torch.mean(signal, dim=0, keepdim=True)

            if fs != 16000:
                resampler = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)
                signal = resampler(signal)

            embeddings = self.model.encode_batch(signal)
            return embeddings[0][0].tolist()
            
        except Exception as e:
            print(f"Embedding hatasi: {e}")
            return None

    def upsert_speaker(self, person_id, person_name, vector, metadata=None):
        from qdrant_client.http.models import PointStruct
        point_id = str(uuid.uuid4())
        payload = {"person_id": person_id, "person_name": person_name, "metadata": metadata or {}}
        self.client.upsert(
            collection_name=self.collection_name,
            points=[PointStruct(id=point_id, vector=vector, payload=payload)]
        )
        return point_id

    def search_speaker(self, vector, threshold=0.6, limit=3):
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            limit=limit,
            with_payload=True
        ).points
        
        hits = []
        for res in search_result:
            if res.score >= threshold:
                hits.append({
                    "person_id": res.payload.get("person_id"),
                    "person_name": res.payload.get("person_name"),
                    "score": round(res.score, 4)
                })
        return hits

_vector_service = None
def get_vector_service():
    global _vector_service
    if _vector_service is None:
        _vector_service = VectorService()
    return _vector_service
