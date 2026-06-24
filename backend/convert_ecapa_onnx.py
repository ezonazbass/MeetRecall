"""
ECAPA-TDNN ONNX DONUSUM SCRIPTI
=================================
Bu script BIR KEZ calistirilir.
ECAPA embedding modelini (TDNN kismi) -> ONNX -> INT8 Quantized ONNX'e donusturur.

NOT: STFT/Fbank (feature extraction) ONNX'e export edilemiyor.
Bu yuzden sadece embedding_model ONNX'e donusturulur.
Feature extraction Python/PyTorch tarafinda kalir.

Kullanim:
    python convert_ecapa_onnx.py
"""

import os
import sys
import io
import time
import tempfile
import subprocess
import numpy as np
from pathlib import Path

# Windows encoding sorunlarini coz
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Windows symlink sorunlarini onle
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
os.environ["SB_LOCAL_STRATEGY"] = "copy"


def phase1_trace_and_save():
    """Asama 1: SpeechBrain modelini yukle, sadece TDNN embedding kismini JIT trace et, kaydet."""
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    base_dir = Path(__file__).resolve().parent.parent
    model_dir = base_dir / "data" / "models" / "spkrec-ecapa-voxceleb"

    txt_path = model_dir / "label_encoder.txt"
    ckpt_path = model_dir / "label_encoder.ckpt"
    if txt_path.exists() and not ckpt_path.exists():
        import shutil
        shutil.copy(txt_path, ckpt_path)

    print("[1/5] SpeechBrain ECAPA modeli yukleniyor...")
    model = EncoderClassifier.from_hparams(
        source=str(model_dir),
        savedir=str(model_dir),
        overrides={"pretrained_path": str(model_dir)},
        run_opts={"device": "cpu"}
    )
    model.eval()
    print("    [OK] Model yuklendi.")

    # Sadece TDNN embedding kismini sarmalayan wrapper
    # STFT/Fbank (compute_features) ONNX'e export edilemiyor,
    # o yuzden sadece embedding_model + mean_var_norm_emb export ediyoruz
    class EmbeddingOnlyWrapper(torch.nn.Module):
        def __init__(self, sb_model):
            super().__init__()
            self.embedding_model = sb_model.mods.embedding_model
            self.mean_var_norm_emb = sb_model.mods.mean_var_norm_emb

        def forward(self, feats):
            # feats: [batch, time, n_mels] (compute_features + mean_var_norm ciktisi)
            embeddings = self.embedding_model(feats, torch.ones(1))
            embeddings = self.mean_var_norm_emb(embeddings, torch.ones(1))
            return embeddings.squeeze(1)

    print("[2/5] Embedding modeli JIT trace ediliyor...")
    wrapper = EmbeddingOnlyWrapper(model)
    wrapper.eval()

    # Feature boyutunu belirlemek icin dummy ses uret
    dummy_wav = torch.randn(1, 48000)
    with torch.no_grad():
        dummy_feats = model.mods.compute_features(dummy_wav)
        dummy_feats = model.mods.mean_var_norm(dummy_feats, torch.ones(1))
        feat_dim = dummy_feats.shape[-1]  # n_mels (genellikle 80)
        feat_time = dummy_feats.shape[1]
        print(f"    Feature boyutu: [{dummy_feats.shape[0]}, {feat_time}, {feat_dim}]")

    # Dogruluk kontrolu
    with torch.no_grad():
        sb_out = model.encode_batch(dummy_wav).squeeze()
        wrapper_out = wrapper(dummy_feats).squeeze()
        pre_check = torch.cosine_similarity(sb_out.unsqueeze(0), wrapper_out.unsqueeze(0)).item()
        print(f"    Wrapper dogruluk: cosine_sim={pre_check:.6f}")

    # JIT trace
    traced_jit = torch.jit.trace(wrapper, dummy_feats)
    tmp_dir = Path(tempfile.mkdtemp(prefix="ecapa_onnx_"))
    jit_path = tmp_dir / "traced_ecapa_emb.pt"
    traced_jit.save(str(jit_path))
    print(f"    [OK] JIT model kaydedildi")

    # Test verileri kaydet
    test_wav = torch.randn(1, 48000)
    with torch.no_grad():
        test_feats = model.mods.compute_features(test_wav)
        test_feats = model.mods.mean_var_norm(test_feats, torch.ones(1))
        sb_emb = model.encode_batch(test_wav).squeeze().cpu().numpy()

    np.save(str(tmp_dir / "test_feats.npy"), test_feats.numpy())
    np.save(str(tmp_dir / "test_embedding_sb.npy"), sb_emb)
    # Feature dim'i de kaydet (vector_service icin gerekecek)
    np.save(str(tmp_dir / "feat_dim.npy"), np.array([feat_dim]))
    print("    [OK] Test verileri kaydedildi.")

    return str(tmp_dir)


def phase2_export_onnx():
    """Asama 2: JIT modelden ONNX'e cevir (SpeechBrain OLMADAN)."""
    import torch
    import torch.onnx

    base_dir = Path(__file__).resolve().parent.parent
    model_dir = base_dir / "data" / "models" / "spkrec-ecapa-voxceleb"
    tmp_dir = Path(os.environ.get("ECAPA_TMP_DIR", tempfile.gettempdir()))

    jit_path = tmp_dir / "traced_ecapa_emb.pt"
    onnx_path = tmp_dir / "embedding_model_emb.onnx"
    quantized_path = model_dir / "embedding_model_quantized.onnx"

    print("[3/5] JIT model ONNX'e donusturuluyor...")
    traced_jit = torch.jit.load(str(jit_path))
    traced_jit.eval()

    # Input: mel-spectrogram features [batch, time_steps, n_mels]
    feat_dim = int(np.load(str(tmp_dir / "feat_dim.npy"))[0])
    dummy_feats = torch.randn(1, 301, feat_dim)  # ~3sn ses icin tipik boyut

    with torch.no_grad():
        torch.onnx.export(
            traced_jit,
            dummy_feats,
            str(onnx_path),
            input_names=["features"],
            output_names=["embedding"],
            dynamic_axes={
                "features": {0: "batch", 1: "time"},
                "embedding": {0: "batch"}
            },
            opset_version=14,
            do_constant_folding=True,
            dynamo=False
        )

    onnx_size = onnx_path.stat().st_size / (1024 * 1024)
    print(f"    [OK] ONNX modeli olusturuldu ({onnx_size:.1f} MB)")

    # INT8 Dynamic Quantization
    print("[4/5] INT8 Dynamic Quantization uygulaniyor...")
    from onnxruntime.quantization import quantize_dynamic, QuantType

    quantize_dynamic(
        str(onnx_path),
        str(quantized_path),
        weight_type=QuantType.QUInt8
    )

    quant_size = quantized_path.stat().st_size / (1024 * 1024)
    print(f"    [OK] Quantized model olusturuldu ({quant_size:.1f} MB)")
    print(f"    Sikistirma orani: {onnx_size/quant_size:.1f}x")

    # Dogrulama
    print("[5/5] Kalite dogrulama testi...")
    import onnxruntime as ort

    test_feats = np.load(str(tmp_dir / "test_feats.npy"))
    sb_embedding = np.load(str(tmp_dir / "test_embedding_sb.npy"))

    session = ort.InferenceSession(str(quantized_path))
    onnx_embedding = session.run(None, {"features": test_feats.astype(np.float32)})[0].squeeze()

    cos_sim = np.dot(sb_embedding, onnx_embedding) / (
        np.linalg.norm(sb_embedding) * np.linalg.norm(onnx_embedding)
    )
    print(f"    Cosine Similarity: {cos_sim:.6f}")
    if cos_sim > 0.95:
        print("    [OK] MUKEMMEL - Vektor kalitesi korunuyor!")
    elif cos_sim > 0.90:
        print("    [OK] IYI - Kabul edilebilir sapma.")
    else:
        print("    [UYARI] Beklenenden fazla sapma var!")

    # Hiz testi
    print("\n    Hiz karsilastirmasi:")
    start = time.perf_counter()
    for _ in range(10):
        with torch.no_grad():
            traced_jit(torch.from_numpy(test_feats))
    jit_time = (time.perf_counter() - start) / 10

    start = time.perf_counter()
    for _ in range(10):
        session.run(None, {"features": test_feats.astype(np.float32)})
    onnx_time = (time.perf_counter() - start) / 10

    print(f"    PyTorch JIT (FP32): {jit_time*1000:.1f} ms/inference")
    print(f"    ONNX INT8:          {onnx_time*1000:.1f} ms/inference")
    if onnx_time > 0:
        print(f"    Hizlanma:           {jit_time/onnx_time:.1f}x")

    # Temizlik
    for tmp in [onnx_path, jit_path, tmp_dir / "test_feats.npy",
                tmp_dir / "test_embedding_sb.npy", tmp_dir / "feat_dim.npy"]:
        if tmp.exists():
            tmp.unlink()
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    print("\n    Ara dosyalar temizlendi.")

    print("\n" + "=" * 60)
    print("  DONUSUM TAMAMLANDI!")
    print(f"  Quantized model: {quantized_path}")
    print("=" * 60)


def main():
    print("=" * 60)
    print("  ECAPA-TDNN -> ONNX Quantization Donusumu")
    print("=" * 60)

    base_dir = Path(__file__).resolve().parent.parent
    model_dir = base_dir / "data" / "models" / "spkrec-ecapa-voxceleb"
    quantized_path = model_dir / "embedding_model_quantized.onnx"

    if quantized_path.exists():
        print(f"\n[!] Quantized model zaten mevcut: {quantized_path}")
        print("    Tekrar donusturmek icin bu dosyayi silin.")
        return

    if len(sys.argv) > 1 and sys.argv[1] == "--phase2":
        phase2_export_onnx()
        return

    # ASAMA 1: SpeechBrain ile JIT trace
    tmp_dir = phase1_trace_and_save()

    # ASAMA 2: ONNX export (AYRI subprocess -- SpeechBrain yok!)
    print("\n--- Asama 2: ONNX export (ayri process) ---")
    python_exe = sys.executable
    script_path = str(Path(__file__).resolve())

    env = os.environ.copy()
    env["ECAPA_TMP_DIR"] = tmp_dir

    result = subprocess.run(
        [python_exe, script_path, "--phase2"],
        capture_output=False,
        text=True,
        env=env
    )

    if result.returncode != 0:
        print("[HATA] ONNX export basarisiz oldu!")
        sys.exit(1)


if __name__ == "__main__":
    main()
