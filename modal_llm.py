import modal

MODEL_NAME = "qwen2.5:14b"

app = modal.App("meetrecall-llm")

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("curl", "ca-certificates", "zstd", "pciutils")
    .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
    .pip_install("fastapi[standard]", "httpx", "pydantic")
    .env({
        "OLLAMA_HOST": "127.0.0.1:11434",
        "OLLAMA_MODELS": "/cache/ollama",
        "OLLAMA_KEEP_ALIVE": "5m",
        "OLLAMA_NUM_PARALLEL": "2",
    })
)

ollama_vol = modal.Volume.from_name("meetrecall-ollama-cache", create_if_missing=True)


@app.cls(
    gpu="L4",
    image=image,
    volumes={"/cache": ollama_vol},
    timeout=600,
    scaledown_window=120,
)
@modal.concurrent(max_inputs=3)
class OllamaLLMService:
    @modal.enter()
    def start_ollama_and_load_model(self):
        import os
        import subprocess
        import time
        import httpx

        os.makedirs("/cache/ollama", exist_ok=True)

        # 1. Konteyner içinde Ollama sunucusunu başlat
        self.proc = subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # 2. Ollama hazır olana kadar bekle
        ready = False
        for _ in range(60):
            try:
                r = httpx.get("http://127.0.0.1:11434/api/tags", timeout=2.0)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(1.0)

        if not ready:
            raise RuntimeError("Ollama sunucusu konteyner içinde başlatılamadı.")

        # 3. Model Volume önbelleğinde yoksa indir ve Volume'e kalıcı yaz
        tags_data = httpx.get("http://127.0.0.1:11434/api/tags", timeout=10.0).json()
        installed = {m.get("name", "") for m in tags_data.get("models", [])}
        if MODEL_NAME not in installed:
            print(f"[Modal-LLM] {MODEL_NAME} indiriliyor (ilk seferde ~9 GB)...")
            subprocess.run(["ollama", "pull", MODEL_NAME], check=True)
            ollama_vol.commit()
            print(f"[Modal-LLM] {MODEL_NAME} önbelleğe kaydedildi.")
        else:
            print(f"[Modal-LLM] {MODEL_NAME} Volume önbelleğinden hazır.")

        # 4. Modeli GPU VRAM'e ısındır (ilk gerçek istek hızlı dönsün)
        try:
            httpx.post(
                "http://127.0.0.1:11434/api/generate",
                json={
                    "model": MODEL_NAME,
                    "prompt": "Merhaba",
                    "stream": False,
                    "options": {"num_predict": 4, "num_ctx": 4096},
                },
                timeout=180.0,
            )
        except Exception as e:
            print(f"[Modal-LLM] Isındırma uyarısı: {e}")

    @modal.exit()
    def stop_ollama(self):
        proc = getattr(self, "proc", None)
        if proc and proc.poll() is None:
            proc.terminate()

    @modal.fastapi_endpoint(method="POST")
    async def generate(self, payload: dict):
        import httpx
        from fastapi import HTTPException

        prompt = (payload.get("prompt") or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="prompt alanı zorunludur.")

        system_prompt = (payload.get("system") or "").strip() or None
        temperature = float(payload.get("temperature", 0.3))
        num_ctx = int(payload.get("num_ctx", 16384))
        num_predict = int(payload.get("num_predict", 2048))

        req_body = {
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
            },
        }
        if system_prompt:
            req_body["system"] = system_prompt

        async with httpx.AsyncClient(timeout=300.0) as client:
            resp = await client.post("http://127.0.0.1:11434/api/generate", json=req_body)

        if resp.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail=f"Ollama yanıt hatası ({resp.status_code}): {resp.text[:300]}",
            )

        data = resp.json()
        return {
            "status": "success",
            "model": MODEL_NAME,
            "text": (data.get("response") or "").strip(),
            "input_tokens": int(data.get("prompt_eval_count") or 0),
            "output_tokens": int(data.get("eval_count") or 0),
        }
