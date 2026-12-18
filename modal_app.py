"""Deploy layanan AI (FastAPI) ke Modal (serverless, tanpa Docker).

Pemakaian (dari folder repo ini, venv aktif):
    pip install modal
    modal setup                      # login sekali
    modal deploy modal_app.py

Secret "trustnsons-ai" dibuat dulu di dashboard Modal (Secrets -> Create -> Custom),
berisi isi .env (ADMIN_SERVICE_TOKEN, HF_TOKEN, GEMINI_API_KEY, CLOUDFLARE_*, dll.).

URL hasil deploy: https://<workspace>--trustnsons-ai.modal.run
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent

image = (
    # Python 3.12: punya wheel untuk semua paket, termasuk scikit-learn 1.7.2 (versi model)
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .env({"STORAGE_DIR": "/data/storage", "PYTHONUNBUFFERED": "1", "U2NET_HOME": "/opt/rembg"})
    # unduh model penghapus latar (PNG transparan) SAAT BUILD, bukan tiap cold start
    .run_commands("python -c \"from rembg import new_session; new_session('isnet-general-use')\"")
    # file model dibaca dari /root/models (app/size_recommender.py: ../models dari folder app)
    .add_local_dir(str(ROOT / "models"), remote_path="/root/models")
    .add_local_python_source("app")
)

# Penyimpanan permanen untuk foto mockup (tidak hilang saat container mati)
volume = modal.Volume.from_name("trustnsons-storage", create_if_missing=True)

app = modal.App("trustnsons-ai", image=image)


@app.function(
    secrets=[modal.Secret.from_name("trustnsons-ai")],
    volumes={"/data": volume},
    cpu=1.0,
    memory=3072,              # MiB; rembg (onnxruntime) memakai ~1,3 GB saat memotong latar
    timeout=600,
    scaledown_window=120,     # container mati 2 menit setelah request terakhir (hemat kredit)
    max_containers=1,
)
@modal.concurrent(max_inputs=20)
@modal.asgi_app(label="trustnsons-ai")
def fastapi_app():
    import threading
    import time

    from app.main import app as web_app

    def _commit_loop():
        # simpan isi Volume ke penyimpanan permanen tiap 15 detik (file mockup tidak hilang saat container mati)
        while True:
            time.sleep(15)
            try:
                volume.commit()
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=_commit_loop, daemon=True).start()
    return web_app