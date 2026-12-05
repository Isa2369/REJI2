import base64
import io
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from PIL import Image
from simple_lama_inpainting import SimpleLama
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

app = FastAPI()
model = None
executor = ThreadPoolExecutor(max_workers=1)
jobs = {}
lock = Lock()

class InpaintRequest(BaseModel):
    image: str
    mask: str

def check_auth(authorization):
    token = os.getenv("LAMA_BACKEND_TOKEN")
    if token and authorization != "Bearer " + token:
        raise HTTPException(status_code=401, detail="Unauthorized")

@app.on_event("startup")
def startup():
    global model
    model = SimpleLama()
    # Verify actual inference during startup; health is ready only after this passes.
    probe_image = Image.new('RGB', (256, 256), (120, 120, 120))
    probe_mask = Image.new('L', (256, 256), 0)
    with torch.inference_mode():
        probe_result = model(probe_image, probe_mask)
    assert probe_result.size == (256, 256)
    print('LAMA_INFERENCE_SMOKE_TEST_OK 256x256', flush=True)

@app.get("/health")
def health(authorization: str | None = Header(default=None)):
    check_auth(authorization)
    return {"ready": model is not None, "stage": "ready" if model else "loading"}

def process(job_id, payload):
    with lock:
        jobs[job_id]["status"] = "processing"
    try:
        image = Image.open(io.BytesIO(base64.b64decode(payload.image.split(",")[-1]))).convert("RGB")
        mask = Image.open(io.BytesIO(base64.b64decode(payload.mask.split(",")[-1]))).convert("L")
        if mask.size != image.size:
            mask = mask.resize(image.size, Image.Resampling.NEAREST)
        original_size = image.size
        image.thumbnail((256, 256), Image.Resampling.LANCZOS)
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
        with torch.inference_mode():
            output = model(image, mask)
        output = output.resize(original_size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        output.save(buf, format="PNG")
        with lock:
            jobs[job_id] = {"status": "done", "image": base64.b64encode(buf.getvalue()).decode("ascii"), "updated": time.time()}
    except Exception as exc:
        with lock:
            jobs[job_id] = {"status": "error", "error": str(exc), "updated": time.time()}

@app.post("/inpaint/start")
def start(payload: InpaintRequest, authorization: str | None = Header(default=None)):
    check_auth(authorization)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    job_id = uuid.uuid4().hex
    with lock:
        for k in list(jobs):
            if time.time() - jobs[k].get("updated", time.time()) > 3600:
                del jobs[k]
        jobs[job_id] = {"status": "queued", "updated": time.time()}
    executor.submit(process, job_id, payload)
    return {"jobId": job_id, "status": "queued"}

@app.get("/inpaint/status/{job_id}")
def status(job_id: str, authorization: str | None = Header(default=None)):
    check_auth(authorization)
    with lock:
        result = jobs.get(job_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return result

@app.post("/inpaint")
def inpaint(payload: InpaintRequest, authorization: str | None = Header(default=None)):
    check_auth(authorization)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    image = Image.open(io.BytesIO(base64.b64decode(payload.image.split(",")[-1]))).convert("RGB")
    mask = Image.open(io.BytesIO(base64.b64decode(payload.mask.split(",")[-1]))).convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    output = model(image, mask)
    buf = io.BytesIO()
    output.save(buf, format="PNG")
    return {"image": base64.b64encode(buf.getvalue()).decode("ascii")}
