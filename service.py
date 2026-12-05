import base64
import io
import os
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from PIL import Image
from simple_lama_inpainting import SimpleLama

app = FastAPI()
model = None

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

@app.get("/health")
def health(authorization: str | None = Header(default=None)):
    check_auth(authorization)
    return {"ready": model is not None, "stage": "ready" if model else "loading"}

@app.post("/inpaint")
def inpaint(payload: InpaintRequest, authorization: str | None = Header(default=None)):
    check_auth(authorization)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        image = Image.open(io.BytesIO(base64.b64decode(payload.image.split(",")[-1]))).convert("RGB")
        mask = Image.open(io.BytesIO(base64.b64decode(payload.mask.split(",")[-1]))).convert("L")
        if mask.size != image.size:
            mask = mask.resize(image.size, Image.Resampling.NEAREST)
        output = model(image, mask)
        buf = io.BytesIO()
        output.save(buf, format="PNG")
        return {"image": base64.b64encode(buf.getvalue()).decode("ascii")}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
