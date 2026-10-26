import time
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from translate import MODEL_PATH, device, translate

app = FastAPI(title="TR-EN Transformer", version="1.0")
app.mount("/static", StaticFiles(directory="static"), name="static")
translate("Merhaba.", beam_size=1)

@app.get("/")
def index():
    return FileResponse("static/index.html")

class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    mode: Literal["fast", "quality"] = "quality"

class TranslateResponse(BaseModel):
    translation: str
    mode: str
    time_ms: float

@app.get("/health")
def health():
    return {"status": "ok", "device": device, "model": MODEL_PATH}

@app.post("/translate", response_model=TranslateResponse)
def translate_text(request: TranslateRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="text is empty")

    start = time.perf_counter()
    beam_size = 1 if request.mode == "fast" else 4
    translation = translate(request.text, beam_size)
    elapsed = (time.perf_counter() - start) * 1000

    return TranslateResponse(translation=translation, mode=request.mode, time_ms=round(elapsed, 1))