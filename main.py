from fastapi import FastAPI, File, HTTPException, UploadFile

from models.schemas import PlateRecognition, PlateResponse
from services.openai_service import analyze_plate_image

ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}

app = FastAPI(title="Plate Recognition Service")


def parse_plate_response(raw: str) -> PlateRecognition:
    data = {"success": False, "plate": "", "city": "", "color": "", "type": ""}

    for line in raw.strip().splitlines():
        line = line.strip()
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip().lower()
        value = value.strip()

        if key == "success":
            data["success"] = value.lower() == "true"
        elif key == "plate":
            data["plate"] = value.replace(" ", "").upper()
        elif key in data:
            data[key] = value

    return PlateRecognition(**data)


@app.post("/analyze-plate", response_model=PlateResponse)
async def analyze_plate(file: UploadFile = File(...)):
    if not file:
        raise HTTPException(status_code=400, detail="No file provided.")

    mime_type = file.content_type
    if mime_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{mime_type}'. Allowed: {', '.join(ALLOWED_MIME_TYPES)}",
        )

    image_bytes = await file.read()

    raw_response = analyze_plate_image(image_bytes, mime_type)
    recognition = parse_plate_response(raw_response)

    return PlateResponse(recognition=recognition)
