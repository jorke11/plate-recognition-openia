import base64
from openai import OpenAI

from config import settings

SYSTEM_PROMPT = (
    "Eres un experto en OCR para reconocer placa de vehículos, debes regresarme en el "
    "formato que te indico abajo, la ciudad y el color del vehículo son opcionales y "
    "tipo de placa, si es amarilla es particular, si es blanca es publica.\n\n"
    "success:true\n"
    "plate: PLACA\n"
    "city: CIUDAD\n"
    "color: Rojo\n"
    "type: PARTICULAR\n\n"
    "si no encuentra la placa:\n"
    "success:false\n"
    "plate: no encontrado\n"
    "city: no encontrado\n"
    "color: no encontrado\n"
    "type: no encontrado"
)


def analyze_plate_image(image_bytes: bytes, mime_type: str) -> str:
    client = OpenAI(api_key=settings.openai_api_key)
    model = settings.openai_model

    b64 = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:{mime_type};base64,{b64}"

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "Analyze the plate in this image."},
                ],
            },
        ],
    )

    return response.choices[0].message.content
