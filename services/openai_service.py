import base64
from openai import OpenAI

from config import settings

SYSTEM_PROMPT = (
    "Eres un experto en OCR especializado en reconocimiento de placas vehiculares. "
    "Analiza la imagen y extrae la información de la placa.\n\n"
    "Reglas para el campo 'type' según el color de la placa:\n"
    "- Amarilla: PARTICULAR\n"
    "- Blanca: PUBLICO\n"
    "- Roja: DIPLOMATICO\n"
    "- Verde: OFICIAL\n"
    "- Otro color: DESCONOCIDO\n\n"
    "Para el campo 'city': infiere la ciudad o departamento según el formato de la placa si es posible, "
    "de lo contrario usa 'no encontrado'.\n\n"
    "Responde ÚNICAMENTE con el siguiente formato exacto, sin texto adicional, sin explicaciones:\n\n"
    "success: true\n"
    "plate: PLACA\n"
    "city: CIUDAD\n"
    "color: COLOR\n"
    "type: TIPO\n\n"
    "Si no se puede leer la placa:\n\n"
    "success: false\n"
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
                    {"type": "text", "text": "Analiza la placa en esta imagen."},
                ],
            },
        ],
    )

    return response.choices[0].message.content
