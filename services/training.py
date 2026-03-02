import base64
import json
import os
from services.openai_service import SYSTEM_PROMPT

from config import settings


def build_training_record(image_bytes: bytes, mime_type: str, assistant_response: str) -> dict:
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:{mime_type};base64,{b64}"

    record = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "Analyze the plate in this image."},
                ],
            },
            {"role": "assistant", "content": assistant_response},
        ]
    }

    training_file = os.path.join(settings.training_dir, "plates.jsonl")
    os.makedirs(settings.training_dir, exist_ok=True)
    with open(training_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return record
