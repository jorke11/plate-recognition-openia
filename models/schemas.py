from pydantic import BaseModel
from typing import Union


class PlateRecognition(BaseModel):
    success: bool
    plate: str
    city: str
    color: str
    type: str


class TrainingMessage(BaseModel):
    role: str
    content: Union[str, list]


class PlateResponse(BaseModel):
    recognition: PlateRecognition
