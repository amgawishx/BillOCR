"""Request shapes: OpenAIRequest for the LLM backends, ImageRequest for the
non-LLM ANN image backends (YOLOS detection, BiRefNet segmentation)."""

from typing import Literal

from pydantic import BaseModel


class OpenAIRequestContent(BaseModel):
    type: Literal["text", "image", "image_url"]
    text: str | None
    image: str | None
    image_url: dict[str, str] | None


class OpenAIRequest(BaseModel):
    role: Literal["user"]
    content: list[OpenAIRequestContent]


class ImageRequestContent(BaseModel):
    type: Literal["yolos", "birefnet", "image"]
    image: str


class ImageRequest(BaseModel):
    role: Literal["user"]
    content: list[ImageRequestContent]
