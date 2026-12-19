"""Shared media helpers for the HTTP backends (data-URI image encoding)."""

import base64
from pathlib import Path

# extension -> data-URI mime; jpg->jpeg and tif->tiff are the only non-literal entries
MIME_BY_EXT = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
    "bmp": "image/bmp",
    "tif": "image/tiff",
    "tiff": "image/tiff",
    "avif": "image/avif",
}


def data_uri_for(path: str | Path) -> str:
    """Converts one image file to its base64 data URI; the extension
    determines the MIME type (unknown extensions default to jpeg)."""
    path = Path(path)
    ext = path.name.split(".")[-1].lower() if "." in path.name else ""
    mime = MIME_BY_EXT.get(ext, "image/jpeg")
    b64 = base64.b64encode(path.read_bytes()).decode()
    return f"data:{mime};base64,{b64}"