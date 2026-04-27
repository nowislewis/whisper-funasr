#!/usr/bin/env python3
"""whisper-funasr: FunASR/Paraformer HTTP server – whisper.el remote-mode compatible.

A self-contained FunASR/Paraformer HTTP server.
Requires only the Python packages installed by `make install`.

Endpoint
--------
POST /inference
  multipart/form-data:
    file      – WAV audio (16 kHz mono recommended)
    language  – (optional) "zh" | "auto" | ...  default: "zh"
  response:
    {"text": "识别结果"}

Usage
-----
  python3 whisper_funasr_server.py [--host 127.0.0.1] [--port 8642]

Emacs (init.org):
  (setq whisper-server-mode    'remote
        whisper-server-baseurl "http://127.0.0.1:8642"
        whisper--ffmpeg-input-format "pulse"
        whisper--ffmpeg-input-device "default")
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

logging.basicConfig(
    stream=sys.stderr,
    level=getattr(logging, os.environ.get("WHISPER_FUNASR_LOG_LEVEL", "WARNING")),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

_MODEL_REVISION = "v2.0.5"
_ASR_MODEL  = "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-onnx"
_PUNC_MODEL = "iic/punc_ct-transformer_zh-cn-common-vocab272727-onnx"

_asr  = None
_punc = None


def _model_dir(model_id: str) -> Path:
    from modelscope.hub.snapshot_download import snapshot_download
    return Path(snapshot_download(model_id, revision=_MODEL_REVISION))


def _load_model(model_id: str, cls, attr: str) -> None:
    model_dir = _model_dir(model_id)
    threads = int(os.environ.get("OMP_NUM_THREADS", "8"))
    globals()[attr] = cls(
        str(model_dir), batch_size=1, device_id=-1,
        quantize=(model_dir / "model_quant.onnx").exists(),
        intra_op_num_threads=threads,
    )
    logger.info("%s loaded", cls.__name__)


def _load() -> None:
    import concurrent.futures
    import funasr_onnx.paraformer_bin  # noqa: F401 – pre-import to avoid thread deadlock
    import funasr_onnx.punc_bin        # noqa: F401
    import funasr_onnx.utils.utils     # noqa: F401
    from funasr_onnx.paraformer_bin import Paraformer
    from funasr_onnx.punc_bin import CT_Transformer
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [
            pool.submit(_load_model, _ASR_MODEL,  Paraformer,     "_asr"),
            pool.submit(_load_model, _PUNC_MODEL, CT_Transformer, "_punc"),
        ]
        for f in futs:
            f.result()


def _transcribe(wav_path: str) -> str:
    raw_text = str(_asr([wav_path])[0].get("preds", ("",))[0]).strip()
    if not raw_text:
        return ""
    text = _punc(raw_text)
    return str(text[0] if isinstance(text, tuple) else text).strip()


# ---------------------------------------------------------------------------
# Multipart parser (stdlib only)
# ---------------------------------------------------------------------------
def _parse_multipart(data: bytes, boundary: bytes) -> dict[str, bytes]:
    parts: dict[str, bytes] = {}
    for chunk in data.split(b"--" + boundary):
        if b"Content-Disposition" not in chunk:
            continue
        try:
            header_block, body = chunk.split(b"\r\n\r\n", 1)
        except ValueError:
            continue
        body = body.rstrip(b"\r\n--")
        for line in header_block.splitlines():
            if b"Content-Disposition" in line:
                for part in line.split(b";"):
                    part = part.strip()
                    if part.startswith(b'name="'):
                        parts[part[6:-1].decode()] = body
    return parts


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------
class _Handler(BaseHTTPRequestHandler):

    def log_message(self, fmt: str, *args: object) -> None:
        logger.debug(fmt, *args)

    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/inference":
            self._json(404, {"error": "not found"})
            return

        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        ct   = self.headers.get("Content-Type", "")

        boundary = b""
        for part in ct.split(";"):
            part = part.strip()
            if part.startswith("boundary="):
                boundary = part[9:].strip('"').encode()

        if not boundary:
            self._json(400, {"error": "missing boundary"})
            return

        fields = _parse_multipart(body, boundary)
        if "file" not in fields:
            self._json(400, {"error": "missing file field"})
            return

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp = f.name
            f.write(fields["file"])
        try:
            text = _transcribe(tmp)
        except Exception as exc:
            logger.exception("Transcription failed")
            self._json(500, {"error": str(exc)})
            return
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

        self._json(200, {"text": text})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="whisper-funasr ASR HTTP server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8642)
    args = parser.parse_args()

    _load()

    server = HTTPServer((args.host, args.port), _Handler)
    print(f"whisper-funasr: ready on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
