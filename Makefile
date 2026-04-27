# whisper-funasr Makefile
#
# make install   – create venv, install Python deps, download ASR models
# make run       – start the HTTP ASR server (foreground)
# make uninstall – remove the install directory

VENV   := .venv
PYTHON := .venv/bin/python3
HOST   ?= 127.0.0.1
PORT   ?= 8642

.PHONY: install run kill uninstall

# --------------------------------------------------------------------------
install:
	@command -v uv >/dev/null 2>&1 || { echo "error: uv not found, install from https://docs.astral.sh/uv/"; exit 1; }
	@echo "==> Creating virtualenv"
	uv venv --python 3.12 $(VENV)
	uv pip install --python $(PYTHON) \
		librosa==0.11.0 \
		soundfile==0.13.1 \
		funasr_onnx==0.4.1 \
		jieba==0.42.1 \
		modelscope==1.30.0 \
		torch --extra-index-url https://download.pytorch.org/whl/cpu

	@echo "==> Downloading ASR models (first run may take a few minutes)"
	$(PYTHON) -c "\
from modelscope.hub.snapshot_download import snapshot_download; \
[snapshot_download(m, revision='v2.0.5') for m in [\
  'iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-onnx', \
  'iic/punc_ct-transformer_zh-cn-common-vocab272727-onnx']]"

	@echo ""
	@echo "Done. Emacs config (init.org):"
	@echo ""
	@echo "  (setq whisper-server-mode    'remote"
	@echo "        whisper-server-baseurl \"http://$(HOST):$(PORT)\""
	@echo "        whisper--ffmpeg-input-format \"pulse\""
	@echo "        whisper--ffmpeg-input-device \"default\")"
	@echo ""
	@echo "Start server: make run"

# --------------------------------------------------------------------------
run:
	@test -x $(PYTHON) || { echo "run 'make install' first"; exit 1; }
	$(PYTHON) whisper_funasr_server.py --host $(HOST) --port $(PORT)
# --------------------------------------------------------------------------
kill:
	@fuser -k $(PORT)/tcp 2>/dev/null && echo "whisper-funasr: killed" || echo "whisper-funasr: nothing on port $(PORT)"

# --------------------------------------------------------------------------
uninstall:
	rm -rf $(VENV)
