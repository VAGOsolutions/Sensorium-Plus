"""Pre-fetch every model the GPU stack (docker-compose.gpu.yml) loads into its shared HF cache,
so no service downloads on first start and the cache can be shipped to an offline machine.

Usage (from the project root):
    uv run --no-project --with huggingface_hub python scripts/download_models.py [HF_HOME]

HF_HOME defaults to ./.stack/cache/huggingface, which every service mounts as its HF cache.
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS = [
    # "cyankiwi/Qwen3.8-27B-AWQ-INT4",                       # legacy llm (vLLM)
    # "google/gemma-4-12B-it-qat-w4a16-ct",                  # legacy llm (vLLM, dual-GPU)
    "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",              # llm (vLLM, NVIDIA CUDA)
    "CohereLabs/cohere-transcribe-2.0-vllm",                 # stt (vLLM, NVIDIA CUDA)
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",                         # tts
    "Qwen/Qwen3-Embedding-0.6B",                             # backend: RAG embeddings
    "Systran/faster-whisper-base",                           # backend: fallback/local STT
    "sentence-transformers/clip-ViT-B-32",                   # image_service: image embedder
    "sentence-transformers/clip-ViT-B-32-multilingual-v1",   # image_service: text embedder
]

# Formats nothing here loads; safetensors is used wherever a repo also has a .bin copy.
IGNORE = ["onnx/*", "openvino/*", "*.h5", "*.msgpack", "*.ot", "pytorch_model.bin", "*/pytorch_model.bin"]


def main():
    hf_home = Path(sys.argv[1] if len(sys.argv) > 1 else ".stack/cache/huggingface")
    cache_dir = hf_home / "hub"
    for repo in MODELS:
        print(f"==> {repo}", flush=True)
        snapshot_download(repo, cache_dir=cache_dir, ignore_patterns=IGNORE)
    print(f"All models in {cache_dir}")


if __name__ == "__main__":
    main()
