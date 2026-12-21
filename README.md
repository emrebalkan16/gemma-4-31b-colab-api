**English** · [Türkçe](./README.tr.md)

# Gemma 4 31B · Multimodal API

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/emrebalkan16/gemma-4-31b-colab-api/blob/main/Gemma4_31B_it.ipynb)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
![CUDA NVIDIA](https://img.shields.io/badge/CUDA-NVIDIA-76B900)
![Server vLLM](https://img.shields.io/badge/Server-vLLM-2563EB)
![Weights BF16](https://img.shields.io/badge/Weights-BF16-6750cc)

Run [Google Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it) on a single A100 80 GB or RTX PRO 6000 Blackwell 96 GB and send text or images from your computer. The [notebook](./Gemma4_31B_it.ipynb) serves an OpenAI-compatible chat API through vLLM and exposes it over HTTPS with ngrok. The model returns text and supports streaming, reasoning and tool calls.

<p align="center">
  <img src="./docs/flow-en.svg" width="280" alt="Python client · HTTPS + API key · ngrok · vLLM · Gemma 4 31B">
</p>

## Quick start

1. Open the notebook with the Colab button above. Select **Runtime → Change runtime type** and choose an **A100 80 GB** or **RTX PRO 6000 Blackwell 96 GB**. A 40 GB A100 cannot hold the BF16 weights on its own. The notebook checks for compute capability 8.0 or newer and at least 70 GiB of free VRAM, not for a GPU name.
2. Open **Secrets** in the Colab sidebar. Add the values below and enable notebook access.
3. Select **Runtime → Run all**. Leave `STOP = False` in step 9. The first launch installs dependencies and downloads the model.
4. Copy the **base URL ending in `/v1`** from step 8. Keep the runtime connected while using the API.

| Colab secret | Purpose |
| --- | --- |
| `NGROK_TOKEN` | [ngrok authtoken](https://dashboard.ngrok.com/get-started/your-authtoken) for the tunnel. The notebook prompts you if missing. |
| `VLLM_API_KEY` | Shared API key for the server and client. Use at least 32 random ASCII characters without spaces. The notebook generates a temporary key if omitted. |
| `HF_TOKEN` | Optional [Hugging Face token](https://huggingface.co/settings/tokens) for downloads. |

Keep the ngrok and Hugging Face tokens in Colab. The local client needs only the base URL and vLLM key. Clear notebook outputs before sharing, especially if you enabled `SHOW_KEY`.

## Send a streaming request

On your computer, install the client dependencies in the project directory.

```bash
python -m pip install openai python-dotenv
```

If you do not already have a local `.env`, copy [.env.example](./.env.example) to `.env`. Set `GEMMA_BASE_URL` to the URL from step 8 and `VLLM_API_KEY` to the same key used in Colab. Colab does not read this local file.

The example asks a text question by default. Place a JPEG named `photo.jpg` in the current directory to send it for analysis instead.

```python
import base64
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(".env")
client = OpenAI(
    base_url=os.environ["GEMMA_BASE_URL"],
    api_key=os.environ["VLLM_API_KEY"],
    default_headers={"ngrok-skip-browser-warning": "1"},
)

photo = Path("photo.jpg")
content = [{"type": "text", "text": "Tell me one interesting fact about Ankara."}]
if photo.is_file():
    data = base64.b64encode(photo.read_bytes()).decode("ascii")
    content = [
        {"type": "text", "text": "Describe this photo."},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
    ]

stream = client.chat.completions.create(
    model="gemma-4-31B",
    messages=[{"role": "user", "content": content}],
    stream=True,
    max_tokens=512,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
```

Set `enable_thinking` to `True` to try reasoning. Reasoning tokens count toward `max_tokens`, so increase the budget if the final answer is cut off.

## Server configuration

| Setting | Default |
| --- | --- |
| API model ID | `gemma-4-31B` (case-sensitive) |
| Weights | BF16 safetensors, no CPU offload |
| Context per request | 65,536 tokens including images and output |
| Concurrent requests | Up to 4 (`--max-num-seqs 4`) |
| Vision | Up to 6 images per request, direct video input disabled |
| Local address | `127.0.0.1:8000` |
| GPU memory target | 94% |
| Token budget per scheduler iteration | 4,096 across all requests |
| Image processor | max_soft_tokens=1120 |

Requests share the KV cache. Four simultaneous requests may not each fit a full 64K context.

### Observed performance

In an earlier configuration with one active request on an A100 80 GB, the API reported a 65,536-token context limit. A short text request returned its first token in **0.89 s** and a simple image request in **1.05 s** over ngrok. These are individual observations, including network latency. Full-context and four-request load tests are still unverified. A 256K launch ran out of memory on this GPU.

## Manage the session

| Task | Notebook steps |
| --- | --- |
| Verify authentication, model ID and context limit | Run **7**. |
| Refresh the tunnel without reloading weights | Run **8** and update the URL in your local `.env`. |
| Release GPU memory and close the tunnel | Set `STOP = True` and run **9**. |
| Restart in the same session | Restore `STOP = False` and run **6–8**. |

## Troubleshooting

- **401 or 403** — Check that the local API key matches the one used when vLLM started.
- **404** — Confirm that the base URL ends in exactly one `/v1` and the model ID matches step 8.
- **502 or ERR_NGROK_8012** — Run step 7. If the local check fails, inspect step 6 and `/content/gemma31bf16/server.log`. Once the local check passes, rerun step 8.
- **CUDA out of memory** — Check the GPU and free VRAM. On an 80 GB card, try `CTX = 32768` in step 1 and run the notebook again.
