[English](./README.md) · **Türkçe**

# Gemma 4 31B · Multimodal API

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/emrebalkan16/gemma-4-31b-colab-api/blob/main/Gemma4_31B_it.ipynb)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
![CUDA NVIDIA](https://img.shields.io/badge/CUDA-NVIDIA-76B900)
![Sunucu vLLM](https://img.shields.io/badge/Sunucu-vLLM-2563EB)
![Ağırlıklar BF16](https://img.shields.io/badge/A%C4%9F%C4%B1rl%C4%B1klar-BF16-6750cc)

[**Notebook’u incele**](./Gemma4_31B_it.ipynb) · [Google Colab](https://colab.research.google.com/) · [Model kartı](https://huggingface.co/google/gemma-4-31B-it)

Bu notebook, Google’ın Gemma 4 31B IT modelini Colab GPU’suna yükler ve vLLM üzerinden OpenAI uyumlu bir sohbet API’si sunar. ngrok ile oluşturulan HTTPS adresini kullanarak kendi bilgisayarınızdan metin veya görsel gönderebilir, yanıtı akış halinde alabilirsiniz.

Model görselleri yorumlar ve metin üretir. Görsel üretimi bu kurulumun kapsamı dışındadır.

<p align="center">
  <img src="./docs/flow-tr.svg" width="280" alt="Python istemcisi · HTTPS + API anahtarı · ngrok · vLLM · Gemma 4 31B">
</p>

## Hızlı başlangıç

1. [Notebook dosyasını](./Gemma4_31B_it.ipynb) indirin. Colab’da **Dosya → Not defteri yükle** ile açın. Alternatif olarak Colab’ın **GitHub** sekmesine bu deponun adresini yapıştırın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir** menüsünden GPU seçin. Bu yapılandırma **A100 80 GB** ve **RTX PRO 6000 Blackwell 96 GB** ile kullanılabilir. A100 40 GB, BF16 ağırlıklarını tek başına barındıramaz. Notebook GPU adına değil, en az 8.0 işlem kapasitesine ve en az 70 GiB boş belleğe bakar.
3. Sol menüdeki anahtar simgesinden aşağıdaki sırları ekleyin ve bu notebook için erişimi açın.
4. **Çalışma zamanı → Tümünü çalıştır** seçeneğini kullanın. İlk çalıştırmada bağımlılıklar ve model ağırlıkları indirilir. Son hücredeki `STOP = False` değerini koruyun.
5. **8. adımda** yazdırılan, `/v1` ile biten adresi istemcinize kopyalayın. Colab oturumu açık kaldığı sürece tüneli kullanabilirsiniz.

### Colab Secrets

| Ad | Ne için kullanılır? |
| --- | --- |
| `NGROK_TOKEN` | [ngrok hesabınızdan](https://dashboard.ngrok.com/get-started/your-authtoken) aldığınız tünel kimlik bilgisi. Eksikse notebook çalışırken sorulur. |
| `VLLM_API_KEY` | Sunucunun ve istemcinin paylaştığı API anahtarı. En az 32 karakterlik, boşluksuz, rastgele bir ASCII değeri seçin. Eksikse notebook geçici bir anahtar üretir. |
| `HF_TOKEN` | İsteğe bağlı [Hugging Face erişim anahtarı](https://huggingface.co/settings/tokens). Model indirilirken kullanılır. |

**Gizlilik:** Yerel istemcinin yalnızca vLLM anahtarına ve sunucu adresine ihtiyacı vardır. ngrok ve Hugging Face anahtarlarını istemciye kopyalamayın. Notebook’u paylaşmadan önce hücre çıktılarını temizleyin. Özellikle `SHOW_KEY = True` kullanırsanız anahtar çıktıda görünür.

## Bilgisayarınızdan ilk istek

Proje klasöründe aşağıdaki paketleri kurun.

```bash
python -m pip install openai python-dotenv
```

Yerel `.env` dosyanız yoksa [.env.example](./.env.example) dosyasını `.env` adıyla kopyalayın. `GEMMA_BASE_URL` alanına 8. adımdaki tam adresi, `VLLM_API_KEY` alanına Colab’da kullandığınız API anahtarını yazın. Notebook yerel `.env` dosyasını kendiliğinden okumaz.

Aşağıdaki örnek, bulunduğunuz klasörde `photo.jpg` varsa görseli açıklar. Dosya yoksa bir metin sorusu sorar.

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

Düşünme modunu denemek için `enable_thinking` değerini `True` yapın. Düşünme sırasında üretilen tokenlar da yanıt bütçesini tüketir. Nihai yanıt yarıda kalırsa `max_tokens` değerini artırın.

## Çalışan yapılandırma

| Ayar | Değer |
| --- | --- |
| Kaynak model | `google/gemma-4-31B-it` |
| API model adı | `gemma-4-31B` (büyük/küçük harfe dikkat edin) |
| Ağırlıklar | BF16, safetensors, CPU aktarımı kapalı |
| Bağlam | 65.536 token, görseller ve yanıt dahil |
| Eşzamanlı istek | En fazla 4 (`--max-num-seqs 4`) |
| Görsel sınırı | İstek başına 6 görsel, doğrudan video girişi kapalı |
| Yerel sunucu | `127.0.0.1:8000` |
| vLLM GPU bellek hedefi | %94 |
| Her zamanlama adımındaki token sınırı | Tüm istekler için toplam 4.096 |
| Görsel işleme ayarı | max_soft_tokens=1120 |

İstekler KV önbelleğini paylaşır. Dört isteğin aynı anda 65.536 token kullanabileceği garanti edilmez.

Önceki yapılandırmada A100 80 GB üzerinde tek eşzamanlı istek ayarıyla sunucu 65.536 token sınırı bildirdi. Kısa metin, görsel, akış ve düşünme istekleri başarıyla yanıtlandı. Tam 65.536 token veya dört eşzamanlı istekle yük testi yapılmadı. Aynı GPU’da 256K denemesi bellek yetersizliğiyle sonuçlandı.

## Oturumu yönetme

| Yapmak istediğiniz işlem | Çalıştırılacak adım |
| --- | --- |
| Model adı, bağlam sınırı ve anahtar kontrolünü tekrarlamak | **7** |
| Modeli yeniden yüklemeden tüneli yenilemek | **8**. Yeni adresi yerel `.env` dosyasına yazın. |
| GPU belleğini serbest bırakmak ve tüneli kapatmak | **9**. `STOP = True` yapıp hücreyi çalıştırın. |
| Aynı oturumda modeli yeniden başlatmak | `STOP = False` değerini geri yükleyip **6–8** adımlarını çalıştırın. |

## Sorun giderme

- **401 veya 403** — İstemcideki `VLLM_API_KEY` ile sunucunun başlatıldığı anahtarın eşleştiğini kontrol edin.
- **404** — İstemci adresi yalnızca bir kez `/v1` ile bitmeli. Model adını 8. adımdaki haliyle kullanın.
- **502 / ERR_NGROK_8012** — Önce 7. adımı çalıştırın. Yerel API yanıt vermiyorsa 6. adımın çıktısını ve `/content/gemma31bf16/server.log` dosyasını inceleyin. Yerel kontrol geçince 8. adımı çalıştırın.
- **CUDA out of memory** — GPU modelini ve boş belleği kontrol edin. 80 GB kartta gerekirse 1. adımdaki `CTX` değerini `32768` yapıp notebook’u baştan çalıştırın.
