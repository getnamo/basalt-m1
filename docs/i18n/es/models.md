# Modelos

> Languages: [English](../../models.md) · [Русский](../ru/models.md) · [中文](../zh/models.md) · **Español** · [Français](../fr/models.md) · [日本語](../ja/models.md) · [Deutsch](../de/models.md) · [한국어](../ko/models.md) · [Bahasa Indonesia](../id/models.md)

## Modelos verificados

Los modelos se descargan desde HuggingFace y se guardan en caché en `~/.cache/huggingface/hub/`. Hay más de 42 checkpoints verificados de chat, MoE, QTIP, PV-Tuned, GSQ-RCO, OCR, TTS neuronal, embeddings, rerank y decisión System One publicados con botones **Run with Basalt** de un clic ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en) → `basalt://run?model=...`) en la [colección de Hugging Face de `goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc).

```bash
basalt models download goodmai/gemma-4-12B-it-qat-4bit
basalt models download goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native
```

### Novedades en 0.14

Extracto: la tabla completa de mediciones de 0.14 está en [la versión en inglés](../../models.md#measured-for-014).

| Modelo / Kernel | Rol / Arquitectura | Memoria activa | Rendimiento / Calidad | Notas |
|---|---|---|---|---|
| `LiquidAI/LFM3-1.7B-MLX-4bit` | 1.7B híbrido (`lfm3`: 13 capas short-conv, 6 de atención completa y 5 de ventana deslizante, sandwich norm) | 1.16 GB de pico de GPU (0.97 GB de pesos) | 156–170 tok/s | **Nuevo.** Respuestas correctas con y sin razonamiento (`enable_thinking`), reutilización de la caché del prompt en el turno 2; en [#973](https://github.com/goodmai/basalt/pull/973). `LiquidAI/LFM3-VL-2B-MLX-4bit` (`lfm3_vl`) es la fase 2 y aún no está verificado ([#971](https://github.com/goodmai/basalt/issues/971)) |

#### Drafters asistentes de Gemma 4 (`--mtp`)

Google publica un drafter pequeño para cada tamaño de Gemma 4: `google/gemma-4-{E2B,E4B,12B,26B-A4B,31B}-it-assistant`. `--mtp` encuentra en la caché local uno que encaje con el modelo objetivo, o usa el indicado con `--mtp-model`. El objetivo verifica cada token del borrador, así que la salida no cambia ([`--mtp-model`](../../commands.md), [#935](https://github.com/goodmai/basalt/issues/935), [#946](https://github.com/goodmai/basalt/pull/946)).

```bash
basalt serve --model mlx-community/gemma-4-12B-it-qat-4bit --mtp --mtp-model google/gemma-4-12B-it-assistant --rest
```

M4 Pro, 24 GB, compilación release (main `f5fc04d`), cuatro casos (razonamiento, sin razonamiento, código, segundo turno):

| Objetivo | Decodificación, normal | Decodificación, `--mtp` | TTFT de la primera petición, normal → `--mtp` | Aceptación del borrador |
|---|---|---|---|---|
| `mlx-community/gemma-4-12B-it-qat-4bit` | 19.0–21.2 tok/s | 32.4–38.4 tok/s (≈1.7×) | 1.08 → 5.23 s | 0.78–0.86 |
| `mlx-community/gemma-4-26B-A4B-it-qat-4bit` | 56.3–64.5 tok/s | 54.8–67.3 tok/s (sin ganancia) | 0.46 → 26.85 s | 0.76–0.89 |

Use el drafter con el modelo denso 12B. En el MoE 26B-A4B no mejora la decodificación y cuesta tiempo hasta el primer token; esa regresión sigue abierta en [#967](https://github.com/goodmai/basalt/issues/967).

#### Calidad frente a BF16 (0.14)

`basalt models quality <pack> --reference <file>` puntúa un pack cuantizado frente a una referencia BF16 sin cargar el modelo BF16 en el Mac: divergencia KL media y p99 (una cota inferior: los 32 tokens principales de la referencia más un grupo de cola), coincidencia top-1 y razón de PPL, con teacher forcing a través del motor ([cómo funciona](../../commands.md#quality-suite), [#958](https://github.com/goodmai/basalt/issues/958)). Referencias: 96 prompts (32 de chat, 32 de código, 32 de razonamiento) con continuaciones greedy de 256 tokens de los checkpoints BF16 públicos, sin razonamiento. M4 Pro, 24 GB, compilación release (main `60a3086`).

| Pack | KL media | KL p99 | Top-1 | Razón de PPL | Top-1 en chat | Top-1 en razonamiento |
|---|---|---|---|---|---|---|
| `goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX` | **0.0145** | **0.184** | **96.68 %** | **1.014** | 93.85 % | 98.41 % |
| `goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX` | 0.0567 | 0.730 | 93.74 % | 1.058 | 88.28 % | 96.79 % |
| `goodmai/Qwen3.8-27B-3bit-MLX-TextOnly` | 0.0954 | 1.177 | 91.88 % | 1.108 | 85.61 % | 95.64 % |
| `mlx-community/gemma-4-12B-it-qat-4bit` | 0.0419 | 0.697 | 95.63 % | 1.054 | 92.85 % | 97.58 % |

PV-MACaQ a 3 bits elimina cerca del 40 % de la KL del 3-bit simple y reduce a la mitad su penalización de PPL (+10.8 % → +5.8 %); a 4 bits queda cerca de BF16. El chat es la categoría más sensible en todos los packs y el razonamiento la menos sensible. Aún sin puntuar: packs QTIP, GSQ-RCO y NVFP4, formatos de KV, Gemma 4 26B-A4B.

### Medidos para 0.12

M4 Pro, 24 GB, compilación release (`620641c` / `82a99d4`), noviembre de 2026 (`--reasoning-effort none --kv-bits 4`).

| Modelo | Rol / Arquitectura | Memoria activa | Decodificación tok/s | Escalera / Notas |
|---|---|---|---|---|
| `goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX` | 31B híbrido denso (attn/embed 4-bit + MLP PV-MACaQ afín 3-bit) | 15.1 GB (18.09 GB pico) | 11.6–13.5 (p50 `14.07`, p95 `14.42`) | **3/3 calentamiento, 4/5 peldaños + Lunar 4/6**, `probe_ppl = 2.39`, 50.6% de aceptación de lookup; cabe en Mac de 24 GB donde 4-bit da OOM (`--prompt-cache-mb 0 --wired-limit`) |
| `goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX` | 27B híbrido denso (48 attn lineales + 16 completas, 496 módulos MACaQ 4-bit g64) | 15.3 GB (17.45 GB pico) | 9.4–11.4 (p50 `11.59`, p95 `11.86`) | **3/3 calentamiento, 4/5 peldaños**, `probe_ppl = 1.23`, `SQNR 20.61 → 21.59 dB` (`MSE −19.5%`), deriva máx. en 64 capas `5.53%` (`#630`) |
| `Qwen3.5-9B-PV-MACaQ-4bit` (desde `Qwen3.5-9B-8bit`) | 9B híbrido (24 attn lineales + 8 completas, 200 módulos MACaQ 4-bit g64) | 6.68 GB (−33% frente a 8-bit) | 35.6–41.6 (p50 `43.22`, +52% frente a 8-bit) | **3/3 calentamiento, 4/5 peldaños** (100% paridad con ref. 8-bit `24.7–27.3 tok/s`), `valKL = 0.0044`, `probe_ppl = 1.28`, deriva máx. por capa `3.37%` |
| `goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit-Affine-MLX` | 26B MoE (`A4B`, 128 expertos, top-8, MACaQ afín g32 + MLP compartido 8-bit) | 16.75 GB | 49.2–54.8 (+82% por switch WHT de `#628`) | **3/3 calentamiento, 3/5 peldaños** (`biquad-complex`, `fourier`, `pump`); aceleración de kernel `3.41×` (`2.06 → 0.60 ms`, `#628`) |
| `goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX` | 35B MoE (`A3B`, 120 capas `MACaQSwitchLinear`) | 14.64 GB | 64.0–74.7 (68.7 en 8k) | **3/3 calentamiento, 1/5 peldaños**, `probe_ppl = 1.46`, switch WHT de una pasada (`#628`) |
| `goodmai/gemma-4-26B-A4B-it-qat-4bit` | 26B MoE (`A4B`, QAT 4-bit) | 14.92 GB | 56.0–63.4 | **3/3 calentamiento, 4/5 peldaños** (`pump` ✅, `lunar 5/6`) |
| `goodmai/gemma-4-12B-it-qat-4bit` | 12B denso QAT 4-bit | 10.51 GB | 18.8–22.2 | **3/3 calentamiento, 4/5 peldaños** (`lunar` ✅ 6/6) |
| Vídeo / Imagen / Voz dúplex / Música (`LTX-2.5 AV-DiT`, `Kandinsky 6.0`, `LingBot-Video`, `Wan 2.2`, `LFM2.5-Audio`, `FLUX.3`, `SeedVR2`, `ACE-Step 1.5`) | **Andamiaje (scaffold)** (semilla aleatoria fija, coincidencia parcial; sin verificar con pesos reales) | — | — | Solo andamiaje de pipeline y kernels Metal; pesos reales en [#824](https://github.com/goodmai/basalt/issues/824), [#826](https://github.com/goodmai/basalt/issues/826) |

### Medidos para 0.11

M4 Pro, 24 GB, compilación release, noviembre de 2026.

| Modelo | Rol / Arquitectura | Memoria activa | Rendimiento / Latencia | Notas |
|---|---|---|---|---|
| `Recursive/Flint-40B-A2.5B` (`flint-oQ3e`) | 40B-A2.5B MoE híbrido deslizante/completo (`512` enrutados, top-10 + 1 compartido) | 17.61 GB | 67.02 tok/s decodificación · 273.5 tok/s prefill | cargador nativo `oQ3e` (`groupSize = 32`) (#518, #522), 0 swap en 24 GB |
| `Zyphra/ZONOS3-Mini-hf` | 1.6B Llama + TTS DAC multicabezal FSQ de 32 libros de códigos (`44.1 kHz`) | 2.24 GB | RTF 0.228–0.263 (3.8–4.4× TR) | 43 idiomas, 27 voces, `embedding` multilingüe + CFG `1.5` (#525, #527) |
| `hexgrad/Kokoro-82M` (y `Qwen3-TTS`, `CosyVoice 3`, `Chatterbox`, `Pocket TTS`) | **Andamiaje (scaffold)** (semilla aleatoria fija, coincidencia parcial) | — | — | Sin verificar con pesos reales; Kokoro/CosyVoice 3/F5-TTS reales en [#821](https://github.com/goodmai/basalt/issues/821) (hoy con pesos reales: `Zyphra/ZONOS3-Mini-hf`) |
| `Tongyi-MAI/Z-Image-Turbo` (y `FLUX` / `Iris-3B` / `SANA-1.5`) | **Andamiaje (scaffold)** (embeddings hash + carga parcial DiT) | — | — | Sin verificar con pesos reales; Z-Image-Turbo y FLUX DiT reales en [#824](https://github.com/goodmai/basalt/issues/824) |
| `Ricursive/Ripple-65B-4bit` | 65B MoE disperso con atención con compuertas (`128` expertos, top-8) | ~35 GB (residente en 64 GB+, o streaming desde SSD) | arquitectura verificada | NoPE / RoPE parcial (#520, #522) |
| `nvidia/Nemotron-3.5-Lightning-30B-A3B` | 30B-A3B Mamba-2 + MoE de enrutamiento latente (`lr_moe`) | ~17 GB (4-bit) | arquitectura verificada | GQA intercalado + Mamba-2 (#521, #522) |
| `meta-models/Muse-Glimmer-30B` (`mlx-community/Muse-Glimmer-30B-4bit`) | 30B híbrido SWA (`2048`) + atención completa NoPE + VLM ViT-G/14 | ~18.1 GB (4-bit) · ~19.8 GB (`oQ4e`) | arquitectura y fragmentos HF verificados | razonamiento Onyx `to=self` + llamadas a herramientas ATEM + importación de normas descentradas GGUF (#533) |

### Medidos para 0.8

M4 Pro, 24 GB, con adaptador de 68 W, compilación release, decodificación greedy, noviembre de 2026.

| Modelo | Parámetros | Memoria activa | Decodificación, tok/s | Notas |
|---|---|---|---|---|
| `mlx-community/Qwen3-4B-4bit` | 4B | ~2.2 GB | 78–89 | denso; se aplican prompt lookup y todos los modos KV |
| `Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed` | 27B ternario | 7.4 GB | 20.9–21.5 estándar · 27.1 con `--mtp` en código · 31–38 con `--speculative-lookup` en código | híbrido (Gated DeltaNet); replicado en `goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed` |
| `lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly` | 27B | ~11.8 GB | 15–19 | híbrido; verificado con golden; replicado en `goodmai/Qwen3.8-27B-3bit-MLX-TextOnly` |
| `goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native` | 27B i-quant | ~12.4 GB | 5.2 | importación nativa GSQ-RCO `IQ3_S` (#433), WikiText-2 PPL 4.169, 300/300 System One |
| `goodmai/Qwen3.6-35B-A3B-8bit` | 35B MoE (37.7 GB) | ~13.9 GB | 8.77 | `--experimental-expert-streaming` (#478), 0 swap en 24 GB mediante AIO por lotes + `LIO_NOWAIT` |
| `lukaskremla/Qwen3.8-27B-2bit-MLX-TextOnly` | 27B | no medido | 18–22 | entra en bucle en algunos prompts (3 de 8); `RepetitionGuard` los detiene |

| Modelo de embedding / rerank | Tarea | Medido |
|---|---|---|
| `mlx-community/bge-small-en-v1.5-bf16` | embeddings (384-d) | 229–299 textos/s, lote de 32 × ~240 tokens |
| `mlx-community/Qwen3-Embedding-0.6B-8bit` | embeddings (1024-d) | 20 textos/s, mismo lote |
| `mlx-community/Qwen3-Reranker-0.6B-4bit` | rerank | pares conocidos ordenados correctamente |
| `jinaai/jina-reranker-v3-mlx` | rerank | pares conocidos ordenados correctamente |

### Informes anteriores (no vueltos a medir para 0.8)

| Modelo | Parámetros | RAM | Estado en Mac de 24 GB |
|---|---|---|---|
| `mlx-community/gemma-4-e2b-it-4bit` | 2B | 2.7 GB | ✅ ~110 TPS |
| `mlx-community/gemma-4-e4b-it-4bit` | 4B | 4.3 GB | ✅ ~85 TPS |
| `mlx-community/Qwen3.5-4B-4bit` | 4B | 2.3 GB | ✅ ~92 TPS |
| `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` | 7B | 4.1 GB | ✅ ~60 TPS |
| `mlx-community/Qwen3.5-9B-OptiQ-4bit` | 9B | 5.8 GB | ✅ ~37 TPS |
| `AutisticAF/Huihui-Qwen3.8-27B-abliterated-mlx-4Bit` | 27B | 15.2 GB | ✅ ~12 TPS (Abliterado) |
| `Ex0bit/MYTHOS-26B-A4B-PRISM-PRO-DQ-MLX` | 26B MoE | 14.5 GB | ✅ ~14 TPS (Cuantización Dinámica) |
| `Ex0bit/Qwen3.6-35B-A3B-PRISM-MLX-NVFP4` | 35B MoE | 20.5 GB | ✅ ~8 TPS (NVFP4) |
| `Ex0bit/Elbaz-Olmo-3-7B-Instruct-abliterated` | 7B | 4.5 GB | ✅ ~55 TPS |
| `ornith-ai/Ornith-1.5-9B-MLX-4bit` | 9B | 4.7 GB | ✅ ~48 TPS (razonamiento — ver nota) |
| `ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit` | 35B MoE | 21 GB | ✅ sin probar por encima de 24 GB |
| `LiquidAI/LFM2.5-8B-A1B-MLX-4bit` | 8B MoE | 4.5 GB | ✅ ~76 TPS (razona siempre) |
| `LiquidAI/LFM2.5-24B-A2B-MLX-4bit` | 24B MoE | 12.6 GB | ✅ ~40 TPS (razona siempre) |
| `huihui-ai/Huihui-Qwen3.8-27B-abliterated` (Base BF16) | 27B | ~54 GB | ❌ Necesita 64 GB+ (Usa la versión MLX 4-bit en 24 GB) |
| `mlx-community/gemma-4-26b-a4b-it-4bit` | 26B MoE | 14.5 GB | ❌ Salida ininteligible |
| `mlx-community/Qwen3.6-27B-4bit` | 27B | 14.5 GB | ❌ Salida ininteligible |
| `mlx-community/gemma-4-31b-it-4bit` | 31B | 17 GB | ❌ OOM (Necesita 32 GB+) |

> **Nota sobre Macs de 24 GB de RAM:**
> - Los modelos de 27B/35B sin cuantizar (~54 GB de pesos) superan la memoria física. Usa pesos cuantizados MLX 4-bit / Dynamic Quant (DQ) (por ejemplo, `AutisticAF/Huihui-Qwen3.8-27B-abliterated-mlx-4Bit`, `Ex0bit/MYTHOS-26B-A4B-PRISM-PRO-DQ-MLX`) que caben cómodamente en ~15 GB de RAM.
> - Los modelos > 10 GB limitan el tamaño de la caché KV en contextos multiturno intensos. La caché KV ocupa `2 · layers · kv_heads · head_dim · 2 B` por token (fp16), leído del `config.json` del modelo; los modelos híbridos cuentan solo sus capas de atención completa más un estado recurrente fijo, las capas de ventana deslizante se detienen en la ventana, `--kv-bits 4|8` almacena `bits + 0.5` bits por elemento (`--kv-bits` no se aplica a capas de ventana deslizante). Qwen3-4B: 144 KiB por token, 4.5 GiB a 32k tokens; Ornith-1.5-9B (8 de 32 capas con atención completa): 32 KiB por token, 1.05 GiB a 32k. `serve --dry-run`, `models check`, `fit` (su cuadrícula de cuantización y estimación de velocidad de decodificación — la columna RAM y el nivel de ajuste siguen contando solo los pesos) y el presupuesto de tokens derivado de la memoria usan esta cifra (cap = min(requested max_tokens, --max-tokens, KV room − prompt tokens), donde el espacio KV es el conjunto de trabajo recomendado de Metal menos los pesos cargados y el presupuesto de caché de prompts, y el prompt se cuenta con el tokenizador del modelo; un prompt que no cabe en absoluto se rechaza con 413 antes de generar); sin un config descargado, recurren a una estimación por número de parámetros que se aproxima para modelos densos de 7B–32B, pero difiere varias veces para modelos pequeños, híbridos y MoE. Son estimaciones, no mediciones: no se cuenta el estado recurrente de las capas Mamba (Jamba, NemotronH), solo sus capas de atención; los modelos MLA (DeepSeek V2/V3) se cuentan como las K y V por cabezal descomprimidas que MLX guarda en caché, no como el latente comprimido.

## Descarga de modelos (mlx-community, huihui-ai, Ex0bit)

Basalt puede explorar, inspeccionar y descargar modelos de cualquier creador u organización en Hugging Face:

```bash
# List models by author
basalt models list --author Ex0bit
basalt models list --author huihui-ai
basalt models list --author mlx-community

# Search with filters
basalt models list --author Ex0bit --search PRISM
basalt models list --search Huihui-Qwen3.8

# Download specific models
basalt models download AutisticAF/Huihui-Qwen3.8-27B-abliterated-mlx-4Bit
basalt models download Ex0bit/MYTHOS-26B-A4B-PRISM-PRO-DQ-MLX
basalt models download Ex0bit/Qwen3.6-35B-A3B-PRISM-MLX-NVFP4

# Interactive picker with custom author
basalt models download --author Ex0bit
```
