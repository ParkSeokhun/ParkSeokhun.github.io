---
title: "LLM Quantization (2): KV Cache"
date: 2026-12-26
category: LLM Quantization
summary: Why the KV cache matters for memory and decoding speed, and how KIVI, KVQuant and QuaRot quantize it.
---

## 1. What is the KV cache?

An LLM generates its answer one token at a time. To generate a new token, attention uses the keys and values of all previous tokens. These do not change once computed, so we store them instead of computing them again. This storage is the **KV cache**.

Inference has two stages.

- **Prefill**: The model reads the whole prompt at once and builds the KV cache.
- **Decoding**: The model generates the answer one token at a time. At each step, it reads the whole KV cache and adds the key and value of the new token.

## 2. Why does it matter?

### It grows with the context

The size of the weights is fixed, but the KV cache grows in proportion to the number of tokens. The number of stored values is as follows, where the 2 stands for keys and values.

$$2\times(\text{layers})\times(\text{KV heads})\times(\text{head dimension})\times(\text{tokens})$$

Qwen3-8B ([Yang et al., 2025](#ref-qwen3)) has 36 layers, 8 KV heads, and a head dimension of 128. The KV cache for one request has the following size.

| Tokens | 16-bit | 4-bit |
|---|---|---|
| 4,096 | 0.6 GB | 0.15 GB |
| 32,768 | 4.8 GB | 1.2 GB |

The weights of this model take about 4.1 GB in 4 bits. If we quantize only the weights, the KV cache becomes larger than the model at a 32K context. Each request also needs its own KV cache.

### It slows down decoding

Each decoding step reads all the weights and the whole KV cache from memory. For example, generating 500 tokens means reading the KV cache about 500 times. Each step does little computation but reads a lot of data, so the bottleneck is usually **memory bandwidth**. The time per token is roughly

$$\text{time per token}\approx\frac{\text{size of weights}+\text{size of KV cache}}{\text{memory bandwidth}}.$$

Suppose a device reads 100 GB per second. Reading a 4.8 GB KV cache takes about 48 ms per token. With 4 bits, it takes about 12 ms.

Prefill also stores the KV cache, but it processes all prompt tokens together and does not reread the cache for each token. Its bottleneck is usually computation.

## 3. How do we quantize it?

Keys and values are outputs of linear layers, so they are activations in a broad sense. We can use the min-max quantization from [part (1)](note.html?p=llm-quantization-1) and quantize the key and value of each new token before storing them.

The difficulty is again outliers. In keys, a few channels often have much larger values than the others. Here is a simplified example.

| | Channel 1 | Channel 2 | Channel 3 | Range per token |
|---|---|---|---|---|
| Token 1 | 0.1 | **50** | -0.3 | 50.3 |
| Token 2 | 0.4 | **52** | 0.2 | 51.8 |
| Token 3 | -0.2 | **49** | 0.5 | 49.2 |
| Range per channel | 0.6 | 3 | 0.8 | |

If we quantize each token (row), channel 2 makes the range about 50, and the differences among the small values are lost. If we quantize each channel (column), the ranges are only 0.6, 3, and 0.8. With the same number of bits, the error depends heavily on which values we group together.

## 4. Common methods

### KIVI

KIVI ([Liu et al., 2024](#ref-kivi)) quantizes keys per channel and values per token, both to 2 bits. Values do not have clear outlier channels as keys do.

Per-channel quantization needs several tokens at once. KIVI therefore keeps the most recent tokens unquantized and quantizes them together once enough tokens have arrived.

### KVQuant

KVQuant ([Hooper et al., 2024](#ref-kvquant)) also quantizes keys per channel, but before RoPE ([Su et al., 2024](#ref-rope)) is applied. RoPE encodes positions by rotating pairs of channels. The angle differs for each token, which breaks the consistent pattern within each channel. KVQuant stores the remaining outliers separately.

### QuaRot

QuaRot ([Ashkboos et al., 2024](#ref-quarot)) applies the rotation from [part (1)](note.html?p=llm-quantization-1) to keys and values as well, which spreads large values over many channels. It quantizes the weights, activations, and KV cache all to 4 bits, written as **W4A4KV4**.

## 5. Other ways to reduce the KV cache

- **GQA** ([Ainslie et al., 2023](#ref-gqa)) lets several query heads share the same keys and values, which reduces the number of KV heads. This changes the model architecture.
- **Token eviction** (e.g., H2O; [Zhang et al., 2023](#ref-h2o)) discards the keys and values of less important tokens.

Quantization can be combined with both. Qwen3-8B, used in the example above, already uses GQA.

## 6. Summary

| | Activations | KV cache |
|---|---|---|
| How it is used | Used once and discarded | Stored and read at every step |
| Why reduce it | Faster computation | Less memory, faster decoding |
| Main difficulty | Outliers in channels and tokens | Outlier channels in keys |
| Common methods | SmoothQuant, QuaRot, SpinQuant | KIVI, KVQuant, QuaRot |

## References

- <span id="ref-gqa"></span>Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. *EMNLP 2023*. [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
- <span id="ref-quarot"></span>Ashkboos, S., Mohtashami, A., Croci, M. L., Li, B., Cameron, P., Jaggi, M., Alistarh, D., Hoefler, T., & Hensman, J. (2024). QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs. *NeurIPS 2024*. [arXiv:2404.00456](https://arxiv.org/abs/2404.00456)
- <span id="ref-kvquant"></span>Hooper, C., Kim, S., Mohammadzadeh, H., Mahoney, M. W., Shao, Y. S., Keutzer, K., & Gholami, A. (2024). KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization. *NeurIPS 2024*. [arXiv:2401.18079](https://arxiv.org/abs/2401.18079)
- <span id="ref-kivi"></span>Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., & Hu, X. (2024). KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. *ICML 2024*. [arXiv:2402.02750](https://arxiv.org/abs/2402.02750)
- <span id="ref-rope"></span>Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). RoFormer: Enhanced Transformer with Rotary Position Embedding. *Neurocomputing, 568*. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- <span id="ref-qwen3"></span>Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., Zheng, B., et al. (2025). Qwen3 Technical Report. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
- <span id="ref-h2o"></span>Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian, Y., Ré, C., Barrett, C., Wang, Z., & Chen, B. (2023). H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. *NeurIPS 2023*. [arXiv:2306.14048](https://arxiv.org/abs/2306.14048)
