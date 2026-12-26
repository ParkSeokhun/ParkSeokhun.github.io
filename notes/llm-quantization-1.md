---
title: "LLM Quantization (1): Weights and Activations"
date: 2026-12-26
category: LLM Quantization
summary: The basics of post-training quantization, from min-max quantization to GPTQ, AWQ, SmoothQuant, QuaRot and SpinQuant.
---

## 1. What is quantization?

Quantization stores numbers with fewer bits. Going from 16 bits to 4 bits makes a model about four times smaller. The cost is error, since 4 bits can represent only $2^4=16$ values. This note covers **post-training quantization (PTQ)**, which quantizes a model after training.

The most basic method is **min-max quantization** ([Jacob et al., 2018](#ref-jacob)). To quantize a vector $x$ to $b$ bits, we first scale it to $[0,1]$ using its minimum and maximum.

$$u_j=\frac{x_j-z}{s},\qquad z=\min_j x_j,\quad s=\max_j x_j-\min_j x_j$$

We then replace each $u_j$ with $\hat u_j$, the closest of $2^b$ evenly spaced values in $[0,1]$. When needed, we recover the original value by $\hat x_j=s\,\hat u_j+z$.

This method is sensitive to large values. Here is an example with 2 bits.

| Original | Recovered |
|---|---|
| (-1, 0.2, 0.8, 2) | (-1, 0, 1, 2) |
| (-1, 0.2, 0.8, **29**) | (-1, -1, -1, 29) |

The single value 29 makes the spacing so wide that all the other values become -1. Such an unusually large value is called an **outlier**.

## 2. What do we quantize?

Most of the computation in an LLM is in linear layers, $y=Wx$. There are two things to quantize.

- **Weights $W$**: They are fixed after training. We quantize them only once, before deployment, so the method can be slow.
- **Activations $x$**: They are the inputs to the layer. They change with every input and must be quantized during inference, so the method must be fast.

Quantizing the weights alone already makes the model smaller. To also run the multiplications in fast low-bit integer arithmetic, we need to quantize the activations as well.

**W4A4** means 4-bit weights and 4-bit activations.

## 3. Weight quantization

The simplest method is **RTN (round-to-nearest)**, which rounds each weight to the closest value. However, what matters is the error of the output $Wx$, not the error of $W$ itself. The two methods below use this fact.

### GPTQ

GPTQ ([Frantar et al., 2023](#ref-gptq)) reduces the output error on the inputs $X$ from calibration data.

$$\min_{\hat W}\;\|WX-\hat WX\|_F^2$$

It quantizes the weights one column at a time. After each column, it adjusts the columns that are not yet quantized to compensate for the error.

### AWQ

AWQ ([Lin et al., 2024](#ref-awq)) treats weights that are multiplied by large activations as more important, because a large activation amplifies even a small weight error. It scales up these weights before quantization to reduce the effect of the error.

## 4. Activation quantization

Activations are harder to quantize than weights because some channels and tokens contain outliers. The methods below keep the output the same but change $x$ into something easier to quantize.

### SmoothQuant

SmoothQuant ([Xiao et al., 2023](#ref-smoothquant)) rescales each channel with a diagonal matrix $S$.

$$Wx=(WS)(S^{-1}x)$$

Large activations become smaller, and the weights become larger by the same factor. It is mainly used for 8-bit quantization.

### QuaRot

QuaRot ([Ashkboos et al., 2024](#ref-quarot)) rotates the activations with an orthogonal matrix $H$. The output stays the same because $H^\top H=I$.

$$Wx=(WH^\top)(Hx)$$

When $H$ is a Hadamard matrix, a large value in one entry is spread over many entries. Here is an example in four dimensions.

$$
\underbrace{\frac12\begin{pmatrix}1&1&1&1\\1&-1&1&-1\\1&1&-1&-1\\1&-1&-1&1\end{pmatrix}}_{H}
\underbrace{\begin{pmatrix}8\\1\\0\\-1\end{pmatrix}}_{x}
=\begin{pmatrix}4\\4\\5\\3\end{pmatrix}
$$

The range drops from 9 to 2, so the same number of bits gives a finer spacing. This makes 4-bit activations practical.

### SpinQuant

SpinQuant ([Liu et al., 2025](#ref-spinquant)) learns the rotation matrices instead of using fixed ones.

## 5. Summary

| | Weights | Activations |
|---|---|---|
| When quantized | Once, before deployment | At every inference |
| Main difficulty | Keeping the output error small | Outliers |
| Common methods | GPTQ, AWQ | SmoothQuant, QuaRot, SpinQuant |

## References

- <span id="ref-quarot"></span>Ashkboos, S., Mohtashami, A., Croci, M. L., Li, B., Cameron, P., Jaggi, M., Alistarh, D., Hoefler, T., & Hensman, J. (2024). QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs. *NeurIPS 2024*. [arXiv:2404.00456](https://arxiv.org/abs/2404.00456)
- <span id="ref-gptq"></span>Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. *ICLR 2023*. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
- <span id="ref-jacob"></span>Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., & Kalenichenko, D. (2018). Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. *CVPR 2018*. [arXiv:1712.05877](https://arxiv.org/abs/1712.05877)
- <span id="ref-awq"></span>Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. (2024). AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. *MLSys 2024*. [arXiv:2306.00978](https://arxiv.org/abs/2306.00978)
- <span id="ref-spinquant"></span>Liu, Z., Zhao, C., Fedorov, I., Soran, B., Choudhary, D., Krishnamoorthi, R., Chandra, V., Tian, Y., & Blankevoort, T. (2025). SpinQuant: LLM Quantization with Learned Rotations. *ICLR 2025*. [arXiv:2405.16406](https://arxiv.org/abs/2405.16406)
- <span id="ref-smoothquant"></span>Xiao, G., Lin, J., Seznec, M., Wu, H., Demouth, J., & Han, S. (2023). SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models. *ICML 2023*. [arXiv:2211.10438](https://arxiv.org/abs/2211.10438)
