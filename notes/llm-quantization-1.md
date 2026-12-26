---
title: "LLM Quantization (1): Weights and Activations"
date: 2026-12-26
category: LLM Quantization
summary: The basics of post-training quantization, from min-max quantization to GPTQ, AWQ, SmoothQuant, QuaRot and SpinQuant.
---

## 1. What is quantization?

Quantization stores numbers with fewer bits. Going from 16 bits to 4 bits makes a model about four times smaller. The cost is error, since 4 bits can represent only $2^4=16$ values. This note covers **post-training quantization (PTQ)**, which quantizes a model after training.

The most basic method is **min-max quantization**. To quantize a vector $x$ to $b$ bits, we first scale it to $[0,1]$ using its minimum and maximum.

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

GPTQ reduces the output error on the inputs $X$ from calibration data.

$$\min_{\hat W}\;\|WX-\hat WX\|_F^2$$

It quantizes the weights one column at a time. After each column, it adjusts the columns that are not yet quantized to compensate for the error.

### AWQ

AWQ treats weights that are multiplied by large activations as more important, because a large activation amplifies even a small weight error. It scales up these weights before quantization to reduce the effect of the error.

## 4. Activation quantization

Activations are harder to quantize than weights because some channels and tokens contain outliers. The methods below keep the output the same but change $x$ into something easier to quantize.

### SmoothQuant

SmoothQuant rescales each channel with a diagonal matrix $S$.

$$Wx=(WS)(S^{-1}x)$$

Large activations become smaller, and the weights become larger by the same factor. It is mainly used for 8-bit quantization.

### QuaRot

QuaRot rotates the activations with an orthogonal matrix $H$. The output stays the same because $H^\top H=I$.

$$Wx=(WH^\top)(Hx)$$

When $H$ is a Hadamard matrix, a large value in one entry is spread over many entries. Here is an example in four dimensions.

$$
\underbrace{\frac12\begin{pmatrix}1&1&1&1\\1&-1&1&-1\\1&1&-1&-1\\1&-1&-1&1\end{pmatrix}}_{H}
\underbrace{\begin{pmatrix}8\\1\\0\\-1\end{pmatrix}}_{x}
=\begin{pmatrix}4\\4\\5\\3\end{pmatrix}
$$

The range drops from 9 to 2, so the same number of bits gives a finer spacing. This makes 4-bit activations practical.

### SpinQuant

SpinQuant learns the rotation matrices instead of using fixed ones.

## 5. Summary

| | Weights | Activations |
|---|---|---|
| When quantized | Once, before deployment | At every inference |
| Main difficulty | Keeping the output error small | Outliers |
| Common methods | GPTQ, AWQ | SmoothQuant, QuaRot, SpinQuant |
