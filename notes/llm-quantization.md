---
title: LLM 양자화 정리 - 가중치, 활성화, KV cache
date: 2026-12-26
category: LLM Quantization
summary: 무엇을 양자화하는지, 대표적인 방법은 무엇인지, KV cache는 왜 중요한지
---

## 1. 양자화란

양자화는 숫자를 더 적은 비트로 저장하는 것이다. LLM은 보통 숫자 하나를 16비트로 저장하는데, 이를 4비트로 바꾸면 크기가 약 1/4이 된다. 4비트로는 $2^4=16$개의 값만 나타낼 수 있으므로, 원래 값을 가장 가까운 값으로 바꾸고 그만큼 오차가 생긴다.

이 글은 학습이 끝난 모델을 양자화하는 post-training quantization(PTQ)을 다룬다.

### 가장 기본적인 방법: min-max 양자화

벡터 $x=(x_1,\dots,x_d)$를 $b$비트로 양자화한다고 하자. 먼저 최솟값과 최댓값으로 $[0,1]$에 맞춘다.

$$
s=\max_j x_j-\min_j x_j,\qquad z=\min_j x_j,\qquad u_j=\frac{x_j-z}{s}
$$

그다음 $[0,1]$에 같은 간격으로 놓인 $L=2^b$개의 값 중 가장 가까운 값 $\hat u_j$로 바꾼다. 원래 값은 $\hat x_j=s\,\hat u_j+z$로 복원한다. 저장하는 것은 몇 번째 값인지를 나타내는 $b$비트 번호와 $s$, $z$뿐이다.

2비트($L=4$)로 해 보면 다음과 같다.

| | 원래 값 | 복원한 값 |
|---|---|---|
| 보통의 경우 | (-1, 0.2, 0.8, 2) | (-1, 0, 1, 2) |
| 큰 값이 하나 있는 경우 | (-1, 0.2, 0.8, 29) | (-1, -1, -1, 29) |

큰 값이 하나만 있어도 간격이 넓어져서 나머지 값이 모두 뭉개진다. 이런 값을 **outlier**라고 하고, LLM 양자화의 많은 방법이 이 문제를 다룬다.

## 2. 무엇을 양자화하는가

LLM 계산의 대부분은 선형층 $y=Wx$이다. 그래서 양자화 대상은 크게 두 가지다.

- **가중치** $W$: 학습이 끝나면 고정된다.
- **활성화** $x$: 층에 들어오는 값이며, 입력마다 달라진다.

| | 가중치 | 활성화 |
|---|---|---|
| 언제 양자화하나 | 배포 전에 한 번 | 추론할 때마다 |
| 오래 걸려도 되나 | 된다 | 안 된다 |
| 주된 어려움 | 출력 오차를 작게 유지하기 | outlier |
| 주된 이득 | 모델 크기 감소 | 가중치와 함께 줄이면 정수 연산으로 빠르게 계산 |

W4A4라고 쓰면 가중치 4비트, 활성화 4비트라는 뜻이다. 여기에 KV cache까지 4비트로 저장하면 W4A4KV4라고 쓴다.

## 3. 가중치 양자화

가장 단순한 방법은 각 가중치를 가장 가까운 값으로 반올림하는 **RTN**(round-to-nearest)이다. 하지만 중요한 것은 $W$ 자체의 오차가 아니라 출력 $Wx$의 오차다.

**GPTQ**는 calibration 데이터의 입력 $X$를 이용해 출력 오차를 줄인다.

$$
\min_{\hat W}\;\|WX-\hat WX\|_F^2
$$

가중치를 한 열씩 양자화하면서, 이때 생긴 오차를 아직 양자화하지 않은 가중치를 조정해 보정한다.

**AWQ**는 활성화가 큰 채널에 곱해지는 가중치가 더 중요하다고 본다. 이런 채널의 가중치를 미리 키워서 양자화 오차의 영향을 줄인다.

## 4. 활성화 양자화

활성화에는 일부 채널이나 토큰에서 다른 값보다 훨씬 큰 outlier가 나타난다. 그래서 4비트 활성화는 4비트 가중치보다 어렵다.

**SmoothQuant**는 채널별로 활성화를 나누고, 그만큼 가중치에 곱한다. 출력은 그대로 두면서 활성화의 큰 값을 가중치 쪽으로 옮기는 셈이다. 주로 8비트를 대상으로 한다.

**QuaRot**은 활성화를 회전한다. 직교행렬 $H$에 대해 $H^\top H=I$이므로 다음이 성립한다.

$$
Wx=(WH^\top)(Hx)
$$

출력은 같지만 양자화 대상이 $x$에서 $Hx$로 바뀐다. $H$로 Hadamard 행렬을 쓰면 $Hx$의 각 값에 $x$의 모든 값이 같은 크기의 비중으로 섞인다. 한 곳에 몰린 큰 값이 여러 곳으로 퍼지므로 4비트로도 양자화하기 쉬워진다.

**SpinQuant**는 정해진 회전 대신 회전행렬을 학습한다.

회전은 양자화기에 들어가는 값을 바꾸는 방법이다. 반대로 양자화기의 값 자체를 데이터에 맞게 정할 수도 있다. 내가 쓴 [SW-LM](publications.html)이 이 방향의 연구다.

## 5. KV cache는 왜 중요한가

### KV cache란

LLM은 토큰을 하나씩 생성한다. 새 토큰을 만들 때 attention은 앞에 나온 모든 토큰의 key와 value를 사용한다. 매번 다시 계산하면 낭비이므로 한 번 계산한 key와 value를 저장해 두는데, 이것이 KV cache다.

추론은 두 단계로 나뉜다.

1. **Prefill**: 입력한 질문 전체를 한꺼번에 읽고 KV cache를 만든다.
2. **Decoding**: 답을 한 토큰씩 생성한다. 토큰마다 저장된 KV cache를 읽고, 새 key와 value를 추가한다.

### 이유 1: 문맥이 길수록 커진다

가중치의 크기는 고정이지만 KV cache는 토큰 수에 비례해 커진다.

$$
2\times(\text{층 수})\times(\text{KV head 수})\times(\text{head 차원})\times(\text{토큰 수})
$$

이것이 저장하는 값의 개수이고, 여기에 값당 바이트 수를 곱하면 크기가 된다. 앞의 2는 key와 value 두 가지라는 뜻이다. Qwen3-8B는 36층, KV head 8개, head 차원 128이므로 토큰 하나당 $2\times36\times8\times128=73{,}728$개의 값을 저장한다.

| 토큰 수 | 16비트 | 4비트 |
|---|---|---|
| 4,096 | 0.6 GB | 0.15 GB |
| 32,768 | 4.8 GB | 1.2 GB |

(요청 1개 기준이며, 4비트에서 $s$, $z$를 저장하는 공간은 뺐다.)

Qwen3-8B의 가중치를 4비트로 줄이면 약 4.1 GB다. 즉 가중치만 양자화하면 32K 문맥에서는 **KV cache가 모델보다 더 커진다**. 여러 요청을 동시에 처리하면 요청마다 KV cache가 따로 필요해서 차이는 더 벌어진다.

### 이유 2: decoding 속도에 영향을 준다

Prefill과 decoding은 병목이 다르다.

- **Prefill**에서는 가중치를 한 번 읽어 수많은 토큰을 함께 계산한다. 읽는 양에 비해 계산이 많으므로 보통 **계산 속도**가 병목이다.
- **Decoding**에서는 토큰 하나를 만들 때마다 가중치와 KV cache를 읽는다. 계산은 적고 읽는 양이 많으므로 보통 **메모리를 읽는 속도**가 병목이다.

Prefill에서도 KV cache는 저장된다. 다만 한 번 만들 뿐이고, decoding에서는 토큰마다 전체를 다시 읽는다는 점이 다르다. 그래서 KV cache를 줄이면 메모리뿐 아니라 긴 문맥에서의 decoding 시간도 줄일 수 있다.

### KV cache 양자화

Key와 value는 각각 선형층의 출력이므로 넓게 보면 활성화다. 다만 계산에 쓰고 버리는 것이 아니라 **계속 저장해 두고 다시 읽는다**는 점이 달라서 따로 다룬다.

- **KIVI**: key는 채널별로, value는 토큰별로 2비트 양자화한다. Key는 특정 채널에 큰 값이 몰려 있기 때문이다.
- **KVQuant**: key를 채널별로 양자화하는 것에 더해, RoPE를 적용하기 전의 key를 양자화하고 outlier를 따로 저장한다.
- **QuaRot**: 회전을 이용해 가중치, 활성화, KV cache를 모두 4비트로 양자화한다.

양자화 말고도 KV head 수를 줄이는 GQA나 덜 중요한 토큰을 버리는 방법이 있다.

## 6. 요약

| 대상 | 줄이면 좋은 점 | 대표적인 방법 |
|---|---|---|
| 가중치 | 모델 크기, decoding 속도 | GPTQ, AWQ |
| 활성화 | 계산 속도(특히 prefill) | SmoothQuant, QuaRot, SpinQuant |
| KV cache | 긴 문맥의 메모리, decoding 속도 | KIVI, KVQuant, QuaRot |

실제로 빨라지는지는 하드웨어가 해당 비트의 연산을 지원하는지에 달려 있다.

## 참고문헌

- Frantar et al. [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)
- Lin et al. [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)
- Xiao et al. [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438)
- Ashkboos et al. [QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](https://arxiv.org/abs/2404.00456)
- Liu et al. [SpinQuant: LLM Quantization with Learned Rotations](https://arxiv.org/abs/2405.16406)
- Liu et al. [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750)
- Hooper et al. [KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization](https://arxiv.org/abs/2401.18079)
- Ainslie et al. [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
