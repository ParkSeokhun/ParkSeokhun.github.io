---
title: 글 제목
date: 2026-12-26
category: Bayesian ML
summary: 목록에 보일 한 줄 설명
---

이 파일은 글 작성용 견본입니다. 목록에는 나오지 않습니다.

## 소제목

문장 안 수식은 $p(\theta \mid x) \propto p(x|\theta)\,p(\theta)$ 처럼 쓰고, 큰 수식은 따로 씁니다.

$$
\begin{aligned}
\log p(x) &= \mathbb{E}_{q}\left[\log \frac{p(x, z)}{q(z)}\right] + \mathrm{KL}\{q(z) \,\|\, p(z \mid x)\} \\
&\ge \mathbb{E}_{q}\left[\log \frac{p(x, z)}{q(z)}\right]
\end{aligned}
$$

- **굵은 글씨**, *기울임*, [링크](https://arxiv.org)
- 집합 $\{1, \dots, K\}$, 첨자 $x_{i}$ 와 $\mathcal{B}_{j,t}$

> 인용문

```python
import numpy as np
x = np.random.randn(100)
```

| 방법 | 정확도 |
|---|---|
| A | 0.91 |
| B | 0.93 |

그림은 `images/notes/` 폴더에 넣고 이렇게 씁니다.

`![설명](images/notes/파일이름.png)`

인용은 본문에 [Park et al., 2025](#ref-tpnn)처럼 쓰고, 글 끝에 참고문헌을 답니다.

## References

- <span id="ref-tpnn"></span>Park, S., Kong, I., Choi, Y., Park, C., & Kim, Y. (2025). Tensor Product Neural Networks for Functional ANOVA Model. *ICML 2025*. [arXiv:2502.15215](https://arxiv.org/abs/2502.15215)
