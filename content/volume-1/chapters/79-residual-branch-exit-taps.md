# 79장. 층마다 두 곳, 읽고 고치는 문

운영자가 공개 가중치 모델을 서버에 올렸다. 노트북에서는 층마다 hook을 걸어 어떤 개념이 켜지는지 보고, 방향 벡터를 더해 말투를 바꿔 본 모델이다. 그런데 같은 파일을 추론 서버에 올리자 할 수 있는 일이 `POST /v1/chat/completions` 하나로 줄었다. 가중치는 여전히 디스크에 열려 있지만, token이 들어가서 logits가 나오기까지의 중간은 보이지 않는다.

이 장은 그 중간에 문을 내는 자리를 정한다. 결론부터 적으면 층마다 두 곳이면 된다. attention이 끝난 값이 residual에 더해지기 직전, 그리고 MLP나 MoE가 끝난 값이 residual에 더해지기 직전이다. 이 두 자리에서 할 수 있는 연산은 읽기, 지우기, 더하기, 자르기의 네 가지이고, 모두 짧은 선형대수로 유도할 수 있다. 무엇이 보존되고 무엇이 보존되지 않는지도 같은 식에서 나온다.

10장은 layer 하나를 일곱 값의 transaction으로 추적했다. 이 장은 그 가운데 $a$와 $m$, 곧 residual에 더해지기 직전의 두 update만 다룬다. 여기서 정한 기호와 식은 80~84장과 2권 XI부가 그대로 쓴다.

근거는 세 가지다.

- 서빙 논문: [Jung, How Inference Changes LLMs from Black Box to White Box v1](https://arxiv.org/abs/2612.33896v1)
- 기하 논문: [Jung, Shared Maps, Thin Veneers, and Pinpoint Switches v1](https://arxiv.org/abs/2612.33897v1)
- 두 논문의 연산을 vLLM과 SGLang에 붙인 공개 도구 livectl의 고정 commit `e695b735c178cfb699b22fac8f5daeb0923b6641`

두 논문은 동료 심사를 거치지 않은 사전 공개본이고, 저자는 이 책의 저자와 같은 사람이다. 측정값은 모두 논문이 보고한 것이며 이 책에서 다시 재지 않았다. 손계산과 79.14절의 장난감 실습만 이 책의 계산이다. 엔진 코드는 논문이 잰 버전인 vLLM v0.35.0(`4cc0dd4cb95e7cbe783e2532778520cfda95b914`)과 SGLang v1.0.1(`48602b700b00aab999a28a1925c8012bec4c604a`)에서 읽는다. 앞 장들이 고정한 버전과 다르므로 줄 번호를 섞지 않는다.

## 79.1 열린 가중치가 서버에서 닫히는 네 가지 까닭

서빙 논문은 연구용 도구와 추론 서버 사이의 벽을 넷으로 나눈다(§1.2). 네 벽은 서로 다른 자원에서 생기므로 한 가지 해법으로 한꺼번에 사라지지 않는다.

| 벽 | 무엇이 막는가 | 논문이 보고한 크기 | 이 책에서 다루는 곳 |
|---|---|---|---|
| 가중치 이중 적재 | 서버와 분석 프로그램이 같은 모델을 따로 올린다. 고칠 때마다 다시 적재한다 | 재적재 7~30초 | 83장 |
| 공유 KV 오염 | 고친 상태로 만든 K/V가 접두사 cache에 남아 다른 요청이 물려받는다 | 분리를 끈 서버는 재사용 시험 14단계 가운데 5단계가 기대와 어긋났다 | 35장 |
| 굳은 graph 재생 | 녹화된 CUDA graph를 재생하는 동안 파이썬 hook은 실행되지 않는다 | hook 84개 중 0개 실행. graph를 끄면 6.4~7.5배 느려진다 | 80장 |
| 층 반복의 KV | 같은 층을 두 번 지날 때 첫 회차의 K/V를 덮어쓰거나, 막으려고 풀 전체를 복제한다 | 은닉 상태 오차 29.4~51.0%, 시동 시험에만 25.5 GiB | 82장 |

둘째 줄은 논문 본문과 다르게 적었다. 본문은 9단계에서 누출됐다고 쓰지만, 부속 기록의 9는 통과한 단계의 수다. 자세한 대조는 [35.9절](35-prefix-sharing-hash-partial-block.md)에 있다.

네 벽 모두 "어디에서 값을 읽고 고칠 것인가"를 먼저 정해야 다룰 수 있다. 읽는 자리가 엔진마다 다르면 한 엔진에서 찾은 방향을 다른 엔진에 옮길 수 없다. 자리가 커널 안쪽이면 graph를 녹화할 때 융합을 깨뜨린다. 자리가 너무 많으면 관측 비용이 추론 비용을 넘는다.

## 79.2 커널 안이 아니라 합류 지점에 문을 낸다

도시 고속도로의 나들목을 떠올려 보자. 안쪽 램프의 모양은 나들목마다 다르다. 그러나 차가 본선으로 돌아오는 합류 지점은 어디에나 있고, 그곳에서 세면 안쪽 구조를 몰라도 이 나들목이 본선에 무엇을 보탰는지 알 수 있다. Transformer의 한 층도 그렇다. FlashAttention이든 MLA든 gated linear attention이든, dense MLP든 MoE든, 계산을 마치면 폭 $H$의 벡터 하나를 residual에 더한다.

비유가 깨지는 곳도 적어 둔다. 차는 합류한 뒤에도 한 대씩 구별되지만 residual에 더해진 벡터는 구별되지 않는다. 그래서 합류한 **뒤**가 아니라 합류하기 **직전**에 재야 한다.

```mermaid
flowchart TB
  H0["h(l)"] --> N1[norm] --> F1["attention 계열 커널"] --> E1{{"출구 1: y(l,attn)"}}
  H0 --> P1((+))
  E1 --> P1
  P1 --> H1["h(l+1/2)"]
  H1 --> N2[norm] --> F2["MLP 또는 MoE"] --> E2{{"출구 2: y(l,mlp)"}}
  H1 --> P2((+))
  E2 --> P2
  P2 --> H2["h(l+1)"]
```

식으로 쓰면 두 줄이다. $F$는 층 안의 계산이고 $\mathcal T$는 우리가 내는 문이다.

$$
h^{(l+1/2)} = h^{(l)} + \mathcal T_{l,\mathrm{attn}}\!\big(F^{(l)}_{\mathrm{attn}}(h^{(l)})\big),\qquad
h^{(l+1)} = h^{(l+1/2)} + \mathcal T_{l,\mathrm{mlp}}\!\big(F^{(l)}_{\mathrm{mlp}}(h^{(l+1/2)})\big)
$$

$\mathcal T$가 받은 값을 그대로 돌려주면 원래 모델이다. 이 성질 덕분에 "문을 냈다"와 "모델을 바꿨다"를 나누어 말할 수 있다.

### 누적된 흐름이 아니라 출구를 읽는 까닭

$h^{(l+1)}$에는 embedding부터 지금까지 모든 층이 쓴 값이 섞여 있다. $h^{(l+1)}=h^{(0)}+\sum_{k\le l}(y_{k,\mathrm{attn}}+y_{k,\mathrm{mlp}})$이므로, 앞쪽 층이 큰 값을 써 놓으면 뒤쪽 층이 방금 쓴 작은 신호는 큰 합 속에 묻힌다. 출구값 $y_{l,s}$는 이 층의 이 가지가 지금 보태는 것만 담는다.

기하 논문은 두 자리를 같은 문제로 비교했다(§3.3 표 3). 27개 개념을 가르는 선형 탐침의 평균 AUROC가 Gemma-4-12B-it에서는 누적 흐름 0.8399, 가지 출구 0.9857이었다. Kanana-2-O-1.3B에서는 0.9104와 0.9585였다. 나머지 다섯 모델에서는 둘 다 0.96 위이고 차이가 작았다. 다만 이 표의 값은 논문에 딸린 부속 자료의 값과 여러 칸에서 다르다. 부속 자료에서는 Inkling-2-Mini의 순서가 뒤집혀 누적 흐름 0.961, 가지 출구 0.938이다. 두 기록이 함께 받치는 말은 "누적 흐름이 신호를 가리는 모델이 있다"까지다. 출구가 언제나 낫다는 말은 아니다. 두 기록의 대조와 탐침을 만드는 법은 [2권 31장](/books/volume-2/chapters/31-reading-internal-state/)에서 다룬다.

## 79.3 좌표와 기호를 정한다

층 번호 $l$과 가지 $s\in\{\mathrm{attn},\mathrm{mlp}\}$의 쌍을 **site**라 부른다. 층이 $L$개면 site는 $2L$개다. site마다 채널이 $H$개이므로 이름 붙일 수 있는 좌표는 $2LH$개다. 좌표 하나는 `33.attn#514`처럼 적고 ParamId라 부른다. 33번 층 attention 출구의 514번 채널이라는 뜻이고, 층은 0부터 센다.

| 모델 | $L$ | $H$ | site | 좌표 수 |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | 40 | 2,048 | 80 | 163,840 |
| MedGemma-2-26B-A4B | 30 | 2,816 | 60 | 168,960 |
| Gemma-4-E4B-it | 42 | 2,560 | 84 | 215,040 |
| Muse-Glimmer-30B | 52 | 6,656 | 104 | 692,224 |

첫째, 둘째, 넷째 줄은 서빙 논문 §2.1의 값이고, 셋째 줄은 논문이 적은 층 수와 폭으로 이 책이 계산했다.

층을 되풀이하는 모델에서는 층 번호만으로 자리를 정할 수 없다. Inkling-2-Mini는 24개 층 가운데 6~17번 층을 세 번 지난다. 이때 좌표는 층이 아니라 **방문 번호**로 센다. 앞 6번, 가운데 12개 층을 3번, 뒤 6번이므로 $6+12\times3+6=48$번 방문이다. 같은 가중치라도 방문이 다르면 들어오는 상태가 다르고, 따라서 읽은 값도 다르다.

앞으로 쓸 기호는 다음과 같다.

| 기호 | 뜻 |
|---|---|
| $H$ | 은닉 폭. 10장의 $D$와 같다 |
| $y\in\mathbb R^{H}$ | 한 token row의 출구값. 행벡터로 쓴다 |
| $d$ | 단위 개념 방향, $\lVert d\rVert_2=1$ |
| $B_r=[b_1,\dots,b_r]$ | 지울 부분공간의 정규직교 기저. $B_r^\top B_r=I_r$ |
| $\alpha$ | 지우는 세기. 0이면 그대로, 1이면 전부 |
| $\gamma$ | 더하는 세기. 단위가 없다 |
| $\overline{\mathrm{rms}}$ | 보정용 문장에서 미리 잰 그 출구의 RMS |
| $\kappa,\ c$ | 자르기의 세기와 문턱 |
| $z$ | 눈금을 맞춘 탐침값 |

방향 파일을 적재할 때는 $L$과 $H$가 모델과 맞는지 먼저 본다. 맞지 않으면 거절한다. 다만 이 검사는 필요조건일 뿐이다. 같은 구조의 Base 모델과 지시 조정 모델은 $L$과 $H$가 같아서 통과하지만, 방향의 뜻까지 같다는 보장은 없다. 기하 논문은 같은 계보의 Base에서 지시 조정 모델로 옮긴 개념 벡터의 cosine이 0.34~0.88로 낮아진다고 보고한다(표 7). 그래서 방향 파일의 신원에는 형상만이 아니라 checkpoint revision, dtype, chat template를 함께 적는다.

## 79.4 읽기: 내적 하나와 눈금 둘

방향 $d$가 주어지면 읽기는 내적이다.

$$
p = \langle y, d\rangle = \sum_{c=0}^{H-1} y_c d_c
$$

$p$는 $y$를 $d$ 위에 내린 그림자의 길이다. 이 값을 그대로 문턱과 비교하면 곤란하다. site마다 활성값의 크기가 다르므로 어떤 층의 3.0은 크고 다른 층의 3.0은 작다. 그래서 두 기준점을 잡아 눈금을 새긴다. 반대쪽 문장들에서 나온 평균 그림자를 $p_0$, 목표 쪽 눈금을 $p_1$이라 하면

$$
z = \frac{\langle y,d\rangle - p_0}{p_1-p_0}
$$

이다. $y$가 반대쪽 문장처럼 보이면 $z=0$, 목표 쪽 눈금에 이르면 $z=1$이다. 여러 site를 함께 볼 때는 $z$를 평균한다. 눈금이 맞춰져 있으므로 평균에 뜻이 생긴다.

손으로 해 보자. $H=4$에서

$$
y=(2,1,3,-1),\quad b_1=(0.6,0.8,0,0),\quad b_2=(0,0,1,0),\quad t=(0,0,0,1)
$$

로 둔다. 세 방향은 길이가 1이고 서로 수직이다. $d=b_1$이면 $p=2\times0.6+1\times0.8=2.0$이다. 보정에서 $p_0=0.5$, $p_1=2.5$를 얻었다면 $z=(2.0-0.5)/(2.5-0.5)=0.75$다. 문턱이 0.6이면 신호가 켜진다.

읽기는 $y$를 바꾸지 않는다. 읽은 값을 어디에 쓰는지는 다음 문제다. 읽기만 하고 아무것도 고치지 않는 감시를 이 책에서는 **수동 감시**라 부른다.

livectl은 이 식을 그대로 구현한다. 방향 파일에서 `proj_norm`이 $p_0$, `proj_targ`가 $p_1$이고, `proj_targ`가 없으면 $\overline{\mathrm{rms}}\sqrt H\times0.25$를 쓴다([눈금 준비](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L367-L373)). 내적은 활성값의 dtype으로 하고, 눈금을 맞추는 나눗셈은 float32로 한다([판독](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L926-L927)). 내적은 이미 BF16으로 반올림된 값이다. 그 뒤의 뺄셈까지 BF16으로 하면 비슷한 두 수를 빼면서 유효 자릿수가 더 사라지므로, 어느 단계에서 dtype을 바꾸는지가 $z$의 끝자리를 정한다.

## 79.5 지우기: 한 방향으로는 부족할 때

### 한 방향을 지운다

$y$에서 $b_1$ 성분을 빼려면 그림자만큼 되돌리면 된다.

$$
y^{(1)} = y - \langle y,b_1\rangle b_1
$$

정말 지워졌는지 내적으로 확인한다. $\langle b_1,b_1\rangle=1$이므로

$$
\langle y^{(1)},b_1\rangle=\langle y,b_1\rangle-\langle y,b_1\rangle\langle b_1,b_1\rangle=0
$$

이다. 예에서는 $y^{(1)}=(2,1,3,-1)-2(0.6,0.8,0,0)=(0.8,-0.6,3,-1)$이고, $0.8\times0.6-0.6\times0.8=0$이 맞다.

### 신호가 평면 위에 있으면 샌다

이제 신호가 한 직선이 아니라 평면 위에 놓인다고 하자. 문맥에 따라 $y$의 신호 성분이 $a\,b_1+b\,b_2$로 움직이는 경우다. $b_1$만 지우면 $b\,b_2$가 그대로 남는다. 예에서 $y^{(1)}$의 $b_2$ 성분은 여전히 3이다. 읽을 때는 $b_1$ 하나로도 $a\neq0$을 알아챌 수 있었지만, 지울 때는 한 축으로 모자란다. 기하 논문은 이 차이를 명제 2(ii)로 적고, 읽기에는 한 방향이 충분해도 휘어진 신호를 없애려면 두 방향이 필요하다고 설명한다.

두 축을 함께 지우는 식은 행렬로 쓰면 짧다.

$$
P(y)=y-(yB_2)B_2^\top = y-\langle y,b_1\rangle b_1-\langle y,b_2\rangle b_2
$$

예에서는 $(0.8,-0.6,0,-1)$이 된다. 이 연산에는 확인할 성질이 둘 있다.

첫째, 두 성분이 모두 0이다. $b_1$과의 내적을 펼치면 $\langle y,b_1\rangle-\langle y,b_1\rangle\cdot1-\langle y,b_2\rangle\langle b_2,b_1\rangle$이고, 정규직교이므로 마지막 항이 0이어서 전체가 0이다. $b_2$도 같다.

둘째, 두 번 지워도 한 번과 같다. $P(y)$의 두 성분이 이미 0이므로 $P(P(y))=P(y)-0-0=P(y)$다. 재시도나 중복 적용이 값을 더 망가뜨리지 않는다는 뜻이라 서버에서는 쓸모 있는 성질이다.

### 정규직교가 깨지면 식이 거짓말을 한다

두 성질은 $B_2^\top B_2=I$를 두 번 썼다. 이 조건이 빠지면 결과가 틀린다. 평면에서 $b_1=(1,0)$과 $c=(0.6,0.8)$을 그대로 쓰면 둘은 수직이 아니다. $y=(1,1)$에서 두 그림자를 각각 빼면

$$
(1,1)-1\cdot(1,0)-1.4\cdot(0.6,0.8)=(-0.84,-0.12)
$$

이다. 두 벡터가 평면 전체를 만들므로 제대로 지웠다면 $(0,0)$이어야 한다. 방향 파일을 만들 때 Gram–Schmidt나 QR로 직교화하고, 적재할 때 $\lVert B_r^\top B_r-I\rVert$를 검사해야 하는 까닭이다.

세기 $\alpha$를 1보다 크게 주면 지우기가 뒤집기로 바뀐다. $y-2\langle y,b_1\rangle b_1=(-0.4,-2.2,3,-1)$의 $b_1$ 성분은 $-2$다. 성분이 0이 되는 것이 아니라 부호가 바뀐다. "세게 지웠더니 반대로 행동한다"는 증상을 보면 세기부터 확인한다.

## 79.6 더하기: 세기에 단위를 붙인다

방향을 더할 때 가장 흔한 실수는 세기를 맨 숫자로 적는 것이다. `+3.0`은 활성값이 작은 층에서는 너무 세고 큰 층에서는 거의 들리지 않는다. 출구의 크기로 나눈 비율로 적으면 층이 달라도 뜻이 유지된다.

RMS의 정의에서 출발한다. $\mathrm{rms}(y)=\sqrt{\tfrac1H\sum_c y_c^2}=\lVert y\rVert_2/\sqrt H$이므로 $\lVert y\rVert_2=\mathrm{rms}(y)\sqrt H$다. 그래서

$$
y' = y+\gamma\,\overline{\mathrm{rms}}\sqrt H\,d
$$

로 쓰면 더한 벡터의 길이는 $\gamma\,\overline{\mathrm{rms}}\sqrt H$, 곧 보정 때 잰 출구 크기의 $\gamma$배다. $\gamma=0.22$는 이 출구가 평소 쓰는 크기의 22%를 $d$ 쪽으로 더 쓰라는 뜻이다. token마다 $\lVert y\rVert$를 다시 재지 않는 것은 계산을 아끼기 위해서다. 그 대가로 실제 크기가 보정 때와 다르면 비율도 어긋난다.

예에서 $\overline{\mathrm{rms}}=0.5$, $H=4$, $\gamma=0.5$라면 더하는 길이는 $0.5\times0.5\times2=0.5$다. $d=b_1$이면 $y'=(2.3,1.4,3,-1)$이다.

지우기와 더하기를 한 식으로 합치면 서빙 논문의 식 (4)가 된다. 모듈 $i$마다 저장된 투영 계수 $s_i$와 실행 때 정하는 $\alpha_i,\gamma_i$를 둔다.

$$
y' = y-\sum_i(\alpha_i s_i)\,(yB_{r,i})B_{r,i}^\top+\sum_i\gamma_i\,\overline{\mathrm{rms}}_i\sqrt H\,d_i,\qquad r\in\{1,2\}
$$

여기서 모든 내적은 고치기 **전**의 $y$로 계산한다. 모듈이 여럿일 때 하나씩 차례로 고치면서 다시 읽으면 순서에 따라 답이 달라진다.

## 79.7 자르기: 넘친 만큼만 깎는다

더하기와 지우기는 모든 token에 작용한다. 평소에는 건드리지 않고 넘칠 때만 깎고 싶으면 반공간 클램프를 쓴다.

$$
C_\kappa(y)=y-\kappa\,\max\!\big(0,\ \langle y,d\rangle-\lVert y\rVert_2\,c\big)\,d
$$

문턱을 $\lVert y\rVert_2 c$로 둔 것은 크기와 무관하게 각도로 판단하기 위해서다. $\langle y,d\rangle/\lVert y\rVert_2$는 $y$와 $d$의 cosine이므로, 조건 $\langle y,d\rangle>\lVert y\rVert_2c$는 "cosine이 $c$보다 크다"와 같다.

세 가지가 바로 나온다. 문턱 아래에서는 $\max$가 0이라 $C_\kappa(y)=y$이고 비트까지 같다. 문턱을 넘고 $\kappa\ge1$이면 넘친 양을 $e$라 할 때 새 그림자는 $\lVert y\rVert_2c-(\kappa-1)e$로, 원래 문턱 이하다. $d$에 수직인 $v$와의 내적은 $\langle C_\kappa(y),v\rangle=\langle y,v\rangle$로 그대로다.

여기에 놓치기 쉬운 점이 하나 있다. $y=(3,4)$, $d=(1,0)$, $c=0.5$로 계산해 보자. $\lVert y\rVert=5$이므로 문턱은 2.5이고 넘친 양은 0.5다.

| $\kappa$ | 결과 | 새 그림자 | 새 cosine | 같은 클램프를 한 번 더 |
|---:|---|---:|---:|---|
| 1.0 | $(2.5,\ 4)$ | 2.5 | 0.530 | $(2.358,\ 4)$로 또 깎인다 |
| 1.6 | $(2.2,\ 4)$ | 2.2 | 0.482 | 그대로 |

$\kappa=1$이면 그림자는 원래 문턱에 딱 맞지만 벡터가 짧아졌으므로 cosine은 아직 0.5보다 크다. 다시 재면 또 넘친 것으로 나온다. 증명이 보장하는 것은 "**원래** 길이로 정한 문턱 이하"이지 "새 벡터의 각도가 기준 이하"가 아니다. 클램프 뒤의 값을 다른 감시기가 다시 읽는 구성에서는 이 차이가 경보로 나타난다. 서빙 논문의 실험은 $\kappa=1.60$을 썼다(§3.3).

## 79.8 보존되는 것과 보존되지 않는 것

서빙 논문의 명제 1(iii)은 이렇게 말한다. $t$가 $b_1,b_2,d$에 모두 수직이면 어떤 세기를 쓰더라도 $\langle y',t\rangle=\langle y,t\rangle$다. 유도는 한 줄이다. 식 (4)에서 $y$에 더하고 뺀 벡터가 모두 $b_1,b_2,d$의 일차결합이므로 $t$와의 내적이 0이다. 예에서도 $t$ 성분은 지우기 전후 모두 $-1$이다.

이 등식을 "수직인 능력은 손상되지 않는다"로 읽으면 안 된다. 등식은 **그 출구 한 곳**에서만 성립한다. 다음 층은 residual 전체를 RMSNorm으로 나눈 뒤 읽는다. 분모에는 모든 성분이 들어 있으므로, $b_2$ 성분을 지우면 분모가 줄고 건드리지 않은 $t$ 성분의 배율이 커진다.

앞의 숫자로 확인하자. 들어온 residual이 $h=(1,0,0,3)$이라 하자.

| | residual 합 | $t$ 성분 | RMS | norm 뒤 $t$ 성분 |
|---|---|---:|---:|---:|
| 그대로 | $h+y=(3,1,3,2)$ | 2 | 2.398 | 0.834 |
| Rank-2로 지운 뒤 | $h+P(y)=(1.8,-0.6,0,2)$ | 2 | 1.378 | 1.451 |

residual에서 $t$ 성분은 2로 같은데, 다음 층이 읽는 값은 0.834에서 1.451로 74% 커졌다. 그 뒤의 비선형 계산은 이 차이를 다른 방향으로도 퍼뜨린다. 그러므로 수직 조건은 부수 피해를 **줄이는 설계 원칙**이고, 피해가 없다는 증거는 출력에서 따로 재야 한다. 79.11절이 그 측정이다.

이 명제들은 논문에서 Lean 4로도 검증됐다. 기계가 확인한 것은 적힌 가정 아래의 대수다. 실제 모델의 신호가 정말 두 축 안에 있는지, 고른 $t$가 지키고 싶은 능력을 대표하는지는 그 검증이 말해 주지 않는다.

## 79.9 문 안의 순서: 읽고, 판단하고, 고친다

연산이 여럿이면 순서를 고정해야 같은 요청이 같은 답을 낸다. 서빙 논문은 문마다 일곱 단계를 정해 두었다(§2.2).

```mermaid
flowchart TD
  Y["출구값 y"] --> S13["1~3 탐색용 일회성 작업: 대조 스캔 포획, 절제 시험, 탐색 시도"]
  S13 --> S4{"4 프로필이 있는 요청인가"}
  S4 -- 아니오 --> OUT["y 그대로"]
  S4 -- 예 --> S5["5 읽기: 고치기 전 y로 내적"]
  S5 --> S6["6 지우기와 더하기: 식 (4)"]
  S6 --> S7["7 규칙, 자르기, 좌표 하나의 덧댐"]
  S7 --> OUT2["고친 y"]
```

순서에서 지킬 것은 두 가지다. 첫째, 읽기는 고치기보다 앞선다. 자기가 더한 방향을 자기가 읽으면 감시기는 언제나 켜져 있다. 둘째, 프로필이 없는 요청은 4단계에서 바로 나간다. mlxcel에서는 80개 site를 지나는 이 확인이 0.25마이크로초 이하라고 논문은 보고한다. 녹화된 graph에서는 파이썬으로 빠져나갈 수 없으므로 같은 효과를 "정확한 0을 더한다"로 만든다. 그 방법과 비용은 80장의 주제다.

## 79.10 그 문은 실제 코드의 어느 줄인가

### vLLM의 Gemma 4: 합류 지점은 post-norm 직후다

vLLM의 `Gemma4DecoderLayer.forward`에서 출구 1은 `post_attention_layernorm`의 출력이고 바로 다음 줄에서 residual에 더해진다. 출구 2는 `post_feedforward_layernorm`의 출력이고 역시 다음 줄에서 더해진다([L782-L817](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/gemma4.py#L782-L817)). MoE 블록이 켜져 있으면 dense MLP와 expert의 출력을 합친 뒤 마지막 norm을 지나므로 출구는 여전히 하나다.

같은 함수를 끝까지 읽으면 이 장 머리에서 한 말, 두 곳이면 된다는 말에 단서를 붙여야 한다. 출구 2 다음에 덧셈이 **한 번 더** 있다. layer별 embedding(PLE)이 켜진 모델은 gate를 거친 `per_layer_contribution`을 더하고, 그다음 전체에 `layer_scalar`를 곱한다([L819-L836](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/gemma4.py#L819-L836)). Gemma 4 E4B가 그런 모델이다. 그러므로 "층이 residual에 쓰는 것은 모두 두 출구를 지난다"는 이 구조에서 참이 아니다. 두 출구는 attention과 MLP 가지를 빠짐없이 덮지만 PLE의 기여는 문 밖에 있다. 두 출구를 모두 0으로 막아도 층은 residual을 바꾼다. 79.14절의 실습이 이것을 숫자로 보인다.

### SGLang: 이름은 있는데 부르지 않는 모듈

SGLang의 Gemma 4는 속도를 위해 norm, residual 덧셈, scalar 곱을 커널 하나로 묶은 경로를 갖는다. PLE가 없는 dense 모델이 이 경로를 타면 `post_feedforward_layernorm` 모듈은 가중치만 빌려주고 호출되지 않는다([L859-L889](https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/srt/models/gemma4_causal.py#L859-L889)). 모듈 이름으로 찾아 hook을 달면 등록은 성공하고 관측은 영원히 비어 있다.

livectl은 site를 찾을 때 이런 층의 `has_ple` 표시를 켜서 산술이 같은 비융합 경로로 보낸다([`_find_sites`](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L290-L313)). 여기서 배울 것은 우회법보다 점검 순서다. 이름이 맞는지, 호출됐는지, 순서대로 호출됐는지를 따로 확인해야 한다. livectl은 시동할 때 실제 forward를 돌려 이 점검을 하고, 실패하면 기본 설정에서는 서버를 띄우지 않는다.

### 무엇이 구현되어 있고 무엇이 없는가

| 연산 | 논문의 탐색 엔진(mlxcel 분기) | livectl 고정 commit |
|---|---|---|
| 읽기와 눈금 | 5단계 | 있음([L926-L927](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L926-L927)) |
| 더하기와 빼기($\gamma\,\overline{\mathrm{rms}}\sqrt H\,d$) | 6단계 | 있음([단위 준비 L412-L418](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L412-L418), [주입 L946-L959](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L946-L959)) |
| Rank-1·Rank-2 지우기 | 6단계 | 없음. 방향 파일의 첫 열만 읽는다([L84-L93](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L84-L93)) |
| 반공간 클램프 | 7단계 | 없음 |
| 문턱 규칙 | 7단계 | 있음. 81장 |

livectl의 규칙 이름 `remove`는 방향을 **일정한 양만큼 빼는** 것이지 성분을 지우는 것이 아니다. 빼기는 $y$에 그 성분이 얼마나 있든 같은 양을 뺀다. 이미 0인 token에서는 음의 성분을 새로 만든다. 식 (4)의 첫 합과 둘째 합을 구별해 둔 까닭이 여기 있다. 논문의 수치를 인용할 때는 어느 엔진에서 어느 연산으로 잰 것인지 먼저 확인한다.

livectl이 읽는 두 출구의 이름은 정규식 하나로 정해져 있고([L48-L56](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L48-L56)), 저장소가 시험 기록을 남긴 모델은 Gemma 4 E4B 하나다. 다른 구조에서는 "이름이 맞는 모듈이 있다"에서 멈추지 말고 위의 세 점검을 다시 한다.

## 79.11 얼마나 건드렸는지 재는 법

### 첫 token KL

목표가 움직였는지만 보면 모델을 망가뜨린 개입도 성공으로 보인다. 관계없는 prompt에서 출력 분포가 얼마나 달라졌는지를 함께 잰다. 두 논문은 첫 token의 KL divergence를 쓴다.

$$
D_{\mathrm{KL}}\big(p_{\mathrm{base}}\,\Vert\,p_{\mathrm{mod}}\big)=\sum_{v}p_{\mathrm{base}}(v)\ln\frac{p_{\mathrm{base}}(v)}{p_{\mathrm{mod}}(v)}
$$

자연로그를 쓰므로 단위는 nat이다. 0이면 어휘 전체의 확률이 같다. 순서를 바꾸면 다른 값이 되므로 원래 모델을 항상 앞에 둔다.

생성된 문장이 달라졌는지를 세는 방법은 왜 부족한가. 어휘가 셋인 두 경우를 보자.

| | 원래 | 고친 뒤 | KL (nat) | greedy 선택 |
|---|---|---|---:|---|
| 가 | (0.70, 0.20, 0.10) | (0.60, 0.25, 0.15) | 0.02273 | 그대로 |
| 나 | (0.40, 0.39, 0.21) | (0.39, 0.40, 0.21) | 0.00025 | 바뀜 |

분포는 가에서 90배 더 움직였지만 문장이 갈라지는 쪽은 나다. 한 token이 갈라지면 뒤의 문장은 모두 달라지므로, 문자열 불일치율은 작은 변화에도 곧 100%에 붙는다. 기준과 대조군이 모두 100%이면 어떤 개입도 대조군보다 낫다고 말할 수 없다. 기하 논문이 바로 그 실패를 보고한다. 문자열 불일치를 조건에 넣은 시험에서는 15개 회로 가운데 0개가 통과했고, 목표 이동을 KL로 나눈 값으로 다시 재자 12개가 같은 크기의 무작위 벡터를 앞섰다(§5.4, 부호검정 $p=0.0352$). 이 12가 무엇을 센 수인지는 [2권 33장](/books/volume-2/chapters/33-alignment-as-a-low-rank-layer/)에서 원자료로 다시 따진다.

첫 token KL도 만능은 아니다. 뒤쪽 token에서 시작되는 변화는 놓치고, 고른 prompt 밖의 일은 말하지 않는다. 긴 생성은 81장의 token별 판독으로, 능력 보존은 과제별 평가로 따로 확인한다.

### 대조군 셋

- **방향의 대조:** 길이가 같은 무작위 방향을 같은 site에 더한다. 이보다 낫지 않으면 "그 방향이라서" 생긴 효과가 아니다.
- **채널의 대조:** 좌표 하나를 시험할 때는 같은 site에서 평소 활동 크기가 비슷한 무작위 채널과 비교한다. 크기를 맞추지 않으면 "시끄러운 채널"과 "뜻있는 채널"을 구별하지 못한다.
- **관측의 대조:** 감시기를 켠 실행과 끈 실행을 번갈아(ABAB) 돌린다. 따로 몰아서 재면 온도, 다른 요청, cache 상태가 감시 비용처럼 보인다.

## 79.12 논문이 보고한 결과와 말할 수 있는 범위

| 질문 | 결과 | 조건 | 말할 수 있는 것 |
|---|---|---|---|
| 읽기만 하면 출력이 바뀌는가 | 64/64 흐름이 문자까지 같음 | 8개 모델, greedy | 수동 감시는 출력을 바꾸지 않는다는 79.4절과 맞는다 |
| 읽기는 얼마나 느린가 | 40.47 대 40.41 tok/s. 짝 차이의 평균 +0.01%, 95% 구간 [−4.22%, +4.24%] | Qwen4-35B-A3B BF16, M2 Ultra 통합 메모리, 80 site, ABAB 10쌍 | 차이를 찾지 못했다. 4% 안쪽의 비용은 이 시험으로 배제되지 않는다 |
| 분리된 GPU에서도 같은가 | 58.75 → 34.03 tok/s (−42.1%) | A100, token마다 동기식으로 값을 host에 읽어 옴 | 같은 연산도 읽어 오는 방식에 따라 비용이 갈린다. 80장 |
| 엔진을 바꿔도 같은 방향인가 | 방향 cosine 평균 0.9968·0.9969, 개념 관계 상관 0.99979·0.99980 | Gemma-4-E4B-it BF16, A100, mlxcel 대 vLLM·SGLang, 59개 개념 | 같은 가중치라면 방향과 관계는 옮겨진다 |
| 채널 하나의 순위도 같은가 | 1위 채널이 같은 개념은 23/59·21/59 | 위와 같음 | 좌표 하나의 순위는 옮겨지지 않는다. 엔진마다 다시 찾는다 |
| 점수가 높은 채널은 특별한가 | 활동 크기를 맞춘 무작위 채널을 11회 중 한 번도 앞서지 못함 | Gemma-4 계열 네 크기, Metal·CUDA, BF16·FP16·4비트, 회당 472쌍(개념 59개마다 상위 8채널) | 잘 읽히는 채널이 잘 듣는 스위치라는 근거가 없다 |

출처: 서빙 논문 §3.3 표 3, §3.4, 표 5와 기하 논문 표 9, 표 19의 일부를 다시 배열함. CC BY 4.0. 둘째 줄의 +0.01%는 부속 기록(`e08/qwen4.json`)의 값이다. 논문 본문은 구간 옆에 −0.15%를 적는데, 이것은 두 평균의 비($40.41/40.47-1$)이고 구간은 열 쌍의 차이로 계산한 것이라 서로 다른 양이다. 83.11절이 그 계산을 다룬다.

마지막 두 줄이 이 장의 연산자를 고르는 기준이다. 방향이나 부분공간은 여러 채널에 나뉘어 있어 반올림 하나에 흔들리지 않는다. 채널 하나의 순위는 비슷한 값들이 다투는 자리라 1-ULP 차이에도 뒤집힌다. 그래서 읽기와 넓은 성향의 조정에는 방향을 쓴다. 한 채널이 정말 스위치처럼 듣는 특수한 자리와 그 증거의 한계는 [2권 34장](/books/volume-2/chapters/34-boundaries-and-write-leverage/)에서 따로 다룬다.

범위 밖의 일도 적는다. livectl은 GPU 한 장, worker 하나에서만 시험됐다. tensor parallel에서 출구값이 rank마다 완성된 값인지는 10.11.3절의 점검을 직접 해야 한다. 두 출구가 충분하다는 것은 attention과 MLP 가지에 대한 말이며, 새 구조가 residual에 쓰는 제3의 길을 만들면 목록을 다시 세야 한다.

## 79.13 실패 장면과 반증

| 증상 | 그럴듯한 오해 | 최초 분기 | 반증하는 시험 |
|---|---|---|---|
| 판독값이 늘 비어 있다 | 개념이 없는 모델이다 | hook은 등록됐지만 모듈이 호출되지 않는다(융합 커널, graph 재생) | site별 호출 횟수를 센다. 0이면 관측이 없는 것이지 신호가 없는 것이 아니다 |
| 판독값이 늘 켜져 있다 | 모델이 그 개념에 치우쳤다 | 조향한 뒤의 $y$를 읽는다 | 조향 세기를 0으로 두고 다시 읽는다. 꺼지면 순서가 문제다 |
| 지웠는데 행동이 남는다 | 지우기는 효과가 없다 | 신호가 둘째 축이나 다른 site에 있다 | 같은 site에서 $b_2$ 성분을 읽고, 다음 출구에서 다시 읽는다 |
| 지웠더니 반대로 행동한다 | 모델이 반발한다 | $\alpha s>1$이라 부호가 뒤집혔다 | $\langle y',b_1\rangle$의 부호를 본다 |
| 관계없는 답도 달라진다 | 방향이 나쁘다 | norm의 분모가 바뀌었다(79.8절) | 같은 길이의 무작위 방향과 KL을 비교한다 |
| 다른 checkpoint에서만 이상하다 | 엔진 버그다 | $L,H$는 같지만 방향의 뜻이 다르다 | 그 checkpoint에서 방향을 다시 뽑아 cosine을 잰다 |
| 프로필이 없는 요청이 달라졌다 | 표본추출의 우연이다 | KV를 물려받았거나 녹화된 연산이 반올림을 바꿨다 | 접두사 cache를 끄고, 플러그인 없는 서버와 logprob을 비교한다 |

활성값은 사용자의 입력에서 나온 정보다. 10.12.6절의 원칙대로 원본 벡터는 남기지 않고, 판독값과 프로필 요약, 문턱, 단계 번호만 짧은 보존 기간으로 기록한다. 방향을 더하고 빼는 관리 주소는 모델의 행동을 바꾸는 권한이다. livectl의 `/livectl/*`에는 인증이 없으므로([README L442](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/README.md#L442)) 외부에 열지 말고 앞단에서 관리자 인증과 변경 기록을 붙인다.

## 79.14 실습: 장난감 모델에서 네 성질을 확인한다

GPU도 모델 파일도 필요 없다. 폭 8, 층 3개의 작은 모델에 livectl과 같은 이름의 두 출구를 만들고 hook을 건다. 개념 방향 대신 무작위 정규직교 벡터를 쓰므로 결과에 언어적인 뜻은 없다. 확인할 것은 네 가지다.

1. 읽기만 하면 출력이 비트까지 같은가.
2. Rank-1로 지우면 둘째 축이 남고, Rank-2로 지우면 둘 다 0인가.
3. 수직 성분은 그 출구에서 보존되지만 다음 출구에서는 달라지는가.
4. 두 출구 밖에 셋째 덧셈이 있으면 두 출구를 막아도 상태가 변하는가.

```python
import math, re, torch
from torch import nn

torch.manual_seed(7)
torch.set_num_threads(1)
H, V, T = 8, 12, 5
SITE = re.compile(r"(?:^|\.)layers\.(\d+)\.(post_attention_layernorm|post_feedforward_layernorm)$")

class RMSNorm(nn.Module):
    def __init__(s): super().__init__(); s.weight = nn.Parameter(torch.rand(H) + 0.5)
    def forward(s, x): return x / x.pow(2).mean(-1, keepdim=True).sqrt() * s.weight

class Layer(nn.Module):
    def __init__(s, third):
        super().__init__()
        s.input_layernorm, s.post_attention_layernorm = RMSNorm(), RMSNorm()
        s.pre_feedforward_layernorm, s.post_feedforward_layernorm = RMSNorm(), RMSNorm()
        s.attn, s.up, s.down = nn.Linear(H, H, False), nn.Linear(H, 16, False), nn.Linear(16, H, False)
        s.third = nn.Linear(H, H, False) if third else None
    def forward(s, x):
        mix = s.input_layernorm(x).cumsum(0) / torch.arange(1, len(x) + 1)[:, None]  # 인과 평균: 장난감 attention
        x = x + s.post_attention_layernorm(s.attn(mix))                               # 출구 1
        y = s.down(torch.nn.functional.silu(s.up(s.pre_feedforward_layernorm(x))))
        x = x + s.post_feedforward_layernorm(y)                                       # 출구 2
        return x if s.third is None else x + 0.1 * s.third(x)                         # 출구 밖의 셋째 덧셈

class Toy(nn.Module):
    def __init__(s, third=False, L=3):
        super().__init__(); s.layers = nn.ModuleList(Layer(third) for _ in range(L)); s.head = nn.Linear(H, V, False)
    def forward(s, x):
        for l in s.layers: x = l(x)
        return x

class Tap:
    """site마다 y를 읽고(clean), op가 있으면 고친 값을 돌려준다."""
    def __init__(s, model, op=None):
        s.read, s.op, s.handles = {}, op or {}, []
        for name, mod in model.named_modules():
            if m := SITE.search(name):
                key = f"{m[1]}.{'attn' if 'attention' in m[2] else 'mlp'}"
                s.handles.append(mod.register_forward_hook(lambda _m, _i, y, k=key: s.on(k, y)))
    def on(s, key, y):
        s.read[key] = y[-1].detach().clone()
        return s.op[key](y) if key in s.op else None
    def close(s): [h.remove() for h in s.handles]

@torch.no_grad()
def run(model, x, op=None):
    tap = Tap(model, op); h = model(x); tap.close()
    return h, tap.read, torch.log_softmax(model.head(h[-1]).double(), -1)

def kl(base, mod): return float((base.exp() * (base - mod)).sum())

model, x = Toy(), torch.randn(T, H)
B, _ = torch.linalg.qr(torch.randn(H, 3)); b1, b2, t = B.T
erase = lambda *bs: (lambda y: y - sum((y @ b)[:, None] * b for b in bs))
h0 = model(x).detach(); base, read0, lp0 = run(model, x)
print("수동 판독: 비트 동일 =", torch.equal(h0, base), "| site =", len(read0))
rms = read0["1.attn"].pow(2).mean().sqrt()
cases = {"Rank-1 지우기": erase(b1), "Rank-2 지우기": erase(b1, b2),
         "더하기 gamma=0.25": lambda y: y + 0.25 * rms * math.sqrt(H) * b1}
print(f"{'1.attn에 한 일':18s} {'<y,b1>':>8s} {'<y,b2>':>8s} {'<y,t>':>8s} {'1.mlp의 <y,t>':>14s} {'KL(nat)':>9s}")
for name, f in {"없음": None, **cases}.items():
    _, read, lp = run(model, x, {"1.attn": f} if f else None)
    y = read["1.attn"][None]; y = (f(y) if f else y)[0]
    print(f"{name:18s} {y @ b1:8.4f} {y @ b2:8.4f} {y @ t:8.4f} {read['1.mlp'] @ t:14.4f} {kl(lp0, lp):9.5f}")
for third in (False, True):
    m = Toy(third); off = {f"{l}.{s}": torch.zeros_like for l in range(3) for s in ("attn", "mlp")}
    print("두 출구를 모두 0으로 막은 뒤 남은 변화 |h_L - h_0| =", round(float((run(m, x, off)[0] - x).norm()), 4), "| 셋째 덧셈 =", third)
```

PyTorch 2.14.0 CPU에서 돌린 출력이다. 버전이 다르면 숫자의 끝자리는 달라질 수 있지만 0이어야 할 칸과 같아야 할 칸은 그대로여야 한다.

```text
수동 판독: 비트 동일 = True | site = 6
1.attn에 한 일          <y,b1>   <y,b2>    <y,t>   1.mlp의 <y,t>   KL(nat)
없음                  -0.1260  -1.3281   1.7291         1.8387   0.00000
Rank-1 지우기          -0.0000  -1.3281   1.7291         1.7898   0.00007
Rank-2 지우기           0.0000   0.0000   1.7291         1.1330   0.06808
더하기 gamma=0.25       0.5995  -1.3281   1.7291         1.5588   0.00375
두 출구를 모두 0으로 막은 뒤 남은 변화 |h_L - h_0| = 0.0 | 셋째 덧셈 = False
두 출구를 모두 0으로 막은 뒤 남은 변화 |h_L - h_0| = 0.8473 | 셋째 덧셈 = True
```

셋째 열을 보면 $t$ 성분은 네 경우 모두 1.7291이다. 넷째 열은 같은 $t$를 바로 다음 출구에서 읽은 값인데 1.8387에서 1.1330까지 움직였다. 79.8절의 등식과 그 한계가 한 줄에 함께 보인다. Rank-1 지우기의 KL이 거의 0인 것은 이 입력에서 $b_1$ 성분이 원래 $-0.126$으로 작았기 때문이다. KL이 작다는 것만으로 "잘 지웠다"고 말할 수 없다는 예이기도 하다.

판정이 깨지는지도 확인한다. `on`에서 `clone()`을 빼고 `y.sub_(...)`처럼 제자리에서 고치는 연산을 넣어 보라. 저장해 둔 판독값이 함께 바뀌면 10.11.2절의 alias 사고를 재현한 것이다. `erase`에 정규직교가 아닌 두 벡터를 넣으면 Rank-2 줄의 두 0이 사라진다.

## 79.15 연습문제

1. $y=(2,1,3,-1)$에서 $\alpha s=0.5$로 $b_1$을 지우면 $b_1$ 성분은 얼마인가. 같은 연산을 두 번 하면 얼마인가. 멱등이 깨지는 조건을 말하라. (답의 방향: 1.0, 0.5. $\alpha s\in\{0,1\}$에서만 멱등이다.)
2. 보정 때 $\overline{\mathrm{rms}}=0.5$였는데 실제 token의 RMS가 2.0이었다. $\gamma=0.25$로 더했을 때 실제 출구 크기에 대한 비율은 얼마인가. 반대 경우에는 어떤 위험이 있는가. (답의 방향: 6.25%. 실제가 더 작으면 비율이 커져 지나치게 밀린다.)
3. $\kappa=1$인 클램프가 새 cosine을 $c$ 이하로 만들지 못한다는 것을 일반식으로 보여라. (답의 방향: 원래 cosine을 $q>c$라 하면 새 cosine은 $c/\sqrt{c^2+1-q^2}$이고, 분모가 1보다 작다.)
4. SGLang에서 어떤 모델의 `mlp` 출구 판독이 모두 비어 있고 `attn` 출구는 정상이다. 가설 두 개와 각각을 가르는 시험 하나씩을 적어라.
5. 감시기 비용의 95% 구간이 [−4.22%, +4.24%]였다. "비용이 없다"고 보고하려면 어떤 허용 폭을 미리 정하고 몇 쌍을 더 재야 하는지, 필요한 양을 식으로 적어라. (답의 방향: 구간의 폭은 쌍 수의 제곱근에 반비례한다. 폭을 1/4로 줄이려면 약 16배가 필요하다.)
6. 새 모델 구조가 residual에 세 번 쓴다. 두 출구만 막은 시험으로 이것을 알아내는 절차를 79.14절의 마지막 두 줄을 본떠 설계하라.

## 79.16 다음 장으로

이 장에서 정한 것은 자리와 식이다. 층마다 두 출구에서 $y$를 읽고, 정규직교 기저로 지우고, 출구 크기의 비율로 더하고, 넘친 만큼 자른다. 등식이 보장하는 범위는 그 출구까지이고, 그 너머의 영향은 KL과 대조군으로 잰다.

아직 풀지 못한 문제가 남았다. 79.14절의 hook은 파이썬 함수다. 서버가 forward를 CUDA graph로 녹화해 재생하기 시작하면 이 함수는 불리지 않고, 오류도 나지 않는다. 80장은 같은 식을 녹화 **안에** 남겨 두는 방법을 다룬다. 고친 상태로 만든 K/V를 누구와 나눠 써도 되는지는 [35장](35-prefix-sharing-hash-partial-block.md)이 이어받는다.
