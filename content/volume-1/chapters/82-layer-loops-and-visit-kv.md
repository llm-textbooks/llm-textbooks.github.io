# 82장. 같은 층을 두 번 지나는 요청의 KV

> **이 장의 킥** — 어려운 질문에서 가운데 층 몇 개를 두 번 돌리면 첫 토큰은 멀쩡한데 둘째 토큰부터 답이 망가진다. 범인은 가중치가 아니라 **한 칸짜리 KV 공책**이다. 2회차가 덮어쓴 기억을 다음 토큰의 1회차가 잘못 읽지 않으려면 방문 회차마다 별도 KV 블록표를 펴 주어야 하고, 녹화된 서버에서는 본 계산 뒤에 반복 요청만 작은 하위 배치로 다시 돌려 끼워 넣어야 한다.
>
> - **왜 읽는가:** 층 반복(recurrent depth / layer loop)을 추론 서버에 붙일 때 생기는 30–50%의 조용한 은닉 상태 오염과 수십 GiB짜리 KV 풀 통째 복제 낭비를 동시에 피하고, 일반 요청의 출력 비트는 100% 지켜 주면서도 같은 단계에 동승한 요청이 치르는 대기 시간(8.9 ms → 20 ms)까지 정직하게 회계한다.
> - **읽기 가이드:** **꼭 읽을 때** — 반복 추론 모델이나 요청별 동적 층 반복을 서빙 엔진의 페이징 KV 캐시·CUDA 그래프와 충돌 없이 맞물리고 싶을 때 · **건너뛰어도 될 때** — 층을 되풀이하는 기능을 쓰지 않고, 떠 있는 서버를 내리지 않은 채 새 방향 벡터를 찾고 무중단 교체하는 워크플로가 급하다면 바로 [83장](83-live-prototyping-and-idle-slot-adaptation.md)으로 가도 된다.

복잡한 추론이나 계산 문제가 들어온 요청에만 모델의 가운데 층 몇 개를 한 번 더 돌리기로 했다. 가중치는 손대지 않고 그대로 둔 채 12번부터 15번 층까지 구간을 두 바퀴 거듭 지나게 하는 설정이다. 질문을 다 읽고 뽑아낸 첫 번째 토큰은 실험 노트에서 계산한 답과 똑같이 나왔다. 그런데 두 번째 토큰부터 답이 미묘하게 어긋나더니, 몇 줄 지나지 않아 똑같은 말을 앵무새처럼 되풀이하며 무너졌다. 추론 서버는 태연하게 정상 응답(HTTP 200)을 돌려주었고 오류 기록은 한 줄도 남지 않았다.

원인은 모델의 지능 부족이 아니라 과거 문맥을 적어 두는 **KV 캐시(cache)의 메모리 주소 충돌**이었다. 같은 층을 두 번째로 지날 때 새로 만든 K/V 기억이 첫 번째 바퀴에서 적어 둔 K/V 기억을 같은 자리에 덮어써 버렸고, 그 바람에 다음 토큰을 만들러 들어온 첫 번째 바퀴가 원래 자기가 참고해야 할 '1회차 과거' 대신 엉뚱한 '2회차 과거'를 읽어 버린 것이다. 이 장은 세 가지 질문을 차례로 풀어낸다. 첫째, 왜 방문 회차마다 K/V 기억 공간이 따로 마련되어야 하는가? 둘째, 그 추가 메모리를 얼마나, 어디에서 떼어 와야 하는가? 셋째, 이미 고속 그래프(CUDA graph)로 단단히 녹화되어 돌아가는 서버에서 옆 요청의 답을 털끝도 건드리지 않고 층 반복을 끼워 넣으려면 어떻게 해야 하는가?

세 번째 질문에는 시작부터 솔직한 단서를 붙여 둔다. 뒤에서 살펴볼 구조는 층을 반복하지 않는 평범한 일반 요청에 추가 계산도, 추가 KV 메모리 부담도 전혀 지우지 않는다. 하지만 층 반복 요청과 **같은 묶음 단계(step)**에 함께 배정된 일반 요청은, 그 단계의 반복 계산이 끝날 때까지 출발선에서 함께 **기다려야** 한다. 혼자 달릴 때 토큰당 8.9 ms이던 응답 간격이 동승하는 동안에는 19.5–20.5 ms로 늘어난다.

근거는 [79장](79-residual-branch-exit-taps.md)과 같다.

- 서빙 논문: [Jung, How Inference Changes LLMs from Black Box to White Box v1](https://arxiv.org/abs/2612.33896v1). 층 반복은 §2.3, §2.5, §4.3, §4.4에 있다. 논문과 함께 공개된 부속 기록 가운데 `anc/data/data/experiments/e11_cuda_a100/`의 `loop_port`와 `graph_loop`를 함께 읽고, 이 장에서는 "부속 기록"이라 부른다.
- 공개 도구 livectl의 고정 commit `e695b735c178cfb699b22fac8f5daeb0923b6641`(v0.5.0).

논문은 동료 심사를 거치지 않은 사전 공개본이고, 저자는 이 책의 저자와 같은 사람이다. 층 반복의 속도와 메모리는 livectl v0.4.0에서 잰 값이다. 코드의 줄 번호는 그 뒤의 commit에서 읽으므로 둘을 구별해 적는다. vLLM은 논문이 잰 v0.35.0(`4cc0dd4cb95e7cbe783e2532778520cfda95b914`)을 읽는다. 측정값은 모두 논문과 부속 기록이 보고한 것이고 이 책에서 다시 재지 않았다. 손계산, 82.14절의 실습, "이 책의 계산"이라고 적은 곳만 직접 계산했다.

## 82.1 층 반복은 에이전트의 loop가 아니다

추론 서버를 다루다 보면 루프(loop, 되풀이)라는 낱말이 전혀 다른 세 가지 층위에서 쓰인다. 헷갈리지 않도록 먼저 표로 갈라 두자.

| 이름 | 되풀이하는 것 | 한 바퀴의 크기 | 늘어나는 것 |
|---|---|---|---|
| 에이전트 루프(agent loop) | 모델 호출과 외부 도구 실행 | 요청 한 건 이상 | 대화 이력 전체 |
| 디코드 루프(decode loop) | 토큰 하나를 뽑아내는 순전파 | 모델 전체 층 한 번 | KV 캐시의 시간 길이 |
| 층 반복(layer loop) | 한 번의 순전파 **안**에서 특정 층 몇 개 | 지정한 층 구간 한 번 | 층당 필요한 KV 캐시 칸의 가짓수 |

이 장은 셋째만 다룬다. 첫째는 [3권의 루프 엔지니어링 장](/books/volume-3/chapters/42-loop-engineering/)이 정본이다.

층 $l_1$부터 $l_2$ 바로 앞까지의 구간을 $[l_1,l_2)$로 쓰고, 그 구간을 모두 $R$번 지난다고 하자. $R=1$이면 원래 모델이다. 한 층을 한 번 지나는 일을 **방문**이라 하고 $(l,r)$로 적는다. $l$은 층 번호, $r=0,\dots,R-1$은 회차다. 실행 순서는 앞쪽 층, 구간을 $R$번, 뒤쪽 층이다. 방문의 수는

$$
V = L + (R-1)(l_2-l_1)
$$

이다. 구간마다 원래 한 번은 $L$에 이미 들어 있으므로 $R$이 아니라 $R-1$을 곱한다. 구간이 여럿이면 둘째 항을 구간마다 더한다.

| 모델과 반복 | 계산 | 방문 수 |
|---|---|---:|
| Inkling-2-Mini, 6~17번 층 세 번 | $24+2\times12$ | 48 |
| Gemma-4-E4B-it, $[12,16)$ 두 번 | $42+4$ | 46 |
| Gemma-4-E4B-it, $[20,28)$ 두 번 | $42+8$ | 50 |

첫 줄은 반복하도록 훈련된 모델이다. 79.3절에서 $6+12\times3+6=48$로 센 것과 같은 수다. 나머지는 한 번만 지나도록 훈련된 모델에 요청별로 반복을 붙인 것이다. 둘은 서빙 쪽에서 같은 문제를 낸다. 방문이 층보다 많다.

livectl은 이 순서를 [평평한 목록으로 펼치고](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/loops.py#L123-L132), 방문이 층 수의 4배를 넘는 일정은 [등록할 때 거절한다](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/loops.py#L116-L120). 42층이면 168이 상한이다. 구간의 끝 번호는 포함하지 않는다. 논문의 `L12–16×2`도 12, 13, 14, 15번 층 네 개를 뜻한다.

## 82.2 두 번 읽는 사람의 공책

어떤 사람이 긴 글을 문장 단위로 읽는다. 문장마다 두 번 생각한다. 첫 생각에서는 앞 문장들에 대한 **첫 생각의 메모**를 보고, 둘째 생각에서는 **둘째 생각의 메모**를 본다. 공책이 한 권뿐이라 둘째 메모를 첫 메모 위에 덧써 버리면, 다음 문장의 첫 생각은 자기 수준에 맞지 않는 메모를 보며 시작한다.

공책이 두 권이면 해결된다. 회차마다 공책을 따로 두고, 첫 생각은 첫째 권만, 둘째 생각은 둘째 권만 읽고 쓴다.

비유가 깨지는 곳이 하나 있다. 사람은 더 다듬은 메모를 보면 도움이 될 수도 있다. 모델의 첫 회차에게 둘째 회차의 K/V는 더 좋은 메모가 아니라, 한 번에 읽었을 때는 결코 보지 않았을 입력이다. 좋고 나쁨을 따지기 전에 같은 모델이 아니게 된다.

## 82.3 무엇이 같아야 맞는가

기호를 정한다. 나머지는 79.3절의 표를 그대로 쓴다.

| 기호 | 뜻 |
|---|---|
| $[l_1,l_2)$, $R$ | 되풀이하는 층 구간, 지나는 횟수 |
| $(l,r)$ 또는 $v$ | 방문. $v=1,\dots,V$는 실행 순서로 센 번호이고 $\sigma(v)$는 그 방문의 층 |
| $x_t^{(v)}$ | token $t$가 방문 $v$를 마친 뒤의 은닉 상태. $x_t^{(0)}$은 embedding |
| $\kappa_t^{(v)}$ | token $t$가 방문 $v$에서 만든 K와 V의 쌍 |
| $T$ | 요청이 지금까지 쓴 token 수 |
| $m_l$ | 층 $l$의 K/V가 token 하나에 쓰는 바이트 |

KV 캐시는 이미 한 계산을 다시 하지 않으려고 과거 결과를 적어 두는 절약 장치일 뿐이다. 계산을 아끼려고 쓴 장치 때문에 아끼지 않고 정직하게 다 계산한 결과와 답이 달라진다면, 그 캐시는 고장 난 것이다. 따라서 옳고 그름을 가르는 기준은 딱 하나로 충분하다. 똑같은 토큰 줄을 **처음부터 끝까지 한꺼번에 읽은(prefill)** 순전파와, 캐시에 기대어 **한 토큰씩 이어 읽은(decode)** 순전파가 모든 방문 지점에서 똑같은 은닉 상태를 내놓아야 한다. 33–35장에서 다룬 모든 캐시 설계도 예외 없이 이 대원칙 위에 서 있다. 층 반복은 이 원칙을 지키기 위해 구분해야 할 캐시 주소의 개수를 층 수에서 '방문 수'로 늘릴 뿐이다.

부동소수점에서는 두 경로가 비트까지 같지 않다. 한 번에 읽을 때와 하나씩 읽을 때 커널의 모양이 달라 반올림이 달라지기 때문이다. 그러므로 실제 측정에서는 반복이 없는 같은 모델의 차이를 먼저 재고, 그 바닥과 비교한다.

## 82.4 주소 하나에 글쓴이가 하나여야 한다

### 방문을 층으로 펼친다

방문 $v$가 하는 일은 두 가지다. 들어온 상태에서 K/V를 만들고, 자기와 과거의 K/V를 읽어 상태를 갱신한다.

$$
\kappa_t^{(v)}=g_{\sigma(v)}\big(x_t^{(v-1)}\big),\qquad
x_t^{(v)}=f_{\sigma(v)}\big(x_t^{(v-1)};\ \kappa_1^{(v)},\dots,\kappa_t^{(v)}\big)
$$

첨자를 보면 방문 $v$는 과거 token의 **같은 방문** $v$가 만든 값만 읽는다. 식에 층 번호는 $\sigma(v)$, 곧 어느 가중치를 쓸지에만 나온다. 그러므로 $V$번 방문하는 $L$층 모델은 가중치 몇 벌을 나눠 쓰는 $V$층 모델과 같다. 보통 모델이 층마다 cache를 하나씩 갖듯이, 이 모델은 방문마다 하나씩 가져야 한다.

말로 한 것을 증명으로 적는다. cache의 칸을 $(v,i)$로 매기고 token $i$의 방문 $v$가 그 칸에 $\kappa_i^{(v)}$를 쓴다고 하자. 주장은 "하나씩 읽을 때도 $x_t^{(v)}$가 한 번에 읽은 값과 같다"이다. 앞선 token의 모든 방문과 지금 token의 앞선 방문에서 주장이 참이라고 가정한다.

1. $x_t^{(v-1)}$이 같으므로 $\kappa_t^{(v)}$가 같다.
2. $i<t$인 칸 $(v,i)$에는 token $i$의 방문 $v$만 쓴다. 다른 방문은 다른 칸에 쓰므로 지워지지 않는다. 가정에 따라 그 값은 $\kappa_i^{(v)}$다.
3. $f_{\sigma(v)}$에 들어가는 입력이 모두 같으므로 $x_t^{(v)}$가 같다.

첫 token의 첫 방문은 과거가 없으므로 바로 성립하고, 나머지는 token 순서, 방문 순서로 이어진다. 실수 계산에서는 등식이고, 실제 서버에서는 반올림만 남는다.

### 칸을 나눠 쓰면 첫 회차가 틀린다

증명에서 힘을 쓴 줄은 2번이다. 칸 하나에 쓰는 이가 하나라는 조건이다. 층마다 cache를 하나만 두면 칸이 $(l,i)$가 되고, 한 token이 같은 칸에 $R$번 쓴다. 남는 것은 마지막 회차의 값이다.

```mermaid
sequenceDiagram
  participant P as token 1 (prefill)
  participant C as 층 l의 token 1 칸
  participant D as token 2 (decode)
  P->>C: 1회차의 K/V를 쓰고 바로 읽는다
  P->>C: 2회차의 K/V로 덮어쓰고 바로 읽는다
  D->>C: 1회차가 과거를 찾는다
  C-->>D: 2회차의 K/V를 받는다
  Note over D: 필요한 것은 1회차의 K/V였다
```

이 도식 하나면 앞서 겪은 기이한 증상이 남김없이 풀린다. 프롬프트를 한 번에 읽는 단계(prefill)에서는 1회차가 쓰고 그 자리에서 곧바로 읽은 뒤 2회차가 덮어쓰고 또 바로 읽으므로, 각 회차가 자기 자신의 올바른 과거를 본다. 첫 번째 토큰이 실험 노트와 똑같이 맞았던 까닭이다. 그러나 다음 토큰을 하나씩 뽑는 단계(decode)로 넘어가면, 과거 토큰의 칸에는 가장 마지막에 덮어쓴 **마지막 회차의 값**만 덩그러니 남아 있다. 마지막 회차 입장에서는 자기 짝이 맞지만, 그보다 앞서 도는 1회차 입장에서는 전혀 엉뚱한 미래 회차의 기억을 읽는 셈이다. 흥미롭게도 가장 먼저 계산이 틀어지는 쪽은 새로 덧붙인 둘째 회차가 아니라 원래 모델에 있던 **첫 회차**다. 둘째 회차는 비록 자기가 읽는 과거 칸은 맞더라도, 첫 회차에서 이미 오염된 은닉 상태를 건네받기 때문에 연쇄적으로 함께 무너진다.

긴 prompt를 나눠 읽는 서버에서는 첫 token도 안전하지 않다. 둘째 조각의 첫 회차가 첫 조각의 마지막 회차를 읽기 때문이다. 시험 문장이 짧아서 한 번에 읽혔다면 이 오류는 시험에서 보이지 않는다.

### 손으로 확인한다

층 하나, 수 하나짜리 모델이다. attention의 가중치는 균등하고 V는 들어온 상태 그대로라고 하자. 층은 $h_t \leftarrow h_t + \mathrm{mean}(V_1,\dots,V_t)$를 계산하고, 우리는 이 층을 두 번 지난다. token 두 개의 embedding은 1과 3이다.

token 1은 어떻게 읽어도 같다. 1회차에서 V로 1을 쓰고 $1+1=2$, 2회차에서 V로 2를 쓰고 $2+2=4$가 된다. 차이는 token 2에서 난다.

| 읽는 방법 | 1회차가 본 $V_1$ | 1회차 출력 | 2회차가 본 $V_1$ | 2회차 출력 |
|---|---:|---|---:|---|
| 한 번에 | 1 | $3+(1+3)/2=5$ | 2 | $5+(2+5)/2=8.5$ |
| 하나씩, 방문별 칸 | 1 | $5$ | 2 | $8.5$ |
| 하나씩, 공유 칸 | 2 | $3+(2+3)/2=5.5$ | 2 | $5.5+(2+5.5)/2=9.25$ |

공유 칸의 2회차는 맞는 값 2를 읽었는데도 답이 8.8% 틀렸다. 1회차에서 넘어온 5.5가 이미 틀렸기 때문이다. 세 번 지나게 하면 틀린 칸을 읽는 회차가 둘로 늘어 14.75여야 할 답이 19.625가 된다. 오차는 33%다.

### 실제 모델에서 잰 크기

부속 기록은 Gemma-4-E4B-it(BF16, A100 40GB)에서 두 방식을 같은 기준으로 쟀다. 문항 4개의 세 지점에서 두 출구 84곳의 값을 한 번에 읽은 계산과 비교한 상대 오차의 평균이다.

| 반복 | 방문별 KV (vLLM / SGLang) | 공유 KV (vLLM / SGLang) |
|---|---|---|
| 없음(바닥) | 0.9% / 0.9% | 해당 없음 |
| $[12,16)$ 두 번 | 1.5% / 1.6% | 31% / 31% |
| $[4,8)$ 세 번, 섞기 0.25 | 1.0% / 1.0% | 33% / 33% |
| $[22,24)$ 세 번, 섞기 0.25 | 1.7% / 1.7% | 29% / 30% |
| $[20,28)$ 두 번, 섞기 0.25 | 1.1% / 1.1% | 38% / 37% |
| $[6,9)$ 두 번과 $[22,26)$ 두 번(뒤 구간만 섞기 0.5) | 2.4% / 2.1% | 50% / 51% |

출처: 서빙 논문의 부속 기록 `loop_port` 2.1절 표의 일부를 다시 배열함. CC BY 4.0. "섞기"는 추가 회차의 결과를 첫 회차와 섞는 비율이고 82.8절에서 설명한다.

논문 본문은 방문별 KV의 오차를 1.0%에서 2.4%, 공유 KV의 오차를 29.4%에서 51.0%로 적는다(§4.3, 표 5). livectl에는 이 오류를 일부러 재현하는 [시험 전용 스위치](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/loops.py#L269-L271)가 있다. 결과를 내는 실행에는 쓰지 않는다.

방문별 KV의 오차도 반복 없는 모델의 0.9%보다는 조금 크다. 지나는 층이 늘어 반올림이 더 쌓인 것으로 볼 수 있지만, 부속 기록은 그 해석을 따로 검증하지 않았다고 밝힌다.

## 82.5 회차마다 KV를 두면 메모리는 얼마인가

### 점유, 예약, 복제

[33장](33-kv-tensor-shape-byte-calculation.md)의 곱셈에서 층 하나, token 하나의 몫이 82.3절의 $m_l$이다. K와 V 두 벌, 저장하는 head 수, head 폭, 원소의 바이트를 곱한 값이다. Gemma-4-E4B-it의 BF16에서 논문이 적은 값은 셋이다.

- 국소 attention 층: 2 KiB
- 전역 attention 층(5, 11, 17, 23번): 4 KiB
- 24~41번 층: 0

마지막 줄은 이 모델의 구조에서 온다. 24번부터는 자기 K/V를 만들지 않고 앞쪽 층의 것을 읽는다. vLLM의 Gemma 4 구현도 이런 층에 [같은 종류의 마지막 원본 층](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/gemma4.py#L531-L552)을 짝지어 둔다. 그래서 24번 이후만 되풀이하면 회차를 늘려도 새 KV가 없다.

추가 방문 가운데 자기 K/V를 만드는 것들의 집합을 $E$라 하자. 첫 회차는 엔진의 원래 cache를 쓰므로 $E$에는 $r\ge1$인 방문만 들어간다. 같은 $E$를 두고 "메모리를 얼마나 쓰는가"에 세 가지로 답할 수 있다.

$$
\text{점유}=\Big\lceil \frac{T}{q}\Big\rceil q\sum_{(l,r)\in E} m_l,\qquad
\text{예약}=P\sum_{(l,r)\in E} m_l,\qquad
\text{복제}=\sum_{(l,r)\in E} \big(\text{층 } l\text{의 cache 전체}\big)
$$

$q$는 블록 하나의 token 수(128), $P$는 따로 둔 풀이 담을 수 있는 token 수(기본 65,536)다. 점유는 요청 하나가 실제로 잡은 칸, 예약은 GPU에서 미리 떼어 둔 양, 복제는 엔진의 cache를 방문마다 통째로 한 벌 더 만들 때의 양이다. graph를 끈 eager 모드에서 livectl이 쓰는 방식이 복제다. [33.8절](33-kv-tensor-shape-byte-calculation.md)의 allocated와 reserved를 나누던 일과 같다.

100 token짜리 요청으로 계산한다. $\lceil100/128\rceil=1$이므로 블록 하나, 128칸이다.

| 반복 | $E$의 층 | $\sum m_l$ | 점유 | 예약 |
|---|---|---:|---:|---:|
| $[12,16)$ 두 번 | 12, 13, 14, 15 | 8 KiB | 1 MiB | 512 MiB |
| $[20,28)$ 두 번 | 20, 21, 22, 23 | 10 KiB | 1.25 MiB | 640 MiB |
| $[24,30)$ 두 번 | 없음 | 0 | 0 | 0 |

둘째 줄은 8개 층을 되풀이하지만 뒤의 네 층은 K/V를 만들지 않는다. 앞의 네 층 가운데 23번만 전역이므로 $2+2+2+4=10$이다. 1 MiB, 512 MiB, 640 MiB는 논문과 부속 기록의 값과 같고, 1.25 MiB는 이 책의 계산이다.

논문은 $[12,16)$ 두 번을 복제 방식으로 돌리면 약 7 GiB라고 적고, 1 MiB가 7,000배 넘게 작다고 한다. 이 비율은 점유와 복제를 나눈 것이다. GPU에서 떼어 두는 양끼리 비교하면 512 MiB 대 약 7 GiB, 14배다. 둘 다 셈은 맞지만 GPU에 무엇이 들어가는지를 정하는 것은 뒤쪽이다. 반복 프로필이 등록되어 있는 동안에는 요청이 하나도 없어도 풀이 512 MiB를 잡고 있다.

### 두 숫자가 서로 맞지 않을 때

논문에는 복제의 크기를 말하는 수가 두 개 있다(§2.5). 방문 하나에 약 1.8 GiB(전역 층은 3.6 GiB)라는 수와, 80GB GPU의 기본 설정에서 시동 시험만으로 25.5 GiB가 필요해 서버가 뜨지 않았다는 수다. 나란히 놓으면 이상하다. 시동 시험의 반복은 [1번과 2번 층을 한 번 더 지나는 것](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L1379-L1383)뿐이고 두 층 모두 국소 attention이다. 논문이 쓴 v0.4.0의 코드도 같다. 방문이 둘이니 1.8 GiB씩이면 3.6 GiB여야 한다. 25.5 GiB라면 방문 하나가 12.75 GiB다.

앞의 수는 어디서 왔을까. vLLM이 보고한 KV 용량은 918,934 token이다. 여기에 2 KiB를 곱하면 1.75 GiB, 4 KiB를 곱하면 3.51 GiB다. 용량에 token당 바이트를 곱한 값이라고 보면 맞는다.

뒤의 큰 숫자는 vLLM이 물리 메모리를 겹쳐 쓰는 배치 구조에서 나온다. 이 모델에서 스스로 K/V를 만드는 층은 전역 어텐션 4개와 국소 어텐션 20개다. vLLM은 이 층들을 [네 층짜리 묶음으로 나누고](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/kv_cache_planning.py#L371-L412), 모든 묶음을 [같은 물리 메모리 공간 위에 겹쳐 놓는다](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/kv_cache_planning.py#L544-L553). 어느 메모리 블록을 어느 층 묶음이 실제로 쓸지는 실행 도중에 동적으로 배정한다. 그래서 겉보기에는 '층 하나의 캐시 텐서'처럼 보여도, 실제로는 자기 몫만이 아니라 전체 메모리 풀의 4분의 1을 넓게 비추는 창문(view, 실제 데이터를 새로 복사하지 않고 넓은 원본 메모리의 일부를 가리키는 텐서 껍데기)이다. livectl의 문서도 [그 사실을 분명히 적는다](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/README.md#L386-L388). 똑같은 모양의 빈 텐서를 만드는 복제(`zeros_like`)는 이 창문이 비추는 덩치 전체를 통째로 새로 찍어 낸다. 전체 KV 풀이 51 GiB 안팎이면 그 4분의 1은 12.75 GiB이고, 시동 시험에서 두 층을 복제하니 정확히 25.5 GiB가 된다. 전체 용량 918,934 토큰에 24개 층의 합 56 KiB를 곱한 49 GiB와도 잘 들어맞는다.

정리하면 1.8 GiB는 그 방문에 필요한 칸의 값이고, `zeros_like`가 실제로 요구하는 양은 view의 크기다. 뒤쪽 셈법이면 $[12,16)$ 두 번의 복제는 7 GiB가 아니라 51 GiB쯤 된다. 이것은 코드와 논문의 수를 맞춰 본 이 책의 계산이며 GPU에서 재지 않았다. 자기 서버에서는 [상태 응답의 `kv_bytes_per_layer_visit`](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/loops.py#L362-L371)로 확인한다. 어느 쪽이든 결론은 같다. 복제는 요청의 길이가 아니라 서버의 크기를 따라 커진다.

## 82.6 녹화된 graph에 회차를 끼워 넣을 수 없는 까닭

메모리를 풀었다고 하자. 그다음 떠오르는 생각은 [43장](43-barrier-stream-event-cuda-graph.md)의 녹화를 고쳐 쓰는 것이다. 층마다 녹화가 따로 있다면 20번부터 27번까지의 조각을 두 번 재생하면 된다. 그런데 vLLM의 조각은 층에서 잘리지 않는다.

vLLM은 모델을 컴파일할 때 [attention 연산의 목록](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/compilation.py#L969-L973)을 [기본 절단점으로 삼고](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/compilation.py#L1348-L1357), 그 연산을 만날 때마다 [새 조각을 시작한다](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/compilation/backends.py#L562-L575). attention만 홀로 떨어지고, 나머지 조각은 앞 층의 attention 뒤 절반과 다음 층의 attention 앞 절반을 한 덩어리로 갖는다.

```mermaid
flowchart TB
  A["조각: 19번 층의 뒤 절반 + 20번 층의 앞 절반"] --> B["20번 층 attention"]
  B --> C["조각: 20번 층의 뒤 절반 + 21번 층의 앞 절반"]
  C --> D["… 21~27번 층 …"]
  D --> E["조각: 27번 층의 뒤 절반 + 28번 층의 앞 절반"]
  E --> F["28번 층 attention"]
  E -. "돌아가고 싶은 길: 27번 층의 끝에서 20번 층의 처음으로" .-> A
```

점선의 양 끝이 모두 조각의 한가운데다. 27번 층의 끝에서 멈추는 조각이 없고 20번 층의 처음에서 시작하는 조각도 없다. decode에서 흔히 쓰는 녹화는 이 조각들 전체를 한 번 더 감싼 큰 graph 하나이므로 돌아갈 자리는 더욱 없다.

층의 경계마다 절단점을 더하면 될까. 조각의 수가 두 배가 되고, 전에는 한 커널로 융합되던 연산이 갈라진다. 융합이 달라지면 중간값을 BF16으로 반올림하는 자리가 달라진다. 반복하지 않는 요청의 출력까지 끝자리가 바뀐다는 뜻이다.

KV도 비슷한 벽에 부딪힌다. vLLM에는 층마다 다른 cache를 묶음으로 관리하는 기능이 있으니 추가 회차를 묶음 하나로 등록하면 될 것 같다. 그러나 할당 함수는 요청 하나가 자랄 때마다 [모든 묶음에서 블록을 받는다](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/kv_cache_coordinator.py#L301-L310). 반복하지 않는 요청도 쓰지 않을 블록을 하나씩 받아 가고, 서버가 담을 수 있는 요청의 수가 줄어든다.

두 벽의 공통점은 한 사람의 선택이 모두의 녹화와 모두의 메모리를 바꾼다는 것이다. 해법은 본 계산을 건드리지 않는 쪽에서 나온다.

## 82.7 본 계산은 그대로 두고 반복 요청만 다시 계산한다

### 네 단계

```mermaid
flowchart TB
  X["batch: 일반 가, 반복 나, 일반 다"] --> M["1 녹화된 본 계산: 모든 행, 층마다 한 번"]
  M --> G["2 반복 요청의 행만 모은다: 일정이 같은 것끼리"]
  G --> S["3 하위 batch: 층 전체를 반복 일정대로 다시 계산"]
  P[("추가 회차의 KV 풀")] <--> S
  S --> Y["4 반복 행의 결과만 바꿔 넣는다"]
  M -- "일반 행은 그대로" --> Y
  Y --> Z["표본추출: batch 전체가 함께"]
```

1. vLLM이 녹화한 순전파를 batch 전체에 돌린다. 반복 요청의 행도 들어 있지만 그 결과는 버릴 것이다.
2. 표본추출 직전에 반복 요청의 행만 모은다. 일정이 서로 다르면 따로 묶는다. 남의 일정 때문에 필요 없는 방문을 계산하는 요청이 없게 하려는 것이다.
3. 모은 행을 vLLM의 컴파일하지 않은 forward로 처음부터 다시 계산한다. 첫 회차는 엔진의 원래 KV 칸을 쓰고, 추가 회차는 따로 둔 풀의 칸을 쓴다.
4. 반복 요청의 행에만 새 결과를 넣고 표본추출로 넘긴다.

논문은 3번을 맡는 부분을 `SubRunner`, 풀을 `LoopPool`이라 부른다. 풀은 엔진의 KV 예산 밖, GPU에 남겨 둔 여유에서 떼어 낸다. 요청은 길이에 필요한 만큼만 블록을 빌리고 끝나면 돌려준다.

### 버릴 결과가 남기는 흔적

1번에서 버린 것은 반복 요청의 출력만이 아니다. 본 계산은 그 요청의 KV 칸에도 이번 token의 K/V를 썼다. 반복하지 않은 계산이 만든 값이라 반복 요청에게는 틀린 값이다. 그래서 3번은 반복 구간만이 아니라 **모든 층**의 K/V를 자기 행에 다시 쓴다. 이 덮어쓰기를 빼먹으면 이번 token은 맞고 다음 token부터 틀린다. 82.4절에서 본 것과 증상이 같은 다른 오류다. 82.14절의 실습에서 일부러 빼 본다.

### 명제 5와 증명

서빙 논문의 명제 5는 이 구조가 일반 요청에게 무엇을 보장하는지 적는다. batch의 입력을 $X$, 본 계산의 출력을 $M(X)$, 하위 batch의 출력을 $S$라 하고, 최종 출력을 다음처럼 정한다.

$$
Y_b=\begin{cases}S_b & b\text{가 반복 행이면}\\ M_b(X) & \text{아니면}\end{cases}
$$

(i) 일반 행은 함께 탄 반복 일정과 무관하게 비트까지 같다. 일반 행이면 정의에 따라 $Y_b=M_b(X)$다. $S$는 $M$이 끝난 뒤에 계산되므로 이번 단계의 $M_b(X)$에 영향을 줄 수 없다.

논문의 증명은 여기서 끝나지만, 생성은 여러 단계다. 다음 단계의 $M$은 KV cache도 읽는다. 그래서 조건 하나를 더 확인해야 한다. 하위 batch가 쓰는 칸은 반복 요청 자신의 원래 칸과 풀의 칸뿐이고, 일반 요청의 칸에는 쓰지 않는다. 이 조건이 있으면 일반 행의 다음 단계 입력도 같고, 단계를 따라 귀납하면 생성 전체가 같다.

(ii) prompt의 점수로 반복을 정하는 요청은, 켜지지 않으면 prefill 뒤에 일반 행으로 돌아간다. 반복이 남아 있지 않으면 하위 batch에 들어갈 조건이 거짓이 되기 때문이다.

(iii) 풀의 할당과 반납은 엔진의 KV 용량을 바꾸지 않는다. 엔진의 용량과 풀은 서로 다른 메모리이고, 할당과 반납은 풀의 장부만 고친다. 한 요청의 반납은 다른 요청의 장부를 건드리지 않는다. 또 반복 중인 token 수가 엔진의 용량보다 적으면, 풀에서 쓰는 칸은 전체를 복제할 때보다 적다.

Lean으로 검증된 것은 이 정의에서 나오는 등식과 부등식이다. 배선이 정말 정의대로인지, 하위 batch가 남의 칸에 쓰지 않는지는 비트 비교로 따로 확인해야 한다. (iii)의 부등식도 점유에 대한 말이지 예약에 대한 말이 아니다.

### 명제가 말하지 않는 것: 기다림

명제 5에는 시각이 없다. vLLM은 한 단계의 모든 요청을 함께 표본추출한다. 반복 요청이 하나라도 있으면 하위 batch가 끝날 때까지 표본추출이 시작되지 않는다.

| 한 단계에 함께 있는 것 | 일반 요청의 token당 시간 |
|---|---:|
| 일반 요청 혼자 | 8.53 ms |
| 일반 요청 4개와 함께 | 8.88 ms |
| 반복 요청 1개와 함께 | 19.5 ms |
| 반복 요청 4개와 함께 | 20.5 ms |

출처: 서빙 논문 표 7, §5와 부속 기록 `graph_loop` 5절의 일부를 다시 배열함. CC BY 4.0. A100 80GB, vLLM 0.35.0, 문항 4개의 중앙값이고 구간은 보고되지 않았다.

일반 요청의 계산과 KV는 늘지 않았지만 사용자가 느끼는 속도는 절반 아래로 떨어진다. 논문이 이 방식을 부르는 이름에는 비용이 0이라는 뜻이 들어 있다. 정확히 옮기면 "반복하지 않는 요청에 추가 계산과 KV를 지우지 않는다. 다만 같은 단계에서는 기다린다"이다.

기다림은 두 경우에 더 커진다. 일정이 다른 반복이 섞이면 일정의 수만큼 하위 batch가 차례로 돈다. 그리고 반복에 감시기나 조향, token별 규칙이 붙으면 하위 batch를 녹화하지 못해 한 단계가 80~90 ms가 된다(논문 §5). 같은 관문을 지나므로 함께 탄 일반 요청도 그만큼 기다린다고 보아야 한다. 다만 이 경우의 일반 요청 지연은 따로 보고되지 않았다.

### 한 단계의 시간을 나눠 본다

반복 요청의 token당 시간은 세 일정에서 19.6, 20.3, 19.9 ms다. 추가 방문은 각각 4, 8, 6번이다. 세 점은 $18.9+0.175\times(\text{추가 방문 수})$에 거의 놓인다. 18.9 ms에서 본 계산 8.5 ms를 빼면 10.4 ms가 남는다. 하위 batch가 42개 층을 처음부터 한 번 더 지나는 시간이다(이 책의 계산이며, 점이 셋뿐이라 어림이다).

장부로 읽으면 반복의 값은 대부분 되풀이한 층이 아니라 **한 번 더 돈 본체**에서 나온다. 구간을 8개 층에서 4개로 줄여도 0.7 ms만 준다. 구간 앞까지의 결과를 본 계산에서 가져오면 아낄 수 있겠지만, 그러려면 녹화에 연산을 넣어야 한다. 부속 기록은 그래서 하지 않았다고 적는다.

## 82.8 그 일은 실제 코드의 어느 줄인가

| 일 | livectl 고정 commit |
|---|---|
| 회차마다 cache를 마련한다. 원본 층만 센다 | [`acquire` L307-L318](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/loops.py#L307-L318) |
| 추가 회차를 돌고, 반복 행에만 결과를 넣는다 | [`_run_block` L549-L576](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/loops.py#L549-L576) |
| eager 방식: 층의 cache를 통째로 복제하고 갈아 끼운다 | [`layers.py` L97-L113](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/vllm/livectl_vllm/layers.py#L97-L113) |
| 블록 풀의 할당과 반납 | [`LoopPool` L60-L92](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/vllm/livectl_vllm/subrun.py#L60-L92) |
| 한 층을 부르는 동안만 블록표를 풀의 것으로 바꾼다 | [`bind` L161-L182](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/vllm/livectl_vllm/subrun.py#L161-L182) |
| 표본추출 직전에 하위 batch를 부른다 | [`sample` L185-L193](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/vllm/livectl_vllm/patches.py#L185-L193) |
| 일정별로 묶고, 반복이 없어진 요청을 내보낸다 | [`sub_run` L576-L614](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L576-L614) |
| 컴파일을 건너뛰고 모델의 forward를 부른다 | [`_forward` L342-L371](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/vllm/livectl_vllm/subrun.py#L342-L371) |
| 반복 행의 마지막 은닉 상태를 바꿔 넣는다 | [`_group` L549-L553](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/vllm/livectl_vllm/subrun.py#L549-L553) |

### 블록표를 바꾸면 attention은 다른 공책을 본다

어텐션 커널은 "과거 몇 번째 토큰의 K/V 기억이 물리 메모리의 어느 블록에 들어 있는가"를 이정표인 [블록표(block table)](34-paged-kv-block-table.md)를 보고 찾아간다. 추가 회차를 계산할 때 livectl은 복잡한 CUDA 어텐션 커널을 한 줄도 고치지 않는다. 그 대신 해당 층을 호출하는 잠깐 동안만 층에 건네주는 세 가지 준비물—캐시 텐서, 블록표, 그리고 새 값을 적을 위치(slot mapping)—을 별도 풀(LoopPool)의 것으로 살짝 바꿔치기했다가 계산이 끝나자마자 원래대로 되돌려 놓는다. 똑같은 계산 커널과 똑같은 가중치를 쓰면서 옆에 놓인 '두 번째 공책'만 펼쳐 주는 셈이다.

논문 본문은 하위 batch의 logits를 바꿔 넣는다고 적는다. 고정 commit의 vLLM 쪽은 logits를 만들기 직전의 은닉 상태를 바꾼다. 출력층은 행마다 따로 계산하므로 명제의 내용은 같다. SGLang은 녹화 안에서 logits까지 계산하므로 logits를 바꾼다.

### 하위 batch에도 작은 녹화가 있다

하위 batch를 매번 eager로 돌리면 느리다. 그래서 일정이 고정된 반복의 decode 단계는 [그 일정만의 작은 CUDA graph](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/vllm/livectl_vllm/subrun.py#L394-L414)로 녹화한다. 같은 일정을 두 번째 볼 때 녹화하고 그 뒤로 재생한다. 조건은 셋이다. 모든 행이 token을 하나씩 내고, 한 묶음의 요청이 8개 이하이고(`LIVECTL_SUB_GRAPH_ROWS`), 감시기나 조향이나 token별 규칙이 없어야 한다.

하위 batch는 vLLM이 컴파일하지 않을 때 고르는 커널을 쓴다. eager 서버와 비트까지 같게 하려는 선택이다. 그 대가로 녹화된 본 계산과는 끝자리가 다르다. prompt 점수로 반복을 정하는 요청이 켜지지 않으면 prefill은 하위 batch에서, 나머지는 본 계산에서 하게 된다. 논문의 12건은 글이 모두 같았지만, 부속 기록에 따르면 비트까지 같은 것은 없었다. "글이 같다"와 "비트가 같다"를 나눠 적어야 하는 예다.

### 덮어쓰지 않고 섞기

추가 회차의 결과로 상태를 덮어쓰는 대신 첫 회차의 결과와 [섞을 수도 있다](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/loops.py#L545-L563). 섞는 비율 `mhc_beta`를 $\beta$라 하면 $x\leftarrow(1-\beta)\,x_{\text{첫 회차}}+\beta\,x$다. 섞는 것은 은닉 상태이므로 KV의 가짓수는 그대로다. 첫 회차가 더한 양을 키우거나 뾰족하게 만드는 [선명화](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/loops.py#L139-L151)도 있다. 그 식과 효과는 [2권 36장](/books/volume-2/chapters/36-attention-damping-and-recurrent-depth/)에서 다룬다.

### SGLang은 풀을 따로 두지 않는다

논문을 쓴 시점(v0.4.0)에는 graph 모드의 층 반복이 vLLM에만 있었고, SGLang은 eager로만 돌렸다. 고정 commit에는 SGLang의 graph 모드도 들어 있다. 이것은 논문 뒤의 변화이고 결과도 [저장소 문서](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/README.md#L314-L344)에만 있다. 같은 README의 [기능표](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/README.md#L103-L109)는 아직 SGLang에서 안 된다고 적고 있으니, 문서만 읽지 말고 코드와 함께 확인한다.

두 엔진은 추가 KV를 두는 곳이 다르다. SGLang 쪽은 별도의 풀 없이 [SGLang 자신의 KV 풀에서 token 칸을 빌린다](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/sglang/livectl_sglang/subrun.py#L101-L157). 시동할 때 보고하는 용량은 플러그인이 없을 때와 같다. 하지만 반복 요청이 도는 동안에는 그 칸만큼 남의 몫이 준다. 명제 5(iii)의 가정, 곧 풀이 엔진의 용량과 떨어져 있다는 조건이 여기서는 성립하지 않는다. 보고된 용량이 같다는 관측만으로 같은 보장을 옮겨 오면 안 된다.

SGLang 1.0.1에는 서버 전체에 거는 자체 반복 기능도 있다. livectl의 문서는 그 기능이 [층마다 KV를 하나만 두고 회차가 덮어쓰며, Gemma 4에는 쓸 수 없다](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/compat.md#L267-L269)고 적는다. 이 책은 그 경로를 확인하지 않았다. 이름이 비슷한 기능이 둘이면 회차의 K/V를 어떻게 두는지부터 비교한다.

## 82.9 언제 반복할지 정하는 세 방법

| 방법 | 언제 정하는가 | 추가 회차를 계산하는 때 | 하위 batch를 떠나는가 |
|---|---|---|---|
| 고정(`layer_loops`, `lc_loops`) | 요청이 들어올 때 | 항상 | 아니다 |
| prompt로 한 번(`adaptive_loops`) | prompt를 읽은 직후의 탐침값 | 켜진 요청만 | 켜지지 않으면 떠난다 |
| token마다(`dynamic_loops`) | 앞 token의 탐침값 | 항상 | 아니다 |

셋째 방법은 이름만 보면 필요한 token에서만 계산할 것 같다. 실제로는 token마다 추가 회차를 모두 계산하고, 규칙은 그 결과를 **쓸지**만 정한다. 까닭은 82.4절의 증명에 있다. 어떤 token이 둘째 회차를 건너뛰면 그 token의 둘째 칸이 빈다. 나중 token이 둘째 회차를 돌려고 하면 읽을 과거에 구멍이 있다. 그러므로 token별 반복은 계산을 아끼는 장치가 아니다. 계산을 아끼려면 둘째 방법을 쓴다.

둘째 방법이 아끼는 것은 켜지지 **않은** 요청의 계산이다. 탐침이 있어야 하므로 켜진 요청의 하위 batch는 녹화되지 않고, 82.7절의 80~90 ms 쪽에 들어간다. 자주 켜지는 문턱이라면 고정 반복보다 오히려 느릴 수 있다.

조건도 있다. 켜지면 prompt 전체를 반복 일정으로 다시 계산해야 하므로, prompt가 여러 조각으로 나뉘거나 접두사 cache에서 시작하면 [거절한다](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L811-L818).

graph 모드에서는 셋째 방법의 시점이 하나로 줄어든다. 판독한 token에 바로 적용하는 `timing: same`은 [등록할 때 HTTP 400으로 거절되고](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L840-L847), 한 token 늦은 `next`만 된다. 시점의 뜻은 [81장](81-closed-loop-rules-and-streaming-moderation.md)에서 다룬다.

반복 요청은 어느 방법을 쓰든 접두사 cache를 남과 나누지 않는다. 추가 회차의 K/V가 엔진의 cache 장부 밖에 있으므로, 접두사가 적중해도 둘째 회차의 과거는 비어 있기 때문이다. livectl은 요청마다 [고유한 이름공간](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L130-L133)을 주어 적중 자체를 막는다. 긴 시스템 prompt를 공유하던 서비스라면 반복 요청은 그 부분을 매번 다시 계산한다. 이름공간의 원리는 [35장](35-prefix-sharing-hash-partial-block.md)에 있다.

## 82.10 맞는지 재는 네 가지 기준

"출력이 같다"는 말은 무엇과 비교했는지에 따라 잡는 오류가 다르다.

| 비교하는 두 실행 | 잡아내는 오류 | 놓치는 오류 |
|---|---|---|
| 한 번에 읽기와 하나씩 읽기 | KV 칸의 혼선, 덮어쓰기 누락 | 두 경로가 함께 틀린 식 |
| 일반 행: 플러그인 없는 서버의 같은 batch | 남의 요청이 오염되는 것 | 기다림, 용량 감소 |
| graph 모드와 eager 모드 | 행을 모으고 되돌리는 배선 | 두 모드가 함께 쓰는 제어 코드의 오류 |
| 따로 만든 구현 | 순서와 의미를 잘못 옮긴 것 | 반올림보다 작은 차이 |

셋째 줄을 주의한다. 논문의 80/80 비트 일치는 graph 모드와 eager 모드의 비교다. 둘은 같은 제어 코드를 쓰므로 제어 코드가 틀렸다면 둘 다 똑같이 틀린다. 그래서 livectl의 단위 시험은 방문마다 새 cache를 쓰는 [독립 참조 구현](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/tests/test_core_unit.py#L144-L195)을 따로 두고, 실제 모델에서는 논문의 탐색 엔진인 mlxcel 분기와 비교한다.

둘째 줄에는 함정이 있다. HTTP로 동시에 보낸 요청은 도착한 순간에 따라 batch의 구성이 달라지고, 구성이 달라지면 반복이 없어도 끝자리가 달라진다. 부속 기록은 플러그인 없는 서버끼리도 같지 않았다고 적는다. 그래서 요청 구성을 고정한 오프라인 batch로 비교했다. 대조군이 스스로와도 다르면 그 시험으로는 아무것도 말할 수 없다.

속도도 두 가지를 따로 잰다. 반복 요청의 token당 시간, 그리고 **함께 탄 일반 요청**의 token당 시간이다. 앞의 것만 보고하면 비용을 치르는 사람이 표에서 빠진다.

## 82.11 논문이 보고한 결과와 말할 수 있는 범위

조건은 Gemma-4-E4B-it BF16, A100 80GB 한 장, vLLM 0.35.0, livectl v0.4.0, `LIVECTL_GRAPH_LEVEL=off`다. 이 값은 무엇을 녹화에 넣을지 정하는 수준이고, `off`면 계측 연산을 녹화하지 않는다([80장](80-in-graph-fixed-buffer-instrumentation.md)의 80.10절). 다른 조건은 칸에 적었다.

| 질문 | 결과 | 비교 대상 | 말할 수 있는 것 |
|---|---|---|---|
| 혼자 도는 일반 요청이 바뀌는가 | 24/24 요청, 1,536/1,536 단계 비트 동일. 8.534 대 8.525 ms/token | 플러그인 없는 vLLM | 출력은 같고 속도 차이는 0.1%다 |
| 섞인 batch의 일반 행은 | 8/8 비트 동일, 두 번 반복 | 모두 일반인 같은 batch | 여섯 가지 반복 일정이 일반 행을 바꾸지 않았다 |
| KV 용량이 줄어드는가 | 918,934 token 그대로 | 플러그인 없는 vLLM | `off`에서 그대로다. `probe` 917,790, `steer` 914,928은 녹화한 계측 연산의 몫이다 |
| 반복 요청이 맞는가 | 80/80 요청, 2,560/2,560 단계 비트 동일 | eager 모드의 livectl | 배선이 맞다. 반복의 의미는 다른 시험이 맡는다 |
| 얼마나 빠른가 | 19.6 / 20.3 / 19.9 ms/token | eager 75.0 / 80.6 / 76.0 | 3.8~4.0배 빠르다. 혼자 도는 일반 요청보다는 최대 2.4배 느리다 |
| 나눠 읽은 긴 prompt는 | 2,802 token에서 1위 token 4/4 일치, 로그확률 차 0.25 이하 | 한 번에 읽기 | 반복 없는 모델의 차 0.37 안이다. 24번 층을 걸치는 구간은 뺀 값이다 |
| 풀이 넘치면 | 긴 요청 16개 중 8개는 오류, 일반 4/4 정상 | 풀을 2,048 token으로 줄임 | 넘친 요청만 실패한다 |

출처: 서빙 논문 표 7과 §4.4의 일부를 다시 배열함. CC BY 4.0. 세 속도는 차례로 $[12,16)$, $[20,28)$, $[24,30)$을 두 번 지난 값이다.

마지막에서 둘째 줄의 단서는 중요하다. 부속 기록에 따르면 $[20,28)$에서는 차가 0.85까지 벌어졌다. 기록은 이 반복이 분포 자체를 망가뜨린 탓으로 설명한다. 분포가 평평해지면 같은 반올림도 로그확률을 더 크게 흔들 수 있지만, 그 설명을 따로 확인한 시험은 기록에 없다.

확인되지 않은 것도 적는다. GPU 여러 장, 메모리가 모자라 요청을 내렸다가 다시 계산하는 선점, 이미지가 섞인 입력에서의 반복은 시험하지 않았다. 파이프라인 병렬에서는 아예 거절한다. 모델은 하나뿐이다.

## 82.12 실패 장면과 반증

| 증상 | 그럴듯한 오해 | 최초 분기 | 반증하는 시험 |
|---|---|---|---|
| 첫 token은 맞고 둘째부터 어긋난다 | 반복이 모델을 망가뜨렸다 | 둘째 token, 구간 첫 층의 1회차가 읽은 K/V | 같은 token열을 한 번에 읽혀 비교한다. 다르면 KV이고, 같으면 모델이다 |
| 칸을 나눴는데도 둘째 token부터 어긋난다 | 풀의 블록표가 틀렸다 | 구간 바로 뒤의 층이 읽은 과거. 본 계산이 쓴 K/V를 하위 batch가 덮지 않았다 | 단계가 끝난 뒤 반복 행의 구간 뒤 K/V를 한 번에 읽은 것과 비교한다 |
| 긴 prompt에서만 틀린다 | 문맥이 길어서 모델이 약해졌다 | 둘째 prefill 조각의 1회차 | 조각 크기를 prompt보다 크게 하고 다시 잰다 |
| 일반 요청이 갑자기 두 배 느리다 | GPU가 과열되었다 | 같은 단계에 반복 요청이 들어온 시각 | 단계마다 하위 batch의 행 수를 기록해 느린 단계와 겹쳐 본다 |
| 반복 요청만 오류로 끝난다 | 서버가 불안정하다 | 풀의 빈 블록이 0이 된 단계 | `LIVECTL_LOOP_POOL_TOKENS`를 두 배로 하고 같은 부하를 준다 |
| 특정 구간의 반복만 다른 엔진과 다르다 | 엔진의 반올림 차이다 | 아래에서 설명한다 | 구간을 24번 앞과 뒤로 나눠 각각 비교한다 |

마지막 줄은 실제로 있었던 일이다. 논문은 같은 반복 후보들을 세 엔진에서 점수 매겨 비교했다. mlxcel과 다른 엔진의 상관은 0.9942였다. 높은 수라서 반올림 차이로 넘기기 쉽다. 그런데 반복 지정을 하나씩 떼어 비교하자, 문항 8개에서 첫 token의 1위가 하나도 맞지 않는 지정이 셋 있었다. 셋 모두 24번 층을 걸치고 있었다(부속 기록 `loop_port` 3.3절).

원인은 prefill을 빠르게 하는 최적화였다. 이 모델의 24번 이후 층은 K/V를 만들지 않는다. 따라서 보통의 prefill에서는 24번에 들어가는 순간 마지막 token의 행만 남겨도 다음 token을 낼 수 있다. mlxcel은 그렇게 나머지 행을 잘라 냈다. 반복이 없으면 옳은 최적화다. 반복이 $[20,28)$이면 27번 다음에 20번으로 돌아오는데, 20번부터 23번까지는 K/V를 만드는 층이다. 이미 한 행만 남았으므로 prompt의 다른 token들은 둘째 회차의 K/V를 갖지 못한다. 반복이 켜져 있을 때 자르기를 끄자 상관이 0.9998~0.9999로 올랐다(§4.3).

이 최적화가 기대던 가정은 "24번 이후에는 K/V를 만드는 층이 없다"였다. 층 번호로는 언제나 참이지만 방문 순서로는 거짓이 될 수 있다. 다음 층을 $l+1$로 계산하는 코드는 모두 같은 위험이 있다. livectl의 문서는 층의 끝과 다음 층의 norm을 [한 커널로 합친 경로](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/compat.md#L252-L263)를 같은 종류의 예로 든다.

운영에서 막을 것도 있다. `lc_loops`는 등록된 프로필이 없어도 [요청 본문에서 바로 반복을 켠다](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/README.md#L220). 한 사람이 켠 반복은 같은 단계의 모두를 늦춘다. 외부에 여는 서버라면 앞단에서 이 필드를 허용 목록으로 거르고, 동시에 도는 반복 요청의 수를 제한한다.

## 82.13 바르게 돈 것과 좋아진 것은 다르다

지금까지의 시험은 "요청한 일정을 정확히 계산했는가"를 물었다. 그 일정이 답을 낫게 하는지는 묻지 않았다. 부속 기록에서 Gemma-4-E4B-it의 덮어쓰는 반복은 쉬운 문항 6개의 다음 token 분포를 크게 흔들었다. 앞쪽의 $[2,6)$ 하나를 빼면 KL이 구간에 따라 1.2~28 nat였다. 반복하도록 훈련되지 않은 모델에서는 정확한 구현이 정확하게 나쁜 답을 낼 수 있다.

그래서 반복을 켜기 전에 두 가지를 따로 통과시킨다. 이 장의 네 기준은 구현을, 과제별 평가와 무해한 prompt의 KL은 효과를 본다. 반복하도록 훈련된 모델과 그렇지 않은 모델의 차이, 회차 사이의 선명화가 메우는 몫은 [2권 36장](/books/volume-2/chapters/36-attention-damping-and-recurrent-depth/)이 이어받는다.

## 82.14 실습: 공책을 하나로, 둘로, 그리고 풀로

### 실습 1. 방문별 칸과 하위 batch

GPU도 모델 파일도 필요 없다. 5개 층의 작은 모델에서 $[1,3)$을 두 번 지난다. 앞의 4 token은 한 번에 읽고 뒤의 5 token은 하나씩 읽는다. 가중치가 무작위이므로 출력에 언어적인 뜻은 없다. 확인할 것은 네 가지다.

1. 공유 칸에서도 한 번에 읽으면 답이 맞는가.
2. 하나씩 읽을 때 처음 어긋나는 방문은 어디인가.
3. 하위 batch를 끼워도 일반 행의 출력과 KV가 비트까지 같은가.
4. 하위 batch가 원래 KV를 덮어쓰지 않으면 누가 틀리는가.

```python
import torch
from collections import defaultdict

torch.manual_seed(82)
torch.set_num_threads(1)
H, L, T, D = 16, 5, 9, torch.float64
PLAIN = [(l, 0) for l in range(L)]
LOOP = [(0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (3, 0), (4, 0)]      # (층, 회차): 구간 [1, 3)을 두 번

def norm(x): return x / x.pow(2).mean(-1, keepdim=True).sqrt()

class Layer(torch.nn.Module):
    def __init__(s):
        super().__init__()
        lin = lambda a, b: torch.nn.Linear(a, b, bias=False, dtype=D)
        s.q, s.k, s.v, s.o, s.up, s.down = lin(H, H), lin(H, H), lin(H, H), lin(H, H), lin(H, 32), lin(32, H)
    def forward(s, x, pos, kv):                 # x: [요청, 새 token, H], kv: [K와 V, 요청, 길이, H]
        n = norm(x)
        kv[0][:, pos], kv[1][:, pos] = s.k(n), s.v(n)                       # 이번 token의 K/V를 쓰고
        score = s.q(n) @ kv[0].transpose(1, 2) / H ** 0.5
        score = score.masked_fill(torch.arange(T) > pos[:, None], -torch.inf)
        h = x + s.o(score.softmax(-1) @ kv[1])                              # 과거까지 읽는다
        return h + s.down(torch.nn.functional.silu(s.up(norm(h))))

layers = torch.nn.ModuleList(Layer() for _ in range(L))
new_cache = lambda B: defaultdict(lambda: torch.zeros(2, B, T, H, dtype=D))
own = lambda l, r: (l, r)                       # 방문마다 자기 칸
shared = lambda l, r: (l, 0)                    # 층마다 한 칸: 나중 회차가 덮어쓴다

@torch.no_grad()
def forward(x, pos, cache, visits, key=own, trace=None):
    for l, r in visits:
        x = layers[l](x, pos, cache[key(l, r)])
        if trace is not None: trace.append(x)
    return x

def rel(a, b): return float((a - b).norm() / b.norm())
steps = [torch.arange(4)] + [torch.tensor([t]) for t in range(4, T)]        # 앞 4개는 prefill, 뒤는 decode

x, everything, visits_ref = torch.randn(1, T, H, dtype=D), torch.arange(T), []
whole = forward(x, everything, new_cache(1), LOOP, own, visits_ref)
print("1. 공유 칸도 한 번에 읽으면 같다 =", torch.equal(whole, forward(x, everything, new_cache(1), LOOP, shared)))
for name, key in (("방문별 칸", own), ("공유 칸", shared)):
    cache, err, first = new_cache(1), [], None
    for pos in steps:
        trace = []
        y = forward(x[:, pos], pos, cache, LOOP, key, trace)
        err.append(rel(y[:, -1], whole[:, pos[-1]]))
        if pos[0] == 4: first = [rel(a[:, 0], b[:, 4]) for a, b in zip(trace, visits_ref)]
    print(f"2. {name}: 모든 단계의 오차가 1e-12 미만 =", max(err) < 1e-12)
    if max(err) > 1e-12:
        print("   단계별 오차     ", " ".join(f"t={int(p[-1])}:{e:.1%}" for p, e in zip(steps, err)))
        print("   t=4의 방문별 오차", " ".join(f"{l}층{r + 1}회:{e:.1%}" for (l, r), e in zip(LOOP, first)))

def serve(x, loop_rows, writeback=True):
    main, pool, outs = new_cache(len(x)), new_cache(max(len(loop_rows), 1)), []
    for pos in steps:
        y = forward(x[:, pos], pos, main, PLAIN)                            # 녹화된 본 계산의 대역: 모든 행
        if loop_rows:
            sub = {(l, 0): main[l, 0][:, loop_rows] for l in range(L)}      # 반복 행의 원래 칸을 떼어 오고
            extra = {v: pool[v] for v in LOOP if v[1] > 0}                  # 추가 회차는 풀의 칸을 본다
            y[loop_rows] = forward(x[loop_rows][:, pos], pos, {**sub, **extra}, LOOP)
            if writeback:
                for k, kv in sub.items(): main[k][:, loop_rows] = kv        # 자기 행의 K/V를 모든 층에서 덮는다
        outs.append(y)
    return torch.cat(outs, 1), main

batch, plain, loop = torch.randn(4, T, H, dtype=D), [0, 2], [1, 3]
stock, kv_stock = serve(batch, [])
mixed, kv_mixed = serve(batch, loop)
target = forward(batch[loop], everything, new_cache(2), LOOP)
print("3. 일반 행의 출력 비트 동일 =", torch.equal(mixed[plain], stock[plain]), "| KV 비트 동일 =",
      all(torch.equal(kv_mixed[k][:, plain], kv_stock[k][:, plain]) for k in kv_stock))
print("   반복 행은 한 번에 읽은 반복 계산과 1e-12 안에서 같다 =", rel(mixed[loop], target) < 1e-12)
broken, _ = serve(batch, loop, writeback=False)
print(f"4. 원래 칸을 덮지 않으면: 반복 행의 오차 {rel(broken[loop], target):.1%}, 일반 행은 그대로 =",
      torch.equal(broken[plain], stock[plain]))
```

PyTorch 2.14.0 CPU에서 돌린 출력이다. 버전이 다르면 퍼센트의 끝자리는 달라질 수 있지만 참이어야 할 칸은 그대로여야 한다.

```text
1. 공유 칸도 한 번에 읽으면 같다 = True
2. 방문별 칸: 모든 단계의 오차가 1e-12 미만 = True
2. 공유 칸: 모든 단계의 오차가 1e-12 미만 = False
   단계별 오차      t=3:0.0% t=4:7.0% t=5:9.0% t=6:8.6% t=7:7.9% t=8:13.8%
   t=4의 방문별 오차 0층1회:0.0% 1층1회:5.6% 2층1회:8.6% 1층2회:8.4% 2층2회:7.7% 3층1회:7.5% 4층1회:7.0%
3. 일반 행의 출력 비트 동일 = True | KV 비트 동일 = True
   반복 행은 한 번에 읽은 반복 계산과 1e-12 안에서 같다 = True
4. 원래 칸을 덮지 않으면: 반복 행의 오차 4.8%, 일반 행은 그대로 = True
```

2번의 마지막 줄이 82.4절의 유도와 같은 모양이다. 0번 층은 구간 밖이라 0이고, 처음 어긋나는 곳은 1번 층의 **1회차**다. 둘째 회차에서 시작된 오류가 아니다. prefill의 마지막 자리인 t=3은 공유 칸에서도 정확하므로, 첫 token만 비교하는 시험은 이 오류를 통과시킨다.

4번은 82.7절의 덮어쓰기를 뺀 결과다. 풀은 제대로 나눴는데도 반복 행이 4.8% 틀렸다. 본 계산이 반복 없이 만든 K/V가 원래 칸에 남아 다음 단계의 과거가 되었기 때문이다. 일반 행은 이때도 비트까지 같다. 일반 행만 보는 시험은 반복 요청의 오류를 잡지 못한다.

판정이 깨지는지도 확인한다. 하위 batch를 모든 행으로 넓혀 보라. `sub`에는 `main[l, 0]`을 그대로 넘기고, 풀은 4행으로 잡고, `forward`의 결과에서만 `loop_rows`를 고른다. `sub`가 원래 tensor이므로 덮어쓰는 줄은 필요 없다. 출력은 반복 행에만 넣었는데도 3번의 두 비교가 모두 거짓이 된다. 일반 행의 K/V가 바뀌어 다음 단계에 드러난 것이다. 출력을 골라 넣는 것만으로는 82.7절에서 귀납에 쓴 조건이 지켜지지 않는다.

실제 livectl의 제어 코드로 같은 성질을 보려면 저장소의 시험을 돌린다. 엔진 없이 CPU에서 돌아간다. 이 책을 쓰면서 고정 commit에서 두 시험이 모두 통과하는 것을 확인했다.

```sh
python tests/test_core_unit.py        # 반복 지정 11가지를 독립 참조 구현과 비교, 공유 칸이 틀리는지 확인
python tests/test_subbatch_unit.py    # 반복 5개와 일반 3개를 섞은 batch
```

### 실습 2. 방문과 블록을 센다

82.5절의 표를 코드로 다시 만든다. 표준 라이브러리만 쓴다. `Pool`은 livectl의 `LoopPool`에서 장부만 남긴 축소판이다.

```python
from math import ceil

KIB, MIB = 1024, 1024 ** 2
LAYERS, FIRST_SHARED, GLOBAL = 42, 24, {5, 11, 17, 23}                      # Gemma-4-E4B-it

def kv_bytes(l):                                   # 층 l의 K/V가 token 하나에 쓰는 바이트
    return 0 if l >= FIRST_SHARED else (4 if l in GLOBAL else 2) * KIB

def extra_visits(start, end, repeats):
    return [l for _ in range(repeats - 1) for l in range(start, end)]

class Pool:                                        # 필요한 만큼만 빌리고 끝나면 돌려준다
    def __init__(s, tokens, block=128):
        s.block, s.free, s.held = block, list(range(ceil(tokens / block))), {}
    def ensure(s, req, tokens):
        have = s.held.setdefault(req, [])
        need = ceil(tokens / s.block) - len(have)
        if need > len(s.free): return False
        have += [s.free.pop() for _ in range(max(need, 0))]
        return True
    def release(s, req): s.free += s.held.pop(req, [])

print("반복        방문  새 KV 방문  점유(100 token)  예약(65,536 token)")
for a, b, r in ((12, 16, 2), (20, 28, 2), (24, 30, 2), (4, 8, 3)):
    extra = extra_visits(a, b, r)
    owners = [l for l in extra if kv_bytes(l)]
    m = sum(map(kv_bytes, owners))
    print(f"[{a},{b})x{r}".ljust(11), f"{LAYERS + len(extra):4d} {len(owners):8d}"
          f" {ceil(100 / 128) * 128 * m / MIB:13.2f} MiB {65536 * m / MIB:13.0f} MiB")

pool = Pool(tokens=2048)
served = sum(pool.ensure(r, 200) for r in range(16))
print(f"2,048 token 풀에 200 token 요청 16개: {served}개 수용, {16 - served}개 거절")
pool = Pool(tokens=2048)
for n in (100, 128, 129): pool.ensure("a", n); print(f"길이 {n}: 블록 {len(pool.held['a'])}개", end="  ")
pool.release("a")
print("| 끝난 뒤 빈 블록", len(pool.free), "/ 16")
```

```text
반복        방문  새 KV 방문  점유(100 token)  예약(65,536 token)
[12,16)x2     46        4          1.00 MiB           512 MiB
[20,28)x2     50        4          1.25 MiB           640 MiB
[24,30)x2     48        0          0.00 MiB             0 MiB
[4,8)x3       50        8          2.50 MiB          1280 MiB
2,048 token 풀에 200 token 요청 16개: 8개 수용, 8개 거절
길이 100: 블록 1개  길이 128: 블록 1개  길이 129: 블록 2개  | 끝난 뒤 빈 블록 16 / 16
```

$[4,8)$을 세 번 지나는 줄을 보자. 층은 넷인데 새 KV 방문은 여덟이다. 추가 회차가 둘이기 때문이다. 5번 층이 전역이라 합은 $(2+4+2+2)\times2=20$ KiB이고, 그래서 $[12,16)$ 두 번의 2.5배다.

2,048 token 풀에서 8개가 거절된 것은 논문의 수와 같다. 다만 그것은 요청 하나가 두 블록을 쓰는 길이를 우리가 골랐기 때문이다. 논문은 "긴 요청"의 길이를 적지 않았다. 200을 100으로 바꾸면 16개가 모두 들어간다.

## 82.15 연습문제

1. Gemma-4-E4B-it에서 $[4,8)$ 세 번과 $[20,28)$ 두 번을 함께 쓴다. 방문 수, 새 KV 방문 수, token당 추가 바이트는 얼마인가. (답의 방향: 58, 12, 30 KiB.)
2. 82.4절의 손계산에 embedding이 2인 token 3을 더하라. 한 번에 읽은 답과 공유 칸의 답은 얼마인가. 이번에는 2회차가 읽는 과거도 틀리는데 그 까닭은 무엇인가. (답의 방향: 7.667과 9.389. token 2의 2회차가 틀린 상태에서 V를 썼다.)
3. 공유 칸을 쓰는 서버에서 2,802 token prompt를 2,048 token씩 나눠 읽는다. 첫 token은 맞는가. 같은 서버가 1,000 token prompt에서는 어떤가. (답의 방향: 앞은 틀리고 뒤는 맞는다. 둘째 조각의 1회차가 읽는 칸을 생각하라.)
4. 길이가 4,000 token까지 자라는 반복 요청 8개를 동시에 받아야 한다. `LIVECTL_LOOP_POOL_TOKENS`의 최솟값과, $[20,28)$ 두 번일 때 예약되는 메모리는 얼마인가. (답의 방향: 요청마다 32블록, 모두 32,768 token, 320 MiB.)
5. 한 단계에 일정이 서로 다른 고정 반복 세 가지가 들어왔다. 82.7절의 어림식으로 이 단계의 시간을 추정하고, 함께 탄 일반 요청이 겪는 시간과 비교하라. 이 추정이 틀릴 수 있는 까닭도 적어라. (답의 방향: $8.5+3\times10.4$에 추가 방문을 더해 40 ms 남짓. 일반 요청도 같은 시간을 기다린다. 하위 batch 사이에 겹치는 준비 시간이 있을 수 있다.)
6. 어떤 최적화가 "K/V를 만드는 마지막 층을 지나면 마지막 행만 남긴다"고 한다. 이 조건을 층 번호가 아니라 방문 순서로 다시 써라. (답의 방향: 앞으로 남은 방문 가운데 K/V를 만드는 층이 하나도 없을 때.)
7. SGLang 쪽 구현에서 명제 5(iii)이 성립하지 않는다는 것을 보이는 시험을 설계하라. 시동할 때 보고된 용량을 비교하는 것으로는 왜 부족한가. (답의 방향: 풀이 거의 찬 상태에서 반복 요청의 유무만 바꾸고, 받아들여진 일반 요청의 수를 센다.)

## 82.16 다음 장으로

층을 되풀이하면 모델은 방문의 수만큼 깊어지고, KV도 방문마다 자기 칸을 가져야 한다. 칸을 나눠 쓰면 첫 token은 맞고 그다음부터 첫 회차가 틀린다. 추가 칸은 요청의 길이만큼만 쓰되, 미리 떼어 두는 양은 따로 센다. 녹화된 graph는 건드리지 않고 반복 요청의 행만 다시 계산해 바꿔 넣으면 남의 출력과 KV는 그대로다. 남의 시간은 그대로가 아니다.

지금까지는 어느 구간을 되풀이할지, 어느 방향을 읽을지가 이미 정해져 있다고 했다. 그 값을 찾으려면 수십 번 고쳐 돌려야 하고, 그때마다 서버를 내릴 수는 없다. [83장](83-live-prototyping-and-idle-slot-adaptation.md)은 살아 있는 서버에서 찾고 바꾸는 방법을 다룬다.
