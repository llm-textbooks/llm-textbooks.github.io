# 80장. 녹화된 forward 안에 남겨 둔 다섯 칸

> **이 장의 킥** — CUDA 그래프 재생 중에는 파이썬 갈고리 함수가 아예 불리지 않고도 태연하게 `HTTP 200`이 떨어진다. 속도를 6–7배 갉아먹지 않고 실시간 감시와 조향을 살리는 유일한 길은, 조건문과 반복문을 없애고 요청별 차이를 **고정 주소 버퍼 다섯 칸의 내용물**로 바꿔 녹화본 안쪽에 심어 두는 것이다.
>
> - **왜 읽는가:** 운영 서버에 PyTorch `forward_hook`을 달았더니 에러 한 줄 없이 감시 기록이 0건으로 비어 있거나, 반대로 그래프를 껐다가 처리량이 폭락하는 딜레마를 해결하고, "프로필 없는 요청에 정확한 0을 더해도 왜 컴파일 융합 때문에 끝자리 비트가 달라질 수 있는지"까지 파헤친다.
> - **읽기 가이드:** **꼭 읽을 때** — vLLM·SGLang의 그래프 캡처 환경에서 서버 속도를 지키며 요청별 내부 판독이나 벡터 주입을 구현·검증해야 할 때 · **건너뛰어도 될 때** — 고정 버퍼 계측 구조와 심박(heartbeat) 검증 원리를 이미 알고, 읽은 판독값으로 실시간 차단·조향 규칙을 거는 타이밍이 궁금하다면 [81장](81-closed-loop-rules-and-streaming-moderation.md)부터 읽어도 된다.

운영자가 79장에서 만든 갈고리 함수(hook)를 실제 서비스용 추론 서버에 달았다. 개인 노트북에서는 분명히 잘 돌던 코드다. 서버는 아무 문제 없이 떴고, 요청을 보내자 정상 응답(HTTP 200)으로 끝났으며, 생성된 문장도 매끄러웠다. 그런데 정작 의도했던 말투 변화는 전혀 일어나지 않았고, 내부 감시 기록장은 텅 비어 있었다. 에러 로그조차 한 줄 남지 않았다.

갈고리 함수를 잘못 짠 것이 아니다. 아예 **호출되지 않은 것**이다. 현대 추론 서버는 매번 파이썬 코드를 한 줄씩 거치는 시간을 아끼려고, 모델의 순전파(forward) 경로를 처음 한 번 통째로 녹화(CUDA graph capture)해 둔 뒤 토큰을 하나 만들 때마다 그 녹화본을 고속 재생(replay)한다. 이때 녹화 테이프에 담기는 것은 GPU에 직접 내린 계산 명령들뿐이고, 그 사이사이에 끼어 있던 파이썬 함수는 녹화본 밖으로 빠져 버린다.

이 장은 79장의 읽기와 더하기 연산을 이 고속 녹화본 **안쪽**에 온전히 심어 두는 방법을 다룬다. 한 번 녹화를 마친 뒤에는 계산의 종류도, 메모리 주소도, 텐서의 가로세로 모양도 절대 바꿀 수 없다. 그래서 요청마다 달라져야 하는 모든 정보를 고정된 GPU 메모리 공간(버퍼)의 **내용물**로 옮겨 담는다. 이렇게 미리 자리를 파 두는 고정 버퍼가 딱 다섯 개 필요하며, 이 장에서는 이를 다섯 '칸'이라 부른다. 왜 하필 다섯 칸인지, 각 칸의 모양은 왜 그렇게 생겼는지, 녹화된 연산이 진짜로 실행됐는지를 어떻게 검증하는지, 그리고 그 대가로 치르는 속도와 메모리가 얼마인지를 차근차근 이끌어 낸다.

기호는 [79장](79-residual-branch-exit-taps.md)의 79.3절을 그대로 쓴다. graph의 capture와 replay, stream과 event는 [43장](43-barrier-stream-event-cuda-graph.md)에서 정의한 뜻이다. 근거는 서빙 논문인 [Jung, How Inference Changes LLMs from Black Box to White Box v1](https://arxiv.org/abs/2612.33896v1)과 그 공개 부속 기록, 그리고 공개 도구 livectl의 고정 commit `e695b735c178cfb699b22fac8f5daeb0923b6641`(v0.5.0)이다. 논문은 동료 심사를 거치지 않은 사전 공개본이며 저자는 이 책의 저자와 같은 사람이다. 속도 측정은 그보다 앞선 v0.3.0 판에서 이루어졌으므로, 숫자는 논문의 것이고 줄 번호는 이후 commit의 것이다. 이 책은 GPU 측정을 다시 하지 않았다. 손계산, 버퍼 크기 계산, 80.13절의 CPU 실습만 이 책의 계산이다. 엔진 코드는 논문이 잰 vLLM v0.35.0(`4cc0dd4cb95e7cbe783e2532778520cfda95b914`)과 SGLang v1.0.1(`48602b700b00aab999a28a1925c8012bec4c604a`)에서 읽는다.

## 80.1 HTTP 200과 빈 기록

hook을 단 서버가 graph 모드로 돌 때 일어날 수 있는 일은 셋이다.

| 결과 | 밖에서 보이는 것 | 알아채기 |
|---|---|---|
| 녹화가 실패한다 | 시동 오류나 그래프 단절(graph break) 경고 | 쉽다 |
| 즉시 실행(eager)으로 내려간다 | 답은 맞지만 몇 배 느려진다 | 속도와 선택된 실행 경로를 보면 안다 |
| 녹화는 성공하고 hook만 빠진다 | HTTP 200, 자연스러운 문장, 텅 빈 기록 | 따로 실행 횟수를 세지 않으면 모른다 |

셋째 경우가 바로 이 장이 정면으로 다루는 조용한 사고다. 서빙 논문은 평범한 PyTorch 갈고리 함수(hook)를 추론 엔진 기본 설정에 그냥 걸었을 때 84개 출구 가운데 단 하나도 실행되지 않았다(0/84)고 적는다(§1.2, §4.3). 공개 부속 기록에 남은 오류 문구는 0/42인데, 당시 시험에 쓴 프로필이 감시를 요구한 출구가 42곳이었기 때문이다. 어느 분모로 세든 단 한 번도 불리지 않았다. livectl은 이 침묵 상태를 스스로 감지해 프로필을 단 요청 8개를 조용히 무시하는 대신 모두 명확한 서버 오류(HTTP 500)로 돌려보냈다.

물론 그래프 녹화 기능을 아예 끄고 매번 파이썬이 직접 명령을 내리는 즉시 실행(eager) 모드로 돌리면 갈고리 함수는 다시 살아난다. 대신 아주 비싼 대가를 치른다. 같은 논문에서 갈고리 함수를 하나도 달지 않은 순정 상태로 그래프 녹화만 껐더니, vLLM은 토큰당 10.1 ms에서 65.1 ms로 6.4배, SGLang은 10.6 ms에서 78.8 ms로 7.5배(따로 잰 기준 10.5 ms로 나눈 값) 느려졌다. Gemma-4-E4B-it BF16 모델을 A100 40 GB 한 장에서 요청 하나씩 돌린 측정값이다. 이렇게 급격히 느려진 까닭은 갈고리 함수 때문이 아니라, 수백 개의 자잘한 GPU 커널을 토큰마다 파이썬(CPU)이 일일이 하나씩 발사하는 준비 비용 때문이다. 그러므로 파이썬 갈고리 함수 안의 코드를 아무리 가볍게 다듬어도 이 6–7배의 속도 저하는 결코 사라지지 않는다.

## 80.2 자동 피아노와 우편함

논문은 녹화된 graph를 자동 피아노의 종이 두루마리에 빗댄다. 구멍을 한 번 뚫어 두면 연주자 없이도 같은 곡이 최고 속도로 나온다. 연주 도중에 지휘자가 손을 들어도 피아노는 보지 않는다. 지휘자가 파이썬이다.

연주를 멈추지 않고 셈여림을 바꾸려면 구멍을 뚫기 **전에** 이런 지시를 넣어 둔다. "여기서 1번 우편함에 든 쪽지를 읽고 그만큼 세게 쳐라." 우편함의 위치는 두루마리에 박혀 있지만 쪽지는 곡마다 갈아 끼울 수 있다. 반대 방향으로는 "지금 친 음을 2번 우편함에 적어 두라"는 지시를 넣는다.

비유가 깨지는 곳도 분명하다. 두루마리는 음을 재생하지만 CUDA graph가 재생하는 것은 소리, 곧 계산 결과가 아니라 명령의 제출이다. 재생할 때마다 kernel은 실제로 다시 돌고 버퍼에서 지금 들어 있는 값을 읽는다. 바로 그래서 우편함이 통한다. 계산 결과가 녹화되는 것이었다면 쪽지를 바꿔도 소용이 없다.

## 80.3 파이썬은 언제 실행되는가

"녹화"라는 한마디에 서로 다른 두 일이 섞여 있다. vLLM의 기본 설정은 `torch.compile`로 모델을 추적해 새 코드를 만들고, 그 코드를 CUDA graph로 녹화한다. SGLang의 기본 설정은 모델의 파이썬을 그대로 실행하면서 그때 제출된 kernel을 녹화한다. hook 본문이 언제 실행되는지는 단계마다 다르다.

| 단계 | hook의 파이썬 본문 | hook 안의 텐서 연산 |
|---|---|---|
| vLLM 추적(compile) | 추적할 때만 분석기가 따라간다. `if`는 그때 값으로 굳는다 | 생성되는 코드에 들어간다 |
| vLLM 컴파일 산출물을 cache에서 적재 | 따라가지 않는다 | 산출물을 만들 때 있던 것만 들어 있다 |
| vLLM graph capture | 생성된 코드가 대신 돈다 | kernel로 녹화된다 |
| SGLang graph capture | 실제로 실행된다 | kernel로 녹화된다 |
| 두 엔진의 replay | 실행되지 않는다 | GPU에서 다시 돈다 |
| eager | 매번 실행된다 | 매번 제출된다 |

PyTorch 문서는 재생의 성질을 이렇게 못 박는다. 재생은 파이썬, C++, CUDA driver의 준비 작업을 모두 건너뛰고, 매번 같은 kernel을 같은 인자로 돌리며, 포인터 인자라면 같은 메모리 주소를 뜻한다. 녹화 구간에 든 CPU 작업은 녹화되지 않고 재생 때 빠진다([PyTorch 2.14, CUDA Graphs의 제약](https://docs.pytorch.org/docs/2.14/notes/cuda.html#constraints)). 문서는 CPU 작업과 고정 주소에 관한 두 제약을 실행 오류가 나는 쪽이 아니라 "조용한 수치 오류나 정의되지 않은 동작"이 되는 쪽에 넣어 두었다. HTTP 200이 나오는 것은 예외가 아니라 문서에 적힌 결과다.

```mermaid
flowchart TB
  A["hook을 단다"] --> B{"녹화 전인가"}
  B -- 아니오 --> X["녹화에 없다. 재생은 정상으로 끝난다"]
  B -- 예 --> C{"본문이 고정 버퍼에 대한 텐서 연산뿐인가"}
  C -- "아니오: dict, 카운터, if" --> Y["녹화 때의 값으로 굳거나 빠진다"]
  C -- 예 --> Z["재생마다 GPU에서 돈다"]
  X --> S["HTTP 200, 빈 기록"]
  Y --> S
```

vLLM의 순서에서 "녹화 전"은 생각보다 이르다. worker는 모델을 적재한 뒤 dummy 입력으로 compile을 하고([L1117-L1124](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu_worker.py#L1117-L1124)), 이어서 graph를 capture한다([L1163-L1165](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu_worker.py#L1163-L1165)). 첫 요청이 올 때는 둘 다 끝나 있다. 게다가 vLLM은 `torch.compile`의 guard, 곧 "모델이 바뀌었으니 다시 추적하라"는 검사를 기본으로 버린다([L139-L153](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/compilation/wrapper.py#L139-L153)). 나중에 단 hook은 눈치채이지도 않는다.

## 80.4 다섯 칸의 모양을 유도한다

### 요청마다 다른 일을 똑같은 모양으로 맞춘다

실제 추론 서버의 한 묶음(batch) 안에는 말투 조향 프로필을 단 요청과 아무것도 달지 않은 일반 요청이 한데 섞여 들어온다. 게다가 요청마다 이번 단계에 처리할 토큰 줄(token row)의 개수도 제각각이다. 만약 즉시 실행(eager) 모드라면 파이썬 반복문으로 요청을 하나씩 돌며 "만약 프로필이 붙어 있으면 이 줄들에만 방향 벡터를 더하라"라고 직관적으로 쓰면 그만이다. 하지만 그래프 녹화 앞에서는 '돌며(반복문)'와 '있으면(조건문)' 두 낱말이 모두 가로막힌다. 반복 횟수는 묶음마다 매번 달라지고, 파이썬 `if` 조건문은 처음 녹화하는 그 순간 딱 한 번만 판정된 채 영원히 굳어 버리기 때문이다.

그래서 단순하지만 강력한 설계 규칙을 하나 세운다. **매 회차 달라지는 것은 계산 절차가 아니라 고정된 메모리 칸(버퍼) 안의 숫자 내용물뿐이어야 한다.** 이 규칙을 79장의 읽기와 더하기에 한 걸음씩 적용하면 자연스럽게 다섯 개의 칸이 도출된다.

1. 번호를 준다. 한 회차에서 프로필을 가진 요청은 많아야 $R$개라고 정하고, 각각에 자리 번호 $j=0,\dots,R-1$을 준다. token row $i$가 어느 자리의 것인지를 $\mathrm{slot}(i)$로 적는다. 요청별 반복문이 행별 표로 바뀐다.
2. 방향을 한곳에 모은다. 등록된 프로필들이 쓰는 벡터를 출구마다 $V$줄짜리 은행 $B_{l,s}\in\mathbb R^{V\times H}$에 넣는다. 줄에는 단위 방향이 아니라 79.6절의 $\overline{\mathrm{rms}}\sqrt H\,d$를 넣어 둔다.
3. 요청별 차이를 계수로 옮긴다. 자리 $j$가 $v$번째 벡터를 얼마나 쓰는지를 $W_{j,v}$로 적는다. 자리 $j$에 더할 벡터는 $\sum_v W_{j,v}B_{v,:}$이고, 이것은 행렬곱 $WB$의 $j$번째 줄이다.
4. 읽을 행을 가리킨다. 79장의 판독은 요청의 마지막 token row 하나만 쓴다. 자리 $j$의 마지막 행 번호를 $\mathrm{last}(j)$에 적어 두고, 그 행의 출구값을 포획 버퍼 $\mathrm{stash}_j$에 베낀다.
5. 돌았다는 흔적을 남긴다. 첫 출구와 마지막 출구에서 정수 계수기를 1씩 올린다. 이것을 심박(heartbeat)이라 부른다.

식으로 쓰면 출구마다 두 줄이다. $o_i$는 행 $i$의 출구값이다.

$$
\mathrm{stash}_j = o_{\mathrm{last}(j)},\qquad
o'_i = o_i + (WB)_{\mathrm{slot}(i)}
$$

79.9절의 순서가 여기서도 지켜진다. stash에는 고치기 전의 $o$가 들어간다.

곱하는 순서도 정할 수 있다. $WB$를 먼저 구해 행마다 골라 쓰면 곱셈이 $(R+1)VH$번이고, 행마다 계수를 펼친 뒤 곱하면 $TVH$번이다. 행이 8,192개인 prefill에서 $R+1=65$라면 앞쪽이 126배 적다. 더 중요한 것은 $WB$의 모양이 $T$와 무관하게 고정된다는 점이다.

### 마지막 자리가 항상 0인 까닭

프로필이 없는 행은 어디로 보내야 하는가. 세 가지 방법을 견주어 보자.

- 조향할 행만 골라서 더한다. 고른 행의 수가 회차마다 달라져 모양이 변한다.
- 행마다 0 또는 1인 mask를 곱한다. 맞는 방법이지만 버퍼와 곱셈이 하나씩 는다.
- 자리를 하나 더 만들어 계수를 언제나 0으로 둔다. 프로필이 없는 행은 모두 그 자리로 보낸다.

셋째가 가장 싸다. $W$를 $(R+1)\times V$로 만들고 마지막 줄 $W_{R,:}$를 0으로 두면 $(WB)_R=0$이므로 $o'_i=o_i+0$이다. mask가 $W$의 한 줄로 들어간 셈이다. 조건문은 사라졌고 모든 행이 같은 연산을 지난다.

논문의 글은 프로필 없는 행을 "slot 0"으로 보낸다고 적는다(§2.5). 고정 commit의 코드는 0번부터를 프로필에 쓰고 마지막 줄을 쉬는 자리로 쓴다([색인 초기화 L282-L283](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L282-L283)). 원리는 같다. 이 장은 코드를 따른다.

### 손으로 한 회차를 돌린다

$R=2$, $T=5$, $V=1$, $H=2$로 두자. 행 0–1은 프로필 A의 요청, 행 2는 프로필이 없는 일반 요청, 행 3–4는 프로필 B의 요청이다. 은행의 한 줄은 단위 방향 $(0.6,0.8)$에 기준 크기 2를 미리 곱해 둔 $(1.2,1.6)$이다. A는 계수 0.5, B는 −0.25를 쓴다.

색인은 두 부분을 한 줄로 이어 수가 $R+1+T=8$개다. 앞의 셋이 자리별 마지막 행, 뒤의 다섯이 행별 자리다.

$$
\mathrm{idx}=[\,1,\ 4,\ 0\ \mid\ 0,\ 0,\ 2,\ 1,\ 1\,],\qquad
W=\begin{bmatrix}0.5\\-0.25\\0\end{bmatrix},\qquad
WB=\begin{bmatrix}0.6&0.8\\-0.3&-0.4\\0&0\end{bmatrix}
$$

| 행 | 요청 | $o_i$ | 자리 | 더하는 값 | $o'_i$ |
|---:|---|---|---:|---|---|
| 0 | A | $(1,0)$ | 0 | $(0.6,0.8)$ | $(1.6,0.8)$ |
| 1 | A | $(2,1)$ | 0 | $(0.6,0.8)$ | $(2.6,1.8)$ |
| 2 | 없음 | $(3,3)$ | 2 | $(0,0)$ | $(3,3)$ |
| 3 | B | $(0,1)$ | 1 | $(-0.3,-0.4)$ | $(-0.3,0.6)$ |
| 4 | B | $(1,2)$ | 1 | $(-0.3,-0.4)$ | $(0.7,1.6)$ |

포획 버퍼에는 행 1, 4, 0의 고치기 전 값 $(2,1)$, $(1,2)$, $(1,0)$이 들어간다. 셋째 줄은 쉬는 자리가 0번 행을 읽은 것이라 뜻이 없고 host도 보지 않는다. 모양을 고정한 대가로 필요 없는 행 하나를 베끼는 것이다.

다음 회차에 A가 끝나고 새 요청이 들어와도 바뀌는 것은 색인의 수 여덟 개와 계수의 수 세 개뿐이다. 은행은 프로필을 등록하거나 바꿀 때만 고쳐 쓴다.

### 다섯 칸의 크기를 센다

livectl의 기본값은 $R=64$, $V=8$이다. Gemma-4-E4B의 출구 84개, $H=2{,}560$을 넣어 보자.

| 칸 | 모양 | 쓰는 때 | 크기(이 책의 계산) |
|---|---|---|---:|
| 색인 `idx` | $R+1+T_{\max}$, int64 | 회차마다 host | $T_{\max}=8192$이면 65 KiB |
| 계수 `W` | $(R+1)\times V$, float32 | 회차마다 host | 2 KiB |
| 은행 `B` | 출구마다 $V\times H$, float32 | 프로필을 등록할 때 | 6.6 MiB |
| 포획 `stash` | 출구마다 $(R+1)\times H$, BF16 | 재생마다 GPU | 26.7 MiB |
| 심박 `tick` | 정수 2개 | 재생마다 GPU | 16 B |

회차마다 host가 써야 하는 양이 100 KiB도 되지 않는다는 점이 중요하다. 큰 두 칸은 GPU 안에서만 움직인다. 기본 설정은 같은 token 안에서 판정하는 규칙을 위해 attention 출구 10곳을 판정 출구로 삼아 탐침 방향도 함께 두는데, 이것이 8.8 MiB다. SGLang용 변형은 더할 값을 미리 구해 두는 버퍼 26.7 MiB를 더 쓴다. 합하면 vLLM 쪽이 약 42 MiB, SGLang 쪽이 약 69 MiB로, 논문이 적은 "버퍼 약 0.1 GB"와 같은 자릿수다.

문턱과 규칙의 세기도 같은 방식으로 요청별 표에 들어간다. 그 표가 같은 token 안에서 어떻게 판정으로 바뀌는지는 81장의 주제다.

## 80.5 "정확한 0을 더한다"에 붙는 조건

쉬는 자리의 안전은 $0$을 더하면 그대로라는 성질에 기대고 있다. 실수에서는 당연하지만 부동소수점에서는 조건을 셋 붙여야 한다.

첫째, 은행의 값이 모두 유한해야 한다. $WB$는 쓰이지 않는 줄까지 곱한다. IEEE 754에서 $0\times\infty$와 $0\times\mathrm{NaN}$은 0이 아니라 NaN이다. 은행의 아무 줄에나 NaN이 하나 있으면 그 열의 $(WB)_R$이 NaN이 되고, 프로필이 없는 모든 행에 NaN이 더해진다. 아무도 그 프로필을 쓰지 않아도 그렇다. 방향 파일을 은행에 넣기 전에 모든 값이 유한한지 검사해야 하는 까닭이다.

둘째, $-0$에 $+0$을 더하면 $+0$이 된다. 비교하면 같지만 비트는 다르다. checksum으로 활성값을 비교하는 시험에서만 문제가 된다.

셋째, 더하는 자리에서 반올림이 새로 생기지 않아야 한다. 연산 하나하나를 따로 실행하면 $o$가 이미 BF16으로 반올림된 값이므로 0을 더해도 그대로다. 그런데 컴파일러가 이 덧셈을 앞뒤 kernel과 합치면 반올림하는 자리가 옮겨 간다. 80.11절에서 숫자로 본다.

## 80.6 그 연산은 코드의 어느 줄인가

### 녹화되는 함수

출구에 거는 방법은 80.1절에서 실패한 것과 똑같은 PyTorch의 forward hook이다. 다른 것은 둘뿐이다. 녹화보다 먼저 달고, 본문에 고정 버퍼에 대한 텐서 연산만 둔다. livectl에는 산술이 같은 탭 함수가 두 벌 있다. vLLM용 [`_graph_site`](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L144-L189)를 80.4절의 식과 맞춰 보자.

| 줄 | 코드 | 식 |
|---|---|---|
| [L158-L159](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L158-L159) | 첫 출구에서 `lc_tick0.add_(1)` | 심박 |
| [L161-L162](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L161-L162) | `index_select` 뒤 `lc_stash.copy_` | $\mathrm{stash}_j=o_{\mathrm{last}(j)}$ |
| [L164-L173](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L164-L173) | 판정 출구에서 계수를 올린다 | 81장 |
| [L183-L184](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L183-L184) | `Wt @ lc_B` 뒤 행별로 골라 더한다 | $o_i+(WB)_{\mathrm{slot}(i)}$ |
| [L185-L186](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L185-L186) | 마지막 출구에서 `lc_tick1.add_(1)` | 심박 |

함수 안에 `if`가 여러 번 나온다. 조건은 거의 모두 `lc_is_steer`처럼 설치할 때 정한 상수라서 녹화 때 한 번 판단하고 끝나도 된다. 행 수가 버퍼보다 많은지 보는 조건 하나만 모양에 달려 있는데, 버퍼를 엔진이 허용하는 최대 행 수로 잡으므로 언제나 같은 쪽으로 판단된다. 활성값에 따라 갈리는 판정은 `torch.where`로 두 값을 모두 계산한 뒤 고른다.

SGLang용 [`_capture_site`](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L192-L235)는 배열이 다르다. vLLM에서는 컴파일러가 작은 연산을 모델의 kernel에 합쳐 주지만, SGLang에서는 연산 하나가 그대로 녹화된 kernel 하나가 된다. 그래서 결과를 `out=`으로 버퍼에 바로 쓰고, 조향 합 $WB$를 출구마다 구하지 않고 여러 출구분을 한 번에 구한다. 계수가 바뀌는 곳은 판정 출구뿐이므로, 판정 출구와 다음 판정 출구 사이는 한 묶음으로 계산해도 답이 같다.

### 끼우는 시점

| | vLLM v0.35.0 | SGLang v1.0.1 |
|---|---|---|
| 칸과 탭을 단다 | `load_model`이 끝난 직후([L112-L130](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/vllm/livectl_vllm/patches.py#L112-L130)) | `init_cuda_graphs` 직전([L117-L122](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/sglang/livectl_sglang/plugin.py#L117-L122)) |
| 엔진이 녹화한다 | 적재 뒤의 compile과 capture(80.3절) | [`init_cuda_graphs` 안 L1508](https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/srt/model_executor/model_runner.py#L1508) |
| 회차 앞: 칸을 채운다 | `prepare_inputs` 뒤([L145-L177](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/vllm/livectl_vllm/patches.py#L145-L177)) | `forward`를 감싼 함수([L193-L209](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/sglang/livectl_sglang/plugin.py#L193-L209)) |
| 회차 뒤: 읽고 되돌린다 | `sample` 앞([L185-L193](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/vllm/livectl_vllm/patches.py#L185-L193)) | 같은 함수의 뒤쪽([L224-L225](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/sglang/livectl_sglang/plugin.py#L224-L225)) |

어떤 token row가 어떤 요청의 것인지는 batch를 짠 뒤에야 안다. 그래서 칸을 채우는 자리는 입력 준비와 forward 사이의 좁은 틈이다.

회차 앞의 [`arm`](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L447-L460)은 색인과 계수를 복사하고 심박을 0으로 만든다. 회차 뒤의 [`disarm`](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L462-L475)은 모든 행을 쉬는 자리로 보내고 계수를 0으로 되돌린다. 이 상태가 기본이므로, livectl이 감싸지 않은 forward(시동 연습, 프로필이 없는 batch)도 정확한 0을 더하고 지나간다.

### 컴파일 산출물에도 신원이 있다

vLLM은 컴파일 결과를 디스크에 두었다가 다음 시동 때 읽는다. 그 산출물의 열쇠는 환경 변수와 설정의 hash([L586-L597](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/compilation/caching.py#L586-L597))에 vLLM 버전과 forward 함수의 이름·첫 줄 번호를 더한 것이다([L564-L569](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/compilation/decorators.py#L564-L569)). 모델에 hook이 달려 있는지는 들어 있지 않다. 플러그인 없이 띄운 서버의 산출물을 플러그인을 단 서버가 읽으면 녹화에는 다섯 칸이 없다. 반대 순서도 똑같이 위험하다.

livectl은 무엇을 녹화했는지 적은 표식을 열쇠에 덧붙인다([표식 L131-L133](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L131-L133), [덧붙이는 곳 L430-L446](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/vllm/livectl_vllm/patches.py#L430-L446)). 이 도구에만 해당하는 요령이 아니다. 녹화에 연산을 끼워 넣는 확장은 모두 자기 내용을 산출물의 신원에 넣어야 한다. [70장](70-graph-fallback-kernel-wrong-answer.md)의 graph key 누락과 같은 부류의 사고다.

## 80.7 언제 host가 기다리는가

GPU가 이번 토큰을 열심히 계산하는 동안 CPU(host)는 팔짱을 끼고 놀지 않고 미리 다음 회차의 입력을 준비해 둔다. 두 작업이 시간 축에서 나란히 겹쳐 도는 동안에는 더 오래 걸리는 쪽 하나만 전체 속도를 결정한다. 그런데 CPU가 이번 감시 판독값을 당장 확인하겠다고 GPU 계산이 다 끝날 때까지 멈춰 서서 기다리면(동기화), 이 소중한 겹침(overlap)이 깨져 버린다. 이해하기 쉬운 숫자로 GPU 계산이 9 ms, 그 사이에 겹쳐 숨길 수 있던 CPU 준비 작업이 3 ms라고 해 보자. 겹쳐 돌 때는 한 걸음이 9 ms에 끝나지만, 멈춰 기다리는 순간 $9+3=12$ ms로 늘어난다. GPU에서 읽어 오는 숫자가 고작 달랑 하나뿐이어도, 다 끝날 때까지 줄을 세우는 이 대기 손해는 똑같이 발생한다.

실제 크기를 보여 주는 측정이 논문 §3.4에 있다. 탐색 엔진 mlxcel을 A100에서 돌리며 token마다 탐침값을 동기식으로 읽자 58.75 tok/s가 34.03 tok/s로 떨어졌다(−42.1%). token당 시간으로 바꾸면 17.0 ms가 29.4 ms가 된 것이고, 증가율은 73%다. 처리량의 감소율과 시간의 증가율은 같은 숫자가 아니므로 표를 비교할 때 단위를 먼저 맞춘다. CPU와 GPU가 메모리를 함께 쓰는 M2 Ultra에서는 Qwen4-35B-A3B의 80개 출구를 읽고도 차이를 찾지 못했다(40.47 대 40.41 tok/s, 짝 차이의 95% 구간 [−4.22%, +4.24%], §3.3). 장비도 모델도 다르므로 두 값을 빼서는 안 된다. 앞 측정의 모델은 논문 본문에 없고, 부속 기록에는 Gemma-4-E4B로 적혀 있다. 논문은 이 대비를 들어, 분리된 GPU에서는 PCIe 너머의 동기 읽기를 피해야 한다고 결론짓는다.

그래서 livectl은 값을 **누가 필요로 하는가**에 따라 기다리는 시각을 나눈다([README L131-L147](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/README.md#L131-L147)).

| 값을 쓰는 곳 | 기다리는 시각 | 예 |
|---|---|---|
| 이번 회차의 표본추출 | forward 직후 바로 | 차단 감시, 멈춤 명령, 포획, 요청의 첫 회차 |
| 다음 회차의 계수 | 다음 회차를 준비하기 직전 | `timing: next` 규칙 |
| 기록만 | 도착했을 때. 늦어도 요청이 끝날 때 | 표시만 하는 감시, 벡터 조향 |

셋째 줄도 끝없이 미루지는 않는다. 미룬 회차가 8개를 넘으면 가장 오래된 것부터 기다려서 처리한다([L1115-L1118](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L1115-L1118)).

### 43장의 원장으로 다시 적는다

기다리지 않는 복사는 순서를 스스로 증명해야 한다. 한 회차에 필요한 edge를 모두 적으면 다음과 같다.

```mermaid
sequenceDiagram
  participant P as host
  participant G as forward stream
  P->>G: 1 색인·계수 복사, 심박을 0으로
  P->>G: 2 graph 재생
  P->>G: 3 탐침값을 host로 복사, event 기록
  P->>G: 4 쉬는 상태로 되돌리기
  Note over P: 다음 회차를 준비한다
  G-->>P: event 완료
  Note over P: 5 숫자를 읽고 판정한다
```

| edge | 무엇이 보장하는가 | 빠지면 |
|---|---|---|
| 앞 회차의 복사 완료 → host가 전송용 버퍼에 새 값을 쓴다 | 복사 뒤에 기록한 event를 host가 기다린다([L366-L370](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L366-L370)) | 앞 회차가 이번 회차의 색인을 읽는다(WAR) |
| 1 → 2 | 같은 stream | graph가 이전 계수로 조향한다 |
| 2 → 3 | 같은 stream | 아직 쓰지 않은 stash를 읽는다 |
| 2 → 4 | 같은 stream, 되돌리기를 맨 뒤에 제출([L1102-L1104](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L1102-L1104)) | graph가 도는 도중에 계수가 0이 된다 |
| 3 → 5 | event | host가 반쯤 도착한 숫자를 읽는다 |

첫째 줄이 바로 43.6.4절에서 다룬 읽기 뒤 쓰기 충돌(WAR, 앞사람이 다 읽기도 전에 뒷사람이 종이를 고쳐 쓰는 사고)과 똑같은 구조다. CPU의 고정 메모리(pinned memory)에서 GPU로 데이터를 옮기는 비동기 복사 명령은, 파이썬 함수가 즉시 다음 줄로 넘어간 뒤에도 물밑에서 여전히 원본 메모리를 읽고 있는 중이다. 그 원본 자리에 다음 회차의 새 색인을 덮어쓰려면, 앞선 읽기가 완전히 끝났다는 완료 신호(event)를 반드시 먼저 확인해야 한다.

무엇을 옮기는지도 비용을 정한다. 논문 §2.2는 포획한 활성값을 host에서 곱한다고 적지만, 고정 commit은 GPU에서 방향과 곱한 뒤 결과만 보낸다([L1057-L1074](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L1057-L1074)). 42개 출구의 활성값을 보내면 요청 하나에 $42\times2560\times2$바이트, 약 210 KiB다. 감시 세 개의 $z$는 숫자 세 개다. 덤으로 감시의 개수가 은행의 크기에 묶이지 않는다.

## 80.8 심박: 정말 돌았는지 확인한다

### 시동할 때 한 번, 회차마다 한 번

녹화가 잘못됐을 때 답이 조용히 틀리는 것이 이 구조의 가장 큰 위험이다. livectl은 두 번 확인한다.

시동 자기 시험은 진짜 재생 경로로 forward를 돌려 네 가지를 본다([L1235-L1337](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L1235-L1337)).

1. 심박이 올랐는가.
2. 모든 출구가 포획 버퍼에 값을 썼는가. 미리 NaN으로 채워 두고 남은 NaN을 찾는다.
3. 은행에 작은 벡터를 넣으면 그 뒤의 출구만 바뀌고 앞의 출구는 그대로인가.
4. 벡터를 빼면 원래 값으로 돌아오는가.

vLLM은 종류가 다른 녹화 둘을 쓰므로 decode만 있는 batch와 길이가 섞인 batch에서 각각 시험한다. 실패하면 기본 설정에서는 서버가 뜨지 않는다.

회차마다 하는 확인은 더 가볍다. 회차 앞에 심박을 0으로 두고, 읽어 온 숫자의 맨 앞에 붙은 두 계수기가 모두 1 이상인지 본다([L1166](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L1166)). 아니면 그 회차의 프로필 요청을 오류로 끝낸다([L1201-L1206](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L1201-L1206)). 계수기를 처음과 끝에 하나씩 둔 것은 graph가 여러 조각으로 나뉘어 일부만 새것인 경우를 잡기 위해서로 볼 수 있다.

계수기는 파이썬 변수가 아니라 텐서여야 한다. 80.13절의 둘째 실습에서 보듯 `torch.compile`은 hook 본문에 들어가지 않고도 단순한 파이썬 카운터를 올려 주기도 하므로, 파이썬 쪽 숫자는 증거가 되지 못한다.

### 오류가 token보다 먼저 나가는가

논문은 hook이 돌지 않으면 token을 내기 전에 HTTP 500을 돌려준다고 적는다(§2.5). 코드로 보면 이 말이 그대로 성립하는 것은 요청의 **첫 회차**다. 첫 회차는 반드시 그 자리에서 기다려 확인한다([L987-L990](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L987-L990)). 녹화에 연산이 아예 없는 사고는 여기서 걸린다. 그 뒤의 회차에서 확인을 미뤘다면 실패를 한 token 이상 늦게 발견할 수 있고, 그때는 요청을 오류로 끝낼 수 있을 뿐 이미 나간 token을 거둘 수 없다.

streaming 응답에서는 상태 코드가 먼저 나간다. 부속 기록에 따르면 OpenAI 호환 경로는 stream 안의 오류 한 줄로, SGLang 고유의 `/generate`는 HTTP 200인 채로 `finish_reason`에 중단 사유를 담아 알린다. 받는 쪽이 HTTP 상태만 보면 이 실패를 놓친다.

### 심박이 말해 주지 않는 것

심박은 "녹화 안의 연산이 실행됐다"만 증명한다. 다음은 심박이 정상이어도 일어난다.

- 색인이나 계수가 이전 회차의 것이다. 연산은 돌았고 틀린 내용을 읽었다. [70장](70-graph-fallback-kernel-wrong-answer.md)의 content generation으로 잡는다.
- 중간 출구 하나만 빠졌다. 시동 때 NaN 검사로 잡고, 회차마다는 보지 않는다.
- 방향이 다른 checkpoint의 것이다. 79.3절의 신원 검사가 할 일이다.

## 80.9 비용을 재는 법

"조향이 14% 느리다"는 말에는 서로 다른 세 비용이 섞여 있다. 녹화된 연산이 내는 $\Delta_{\mathrm{rec}}$, host의 장부 정리가 내는 $\Delta_{\mathrm{host}}$, 기다림이 내는 $\Delta_{\mathrm{wait}}$다. 나누어 재면 무엇을 줄여야 할지가 보인다.

$$
\Delta=\Delta_{\mathrm{rec}}+\Delta_{\mathrm{host}}+\Delta_{\mathrm{wait}}
$$

| 항 | 뺄셈 | 누가 내는가 |
|---|---|---|
| $\Delta_{\mathrm{rec}}$ | (플러그인 있음, 프로필 없음) − (플러그인 없음) | 서버의 **모든** 요청 |
| $\Delta_{\mathrm{host}}$ | (표시만 하는 감시) − (프로필 없음) | 프로필이 하나라도 있는 회차 |
| $\Delta_{\mathrm{wait}}$ | (차단 감시) − (표시만 하는 감시) | 차단 감시가 있는 회차의 모든 요청 |

기준은 **플러그인이 없는 같은 엔진**이어야 한다. eager 서버를 기준으로 삼으면 어떤 방법도 몇 배 빨라 보인다. 플러그인만 단 서버를 기준으로 삼으면 첫째 항이 사라져 프로필이 거의 비용 없는 것처럼 보인다.

세 가지를 더 지킨다. 첫 compile이 섞이지 않게 두 번째 시동부터 재고, 요청 하나씩의 지연과 동시 요청의 처리량을 둘 다 적고, 설정을 번갈아(ABAB) 재서 온도와 다른 부하의 흐름을 상쇄한다.

## 80.10 논문이 보고한 속도와 적용 범위

livectl은 시동할 때 무엇을 녹화할지를 수준으로 고른다. `probe`는 읽기만(층 반복을 함께 쓸 때의 예외는 [84.14절](84-cross-engine-equivalence-lab.md)에 있다), `steer`(기본)는 여기에 조향 합과 판정 출구 10곳을, `full`은 모든 출구의 조건부 조향까지 녹화한다. `off`는 아무것도 녹화하지 않는다.

| 녹화 수준 | 요청 | vLLM ms/token | SGLang ms/token | 동시 32개 tok/s (vLLM / SGLang) |
|---|---|---:|---:|---:|
| 플러그인 없음 | | 10.1 | 10.6 | 2,603 / 2,408 |
| `probe` | 프로필 없음 | 10.3 (+2%) | 10.9 (+3%) | 2,581 / 2,352 |
| `probe` | 감시 1–3개 | 10.4–10.5 (+3–4%) | 11.0–11.1 (+4–5%) | 2,543–2,563 / 2,304–2,307 |
| `steer`, 판정 출구 없음 | 42개 출구 조향 | 10.8 (+7%) | 11.4 (+8%) | 2,465 / 2,240 |
| `steer` | 프로필 없음 | 11.4 (+13%) | 12.1 (+14%) | 2,431 / 2,182 |
| `steer` | 표시만 하는 감시 | 11.6 (+15%) | 12.2 (+16%) | 2,357 / 2,120 |
| `steer` | 42개 출구 조향 | 11.5 (+14%) | 12.2 (+15%) | 2,328 / 2,137 |
| `steer` | 차단 감시 | 13.1 (+30%) | 14.8 (+40%) | 1,869 / 1,766 |
| `full` | 84개 출구 조건부 조향 | 12.5 (+24%) | 14.6 (+38%) | 2,153 / 1,812 |
| eager | hook 없음 | 65.1 | 78.8 | 보고되지 않음 |
| eager | 42개 출구 조향 | 76.9 | 91.7 | 396 / 335 |

출처: 서빙 논문 §4.3 표 6의 일부를 다시 배열함. CC BY 4.0. 백분율은 [livectl README L165-L187](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/README.md#L165-L187)의 값으로, 플러그인 없는 같은 엔진이 기준이다. 조건은 Gemma-4-E4B-it BF16, A100 40 GB 한 장, 생성 64 token이며 지연은 요청을 하나씩 보내 쟀다. 구간은 보고되지 않았다.

80.9절의 뺄셈을 기본 수준에 적용하면 세 항이 갈린다.

| | $\Delta_{\mathrm{rec}}$ | $\Delta_{\mathrm{host}}$ | $\Delta_{\mathrm{wait}}$ |
|---|---:|---:|---:|
| vLLM | 1.3 ms | 0.2 ms | 1.5 ms |
| SGLang | 1.5 ms | 0.1 ms | 2.6 ms |

원래 값이 0.1 ms 단위로 반올림돼 있으므로 끝자리는 믿지 않는다. README는 host의 몫을 약 0.1 ms로 적는다. 여기서 네 가지를 읽을 수 있다.

- **프로필이 없는 요청도 비용을 낸다.** 기본 수준에서 프로필 없는 요청이 이미 13~14% 느리다. 프로필을 달아서 더 드는 몫은 0.1~0.2 ms다. 이 비용을 낼지는 요청이 아니라 서버를 띄울 때 정해진다.
- 읽기만 필요하면 `probe`로 띄운다. 3~5%다.
- 기본 수준이 치르는 녹화 비용의 절반가량이 판정 출구 10곳의 몫이다. 같은 token 안에서 판정하는 규칙을 쓰지 않는다면 판정 출구를 빼고 띄워 7~8%로 낮출 수 있다.
- 같은 수준이라도 SGLang의 `full`이 비싼 것은 작은 kernel이 합쳐지지 않기 때문이라고 README는 설명한다.

메모리도 든다. 버퍼 약 0.1 GB에 녹화된 graph가 0.2~0.6 GB 늘어난다. vLLM에서는 그만큼 KV cache가 줄어, 같은 메모리 비율에서 기본 수준은 3%, `full`은 6% 적은 token을 담는다([README L202-L204](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/README.md#L202-L204)). 접두사 cache의 적중률이 중요한 서비스라면 지연 표만 보고 결정하지 않는다.

이 결과는 모델 하나, GPU 한 장, worker 하나의 값이다. 더 큰 모델에서는 forward 자체가 길어져 비율이 줄 수 있지만, 논문이 잰 것이 아니므로 추정일 뿐이다.

## 80.11 "비트가 같다"는 말의 범위

프로필이 없는 요청은 플러그인이 없는 서버와 같은 답을 받는가. 논문과 부속 기록은 회차마다 상위 20개 token의 로그확률을 견주었다.

| 플러그인의 수준 | SGLang | vLLM |
|---|---|---|
| `probe` | 모든 회차가 비트 동일 | 모든 회차가 비트 동일 |
| `steer` | 모든 회차가 비트 동일 | 같은 회차가 없음. 첫 token KL 평균 0.0009 nat |
| `full` | 모든 회차가 비트 동일 | 같은 회차가 없음. 첫 token KL 평균 0.0007 nat |

출처: 서빙 논문 §4.2와 공개 부속 기록(`graph_safe`)의 비트 대조표를 다시 배열함. CC BY 4.0. 문항 24개, 엔진별 878~890회차와 1,536회차의 두 묶음.

vLLM에서 분명히 0을 더했는데도 끝자리 값이 미세하게 달라진 까닭은 무엇일까? 논문은 파이썬 컴파일러(`torch.compile`)가 이 '0 더하기' 연산을 바로 옆의 커널과 한 덩어리로 합치면서, 중간 결과를 16비트 부동소수점(BF16)으로 반올림하는 타이밍이 뒤로 밀려났기 때문이라고 설명한다. 아주 작은 숫자 예제로 어떻게 '0을 더하는 위치'만으로 답이 달라지는지 직접 보자. 실제 GPU 커널 내부의 비트 추적은 아니지만 원리를 한눈에 보여 주는 손계산이다.

BF16 형식은 숫자의 정밀도를 결정하는 유효 자릿수가 이진수로 8자리뿐이다. 그래서 $1$과 $2$ 사이에서는 눈금이 $2^{-7}$($0.0078125$) 간격으로만 띄엄띄엄 찍혀 있고, 두 눈금의 정중앙인 $2^{-8}$이 위로 올릴지 아래로 버릴지 결정하는 반올림의 갈림길이다. 숫자가 이 갈림길 한가운데에 정확히 걸치면 컴퓨터는 가장 끝 비트가 짝수인 쪽(여기서는 $1$)으로 반올림한다. 이제 본선 잔차 흐름이 $h=1$이고, 앞선 정규화(norm) 커널이 32비트 정밀도(float32)로 계산한 출구값이 $y=2^{-8}+2^{-17}$이라고 해 보자.

- 출구에서 한 번 반올림하는 경우: $y$는 BF16에서 $2^{-8}$이 된다. $2^{-8}$ 근처의 눈금은 $2^{-15}$이라 $2^{-17}$은 버려진다. $h+2^{-8}$은 정확히 갈림길이므로 결과는 $1$이다.
- 덧셈까지 합쳐 끝에서만 반올림하는 경우: $1+2^{-8}+2^{-17}$은 갈림길을 조금 넘는다. 결과는 $1+2^{-7}=1.0078125$다.

두 경우 모두 더한 조향값은 0이었다. 달라진 것은 값을 BF16으로 만드는 자리뿐이다. 어느 쪽이 "맞다"고 할 수도 없다. 끝에서만 반올림한 쪽이 실수 계산에 더 가까울 뿐이다.

이 차이의 크기를 해석할 때 두 숫자를 함께 본다. KL 0.0009는 vLLM을 eager로 바꾸기만 해도 생기는 0.0016보다 작다. 한편 부속 기록에서 greedy로 만든 40 token의 문장이 플러그인 없는 서버와 같은 것은 24개 가운데 17개였다. 분포는 거의 같지만 7개는 어딘가에서 갈라졌다. 79.11절에서 본 문자열 비교의 성질이 그대로 나타난다.

그래서 요구를 두 문장으로 나눠 적는다. "플러그인을 달기 전과 비트까지 같아야 한다"면 vLLM에서는 `probe`까지만 쓴다. "옆 요청의 프로필에 영향을 받지 않아야 한다"면 기본 수준에서도 된다. 조향 요청 12개와 일반 요청 12개를 섞은 batch에서 일반 요청의 상위 20개 로그확률 차이는 두 엔진 모두 0.0이었다(§4.2). 조향된 요청이 남긴 KV를 물려받지 않는지는 또 다른 문제이고 [35장](35-prefix-sharing-hash-partial-block.md)이 다룬다.

## 80.12 실패 장면과 반증

### 용량을 넘으면 무엇이 돌아오는가

녹화된 모양은 시동 때 정해지므로 넘치는 요구는 거절할 수밖에 없다. 중요한 것은 조용히 eager로 내려가거나 일부만 적용하지 않는 것이다.

| 넘친 것 | 기대하는 응답 |
|---|---|
| 벡터 종류가 은행 $V=8$줄을 넘음 | 등록할 때 HTTP 400. 쓰는 요청이 없는 줄이 생기면 다시 등록된다 |
| 수준이 낮아 녹화되지 않은 기능을 요구함 | 등록할 때 HTTP 400. 필요한 설정 이름을 알려 준다 |
| 한 회차에 프로필 요청이 $R=64$개를 넘음 | 넘친 요청만 HTTP 500. 부속 기록에서는 96개를 동시에 보내 64개가 정상, 32개가 500이었다 |
| 한 회차의 token row가 버퍼보다 많음 | 그 회차는 조향하지 않고 프로필 요청을 오류로 끝낸다. 부속 기록은 이 경우를 실제로 만들어 보지 않았다고 적는다 |

은행의 줄을 재사용할 때도 순서가 있다. 돌고 있는 요청이 쓰는 줄은 프로필을 지워도 그 요청이 끝날 때까지 비우지 않는다([L238-L269](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L238-L269)). 그러지 않으면 한 답변의 앞과 뒤가 서로 다른 방향으로 조향된다.

### 증상에서 최초 분기로

| 증상 | 그럴듯한 오해 | 최초 분기 | 반증하는 시험 |
|---|---|---|---|
| 200인데 감시 기록이 비었다 | 신호가 없는 입력이다 | hook이 녹화에 없다 | 심박 텐서를 0으로 두고 한 회차 뒤에 읽는다 |
| 두 번째 시동부터만 심박이 0이다 | GPU가 불안정하다 | 다른 설정에서 만든 컴파일 산출물을 읽었다 | 산출물 cache를 비운 시동과 비교하고, 열쇠에 녹화 내용이 들어가는지 본다 |
| 프로필을 뗐는데 다음 요청이 조향된다 | KV를 물려받았다 | 쉬는 상태로 되돌리지 않았다 | 접두사 cache를 끄고도 재현되면 색인과 계수를 읽어 본다 |
| 작은 batch에서만 GPU 색인 오류가 난다 | 모델 버그다 | 자리별 마지막 행 번호가 큰 batch의 값으로 남았다 | 회차가 끝난 뒤 색인의 앞 $R+1$개가 0인지 본다 |
| 모든 요청이 한꺼번에 깨졌다 | GPU 고장이다 | 은행에 유한하지 않은 값이 있다 | 프로필을 모두 떼도 계속되는지, 은행이 유한한지 본다 |
| 프로필을 바꿔도 옛 말투다 | 방향이 약하다 | 은행을 새 텐서로 갈아 끼워 녹화가 옛 주소를 읽는다 | 등록 전후 버퍼의 주소가 같은지 본다 |
| 감시를 켜자 처리량이 20% 넘게 줄었다 | 탐침 연산이 무겁다 | 차단 감시라서 회차마다 기다린다 | 같은 감시를 표시만 하게 바꿔 다시 잰다 |

넷째 줄은 가정이 아니다. 부속 기록은 첫 구현이 이 오류를 냈고 엔진 없는 단위 시험이 잡았다고 적는다. 큰 batch 뒤에 작은 batch가 오는 순서를 시험에 넣지 않으면 보이지 않는다.

## 80.13 실습: CPU에서 녹화를 흉내 낸다

GPU 없이도 핵심은 확인할 수 있다. CUDA graph 대신 아주 작은 녹화기를 만든다. PyTorch가 실행하는 텐서 연산을 가로채 "어떤 연산을 어떤 텐서에 했는지"만 적고, 재생할 때는 같은 텐서, 곧 같은 주소에 다시 실행한다. 파이썬 코드는 적히지 않으므로 80.3절의 성질이 그대로 나타난다. 다만 stream도 event도 없으므로 80.7절의 순서 문제는 이 실습으로 볼 수 없다.

확인할 것은 네 가지다.

1. 파이썬 hook은 재생 때 불리지 않고, 조향을 켜도 오류 없이 무시되는가.
2. 다섯 칸을 단 모델은 한 번 녹화해 조향·되돌리기·프로필 교체를 모두 하는가.
3. 심박이 잡는 고장과 잡지 못하는 고장은 무엇인가.
4. 0을 더했을 뿐인데 BF16 값이 달라지는가.

```python
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

torch.manual_seed(80); torch.set_num_threads(1); torch.set_grad_enabled(False)
H, R, V, T, L = 8, 2, 2, 5, 3        # 폭, 프로필 자리, 은행 줄, token row, 층
S = 2 * L                            # 출구 수

class Tape(TorchDispatchMode):
    """장난감 capture. 실행된 텐서 연산과 그때 쓴 텐서(주소)만 적는다. 파이썬은 적히지 않는다."""
    def __init__(s): super().__init__(); s.ops = []
    def __torch_dispatch__(s, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {})); s.ops.append((func, args, kwargs or {}, out)); return out
    def replay(s):
        for func, args, kwargs, out in s.ops:
            new = func(*args, **kwargs)
            if new is not out: out.copy_(new)                 # 녹화 때와 같은 주소에 쓴다

class Exit(nn.Module):                                        # 가지 하나: 출구값 y를 돌려준다
    def __init__(s): super().__init__(); s.f = nn.Linear(H, H)
    def forward(s, h): return torch.tanh(s.f(h))

class Toy(nn.Module):                                         # 행끼리 섞지 않는다
    def __init__(s): super().__init__(); s.exits = nn.ModuleList(Exit() for _ in range(S))
    def forward(s, h):
        for e in s.exits: h = h + e(h)
        return h

class Box:
    """다섯 칸: idx, W, B, stash, tick"""
    def __init__(s):
        s.idx, s.W = torch.zeros(R + 1 + T, dtype=torch.long), torch.zeros(R + 1, V)
        s.B, s.stash = torch.zeros(S, V, H), torch.zeros(S, R + 1, H)
        s.tick = torch.zeros(2, dtype=torch.long); s.disarm()
    def arm(s, last, slot, W):                                # 회차 앞: 내용만 바꾼다
        s.idx.copy_(torch.tensor(last + [0] * (R + 1 - len(last)) + slot)); s.W[:R] = torch.tensor(W); s.tick.zero_()
    def disarm(s):                                            # 회차 뒤: 쉬는 상태
        s.idx[:R + 1] = 0; s.idx[R + 1:] = R; s.W.zero_()
    def hook(s, k):
        def f(_m, _i, y):
            if k == 0: s.tick[0].add_(1)
            s.stash[k].copy_(y.index_select(0, s.idx[:R + 1]))                      # 고치기 전 값
            new = y + (s.W @ s.B[k]).index_select(0, s.idx[R + 1:])                 # y + (W B)[slot(row)]
            if k == S - 1: s.tick[1].add_(1)
            return new
        return f

def capture(model):
    xin = torch.zeros(T, H)
    with Tape() as tape: out = model(xin)
    def run(x): xin.copy_(x); tape.replay(); return out.clone()
    return run

def clone(model, hook=None):
    m = Toy(); m.load_state_dict(model.state_dict())
    for k, e in enumerate(m.exits):
        if hook: e.register_forward_hook(hook(k))
    return m

plain, x = Toy(), torch.randn(T, H)
bank = torch.nn.functional.normalize(torch.randn(S, V, H), dim=-1)
last, slot, W = [1, 4], [0, 0, 2, 1, 1], [[0.5, 0.0], [0.0, -0.25]]    # A=0~1행, 프로필 없음=2행, B=3~4행
coef = torch.tensor(W + [[0.0, 0.0]])[slot]                            # 비교 기준: 행마다 계수를 직접 편다
ref = clone(plain, lambda k: lambda _m, _i, y: y + coef @ bank[k])(x)

print("[1] 파이썬 hook을 단 모델을 녹화한다")
py = {"calls": 0, "on": False}
def naive(k):
    def f(_m, _i, y):
        py["calls"] += 1
        return y + coef @ bank[k] if py["on"] else None
    return f
run = capture(clone(plain, naive)); at_capture = py["calls"]
py["on"] = True                                               # 이제 조향을 켠다
outs = [run(x) for _ in range(3)]
print(f"    녹화 때 호출 {at_capture}회, 재생 3회 동안 추가 호출 {py['calls'] - at_capture}회")
print("    조향을 켰는데 출력이 원래 모델과 같다 =", all(torch.equal(o, plain(x)) for o in outs))

print("[2] 다섯 칸을 단 모델을 한 번만 녹화한다")
box = Box(); run = capture(clone(plain, box.hook)); box.B.copy_(bank)
box.arm(last, slot, W); y = run(x)
print("    tick =", box.tick.tolist(), "| 기준과 같다 =", torch.allclose(y, ref, atol=1e-6),
      "| 프로필 없는 2행은 비트 동일 =", torch.equal(y[2], plain(x)[2]))
box.disarm(); print("    쉬는 상태: 모든 행이 비트 동일 =", torch.equal(run(x), plain(x)))
box.B[:, 0].copy_(-bank[:, 0]); box.arm(last, slot, W); y2 = run(x); box.disarm()
print("    은행 0번 줄 교체, 다시 녹화하지 않음: A행 바뀜 =", not torch.equal(y2[:2], y[:2]), "| B행 그대로 =", torch.equal(y2[3:], y[3:]))
box.B.copy_(bank)

print("[3] 일부러 고장 낸다")
stale = capture(clone(plain)); box.arm(last, slot, W); stale(x)
print("    칸 없이 만든 녹화를 재생: tick =", box.tick.tolist(), "-> 거절해야 한다")
run(x); left = run(x); box.disarm()
print("    되돌리기를 빼먹은 다음 회차: 원래 모델과 같다 =", torch.equal(left, plain(x)), "| tick =", box.tick.tolist())
old = box.B; box.B = -old; box.arm(last, slot, W); moved = run(x); box.disarm(); box.B = old
print("    은행을 새 텐서로 갈아 끼움: 옛 방향 그대로 =", torch.equal(moved, y))
box.B[0, 1, 0] = float("nan"); bad = run(x); box.B.copy_(bank)
print("    아무도 쓰지 않는 은행 줄에 NaN 하나: 유한한 행 =", int(torch.isfinite(bad).all(1).sum()), "/", T)

print("[4] 0을 더했을 뿐인데: BF16에서 반올림하는 자리")
h, e = torch.tensor(1.0), torch.tensor(2.0**-8 + 2.0**-17)
apart = h.bfloat16() + (e.bfloat16() + torch.tensor(0.0).bfloat16())
fused = (h + (e + 0.0)).bfloat16()
print("    출구에서 한 번 반올림 =", apart.item(), "| 끝에서만 반올림 =", fused.item())
```

PyTorch 2.14.0, Python 3.12의 CPU에서 돌린 출력이다.

```text
[1] 파이썬 hook을 단 모델을 녹화한다
    녹화 때 호출 6회, 재생 3회 동안 추가 호출 0회
    조향을 켰는데 출력이 원래 모델과 같다 = True
[2] 다섯 칸을 단 모델을 한 번만 녹화한다
    tick = [1, 1] | 기준과 같다 = True | 프로필 없는 2행은 비트 동일 = True
    쉬는 상태: 모든 행이 비트 동일 = True
    은행 0번 줄 교체, 다시 녹화하지 않음: A행 바뀜 = True | B행 그대로 = True
[3] 일부러 고장 낸다
    칸 없이 만든 녹화를 재생: tick = [0, 0] -> 거절해야 한다
    되돌리기를 빼먹은 다음 회차: 원래 모델과 같다 = False | tick = [2, 2]
    은행을 새 텐서로 갈아 끼움: 옛 방향 그대로 = True
    아무도 쓰지 않는 은행 줄에 NaN 하나: 유한한 행 = 0 / 5
[4] 0을 더했을 뿐인데: BF16에서 반올림하는 자리
    출구에서 한 번 반올림 = 1.0 | 끝에서만 반올림 = 1.0078125
```

[1]이 이 장의 첫 장면이다. 조향을 켰고 오류는 없었고 출력은 원래 모델과 같다. [3]의 네 줄은 심박의 범위를 보여 준다. 첫 줄은 심박이 0이라 잡힌다. 나머지 셋은 연산이 정상으로 돌았으므로 심박으로는 잡히지 않는다. 둘째 줄에서 심박은 오히려 2까지 올랐다.

### `torch.compile`만 시험하면 놓치는 것

vLLM의 경로에는 추적이 하나 더 있다. 같은 hook을 compile 앞에 달았을 때와 뒤에 달았을 때를 비교한다. 파이썬 카운터와 텐서 카운터 말고도, 파이썬이 hook 본문에 실제로 들어간 횟수를 따로 센다.

```python
import sys, torch
from torch import nn

torch.manual_seed(80); torch.set_num_threads(1); torch.set_grad_enabled(False)

def net():
    m = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4)); m[1].register_buffer("tick", torch.zeros(1, dtype=torch.long)); return m

def attach(m, py):
    def f(mod, _i, y): py["calls"] += 1; mod.tick.add_(1)
    m[1].register_forward_hook(f)

def entries(name, run):                    # 이름이 name인 파이썬 함수 본문에 실제로 들어간 횟수
    n = []
    sys.setprofile(lambda fr, ev, _a: n.append(1) if ev == "call" and fr.f_code.co_qualname == name else None)
    run(); sys.setprofile(None); return len(n)

x = torch.randn(3, 4)
for when in ("compile 앞에", "compile 뒤에"):
    m, py = net(), {"calls": 0}
    if when == "compile 앞에": attach(m, py)
    c = torch.compile(m, backend="eager", fullgraph=True); c(x)          # 첫 호출에서 추적한다
    if when == "compile 뒤에": attach(m, py)
    py["calls"] = 0; m[1].tick.zero_()
    n = entries("attach.<locals>.f", lambda: (c(x), c(x)))
    print(f"{when} 단 hook, 추적 뒤 두 번 호출: 본문 진입 {n}회, 파이썬 카운터 {py['calls']}, 텐서 카운터 {int(m[1].tick)}")
```

```text
compile 앞에 단 hook, 추적 뒤 두 번 호출: 본문 진입 0회, 파이썬 카운터 2, 텐서 카운터 2
compile 뒤에 단 hook, 추적 뒤 두 번 호출: 본문 진입 0회, 파이썬 카운터 0, 텐서 카운터 0
```

뒤에 단 hook은 경고도 없이 무시됐다. 앞에 단 경우가 더 교묘하다. 본문에는 한 번도 들어가지 않았는데 파이썬 카운터가 올랐다. 추적기가 이 단순한 부작용을 기억했다가 생성한 코드에서 대신 적용했기 때문이다. 이 숫자를 보고 "hook이 매번 실행된다"고 믿으면, 그 생성된 코드까지 CUDA graph로 녹화해 재생할 때 배신당한다. 재생에 남는 것은 텐서 쪽뿐이다. 심박을 텐서로 만들어야 하는 까닭이 이것이다.

### GPU가 있다면

livectl 저장소에는 엔진 없이 같은 것을 확인하는 시험이 있다. 장난감 모델의 파이썬 hook을 기준으로 삼아 녹화용 연산, 진짜 CUDA graph 재생, `torch.compile`의 결과를 차례로 맞춰 본다([시험 설명 L4-L20](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/tests/test_graph_unit.py#L4-L20)).

```sh
python tests/test_graph_unit.py            # GPU가 없으면 graph 재생 시험은 건너뛴다
python tests/test_graph_unit.py --compile  # GPU에서 torch.compile까지
```

이 책을 쓰며 첫 명령을 CPU에서 돌려 통과를 확인했다. graph 재생과 `torch.compile` 시험은 GPU가 없어 건너뛰었으므로 그 결과는 말할 수 없다. 읽을 때는 [칸 없이 만든 녹화를 거절하는 시험 L439-L458](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/tests/test_graph_unit.py#L439-L458)부터 보기를 권한다. 정상인 경우만 확인하는 시험은 심박이 고장 나도 통과한다.

## 80.14 연습문제

1. 80.4절의 손계산에서 행 2의 요청에 프로필 A를 달았다. 바뀌는 버퍼와 그 안의 수를 모두 적고 $o'_2$를 구하라. $R=2$를 그대로 둘 때 막히는 점은 무엇인가. (답의 방향: 자리는 프로필이 아니라 요청마다 하나다. 세 요청이면 자리가 모자라 하나를 거절해야 한다. $R=3$이면 계수 0.5로 $(3.6,3.8)$이다.)
2. 은행을 float32로 두고 더하기 직전에 BF16으로 바꾸는 것과, 처음부터 BF16으로 두는 것은 무엇이 다른가. 벡터 두 개를 함께 쓰는 요청에서 생각하라. (답의 방향: 반올림이 합을 구한 뒤 한 번인지, 벡터마다 한 번씩인지가 다르다.)
3. 플러그인 없는 서버가 10.0 ms, 플러그인만 단 서버가 11.2 ms, 표시만 하는 감시가 11.3 ms, 차단 감시가 13.0 ms였다. 세 항을 구하고, 프로필 요청이 1%뿐인 서비스에서 먼저 줄일 항을 골라라. (답의 방향: 1.2, 0.1, 1.7 ms. 녹화 비용은 100%의 요청이 낸다.)
4. 처리량이 42.1% 줄었을 때 token당 시간은 몇 % 늘었는가. 일반식을 적어라. (답의 방향: 줄어든 비율을 $q$라 하면 $q/(1-q)$, 약 73%다.)
5. 80.7절의 그림에서 3과 4의 순서를 바꿔 되돌리기를 먼저 제출하면 어떤 값이 망가지는가. (답의 방향: 되돌리기가 고치는 것은 색인·계수·문턱이고, 읽어 가는 것은 stash·판정 결과·심박이다. 둘이 겹치지 않으므로 고정 commit에서는 망가지지 않는다. [L1057-L1087](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L1057-L1087)에서 확인하라. 그래도 순서를 지키면 나중에 계수를 함께 읽어 가도록 고쳐도 안전하다.)
6. 심박이 정상인데 감시값이 언제나 한 회차 전의 것이라면 어디가 틀렸는가. 이를 잡는 시험을 하나 설계하라. (답의 방향: 회차마다 다른 표식을 입력에 심고 돌아온 값과 짝을 맞춘다. 70장의 content generation과 같은 생각이다.)

## 80.15 다음 장으로

녹화된 graph에서 바꿀 수 있는 것은 버퍼의 내용뿐이다. 이 제약에서 다섯 칸이 나왔다. 색인과 계수는 회차마다, 은행은 등록할 때 host가 쓰고, 포획과 심박은 GPU가 쓴다. 프로필이 없는 요청은 정확한 0을 받지만, 그 안전에는 은행이 유한하고 반올림하는 자리가 옮겨 가지 않는다는 조건이 붙는다. 연산이 돌았다는 것은 심박으로, 맞는 내용을 읽었다는 것은 따로 확인한다.

이제 서버 안의 값을 멈추지 않고 읽을 수 있게 되었다. 읽은 값으로 다음 token을 바꾸려면 판정과 적용의 시각을 정해야 한다. 같은 token 안에서 바꿀 수 있는 것과 한 token 늦는 것, 그리고 문턱을 token마다 검사할 때 쌓이는 오탐은 [81장](81-closed-loop-rules-and-streaming-moderation.md)이 다룬다.
