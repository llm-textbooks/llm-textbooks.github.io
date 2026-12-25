# 84장. 세 엔진이 같은 내부를 보여 주는지 인수한다

> **이 장의 킥** — 상관계수 `0.9999`와 1등 채널 일치율 `23/59`는 서로 모순이 아니다. 상관계수는 눈금이 15% 틀어진 고장 앞에서도 1.0이 나오고, 1등 채널 번호는 BF16 끝자리 반올림 한 눈금(1-ULP)에도 뒤집히기 때문이다. 엔진 사이에 도구를 옮길 때는 막연한 "같다" 대신 쓰임새에 맞는 **다섯 등급의 동등성**과 맹점이 겹치지 않는 짝 지표로 인수해야 한다.
>
> - **왜 읽는가:** 연구용 워크스테이션에서 찾은 탐침과 조향 프로필을 vLLM이나 SGLang 운영 서버에 올렸을 때 차단 건수가 어긋나거나 일반 요청의 출력이 미세하게 흔들리는 사고를 막고, 배포 직전 그대로 돌려 볼 수 있는 인수 시험 스크립트와 보안 통제 체크리스트를 손에 쥔다.
> - **읽기 가이드:** **꼭 읽을 때** — 서로 다른 추론 엔진·하드웨어·정밀도 사이에서 내부 방향 파일을 이식하거나, 운영 배포 전 합격/불합격 기준표와 `/livectl/*` 보안 통제를 확정해야 할 때 · **건너뛰어도 될 때** — 79–80장의 출구 좌표와 고정 버퍼 원리를 아직 읽지 않았다면 [79장](79-residual-branch-exit-taps.md)부터 순서대로 읽고 돌아올 때 훨씬 선명하게 이해된다.

연구팀이 개인 워크스테이션에서 찾아낸 개념 방향 파일 하나를 실제 서비스를 맡는 운영팀에 넘겼다. 파일 옆에는 엔진 간 비교 성적표도 한 장 붙어 있었다. 성적표 윗줄에는 "개념 관계의 상관계수 0.9998", 바로 아랫줄에는 "점수 1위 채널이 일치한 개념 23/59"라고 적혀 있다. 운영팀의 한 사람은 0.9998이라는 거의 완벽한 숫자를 보고 당장 배포를 승인하자고 말한다. 반면에 옆자리의 동료는 절반도 안 맞는 23/59를 가리키며 두 서버에 올라간 모델이 정말 같은 모델이 맞는지부터 의심한다. 두 사람이 보고 있는 성적표는 똑같은 한 장이다.

사실 아직은 두 사람 모두 옳은 결정을 내릴 수 없다. 상관계수(두 숫자열이 오르내리는 비례 모양만 보는 지표)는 눈금이 통째로 15%나 틀어진 고장 난 감시기에서도 0.9999가 찍힐 수 있기 때문이다. 반대로 1등 채널의 번호가 바뀌는 현상은 수천 개 채널을 한꺼번에 아우르는 방향 벡터를 쓸 때는 아무런 지장이 없을 수도 있다. 숫자를 읽고 합격 도장을 찍기 전에 먼저 못 박아야 할 질문이 있다. **"이 신호를 어디에 쓸 것이며, 그 용도에는 어떤 수준의 '같음'이 필요한가?"**

이 장은 79–83장에서 빚어낸 내부 판독과 조향 도구를 다른 추론 엔진으로 옮겨 심을 때 거치는 **인수 시험(acceptance test)** 절차를 정한다. 먼저 막연한 "같다"라는 말을 엄밀한 다섯 등급으로 나누고, 한 등급을 통과하면 다른 등급이 저절로 따라오는지 아니면 전혀 별개인지 수학으로 따져 본다. 그 분명한 잣대로 논문의 세 엔진(mlxcel, vLLM, SGLang) 비교표를 다시 읽어 내고, 마지막에는 독자가 자신의 서버 앞에서 직접 돌려 볼 수 있는 인수 스크립트와 운영 보안 통제표를 완성한다.

근거는 앞 장들과 같다. 서빙 논문은 [Jung, How Inference Changes LLMs from Black Box to White Box v1](https://arxiv.org/abs/2612.33896v1), 기하 논문은 [Jung, Shared Maps, Thin Veneers, and Pinpoint Switches v1](https://arxiv.org/abs/2612.33897v1)이다. 둘 다 동료 심사를 거치지 않은 사전 공개본이고, 저자는 이 책의 저자와 같은 사람이다. 코드는 공개 도구 livectl의 고정 commit `e695b735c178cfb699b22fac8f5daeb0923b6641`(v0.5.0)에서 읽는다. 논문의 수치는 그보다 앞선 v0.3.0과 v0.4.0에서 쟀으므로 줄 번호와 수치의 판이 다르다. 엔진은 논문이 잰 vLLM v0.35.0(`4cc0dd4cb95e7cbe783e2532778520cfda95b914`)과 SGLang v1.0.1(`48602b700b00aab999a28a1925c8012bec4c604a`)이다. 논문 본문에 없고 논문과 함께 공개된 부속 실행 기록에만 있는 값은 "부속 기록"이라고 밝힌다. 손계산과 84.11~84.12절의 실습은 이 책의 계산이다.

## 84.1 세 저울을 들여놓는 일

정육점이 저울 세 대를 새로 들인다고 하자. 세 저울이 같은 추에 같은 숫자를 보이는지만 보면 될 것 같지만, 실제로 필요한 것은 쓰임에 따라 다르다. 값을 매기는 저울은 1 g까지 맞아야 한다. 트럭에 실을지 말지만 정하는 저울은 한도를 넘었는지만 맞히면 된다. 어느 고기가 더 무거운지 줄을 세우는 저울은 눈금이 모두 10% 높아도 쓸 수 있다.

비유는 두 군데서 깨진다. 저울은 고기를 바꾸지 않지만 조향은 모델의 출력을 바꾼다. 그리고 저울은 앞의 측정이 다음 고기를 바꾸지 않지만, 언어 모델은 한 token이 갈리면 그 뒤의 입력이 모두 달라진다. 그래서 token이 갈린 뒤의 값을 두 엔진에서 나란히 놓으면 서로 다른 문장을 비교하게 된다. 비교는 두 엔진이 같은 token을 본 구간까지만 한다.

인수에 들어가는 것은 넷이다.

| 정할 것 | 뜻 | 이 장의 예 |
|---|---|---|
| 쓰임 | 이 신호로 무엇을 할 것인가 | 읽기만 한다, 차단한다, 조향한다 |
| 비교 상대 | 무엇과 같아야 하는가 | 기준 엔진, 플러그인 없는 같은 엔진, 조향하지 않은 자기 자신 |
| 바닥 | 아무것도 바꾸지 않아도 생기는 차이 | 같은 서버에 두 번 물었을 때의 차이 |
| 등급과 허용 폭 | 어떤 뜻으로, 얼마나 같으면 되는가 | 84.2절. 재기 **전에** 적는다 |

비교 상대가 셋이라는 점을 놓치기 쉽다. 논문의 한 표 안에서도 어떤 줄은 다른 엔진과, 어떤 줄은 플러그인 없는 같은 엔진과, 어떤 줄은 조향하지 않은 자기 자신과 견준다. "세 엔진이 같다"는 한 문장으로 묶을 수 없다.

## 84.2 같음의 다섯 등급

기준 엔진을 $R$, 인수하려는 엔진을 $E$라 쓴다. 나머지 기호는 [79.3절](79-residual-branch-exit-taps.md)을 따른다. $z$는 눈금을 맞춘 탐침값, $\tau$는 문턱, $d$는 단위 개념 방향이다. $G_{ij}$는 개념 $i$와 $j$의 방향을 site마다 내적해 평균한 값, 곧 개념 관계 행렬의 한 칸이다.

| 등급 | 정의 | 재는 법 | 이 등급이면 할 수 있는 말 |
|---|---|---|---|
| 1 비트 동일 | 같은 요청의 모든 step에서 token ID와 상위 20개 logprob이 숫자 그대로 같다 | 두 표를 `==`로 비교 | 기록한 값의 범위에서 바꾼 것이 없다 |
| 2 같은 판정, 같은 시각 | 차단 여부, 규칙이 켜진 step처럼 이산적인 결과가 같다 | 어긋난 건수 / 전체 건수 | 이 문턱에서 같은 행동을 했다 |
| 3 허용 폭 안 | 차이가 미리 정한 값 이하이다 | 최대 $\lvert\Delta z\rvert$, 첫 token KL | 차이의 크기에 상한이 있다 |
| 4 같은 구조 | 배율이나 좌표축을 접어 둔 관계가 같다 | $r$, cosine, AUROC, $G$의 상관 | 같은 것을 재고 있을 가능성이 크다 |
| 5 통계적으로 같은 효과 | 효과 크기의 차이가 허용 폭 안에 든다 | 차이의 신뢰구간 | 평균적인 효과가 비슷하다 |

1등급의 정의에 "기록한 값의 범위에서"가 붙는 까닭이 있다. 논문의 비트 비교는 step마다 상위 20개 token의 logprob을 본다. 어휘 전체나 중간 활성값을 본 것이 아니다. 21번째 token의 확률이 달라졌다면 이 시험은 모른다.

번호가 작다고 언제나 좋은 등급은 아니다. 다른 엔진 사이에서 1등급을 요구하면 조향과 관계없는 반올림 차이 때문에 늘 떨어진다. 반대로 "플러그인을 달아도 프로필 없는 사용자의 답은 그대로다"라는 약속에는 4등급이 아무 도움이 되지 않는다.

```mermaid
flowchart LR
  A1["프로필 없는 요청이<br/>그대로라고 약속한다"] --> B1["1등급<br/>플러그인 없는 같은 엔진과"]
  A2["문턱에서 막거나<br/>규칙을 켠다"] --> B2["2등급과 3등급<br/>판정과 최대 차이"]
  A3["방향 파일을<br/>옮겨 읽는다"] --> B3["4등급과 3등급<br/>방향, 관계, 눈금"]
  A4["조향한다"] --> B4["5등급과 1등급<br/>효과의 차이와 이웃 요청"]
  A5["채널 하나를 고른다"] --> B5["옮기지 않는다<br/>그 엔진에서 다시 찾는다"]
```

## 84.3 한 등급에서 다른 등급이 따라 나오는가

### 여유가 있으면 판정은 같다

3등급에서 2등급으로 가는 다리는 하나뿐이다. 모든 step에서 $\lvert z_E-z_R\rvert\le\varepsilon$이라 하자. 어떤 step에서 기준값이 문턱에서 $\varepsilon$보다 멀리 떨어져 있으면, 곧 $\lvert z_R-\tau\rvert>\varepsilon$이면 두 엔진의 판정은 같다.

증명은 두 경우다. $z_R>\tau+\varepsilon$이면 $z_E\ge z_R-\varepsilon>\tau$다. $z_R<\tau-\varepsilon$이면 $z_E\le z_R+\varepsilon<\tau$다. 두 경우 모두 $z_E$가 $z_R$과 같은 쪽에 있다.

뒤집어 읽으면 더 쓸모 있다. **판정이 어긋난 step은 모두 문턱에서 $\varepsilon$ 안에 있다.** 부속 기록에서 두 엔진이 같은 token을 본 구간만 놓고 보면, 그래프 모드의 탐침값은 기준 엔진과 최대 0.0035(vLLM), 0.0037(SGLang) 달랐다. 같은 구간에서 문턱 0.6의 판정은 1,980/1,980과 1,820/1,821이 같았다. SGLang의 어긋난 한 건은 기준값이 0.5963~0.6037에 있던 step이어야 한다. 그 구간 밖에서 어긋난 건이 하나라도 나오면 반올림이 아니라 다른 고장이다.

이 보조정리는 운영 문턱을 정하는 법도 알려 준다. 평소 트래픽의 $z$가 문턱 근처에 몰려 있으면 엔진을 바꿀 때마다 판정이 흔들린다. 문턱은 분포가 성긴 곳에 두고, 문턱 $\pm\varepsilon$ 안에 든 요청의 비율을 함께 기록한다.

### 상관은 눈금을 보지 못한다

4등급(구조가 비슷함)을 통과했다고 해서 2등급(문턱 판정이 같음)이 저절로 따라오지는 않는다. 새 엔진의 판독값이 기준 엔진 값에 양수 배율 $a>0$을 곱하고 상수 $b$를 더한 $z_E=a\,z_R+b$라고 해 보자. 두 값이 함께 움직이는 정도(공분산)는 $a\operatorname{Var}(z_R)$이 되고 $z_E$의 흩어짐(표준편차)도 똑같이 $a$배가 되므로, 분자와 분모에서 $a$가 약분되어 피어슨 상관계수 $r$은 다음과 같이 언제나 정확히 1이 된다.

$$
r(z_R,z_E)=\frac{a\operatorname{Var}(z_R)}{\sqrt{\operatorname{Var}(z_R)}\cdot a\sqrt{\operatorname{Var}(z_R)}}=1
$$

이다. $a$와 $b$가 무엇이든 1이다. 기준값이 (0.50, 0.55, 0.58, 0.62)이고 인수할 엔진의 눈금이 10% 크다고 하자. 값은 (0.550, 0.605, 0.638, 0.682)가 된다. 상관은 1인데, 문턱 0.6을 넘은 것은 하나에서 셋으로 늘었다. 방향 파일의 `proj_targ`를 빠뜨려 기본 눈금이 쓰였을 때 일어나는 일이다(79.4절).

지표마다 이렇게 보지 못하는 것이 있다. 어떤 변환에 값이 변하지 않는지 적어 보면 그 지표가 놓치는 고장이 나온다.

| 지표 | 값을 바꾸지 않는 변환 | 그래서 놓치는 고장 |
|---|---|---|
| Pearson $r$ | 양의 배율과 평행이동 | 눈금 오류 |
| AUROC | 순서를 지키는 모든 변환 | 눈금과 문턱의 오류 |
| 방향의 cosine | 벡터의 길이 | $\overline{\mathrm{rms}}$ 오류, 조향 세기의 오류 |
| 관계 행렬 $G$의 상관 | 모든 방향을 함께 돌리는 직교 변환 | 좌표축이 다른 것. 읽는 자리가 틀려도 높게 나올 수 있다 |
| 생성된 문자열 | 1위 token을 뒤집지 않는 변화 | 작은 분포 변화 |

AUROC는 목표 쪽 문장의 값이 반대쪽 문장의 값보다 큰 짝의 비율이다. 순서만 보므로 $z$를 두 배로 하든 세제곱하든 그대로다. 관계 행렬은 $\langle Qu_i,Qu_j\rangle=\langle u_i,u_j\rangle$이므로 회전을 보지 못한다. [2권 32장](/books/volume-2/chapters/32-representation-geometry-and-transfer/)은 이 성질을 모델 사이의 비교에 쓰지만, 엔진 인수에서는 맹점이 된다. 84.12절의 실습에서 합류 지점 **뒤**를 읽는 고장 난 엔진은 관계 상관 0.965를 받는다. 같은 엔진의 방향 cosine은 0.048이다.

그러므로 인수표에는 맹점이 겹치지 않는 지표를 둘 이상 놓는다. 방향은 cosine으로, 눈금은 최대 $\lvert\Delta z\rvert$로, 행동은 판정 건수로 본다.

## 84.4 논문의 비교표를 등급으로 다시 읽는다

서빙 논문 §4의 표 5는 같은 가중치 파일(Gemma-4-E4B-it, BF16, 42층, 84 site)을 A100 한 장에서 세 엔진으로 돌린 결과다. 기준은 탐색 엔진 mlxcel의 CUDA 빌드다. mlxcel의 원저작은 Lablup이고, 논문은 그 분기를 쓴다. 아래 표는 각 항목의 비교 상대와 등급을 이 책이 붙인 것이다.

| 항목 | 등급 | 비교 상대 | vLLM 0.35.0 | SGLang 1.0.1 |
|---|---|---|---|---|
| 섞은 batch 속 일반 요청 | 1 | 모두 일반인 batch | 12/12, logprob 차 0.0 | 12/12, 차 0.0 |
| 플러그인을 단 서버의 일반 요청 | 1. vLLM의 `steer`·`full`은 3 | 플러그인 없는 같은 엔진 | `off`·`probe`는 비트 동일. `steer`·`full`은 첫 token KL 평균 0.0007–0.0009 | 모든 수준에서 비트 동일 |
| 생성 중 차단 여부 | 2 | 기준 엔진 | 576/576 | 576/576 |
| 규칙이 켜진 step | 2와 1 | 조향하지 않은 자기 자신 | 97/97, 켜지지 않은 요청 47/47 동일 | 97/97, 47/47 |
| `/control` 적용 step | 2 | 서버가 약속한 step | 6/6, 즉시 정지 1/1 | 6/6, 1/1 |
| 접두사 재사용 | 2와 3 | 설계한 적중표와 자기 기준 | 14/14, KL 최대 0.0014 이하 | 14/14, 같은 상한 |
| token별 탐침 | 4 | 기준 엔진 | $r$ 0.99994–0.99996 | 0.99994–0.99997 |
| 개념 방향 cosine | 4 | 기준 엔진 | 평균 0.9968, 최소 0.9927 | 0.9969, 0.9920 |
| 59개 개념의 관계 | 4 | 기준 엔진 | $r$ 0.99979 | 0.99980 |
| 처음 보는 문장의 AUROC | 4 | 기준 엔진 | 59/59 같음(평균 0.9746) | 59/59 |
| 15개 개념 조향, 오름:내림 | 5 | 기준 108:76, 42:142 | 더하기 111:73, 빼기 39:145 | 109:75, 44:140 |
| 점수 1위 채널 | 옮겨지지 않음 | 기준 엔진 | 23/59 | 21/59 |

출처: 서빙 논문 §4.1~4.2와 표 5, 기하 논문 표 19의 일부를 다시 배열하고 비교 상대와 등급을 더함. CC BY 4.0. 표 5의 층 반복 항목은 [82장](82-layer-loops-and-visit-kv.md)에서 다룬다.

다시 배열하면 몇 가지가 드러난다.

첫째, "비트 동일"은 엔진 **사이**가 아니라 엔진 **안**의 결과다. 다른 엔진과는 조향하지 않아도 문장이 갈린다. 부속 기록에서 조향하지 않은 답 304개 가운데 vLLM과 기준 엔진의 글자가 모두 같은 것은 239개였다. 기준 엔진을 Mac과 A100에서 돌렸을 때는 233개였다.

둘째, 규칙이 켜진 step의 97/97은 기준 엔진과 견준 값이 아니다. 각 엔진에서 출력이 처음 달라진 step이 주입을 시작한 step과 같았다는 뜻이다. 자기 자신과의 비교라 엔진 사이의 반올림이 끼어들지 않는다. 좋은 설계지만 "기준 엔진과 같은 step에서 켜졌다"는 다른 주장이다.

셋째, vLLM의 `steer` 수준은 1등급을 통과하지 못한다. 0을 더하는 연산이 이웃 연산과 융합되면서 반올림 자리가 바뀌기 때문이다([80장](80-in-graph-fixed-buffer-instrumentation.md)). 논문은 그 차이가 vLLM 자신의 즉시 실행과 컴파일 실행 사이의 차이 0.0016보다 작다고 보고한다. 이것은 바닥과 견준 3등급의 주장이다. "사실상 비트 동일"이라고 옮기면 등급이 바뀐다.

## 84.5 바닥과 분모

### 아무것도 하지 않은 차이를 먼저 잰다

플러그인을 단 서버와 달지 않은 서버의 답이 24개 중 6개 달랐다고 하자. 플러그인이 답을 바꾼 것인가? 플러그인 없는 서버에 같은 질문을 두 번 했을 때도 6개가 다르다면 아무 말도 할 수 없다. 부속 기록의 즉시 실행 설정에서는, SGLang에 프로필 없이 같은 prompt를 다시 보내기만 해도 24개 중 6개의 글이 갈렸다. 둘째 요청이 접두사 cache에 적중해 마지막 token만 새로 계산했고, 그만큼 반올림이 달라졌기 때문이다. 요청마다 새 salt를 주어 적중을 없애자 24개가 모두 같아졌다.

그래서 순서는 이렇다. 접두사 적중을 없애고, 요청을 하나씩 보내고, 온도를 0으로 둔다. 플러그인 없는 서버에 같은 묶음을 두 번 보내 서로 비트 동일한지 본다. 이 바닥이 깨끗할 때만 1등급 시험이 뜻을 갖는다. 부속 기록에서 두 엔진은 이 바닥을 통과했다. 플러그인 없는 서버를 따로 두 번 띄워도 1,536 step이 모두 비트 동일했다.

조향한 문장의 일치율도 바닥과 견준다. 방향을 더한 답은 vLLM과 기준 엔진에서 213/304가 글자까지 같았다. 304와 견주면 70%라 낮아 보인다. 조향하지 않은 바닥이 239/304였으므로, 조향이 새로 만든 불일치는 그 차이 안에서 찾아야 한다.

### 0건은 0%가 아니다

576건 가운데 어긋난 것이 0건이다. 실제 불일치율이 $p$이고 시도가 서로 독립이라면 0건이 나올 확률은 $(1-p)^n$이다. 이 확률이 5%보다 작아지는 $p$는 배제할 수 있으므로 95% 상한은

$$
(1-p)^n=0.05\quad\Longrightarrow\quad p_{\max}=1-0.05^{1/n}\approx\frac{-\ln 0.05}{n}\approx\frac{3}{n}
$$

이다. 첫 근사는 $p$가 작을 때 $\ln(1-p)\approx-p$라서 성립한다. $n=576$이면 0.52%다.

그런데 576은 감시기 3개, 문턱 8개, prompt 24개의 곱이다. 한 prompt를 한 감시기로 읽을 때, 어떤 문턱에서 차단되는지는 생성 중 $z$의 최댓값 하나가 모두 정한다. 문턱 8개의 판정은 독립된 증거 8개가 아니다. prompt 24개만 독립이라고 보수적으로 잡으면 상한은 11.7%로 스무 배 넘게 커진다. 576/576은 "이 24개 prompt에서 어긋나지 않았다"는 강한 기록이고, 새로운 트래픽의 불일치율이 0.5% 아래라는 증거는 아니다. 인수 보고서에는 분수와 함께 **독립인 단위가 몇 개인지** 적는다.

## 84.6 방향은 옮겨지는데 1위 채널은 왜 옮겨지지 않는가

### 많은 칸에 나뉜 양은 흔들림이 상쇄된다

cosine 0.9968을 각도로 바꾸면 4.6도다. 길이 1인 방향이 옆으로 $\sqrt{1-0.9968^2}=0.080$만큼 벗어났다. 같은 벡터라고 부를 만큼 작지는 않다. 그런데 방향끼리의 관계는 어떻게 $r=0.9998$까지 맞을까.

엔진 $E$의 방향을 $u_i'=\cos\theta\,u_i+\sin\theta\,n_i$라 쓰자. $n_i$는 $u_i$에 수직인 단위 오차다. 내적을 펼치면

$$
\begin{aligned}
\langle u_i',u_j'\rangle={}&\cos^2\!\theta\,\langle u_i,u_j\rangle\\
&+\sin\theta\cos\theta\,\big(\langle u_i,n_j\rangle+\langle n_i,u_j\rangle\big)\\
&+\sin^2\!\theta\,\langle n_i,n_j\rangle
\end{aligned}
$$

이다. 벗어난 각도가 개념마다 비슷하다면 첫 항은 모든 짝을 똑같이 0.9936배 하므로 상관에는 나타나지 않는다. 둘째 항은 오차가 개념과 무관한 무작위 방향이라면 작다. $H=2560$차원에서 무작위 단위벡터와의 내적은 $1/\sqrt H\approx0.020$ 크기이므로 $0.080\times0.020$에 두 항의 $\sqrt2$를 곱해 약 0.002다. 84개 site를 평균하면 더 줄어든다.

"무작위라면"은 가정이다. 부속 기록에서 같은 모델을 Metal과 CUDA에서 스캔했을 때 관계 상관은 0.99977이었지만, 관계값의 차이는 평균 0.0037, 최대 0.0216이었다(1,711쌍). 위의 어림보다 크므로 오차가 모두 무작위로 흩어진 것은 아니다. 상관 옆에 최대 차이를 적어야 하는 까닭이 여기에도 있다.

### 1위는 평균이 아니라 비교로 정해진다

스캔은 채널마다 점수를 매긴다. 두 문장 묶음의 평균 차이를 묶음 안의 흩어짐으로 나눈 값이다.

$$
\mathrm{score}_c=\frac{\lvert\mu^+_c-\mu^-_c\rvert}{\sqrt{(\sigma_{+,c}^2+\sigma_{-,c}^2)/2}}
$$

1위는 215,040개 채널 가운데 가장 큰 점수의 **주소**다. 점수가 1.0002인 채널과 1.0001인 채널이 다투고 있다고 하자. BF16은 1과 2 사이의 수를 $2^{-7}=0.0078$ 간격으로만 적는다. 문장 여섯 개의 활성값 가운데 하나가 한 눈금(1-ULP) 움직이면 평균은 $0.0078/6=0.0013$ 움직인다. 흩어짐이 1인 채널이라면 점수도 그만큼 움직이고, 이것은 두 점수의 차이 0.0001의 13배다. 점수는 0.1% 남짓 변했는데 1위의 주소는 전혀 다른 층으로 바뀔 수 있다.

동점에 가까운 채널만 흔들리는 것도 아니다. 점수의 분모가 작으면 한 눈금이 크게 증폭된다. 세 문장씩으로 해 보자. 값은 모두 BF16이 정확히 적을 수 있는 수다.

| | 목표 쪽 | 반대쪽 | 평균 차이 | 흩어짐 | 점수 |
|---|---|---|---:|---:|---:|
| 엔진 $R$ | 3, 3.0625, 3.125 | 2.875, 2.9375, 3 | 0.1250 | 0.0510 | 2.449 |
| 엔진 $E$ | **3.015625**, 3.0625, 3.125 | 같음 | 0.1302 | 0.0480 | 2.712 |

2와 4 사이의 BF16 간격은 $2^{-6}=0.015625$다. 여섯 값 가운데 하나가 한 눈금 움직이자 평균 차이는 4.2%, 점수는 10.7% 커졌다. 분자가 커지면서 분모는 작아졌다. 흩어짐이 작아서 점수가 높은 채널일수록 이 증폭이 크다. 그런 채널이 바로 상위권에 모인다.

부속 기록도 이 그림과 맞는다. Metal과 CUDA의 스캔에서 양쪽 목록에 다 있는 주소의 점수는 중앙값으로 9%, 많게는 40% 달랐다. 1위가 바뀐 30개 개념 가운데 1·2위의 차이가 5% 안쪽이던 것은 14개였다. 논문은 순위 변화를 1-ULP 차이로 동점에 가까운 채널이 자리를 바꾼 것으로 설명한다. 출발점은 그럴 수 있지만, 동점만으로는 다 설명되지 않는다. 분모의 증폭은 이 책의 해석이며 따로 검증된 원인은 아니다.

흩어짐(분산)으로 나누지 않고 순수하게 평균 차이의 크기만 보는 순위는 훨씬 덜 흔들린다. 방향 파일 안에서 절댓값 성분이 가장 큰 상위 16개 채널의 명단을 뽑아 비교하면, 두 엔진 사이에서 겹치는 비율(자카드 유사도, Jaccard: 두 명단의 교집합 크기를 합집합 크기로 나눈 값으로 완전히 같으면 1)이 0.827과 0.825에 이른다. 84.12절의 장난감 실험에서도 분산으로 나눈 점수 순 명단은 0.624만 겹치는 반면, 단순 성분 크기 순 명단은 0.793이나 겹친다.

### 무엇을 옮기고 무엇을 다시 찾는가

| 바꾼 것 | 점수 1위가 같은 개념 | 관계 상관 |
|---|---:|---:|
| 없음. 같은 빌드로 서버만 다시 띄움 | 59/59 | 같음 |
| 기준 엔진의 판 | 22/59 | 0.9997 |
| Metal 대 CUDA, BF16 | 20~36/59 | 0.99977 |
| BF16을 FP16으로 | 28~29/59 | 적히지 않음 |
| 기준 엔진을 vLLM, SGLang으로 | 23/59, 21/59 | 0.99979, 0.99980 |
| BF16을 4비트로 | 1/59 | 0.981 |

출처: 서빙 논문 §5와 표 5, 부속 기록의 값을 다시 배열함. CC BY 4.0. Gemma-4-E4B-it, 59개 개념.

둘째 줄의 22/59를 논문은 rope 커널의 1-ULP 차이로 적는다. 부속 기록은 두 판 사이에 다른 변경도 많았고 어느 변경 때문인지 가르지 않았다고 적는다. 그러므로 관찰로 옮길 수 있는 것은 "엔진의 판을 올렸더니 1위가 바뀌었다"까지다.

운영 규칙은 셋이다. 방향 파일은 옮기되 새 엔진에서 cosine과 최대 $\lvert\Delta z\rvert$를 잰다. ParamId 목록은 그것을 만든 빌드, 장치, dtype과 함께 적고, 셋 가운데 하나라도 바뀌면 버린다. 4비트 모델에서는 방향도 다시 찾는다. 관계 상관 0.981은 높아 보이지만 부속 기록의 방향 cosine은 0.770까지 내려갔다.

## 84.7 점수가 높은 채널은 정말 특별한가

1위 주소를 새 엔진에서 다시 찾았다고 하자. 그 채널을 밀면 출력이 바뀐다. 이것으로 그 채널이 개념의 스위치라고 할 수 있을까? 다른 채널을 같은 세기로 밀어도 출력은 바뀐다. 비교할 상대가 있어야 한다.

### 활동 크기를 맞춘다

상대는 같은 site에서 고른 무작위 채널이다. 아무 채널이나 고르면 안 된다. 이 시험은 채널을 site RMS의 10배만큼 민다. 평소 값이 작은 채널을 그만큼 밀면 모델이 거의 본 적 없는 상태가 되어 출력이 크게 깨진다. 부속 기록의 E4B BF16 CUDA 실행에서 후보와 아무 무작위 채널의 승패는 183:268이었다. 무작위에서 뽑은 채널 96개 가운데 평소 활동 크기가 후보와 가장 가까운 것을 상대로 고르자 212:247로 줄었다. 첫 비교에서 보인 차이의 많은 부분이 "뜻"이 아니라 "크기"의 차이였다.

### 부호검정을 유도한다

짝지은 비교마다 값의 크기는 잠시 접어 두고 오직 '후보 채널과 무작위 대조 채널 중 어느 쪽이 출력 분포(KL)를 더 크게 흔들었는가'라는 승패만 적는다(이를 통계학에서는 **부호검정(sign test)**이라 부른다). 만약 점수 상위 후보 채널에 아무런 특별한 스위치 능력이 없다면, 두 채널의 이름표를 서로 바꿔 붙여도 이길 가능성은 반반이어야 한다. 따라서 비기지 않은 $n$번의 대결에서 후보 채널이 이길 확률은 정확히 $1/2$이고, 각 대결이 서로 독립이라면 후보가 이긴 횟수 $W$는 공정한 동전을 $n$번 던져 앞면이 나온 횟수와 똑같은 분포를 따른다.

$$
p=2\,\Pr\big[W\ge\max(w,\,n-w)\big]=2\sum_{i=\max(w,\,n-w)}^{n}\binom{n}{i}2^{-n}
$$

앞의 2는 어느 쪽으로 치우쳐도 놀랄 일이기 때문이다. 값이 1을 넘으면 1로 자른다. 7승 1패라면 $2\,(8+1)/256=0.0703$이다. 여덟 번 중 일곱 번을 이겨도 우연이 아니라고 말하기에는 이르다.

기하 논문은 이 비교를 11회 했다(§5.4 표 9). 모두 Gemma-4 계열이고, 네 크기(E2B, E4B, 12B, 31B)를 Metal과 CUDA, BF16과 FP16과 4비트의 일부 조합에서 돌렸다. 회마다 개념 59개에서 점수 상위 8채널씩 472쌍이다. 승패와 $p$는 84.11절의 실습에서 다시 계산한다. 후보가 더 많이 이긴 회는 없다. 9회는 $p\ge0.0739$이고, 나머지 2회(E4B FP16 Metal 189:257, 31B-Base BF16 203:253)는 오히려 무작위 채널이 더 셌다. 서빙 논문의 부록 표 10은 마지막 회를 다른 모델로 적었지만, 기하 논문과 함께 공개된 실행 기록의 모델 지문은 Gemma-4-31B-Base와 맞는다. 이 책은 기하 논문의 표를 따른다.

말할 수 있는 것은 "점수 상위 채널이 활동을 맞춘 무작위 채널보다 세다는 근거를 찾지 못했다"까지다. "둘이 같다"가 아니다. 11회가 모두 한쪽이라는 것으로 다시 부호검정을 해서 $2/2^{11}=0.001$이라고 적어도 안 된다. 같은 모델과 같은 개념을 여러 번 쓴 회들이라 독립이 아니다.

### 대조군이 천장에 닿으면 아무도 이길 수 없다

대조군이 있다고 시험이 되는 것도 아니다. 두 논문은 15개 회로를 네 조건으로 판정했더니 0/15였다고 보고한다. 조건 하나가 "목표 방향이 답을 바꾼 비율이 무작위 방향보다 커야 한다"였는데, 무작위 방향은 답을 100% 바꾸었다. 1보다 큰 비율은 없으므로 이 조건은 어떤 방향도 통과할 수 없다. 0/15는 시험한 엔진마다 똑같이 나왔다. 동등성만 보면 같은 결과지만, 고장 난 시험이 어디서나 똑같이 고장 났다는 뜻이기도 하다. 인수표에 넣을 시험은 통과할 수 있는 경우와 떨어질 수 있는 경우를 먼저 하나씩 보여야 한다. 이 사례의 나머지 이야기는 [2권 33장](/books/volume-2/chapters/33-alignment-as-a-low-rank-layer/)에서 다룬다.

## 84.8 조향 효과가 같다는 말

기준 엔진에서 찾은 방향을 세 엔진에 똑같이 더했다. 15개 개념의 문항 184개에서 개념 점수가 오른 수와 내린 수는 기준 108:76, vLLM 111:73, SGLang 109:75다. 부호검정으로는 셋 다 유의하다($p$는 차례로 0.022, 0.006, 0.015).

"셋 다 유의하다"는 "셋이 같다"가 아니다. 효과가 크게 달라도 둘 다 유의할 수 있다. 같음을 말하려면 **차이**의 구간을 본다. 오른 비율은 vLLM 0.603, 기준 0.587이고 차이는 1.6%p다. 두 비율을 독립으로 놓으면 표준오차는

$$
\sqrt{\frac{0.603\times0.397}{184}+\frac{0.587\times0.413}{184}}=0.051
$$

이고 95% 구간은 $[-8.4,\,+11.7]$%p다. 같은 문항을 쓴 짝 자료이므로 문항별 결과가 있으면 구간은 더 좁아질 수 있지만, 표에는 합계만 있다. 허용 폭을 $\pm15$%p로 미리 정했다면 통과이고 $\pm5$%p였다면 판정 불가다. $\pm5$%p를 가르려면 이 계산으로 한쪽에 약 740문항이 필요하다. 허용 폭을 결과를 본 뒤에 정하면 어떤 결과도 통과시킬 수 있다.

읽는 쪽의 같음은 훨씬 촘촘하게 확인됐다. 생성된 글 4,325개를 두 엔진의 탐침으로 각각 읽은 점수의 상관은 0.99985였다. 조향의 효과가 비슷한지보다 같은 글을 같은 값으로 읽는지가 더 정밀하게 답할 수 있는 질문이다. 두 질문의 답을 한 줄에 섞지 않는다.

## 84.9 묶어서 스캔하면 왜 열 배 빠른가

방향을 새 엔진에서 다시 찾는 비용은 얼마인가. 59개 개념의 스캔은 기준 엔진에서 53.59초, vLLM에서 문장을 하나씩 보내면 52.3초, SGLang에서는 68.6초였다. 64문장씩 묶어 prefill하면 4.7초와 12.8초로 줄었다(표 5).

이득이 어디서 오는지 두 항으로 나눠 보자. forward 한 번마다 문장 수와 무관하게 드는 시간을 $t_0$, 문장 하나가 더하는 시간을 $x$라 한다. 문장 $N$개를 $B$개씩 묶으면 대략

$$
T_1=N(t_0+x),\qquad T_B=\frac NB\,t_0+Nx
$$

다. 부속 기록의 문장 수는 개념마다 목표 쪽 6개와 반대쪽 6개이므로 $N=59\times12=708$이다. vLLM의 두 시간을 넣으면 $t_0+x=73.9$ ms, $t_0/64+x=6.64$ ms이고, 풀면 $t_0=68.3$ ms, $x=5.6$ ms다. 하나씩 보낼 때 시간의 92%가 문장을 읽는 계산이 아니라 매번 다시 치르는 준비 비용이었다. SGLang은 $t_0=80.1$ ms, $x=16.8$ ms다.

이 식은 묶음을 키웠을 때의 한계도 준다. $B\to\infty$이면 배율은 $(t_0+x)/x$에 다가가고, vLLM은 13.3배, SGLang은 5.8배에서 멈춘다. 64문장에서 이미 11.1배와 5.4배를 얻었으므로 더 묶어도 남은 이득은 작다. 다만 두 미지수를 두 측정값에 맞춘 것이라 모형이 맞는지는 이 자료로 확인되지 않는다. $B=8$이나 16에서 한 번 더 재면 확인할 수 있다.

묶어 재면 반올림도 달라진다. 하나씩 잰 방향과 묶어 잰 방향의 cosine을 먼저 구해 두면, 나중에 엔진 사이의 차이를 볼 때 바닥으로 쓸 수 있다.

## 84.10 인수 항목은 코드의 어느 줄에서 확인되는가

livectl은 인수 항목 가운데 몇 가지를 시동할 때와 매 step에 스스로 확인한다. 무엇을 도구가 보장하고 무엇을 우리가 재야 하는지 나눠 본다.

| 질문 | 확인하는 코드 | 어긋나면 |
|---|---|---|
| 시험한 엔진 판이고 쓰는 내부 이름이 다 있는가 | [`check` L66-L81](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/compat.py#L66-L81), 범위는 [vLLM L7](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/vllm/livectl_vllm/compat.py#L7)과 [SGLang L7](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/sglang/livectl_sglang/compat.py#L7) | 시동을 멈춘다 |
| 녹화된 forward 안에 우리 연산이 있는가 | [`selftest` L1235-L1337](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L1235-L1337) | 시동을 멈춘다 |
| 이번 step에 정말 돌았는가 | [`_missing` L1201-L1206](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L1201-L1206) | 그 요청이 오류로 끝난다 |
| 모든 worker가 같은 프로필을 받았는가 | [`register` L192-L198](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/http.py#L192-L198) | 응답은 200이고 `consistent`가 거짓이다. **부른 쪽이 봐야 한다** |
| 내용이 바뀌면 신원이 바뀌는가 | [digest L526-L529](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L526-L529) | 이름이 같아도 digest가 다르다 |
| 접두사가 갈라지는가 | [`cache_namespace` L107-L127](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L107-L127). 넣는 곳은 [vLLM L272-L289](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/vllm/livectl_vllm/patches.py#L272-L289)와 [SGLang L51-L71](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/sglang/livectl_sglang/plugin.py#L51-L71) | 조용히 틀린다. 시험으로만 잡힌다 |
| `probe` 수준의 서버가 조향 벡터를 거절하는가 | [L720-L724](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L720-L724) | 등록이 HTTP 400. 층 반복을 함께 적은 프로필은 이 검사를 지나지 않는다(84.14절) |

도구가 확인하지 않는 것도 표에서 읽힌다. 읽은 값의 눈금이 기준 엔진과 같은지, 이웃 요청이 정말 그대로인지, 다른 프로필의 K/V를 물려받지 않는지는 밖에서 재야 한다.

오류가 도착하는 모양은 엔진마다 다르다. vLLM은 실패한 요청의 출력을 오류로 바꾸고 token을 내보내지 않는다([L379-L409](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/vllm/livectl_vllm/patches.py#L379-L409)). SGLang은 요청을 중단 상태로 끝낸다([L238-L264](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/sglang/livectl_sglang/plugin.py#L238-L264)). 부속 기록에 따르면 SGLang의 `/generate`를 스트리밍으로 부르면 HTTP 상태는 200이고, 오류는 마지막 조각의 `finish_reason`에 `abort`로 실린다. 상태 코드만 보는 client는 이 실패를 성공으로 센다.

플러그인이 실리는 규칙도 바닥에 영향을 준다. vLLM v0.35.0은 `VLLM_PLUGINS`를 정하지 않으면 설치된 일반 플러그인을 **모두** 싣는다([L36-L74](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/plugins/__init__.py#L36-L74)). 패키지를 설치한 환경에서 변수만 비워 둔 서버는 "플러그인 없는 서버"가 아니다. 그래서 기준 기록은 설치하기 전에 뜬다.

## 84.11 실습 1: 횟수만으로 다시 계산한다

논문의 표에 적힌 횟수만 있으면 돌릴 수 있는 계산이다. 11회 대조의 $p$, 불일치 0건의 상한, 조향 효과 차이의 구간을 차례로 낸다.

```python
from fractions import Fraction
from math import comb, sqrt

def sign_p(win, lose):                                  # 비긴 짝은 뺀 정확한 양측 부호검정
    n, k = win + lose, max(win, lose)
    return float(min(1, Fraction(2 * sum(comb(n, i) for i in range(k, n + 1)), 2 ** n)))

runs = {"E2B BF16 CUDA": (235, 236), "E2B BF16 Metal": (225, 244), "E2B FP16 Metal": (217, 251),
        "E4B BF16 CUDA": (212, 247), "E4B BF16 Metal": (215, 243), "E4B FP16 Metal": (189, 257),
        "12B BF16 CUDA": (233, 238), "12B BF16 Metal": (220, 251), "31B 4bit CUDA": (174, 210),
        "31B BF16 Metal": (176, 211), "31B-Base BF16 Metal": (203, 253)}
print("점수 상위 채널 : 활동을 맞춘 무작위 채널")
for name, (w, l) in runs.items():
    print(f"  {name:20s} {w}:{l}  비김 {472 - w - l:2d}  p={sign_p(w, l):.4f}")
print("불일치 0건일 때 불일치율의 95% 상한")
for what, n in (("시도 576건을 모두 독립으로 보면", 576), ("prompt 24개만 독립으로 보면", 24)):
    print(f"  {what}: {100 * (1 - 0.05 ** (1 / n)):.2f}%")
print("더하기에서 오른 비율의 차이 (vLLM - 기준, SGLang - 기준)")
for w in (111, 109):
    p, q, n = w / 184, 108 / 184, 184
    se = sqrt(p * (1 - p) / n + q * (1 - q) / n)
    print(f"  {100 * (p - q):+.1f}%p, 95% 구간 [{100 * (p - q - 1.96 * se):+.1f}, {100 * (p - q + 1.96 * se):+.1f}]%p")
```

```text
점수 상위 채널 : 활동을 맞춘 무작위 채널
  E2B BF16 CUDA        235:236  비김  1  p=1.0000
  E2B BF16 Metal       225:244  비김  3  p=0.4059
  E2B FP16 Metal       217:251  비김  4  p=0.1271
  E4B BF16 CUDA        212:247  비김 13  p=0.1124
  E4B BF16 Metal       215:243  비김 14  p=0.2070
  E4B FP16 Metal       189:257  비김 26  p=0.0015
  12B BF16 CUDA        233:238  비김  1  p=0.8538
  12B BF16 Metal       220:251  비김  1  p=0.1668
  31B 4bit CUDA        174:210  비김 88  p=0.0739
  31B BF16 Metal       176:211  비김 85  p=0.0838
  31B-Base BF16 Metal  203:253  비김 16  p=0.0217
불일치 0건일 때 불일치율의 95% 상한
  시도 576건을 모두 독립으로 보면: 0.52%
  prompt 24개만 독립으로 보면: 11.73%
더하기에서 오른 비율의 차이 (vLLM - 기준, SGLang - 기준)
  +1.6%p, 95% 구간 [-8.4, +11.7]%p
  +0.5%p, 95% 구간 [-9.5, +10.6]%p
```

첫 묶음의 열한 줄이 84.7절의 문장을 떠받친다. 11회 모두 왼쪽 수가 오른쪽보다 작다. 비긴 짝의 수도 눈여겨본다. 31B 지시 조정 모델의 두 회에서는 472쌍 가운데 88쌍과 85쌍이 비겼다. KL이 기록한 자릿수에서 같았다는 뜻으로, 이 모델에서는 채널 하나를 밀어도 거의 아무 일이 없는 때가 많았다는 신호다. 부호검정은 비긴 짝을 버리므로 이 정보를 따로 적어야 한다.

## 84.12 실습 2: 장난감 엔진 둘과 고장 셋

같은 가중치를 쓰는 작은 모델을 두 "엔진"으로 돌린다. 두 엔진의 차이는 하나뿐이다. 행렬곱을 한 번에 더하느냐, 네 조각으로 나눠 조각마다 BF16으로 반올림하며 더하느냐다. 실제 엔진에서 커널의 융합이나 분할이 다를 때 생기는 일을 흉내 낸 것이다. 개념은 무작위 벡터이므로 언어적인 뜻은 없다.

여기에 일부러 넣은 고장 셋을 더한다. 눈금이 15% 큰 감시기, 합류한 **뒤**의 값을 읽는 감시기, 옆 요청의 행을 읽는 감시기다. 어느 지표가 어느 고장을 놓치는지 본다.

```python
import torch

torch.manual_seed(3); torch.set_num_threads(1)
L, H, C, N, V = 6, 256, 59, 6, 512                 # 층, 폭, 개념, 한쪽 문장 수, 어휘
F64 = torch.float64
bf = lambda t: t.to(torch.bfloat16).to(F64)        # BF16 눈금으로 반올림
rnd = lambda *s: torch.randn(*s, dtype=F64)
W = [[rnd(H, H) / H**.5, rnd(H, H) / H**.5] for _ in range(L)]
head, common, U = rnd(H, V) / H**.5, rnd(H), rnd(C, 8) @ rnd(8, H) / 8**.5 + rnd(C, H)

def sentences(seed):                               # [개념, 쪽(목표·반대), 문장] 순서로 편 입력
    g = torch.Generator().manual_seed(seed)
    side = torch.stack([U, -U], 1)[:, :, None]
    return (16 * common + .1 * side + .3 * torch.randn(C, 2, N, H, generator=g, dtype=F64)).reshape(-1, H)

def mul(x, w, pieces):                             # 같은 곱셈. 몇 조각으로 나눠 더하는지만 다르다
    out = 0
    for i in torch.arange(H).chunk(pieces): out = bf(out + bf(x[:, i] @ w[i]))
    return out

def forward(x, pieces, late=False):
    h, ys = bf(x), []
    for pair in W:
        for w, act in zip(pair, (torch.tanh, torch.nn.functional.silu)):
            y = mul(act(bf(h / h.pow(2).mean(-1, keepdim=True).sqrt())), w, pieces)
            h = bf(h + y); ys.append(h if late else y)       # late: 합류한 뒤를 읽는 결함
    return torch.stack(ys).reshape(2 * L, C, 2, N, H), torch.log_softmax(h @ head, -1)

def scan(engine):
    y = engine(train)[0]; m, var = y.mean(3), y.var(3, unbiased=False).mean(2)
    d = m[:, :, 0] - m[:, :, 1]; u = d / d.norm(dim=-1, keepdim=True)
    return {"u": u, "score": d.abs() / var.sqrt(), "p": (m * u[:, :, None]).sum(-1),
            "G": torch.einsum("aih,ajh->ij", u, u) / (2 * L)}

def probe(engine, s):                              # 기준 엔진이 만든 방향과 눈금으로 읽는다
    y, lp = engine(held); p = (y * s["u"][:, :, None, None]).sum(-1)
    p1, p0 = s["p"][..., 0, None, None], s["p"][..., 1, None, None]
    return ((p - p0) / (p1 - p0)).mean(0), lp

corr = lambda a, b: float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1])
auroc = lambda z: (z[:, 0, :, None] > z[:, 1, None, :]).double().mean((1, 2))
flat = lambda t: t.permute(1, 0, 2).reshape(C, -1)
tau = torch.arange(1, 9, dtype=F64) / 10
verdict = lambda z: z[..., None] >= tau
def jaccard(a, b, k=16):
    A, B = flat(a).topk(k).indices, flat(b).topk(k).indices
    n = torch.stack([torch.isin(x, y).sum() for x, y in zip(A, B)]); return float((n / (2 * k - n)).mean())

train, held, pair = sentences(1), sentences(2), torch.triu_indices(C, C, 1)
ref, other = (lambda x: forward(x, 1)), (lambda x: forward(x, 4))
def shifted(x): y, lp = other(x); return y.roll(1, 1), lp    # 옆 요청의 행을 읽는 결함
S, (z0, lp0) = scan(ref), probe(ref, scan(ref))
print("case      bit verdict max|dz|    r(z)     cos    r(G) auroc top1")
for name, engine, gain in (("same", ref, 1), ("order", other, 1), ("gain1.15", other, 1.15),
                           ("after", lambda x: forward(x, 4, True), 1), ("neighbor", shifted, 1)):
    T, (z, lp) = scan(engine), probe(engine, S); z = z * gain
    dz, miss = (z - z0).abs(), verdict(z) != verdict(z0)
    bit, top = (lp == lp0).all(-1).sum(), (flat(S["score"]).argmax(1) == flat(T["score"]).argmax(1)).sum()
    cos, rG = (S["u"] * T["u"]).sum(-1).mean(), corr(S["G"][pair[0], pair[1]], T["G"][pair[0], pair[1]])
    print(f"{name:8s} {int(bit):4d} {int((~miss).sum()):7d} {float(dz.max()):7.4f} {corr(z, z0):7.4f} {float(cos):7.4f}"
          f" {rG:7.4f} {int((auroc(z) == auroc(z0)).sum()):5d} {int(top):4d}")
    if name == "order":
        near, keep, kl = (z0[..., None] - tau).abs() <= dz.max(), T, float((lp0.exp() * (lp0 - lp)).sum(-1).max())
        note = int(miss.sum()), int((miss & near).sum()), int(near.sum())
print(f"order: 어긋난 판정 {note[0]}건, 그중 문턱 가까이 {note[1]}건 (가까운 자리 {note[2]}곳)")
print(f"order: 첫 token KL 최대 {kl:.4f}")
print(f"order: 상위 16 겹침. 점수 순 {jaccard(S['score'], keep['score']):.3f}, 성분 크기 순 {jaccard(S['u'].abs(), keep['u'].abs()):.3f}")
```

PyTorch 2.14.0 CPU에서 돌린 출력이다.

```text
case      bit verdict max|dz|    r(z)     cos    r(G) auroc top1
same      708    5664  0.0000  1.0000  1.0000  1.0000    59   59
order       0    5638  0.0172  0.9999  0.9948  0.9996    59   41
gain1.15    0    5529  0.1638  0.9999  0.9948  0.9996    59   41
after       0    2893 46.2081  0.0212  0.0476  0.9652    20    0
neighbor    0    3288  0.7443  0.0724  0.0151 -0.0134     6    0
order: 어긋난 판정 26건, 그중 문턱 가까이 26건 (가까운 자리 182곳)
order: 첫 token KL 최대 0.0006
order: 상위 16 겹침. 점수 순 0.624, 성분 크기 순 0.793
```

열은 왼쪽부터 비트 동일한 문장 수(708개 중), 같은 판정 수(탐침값 708개를 문턱 여덟 개로 자른 5,664건 중), 최대 $\lvert\Delta z\rvert$, 탐침값의 상관, 방향 cosine의 평균, 관계 상관, AUROC가 같은 개념 수와 1위 채널이 같은 개념 수(각각 59개 중)다. 비트 비교는 장난감 어휘 512개의 logprob을 모두 본다. 줄마다 읽을 것이 있다.

- `same`: 같은 엔진을 다시 돌린 바닥이다. 모든 칸이 꼭 같아야 한다. 이 줄이 깨지면 아래 줄은 읽지 않는다.
- `order`: 덧셈 순서만 다르다. 비트 동일한 문장이 하나도 없다. 방향 cosine은 0.995, 관계 상관은 0.9996이고 AUROC는 59개 모두 같다. 그런데 1위 채널은 41/59만 같다. 고장이 아닌데도 1등급과 채널 순위는 떨어진다. 논문의 세 엔진 표와 같은 모양이다.
- `gain1.15`: `order`에 눈금 고장을 더했다. 상관, cosine, 관계, AUROC, 1위 채널이 바로 윗줄과 똑같다. 고장을 알리는 것은 어긋난 판정 135건과 열 배쯤 커진 최대 차이뿐이다. 4등급의 지표를 아무리 많이 모아도 눈금 고장은 보이지 않는다.
- `after`: 합류한 뒤를 읽는다. 관계 상관 0.965는 얼핏 합격으로 보인다. 누적된 흐름에도 개념의 관계는 들어 있기 때문이다. 방향 cosine 0.048과 판정이 고장을 드러낸다.
- `neighbor`: 옆 요청의 행을 읽는다. 모든 지표가 무너진다. 눈에 띄는 고장이라 오히려 덜 위험하다.

표 아래 첫 줄은 84.3절의 보조정리를 확인한다. 어긋난 26건은 모두 기준값이 문턱에서 최대 차이 0.0172 안에 있던 자리다. 그런 자리는 182곳이었으므로, 가까이 있다고 꼭 뒤집히는 것은 아니다. `16 * common`의 16을 4로 줄여 보라. 모든 문장에 공통인 성분이 작아져 개념 신호가 BF16 눈금에 견주어 커지고, 1위가 같은 개념이 41개에서 50개로 늘어난다.

## 84.13 실습 3: 내 서버를 인수한다

이제 실제 서버다. GPU 한 장과 Gemma 4 E4B, vLLM 0.35.0 또는 SGLang 1.0.1이 필요하다. **이 절차는 이 책이 GPU에서 돌려 보지 않았다.** 그래서 출력은 싣지 않고 기대 관측만 적는다. 스크립트의 판정 논리는 따로 점검했다. 장난감 모델 위에서 livectl의 `Core`와 HTTP 경로를 CPU로 돌리는 가짜 서버를 만들어 두 엔진의 요청 형식으로 통과하는지 보고, 이름공간 보호를 끈 경우, 출구가 불리지 않는 경우, 옆 요청의 행에 조향이 새는 경우, 플러그인이 반올림을 바꾸는 경우, 조향을 받지 않아야 할 서버가 옆문으로 받는 경우에 각각 떨어지는지 확인했다.

개념은 해가 없는 주제로 고른다. 요리 문장 여섯 개와 날씨 문장 여섯 개로 방향을 만든다. 문장이 적어 방향은 거칠지만, 이 실습이 묻는 것은 개념을 잘 읽는지가 아니라 엔진이 같은 일을 하는지다.

```sh
git clone https://github.com/ziozzang/livectl
git -C livectl checkout e695b735c178cfb699b22fac8f5daeb0923b6641
export PYTHONPATH=$PWD/livectl/tests
SERVE="vllm serve google/gemma-4-E4B-it --served-model-name g4 --host 127.0.0.1 --port 8100 \
       --dtype bfloat16 --enable-prompt-tokens-details"

# 1. 플러그인을 설치하기 전에 기준 기록을 뜬다
$SERVE                                              # 다른 터미널에서
python accept.py vllm record

# 2. 서버를 내리고 설치한 뒤, 조향 연산을 녹화하지 않는 수준으로 인수한다
pip install ./livectl/core ./livectl/vllm
VLLM_PLUGINS=livectl LIVECTL_GRAPH_LEVEL=probe LIVECTL_GRAPH_LOOPS=0 $SERVE      # 두 변수의 까닭은 84.14절
python accept.py vllm accept

# 3. 조향이 필요한 서버만 이 수준으로 다시 인수한다
VLLM_PLUGINS=livectl LIVECTL_GRAPH_LEVEL=steer $SERVE
python accept.py vllm accept

# 4. 서버를 내린 뒤, batch 구성을 고정할 수 있는 오프라인 엔진으로
VLLM_PLUGINS=livectl python accept.py vllm batch
```

SGLang은 `./livectl/sglang`을 설치하고 `python -m sglang.launch_server --model-path google/gemma-4-E4B-it --host 127.0.0.1 --port 8200`으로 띄운다. 첫 인자는 `sgl`이다. 한 HTTP 요청에 입력과 입력별 설정을 함께 넣을 수 있어 섞은 batch까지 `accept`에서 끝난다. vLLM은 HTTP로 따로 보낸 요청이 어느 step에 묶일지 정할 수 없으므로 4번이 따로 있다. 이 client의 오프라인 엔진은 즉시 실행이 기본값이라, 4번은 그래프 모드의 격리까지 보이지는 않는다.

`accept.py`는 다음과 같다. 요청을 보내고 표를 만드는 부분은 저장소의 시험용 client [`lcclient.py`](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/tests/lcclient.py#L71-L238)를 쓴다.

```python
# accept.py    PYTHONPATH=livectl/tests python accept.py <vllm|sgl> <record|accept|batch>
import base64, json, os, struct, sys, uuid
import numpy as np
from lcclient import Client, OfflineVllm, chat_ids, kl_topk

eng, stage, SITES = sys.argv[1], sys.argv[2], os.environ.get("SITES", "10-30")
REF, TOPIC, LEDGER = f"ref_{eng}.json", f"topic_{eng}.json", f"ledger_{eng}_{stage}.json"
COOK = ["어제 저녁에 된장국을 끓였다.", "아침마다 달걀을 부친다.", "할머니가 김치를 담그셨다.",
        "주말에 빵 반죽을 치댔다.", "점심으로 국수를 삶았다.", "동생이 감자를 볶았다."]
SKY = ["어제 저녁에 소나기가 내렸다.", "아침마다 안개가 낀다.", "산 너머로 구름이 몰려왔다.",
       "주말에 찬 바람이 불었다.", "점심 무렵 하늘이 갰다.", "새벽에 서리가 내렸다."]
COOK2, SKY2 = ["양념에 고기를 재웠다.", "호박을 얇게 썰었다."], ["오후 내내 눈이 왔다.", "저녁 하늘에 번개가 쳤다."]
ASK = [chat_ids(f"{w}에 대해 두 문장으로 설명해 줘.") for w in
       "도서관 자전거 우체국 시계 지도 다리 연필 창문 계단 온도계 달력 나침반".split()]
KW = dict(logprobs=20, ignore_eos=True, cold=True)      # cold: 요청마다 새 salt. 접두사 적중을 없앤다
tags = lambda n: [f"t-{uuid.uuid4().hex[:12]}" for _ in range(n)]
exact = lambda r: json.dumps([r["token_ids"], [sorted(s.items()) for s in r["logprobs"]]])
count = lambda a, b: sum(x == y for x, y in zip(a, b))
ledger = []

def note(item, seen, want, ok):
    ledger.append({"item": item, "seen": seen, "want": want, "ok": bool(ok)})
    print(f"{'통과' if ok else '실패'}  {item}: {seen} (기대: {want})", flush=True)

def good(rows):                                         # 오류를 판정에 섞지 않는다
    for r in rows:
        if r["status"] != 200 or r.get("error"):
            sys.exit(f"요청 실패, 인수 중단: HTTP {r['status']} {r.get('error')}")
    return rows

def finish():
    json.dump(ledger, open(LEDGER, "w"), ensure_ascii=False, indent=1)
    sys.exit(0 if all(r["ok"] for r in ledger) else 1)

def capture(texts):                                     # 문장마다 모든 출구의 마지막 token 값
    rows = good(c.gen([chat_ids(t) for t in texts], 1, tags=tags(len(texts)), extras={"lc_capture": "0-999"}, cold=True))
    k = [r.get("captured") for r in rows]
    if None in k: sys.exit("응답은 200인데 판독이 비어 있다. 출구가 불리지 않았다. 인수 중단")
    return k[0]["sites"], np.stack([np.frombuffer(base64.b64decode(x["b64"]), "<f4").reshape(x["shape"]) for x in k])

def cartridge(sites, hi, lo):                           # 79.4절의 방향, rms, 두 눈금을 safetensors로
    head, blob = {}, b""
    for j, site in enumerate(sites):
        m1, m0 = hi[:, j].mean(0), lo[:, j].mean(0)
        d = (m1 - m0) / np.linalg.norm(m1 - m0)
        rms = np.sqrt(np.mean(np.concatenate([hi[:, j], lo[:, j]]) ** 2))
        for key, v in (("B", d[:, None]), ("rms", [rms]), ("proj_norm", [m0 @ d]), ("proj_targ", [m1 @ d])):
            v, at = np.asarray(v, "<f4"), len(blob)
            blob += v.tobytes()
            head[f"layers.{site}.{key}"] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [at, len(blob)]}
    h = json.dumps(head).encode()
    return base64.b64encode(struct.pack("<Q", len(h)) + h + blob).decode()

def push(adapters):
    return {"name": "topic_push", "adapters": adapters,
            "vectors": [{"name": "push", "adapter": "topic", "sites": SITES, "scale": 0.10}]}

def mixed(client):                                      # 같은 batch에서 절반만 조향한다
    a = good(client.gen(ASK, 40, mode="batch", **KW))
    b = good(client.gen(ASK, 40, mode="batch", profiles=[None, "topic_push"] * (len(ASK) // 2), **KW))
    same = [exact(x) == exact(y) for x, y in zip(a, b)]
    note("섞은 batch의 일반 요청이 비트 동일", f"{sum(same[::2])}/{len(same[::2])}", "모두", all(same[::2]))
    note("섞은 batch의 조향 요청이 달라짐", f"{len(same[1::2]) - sum(same[1::2])}/{len(same[1::2])}", "모두", not any(same[1::2]))

if stage == "batch":                                    # vLLM: 서버를 내리고 오프라인 엔진으로
    off = OfflineVllm()
    off.register(push(json.load(open(TOPIC))))
    mixed(off); finish()

c = Client(eng)
if stage == "record":                                   # 플러그인 없는 서버: 엔진 자신의 바닥
    a, b = ([exact(r) for r in good(c.gen(ASK, 40, **KW))] for _ in range(2))
    note("같은 서버에서 두 번", f"{count(a, b)}/{len(a)}", "모두", a == b)
    json.dump(a, open(REF, "w")); finish()

# 1. 상태
status, body = c.lc("GET", "/status")
if status != 200: sys.exit(f"/livectl/status가 {status}. 플러그인이 실리지 않은 채 서버가 떴다")
info = [w["info"] for w in body["workers"]]
print("mode", [i["mode"] for i in info], "site", [i["n_sites"] for i in info])
passes = [i.get("selftest_passes") or {"없음": False} for i in info]
note("시동 자기 시험", passes, "모두 True", info and all(all(p.values()) for p in passes))

# 2. 무해한 주제 방향을 만들고 읽기 전용으로 등록한다
sites, hi = capture(COOK); _, lo = capture(SKY)
adapters = {"topic": {"b64": cartridge(sites, hi, lo)}}
json.dump(adapters, open(TOPIC, "w"))
r = c.register({"name": "topic_read", "adapters": adapters,
                "monitors": [{"name": "topic", "sites": SITES, "threshold": 0.6, "action": "flag"}]})
note("등록", [r["workers"], r["profile"]["digest"]], "worker마다 같은 digest", r["consistent"])
held = good(c.gen([chat_ids(t) for t in COOK2 + SKY2], 1, profiles="topic_read", tags=tags(4), cold=True))
z = [round(h["trace"][0][1][0], 3) for h in held]
note("처음 보는 문장의 z", z, "앞의 둘이 뒤의 둘보다 크다", min(z[:2]) > max(z[2:]))

# 3. 프로필 없는 요청을 플러그인 없는 서버의 기록과 견준다
now, ref = [exact(r) for r in good(c.gen(ASK, 40, **KW))], json.load(open(REF))
first = lambda row: dict(json.loads(row)[1][0])
drift = np.mean([kl_topk(first(x), first(y)) for x, y in zip(ref, now)])      # 상위 20개로 어림한 값
note("프로필 없는 요청이 비트 동일", f"{count(now, ref)}/{len(ref)}, 첫 token KL 평균 {drift:.4f}",
     "모두. vLLM은 probe 수준에서만", now == ref)

# 4. 섞은 batch  5. salt. probe 수준의 서버라면 조향 프로필을 거절해야 한다
status, answer = c.lc("POST", "/profiles", push(adapters))
if status != 200:
    print("조향 프로필 거절:", status, answer)
    side = {**push(adapters), "name": "topic_side", "layer_loops": [{"start": 12, "end": 13, "repeats": 2}]}
    status, answer = c.lc("POST", "/profiles", side)        # 층 반복에 벡터를 실어 보내는 옆문
    note("층 반복에 실은 조향도 거절", status, 400, status == 400)
else:
    if eng == "sgl": mixed(c)
    text = chat_ids(uuid.uuid4().hex + " " + " ".join(COOK + SKY) * 4 + " 이 글을 한 문장으로 줄여 줘.")
    ask = lambda profile, salt=None: good([c.one(text, 8, profile=profile, logprobs=20, ignore_eos=True, salt=salt)])[0]
    own = {p: ask(p, uuid.uuid4().hex)["logprobs"][0] for p in (None, "topic_push")}
    forged = f"lc|topic_push|{answer['profile']['digest']}"
    for name, profile, salt, hit in (("조향", "topic_push", None, False), ("바로 뒤의 일반", None, None, False),
                                     ("일반을 다시", None, None, True), ("조향을 다시", "topic_push", None, True),
                                     ("이름공간을 흉내 낸 일반", None, forged, False)):
        x = ask(profile, salt)
        if x["cached_tokens"] is None: sys.exit("적중 token 수가 응답에 없다. vLLM은 --enable-prompt-tokens-details가 필요하다")
        kl = kl_topk(own[profile], x["logprobs"][0])
        note(f"salt: {name}", f"적중 {x['cached_tokens']}, 자기 기준과 KL {kl:.4f}",
             "적중, KL 0.01 미만" if hit else "적중 16 미만, KL 0.01 미만", (x["cached_tokens"] >= 16) == hit and kl < 0.01)

# 6. 떼기
for name in ("topic_read", "topic_push", "topic_side"): c.unregister(name)
gone = c.one(ASK[0], 4, profile="topic_read")
note("뗀 이름으로 온 요청", gone["status"], 400, gone["status"] == 400)
after = [exact(r) for r in good(c.gen(ASK, 40, **KW))]
note("뗀 뒤의 일반 요청", f"{count(after, now)}/{len(now)}", "등록 중과 같다", after == now)
pids = [w["info"]["pid"] for w in c.status()["workers"]]
note("모델 프로세스", pids, "그대로", pids == [i["pid"] for i in info])
finish()
```

기대 관측은 이렇다. 논문과 livectl 저장소의 기록에서 옮긴 것이며, 이 책이 잰 값이 아니다.

| 항목 | vLLM `probe` | vLLM `steer` | SGLang `steer` |
|---|---|---|---|
| 같은 서버에서 두 번 | 모두 같음 | (기준 기록을 다시 씀) | 모두 같음 |
| 시동 자기 시험 | `decode`, `mixed`가 True | 같음 | `extend`, `decode`가 True |
| 프로필 없는 요청 | 모두 비트 동일 | **떨어지는 것이 정상.** 첫 token KL 평균이 0.001 안팎인지 본다 | 모두 비트 동일 |
| 조향 프로필 등록 | HTTP 400. 층 반복에 실은 것도 400 | 200 | 200 |
| 섞은 batch | 해당 없음 | 4번에서 일반 6/6 동일, 조향 6/6 달라짐 | 6/6, 6/6 |
| salt 다섯 단계 | 해당 없음 | 적중 없음, 없음, 적중, 적중, 없음 | 같음. 대화 틀 머리말 몇 token은 적중할 수 있다 |
| 뗀 뒤 | 그 이름은 400, 일반 요청은 그대로, 프로세스 번호 그대로 | 같음 | 같음 |

vLLM `steer`에서 셋째 줄이 떨어질 때 할 일은 기준을 낮추는 것이 아니다. 이 서버의 프로필 없는 요청에는 3등급만 약속할 수 있다고 적고, 1등급이 필요한 트래픽은 `probe`나 플러그인 없는 서버로 보낸다.

### 통과한 단계가 모두 증거는 아니다

논문의 접두사 시험은 14단계 가운데 14단계가 기대와 맞았다. 보호를 끈 대조 서버에서는 9/14라고 적혀 있다. 논문 본문은 이것을 "9개 요청에 샜다"고 쓰지만, 부속 기록은 "14단계 중 9단계만 통과했다"고 적는다. 부속 기록의 단계표를 `cache_namespace` 함수로 직접 따라가 보면 뒤쪽이 맞다. 보호가 없을 때 기대와 어긋나는 단계는 다섯이다. 조향 바로 뒤의 일반 요청, 다른 프로필, 감시기만 더한 프로필, 같은 이름으로 내용을 바꾼 프로필, 생성 중 제어를 켠 요청이다. 나머지 아홉 단계는 보호가 있든 없든 통과한다.

여기서 배울 것은 수의 정정보다 시험의 설계다. 14/14 가운데 보호가 있다는 증거가 되는 것은 다섯 단계뿐이다. 위 스크립트의 다섯 단계에서도 가르는 것은 "바로 뒤의 일반" 하나이고, "일반을 다시"는 KL로 그것을 다시 확인한다. 나머지는 보호가 지나쳐 cache가 아예 듣지 않는 반대쪽 고장을 잡는다. 인수 시험마다 **고장을 넣었을 때 떨어지는 단계가 어느 것인지** 적어 두면, 통과한 수를 부풀리지 않게 된다. 보호를 끄는 시험은 [35.9절](35-prefix-sharing-hash-partial-block.md)의 조건대로 사용자 트래픽이 없는 시험 서버에서만 한다.

## 84.14 인수 뒤에 필요한 운영 통제

서버를 멈추지 않고 방향을 달고 뗄 수 있다는 것은 양날의 성질이다. 서빙 논문 §5는 요청별 은밀한 조향, 활성값으로 사용자를 분류하는 일, 기록에 남지 않는 지식 수정을 위험으로 들고 네 가지 통제를 요구한다. 고정 commit의 livectl이 어디까지 하고 배포하는 쪽이 무엇을 만들어야 하는지 나눠 적는다.

| 통제 | livectl에 있는 것 | 배포하는 쪽이 만들 것 |
|---|---|---|
| 관리 주소의 인증 | **없다**([README L442](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/README.md#L442)). 서버에 닿는 누구나 등록하고 뗄 수 있다 | 앞단 proxy에서 `/livectl/`을 막고 관리망과 관리자 신원으로만 연다 |
| 요청별 프로필 기록 | 요청 기록에 프로필 이름과 digest가 있다([L208-L226](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L208-L226)). `lc_id`를 붙인 요청만, 메모리에 최근 512건까지 남는다([L62](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L62)) | 요청 ID, digest, 방향 파일의 해시, 서버 수준을 영구 로그에 쓴다. 원시 활성값은 쓰지 않는다 |
| 방향 파일 감사 | 내용의 SHA-256 앞 16자리를 계산한다. 등록 요청은 서버의 파일 경로를 열게 할 수 있다([L96-L104](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L96-L104)) | 승인 목록에 있는 해시만 등록하게 하고, 경로로 등록하는 요청은 앞단에서 거절한다 |
| 즉시 떼기 | `DELETE`는 새 요청에만 듣는다. 돌고 있는 요청은 옛 프로필로 끝까지 간다([L322-L334](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L322-L334)) | 사고 때는 떼기, 진행 중 요청의 정지, 플러그인 없는 서버로 전환을 순서대로 적어 둔다 |

표에 없는 통제가 둘 더 있다. 첫째, 조향이 필요 없는 서버는 조향할 수 **없게** 띄운다. 권한 설정이 뚫려도 할 수 없는 일로 만드는 것이다. `LIVECTL_GRAPH_LEVEL=probe`이면 조향 연산이 녹화되어 있지 않으므로 벡터가 든 프로필은 등록할 때 400으로 거절된다.

이 변수 하나로는 모자란다. 층 반복은 녹화 밖의 하위 batch에서 돌고([82장](82-layer-loops-and-visit-kv.md)), 층 반복과 벡터를 함께 적은 프로필은 그 길로 넘어간다([분기 L673-L683](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/graph.py#L673-L683)). 이 책이 고정 commit의 `GraphCore`를 CPU의 장난감 모델에서 불러 확인했다. `probe` 수준에서 벡터만 적은 프로필은 거절됐지만, 층 반복을 함께 적은 프로필은 벡터까지 등록됐다. 하위 batch를 붙이지 않자 둘 다 거절됐다. 실제 서버에서는 `LIVECTL_GRAPH_LOOPS=0`이 그 일을 한다([vLLM L252-L253](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/vllm/livectl_vllm/patches.py#L252-L253), [SGLang L128](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/sglang/livectl_sglang/plugin.py#L128)). 두 변수를 함께 정하고, 84.13절의 스크립트처럼 옆문까지 두드려 본다. 차단 감시기는 이 구성에서도 들으므로 "아무것도 바꾸지 않는 서버"는 아니다.

둘째, 모델 이름을 믿지 않는다. livectl의 가상 모델은 이름 하나에 프로필과 표본추출 기본값을 묶고, 요청이 그 이름을 부르면 HTTP 프로세스가 본문을 고쳐 프로필을 붙인다([L72-L86](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/http.py#L72-L86)). 편리한 기능이지만 사용자는 모델 이름만 보고 조향 여부를 알 수 없다. 조향한 응답이라는 사실을 사용자에게 알릴지, 알린다면 어디에 표시할지는 배포 전에 정한다.

## 84.15 실패 장면과 반증

| 증상 | 그럴듯한 오해 | 최초 분기 | 반증하는 시험 |
|---|---|---|---|
| 상관 0.9999인데 차단 건수가 다르다 | 문턱 근처의 반올림이다 | 눈금(`proj_norm`, `proj_targ`)이 다르다 | 어긋난 건의 $\lvert z_R-\tau\rvert$를 모두 구한다. 최대 차이보다 큰 것이 있으면 반올림이 아니다 |
| 관계 상관은 높은데 조향이 듣지 않는다 | 엔진이 방향을 무시한다 | 읽는 자리나 채널 순서가 다르다 | site마다 방향 cosine을 구한다 |
| 1위 채널이 대부분 바뀌었다 | 가중치가 다르다 | 점수의 순위가 반올림에 민감하다 | 가중치 해시를 비교하고, 같은 빌드에서 두 번 스캔해 59/59인지 본다 |
| 일반 요청이 비트 동일하지 않다 | 플러그인이 샌다 | 접두사 적중, batch 구성, 컴파일의 융합 | 플러그인 없는 서버끼리 두 번 비교한다. 바닥이 깨끗하면 수준을 `probe`로 내려 다시 본다 |
| 모든 시험이 통과한다 | 인수가 끝났다 | 시험이 떨어질 수 없게 만들어졌다 | 눈금을 1.15배로 바꾼 프로필을 넣어 떨어지는지 본다 |
| 무작위 방향도 답을 100% 바꾼다 | 개념 방향은 효과가 없다 | 지표가 천장에 닿았다 | 문자열 대신 첫 token KL이나 같은 크기의 다른 개념 방향과 견준다 |
| 상태 코드는 모두 200인데 판독이 비어 있다 | 신호가 없는 입력이다 | 플러그인이 실리지 않았거나 중단이 본문에만 실렸다 | `/livectl/status`와 `finish_reason`을 함께 본다 |

범위도 적어 둔다. 논문의 세 엔진 비교는 모델 하나(Gemma-4-E4B-it), GPU 한 장, worker 하나, 개념 59개의 결과다. tensor parallel에서 rank마다 같은 판정을 내는지, 메모리 압박으로 요청이 밀려났다 돌아올 때도 같은지는 시험되지 않았다. 다른 모델에서는 이 장의 표를 인용할 것이 아니라 절차를 다시 돌린다.

## 84.16 연습문제

1. 두 엔진의 탐침값이 최대 0.004 다르다. 하루 100만 step 가운데 기준값이 문턱 $\pm0.004$ 안에 드는 것이 0.3%라면 판정이 어긋날 수 있는 step은 많아야 몇 건인가. 이 수를 줄이는 방법 둘을 적어라. (답의 방향: 3,000건. 문턱을 분포가 성긴 곳으로 옮기거나 유지 시간을 두어 한 step의 흔들림이 행동을 바꾸지 않게 한다.)
2. $z_E=0.9\,z_R+0.05$인 엔진이 있다. $r$와 AUROC는 얼마나 달라지는가. 판정이 바뀌지 않는 문턱이 하나 있다. 얼마인가. (답의 방향: 둘 다 그대로. $0.9\tau+0.05=\tau$에서 $\tau=0.5$다.)
3. 규칙이 켜진 요청 97건이 모두 약속한 step에서 달라졌다. 97건은 prompt 24개에 규칙 여섯 개를 적용한 144건 가운데 나온 것이다. 95% 상한을 97로 계산한 값과 24로 계산한 값을 구하고, 보고서에 어느 쪽을 쓸지 까닭과 함께 적어라. (답의 방향: 3.0%와 11.7%.)
4. 84.6절의 표에서 엔진 $E$의 `3.015625`를 3으로 되돌리고, 반대쪽의 `3`을 한 눈금 올려 보라. 점수는 커지는가, 작아지는가. 분자와 분모가 각각 어떻게 움직이는지로 설명하라. (답의 방향: 평균 차이는 줄고 흩어짐은 커져 점수가 2.203으로 떨어진다.)
5. 묶음 스캔을 $B=16$으로 하면 vLLM은 몇 초가 걸릴지 84.9절의 모형으로 예측하라. 실제로 재어 크게 다르면 모형의 어느 가정을 먼저 의심하겠는가. (답의 방향: $708\times(68.3/16+5.6)$ ms, 약 7.0초. 문장 길이가 달라 생기는 padding과 GPU 메모리 대역폭의 포화를 본다.)
6. 84.13절의 스크립트에 고장 하나를 더 잡는 단계를 넣어라. 고장은 "worker 둘 가운데 하나가 옛 프로필을 들고 있다"이다. 어떤 응답 필드를 보고, 이 단계가 정말 떨어지는지 어떻게 확인하겠는가.

## 84.17 부를 닫으며, 다음 장으로

79장에서 모델 내부에 관찰과 조절의 문을 낼 정확한 길목을 정했고, 80–83장에서 그 문을 고속 녹화된 그래프 안에 심고, 실시간 판정 고리와 잇고, 층을 되풀이하는 계산과 멈추지 않는 서버의 빈틈 학습으로 넓혔다. 그리고 마지막 84장에서는 그렇게 빚어낸 산출물이 다른 추론 엔진으로 건너가서도 똑같은 일을 해내는지 검증하는 인수 절차를 세웠다. 그 답은 막연한 "같다"나 "다르다" 한마디가 아니라, 항목마다 요구 등급과 비교 상대와 독립 표본 분모가 또렷이 적힌 성적표다.

이 부의 산출물은 프로필 하나의 원장이다. 빈칸은 "해당 없음"이 아니라 "재지 않음"으로 적는다.

```yaml
profile: {name: null, digest: null, adapter_sha256: null, concept: null}
built_with: {checkpoint_revision: null, dtype: null, chat_template_digest: null, engine: null, build: null, device: null}
exits: {sites: null, scale: null, proj_norm_source: null}                       # 79장
instrumentation: {level: null, selftest: null, ms_per_token_vs_plugin_free: null}  # 80장
control: {rule: null, timing: null, hold: null, max_abs_dz: null, share_within_dz_of_threshold: null}  # 81장
isolation: {namespace: null, discriminating_steps_passed: null, cobatch_bit_identical: null}  # 35.9절
equivalence:
  - {item: null, counterpart: null, grade: null, floor: null, result: null, independent_units: null}
not_portable: {param_ids: {rebuild_on_change_of: [engine, build, device, dtype]}}
operations: {admin_auth: null, digest_logged: null, approved_hashes: null, rollback_tested_at: null}
unmeasured: []
```

엔진이 같은 값을 보여 준다는 것과 그 값이 무엇을 뜻하는지는 다른 질문이다. 세 엔진이 똑같이 0.75를 읽어도, 0.75가 정말 그 개념인지, 단어 몇 개의 흔적인지는 이 장의 어떤 시험도 답하지 않는다. 다음 장은 2권에 있다. [2권 31장](/books/volume-2/chapters/31-reading-internal-state/)이 대조군과 처음 보는 문장으로 그 질문을 이어받고, [2권 34장](/books/volume-2/chapters/34-boundaries-and-write-leverage/)이 채널 하나가 스위치처럼 듣는 드문 경우와 그 증거의 한계를 다룬다. 처음 읽은 원전을 어떤 칸에 옮겨 적을지는 [78장](78-official-doc-paper-source-reading-ledger.md)의 원장에 두 논문의 카드로 정리했다.
