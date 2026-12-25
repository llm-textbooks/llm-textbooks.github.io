# 합성 잔차에서 내부 측정 다섯 단계를 판정한다

> **이 장의 킥** — 수십억 매개변수 모델의 내부를 재는 도구가 진짜 신호를 읽는 것인지 착시에 속는 것인지는, 우리가 **미리 정답과 함정(좌표 회전·허브 좌표·휘어진 평면·배율 왕복)을 직접 심어 놓은 작은 합성 공간**에 그 도구를 넣어 채점해 보면 단 몇 초 만에 판가름 난다.
>
> - **왜 읽는가:** 31–35장에서 배운 대조 스캔, 직교 회전 불변성, 허브 좌표 부호 착시, 2차원 평면 지우기, 가중치 배율 착시라는 다섯 가지 측정 원리와 반분 바닥(split-half floor) 규칙을 GPU나 거대 모델 파일 없이 내 컴퓨터 CPU에서 한 번에 실행하고 변이 주입으로 검증하게 해 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 실제 모델의 내부 활성값이나 체크포인트 가중치 차이를 분석하는 스크립트를 짜기 직전에 내 측정 코드와 판정 문턱이 올바로 작동하는지 영점 조절을 할 때 · **건너뛰어도 될 때** — 각 단계의 수식 배경이 낯설다면 [31장](../chapters/31-reading-internal-state.md)부터 [35장](../chapters/35-post-training-weight-tomography.md) 중 막히는 장의 유도를 먼저 읽고 돌아오면 훨씬 선명하게 읽힌다.

[31장](../chapters/31-reading-internal-state.md)부터 [35장](../chapters/35-post-training-weight-tomography.md)까지는 모델 안을 재는 법과 착시에 속지 않는 법을 한 가지씩 다룬다. 이 실습은 그 다섯 가지 핵심 원리를 파이썬 파일 하나에서 차례로 판정한다. 실제 거대 모델 대신 우리가 **정답을 미리 심어 놓은** 합성 잔차를 쓴다. 정답을 알고 있기 때문에 측정 도구가 제대로 맞혔는지 정확히 채점할 수 있고, 도구를 일부러 망가뜨렸을 때 어느 단계가 가장 먼저 경보를 울리는지도 눈으로 확인할 수 있다.

GPU도 모델 파일도 필요 없다. PyTorch CPU로 몇 초면 끝난다. 결과는 장난감 자료에 대한 것이며 어떤 언어 모델의 성질도 증명하지 않는다. 확인하는 것은 자와 판정 절차다.

| 단계 | 묻는 것 | 배경이 되는 장 |
|---|---|---|
| 1 | 대조 스캔이 찾은 방향이 정답과 같은가 | [31장](../chapters/31-reading-internal-state.md) |
| 2 | 좌표축을 돌려도 남는 것과 사라지는 것은 무엇인가 | [32장](../chapters/32-representation-geometry-and-transfer.md) |
| 3 | 편집이 개념을 건드렸는가, 허브 좌표만 겹쳤는가 | [33장](../chapters/33-alignment-as-a-low-rank-layer.md) |
| 4 | 한 축으로 지우면 무엇이 남는가 | [34장](../chapters/34-boundaries-and-write-leverage.md), [1권 79장](/books/volume-1/chapters/79-residual-branch-exit-taps/) |
| 5 | 두 갱신이 정말 반대인가, 배율 때문에 그렇게 보이는가 | [35장](../chapters/35-post-training-weight-tomography.md) |

식은 [Jung, Shared Maps, Thin Veneers, and Pinpoint Switches v1](https://arxiv.org/abs/2612.33897v1)의 식 (2)·(4)·(12)와 명제 2·5를 작은 크기로 옮긴 것이다. 이 논문은 동료 심사를 거치지 않은 사전 공개본이고 저자는 이 책의 저자와 같은 사람이다. 합성 자료, 문턱, 출력은 모두 이 책의 것이다.

## 정답을 어떻게 심었는가

폭 $H=64$인 가지 출구값을 만든다. 개념은 셋이고 각각 단위 방향 $u_0,u_1,u_2$를 가진다. 개념 $i$가 켜진 문장의 출구값은 $+1.5u_i$에, 꺼진 문장은 $-1.5u_i$에 잡음을 더한 것이다.

```mermaid
flowchart TB
  U["정답 방향 셋과 허브 좌표 둘"] --> A["모델 A: 출구값 = ±1.5 u + 잡음"]
  A -- "모든 상태를 Q로 회전" --> B["모델 B"]
  A --> S1["1단계 스캔"]
  S1 --> S2["2단계 두 모델 비교"]
  B --> S2
  S2 --> S3["3단계 허브, 4단계 지우기, 5단계 배율"]
```

함정 두 개를 함께 심었다.

- **허브 좌표.** 5번과 40번 좌표는 어느 문장에서나 다른 좌표의 세 배로 흔들린다. 개념 0은 두 좌표를 $(+,+)$로, 개념 2는 $(+,-)$로 쓴다. 두 방향은 서로 직교하지만 좌표별 크기만 보면 허브에서 똑같아 보인다.
- **회전.** 모델 B는 모델 A의 모든 상태에 같은 직교행렬 $Q$를 곱한 것이다. 개념 사이의 각도는 같고 좌표의 뜻만 다르다.

## 문장이 몇 개면 되는가

돌리기 전에 손으로 어림한다. 켜진 문장과 꺼진 문장의 평균 차이는 신호 $3u_i$에 잡음 평균의 차이를 더한 것이다. 좌표 $c$의 잡음 분산이 $\sigma_c^2$이고 문장이 한쪽에 $n$개면 차이의 분산은 $2\sigma_c^2/n$이다. 잡음의 표준편차는 62개 좌표에서 0.6, 허브 두 좌표에서 1.8이므로 분산의 합은 $62\times0.36+2\times3.24=28.8$이다. 잡음 벡터의 길이 제곱은 평균 $2\times28.8/n=57.6/n$, 신호의 길이 제곱은 9이므로

$$
\cos(\hat u,u)\approx\frac{1}{\sqrt{1+\frac{57.6/n}{9}}}=\frac{1}{\sqrt{1+6.4/n}}
$$

이다. $n=10$이면 0.781, $n=200$이면 0.984다. 문장 열 개로 뽑은 방향은 정답에서 39도쯤 벗어난다. 출력의 마지막 표가 이 어림을 확인한다.

## 판정 규칙을 먼저 적는다

문턱은 결과를 보기 전에 정하고, 가능하면 고정된 숫자 대신 **바닥**과 견준다. 바닥은 같은 모델을 같은 조건으로 두 번 재었을 때 저절로 생기는 차이다. 바닥도 한 번만 재면 흔들리므로 여덟 번 재어 평균한다.

| 단계 | 통과 조건 | 까닭 |
|---|---|---|
| 1 | 정답과의 cosine > 0.95, 새 문장 AUROC > 0.85 | $n=400$이면 어림식이 0.992다 |
| 2 | 두 모델의 Gram 차이가 바닥의 1.5배 미만 | 회전은 각도를 바꾸지 않으므로 바닥만큼만 달라야 한다 |
| 2 | 두 모델에서 뽑은 방향의 원시 cosine이 $4/\sqrt H=0.5$ 미만 | 무작위 방향의 cosine은 표준편차가 $1/\sqrt H$다 |
| 2 | 같은 모델의 상위 채널 겹침은 바닥의 0.8배 초과, 두 모델은 0.5배 미만 | 겹침의 기준은 1이 아니라 바닥이다 |
| 3 | 개념 2의 부호 없는 집중 > 2, 부호 있는 집중 < 1, 개념 0은 > 5 | 무작위 방향이면 둘 다 1 근처다 |
| 4 | Rank-1 뒤 절반 넘게 남고 Rank-2 뒤 0 | 신호가 평면 위를 고르게 움직인다 |
| 5 | 원시 cosine < −0.6, 정규화 뒤 절댓값 < 0.1 | 배율 1.15에서 손계산이 −0.708이다 |

3단계의 두 집중은 다음과 같다. 편집 $\Delta W$의 행마다 에너지 비율을 $e_c$, 왼쪽 특이벡터를 $b$라 하면

$$
\rho_{\text{부호 없음}}=\sqrt{H\sum_c u_c^2e_c},\qquad \rho_{\text{부호 있음}}=\sqrt{H}\,|\langle b,u\rangle|
$$

이다. $u$가 무작위 단위벡터이면 $u_c^2$의 기대가 $1/H$이고 $\sum_ce_c=1$이므로 앞의 값은 1 근처다. 뒤의 값도 $\langle b,u\rangle^2$의 기대가 $1/H$라 제곱평균이 1이다. 첫 식은 $u_c$를 제곱하는 순간 부호를 잃는다. 둘째 식은 더한 뒤에 제곱하므로 $(+,+)$와 $(+,-)$를 구별한다.

## 전체 코드

```python
import math, torch

torch.set_num_threads(1)
H, N, TOP, REP = 64, 400, 8, 8            # 은닉 폭, 한쪽 문장 수, 견줄 상위 채널 수, 바닥을 재는 횟수
HUB = [5, 40]                             # 어느 문장에서나 크게 움직이는 허브 좌표 둘
F64, gen = torch.float64, torch.Generator()
rand = lambda *s: torch.randn(*s, generator=gen, dtype=F64)
unit = lambda v: v / v.norm(dim=-1, keepdim=True)
cos = lambda a, b: float(unit(a.flatten()) @ unit(b.flatten()))
frame = lambda n, k: torch.linalg.qr(rand(n, k))[0].T          # 길이 n인 정규직교 행벡터 k개

def truth():
    """정답을 아는 세 방향. 개념 0과 2는 허브 좌표를 같은 크기로 쓰지만 한쪽은 부호가 다르다."""
    e = frame(H, 4).clone(); e[:, HUB] = 0
    b0, b1, b2, b3 = torch.linalg.qr(e.T)[0].T
    plus, minus = torch.zeros(H, dtype=F64), torch.zeros(H, dtype=F64)
    plus[HUB] = 1 / math.sqrt(2); minus[HUB[0]], minus[HUB[1]] = 1 / math.sqrt(2), -1 / math.sqrt(2)
    return torch.stack([unit(b0 + 1.2 * plus), unit(0.5 * b0 + b1), unit(b2 + 1.2 * minus)]), torch.stack([b1, b3])

def sample(U, i, sign, n, Q=None):
    """개념 i가 켜진(+1) 또는 꺼진(-1) 문장 n개의 가지 출구값. Q를 주면 좌표축을 돌린 모델이다."""
    noise = 0.6 * rand(n, H); noise[:, HUB] *= 3
    y = 1.5 * sign * U[i] + noise
    return y if Q is None else y @ Q.T

scan = lambda pos, neg: unit(pos.mean(0) - neg.mean(0))
scans = lambda U, n, Q=None: torch.stack([scan(sample(U, i, 1, n, Q), sample(U, i, -1, n, Q)) for i in range(3)])
auroc = lambda p, n: float((p[:, None] > n[None]).double().mean())          # 짝을 지었을 때 이길 확률
def reads(U, D, Q=None): return min(auroc(sample(U, i, 1, N, Q) @ D[i], sample(U, i, -1, N, Q) @ D[i]) for i in range(3))
def overlap(A, B):                                                         # 상위 채널 집합의 Jaccard, 세 개념 평균
    top = lambda v: set(v.abs().topk(TOP).indices.tolist())
    return sum(len(top(a) & top(b)) / len(top(a) | top(b)) for a, b in zip(A, B)) / 3
gram_gap = lambda A, B: float((A @ A.T - B @ B.T).abs().max())

def experiment(mutation=None):
    gen.manual_seed(31); U, plane = truth(); Q = frame(H, H); log = []
    def judge(stage, name, value, ok): log.append((stage, name, value, bool(ok)))

    # 1. 대조 스캔: 찾은 방향이 정답과 가까운가, 스캔에 쓰지 않은 문장을 가르는가
    D = scans(U, N)
    near = min(cos(D[i], U[i]) for i in range(3)); judge(1, "정답과의 cos (최소)", near, near > 0.95)
    held = reads(U, D); judge(1, "새 문장 AUROC (최소)", held, held > 0.85)

    # 2. 모델 B는 모든 상태를 Q로 돌린 모델이다. 기준은 같은 모델을 같은 조건으로 두 번 잰 바닥이다
    B = scans(U, N, Q)
    twice = lambda f, n, Q2=None: sum(f(scans(U, n), scans(U, n, Q2)) for _ in range(REP)) / REP
    floor_gap, floor_top = twice(gram_gap, N), twice(overlap, N // 4)
    g = twice(gram_gap, N, Q) / floor_gap; judge(2, "두 모델의 Gram 차이 / 바닥", g, g < 1.5)
    c = max(abs(cos(D[i], B[i])) for i in range(3)); judge(2, "원시 cos의 절댓값 (최대)", c, c < 4 / math.sqrt(H))
    r = reads(U, D if mutation == "회전을 한쪽만" else B, Q); judge(2, "모델 B를 읽은 AUROC (최소)", r, r > 0.85)
    ref = 1.0 if mutation == "반분 바닥 생략" else floor_top
    s = twice(overlap, N // 4) / ref; judge(2, "같은 모델의 상위 채널 겹침 / 바닥", s, s > 0.8)
    m = twice(overlap, N // 4, Q) / ref; judge(2, "두 모델의 상위 채널 겹침 / 바닥", m, m < 0.5)

    # 3. 허브 착시: 개념 0 방향으로만 쓴 편집이 개념 2도 건드리는가 (무작위 방향의 기대 = 1)
    dW = torch.outer(U[0], unit(rand(32))); row = dW.pow(2).sum(1) / dW.pow(2).sum()
    left1 = torch.linalg.svd(dW)[0][:, 0]
    if mutation == "허브 부호 제거": left1, V = left1.abs(), U.abs()
    else: V = U
    loose = math.sqrt(H * float((U[2].pow(2) * row).sum())); judge(3, "개념 2, 부호 없는 집중", loose, loose > 2)
    for i, ok in ((2, lambda x: x < 1), (0, lambda x: x > 5)):
        x = math.sqrt(H) * abs(float(V[i] @ left1)); judge(3, f"개념 {i}, 부호 있는 집중", x, ok(x))

    # 4. 휘어진 신호: 두 축 위를 움직이는 신호를 한 축으로 지우면 남는다
    th = torch.linspace(0, math.pi / 2, N, dtype=F64)[:, None]
    y = 3 * (th.cos() * plane[0] + th.sin() * plane[1]) + 0.2 * rand(N, H)
    def left(Br): z = y - (y @ Br.T) @ Br; return float((z @ plane.T).norm() / (y @ plane.T).norm())
    judge(4, "Rank-1로 지운 뒤 남은 비율", left(plane[:1]), left(plane[:1]) > 0.5)
    judge(4, "Rank-2로 지운 뒤 남은 비율", left(plane), left(plane) < 1e-12)

    # 5. 배율 착시: 직교하는 두 갱신이 배율 1.15 때문에 반대로 보인다
    W0, d1, d2 = frame(H * 16, 3) * torch.tensor([[1.0], [0.1], [0.1]], dtype=F64)
    W1, W2 = 1.15 * (W0 + d1), W0 + d1 + d2
    raw = cos(W1 - W0, W2 - W1); judge(5, "원시 갱신의 cos", raw, raw < -0.6)
    ang = cos(unit(W1) - unit(W0), unit(W2) - unit(W1)); judge(5, "정규화한 갱신의 cos", ang, abs(ang) < 0.1)
    return log, floor_gap, floor_top

log, floor_gap, floor_top = experiment()
print(f"같은 모델을 두 번 잰 바닥: Gram 차이 {floor_gap:.4f}, 상위 {TOP}채널 겹침 {floor_top:.4f}")
for stage, name, value, ok in log: print(f"{stage}단계 {'통과' if ok else '실패'} {value:9.4f}  {name}")
print("일부러 망가뜨린 세 경우")
for m in ("회전을 한쪽만", "반분 바닥 생략", "허브 부호 제거"):
    bad = [r for r in experiment(m)[0] if not r[3]]
    print(f"  {m}: 최초 실패 {bad[0][0]}단계 「{bad[0][1]}」 {bad[0][2]:.4f}, 실패한 판정 {len(bad)}개")
print("문장 수와 방향의 흔들림 (정답과의 cos, 세 개념 평균, 20회 반복)")
gen.manual_seed(7); U, _ = truth()
for n in (5, 10, 50, 200):
    got = sum((scans(U, n) * U).sum(1).mean() for _ in range(20)) / 20
    print(f"  n={n:3d}: 측정 {got:.3f}, 어림식 {1 / math.sqrt(1 + 6.4 / n):.3f}")
```

PyTorch 2.14.0 CPU에서 돌린 출력이다.

```text
같은 모델을 두 번 잰 바닥: Gram 차이 0.0689, 상위 8채널 겹침 0.6007
1단계 통과    0.9918  정답과의 cos (최소)
1단계 통과    0.9204  새 문장 AUROC (최소)
2단계 통과    1.1630  두 모델의 Gram 차이 / 바닥
2단계 통과    0.0759  원시 cos의 절댓값 (최대)
2단계 통과    0.9150  모델 B를 읽은 AUROC (최소)
2단계 통과    1.0471  같은 모델의 상위 채널 겹침 / 바닥
2단계 통과    0.1873  두 모델의 상위 채널 겹침 / 바닥
3단계 통과    3.3786  개념 2, 부호 없는 집중
3단계 통과    0.0000  개념 2, 부호 있는 집중
3단계 통과    8.0000  개념 0, 부호 있는 집중
4단계 통과    0.7091  Rank-1로 지운 뒤 남은 비율
4단계 통과    0.0000  Rank-2로 지운 뒤 남은 비율
5단계 통과   -0.7085  원시 갱신의 cos
5단계 통과   -0.0025  정규화한 갱신의 cos
일부러 망가뜨린 세 경우
  회전을 한쪽만: 최초 실패 2단계 「모델 B를 읽은 AUROC (최소)」 0.4085, 실패한 판정 1개
  반분 바닥 생략: 최초 실패 2단계 「같은 모델의 상위 채널 겹침 / 바닥」 0.6290, 실패한 판정 1개
  허브 부호 제거: 최초 실패 3단계 「개념 2, 부호 있는 집중」 7.0660, 실패한 판정 1개
문장 수와 방향의 흔들림 (정답과의 cos, 세 개념 평균, 20회 반복)
  n=  5: 측정 0.671, 어림식 0.662
  n= 10: 측정 0.785, 어림식 0.781
  n= 50: 측정 0.944, 어림식 0.942
  n=200: 측정 0.985, 어림식 0.984
```

버전이 다르면 끝자리는 달라질 수 있다. 통과·실패와 최초 실패 단계는 같아야 한다. 집필할 때 난수 씨앗을 40개로 바꾸어 다시 돌렸고 정상 실행은 39번 통과했다. 실패한 한 번은 2단계의 Gram 판정이었다. 망가뜨린 120번은 모두 걸렸고, 그중 119번이 예상한 단계에서 처음 실패했다.

## 출력을 읽는 법

**1단계.** 방향은 정답과 0.99로 같고 새 문장도 가른다. AUROC가 1이 아닌 것은 방향이 틀려서가 아니다. 허브 좌표를 쓰는 개념은 신호가 허브의 큰 잡음과 같은 축에 있다. 방향의 정확도와 분류의 정확도는 다른 양이다.

**2단계.** 두 모델의 Gram 차이는 바닥과 구별되지 않는데, 같은 개념의 원시 cosine은 0.08보다 작다. 관계는 그대로고 좌표는 남남이다. 모델 B의 AUROC가 높은 것은 **B에서 다시 뽑은** 방향으로 읽었기 때문이다. 상위 채널 겹침의 바닥이 0.60이라는 것도 눈여겨본다. 겹침은 교집합을 합집합으로 나눈 값이므로 0.60은 여덟 개 가운데 여섯 개만 같다는 뜻이다. 같은 모델을 두 번 재기만 해도 그만큼 어긋난다.

**3단계.** 개념 0의 방향으로만 쓴 편집인데 부호 없는 집중은 개념 2에서도 3.38이다. 부호를 살리면 0이다. 개념 2는 편집과 직교하므로 0이 정답이다.

**4단계.** 신호가 두 축 사이를 고르게 움직이면 한 축을 지워도 에너지의 절반이 남는다. 길이로는 $\sqrt{0.5}=0.707$이다.

**5단계.** 서로 직교하는 두 갱신의 cosine이 −0.71로 나온다. 길이를 1로 맞추면 −0.0025로 0에 가깝다. 두 번째 훈련이 첫 번째를 되돌린 것이 아니라 전체 배율이 커졌다 돌아왔을 뿐이다.

## 일부러 망가뜨린 세 경우

| 변이 | 바꾼 것 | 예상한 최초 실패 | 현실에서 일어나는 모습 |
|---|---|---|---|
| 회전을 한쪽만 | 모델 A의 방향으로 모델 B를 읽는다 | 2단계, B를 읽은 AUROC | 폭이 같다고 다른 모델의 방향 파일을 그대로 올린다 |
| 반분 바닥 생략 | 겹침의 기준을 1로 둔다 | 2단계, 같은 모델의 상위 채널 겹침 | 겹침이 0.6이니 훈련이 뉴런을 옮겼다고 결론 낸다 |
| 허브 부호 제거 | 방향과 편집의 절댓값만 남긴다 | 3단계, 개념 2의 부호 있는 집중 | 편집이 거의 모든 개념을 건드렸다고 보고한다 |

첫째 변이에서 Gram 판정은 그대로 통과한다는 점이 중요하다. 관계가 같다는 증거는 방향을 옮겨 써도 된다는 허가가 아니다.

둘째 변이는 이 실습을 만들며 실제로 겪은 일과 닿아 있다. 처음에는 바닥을 한 번만 재었고, 씨앗을 바꾸자 정상 실행 40번 가운데 7번이 Gram 판정에서 실패했다. 문턱을 늘려 통과시키는 대신 문장 수를 늘리고, 바닥을 여덟 번 재어 평균하도록 고쳤다. 바닥을 생략하는 것과 바닥을 한 번만 재는 것은 정도가 다를 뿐 같은 잘못이다.

## 실제 모델로 옮길 때 바뀌는 것

합성 자료에서 통과했다고 실제 모델에서도 자가 맞는 것은 아니다. 다음을 새로 확인한다.

- 실제 문장에서는 길이, 단어, chat template이 개념과 함께 바뀐다. 대조군 설계는 31장을 따른다.
- 독립으로 훈련한 두 모델은 정확한 회전이 아니다. Gram 차이가 바닥까지 내려가지 않는 것이 정상이며, 단어 묶음과 외부 임베더로 설명되는 몫을 빼고 본다(32장).
- 4단계는 신호가 두 축 안에 있도록 만들었다. 실제로는 몇 축이 필요한지를 먼저 재야 한다.
- 5단계의 정규화는 뒤에 norm이 있는 행렬에만 정당하다. 출력 투영, bias, embedding에서는 배율도 기능이다(35장).

## 기록과 종료 조건

`GR-001`의 checkpoint에 같은 절차를 붙일 때는 `CheckpointID`, 문장 묶음의 digest, 씨앗, 단계별 값과 문턱, 바닥을 잰 횟수, 세 변이의 최초 실패 단계를 함께 남긴다. 아직 실행하지 않은 단계는 `NOT_RUN`이다.

끝났다고 말하려면 셋이 모두 맞아야 한다. 정상 실행의 모든 판정이 통과한다. 세 변이가 예상한 단계에서 **처음** 실패한다. 문턱을 바꾸었다면 바꾼 까닭과 바꾸기 전의 결과가 기록에 남아 있다.

## 더 해 보기

1. 문장 수를 한쪽 20개로 줄이고 어느 판정이 먼저 실패하는지 예상한 뒤 돌려 본다. 어림식으로 1단계의 cosine부터 계산한다. (답의 방향: $1/\sqrt{1+6.4/20}=0.870$이므로 1단계가 먼저 실패한다.)
2. 모델 B를 회전이 아니라 $Q$의 0.5배로 바꾸면 어느 판정이 달라지는가. (답의 방향: 방향을 길이 1로 맞추므로 Gram과 AUROC는 그대로다. 원시 크기를 비교하는 판정이 있었다면 그것만 달라진다.)
3. 허브 좌표를 둘에서 열로 늘리고 개념 2에서 그중 세 개의 부호만 바꾼다. 개념 2의 부호 있는 집중을 손으로 구하라. (답의 방향: 허브끼리의 내적이 $(7-3)/10=0.4$이고 허브의 몫이 $1.44/2.44$이므로 $8\times0.236=1.89$다. 두 방향이 직교하지 않으니 편집이 정말로 개념 2를 건드린다. 판정이 실패하는 것이 옳다.)
4. 4단계의 신호를 평면이 아니라 세 축 위에서 움직이게 하고 Rank-2로 지운다. 남는 비율을 먼저 손으로 구한다. (답의 방향: 세 축에 고르게 나뉘면 에너지의 3분의 1, 길이로 0.577이 남는다.)
5. 배율 1.15를 1.0으로 바꾸면 5단계의 원시 cosine은 얼마인가. 그때 판정이 실패하는 것이 옳은 이유를 말한다. (답의 방향: 0에 가깝다. 착시가 없는 자료에서 착시를 찾는 판정은 실패해야 한다.)
