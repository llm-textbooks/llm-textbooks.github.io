# 장애 대응 플레이북 색인

> **이 장의 킥** — 화면에 찍힌 마지막 증상(`NaN`, 정체, 반복, `OOM`, 멈춤, 오염)에서 성급히 설정 여러 개를 뒤집는 대신, 기준 실행 `GR-001`의 마지막 정상 산출물부터 거꾸로 거슬러 올라가 **최초 불일치 경계**와 경쟁 가설 반증으로 사건을 닫는 열 개 실전 추적 지도를 제시한다.
>
> - **왜 읽는가:** 타임아웃을 늘리거나 배치 크기만 줄여 증상을 잠시 덮어 두는 응급처치 대신, 사건 번호·최소 재현 입력·회귀 지문까지 남겨 같은 장애가 두 번 재발하지 않게 해 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 학습·정렬·평가 운영 중 이상 징후가 발생해 어디부터 로그와 텐서를 고정해야 할지 즉시 결정해야 할 때 · **건너뛰어도 될 때** — 장애 대응이 아니라 정상 경로의 산술 검산부터 차근차근 밟고 싶다면 [실습 색인](../labs/index.md)에서 출발한다.

겉으로 드러난 증상 이름만 보고 원인을 성급히 단정할 수는 없다. 먼저 문제가 나타난 입력과 처음으로 계산이 갈라진 경계(최초 불일치)를 박제해 둔 뒤, 경쟁하는 가설들을 하나씩 실험으로 지워 나간다(반증). 각 플레이북을 닫을 때는 사건 번호(`IncidentID`), 문제를 재현하는 최소 예제(fixture), 최초 불일치 지점, 수정 커밋 버전, 회귀 테스트 지문(digest)을 관련 본문 장에 연결해 두어야 같은 장애를 두 번 겪지 않는다.

## GR-001에서 어느 화살표가 먼저 끊겼는가

플레이북은 본문과 동떨어진 응급처치 메모가 아니라, 본문에서 세운 수직 상태 사슬을 거꾸로 거슬러 올라가는 추적 지도다. 화면에 찍힌 마지막 비명에서 출발하되, 기준 실행 `GR-001`의 마지막 정상 산출물까지 한 단계씩 되짚어 올라간다. 다급하다고 한꺼번에 설정 여러 개를 바꾸지 말고, 정상 대조군과 딱 한 가지만 바꾼 실험의 최초 갈림길(first divergence)을 비교한다.

| 증상 | 먼저 고정할 artifact·관측값 | 첫 플레이북 | 본문·실습으로 돌아갈 곳 |
|---|---|---|---|
| loss가 NaN/Inf | BatchID, loss sum/count, scaler finite flag, 최초 nonfinite grad | [NaN과 Inf](01-nan.md) | 2·11·14장, [단일 GPU lab](../labs/28-single-gpu-golden-lab.md) |
| loss가 멈춤 | valid target 수, LR, grad/update delta, sample contribution | [학습 정체](02-plateau.md) | 6·11·13장 |
| sample이 반복됨 | SourceRow/PackID, sampler cursor, next batch | [sample 반복](03-sample-repeat.md) | 4·6·17장, [source→commit lab](../labs/06-source-to-commit-golden-lab.md) |
| token·응답 경계가 다름 | raw bytes, template/tokenizer revision, role span, shifted labels | [tokenizer 불일치](04-tokenizer-mismatch.md) | 5·18장, [SFT lab](../labs/18-sft-adapter-golden-lab.md) |
| OOM | 사건별 allocated/reserved, activation·workspace owner | [GPU OOM](05-oom.md) | 14–16장 |
| rank가 멈춤 | process-group membership, collective sequence, 마지막 합의 UpdateID | [rank hang](06-rank-hang.md) | 15–17·29장, [멀티노드 lab](../labs/29-multinode-failure-lab.md) |
| expert가 쏠림 | router logits, token/expert count, capacity/drop·aux 분모 | [expert imbalance](07-expert-imbalance.md) | 9·15·26장 |
| RL이 갑자기 불안정 | behavior/current/reward revision, action mask, queue age | [stale rollout](08-stale-rollout.md) | 19·20장, [policy-version lab](../labs/20-online-rl-policy-version-lab.md) |
| 재개 후만 달라짐 | checkpoint generation, model/optimizer/RNG/sampler/queue cut | [partial checkpoint](09-partial-checkpoint.md) | 17·20장 |
| 평가가 비정상적으로 좋음 | train/eval row lineage, exposure, metric denominator | [contamination](10-contamination.md) | 4·24·27장, [평가 lab](../labs/24-eval-contamination-uncertainty-lab.md) |

### 한 incident를 닫는 순서

1. 증상이 나타난 `RunID·BatchID·UpdateID·PolicyVersion·EvalID`를 보존한다.
2. 표에서 가장 가까운 플레이북을 열고 정상 대조군과 단 하나의 mutation을 고른다.
3. 본문의 고정 source link에서 실제로 상태를 소비하는 함수와 caller를 확인한다.
4. 관련 lab의 작은 fixture로 expected first divergence를 계산한다.
5. 수정 뒤 같은 fixture와 원래 incident를 재생한다.
6. 증상 소실이 아니라 부모·자식 artifact와 회귀 digest가 맞을 때 종료한다.

## 수치·최적화

- [NaN과 Inf](01-nan.md)
- [학습 정체와 plateau](02-plateau.md)
- [GPU OOM](05-oom.md)

## 데이터·표현

- [sample 반복](03-sample-repeat.md)
- [tokenizer 불일치](04-tokenizer-mismatch.md)
- [contamination](10-contamination.md)

## 분산·상태 수명

- [rank hang](06-rank-hang.md)
- [expert imbalance](07-expert-imbalance.md)
- [stale rollout](08-stale-rollout.md)
- [partial checkpoint](09-partial-checkpoint.md)

## 공통 종료 조건

timeout을 늘리거나 batch를 줄여 증상만 감춘 조치는 해결로 기록하지 않는다. 정상 대조군과 부정 대조군을 함께 실행하고, 수정 범위 밖의 loss 분모·sample 순서·optimizer step·artifact lineage가 그대로인지 확인한다.
