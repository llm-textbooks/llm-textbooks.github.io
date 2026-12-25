# 실습 색인

> **이 장의 킥** — 본문에서 배운 데이터·기울기·어댑터·강화학습·평가·내부 측정의 불변조건을 GPU 클러스터 없이도 손과 짧은 코드로 끝까지 검산할 수 있도록, 하나의 기준 계보(`GR-001`)로 엮인 열한 개 결정론적 실습과 최소 변이(mutation) 반증 조건을 한눈에 안내한다.
>
> - **왜 읽는가:** 거대한 학습이 끝난 뒤 평균 점수 하나로 성공을 착각하지 않고, 각 경계에서 무엇이 가장 먼저 경보를 울려야 하는지 작은 고정 입력으로 직접 확인하는 기준점을 세워 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 본문 장을 읽은 뒤 내 코드와 파이프라인이 똑같은 분모·상태·체크포인트 계약을 지키는지 손으로 검산하고 싶을 때 · **건너뛰어도 될 때** — 이미 특정 장애 증상이 눈앞에서 터져 역추적부터 시작해야 한다면 [장애 대응 플레이북 색인](../playbooks/index.md)으로 바로 이동해도 좋다.

이 부록은 본문에서 다룬 학습·평가·측정 계약을 손으로 검산할 수 있는 작은 고정 입력으로 다시 확인하는 출발점이다. 여기서 돌리는 작은 예제가 대규모 클러스터 학습 전체를 대신 증명한다고 주장하지 않는다. 대신 각 실습은 실행하기 전에 입력 데이터·코드 버전(revision)·난수 씨앗(seed)·반드시 지켜져야 할 불변조건을 먼저 못 박아 두고, 실행 뒤에는 어디서 처음으로 값이 어긋났는지(최초 불일치)와 산출물 지문(digest)을 남긴다.

## GR-001 실습 사슬

열한 개의 실습은 제각각 흩어진 단편 예제가 아니다. 가능한 모든 곳에서 하나의 기준 실행 계보(`GR-001`)를 부모로 공유하며, 각 실습이 검증을 마친 경계만 다음 단계의 새 산출물(artifact)로 넘긴다.

```mermaid
flowchart LR
  S[SourceRow ledger] --> M[mixture·packing]
  M --> G[single-GPU golden update]
  G --> A[SFT adapter]
  A --> P[reward·preference]
  P --> R[online RL policy version]
  R --> V[evaluation]
  V --> X[end-to-end release]
  G --> N[multinode failure]
  N --> X
```

| 실습 | 입력 artifact | 새로 만드는 artifact | 최소 mutation·완료 조건 |
|---|---|---|---|
| source→commit | raw/normalized `SourceRowID` | `PackID·BatchID·UpdateID` ledger | 중복·revision mutation이 commit 전에 거부됨 |
| mixture realized mass | source별 draw와 valid targets | source별 committed numerator/denominator | source 소진·resume 뒤 질량이 손계산과 같음 |
| single GPU | golden batch와 model revision | gradient·moment·checkpoint bundle | kill/reload 뒤 next batch와 delta가 요구 등급으로 같음 |
| SFT adapter | base digest, role mask, target-module manifest | `SFT-001` adapter | all-ignored·누락 module 실패, reload/merge parity 통과 |
| reward calibration | `GR-001-P1`, 사람·judge label | calibrated reward/eval table | pair swap·tie·길이 shortcut이 예상 위치에서 드러남 |
| online RL | behavior policy와 trajectory set | `RL-001`, candidate/published version | retry가 중복 optimizer effect를 만들지 않음 |
| evaluation | response·label·contamination ledger | `EvalID`, CI·판정 | row mutation이 aggregate의 예상 항만 바꿈 |
| multinode | single-GPU 기준 checkpoint | rank/collective/failure trace | 장애 뒤 sample·step·state 복구 등급을 판정 |
| end-to-end | 위 evidence bundle의 digest | release manifest | clean process에서 부모·반례·평가를 재생 |
| 내부 측정 | 정답을 심은 합성 잔차와 씨앗 | 단계별 값·문턱·바닥을 적은 측정 원장 | 일부러 망가뜨린 세 경우가 예상한 단계에서 처음 실패함 |

각 실습 문서를 열면 먼저 입력 표를 옮겨 적고 정답(expected) 칸을 가린 채 직접 손이나 짧은 코드로 계산해 본다. 정상 경로가 맞아떨어지면 일부러 고장을 내는 변이(mutation)를 하나씩 넣고 **어느 검사문(assertion)이 가장 먼저 경보를 울려야 하는지** 미리 적어 본다. 만약 앞단에서 넣은 고장이 한참 뒤쪽의 최종 평균 점수에 가서야 뒤늦게 발견된다면, 실습이 성공한 것이 아니라 중간 길목의 감시 초소(관측점)가 비어 있다는 뜻이다.

## 데이터에서 update commit까지

- [SourceRow에서 committed UpdateID까지](06-source-to-commit-golden-lab.md): 정제·토큰화·패킹·분모·commit·checkpoint·fresh resume를 모델 학습 없이 한 deterministic ledger로 검산한다.
- [설정한 mixture가 실제 손실 질량이 되기까지](06-mixture-realized-mass-lab.md): 설정 확률과 실현 문서·입력 토큰·유효 타깃·커밋 손실 질량을 분리하고, 소진 뒤 재정규화·curriculum 경계·resume cursor·중복/평가 누수 격리를 순수 산술로 검산한다.

## 파인튜닝과 정렬

- [SFT·adapter golden lab](18-sft-adapter-golden-lab.md): `GR-001`의 response mask, PEFT injection, A/B gradient, optimizer delta와 reload·merge parity를 닫는다.
- [Reward calibration·tie·disagreement lab](19-reward-calibration-disagreement-lab.md): score 중심화와 확률 보정, tie·사람 불일치, 길이 shortcut, Brier/ECE, 전역 분모와 proxy hacking을 고정 표로 검산한다.
- [온라인 RL policy version lab](20-online-rl-policy-version-lab.md): rollout lease, 중복 delivery, optimizer effect와 candidate→published 전이를 검증한다.
- [SFT·RL·배포 종단 lab](30-sft-rl-deploy-golden-lab.md): 앞 실습의 artifact digest를 한 release manifest로 연결한다.

## 단일 GPU와 멀티노드

- [단일 GPU golden lab](28-single-gpu-golden-lab.md): forward부터 resume 뒤 첫 update까지의 대조군을 만든다.
- [멀티노드 failure lab](29-multinode-failure-lab.md): 대조군에 rank·collective·checkpoint 장애를 더하고 복구 등급을 판정한다.

## 모델 안을 재기

- [합성 잔차로 하는 내부 측정 실습](31-internal-measurement-lab.md): 정답을 아는 작은 자료에서 방향 찾기, 두 모델 비교, 허브 착시, 한 축 지우기, 배율 착시의 다섯 단계를 차례로 판정한다. 31–35장을 읽은 뒤에 돌린다. GPU와 모델 파일은 필요 없다.

## 판정 계약

- [평가·오염·불확실성 결정적 실습](24-eval-contamination-uncertainty-lab.md): 고정 열두 행으로 exact/near contamination, 가중 분모, paired·층화 bootstrap, 다중 비교, 기권·judge confusion과 최초 불일치를 검산한다.

성공 로그만 남기지 않는다. 실패 fixture가 예상 경계에서 실패했는지, 수정 뒤 같은 fixture가 회귀 테스트로 닫혔는지, checkpoint·평가·배포가 동일한 입력과 상태 ID를 가리키는지 확인한다.
