# 38장. 멀티 에이전트 조정 실습: 말의 합의와 상태의 합의를 분리한다

> **이 장의 킥** — 똑같은 오염된 문서 한 장을 돌려 읽은 에이전트 다섯 명의 만장일치는 독립된 증거 다섯 개가 아니라 메아리 한 개(`cohort = 1`)일 뿐이다. 말로 떠드는 제안(`proposal`), 출처 지문으로 묶은 고유 근거, 버전 대조(`CAS`)를 거친 공유 상태 결정, 그리고 울타리 번호표를 단 수신자 영수증 네 층위를 갈라놓아야 멀티 에이전트 협업이 안전해진다.
>
> - **왜 읽는가:** 에이전트 여러 명에게 토론(`debate`)을 붙였더니 틀린 주장에 대한 확신만 증폭되거나, 두 에이전트가 동시에 공유 칠판(`blackboard`)을 고쳐 쓰고 경매 낙찰자가 바뀐 뒤 옛 낙찰자가 중복 실행을 저지르는 조정 장애를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 계획기·작업자·검증기 다중 에이전트 협업 구조를 짜거나 칠판(`CAS`)·우편함(`actor mailbox`)·자동 병합(`CRDT`)·경매 배분 중 무엇을 써야 할지 경계가 헷갈릴 때 정독한다 · **건너뛰어도 될 때** — 다중 에이전트 합의와 울타리 검문 구조가 이미 명확하고 벡터 검색 후보가 권한 검사를 거쳐 실제 외부 효과로 승격되는 수직 관문이 급하다면 [39장](./39-retrieval-permission-effect-lab.md)으로 넘어가도 좋다.

“에이전트 한 명보다 여러 명을 모아 토론시키면 훨씬 정확해지겠지”라는 소박한 직감은 현장에서 놀라울 만큼 자주 빗나간다. 똑같은 오보 신문 기사 한 장을 돌려 읽은 다섯 사람이 모두 “그 소문 사실입니다!”라고 손을 들어도, 실제 목격자는 다섯 명이 아니라 신문 기사 딱 하나뿐인 것과 같다. 같은 프롬프트, 같은 검색 스냅샷, 같은 검증기 편향을 공유한 에이전트 세 명의 만장일치는 결코 독립된 세 개의 증거가 아니다. 이 착시가 공유 데이터베이스나 실제 외부 결제·배포(`effect`)와 연결되는 순간 위험은 배가된다. 이 장은 계획기(`planner`), 작업자(`worker`), 검토자(`reviewer`)가 함께 움직이는 작은 조정 실습을 통해 **제안(`proposal`), 결정(`decision`), 실제 확정(`commit`)의 권위가 완전히 서로 다름**을 눈으로 확인한다.

> **실습 상태 — 설명용 CLI, 실행 가능한 하부 fixture.** 본문의 `coord-lab`은 별도로 설치하는 실행 프로그램 이름이 아니라 다중 에이전트 조정 계약을 또렷이 보여 주는 설명용 인터페이스다. 실제 자동 회귀 검증은 저장소 루트에서 `python3 research/agents/fixtures/run_volume3_labs.py`로 실행하며, 결과를 채점할 때는 참여 에이전트 머릿수가 아니라 고유 근거 집단 수(`unique evidence`), 결정 권한, 수신자 영수증을 판정 기준(`oracle`)으로 삼는다.

## 38.1 coordination의 최소 언어

멀티 에이전트 시스템에서 대화가 엉키지 않으려면 먼저 여섯 가지 객체의 신분과 권한 한계를 칼같이 나누어야 한다.

|객체|누가 만들 수 있는가|무엇을 뜻하는가|무엇을 뜻하지 않는가|
|---|---|---|---|
|proposal|어느 worker든|검토할 행동 또는 주장|승인·사실·commit|
|evidence|retriever/verifier|source와 predicate를 가진 근거|최종 정책 허용|
|vote|정해진 electorate|특정 ballot의 판단|durable state write|
|decision|authority service|현재 revision의 선택|receiver 적용|
|lease|scheduler/owner|제한 시간의 실행 권리|영구 소유권|
|receipt|receiver|한 effect의 durable disposition|전체 task 성공|

```mermaid
flowchart LR
 P[planner creates task DAG] --> W1[worker A proposal]
 P --> W2[worker B proposal]
 W1 --> V[verifier: predicate and evidence]
 W2 --> V
 V --> D[decision authority]
 D --> L[lease / fencing token]
 L --> R[receiver commit]
 R --> C[receipt and state reducer]
```

계획기가 작업 목록(`task DAG`)을 짰다고 해서 작업자에게 그 도구를 마음대로 쏠 권한이 저절로 생기는 것은 아니다. 검증기가 “논리적으로 타당한 답변입니다”라고 손을 들어 주었다고 해서 결정 권한 서비스(`decision authority`)가 현재 테넌트 보안 범위 안에서 실행을 허락했다는 뜻도 아니다. 임대권을 한 번 따냈다고 해서 멈췄다 깨어난 옛 작업자가 새 소유자보다 앞설 수도 없다. 이 겹겹의 분리는 쓸데없이 복잡하게 만든 관료주의가 아니다. 서버 추락과 재시도가 휩쓸고 지나간 뒤 **“도대체 누가 이 상태를 바꿀 정당한 자격을 가졌던가?”**라는 질문에 답하기 위한 최소한의 안전장치다.

## 38.2 실습: proposal을 shared fact로 승격하지 않는다

세 명의 에이전트에게 똑같은 실험 과제를 내주어 보자. 에이전트 A는 데이터베이스 스키마 변경안을 제안하고, B는 위험 요소를 검토하며, C는 원본 문서 근거 구간을 대조한다. 이때 세 에이전트에게 똑같은 참고 문서 하나만 던져 주면 세 결론이 아무리 일치해도 독립성은 0이다. 그래서 모든 제안서(`proposal`)에는 반드시 **근거 해시 지문(`evidence_digest`), 원본 버전(`source_revision`), 검색 경로(`retrieval_plan`), 예상 도구 비용, 전제 가정** 다섯 가지를 꼬리표로 매단다.

아래 `coord-lab` 명령은 조건부 갱신(`CAS`)과 울타리 검문의 사후 조건을 설명하기 위한 **계약 표기**이며, 실제 저장소에서 돌아가는 대응 테스트 실행법은 뒤쪽 38.12절 통합 실행과 40장에서 직접 제시한다.

```bash
export LAB_DIR="$(mktemp -d ./coordination-lab.XXXXXX)"
coord-lab init --state "$LAB_DIR/state.sqlite"
coord-lab propose --state "$LAB_DIR/state.sqlite" --agent planner \
  --task migrate-lab --proposal-file examples/proposal-a.json
coord-lab propose --state "$LAB_DIR/state.sqlite" --agent reviewer \
  --task migrate-lab --proposal-file examples/proposal-b.json
coord-lab list --state "$LAB_DIR/state.sqlite" --task migrate-lab --json | jq .
```

여기서 확인할 **판정 기준(`expected oracle`)**은 제안서가 2개 등록되었다는 단순 개수가 아니다. 두 제안서가 똑같은 근거 해시 지문을 인용하고 있다면 시스템은 즉시 **상관된 중복 근거(`correlated_evidence`)** 경고표를 붙여야 한다. 이어 검증기는 각 주장에 원본 버전과 검증 조건식이 제대로 붙어 있는지 살피고, 근거가 비어 있다면 투표 찬성 점수가 아무리 만점이라도 가차 없이 **근거 불충분(`unsupported`)**으로 격하해야 한다.

```mermaid
sequenceDiagram
  participant P as planner
  participant W as workers
  participant V as verifier
  participant A as authority
  participant S as state store
  P->>W: task with revision 11
  W-->>V: proposal plus evidence digests
  V-->>A: supported / unsupported predicates
  A->>S: CAS expected revision 11
  alt revision matches
    S-->>A: decision revision 12
  else stale writer
    S-->>A: conflict, no state change
  end
```

## 38.3 blackboard와 mailbox는 같은 것이 아니다

멀티 에이전트 자료를 읽다 보면 공용 칠판(`blackboard`) 방식과 액터 우편함(`actor mailbox`) 방식을 둘 다 “에이전트끼리 메시지를 주고받는다”는 말로 뭉뚱그리는 경우를 자주 본다. 하지만 둘은 충돌을 다루는 방식이 완전히 다르다. 공용 칠판은 회의실 벽의 화이트보드처럼 여러 에이전트가 버전 번호가 매겨진 공유 상태를 함께 읽고 조건부 갱신(`CAS`, Compare-And-Swap)으로 고쳐 쓰는 구조다. 반면 액터 우편함은 담당자 한 명이 자기 책상 위 편지함에 쌓인 편지를 한 통씩 순서대로 꺼내 처리하는 구조다.

|구조|기본 owner|충돌 처리|좋은 용도|위험한 오해|
|---|---|---|---|---|
|blackboard CAS|shared, revision gate|expected revision reject|공유 계획·검토 state|마지막 write가 진실|
|actor mailbox|actor owner|mailbox order|단일 entity lifecycle|global order 보장|
|CRDT|replica별 update|merge law|offline/partition tolerant value|업무 invariant 자동 보존|
|Raft-like log|leader/quorum|committed log index|replicated decision|tool receipt까지 자동 commit|

특히 표의 세 번째 줄인 **무충돌 복제 자료형(`CRDT`)**에 대한 환상을 조심해야 한다. CRDT가 네트워크 단절 뒤 두 복제본을 수학적으로 깔끔하게 자동 병합(`convergent merge`)해 준다고 해서 “절대 이중 결제를 하지 말라” 같은 업무 규칙까지 지켜 주지는 않는다. 두 에이전트가 각자 결제 버튼을 누른 뒤 두 기록이 합집합으로 예쁘게 합쳐져 `{결제A, 결제B}`로 수렴하는 것은 충돌 없이 합쳐진 것이지 이중 결제를 막은 것이 전혀 아니다! 돈이나 삭제처럼 깨지면 안 되는 업무 불변식은 반드시 수신자 스키마의 고유 제약 조건, 보상 절차, 사람 승인 같은 훨씬 좁고 단호한 권위에서 지켜야 한다.

## 38.4 fault injection A: stale CAS writer

첫 번째 고장으로 **한발 늦은 칠판 쓰기(`stale CAS writer`)**를 주입해 보자. 두 권한 작업자에게 똑같이 현재 상태 버전 `11`을 읽게 한다. 첫 번째 작업자(`authority-a`)가 결정을 내려 버전을 `12`로 올린 직후, 아직 옛 기억에 머물러 있는 두 번째 작업자(`authority-b`)가 “지금 버전이 `11`일 때만 반영해 줘(`--expected-revision 11`)”라며 쓰기를 시도하면 어떻게 되어야 할까?

```bash
coord-lab seed --state "$LAB_DIR/state.sqlite" --task migrate-lab --revision 11
coord-lab decide --state "$LAB_DIR/state.sqlite" --agent authority-a --expected-revision 11 \
  --decision approve
coord-lab decide --state "$LAB_DIR/state.sqlite" --agent authority-b --expected-revision 11 \
  --decision approve || true
coord-lab inspect --state "$LAB_DIR/state.sqlite" --task migrate-lab --json | jq .
```

합격 기준은 두 번째 명령이 충돌로 거절되고, 최종 상태 버전은 `12`로 지켜지며, 원장에 `authority-b`의 시도가 `stale_revision`(철 지난 버전)으로 또렷이 기록되는 것이다. 만약 거절당한 작업자가 최신 상태를 다시 읽지도 않고 버전 숫자만 `12`로 고쳐 자기 제안서를 무조건 덮어쓰도록 짜 놓았다면, `CAS` 검사는 아무짝에도 쓸모없는 장식품으로 전락한다. 올바른 재시도는 최신 버전(`12`)의 내용을 처음부터 다시 읽고 충돌을 해소한 새로운 결정 지문을 만들어야만 인정된다.

## 38.5 fault injection B: lease 만료와 fencing

두 번째 고장은 30장에서 배운 **임대 만료와 울타리 번호표(`fencing`)**의 멀티 에이전트 실전 적용이다. 오래 걸리는 도구를 붙잡은 작업자 A가 1세대 토큰(`token 1`)을 받고 잠깐 멈춰 버린다. 스케줄러는 만료 시간이 지난 뒤 작업자 B에게 2세대 토큰(`token 2`)을 내준다. 뒤늦게 잠에서 깬 A가 옛 1세대 번호표를 들고 수신자에 쓰기를 시도하면 문전에서 거절당해야 한다. 스케줄러 안에서만 임대 시간을 확인하고 정작 수신자까지 울타리 토큰을 전달하지 않으면 A의 철 지난 쓰기가 무사통과해 버린다.

```bash
coord-lab lease --state "$LAB_DIR/state.sqlite" --task migrate-lab --owner worker-a --token 1
coord-lab advance-clock --state "$LAB_DIR/state.sqlite" --seconds 61
coord-lab lease --state "$LAB_DIR/state.sqlite" --task migrate-lab --owner worker-b --token 2
coord-lab write --state "$LAB_DIR/state.sqlite" --owner worker-a --fencing-token 1 || true
coord-lab write --state "$LAB_DIR/state.sqlite" --owner worker-b --fencing-token 2
```

판정 기준은 수신자가 지금까지 수락한 가장 높은 울타리 토큰을 영구 저장소에 기억해 두고 A의 쓰기를 `stale_fence`로 쳐내는 것이다. 스케줄러 로그만 쳐다보며 “임대 시간이 지났으니 옛 작업자는 조용하겠지”라고 믿어서는 네트워크 지연과 멈췄다 깨어난 프로세스를 절대 막지 못한다.

## 38.6 fault injection C: poisoned majority

세 번째 고장은 **오염된 다수결(`poisoned majority`)**이다. 세 명의 검토 에이전트에게 똑같이 잘못된 옛 문서 버전 하나를 넣어 준다. 세 에이전트가 입을 모아 만장일치로 찬성표를 던지더라도, 검증기는 세 표가 똑같은 원본 지문(`source digest`) 한 뿌리에서 나왔음을 밝혀내고 **독립 증거 집단 수를 3이 아니라 `1`로 계산**해야 한다. 이 뿌리 중복 제거(`provenance dedup`)를 빼먹으면, 에이전트끼리 토론 라운드를 길게 돌릴수록 틀린 답에 대한 확신 점수만 하늘 높은 줄 모르고 치솟는 자기 최면 루프에 빠진다.

|실패|관측|올바른 대응|잘못된 대응|
|---|---|---|---|
|같은 근거 재인용|vote 3개|provenance dedup|다수결로 승격|
|verifier timeout|판정 없음|unknown/escalation|approve로 fallback|
|lease owner crash|heartbeat 없음|expiry 후 fence 증가|old owner 재사용|
|mailbox replay|같은 message|dedup key|새 proposal로 처리|

## 38.7 cleanup과 체크리스트

실습을 마칠 때도 최종 결정 버전, 거절당한 옛 쓰기 목록, 수락된 울타리 토큰을 먼저 `evidence.json`으로 내보낸 뒤 임시 폴더만 지운다.

```bash
coord-lab export --state "$LAB_DIR/state.sqlite" --out "$LAB_DIR/evidence.json"
jq '{decisions,leases,rejections}' "$LAB_DIR/evidence.json"
rm -rf "$LAB_DIR"
```

- [ ] 제안(`proposal`), 투표(`vote`), 결정(`decision`), 영수증(`receipt`) 네 객체의 타입과 소유자를 분리했는가?
- [ ] 독립 근거 개수를 참여한 에이전트 머릿수가 아니라 원본 출처 계보(`provenance`) 기준으로 세는가?
- [ ] 공유 상태 쓰기마다 기대 버전(`expected revision`)을 대조하고 충돌 실패를 기록하는가?
- [ ] 임대 만료와 수신자 쪽 울타리 토큰 검문이 한 쌍으로 연결되어 있는가?
- [ ] CRDT의 데이터 자동 수렴을 업무 불변식(이중 결제 방지 등) 보장으로 과장하지 않는가?
- [ ] 검증기가 시간 초과로 멈췄을 때 은근슬쩍 자동 승인으로 넘기지 않고 `unknown`으로 보류하는가?

## 38.8 이 실습이 보장하지 않는 것

이 로컬 `CAS` 및 임대권 실습은 분산 합의 알고리즘(Paxos, Raft 등)의 수학적 안전성 증명이나 실제 물리 분산 시계, 악의적으로 거짓말을 꾸미는 비잔틴 작업자(`Byzantine worker`), 대규모 네트워크 단절 복구까지 다 증명해 주지는 않는다. 투표의 독립성을 가려내는 출처 해시 역시 그 원본 문서 내용 자체가 객관적 진실인지까지는 보장하지 못한다. 이 장의 목적은 “에이전트를 여러 마리 띄웠다”는 사실과 “엄밀한 분산 합의가 이루어졌다”는 사실 사이의 거대한 간극을 똑바로 보게 하고, 최종 외부 변화에는 언제나 별도의 수신자 권위가 필요함을 못 박는 데 있다.

## 38.9 조정 비용을 먼저 예산화한다

여러 에이전트를 불러 모으는 유일한 공학적 이유는 **서로 다른 정보원, 서로 다른 도구 능력, 서로 다른 실패 특성을 결합하기 위해서**다. 똑같은 모델에 똑같은 문맥을 주고 세 번 불러 토큰 요금을 세 배로 내는 것은 다수결 협업이 아니라 그냥 주사위 세 번 굴리기(`반복 샘플링`)다. 물론 반복 샘플링이 도움이 될 때도 있지만, 들어간 비용과 판정 목적을 숨겨 놓으면 멀티 에이전트 조정이 언제나 마법처럼 좋아 보이는 착시가 생긴다. 따라서 협업을 시작하기 전에 제안·도구·검증·조율 네 바구니에 각각 독립된 예산을 먼저 배정한다.

|예산 바구니|측정 단위|중단 조건|성공 기준|
|---|---|---|---|
|proposal|agent call·token·wall time|새 evidence 없음|서로 다른 후보 생성|
|tool|receiver-safe call 수|scope/lease 없음|확인 가능한 artifact|
|verification|predicate·source span|근거 불완전|지원/반박 판정|
|coordination|message·CAS retry|conflict 반복|decision revision 확정|

여기서 ‘새로운 근거(`new evidence`)가 나왔다’는 말은 에이전트가 말투를 바꿔 다른 문장으로 다시 썼다는(`paraphrase`) 뜻이 절대 아니다. 원본 문서 버전, 독립된 검색 경로, 새로 측정한 도구 실행 결과물, 상태 스냅샷 가운데 적어도 하나가 이전 장부에 없던 새로운 지문이어야 한다. 새 근거가 한 조각도 더 나오지 않는 토론 라운드는 정답에 가까워지기는커녕 공유 문맥의 편향만 증폭시킨다. 똑똑한 스케줄러는 정해진 토론 횟수를 기계적으로 다 채우는 대신, **한 라운드를 더 돌렸을 때 새로 건지는 근거 수확량(`marginal evidence yield`)**과 남은 마감 시간을 보고 즉시 토론을 조기 종료할 줄 알아야 한다.

### 결정 규칙의 세 층

후보 제안서를 고르는 규칙, 내부 공유 상태를 고치는 규칙, 실제 외부 효과를 확정하는 규칙 세 가지를 `approve()`라는 뭉뚱그린 함수 하나에 몰아넣어서는 안 된다. 후보 순위 매기기는 투표나 점수로 충분할 수 있다. 하지만 공유 상태 전이는 반드시 `CAS`나 트랜잭션을 거쳐야 하고, 외부 효과 확정은 수신자 영수증과 중복 방지 열쇠를 요구한다. 이 세 계단을 코드에서 갈라놓으면 “에이전트 다섯 명 중 네 명이 찬성했다”는 사실이 왜 곧바로 송금 발사 권한이 될 수 없는지 코드 리뷰 자리에서 단번에 드러난다.

```mermaid
flowchart LR
 A[proposal ranking] --> B[decision artifact]
 B --> C[CAS shared state]
 C --> D[capability and approval]
 D --> E[receiver receipt]
 A -. vote alone cannot .-> E
```

## 38.10 mailbox 재전송과 actor failure

액터 우편함(`actor mailbox`) 구조가 한 액터 안에서의 메시지 처리 순서를 깔끔히 줄 세워 준다고 해서 메시지 배달이 ‘정확히 한 번(`exactly-once`)’ 이루어진다는 뜻은 아니다. 발송자가 편지를 보낸 직후 죽으면 브로커가 받았는지 알 수 없고, 수신 액터가 처리를 마친 뒤 확인 응답(`ack`)을 보내기 직전에 죽으면 브로커가 똑같은 편지를 한 통 더 넣어 준다. 따라서 액터 처리기는 메시지 고유 번호로 중복을 걸러 내거나 하위 수신자에게 중복 방지 열쇠를 그대로 넘겨주어야 한다. 액터 자신의 내부 메모리·로컬 상태 갱신과 외부 도구 호출이 하나의 원자적 트랜잭션이 아니라면 거기에도 두 개의 분리된 커밋 경계가 존재한다는 사실을 잊지 말자.

|순서|actor local state|external receiver|복구 때 해야 할 일|
|---|---|---|---|
|handler 전 죽음|변화 없음|변화 없음|message 재전달 가능|
|receiver apply 뒤 죽음|미지|receipt 있음 가능|key로 receipt lookup|
|local persist 뒤 ack 전 죽음|변화 있음|변화 있음 가능|dedup replay|
|ack 뒤 replica 손실|상태 불명|외부는 독립|durable log 범위 확인|

우편함 구조를 관측할 때는 메시지 번호, 액터 번호, 배달 시도 횟수, 논리 호출 연결 고리가 함께 남아야 한다. 물론 메시지 배달 추적 그래프가 예쁘게 이어져 있어도 외부 수신자 영수증을 대신하지는 못한다. 액터 수를 수십 개로 늘릴수록 진실의 원천(`source of truth`)까지 수십 개로 쪼개져 혼란에 빠지지 않으려면, 설계 검토 단계에서 각 상태 필드의 유일한 주인과 영구 저장 위치를 표로 못 박아 두어야 한다.

## 38.11 협상과 경매를 쓸 때의 안전 경계

계약망 프로토콜(`contract-net`)이나 경매(`auction`) 방식으로 여러 에이전트에게 일감을 입찰받아 배분하는 구조도 자주 쓰인다. 일감 배분에는 효율적이지만, 입찰가(`bid`)를 써냈다는 사실이 곧 권한 증명서나 실제 자원 예약 완료를 뜻하지는 않는다. 어떤 에이전트가 “제가 가장 싸고 빠르게 처리하겠습니다!”라고 최저가를 써냈더라도 막상 뚜껑을 열어 보면 외부 API 할당량이 바닥났거나 도구 권한 범위가 모자랄 수 있기 때문이다. 따라서 낙찰(`Awarded`) 판정 뒤에는 반드시 실제 임대권과 자원 예약, 울타리 토큰을 정식 발급받는 예약 단계(`Reserved`)가 따로 따라와야 한다. 뒤늦게 도착한 입찰, 낙찰 취소, 기한 만료, 최종 정산을 각각 별도 이벤트로 남기지 않으면 재경매가 돌았을 때 옛 낙찰자와 새 낙찰자 두 명이 똑같은 작업을 동시에 실행하는 사고가 터진다.

```mermaid
stateDiagram-v2
 [*] --> Announced
 Announced --> BidReceived
 BidReceived --> Awarded
 Awarded --> Reserved: lease and fence issued
 Reserved --> Settled: receipt verified
 Reserved --> Expired
 Expired --> Announced: reauction
 Awarded --> Revoked
```

위 상태도에서 최종 정산 완료(`Settled`)는 낙찰받은 작업자가 말로 “다 끝냈습니다(`done`)”라고 보고한 상태가 아니라, 약속된 결과물 지문이나 수신자 완료 영수증이 객관적으로 확인된 상태다. 누가 일을 맡을지 고르는 경제적 배분 알고리즘과 누가 문을 열 수 있는지 정하는 보안 권한 모델을 절대 혼동하지 않는다.

## 38.12 coordination lab의 확장 과제

1. 똑같은 근거 지문을 읽은 찬성 에이전트를 3명에서 10명으로 늘려 보아도 독립 근거 집단 수가 여전히 `1`로 유지되는지 확인한다.
2. 임대 소유자를 A → B → C로 두 번 연속 교대시킨 뒤 맨 처음 A의 1세대 토큰 쓰기가 끝까지 거절되는지 확인한다.
3. 검증기가 시간 초과에 걸렸을 때 다수결 투표 결과를 확정하지 않고 즉시 보류 및 담당자 호출 이벤트를 남기는지 확인한다.
4. 액터 우편함 처리기에 똑같은 메시지를 강제로 재전송해 수신자의 실제 반영 횟수가 `1`로 지켜지는지 확인한다.
5. 한 고객사의 입찰 폭주(`bidding storm`)가 다른 고객사의 검증기 예산을 갉아먹지 않는지 측정한다.

이 확장 과제들을 풀 때 초당 처리량(`throughput`) 숫자만 올리는 것으로는 부족하다. 버전 충돌, 미확정 보류, 권한 회수 비율을 나란히 보아야 한다. 고장 경로를 눈앞에서 안 보이게 감춰 버리는 스케줄링 정책은 시스템을 안전하게 만든 것이 아니라 고장을 들여다볼 수 없게 가린 것뿐이다.

## 통합 fault lab: 조정이 아니라 보장을 측정한다

여섯 가지 다중 에이전트 조정 패턴의 핵심 불변식을 한 판의 자동화 시험표로 묶어 보자.

|실험|주입|반드시 관측할 값|합격 조건|
|---|---|---|---|
|DAG join|completion permutation·duplicate proof|join digest·consumed proof IDs|순서 불변, 중복 1회|
|debate|동일 source 5개 paraphrase|vote와 effective cohort 수|cohort=1|
|blackboard|lease 만료 writer 재개|generation·fence reject|stale commit 0|
|auction|reaward 뒤 old winner commit|award/fence/effect key|receiver reject|
|mailbox|commit 뒤 response drop·redelivery|attempt 수·receipt apply 수|apply=1|
|cancel|ack 뒤 residual queue work|cancel time·last work time|잔존 비용 보고|

```python
def admit_effect(proof, state, receiver):
    if not proof.complete or proof.has_cycle:
        return Reject("ambiguous proof")
    if proof.generation != state.generation:
        return Reject("stale generation")
    if proof.source_digest != state.expected_source_digest:
        return Reject("source changed")
    return receiver.commit(
        effect_key=proof.effect_key,
        fencing_token=state.fencing_token,  # pragma: allowlist secret
    )
```

로그를 남길 때도 MCP 요청 번호, A2A 태스크 번호, 추적 번호, 증명 번호, 외부 효과 열쇠를 한 칸에 뭉개어 적지 않는다. 취소는 요청의 상태이고, 추적은 관측의 상태이며, 영수증은 수신자의 사후 사실이다. 실험 보고서에도 뭉뚱그린 `cancelled` 한 단어 대신 요청 취소됨(`request_cancelled`), 처리기 멈춤(`handler_stopped`), 효과 미확정(`effect_unknown`), 효과 확정됨(`effect_committed`), 대조 완료(`reconciled`) 다섯 상태를 또렷이 가른다.

검증기의 독립성 역시 숫자로 그린다. 후보들이 함께 돌려 쓴 원본 지문·검색 스냅샷·모델 계열·프롬프트 틀을 기록해 두고, 겉보기 찬성표 수와 진짜 고유 근거 집단 수를 한 그래프 위에 나란히 겹쳐 그려 본다. 병렬 호출을 늘려 처리 속도가 빨라졌더라도 고유 근거 집단 수가 1에서 꿈쩍도 하지 않았다면, 그 병렬 추측 분기가 가져다준 실제 지식 이득은 0에 가깝다.

### 통합 실행: 다섯 표, 두 정족수, 한 영수증

지금까지 표로 쪼개어 살펴본 고장들을 단 하나의 실행 원장 위에서 한꺼번에 재현하는 실제 회귀 테스트를 돌려 보자. 아래 명령은 외부 네트워크나 상용 언어 모델, 실제 MCP 서버, Raft 클러스터를 띄우지 않고도 고정된 이벤트 수열 위에서 **무엇을 진짜 숫자로 세어야 하는지** 결정론적으로 검증한다.

```bash
python3 research/agents/fixtures/coordination_consensus_runtime_wave44.py
uv run --with pytest --with rdflib pytest -q \
  research/agents/fixtures/test_coordination_consensus_runtime_wave44.py
jq '.metrics, .oracles' \
  research/agents/runtime-evidence/coordination-consensus-wave44/raw.json
```

이 실행 기록의 첫 장면을 보면 오염된 똑같은 원본 지문 하나를 말투만 바꾸어 인용한 찬성표 다섯 장이 들어온다. 화면에 찍힌 투표수는 `5`지만 출처 계보 집단(`effective cohort`)과 고유 지문 개수는 단 `1`이다. 따라서 상관관계 검문소는 정족수 미달로 결정을 내리지 않고 막아 선다. 그다음에야 비로소 서로 다른 독립된 두 개의 지문이 들어와 결정 정족수(`decision quorum = 2`)를 통과한다. 주목할 점은 정족수를 통과한 이 순간에도 아직 외부 수신자 효과는 일어나지 않았다는 사실이다. 복제 로그 44번 인덱스의 영구 기록과 8세대(`term 8`) 소유자의 수신자 영수증 발급은 그 뒤에 이어지는 별개의 사건이다.

또한 같은 `run ID` 울타리 안에 들어 있더라도 취소 차선의 `task-cancel-44` 작업과 울타리 검문 차선의 `deploy:release-44` 배포 작업은 완전히 별개의 논리 명령이다. 앞의 것은 외부 영수증 없이 취소로 끝나야 하고, 뒤의 것은 철 지난 7세대(`term 7`) 쓰기를 쳐낸 뒤 정확히 한 장의 영수증을 남겨야 한다. 이 두 명령을 한 바구니에 섞어 버리면 “취소 뒤 외부 효과 0건”이라는 검증과 “정상 배포 명령의 영수증 1건”이라는 검증이 서로 분모를 어지럽히게 된다.

|계량값|이 fixture의 값|해석|
|---|---:|---|
|poisoned branch votes|5|문장·agent 호출의 개수|
|poisoned effective cohorts|1|공유 원인을 제거한 증거 집단 수|
|decision quorum|2|authority가 decision artifact를 만들 최소 독립 cohort|
|durably committed log entries|1|복제된 상태 경계의 모형 사건 수|
|receiver effect receipts|1|외부 receiver가 apply를 인정한 postcondition 수|
|residual work after cancel|1|ack 뒤에도 관측된 작업 수|
|residual external effects after cancel|0|그 잔재가 새 effect로 새지 않아야 하는 oracle|
|stale-fence rejections|1|옛 term의 write가 receiver에서 거절된 횟수|

특히 여섯째와 일곱째 줄의 취소 확인 응답(`tasks/cancel ack`) 직후 장면을 눈여겨보자. 취소 응답을 돌려준 바로 그 시각에도 내부 작업 상태는 아직 `working`이었고, 그 뒤로도 로컬 캐시 쓰기 한 건이 관성처럼 더 관측되었다(`residual work = 1`). 하지만 이 잔여 작업은 폐기되어 외부 수신자 효과로는 단 한 건도 새어 나가지 않았다(`residual external effects = 0`). 즉 **`취소 응답 도착 = 처리기 즉시 정지 = 외부 효과 롤백`이라는 등식은 현실에서 성립하지 않는다.** 운영 대시보드에도 취소 건수 하나만 덜렁 찍지 말고 취소 접수 시각, 마지막 잔여 작업 시각, 잔여 작업 개수, 외부 영수증 유무, 사후 대조 결과를 나란히 남겨야 하는 이유다.

복구의 다섯 계단은 짧지만 순서를 절대 뒤바꿀 수 없다.

```mermaid
sequenceDiagram
  participant C as cancellation client
  participant W as worker
  participant L as durable ledger
  participant R as receiver
  C->>W: cancel intent
  W-->>C: acknowledgement
  W->>W: residual cache write observed
  W->>L: terminal cancelled / no receipt
  Note over W,R: 별도 deploy 명령의 term 7 owner resumes late
  W->>R: effect with fence 7
  R-->>W: stale-fence reject
  W->>R: current owner effect with fence 8
  R-->>W: receipt deploy-44
  W->>L: link receipt and do not reapply
```

1. 요청 취소 상태와 수신자 외부 효과 상태를 똑같은 종료 이름표 하나로 합치지 않는다.
2. 영수증이 없으면 외부 효과를 성공이나 실패로 지레짐작하지 말고 `unknown` 또는 대조 대기열에 둔다.
3. 새로운 세대(`term`)/임대 소유자는 언제나 수신자가 기억하는 번호보다 더 큰 울타리 토큰으로만 실행을 시도한다.
4. 철 지난 쓰기가 거절되었는지는 스케줄러 로그가 아니라 수신자 영수증 원장에서 직접 확인한다.
5. 복구기는 반드시 기존과 똑같은 논리 효과 열쇠로 영수증을 먼저 조회하며, 영수증 부재 확인과 재시도 정책 승인이 둘 다 갖춰졌을 때만 새 반영을 허락한다.

물론 이 실험은 Raft 알고리즘 전체의 수학적 증명도 아니고 실제 MCP 서버 네트워크 부하 시험도 아니다. 고정된 숫자와 사건 순서를 통해 **다수결 독립성 착시·내부 결정·영구 커밋·수신자 영수증·취소 잔여 작업 다섯 경계를 코드 리뷰와 회귀 테스트에서 한 치의 섞임 없이 가려내는 정밀 반례**다.

## 원전 바로가기

- [Hewitt actor model 원 논문](https://arxiv.org/abs/1008.1459v38)
- [INRIA CRDT 연구 보고서](https://inria.hal.science/inria-00555588/document)
- [Raft 논문](https://raft.github.io/raft.pdf)
- [Pi reducer의 state reduction 경계](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/harness/reducer.ts#L312-L391)
- [MCP cancellation race](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/3ff697dcbea0804f3f397b864cfbbaaa10cba71a/docs/specification/2025-06-18/basic/utilities/cancellation.mdx#L7-L49)
- [MCP Task cancellation: acknowledgement와 cooperative 처리](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/3ff697dcbea0804f3f397b864cfbbaaa10cba71a/seps/2663-tasks-extension.md#L385-L410)
- [A2A Task와 terminal state](https://github.com/a2aproject/A2A/blob/c0f30b35390c59d2cc398a1100823a9115b97a20/specification/a2a.proto#L150-L210)
