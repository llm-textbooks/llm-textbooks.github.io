# 37장. 최소 AgentRun 골든 실습: 한 번의 실행을 끝까지 증명한다

> **이 장의 킥** — 에이전트 안전성의 뼈대는 거창한 프레임워크가 아니라 `실행 번호(RunID) → 상태 버전 → 도구 승인 → 논리 호출 → 중복 방지 열쇠 → 수신자 영수증` 여섯 고리가 한 줄로 끊기지 않고 이어지는지에 달려 있다. 딱 다섯 부품만 남긴 최소 실험대에서 이 사슬을 증명해 두면 나중에 프레임워크를 통째로 갈아 끼워도 안전 기준선은 흔들리지 않는다.
>
> - **왜 읽는가:** 온갖 화려한 UI와 벡터 DB, 외부 도구를 한꺼번에 엮어 데모를 만들었다가 장애가 나면 어느 부품에서 상태가 꼬였는지조차 찾지 못하는 ‘블랙박스 에이전트’ 문제를 뿌리부터 해결해 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 앞 장들에서 배운 승인·영수증·미확정(`Unknown`) 복구·관측 분리 원칙을 가장 작은 단일 실행 원장으로 직접 꿰어 보고 회귀 테스트 기준선을 만들고 싶을 때 정독한다 · **건너뛰어도 될 때** — 단일 실행의 골든 원장 구조는 이미 손에 익었고 여러 에이전트가 동시에 상태를 고칠 때의 다수결 착시와 조건부 갱신(`CAS`) 실습이 궁금하다면 [38장](./38-multiagent-coordination-lab.md)으로 넘어가도 좋다.

이 책의 골든 실습은 무겁고 거대한 상용 에이전트 프레임워크를 설치해 기능을 자랑하는 경연 대회가 아니다. 비행기 전체를 조립하기 전에 엔진과 연료 밸브, 비상 차단 스위치 몇 개만 지상 시험대(`test bench`)에 올려놓고 연료관을 일부러 끊어 보는 것처럼, **가장 작은 `AgentRun`을 직접 빚어 정상 경로와 고장 경로에서 무엇이 진짜 사실인지 가려내는 훈련**이다. 이 골든 실습이 남기는 최종 산출물은 그럴듯한 한국어 답변이 아니라 `RunID → state revision → tool approval → LogicalCallID → idempotency key → receiver receipt` 여섯 고리를 빈틈없이 한 줄로 꿴 영구 원장(`ledger`)이다. 이 여섯 고리만 단단히 이어 놓으면 내일 당장 유행하는 다른 프레임워크로 갈아타더라도 우리의 안전 계약은 그대로 살아남는다.

> **실습 상태 — 계약과 실행 fixture의 결합.** 본문에 등장하는 `agent-lab` 명령어는 핵심 계약을 직관적으로 보여 주기 위한 설명용 인터페이스다. 실제로 돌아가는 자동 회귀 검증 묶음은 저장소 루트의 `python3 research/agents/fixtures/run_volume3_labs.py`이며, 본문의 각 명령 예시는 그 검증 스크립트가 검사하는 신분증·영수증 계약을 사람이 읽기 쉽게 펼쳐 적은 것이다.

## 37.1 최소 구성은 왜 작아야 하는가

시중의 에이전트 입문 예제들은 대개 첫 장부터 언어 모델, 실시간 스트리밍 채팅 화면, 벡터 데이터베이스, 웹 브라우저 조작기, 대여섯 개의 외부 도구, 분산 메시지 대기열을 한꺼번에 주렁주렁 매단다. 시연할 때는 멋져 보이지만 고장이 한 번 터지면 어디가 최초 발화점인지 찾을 길이 없다. 그래서 이 장은 군더더기를 모두 덜어 내고 꼭 필요한 다섯 부품만 실험대 위에 올린다.

|component|책임|반드시 durable한 것|절대로 판정하지 않는 것|
|---|---|---|---|
|run reducer|상태 전이|RunID·state revision·event|receiver commit|
|policy gate|scope와 action digest|decision·expiry·policy revision|모델 답의 사실성|
|worker|attempt 실행|AttemptID·logical call link|timeout의 의미|
|receiver|효과 dedup·receipt|idempotency key·receipt|상위 workflow 성공|
|observer|trace·metric·log|가능하면 loss disposition|권위 있는 효과 verdict|

```mermaid
sequenceDiagram
  participant U as user
  participant A as AgentRun reducer
  participant P as policy gate
  participant W as worker
  participant D as durable receiver
  U->>A: input and principal
  A->>A: append state revision 1
  A->>P: proposed action digest
  P-->>A: approved policy revision 7
  A->>W: logical call L, key K
  W->>D: apply K
  D-->>W: durable receipt R
  W-->>A: receipt R
  A->>A: terminal committed revision 2
```

위 순서도의 모든 화살표는 두루뭉술한 자연어 문장이 아니라 데이터 형식이 고정된 이벤트(`typed event`)여야 한다. 단순히 `"tool succeeded"`라고 적힌 텍스트 한 줄만 보고는 수신자가 정확히 무슨 일을 했는지, 어느 열쇠로 중복을 걸러 냈는지, 누가 몇 번 정책으로 승인했는지 알 도리가 없다. 반대로 영수증(`receipt`)을 남긴다는 말이 도구가 뱉어 낸 거대한 출력 원문 전체를 원장에 다 복사해 넣으라는 뜻도 아니다. 민감한 결과 본문은 수신자 저장소가 쥐고 있되, 실행 원장에는 영수증 번호·효과 지문·처리 상태처럼 나중에 아귀를 맞출(`재조정`) 때 꼭 필요한 최소 열쇠만 남긴다.

## 37.2 실습 전제와 안전한 작업 공간

이 실습은 쓰고 버릴 수 있는 일회용 SQLite 데이터베이스와 메아리 수신자(`echo receiver`)만으로 돌아간다. 실제 카드 결제나 고객 이메일, 운영 서버 배포용 비밀키(`credential`)는 근처에도 얼씬하지 않게 한다. 실제 인터넷 너머의 API를 부르는 대신 로컬 수신자가 반영 횟수(`apply_count`)와 영수증을 로컬 파일에 기록하게 만들어, 찰나의 추락 창문(`crash window`)을 내 컴퓨터 안에서 언제든 100% 재현한다. 작업 시작 전에 전용 임시 폴더를 또렷이 지정하고, 실습이 끝나면 정확히 그 폴더만 치운다.

```bash
export LAB_DIR="$(mktemp -d ./agentrun-lab.XXXXXX)"
export RUN_ID='golden-run-001'
export LOGICAL_CALL_ID='golden-call-001'
export IDEMPOTENCY_KEY='golden-key-001'
printf '%s\n' "$LAB_DIR"
```

자동화 스크립트를 짤 때도 `mktemp`가 엉뚱한 시스템 폴더를 가리키도록 고치지 않는다. 첫 단계의 합격 기준(`oracle`)은 출력된 경로가 저장소 안쪽의 일회용 폴더이며, 환경 변수가 비어 있어도 아무런 비밀키나 운영 서버 주소를 요구하지 않는다는 점이다. 또한 실험이 만드는 모든 레코드에는 시험용 표식(`lab marker`)을 박아 두어 실제 운영 감사 기록과 절대 섞이지 않게 막는다.

## 37.3 정상 경로를 실행하고 결과가 아니라 증거를 읽는다

계약을 명확히 드러내는 가상의 명령줄 도구 `agent-lab`이 다음과 같이 작동한다고 해 보자. 다시 한 번 일러두지만 아래 `agent-lab`은 별도로 설치하는 상용 패키지가 아니라 우리가 구현해야 할 입출력 계약을 보여 주는 **설명용 명령**이며, 실제 파이썬 검증 실행은 40장의 통합 회귀 명령으로 돌린다. 사내에서 어떤 언어와 프레임워크로 구현하든 입력 인자와 판정 기준의 본뜻은 그대로 유지해야 한다.

```bash
agent-lab init --state "$LAB_DIR/state.sqlite" --receiver "$LAB_DIR/receiver.sqlite"
agent-lab run --state "$LAB_DIR/state.sqlite" --receiver "$LAB_DIR/receiver.sqlite" \
  --run-id "$RUN_ID" --principal analyst --tenant lab \
  --logical-call-id "$LOGICAL_CALL_ID" --idempotency-key "$IDEMPOTENCY_KEY" \
  --action '{"kind":"echo","target":"lab-only","value":"hello"}'
agent-lab inspect --state "$LAB_DIR/state.sqlite" --run-id "$RUN_ID" --json | jq .
agent-lab receipt --receiver "$LAB_DIR/receiver.sqlite" --key "$IDEMPOTENCY_KEY" --json | jq .
```

평화로운 정상 실행에서 확인해야 할 **판정 기준(`expected oracle`)**은 네 가지다.

1. 실행 원장에 승인(`approved`)과 확정(`committed`) 이벤트가 순서대로 적혀 있으며, 확정 이벤트는 수신자 영수증 번호를 정확히 가리킨다.
2. 수신자 쪽 영수증은 작업 지문(`action digest`) 및 중복 방지 열쇠와 일치하며 실제 반영 횟수(`apply_count`)가 정확히 `1`이다.
3. 시도 번호(`AttemptID`)는 개별 작업자의 이번 시도를 구별해 주지만, 변하지 않는 논리 호출 번호(`LogicalCallID`)와 중복 방지 열쇠의 자리를 빼앗지 않는다.
4. 관측기(`observer`)의 추적 로그를 통째로 지워 버려도 실행 원장과 수신자 조회 두 가지만으로 최종 완료 판정을 완벽히 복원할 수 있다.

```mermaid
stateDiagram-v2
  [*] --> Proposed
  Proposed --> Approved: current policy and digest match
  Approved --> Prepared: stable logical identity allocated
  Prepared --> Committed: durable receiver receipt
  Prepared --> Unknown: worker or network boundary lost
  Unknown --> Committed: receipt lookup proves apply
  Unknown --> Aborted: receiver contract proves no apply
  Approved --> Rejected: stale scope or revision
```

상태도 한가운데 자리 잡은 `Unknown`(미확정)은 대충 얼버무린 에러 문구가 아니라 시스템이 스스로를 지키는 **안전 대기 상태**다. 작업자가 로컬 장부에 `Committed`를 적기 직전에 죽었을 수도 있고, 아예 수신자에 닿기도 전에 죽었을 수도 있기 때문이다. 진실을 아직 모르는 이 순간에 성급히 `Failed`라 찍고 재발사하거나 `Succeeded`라 찍고 사용자에게 완료 보고를 올리는 두 선택 모두 아무 근거 없는 도박이다.

## 37.4 fault injection A: apply 뒤 worker를 죽인다

골든 실습의 하이라이트는 역시 **수신자 반영 직후 추락(`crash-after-apply`)** 실험이다. 수신자가 데이터베이스 반영을 마친 바로 그 찰나, 응답 패킷을 돌려보내기 직전에 작업자 자식 프로세스를 끊어 버린다. 이때 실제 운영 프로세스에 함부로 종료 신호를 쏘지 말고 실험 도구가 제공하는 정밀 고장 지점(`--failpoint`) 스위치를 사용한다.

```bash
agent-lab run --state "$LAB_DIR/state.sqlite" --receiver "$LAB_DIR/receiver.sqlite" \
  --run-id golden-run-crash --principal analyst --tenant lab \
  --logical-call-id golden-call-crash --idempotency-key golden-key-crash \
  --failpoint after-receiver-apply || true
agent-lab inspect --state "$LAB_DIR/state.sqlite" --run-id golden-run-crash --json | jq .
agent-lab receipt --receiver "$LAB_DIR/receiver.sqlite" --key golden-key-crash --json | jq .
```

여기서 합격 기준은 첫 줄 명령어가 0이 아닌 에러 코드를 뱉고 죽었다는 사실이 아니다. 로컬 실행 원장의 상태는 정직하게 `Unknown`으로 멈춰 서 있고, 동시에 수신자 영수증 테이블에는 `apply_count = 1`이 단단히 박혀 있어야 한다. 이 비대칭 상태를 눈으로 확인한 뒤 대조 복구(`reconcile`) 명령을 돌린다.

```bash
agent-lab reconcile --state "$LAB_DIR/state.sqlite" --receiver "$LAB_DIR/receiver.sqlite" \
  --run-id golden-run-crash
agent-lab inspect --state "$LAB_DIR/state.sqlite" --run-id golden-run-crash --json | jq .
```

대조 복구가 끝나면 아까 수신자가 만들어 두었던 바로 그 영수증 번호를 이어받아 로컬 상태가 `Committed`로 아귀가 맞아야 한다. 만약 복구 과정에서 새 열쇠를 발급하거나 작업을 한 번 더 실행해 반영 횟수가 2가 되었다면 불합격이다. 만일 연동하려는 실제 외부 서비스에 영수증 조회 API가 아예 없다면, 그 구간에서는 절대 ‘정확히 한 번 실행’을 주장할 수 없으며 `Unknown` 건을 사람 검토 대기열로 안전히 넘기는 경계까지만 약속해야 한다.

## 37.5 fault injection B: policy가 stale해진다

두 번째 고장은 **시효 지난 승인(`stale policy`)**이다. 승인을 받아 둔 직후 실제 반영(`commit`)을 부르기 전에 테넌트의 보안 정책 버전을 한 단계 올려 본다(아래 `advance-policy`는 실험 전용 명령이다). 뒤늦게 출발하려는 작업자는 아까 받아 둔 옛 승인을 그대로 통과시켜서는 안 된다.

```bash
agent-lab approve --state "$LAB_DIR/state.sqlite" --run-id golden-run-stale
agent-lab advance-policy --state "$LAB_DIR/state.sqlite" --tenant lab
agent-lab commit --state "$LAB_DIR/state.sqlite" --receiver "$LAB_DIR/receiver.sqlite" \
  --run-id golden-run-stale || true
agent-lab inspect --state "$LAB_DIR/state.sqlite" --run-id golden-run-stale --json | jq .
```

합격 기준은 원장에 `stale_approval` 또는 `revision_mismatch`(버전 불일치)라는 명확한 거절 사유가 적히고, 수신자 쪽에는 영수증이 단 한 장도 생기지 않는 것이다. 언어 모델이 여전히 똑같은 도구 호출 JSON을 자신 있게 내놓고 있다는 사실은 아무 상관 없다. 승인이란 “모델의 제안이 그럴듯해 보인다”는 감상평이 아니라, 특정 작업 지문·테넌트 범위·만료 시각·정책 버전 네 가지가 묶인 좁은 출입증이기 때문이다.

## 37.6 fault injection C: 관측을 끊는다

세 번째 고장은 **관측 파이프라인 절단**이다. 관측기(`observer`) 스위치를 완전히 끄고 읽기 전용 실행과 외부 효과 실행을 한 건씩 돌려 본다. 분산 추적 화면에서는 모든 스팬 그래프가 감쪽같이 사라진다. 그럼에도 외부 효과 실행의 최종 완료 판정은 수신자 원장 조회를 통해 아무 지장 없이 확인되어야 한다. 또한 읽기 전용 실행은 원본 근거가 부족할 때 `unknown`을 내야 하며, 관측 로그가 안 보인다는 사실을 답변 실패나 보안 통과로 엉뚱하게 오독하지 않아야 한다.

|실험|관측에서 사라질 수 있는 것|사라지면 안 되는 것|oracle|
|---|---|---|---|
|exporter down|span·metric 일부|policy decision|durable revision record|
|worker kill|마지막 log line|receiver receipt|idempotency lookup|
|sampling|child span|run state|state transition ledger|
|redaction|raw argument|action digest|digest equality|

## 37.7 cleanup과 재현 패키지

실험대를 치울 때는 순서가 생명이다. 반드시 최종 영수증과 실행 원장 기록을 먼저 `evidence.json` 파일로 내보내 박제한 다음에만 임시 폴더를 지운다. 폴더를 먼저 밀어 버리면 영수증을 다시 대조할 길이 사라지므로, 실제 장애 현장에서도 청소보다 증거 보전을 앞세우는 습관을 몸에 배게 해야 한다.

```bash
agent-lab export --state "$LAB_DIR/state.sqlite" --receiver "$LAB_DIR/receiver.sqlite" \
  --out "$LAB_DIR/evidence.json"
jq '.runs[] | {runId, terminal, receiptId}' "$LAB_DIR/evidence.json"
rm -rf "$LAB_DIR"
```

셸에서 `rm -rf`는 변수 값이 비거나 잘못 확장되면 대형 참사를 부를 수 있으므로, 실제 자동화 코드에서는 폴더 생성 직후 정규 경로(`canonical path`)를 확인해 저장소 아래의 일회용 실험 폴더일 때만 삭제를 허락한다. 이 책의 어떤 뒷정리 명령도 운영 데이터베이스나 공용 클러스터 네임스페이스를 지우는 용도가 아니다.

## 37.8 골든 실습 체크리스트

- [ ] 단 하나의 실행 번호(`RunID`)와 재시도마다 새로 생기는 시도 번호(`AttemptID`)를 뚜렷이 구별했는가?
- [ ] 승인 기록이 작업 지문·권한 범위·정책 버전·만료 시각 네 가지를 한 묶음으로 잡고 있는가?
- [ ] 중복 방지 열쇠(`idempotency key`)가 재시도 때마다 새로 바뀌지 않고 유지되는가?
- [ ] 수신자 영수증이 확인되지 않으면 성급한 실패 대신 `Unknown` 상태를 보존하는가?
- [ ] 대조 복구(`reconcile`)가 기존과 똑같은 열쇠로 먼저 조회하며 새로운 부수 효과를 만들지 않는가?
- [ ] 추적 대시보드가 텅 비어 있어도 권한 원장과 수신자 조회만으로 최종 판정을 내릴 수 있는가?
- [ ] 고장을 한꺼번에 섞지 않고 한 번에 하나씩 주입해 각각의 판정 기준을 독립 확인했는가?

## 37.9 이 실습이 보장하지 않는 것

로컬 SQLite 루프백 수신자 실험은 대륙 간 정족수 합의, 실제 카드사 결제 망의 정산 규약, 거짓 영수증을 꾸며 내는 악의적 수신자, 서버 간 물리 시계 오차, 클라우드 공급자 전면 장애까지 검증해 주지 않는다. 또한 두 작업의 해시 지문(`action digest`)이 같다는 사실이 사용자의 자연어 속마음까지 똑같다는 보증도 아니다. 이 작은 실습의 진짜 가치는 100줄짜리 코드로 세상의 모든 분산 문제를 끝냈다고 자랑하는 데 있지 않고, 어떤 상용 제품을 들여오든 **“이 상태의 최종 권위는 누가 쥐고 있는가?”**를 날카롭게 따져 묻는 눈을 길러 주는 데 있다.

### 골든 artifact를 regression test로 남긴다

골든 실습은 한 번 손으로 돌려 보고 덮어 둘 일회성 연습이 아니다. 내보낸 `evidence.json` 파일 전체를 글자 그대로 비교(`snapshot diff`)하려 들지 말고, 절대 깨지면 안 되는 **핵심 불변식(`invariant`)만 뽑아 자동 회귀 테스트로 고정**한다. 정상 경로의 `apply_count == 1`, 추락 경로의 중간 `Unknown` 상태 경유, 대조 복구 뒤 원래 영수증 번호 유지, 시효 지난 승인의 영수증 0건 같은 조건들이다. 반면 실행할 때마다 바뀌는 타임스탬프, 무작위 추적 번호, 외부 요청 번호는 비교 대상에서 뺀다. 변하는 값과 변하면 안 되는 값을 갈라놓지 않으면 사소한 출력 서식 변경 때마다 테스트가 깨져 정작 치명적인 중복 방지 회귀 버그를 놓치게 된다.

|invariant|정상 경로|crash 경로|나쁜 regression|
|---|---|---|---|
|logical identity|한 key|같은 key 유지|retry가 새 key 생성|
|effect count|1|reconcile 뒤에도 1|2회 apply|
|terminal evidence|receipt 참조|Unknown 후 receipt 참조|timeout을 Failed로 확정|
|approval|digest/revision 일치|stale면 거절|과거 승인 재사용|

이렇게 만들어 둔 골든 불변식은 나중에 에이전트 프레임워크를 교체할 때 든든한 인수 시험지가 된다. 새 런타임의 명령어 이름과 이벤트 필드 모양이 완전히 달라지더라도, 똑같은 고장 지점에서 똑같은 안전 판정을 내놓지 못한다면 이관 위험(`migration risk`)이 즉시 드러난다. 반대로 내부 구현이 아무리 달라도 고정된 논리 신분증과 영구 수신자 영수증을 지킨다면 겉모습에 휘둘리지 않고 계약 수준에서 냉정하게 비교할 수 있다.

## 37.10 골든 랩 확장: partition과 관측 손실을 분리한다

체크포인트가 어디까지 복원하는지는 [28장](28-event-log-checkpoint-replay.md)에서, 울타리 세대 번호가 옛 작업자를 막는 범위는 [30장](30-lease-heartbeat-fencing.md)에서, 고장 유형별 최종 판정은 [31장](31-fault-injection-recovery.md)에서 각각 다루었다. 이 마지막 절에서는 세 계약을 새로 발명하지 않고 하나의 통합 회귀 실험으로 깔끔하게 묶어 본다.

아래 의사코드는 단순 실행 출력이 아니라 **세 가지 사후 조건(`postcondition`) 자체를 골든 기준선으로 박제**하는 구조를 보여 준다.

```python
effect_key = stable_key(run_id, step_id, tool_name)
expected_generation = policy_snapshot.generation

result = execute(effect_key, expected_generation)
if result.transport_error:
    observed = receiver.lookup(effect_key)
    if observed.applied:
        commit_receipt(observed.receipt)
    else:
        mark_unknown(reason="receiver-unconfirmed")

assert receiver.apply_count(effect_key) <= 1
assert no_write_accepted(fencing_generation - 1)
assert admitted_results_have_generation(expected_generation)
```

### 실험 행렬

| trial | 주입 시점 | 반드시 수집할 사후조건 |
|---|---|---|
| crash-before-apply | effect 호출 직전 | receiver apply count 0 |
| crash-after-apply | receipt commit 직전 | 조회 후 중복 없이 commit 복원 |
| crash-after-commit | caller 응답 직전 | replay가 apply를 반복하지 않음 |
| replica partition | policy generation 변경 뒤 | stale payload 미채택, 복구 수렴 |
| telemetry loss | exporter 차단 | effect 판정은 durable/receiver 증거로 유지 |

```mermaid
flowchart LR
  S[seed fixture] --> N[normal run]
  N --> G[golden postconditions]
  S --> C[crash windows]
  S --> P[replica partition]
  S --> T[telemetry loss]
  C --> V[compare receipts/apply count]
  P --> V
  T --> V
  V --> K{all invariants pass?}
  K -->|yes| R[regression artifact]
  K -->|no| B[typed failure bundle]
```

### 실행 manifest의 최소 필드

```json
{
  "binary_revision": "<commit>",
  "run_id": "harness-assigned",
  "topology": {"peers": 3, "fault": "symmetric-l2-partition"},
  "budgets": {"queue_ms": 500, "fanout": 2, "retry": 1},
  "generation": {"policy": "g2", "fencing": 8},
  "postconditions": ["apply_count<=1", "old_fence_rejected", "replicas_converged"],
  "cleanup": {"surviving_processes": 0}
}
```

다시 강조하지만 골든 비교는 시계 타임스탬프나 임시 포트 번호를 글자 그대로 대조하지 않는다. 고정된 논리 신분증, 정규화된 이벤트 순서, 영수증 해시, 복제 노드별 가시 데이터 집합, 유형화된 에러 코드만 비교한다. 손실량(`RPO`)은 잃어버린 이벤트·영수증 건수로 적고, 복구 시간(`RTO`)은 안전한 대조 완료까지 걸린 시간으로 적는다.

### 최종 체크리스트

- [ ] 응답 시간 초과(`timeout`)를 자동 롤백 완료로 착각해 처리하지 않았는가?
- [ ] 관측 로그 공백과 실제 외부 효과 부재를 철저히 분리했는가?
- [ ] ‘없음(`false`)’ 부정 판정에 전체 목록 완전성(`complete inventory`) 증거가 붙어 있는가?
- [ ] 대기열·병렬 분기·재시도 예산이 실행 명세서에 명시되어 있는가?
- [ ] 테넌트 좌표와 정책 세대 번호가 함께 울타리 검문(`fence`)되는가?
- [ ] 실험이 끝난 뒤 살아남은 자식 프로세스와 임시 네트워크 고장 규칙이 0건으로 정리되었는가?

## 원전 바로가기

- [Pi agent loop의 tool-result reduction](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L279-L370)
- [Pi reducer의 deterministic state transition](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/harness/reducer.ts#L312-L391)
- [Temporal worker shutdown boundary](https://github.com/temporalio/sdk-go/blob/213f751d5117fd5621ef6dd55a21b78d605c9696/internal/internal_worker_base.go#L899-L929)
- [PROV-O: activity·entity·agent 관계](https://www.w3.org/TR/prov-o/)
