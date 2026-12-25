# 29장. outbox·inbox·saga: 분산 효과를 한 transaction처럼 보지 않는 법

> **이 장의 킥** — 서로 다른 데이터베이스와 외부 API를 하나의 마법 트랜잭션으로 묶을 수는 없지만, 내 장부에 의도와 등기 번호를 함께 적는 발신함(`outbox`), 받는 쪽에서 중복을 흡수하는 수신함(`inbox`), 그리고 실패 시 반대 방향의 새 행동으로 수습하는 사가(`saga`)를 잇는 순간 중복과 누락 없는 복구 경계가 생긴다.
>
> - **왜 읽는가:** 로컬 DB에는 완료로 적혔는데 브로커 발송 전에 서버가 죽어 알림이 증발하거나, 여러 외부 도구를 연달아 호출하다 중간에 끊겨 앞선 예약만 덩그러니 남는 반쪽짜리 실행 장애를 해결해 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 에이전트가 두 개 이상의 외부 시스템 상태를 바꿀 때 중복 실행을 막는 법과, 데이터베이스 롤백이 불가능한 현장에서 보상 행동(`compensation`)을 설계하는 법이 궁금할 때 정독한다 · **건너뛰어도 될 때** — 발신함·사가 패턴을 이미 운영 중이고 죽은 줄 알았던 작업자가 뒤늦게 깨어나 결과를 덮어쓰는 소유권 충돌 문제가 급하다면 [30장](./30-lease-heartbeat-fencing.md)으로 바로 가도 좋다.

## 확인서가 갈라놓는 두 개의 동일한 timeout

네트워크 너머의 서버와 일할 때 가장 무서운 순간은 연결이 뚝 끊겼을 때다. 별도의 수신자 프로세스와 내구성을 최대로 높인 WAL 모드 SQLite(`synchronous=FULL`)를 띄워 놓고, 똑같은 ‘연결 끊김’ 고장을 아슬아슬한 두 지점에 각각 집어넣어 보았다.

|주입 위치|재시작 직후 ledger|안전한 복구|
|---|---|---|
|prepared commit 뒤, effect commit 전|`prepared`, receipt 없음, `apply_count=0`|같은 key로 재시도|
|effect+receipt commit 뒤, 응답 전|`applied`, receipt 있음, `apply_count=1`|재전송하지 않고 committed로 수렴|

호출자(`caller`)의 화면에 뜬 오류 메시지는 두 경우 모두 똑같은 ‘연결 끊김(`connection lost`)’이었다. 겉모습만 보고는 구별할 길이 없었던 두 사건의 진짜 차이는 수신자 쪽에 남은 확인서(`receipt`)를 조회한 뒤에야 비로소 드러났다. 첫째 경우는 실제 반영 직전에 끊겼으므로 같은 열쇠(`key`)로 다시 보내야 했고, 둘째 경우는 이미 반영이 끝난 뒤 돌아오던 답장만 유실되었으므로 완료(`committed`)로 정리해야 했다. 설령 두 번째 경우에 호출자가 같은 열쇠로 요청을 한 번 더 보내더라도, 수신자는 중복(`duplicate`)임을 알아채고 기존 영수증만 다시 내어 줄 뿐 실제 반영 횟수(`apply_count=1`)는 늘리지 않았다.

```sql
BEGIN IMMEDIATE;
INSERT INTO inbox(idempotency_key, payload_digest)
VALUES (?, ?) ON CONFLICT(idempotency_key) DO NOTHING;
-- 새 key일 때만 business state와 receipt를 함께 기록한다.
COMMIT;
```

다만 이 SQL 코드는 하나의 SQLite 데이터베이스 파일 안에서만 성립하는 **로컬 원자성**을 보여 줄 뿐이다. 이 코드가 잘 돈다고 해서 중간의 메시지 브로커와 바깥의 수많은 외부 SaaS 서비스까지 단번에 ‘정확히 한 번 실행(`exactly-once`)’이 완성되었다고 부풀려 해석하면 안 된다. 만약 외부 시스템이 처리 여부를 되물어볼 조회 계약을 제공하지 않는다면, 이어지는 복구 절차(`saga`)는 미확정 상태(`Unknown`)를 멋대로 자동 취소하려 들지 말고 운영자 확인 대기열로 넘겨야 한다.

이제 시야를 여러 서비스로 넓혀 보자. 에이전트가 이슈 티켓을 하나 만들고, 코드 저장소에 댓글을 달고, 메신저에 배포 알림을 띄우고, 서버 자산 목록을 갱신하는 네 단계 작업을 수행한다고 해 보자. 이 네 호출은 하나의 데이터베이스 트랜잭션으로 묶을 수 없다. 앞의 두 곳은 성공했는데 세 번째 메신저 호출에서 시간 초과가 나면, 이를 ‘전체 실패’라고 부를 수도 없고 ‘전체 성공’이라고 부를 수도 없다. **발신함(`outbox`), 수신함(`inbox`), 그리고 사가(`saga`)**는 이 불편한 분산 환경의 현실을 억지로 감추지 않고, 어디까지 실행되었고 어디서부터 수습해야 하는지 명확한 경계를 세우는 설계 패턴이다.

## 29.1 실패 장면: DB와 message broker 사이의 빈틈

분산 시스템에서 가장 고전적인 버그는 우리 데이터베이스와 메시지 브로커(우체통) 사이의 찰나의 틈새에서 터진다. 로컬 데이터베이스에 `작업=준비 완료`라고 저장(`commit`)한 직후 브로커에 메시지를 넣기(`publish`) 전에 프로세스가 죽으면, 데이터는 준비됐는데 아무도 일을 시작하지 않는 먹통 상태가 된다. 거꾸로 브로커에 메시지를 먼저 보낸 뒤 로컬 데이터베이스 저장 전에 죽으면, 메시지를 받아 든 소비자(`consumer`)가 아직 데이터베이스에 존재하지도 않는 유령 작업을 조회하다 오류를 낸다. 서로 다른 두 시스템을 쪼개지지 않는 하나의 트랜잭션으로 묶을 수 없다면, 프로그램은 어느 쪽이 진실인지 영구 저장 기록만으로 판별할 단서를 남겨야 한다.

우체국 등기 발송 대장을 떠올리면 원리가 아주 명쾌해진다. 내 업무 일지에 "주문 접수 완료"라고 적을 때, **똑같은 종이 한 장(하나의 로컬 DB 트랜잭션)에 "발송할 편지 내용과 고유 등기 번호"를 발신함(`outbox`) 칸에 함께 적어 두는 것**이다.

```mermaid
sequenceDiagram
  participant R as AgentRun reducer
  participant D as Local database
  participant O as Outbox worker
  participant B as Broker / receiver
  participant I as Inbox / consumer
  R->>D: transaction: state + outbox row
  O->>D: claim row with lease/fence
  O->>B: publish(message ID, digest)
  B->>I: deliver at least once
  I->>I: dedup inbox + business update
  I-->>B: receipt / ack
  O->>D: mark delivered from receipt
```

발신함(`outbox`) 패턴의 핵심은 네트워크 전송을 절대 실패하지 않게 만드는 마술이 아니다. **일을 하겠다는 의도(`intent`)와 앞으로 보낼 메시지의 고유 신분증(`message ID`)을 같은 로컬 트랜잭션 안에 나란히 묶어 남기는 것**이다. 이렇게 해 두면 배달부(`outbox worker`)가 골목에서 넘어져 재시작하더라도 새 편지 번호를 발급하지 않고 아까 적어 둔 똑같은 메시지 번호로 다시 배달을 시도한다. 메시지 브로커가 안전을 위해 같은 편지를 두 번 이상 배달(`at-least-once`)하더라도, 받는 쪽 현관의 수신함(`inbox`)이 `(메시지 번호, 내용 지문)` 쌍으로 중복을 걸러 흡수한다. 만약 메시지 번호는 같은데 내용 지문(`digest`)이 달라져 있다면 중복 성공으로 슬쩍 넘기지 않고 데이터 충돌(`conflict`)로 즉시 멈춰 세운다.

## 29.2 outbox는 retry queue가 아니다

발신함 테이블의 한 행(`OutboxRow`)은 단순한 재시도 대기열이 아니라 발송 계약서다. 최소한 논리적 작업 번호, 고유 메시지 번호, 정규화된 내용 지문, 목적지, 순서 정렬 키, 시도 횟수, 임대권과 울타리 토큰(`lease/fencing`), 그리고 현재 진행 상태가 담겨 있어야 한다.

```text
OutboxRow {
  outbox_id, logical_call_id, message_id, payload_digest,
  destination, ordering_key, state,
  attempt_no, next_attempt_at, lease_until, fencing_token,
  created_revision, delivered_receipt
}
```

상태 흐름을 `대기(pending) → 작업자 배정(claimed) → 발송 후 결과 미상(sent_unknown) → 전달 완료(delivered) | 복구 불능 보관함(dead_letter)`으로 촘촘히 나누는 이유가 있다. 네트워크 전송 함수 `send()`가 응답을 돌려주지 못하고 끊겼을 때 “아직 발송이 안 되었겠지”라고 넘겨짚지 않기 위해서다. 여기서 `sent_unknown`은 쓸데없이 늘려 놓은 실패 상태가 아니라, 무작정 재발송하기 전에 수신자 영수증을 먼저 조회해 보라고 알려 주는 소중한 운영 신호다. 만약 상대 서버가 상태 조회 기능을 제공하지 않고 브로커에서도 메시지 도착 여부를 확인할 길이 없다면, 맹목적 재시도가 부를 중복 사고 위험과 사람이 직접 확인하는 비용 사이에서 어느 쪽을 택할지 업무 규칙으로 명시해야 한다.

|상태|worker가 아는 사실|다음 안전한 일|
|---|---|---|
|pending|local intent durable|lease 획득 후 publish|
|claimed|한 worker가 시도 권한 획득|lease/fence 확인|
|sent_unknown|network/worker 결과 모호|receipt/status query|
|delivered|receipt durable|새 publish 금지|
|dead_letter|자동 복구 한계|원인·scope를 가진 escalation|

## 29.3 inbox는 consumer의 business transaction 안에 있다

메시지를 받는 소비자(`consumer`)가 이미 처리한 `message_id` 목록을 서버 메모리(`memory set`)에만 적어 두면, 서버가 재부팅되는 순간 기억이 날아가 똑같은 메시지를 한 번 더 처리하게 된다. 따라서 수신함의 중복 제거 기록은 **실제 업무 데이터를 고치는 작업과 반드시 같은 영구 데이터베이스 트랜잭션 안에** 묶여 있어야 한다.

```text
consume(message):
  if inbox[message.id] exists with same digest:
      return prior receipt
  if inbox[message.id] exists with other digest:
      return conflict
  transaction:
      insert inbox(message.id, digest)
      apply local business state
      persist receipt(effect_id)
  return receipt
```

이 구조는 소비자 자신의 데이터베이스 울타리 안에서는 ‘최대 한 번 반영(`at-most-once apply`)’에 맞먹는 든든한 보호막을 만든다. 하지만 소비자가 이 트랜잭션을 마친 뒤 다시 제3의 외부 API를 호출해야 한다면, 그 경계에는 또 하나의 발신함(`outbox`)이 필요하다. “수신함을 두었으니 시스템 처음부터 끝까지 정확히 한 번 실행이 보장된다”는 주장이 틀린 이유가 여기에 있다. [Jikji remote request](https://github.com/jikji-labs/jikji/blob/d0cb4997e1882f9f5fc28b0b601ddf97317baf43/jikji/pkg/toolnode/remote_runner.go#L91-L100) 코드처럼 실행 번호와 호출 번호, 중복 방지 재료를 패킷에 실어 보내는 구현은 훌륭한 첫걸음이지만, 패킷을 받는 수신자 쪽이 어떤 영구 저장소와 충돌 정책으로 이를 받아 내는지는 별도로 검증해야 한다.

## 29.4 saga는 rollback의 다른 이름이 아니다

여행을 떠나려고 항공권, 호텔, 렌터카 세 곳을 차례대로 예약하는 장면을 상상해 보자. 항공권과 호텔 결제는 끝났는데 마지막 렌터카가 매진되어 실패했다면 어떻게 해야 할까? 데이터베이스처럼 시간을 되감아 앞의 두 결제를 없던 일로 지우는 마법(`DB rollback`)은 현실 세계에 없다. 대신 호텔과 항공사에 각각 연락해 약관에 따라 예약을 취소하는 **새로운 반대 방향의 업무 행동**을 실행해야 한다. 이처럼 여러 개의 독립된 로컬 트랜잭션을 순서대로 엮고, 중간에 실패하면 앞서 성공한 단계들의 업무적 의미를 수습하기 위해 **보상 행동(`compensation`)**을 차례로 실행하는 설계가 바로 **사가(`saga`)**다.

보상 행동은 데이터베이스 롤백과 전혀 다르다. 이미 고객 휴대전화로 발송된 안내 문자를 회수하려면 별도 권한도 필요하고, 고객이 이미 읽었을 수도 있으며, 심지어 취소 요청 자체가 네트워크 장애로 또 실패할 수도 있다.

```mermaid
flowchart LR
  A[reserve capacity] --> B[create deployment]
  B --> C[publish notice]
  C --> D{all receipts?}
  D -->|yes| Z[commit saga outcome]
  D -->|no| X[choose compensation]
  X --> R1[compensate notice if possible]
  R1 --> R2[delete deployment if permitted]
  R2 --> R3[release capacity]
  R3 --> H[hold / escalate on unknown]
```

보상 행동의 순서는 얼핏 원래 진행 순서의 역순처럼 보이지만 언제나 기계적인 역순인 것은 아니다. 예를 들어 고객에게 나간 공지(`publish notice`)를 그냥 흔적도 없이 삭제해 버리면 감사 기록을 은폐하는 꼴이 되어 오히려 ‘정정 공지 발송’이 올바른 보상일 수 있고, 예약해 둔 서버 용량(`capacity`)을 너무 일찍 풀어 주면 아직 정리 중인 배포 작업과 충돌이 날 수도 있다. 따라서 사가 정의서에는 각 단계의 전진 행동(`forward action`), 완료 영수증 판정 조건, 보상 실행 전제 조건, 되돌림 불가능 여부, 그리고 최종 책임자(사람)를 나란히 적어 두어야 한다.

|단계|forward 성공의 근거|보상|보상하지 말아야 하는 조건|
|---|---|---|---|
|reserve|reservation receipt와 TTL|release reservation|이미 consumer가 사용 시작|
|create deployment|deployment ID/status|delete/scale down|새 revision이 이어짐|
|publish notice|provider receipt|정정 notice|삭제가 audit를 훼손|
|bill|ledger entry|credit/refund|법적 settlement 완료|

## 29.5 AgentRun에 묶는 identity

발신함과 사가가 에이전트 바깥의 백엔드 기반 시설처럼 보일지라도, 에이전트가 처음 행동을 제안한 순간부터 마지막 보상 호출까지 **끊어지지 않는 하나의 신분증 사슬(`identity chain`)**로 이어져야 한다.

```text
RunID / TurnID
  -> LogicalCallID
     -> OutboxID + MessageID + IdempotencyKey
        -> Consumer InboxID
           -> EffectID + ReceiptID
              -> SagaStepID / CompensationCallID
```

여기서 각 화살표는 단순히 추적 그래프를 예쁘게 그리기 위한 부모-자식 표시가 아니라, 실제로 데이터베이스에서 서로를 역조회할 수 있는 검색 열쇠다. 작업 내용이 바뀌어 작업 지문(`action digest`)이 달라졌다면 절대로 옛 `MessageID`를 재사용하지 않는다. 또한 보상 행동(`compensation`)을 실행할 때도 원래 작업의 열쇠를 덮어쓰지 않고 새로운 `LogicalCallID`를 발급받은 뒤, `compensates=original_effect_id`(어느 원래 효과를 수습하는 작업인지)라는 연결 고리를 명시적으로 남긴다. 그래야 “애초에 아무 사고도 없었던 것처럼” 감사 장부를 지워 버리는 실수를 막을 수 있다.

## 29.6 ordering, lease, poison message

데이터가 여러 칸(`partition`)으로 나뉘어 흐르는 브로커에서 시스템 전체의 모든 메시지가 시간순으로 도착할 것(`global ordering`)이라 기대하면 사가가 엉망으로 꼬인다. 따라서 정확히 어떤 정렬 기준 키(`ordering key`, 예: 같은 주문 번호나 같은 배포 대상) 안에서만 순서를 지키면 되는지 범위를 좁혀 선언해야 한다. 같은 정렬 키의 메시지를 여러 작업자가 나눠 집어 들 때도 단순 임대 시간(`lease`)만 믿으면 위험하다. 메모리 정리(`GC pause`)로 잠깐 멈췄던 옛 작업자가 뒤늦게 깨어나 메시지를 발행할 수 있기 때문이다. 수신자가 울타리 번호표(`fencing token`)를 검사하거나 수신함이 단조 증가하는 세대 번호(`monotonic generation`)를 대조해야 철 지난 작업자의 뒤늦은 덮어쓰기를 문전에서 거절할 수 있다.

몇 번을 다시 읽어도 처리를 터뜨리는 **독성 메시지(`poison message`)**는 무작정 재시도 횟수만 10번, 100번으로 늘린다고 해결되지 않는다. 데이터 형식 불일치(`schema mismatch`), 권한 철회, 깨진 본문, 하위 서비스 할당량 초과, 미확정 영수증은 저마다 처방이 다르기 때문이다. 복구 불능 보관함(`dead-letter`)으로 넘길 때는 비밀번호 원문을 복사해 넣지 말고, 민감 정보를 가린 본문 지문, 사유 코드, 시도 이력, 정책 버전, 그리고 수습 담당자 정보를 저장한다. 보관함에서 꺼내 다시 처리할 때도 이것이 기존 메시지 신분증을 그대로 살린 통제된 재전송인지, 아니면 아예 새로 기안한 업무 요청인지를 먼저 가려야 한다.

## 29.7 fault injection: 성공 count가 아니라 중복과 공백을 센다

사가와 발신함 설계를 검증할 때는 성공 건수가 몇 건 찍혔는지가 아니라 **중복 실행과 빠진 구멍(공백)이 0건인지**를 센다.

1. **DB 커밋 직후 작업자 강제 종료(DB commit 뒤 worker kill)**: 발신함에 `pending` 행이 온전히 남아 있어야 하며, 새로 뜬 작업자가 기존과 똑같은 `MessageID`로 메시지를 발행해야 한다.
2. **발행 직후 확인 응답 유실(publish 뒤 ack loss)**: 발신함 상태가 `sent_unknown`으로 남고, 수신함의 영수증을 조회한 뒤에야 비로소 `delivered`로 정리되어야 한다.
3. **소비자 반영 직후 추락(consumer apply 뒤 crash)**: 브로커가 메시지를 한 번 더 배달하더라도 수신함이 옛 영수증을 그대로 돌려주고 실제 업무 반영 횟수는 정확히 1로 유지되어야 한다.
4. **같은 열쇠, 다른 본문 지문(same key, different digest)**: 소비자가 즉시 `conflict` 오류를 내야 하며, 나중에 온 내용으로 조용히 덮어쓰면 실패다.
5. **보상 도중 추락(compensation crash)**: 원래 효과를 섣불리 ‘삭제됨’으로 바꾸지 말고, 보상 영수증이 확인되기 전까지는 미확정 보류(`unknown/hold`)로 남겨야 한다.
6. **임대권 만료 뒤 지연 도착(lease expiry)**: 늦게 깨어난 옛 작업자가 현재 세대보다 낮은 번호표로 발행을 시도하면 수신자가 거절해야 한다.

운영 관측 표에는 발신함 상태(`outbox_state`), 메시지 번호, 수신함 반영 횟수(`inbox_apply_count`), 영수증 번호, 사가 단계, 보상 상태, 울타리 토큰, 보관함 이관 사유를 나란히 둔다. 전송 지연 시간(`p99 latency`) 그래프만 쳐다보고 있으면 중복 결제나 누락된 작업, 사람 앞으로 쌓이는 수습 대기열을 놓치게 된다.

### 실행 실습: 네 개의 내구 DB와 네 개의 죽음

아래 실습은 생산자(`producer`), 브로커(`broker`), 소비자(`consumer`), 사가 조정자(`saga coordinator`) 네 역할을 **서로 분리된 네 개의 WAL SQLite 파일**로 구성해 돌린다. 브로커 역할까지 로컬 SQLite로 모사했으므로 Kafka나 AWS SQS, 실제 외부 결제 API의 네트워크 특성을 그대로 재현하는 실험은 아니다. 대신 데이터베이스 커밋과 메시지 발행 사이, 소비자 반영과 확인 응답 사이, 보상 기록 전후의 찰나의 틈새를 **실제 자식 프로세스 강제 종료(`os._exit`)**로 뚝 끊어 본다. 이 실험 범위가 소중한 이유는 “정확히 한 번”이라는 약속이 어느 영구 저장 경계 안에서만 참이 되는지를 맨눈으로 보여 주기 때문이다.

```bash
python3 research/agents/harnesses/outbox_inbox_saga/outbox_inbox_saga_harness.py --write-artifacts
uv run --with pytest --with rdflib pytest -q \
  research/agents/fixtures/test_outbox_inbox_saga_runtime_wave44.py
```

발송자(`publisher`) 코드의 핵심은 주문 상태 변경과 발신함 기록을 먼저 한 트랜잭션으로 디스크에 단단히 적은 뒤에만 브로커 전달을 시도하는 순서에 있다. 재시도 횟수(`publish_attempts`)가 올라가도 `message_id`는 절대 바뀌지 않는다.

```python
# producer.sqlite: order=reserved 와 outbox(message_id, digest, pending)는 이미 함께 commit 됐다.
broker.execute(
    "insert into deliveries(message_id, digest) values (?, ?)",
    (row["message_id"], row["digest"]),
)
if crash_after_publish:
    os._exit(86)       # local published 표시는 아직 쓰지 못했다.
producer.execute("update outbox set state='published' where message_id=?", (MESSAGE,))
```

소비자(`consumer`) 역시 수신함 중복 기록, 실제 좌석 배정 업무 반영, 권한 영수증을 단 하나의 SQLite 트랜잭션 안에 묶는다. 반영 직후 브로커에 확인 응답(`ack`)을 보내기 전에 프로세스가 죽으면 브로커는 미확인 메시지를 한 번 더 배달한다. 이때 재시작한 소비자는 수신함에서 같은 번호와 지문을 가진 행을 찾아내 예전 영수증만 돌려주고 업무 테이블은 두 번 건드리지 않는다.

```python
prior = consumer.execute(
    "select * from inbox where message_id=?", (delivery["message_id"],)
).fetchone()
if prior:
    return {"result": "duplicate", "receipt_id": prior["receipt_id"]}
consumer.execute("insert into inbox values (?,?,?)", (message_id, digest, receipt))
consumer.execute("insert into business values (?,1)", ("effect-seat-7",))
if crash_after_apply:
    os._exit(87)       # transaction은 이미 commit, broker ack는 아직 없다.
```

이 실습의 판정 기준(`oracle`)은 네 가지 죽음의 창문에서 아래 결과가 동시에 맞아떨어지는 것이다.

|사망 창|재시작 뒤 관찰할 delivery|business `apply_count`|복구 판정|
|---|---:|---:|---|
|`commit-before-publish`|1|1|같은 MessageID로 publisher 재시작|
|`publish-before-ack`|2|1|첫 delivery apply, 두 번째는 duplicate|
|`consumer-apply-before-ack`|1회 재전달|1|prior receipt로 ack|
|`compensation-failure`|해당 없음|forward와 별개|`compensation_unknown`을 재시작 대사 뒤에만 `compensated`로 전이|

특히 두 번째 행(`publish-before-ack`)을 눈여겨보자. 브로커 배달 건수는 2건인데 실제 업무 반영 횟수(`apply_count`)가 1건으로 지켜진 것은 **최소 한 번 배달(`at-least-once delivery`)과 소비자 로컬의 중복 제거 반영이 맞물려 작동했음**을 뜻한다. 이 표 하나만 보고 외부 카드사 API나 상용 메시지 브로커, 서로 다른 클라우드 데이터베이스 사이에서도 무조건 정확히 한 번 실행된다고 비약해서는 안 된다. 외부 수신자와 일할 때는 메시지 번호 조회, 영구 중복 방지 저장소, 충돌 정책, 영수증 조회 계약이 상대방에게도 있는지 따로 확인해야 한다.

보상 작업 도중의 실패 역시 어물쩍 롤백으로 덮지 않는다. 실습 코드는 예약 해제 보상이 끊기면 먼저 `compensation_unknown`(보상 결과 미상)으로 적고, 다음 복구 프로세스가 상태를 대조한 뒤에야 `compensated`(보상 완료)로 넘긴다. 실제 외부 서비스가 “이미 예약 해제됨”을 조회할 API를 주지 않는다면, 이 단계는 자동 재시도가 아니라 보류(`hold`) 및 담당자 호출로 이어져야 한다.

## 29.8 비교: 두 단계 commit 환상에서 벗어나기

|접근|무엇을 단순화하나|무엇을 숨기나|
|---|---|---|
|best-effort HTTP retry|일시 장애|commit 뒤 응답 유실|
|distributed 2PC|일부 participant atomicity|외부 API·가용성·운영 비용|
|outbox only|producer 공백|consumer duplicate와 third-party effect|
|inbox only|consumer duplicate|producer crash-before-send|
|saga|business recovery 경로|보상의 실패·비가역성|
|outbox+inbox+saga|각 경계의 사실|전역 exactly-once 보장은 여전히 없음|

다시 강조하지만 이 설계는 세상의 모든 네트워크 패킷을 딱 한 번만 전달하겠다는 약속이 아니다. 현실의 브로커는 대개 중복 배달을 허용하며, 우리의 진짜 목표는 **배달이 두 번 되더라도 실제 업무 효과가 두 번 일어나지 않게 막는 것**이다. 또한 보상(`compensation`)도 과거의 실패를 지우개로 지우는 일이 아니다. 이미 고객의 눈에 잘못된 알림이 보였다면 몰래 삭제하는 것보다 정정 알림 발송과 장애 기록 보관이 훨씬 정직하고 올바른 복구다.

## 29.9 saga orchestration과 choreography의 선택

사가를 운영하는 방식에는 크게 두 가지가 있다. 중앙의 지휘자 하나가 악보를 보며 각 악기에 다음 순서를 지시하는 **오케스트레이션(`orchestration`)** 방식과, 중앙 지휘자 없이 각 무용수가 앞 사람의 동작(이벤트)을 보고 제 차례에 맞춰 이어 추는 **코레오그래피(`choreography`)** 방식이다. 오케스트레이션은 전체 진행 흐름과 시간 초과, 보상 상태를 한눈에 읽고 통제하기 쉽지만 중앙 조정자에 부하와 권한이 쏠릴 수 있다. 반면 코레오그래피는 개별 서비스의 자율성이 높지만 단계가 많아지면 전체 업무 규칙과 순환 고리(`event loop`)를 추적하기가 급격히 어려워진다. 특히 에이전트 시스템을 만들 때 언어 모델 계획기(`planner`)를 사가 오케스트레이터와 혼동하기 쉬운데, 모델이 자연어로 적어 낸 계획 문장은 서버가 죽어도 살아남는 영구 사가 상태(`durable saga state`)가 아니다.

|방식|강점|주 실패|AgentRun에 필요한 보완|
|---|---|---|---|
|orchestration|step·timeout·보상 가시성|central coordinator outage|durable saga ledger와 lease|
|choreography|서비스 느슨한 결합|event loop·숨은 dependency|causal IDs와 loop budget|
|model-only plan|유연한 설명|restart 뒤 계획 drift|structured saga definition|
|workflow engine|retry scheduling|외부 receipt를 자동 보장하지 않음|inbox/outbox·status query|

어느 방식을 고르든 각 단계마다 ‘명령 접수됨(`command accepted`)’, ‘업무 효과 확정됨(`business effect committed`)’, ‘보상 가능 상태(`compensation eligible`)’를 구별해 주는 영수증 판별식이 있어야 한다. 브로커가 메시지를 잘 받았다는 응답(`ack`) 하나만 보고 실제 서버 배포가 완료(`ready`)되었다고 주장해서는 안 된다. 언어 모델이 다음 단계를 제안할 수는 있어도, 현재 사가 상태를 확인하고 허용된 다음 전이를 결정하는 최종 권한은 결정론적 사가 합산기(`saga reducer`)가 쥐어야 한다.

## 29.10 retry 폭풍과 backpressure

하위 외부 서비스가 일시적으로 느려졌을 때 수백 대의 발신함 작업자가 약속이라도 한 듯 동시에 재시도를 퍼부으면(`retry 폭풍`), 대기열 지연은 눈덩이처럼 불어나고 수신자의 중복 검사 저장소마저 과부하로 주저앉는다. 대기 시간을 두 배씩 늘리는 지수 백오프(`exponential backoff`)만 넣어도 같은 시각에 실패한 요청들이 똑같은 박자로 다시 몰려들 수 있다. 따라서 무작위 흔들림(`jitter`), 목적지별 동시 호출 상한, 테넌트별 할당량, 회로 차단기(`circuit breaker`), 복구 불능 보관함 임계치를 함께 묶어 배압(`backpressure`)을 걸어야 한다. 여기서 절대 무너지면 안 되는 원칙은 **트래픽 압박이 행위의 보안 우선순위를 바꾸지 못하게 하는 것**이다. “대기열에서 너무 오래 기다렸으니 이번엔 사람 승인 없이 그냥 보내 주자”는 식의 규칙은 절대로 존재해서는 안 된다.

|신호|해석|안전한 반응|
|---|---|---|
|outbox age 증가|destination 또는 worker 병목|admission rate 조절, backlog 공지|
|unknown receipt 증가|response loss/receiver query 결함|새 publish보다 reconciliation 우선|
|duplicate inbox hit 증가|producer retry 또는 broker replay|digest conflict와 attempt pattern 조사|
|compensation queue 증가|forward failure 또는 설계 불가역성|human owner와 risk review|
|dead-letter 재처리 반복|원인 미해결|automatic replay 중단|

## 29.11 data retention과 audit의 충돌

수신함(`inbox`)이 중복 실행을 막으려면 이미 처리한 열쇠들을 일정 기간 기억하고 있어야 한다. 하지만 영원히 모든 열쇠를 다 들고 있으면 개인정보 보관 규정 위반과 저장 비용 폭증에 부딪힌다. 반대로 기억 유효 기간(`TTL`)을 너무 짧게 잡으면, 브로커 구석에 며칠째 밀려 있던 지연 메시지가 뒤늦게 도착했을 때 처음 보는 새 요청인 줄 알고 중복 실행해 버릴 위험이 생긴다. 따라서 수신함의 보관 기간은 브로커의 최대 지연 시간, 재시도 허용 기한, 법적 감사 보관 의무, 외부 서비스의 중복 키 유지 기간, 그리고 중복 사고가 났을 때의 피해 금액을 함께 저울질해 정해야 한다. 열쇠가 만료된 뒤에도 재전달이 일어날 가능성이 있는 구조라면 이를 ‘만료 후 잔여 중복 위험’으로 문서에 정직하게 명시하고, 금전이나 삭제 같은 고위험 작업에는 훨씬 수명이 긴 영수증 원장이나 사람의 사전 검토를 붙인다.

감사 기록을 남긴다며 메시지 본문 전체를 여기저기 통째로 복사해 두지 말고, 정규화 지문(`canonical digest`)과 민감 정보를 가린 최소한의 속성만 기본으로 남긴다. 물론 해시 지문만으로는 분쟁이나 사고 조사를 끝까지 해결할 수 없는 순간도 있으므로, 별도의 암호화 증거 금고(`secure evidence vault`), 열람 이력 기록, 삭제 전파, 사고 보존 잠금을 따로 설계해야 한다. 발신함과 수신함 테이블이 보안 금고 역할까지 저절로 해 주지는 않는다.

## 29.12 독자가 따라갈 디깅 순서

현장에서 “고객에게 똑같은 배포 알림이 두 번 나갔습니다!”라는 중복 장애가 접수되면, 성급하게 소비자 알림 화면 코드부터 고치려 들지 말고 끝에서부터 거꾸로 실타래를 감아 올라가자.
1. 먼저 최종 업무 효과 번호(`business effect ID`)로 수신함 영수증을 찾는다.
2. 그 영수증에 적힌 `MessageID`로 브로커의 배달 기록들을 전부 모아 본다.
3. 이어서 발신함 행(`outbox row`)의 시도 이력과 임대권·울타리 토큰, 생산자의 논리 호출 번호, 승인 및 작업 지문을 역방향으로 따라간다.

이 역추적을 해 보면 똑같은 `MessageID`가 진짜로 두 번 반영된 것인지, 생산자가 재시도하면서 실수로 새 `MessageID`를 발급한 것인지, 수신함 보관 기한(`TTL`)이 지나 중복 방지막이 걷힌 것인지가 선명하게 갈라진다. 우리가 흔히 ‘중복 사고’라고 뭉뚱그려 부르는 현상 뒤에는 브로커의 중복 배달, 생산자의 새 번호 재발급, 소비자의 트랜잭션 분리 버그, 또는 사용자가 비슷한 작업을 실제로 두 번 승인한 경우까지 최소 네 가지 서로 다른 원인이 숨어 있다. 보상 조치를 취할지 말지도 이 네 가지 중 무엇인지 가려낸 뒤에야 올바르게 결정할 수 있다.

### 장을 닫기 전 체크리스트

- [ ] 내부 상태 변경과 발신함 의도(`outbox intent`)가 같은 로컬 트랜잭션에 묶여 저장되는가?
- [ ] 발신함 작업자가 죽었다가 재시작해도 기존 `MessageID`와 내용 지문(`digest`)을 그대로 유지하는가?
- [ ] 수신함 중복 검사와 실제 업무 데이터 갱신이 하나의 영구 트랜잭션 경계 안에 있는가?
- [ ] 같은 열쇠에 다른 내용 지문이 들어올 때 조용히 덮어쓰지 않고 충돌(`conflict`) 오류로 멈추는가?
- [ ] 발송 결과 미상(`sent_unknown`) 상태에서 맹목적 재시도 전에 영수증·상태 조회를 먼저 수행하는가?
- [ ] 사가(`saga`)의 각 단계마다 영수증 판별식·보상 전제 조건·비가역성 여부가 적혀 있는가?
- [ ] 단순 임대 시간(`lease`)뿐 아니라 철 지난 작업자를 막을 울타리 토큰(`fencing`)이나 단조 증가 검사가 있는가?
- [ ] 복구 불능 보관함(`dead-letter`)이 방치된 재시도 무덤이 아니라 담당자가 배정된 수습 대기열로 운영되는가?

### 원전

- [Temporal activity retry options](https://github.com/temporalio/sdk-go/blob/213f751d5117fd5621ef6dd55a21b78d605c9696/workflow/activity_options.go#L83-L90)
- [Jikji remote runner request identity](https://github.com/jikji-labs/jikji/blob/d0cb4997e1882f9f5fc28b0b601ddf97317baf43/jikji/pkg/toolnode/remote_runner.go#L91-L100)
- [AWS transactional outbox pattern](https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/transactional-outbox.html)
- [Sagas paper](https://www.cs.cornell.edu/andru/cs711/2002fa/reading/sagas.pdf)
