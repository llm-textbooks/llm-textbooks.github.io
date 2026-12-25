# 13장. 호출은 끝났지만 효과는 끝나지 않을 수 있다

> **이 장의 킥** — 송금 버튼을 눌렀는데 타임아웃이 났을 때 내 화면의 함수 호출은 끝났지만 은행 계좌의 이체 효과는 이미 끝났을 수도, 아직 시작 전일 수도 있다. `논리 호출`·`전송 시도`·`외부 효과`·`수신자 영수증` 네 가지 번호표를 나누고 송신 아웃박스(`outbox`)와 수신 중복 제거함(`inbox`)을 맞물려야 타임아웃 뒤의 안개(`unknown`) 속에서 중복 사고 없이 길을 찾는다.
>
> - **왜 읽는가:** 타임아웃 직후 아무 확인 없이 재실행(`blind replay`)해 같은 메시지를 두 번 보내고 두 번 결제하거나, 로컬 취소 로그만 믿고 원격 서버 작업도 취소됐다고 오판하는 분산 효과 장애를 해결한다.
> - **읽기 가이드:** **꼭 읽을 때** — 결제·배포·메시지 발송·티켓 생성·파일 수정처럼 바깥세상을 실제로 바꾸는 쓰기 도구를 운영 환경에 올릴 때 · **건너뛰어도 될 때** — 단일 쓰기 도구의 멱등성과 사후 대조(`reconciliation`)는 이미 갖추었고 여러 갈래를 동시에 띄우는 병렬·추측 실행의 손익과 취소 잔여 비용이 궁금하다면 [14장](./14-parallel-speculation.md)으로 넘어가도 좋다.

> 선수 지식: [8장](./08-model-request-retry.md)의 attempt와 [12장](./12-permission-approval-sandbox.md)의 effect-time 재검사. 이 장을 마치면 timeout 뒤 `failed`와 `unknown`을 구별하고 receipt 기반 복구 절차를 세울 수 있다.

## 한 실행을 끝까지 따라가 보기

내 컴퓨터에서 직접 돌려 본 종단 간 실험 하나를 복기해 보자. 하나의 `run_id` 아래에 검색 후보, 권한 판정, 원본 파일의 줄 번호와 해시, 세 갈래 병렬 계산, 취소 요청과 취소 확인, 논리적 외부 효과, 그리고 최종 수신 확인서까지 열여덟 개의 사건을 빠짐없이 매달았다. 모든 사건은 하나의 `trace_id`와 1번부터 18번까지의 일련번호를 공유했다. 검색기는 후보 세 건을 건져 올렸지만 1차 권한을 통과한 것은 두 건뿐이었고, 원본 파일 해시까지 완전히 맞아떨어진 고유 근거는 단 한 건이었다. 세 실행 갈래는 모두 그 하나의 근거를 읽고 계산을 벌였으며, 최종 승자로 뽑힌 갈래 딱 하나만 중복 방지 열쇠(`idempotency key`)를 들고 수신자를 호출했다. 그 뒤 SQLite 기반 수신자 프로세스를 일부러 껐다 다시 켰는데도 아까 발급된 똑같은 완료 확인서와 반영 횟수 `apply_count=1`이 흔들림 없이 조회되었다.

이 열여덟 걸음 속에서 차례로 등장한 `검색됨(retrieved)`, `허용됨(allowed)`, `검증됨(verified)`, `승자 선정(winner)`, `취소 요청(cancel_requested)`, `취소 확인(cancel_acknowledged)`, `효과 적용(effect_applied)`, `영수증 관측(receipt_observed)`은 결코 `success=true` 한 칸으로 압축할 수 없는 별개의 사실들이다. 실제로 1차 권한 통과 직후 권한 항목을 지워 버린 대조 실험에서는 승자가 뽑혔는데도 효과 직전 재검문에서 거절되어 수신자가 아예 시작조차 되지 않았다. **경주에서 1등 승자가 되었다는 사실이 곧 바깥세상을 바꿀 확정(`commit`) 권한은 아니다.**

```python
# 의사코드다. proof와 policy 객체의 실제 검증 API는 구현체가 제공해야 한다.
def may_dispatch(candidate, proof, policy_now):
    return (candidate.generation == proof.generation
            and proof.unique_row
            and proof.source_span_complete
            and proof.hash_matches
            and policy_now.allowed)
```

위 다섯 줄짜리 함수는 네트워크 너머의 분산 트랜잭션을 마법처럼 만들어 주는 주문이 아니다. 다만 다섯 조건 가운데 어느 것이 거짓(`false`)이고 어느 것이 아직 확인되지 않았는지(`unknown`)를 덮어 감추지 않고 실행 직전 마지막 문턱을 단단히 닫아 주는 문지기다.

바깥세상을 바꾸는 쓰기 도구에서 운영자를 가장 곤혹스럽게 만드는 순간은 단연 **응답 시간 초과(`timeout`)**다. 요청을 보낸 쪽은 약속한 시간 안에 답장을 받지 못했다. 그렇다면 패킷이 아예 출발도 못 한 걸까? 상대방 서버가 처리는 다 끝냈는데 돌아오던 답장만 길에서 끊긴 걸까? 아니면 상대방 서버가 절반쯤 처리하다가 멈춘 걸까? 네트워크 선과 별도 프로세스가 가로놓인 현실 세계에서는 보낸 쪽 혼자서 이 세 가지 경우를 구별할 재주가 없다. 그렇기 때문에 타임아웃이 난 직후에 적을 수 있는 가장 정직한 상태는 ‘실패’가 아니라 ‘알 수 없음(`unknown`)’이다.

이 장은 **논리 호출(`logical call`)**, **전송 시도(`attempt`)**, **외부 효과(`external effect`)**, **완료 영수증(`receipt`)** 네 개의 이름표를 분리해 이 안개 구간을 돌파한다. 이름을 복잡하게 늘리려는 현학적인 놀이가 아니라, 두 번 발송되는 사고와 눈감고 재실행(`blind retry`)을 막기 위해 꼭 필요한 최소한의 안전 어휘다.

## 13.1 네 ID의 역할

| 단위 | 뜻 | 예 |
|---|---|---|
| LogicalToolCall | 사용자가 의도한 한 행동 | “배포 채널에 이 diff 알림” |
| ToolAttempt | 그 행동을 실행한 n번째 시도 | timeout 뒤 attempt 2 |
| EffectID | 수신자 세계에서의 business 변화 | message `msg-991` |
| Receipt | effect와 call을 연결하는 durable 근거 | receiver dedup record |

모델이나 라우터가 붙인 `call_id`만 달랑 있고 상대방 수신자가 그 번호를 장부에 적어 두지 않는다면, 그 번호는 로그를 엮어 보는 참고 메모(`correlation hint`)에 그친다. 시도 번호가 `attempt=2`로 올라갔다는 기록은 같은 목적을 위해 초인종을 두 번째 눌렀다는 뜻이지 알림 메시지를 두 통 보내 달라는 뜻이 아니다. 마찬가지로 로컬 실행기의 종료 코드 `exit 0`이나 추적 스팬의 초록불은 보낸 쪽 실행기가 본 현상일 뿐 상대방이 발급한 완료 영수증의 대용품이 될 수 없다.

```mermaid
sequenceDiagram
  participant L as Logical call ledger
  participant E as Executor
  participant R as Receiver
  L->>L: prepare(call_id, action_digest, idem_key)
  L->>E: attempt 1
  E->>R: request(idem_key)
  Note over E,R: commit 뒤 응답 유실 가능
  R--xE: timeout
  E->>L: outcome=unknown
  L->>R: status query / reconcile
  alt receipt exists
    R-->>L: effect_id + committed receipt
    L->>L: committed
  else no receipt and retry contract exists
    L->>E: attempt 2, same logical identity
  else ambiguous
    L->>L: hold / escalate
  end
```

## 13.2 retry가 해결하지 못하는 창

아래 표의 가운데 세 행, 특히 상대방이 반영한 직후 응답만 사라지는 구간이 바로 앞뒤 안 가리는 재실행(`blind replay`)을 절대 금지해야 하는 이유다.

| 실패 지점 | caller가 아는 사실 | disposition |
|---|---|---|
| dispatch 전 crash | receiver에 안 갔을 가능성이 큼 | prepared/failed, 재시도 정책 가능 |
| receiver 도착 전 network failure | 전달 여부 불명 | unknown 또는 transport-specific 판단 |
| receiver commit 전 crash | receiver 상태 조회 필요 | unknown |
| receiver commit 뒤 response loss | 효과는 이미 있을 수 있음 | unknown, dedup/status query |
| receipt durable write 뒤 client crash | reconcile로 commit 복원 가능 | committed 가능 |

워크플로 엔진인 Temporal의 액티비티 재시도 설정과 클라이언트 통신 재시도 코드는 작업 스케줄링과 네트워크 전송 차원의 재시도를 체계적으로 다룬다. [Temporal activity retry options](https://github.com/temporalio/sdk-go/blob/213f751d5117fd5621ef6dd55a21b78d605c9696/workflow/activity_options.go#L83-L90) 하지만 프레임워크에서 재시도 옵션을 켰다고 해서 내가 호출하는 외부 결제사나 메신저 API가 중복 요청을 알아서 걸러 준다는 보장은 생기지 않는다.

Temporal의 인터페이스와 문서를 꼼꼼히 읽어 보면 워크플로 식별자, 재시도 정책, 생존 박동(`heartbeat`)이 각각 서로 다른 실패 창을 메우는 도구임을 알 수 있다. [Temporal heartbeat interface](https://github.com/temporalio/sdk-typescript/blob/1327f2d5ae77210555bbafc01fbdeaca3e9499eb/packages/workflow/src/workflow.ts#L254-L261)

## 13.3 receiver가 가져야 하는 계약

중복 사고를 막는 가장 명쾌하고 강력한 설계는 요청을 받는 상대방 서버에 **수신 중복 제거함(`receiver inbox / dedup table`)**을 두는 것이다. 요청마다 변하지 않는 중복 방지 열쇠(`idempotency key`)와 정규화된 행동 요약 해시(`action digest`)를 함께 실어 보내면, 수신자는 이미 장부에 적힌 열쇠가 다시 들어왔을 때 작업을 새로 실행하는 대신 아까 보관해 둔 영수증을 그대로 꺼내 돌려준다. 만약 열쇠 번호는 아까와 똑같은데 안에 담긴 행동 해시가 달라졌다면, 조용히 덮어쓰거나 통과시키지 말고 즉시 충돌 오류(`conflict`)로 경보를 울려야 한다.

```text
receive(key, action_digest):
  if inbox[key] exists and inbox[key].digest == action_digest:
      return inbox[key].receipt
  if inbox[key] exists:
      return conflict
  atomically persist inbox(key, digest) and business effect
  return receipt(effect_id, committed_at)
```

위 의사 코드에서 가장 까다로운 한 단어가 바로 `atomically`(한 묶음으로 쪼개지지 않게)다. 수신자 자신의 데이터베이스에 열쇠를 적는 일과 외부 상용 SaaS에 이메일을 쏘는 일이 서로 다른 서버에서 벌어진다면 한 번의 DB 트랜잭션으로 묶을 수 없기 때문이다. 그 틈새를 메우려고 송신 대기함(`outbox`), 외부 서비스 자체의 멱등 키 연동, 상태 조회, 보상 작업 같은 추가 안전망이 등장한다. 클라이언트 쪽에 재시도 라이브러리 하나를 설치했다고 해서 정확히 한 번 실행(`exactly-once`)을 달성했다고 말할 수 없는 까닭이 바로 여기에 있다.

Jikji의 원격 실행기가 고객사·실행·호출 번호와 선택적 중복 방지 재료를 패킷에 담아 보내는 코드는 이 프로토콜을 여는 좋은 첫 단추다. [Jikji remote request](https://github.com/jikji-labs/jikji/blob/d0cb4997e1882f9f5fc28b0b601ddf97317baf43/jikji/pkg/toolnode/remote_runner.go#L91-L100) 그 바통을 이어받는 수신자 서버가 그 열쇠를 어느 저장소에 얼마의 유효 기간(`TTL`) 동안 보관하며 내용 충돌을 어떻게 막는지는 수신자 코드와 통합 테스트로 끝까지 확인해야 한다.

## 13.4 취소·보상·rollback을 분리하라

일상 대화에서는 비슷하게 쓰이는 세 단어를 시스템 설계에서는 칼같이 갈라놓아야 한다. **취소(`cancel`)**는 아직 출발하지 않은 작업을 막거나 지금 돌고 있는 처리기에 멈춰 달라는 신호를 보내는 일이다. **롤백(`rollback`)**은 데이터베이스 트랜잭션처럼 이미 건드린 상태를 원자적으로 감쪽같이 원래대로 되돌리는 일이다. **보상(`compensation`)**은 이미 바깥세상에 벌어진 일을 수습하기 위해 반대 방향의 새로운 외부 효과를 하나 더 일으키는 일이다(예: 잘못 송금된 돈을 돌려받는 환불 이체, 이미 올라간 오타 공지에 대한 정정 공지 게시). 보상 작업에는 원래 작업과 별개의 권한 심사, 별개의 실패 처리, 별개의 새 영수증이 필요하다.

Codex의 병렬 취소 테스트가 처리기 시작 전 취소와 완료 뒤 취소를 별도 케이스로 검증하는 이유도 같다. [Codex parallel cancellation tests](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/parallel.rs#L419-L675) 화면의 취소 버튼이 곧 원격 서버의 롤백 스위치라는 환상을 버리고, 취소 신호가 도착한 시점에 따라 남겨야 할 기록이 다르다는 사실을 코드로 못 박아 둔 것이다.

## 13.5 reconciliation worker

사후 대조 일꾼(`reconciliation worker`)은 실패한 요청을 무작정 다시 쏘아 대는 재시도 데몬이 아니다. 안개 속에 멈춰 선 `unknown` 작업들의 진실을 밝혀 매듭짓는 **사후 판정관**이다. 가장 안전하고 보수적인 대조 순서는 아래 여섯 단계를 따른다.

1. 지속 장부(`durable ledger`)에서 미해결 논리 호출 번호, 행동 해시, 중복 방지 열쇠, 지금까지의 시도 이력을 읽어 온다.
2. 상대방 수신자에게 처리 상태 조회(`status query`)를 요청하거나 수신함 기록을 확인한다.
3. 이미 처리된 영수증이 발견되면 장부를 `committed`(확정 완료)로 갱신하고 결과를 합류시킨다.
4. 영수증이 없음을 명확히 확인했고 수신자가 동일 열쇠 중복 차단을 보장한다면, 아까와 **똑같은 열쇠**를 달아 새 전송 시도를 보낸다.
5. 상대방이 상태 조회 기능을 제공하지 않거나 해시 충돌이 났다면 자동으로 밀어붙이지 않고 보류(`hold`)한 뒤 사람 담당자에게 올린다(`escalate`).
6. 이미 잘못 반영된 결과를 되돌려야 한다면 기존 호출의 재시도가 아니라 새로운 논리 호출 번호와 새 영수증을 가진 보상 작업으로 출발시킨다.

대조 일꾼 프로세스 자신도 서버 장애로 두 대가 동시에 뜰 수 있으므로 작업 임대권(`lease`)과 펜싱 번호표, 흔들리지 않는 작업 식별자, 감사 기록을 갖추어야 한다.

## 13.6 실습: loopback receiver의 세 가지 kill

내 컴퓨터 안에서 작은 SQLite 수신 서버(`loopback receiver`)를 하나 띄워 놓고, 아래 세 지점에서 일부러 자식 프로세스를 강제 종료(`kill -9`)해 보면 모든 실패 창이 눈앞에 선명하게 펼쳐진다.

| kill 위치 | 기대 결과 |
|---|---|
| prepare 전 | attempt가 시작되지 않았음 |
| receiver apply 뒤 receipt 전 | caller=unknown, receiver 조회로만 복원 |
| local receipt write 뒤 | reconciler가 committed receipt를 발견 |

매 실험마다 장부에는 `logical_call_id`, `attempt_no`, `idempotency_key`, `effect_id`, `receiver_state`, `caller_state` 여섯 칸을 기록한다. 이 실습의 절대 합격 조건은 딱 두 줄이다. 어떤 시점에 프로세스를 죽이고 재시도와 대조기를 돌리더라도 **하나의 논리 호출은 수신자 쪽에 최대 한 번의 변화만 일으켜야 하며(`at most one effect`)**, 영수증을 눈으로 확인하기 전까지 호출자 상태는 정직하게 `unknown`을 유지해야 한다.

## 13.7 운영 체크리스트

- [ ] 단순 재시도 횟수(`retry_count`) 숫자 하나 대신 논리 호출·시도·효과 번호를 모두 분리해 기록한다.
- [ ] 응답 시간 초과 직후의 기본 동작을 무작정 재전송(`blind replay`)이 아니라 상대방 상태 조회로 잡는다.
- [ ] 수신자 서버가 중복 방지 열쇠와 정규화된 행동 해시를 영구 저장소 위에서 함께 대조한다.
- [ ] 중복 방지 열쇠의 보관 기한(`TTL`) 만료, 우연한 열쇠 충돌, 같은 열쇠에 다른 인자가 온 충돌 상황을 테스트한다.
- [ ] 로컬 실행기의 정상 종료 로그와 상대방 수신자의 완료 영수증을 서로 다른 통계 지표로 집계한다.
- [ ] 사후 보상 작업을 취소·롤백과 구별하고 별도의 권한 승인과 영수증으로 관리한다.
- [ ] `unknown` 상태로 대기 중인 미결 작업들의 경과 시간을 모니터링하고 기준 시간 초과 시 담당자에게 경보를 올린다.

## 13.8 비보장

중복 방지 열쇠 하나를 요청 헤더에 붙였다고 해서 세상의 모든 외부 서비스가 정확히 한 번 실행되는 마법의 성으로 바뀌지는 않는다. 구식 외부 API가 그 헤더를 그냥 무시할 수도 있고, 한 번의 업무 행동이 두세 개의 외부 시스템을 연달아 건드릴 수도 있으며, 영수증을 적어 두는 장부 저장소 자체가 멈출 수도 있다. 이 장의 목표는 현실에 없는 완벽한 확실성을 있는 것처럼 포장하는 데 있지 않다. **정확히 어느 지점에서 확실성의 끈이 끊어졌는지 기록하고, 바로 그 매듭에서부터 안전하게 사후 대조를 시작하게 만드는 데 있다.**

확실성이 끊긴 지점을 놓치지 않고 적으려면 에이전트의 중심 실행 루프 자체가 그 상태를 구분할 칸을 갖고 있어야 한다. 모델 샘플링 시도, 진행 중인 비동기 도구 작업, 취소 신호, 실행 후 검문을 별도 상태 전이로 짜 넣어 `unknown`이 태어나는 코드 줄을 정확히 짚어 내는 루프 설계법은 뒷부분 [42장](./42-loop-engineering.md)에서 함수 단위로 깊게 파고든다.

## 13.9 action digest는 무엇을 묶어야 하는가

중복 방지 열쇠를 아무 뜻 없는 무작위 번호(`UUID`) 하나로만 발급하면, 클라이언트 버그로 똑같은 열쇠 번호에 전혀 다른 파괴적 명령이 실려 왔을 때 수신자가 이를 구별하지 못하고 옛 영수증을 잘못 돌려주거나 엉뚱한 동작을 하게 된다. 반대로 요청 패킷 전체 바이트를 무작정 해시 함수에 집어넣으면 재전송할 때마다 바뀌는 전송 시각(`timestamp`)이나 연결 번호 때문에 똑같은 행동을 매번 새로운 행동으로 오판해 중복 차단이 깨진다. 따라서 행동 해시(`action digest`)에는 **변하지 않는 업무상의 본래 의도**만 정제해 묶어야 한다.

| 효과 | digest에 포함할 것 | 보통 제외할 것 |
|---|---|---|
| 메시지 발송 | tenant, recipient/channel, canonical body, attachments | transport retry timestamp |
| 파일 write | workspace, resolved path, desired content/diff, precondition revision | UI label |
| HTTP mutation | method, normalized target, semantic body, auth scope | client connection ID |
| 결제/배포 | account/environment, amount/artifact digest, precondition | trace span ID |

여기서 빼놓기 쉬운 핵심 재료가 **사전 전제 버전(`precondition revision`)**이다. “현재 `main` 브랜치에 배포하라”는 문장은 아직 안전한 행동 명세가 아니다. 정확히 어떤 빌드 결과물을, 어느 환경에, 우리가 방금 확인한 몇 번 커밋 상태를 전제로 올리는지까지 해시에 묶어 두어야, 몇 시간 뒤 지연된 재시도가 그사이 다른 코드로 바뀐 브랜치 위를 엉뚱하게 덮어쓰지 않는다. 수신자는 오직 `같은 열쇠 + 같은 행동 해시` 조합만 정당한 재전송으로 인정하고, `같은 열쇠 + 다른 행동 해시`는 심각한 클라이언트 버그나 위조 공격으로 보아 즉시 차단해야 한다.

## 13.10 outbox와 inbox는 왜 함께 나오는가

보내는 쪽 서버 안에서 로컬 장부에 “지금 보낸다”고 적는 순간과 실제 네트워크 카드로 패킷이 나가는 순간 사이에도 찰나의 추락 틈새(`crash window`)가 존재한다. 이때 로컬 데이터베이스 트랜잭션 안에 ‘보낼 작업 봉투’를 송신 대기함(`outbox`) 테이블에 먼저 안전하게 적어 두고, 별도의 배달 일꾼이 이를 꺼내 상대방에게 전달하는 패턴을 쓰면 출발 전 유실을 막고 모든 시도를 투명하게 추적할 수 있다. 그리고 받는 쪽 서버에는 수신 중복 제거함(`inbox`)을 둔다. 이 **아웃박스 + 인박스** 짝을 맞추면 네트워크상에서는 패킷이 최소 한 번 이상(`at-least-once`) 중복 배달되는 거친 현실을 있는 그대로 인정하면서도, 실제 업무 변화는 수신자 쪽 입구에서 딱 한 번으로 걸러 낼 수 있다.

```mermaid
flowchart LR
  A[AgentRun logical call] --> O[(Caller outbox)]
  O --> W[delivery worker]
  W --> I[(Receiver inbox/dedup)]
  I --> B[Business effect]
  B --> R[Receipt]
  R --> C[(Caller reconciliation ledger)]
  W -->|timeout| U[unknown queue]
  U --> Q[status query / same-key retry]
```

물론 이 구조에도 마지막 트랜잭션 경계는 남는다. 수신자가 자기 `inbox` 테이블에 기록하는 일과 외부 제3자 시스템을 부르는 일이 한 데이터베이스 안에 있지 않다면 여전히 두 작업 사이가 쪼개질 수 있다. 아웃박스와 인박스는 실패 창을 좁히고 드러내는 검증된 공학 패턴이지 모든 분산 문제를 지우는 마법 지팡이가 아니므로, 언제나 고장 주입 테스트가 짝으로 따라붙어야 한다.

## 13.11 여러 효과를 한 요청에서 다룰 때

사용자가 채팅창에 한 줄로 “설정 파일 고치고, 테스트 돌려서 통과하면 배포하고, 공지 채널에 알려 줘”라고 적었다고 해서 외부 효과까지 한 덩어리가 되는 것은 아니다. 하나의 `Run` 안에 파일 쓰기, 테스트 실행, 운영 배포, 공지 메시지 발송이라는 네 개의 독립된 논리 호출과 각각의 영수증이 차례로 매달려야 한다. 앞 단계 파일 수정이 성공했다고 뒷단계 운영 배포 권한이 자동 통과되는 것도 아니고, 마지막 공지 메시지 전송이 타임아웃 났다고 해서 이미 끝난 운영 배포가 저절로 롤백되는 것도 아니다.

| 단계 | 권장 disposition |
|---|---|
| diff 생성 | observation/proposal |
| file write | effect receipt 또는 unknown |
| test run | observation, artifact digest |
| deploy | 별 approval·effect receipt |
| notification | deploy receipt를 참조하는 별 effect |

여러 단계가 얽힌 작업을 수습할 때도 순서와 근거가 있어야 한다. 배포를 되돌리는 보상 작업을 하려 해도 아까 정확히 몇 번 빌드가 배포되었는지 확정 영수증이 먼저 있어야 하며, 공지 채널에서 알림 글만 지웠다고 배포가 취소된 셈이 되지는 않는다. 거창하게 사가(`Saga`) 패턴이라는 이름을 붙이기 전에 각 단계의 보상 행동이 어떤 권한을 요구하고 그 보상 자체가 실패할 때는 어떻게 멈출지부터 종이에 적어야 한다.

## 13.12 effect 상태의 관측과 SLO

외부 효과를 다루는 실행기의 건강 상태는 ‘도구 호출 성공률 99%’라는 숫자 하나로 절대 읽을 수 없다. 아래 여섯 가지 지표를 핵심 계기판으로 삼아야 한다.

| 지표 | 질문 |
|---|---|
| `unknown_effect_age` | 얼마나 오래 판정되지 않은 write가 남는가 |
| `receipt_join_rate` | attempt 중 receipt로 합류한 비율은 얼마인가 |
| `dedup_hit_rate` | retry가 실제 중복 전달을 얼마나 만나는가 |
| `digest_conflict_count` | key 재사용/버그/공격 신호가 있는가 |
| `reconciliation_lag` | unknown에서 terminal까지의 꼬리 지연은 얼마인가 |
| `compensation_failure_rate` | 되돌리는 새 효과가 실패하고 있는가 |

이 지표들을 수집할 때도 꼬리표(`label`) 자리에 `run_id`, 사용자 번호, 행동 해시 원문을 넣지 않는다. 결과 분류·도구 등급·테넌트 티어처럼 가짓수가 유한한 값만 꼬리표로 쓰고, 개별 사건의 정밀 추적은 권한이 보호된 장부에서 조회한다. 대시보드 평균 그래프가 초록색이라고 해서 영수증이 누락된 채 방치된 단 한 건의 결제 사고가 사라지지는 않는다.

## 13.13 더 어려운 case: 외부 API가 idempotency를 제공하지 않을 때

현실의 오래된 사내 레거시 API나 일부 외부 서비스에는 상태 조회 API도 없고 중복 방지 열쇠 헤더도 아예 없는 경우가 적지 않다. 이런 상대와 통신할 때 에이전트 개발자가 가장 경계해야 할 유혹은 “우리 쪽 코드에서 대충 잘 감쌌으니 안전하다”는 가짜 환상을 만드는 일이다. 상대방이 중복 제거를 지원하지 않을 때 택할 수 있는 정직한 설계는 네 가지뿐이다. (a) 쓰기 직전에 사람의 최종 확인 문턱을 높인다, (b) 쓰기 직후 읽기 조회(`read-after-write`)로 실제 반영 여부를 간접 확인한다, (c) 자동 재시도를 딱 1회로 봉인하고 타임아웃이 나면 즉시 `unknown`으로 분류해 사람에게 넘긴다, (d) 레거시 API 바로 앞단에 중복 요청을 걸러 주고 상태를 기록하는 전용 관문 서버(`adapter`)를 세운다. “타임아웃 나면 한 번 더 쏴도 웬만하면 괜찮더라”는 경험담은 읽기 조회에는 통할지 몰라도 금전·배포·대외 발송에서는 절대 안전 정책이 될 수 없다.

믿을 수 있는 시스템은 모르는 것을 모른다고 또박또박 보고하는 시스템이다. 운영 대시보드의 `unknown` 대기열은 부끄러운 미완성 목록이 아니라, 상대방과의 실행 계약이 어디서 끊어져 있는지 정확히 비추어 주는 가장 귀한 탐지기다.

## 13.14 실제 프로토콜 두 개로 확인한 취소의 범위

‘취소(`cancel`)’라는 단어는 하나지만 통신 프로토콜마다 실제로 확인할 수 있는 끝점은 저마다 다르다. 아래 표의 두 실험은 실제 공개 SDK 코드를 그대로 통과해 내 컴퓨터 안에서 돌려 본 루프백 관측 결과다. 물론 이 실험만으로 세상의 모든 원격 서버가 똑같이 움직인다고 일반화할 수는 없지만, 왜 **“취소 신호를 보냈다”**와 **“상대방 상태를 다시 읽어 멈춤을 확인했다”**를 하나의 완료 표시로 뭉뚱그리면 안 되는지 아주 선명하게 보여 준다.

|경로|실제로 확인한 순서|여기서 멈춰야 하는 결론|
|---|---|---|
|MCP/rmcp 1.8.0|40 ms timeout → `notifications/cancelled` → server request token 취소 관측 → 의도적으로 늦춘 local effect 미적용|협조적인 handler가 effect 전에 signal을 보았다는 사실|
|A2A Python HTTP|`WORKING` 조회 → cancel hook 진입 → cancel 응답 `CANCELED` → 독립 `GetTask`도 `CANCELED`|살아 있는 in-memory task store에서 task 상태가 수렴했다는 사실|

Rust 기반 MCP SDK인 `rmcp`의 [timeout cancellation 전송 경로](https://github.com/modelcontextprotocol/rust-sdk/blob/25220361d5540715294c501c289d79de4bec2bfc/crates/rmcp/src/service.rs#L400-L409)와 [서버의 request-id token 취소 경로](https://github.com/modelcontextprotocol/rust-sdk/blob/25220361d5540715294c501c289d79de4bec2bfc/crates/rmcp/src/service.rs#L1196-L1209) 코드를 따라가 보면 클라이언트의 취소 알림이 서버 내부의 요청별 취소 토큰과 어떻게 연결되는지 한눈에 보인다. 하지만 도구 처리기 함수가 그 토큰을 주기적으로 확인하지 않거나 이미 외부 DB 반영이 끝난 뒤에 신호가 도착했다면, 이 알림 통로가 이미 벌어진 일을 되감는 롤백 트랜잭션이 되지는 못한다.

마찬가지로 A2A 파이썬 SDK의 [handler의 terminal-state 검사와 executor cancel 순서](https://github.com/a2aproject/a2a-python/blob/4b7b24293c55518e3f8b815b04fadf77ed488505/src/a2a/server/request_handlers/default_request_handler.py#L198-L258)와 [JSON-RPC HTTP POST transport](https://github.com/a2aproject/a2a-python/blob/4b7b24293c55518e3f8b815b04fadf77ed488505/src/a2a/client/transports/jsonrpc.py#L339-L373) 코드를 직접 열어 읽어 두어야 `CANCELED`라는 똑같은 상태 이름을 실제보다 과대해석하지 않게 된다.

### 실습: 관측값과 effect verdict를 두 열로 출력한다

이 책의 공개 저장소에 함께 실린 [기록 검증 bundle](/labs/volume-3/runtime-cancellation-observability/README.txt)은 당시의 네트워크 실험을 새로 돌리는 대신, 정제해 보관해 둔 이벤트 장부의 선후 순서와 상태 불변식만 엄격히 재검증한다. 따라서 출력되는 SHA-256 해시 일치는 **보관된 실험 기록이 변조되지 않았음**을 뜻할 뿐, 라이브 서버 실행이나 외부 롤백 보장을 새로 증명하는 것이 아니다.

```bash
python3 labs/volume-3/runtime-cancellation-observability/verify_recorded_wave78.py \
  --case rmcp-timeout-cancel --verify-recorded
python3 labs/volume-3/runtime-cancellation-observability/verify_recorded_wave78.py \
  --case a2a-http-task-cancel --verify-recorded
```

이 검증 구조를 실제 우리 서비스에 이식할 때는 판정 출력을 반드시 아래처럼 **제어 판정(`control verdict`)**과 **효과 판정(`effect verdict`)** 두 줄로 나누어 찍어야 한다. 윗줄 제어 판정에 취소 완료 초록불이 들어왔더라도 아랫줄 효과 판정이 비어 있다면 외부 효과를 `취소됨(Cancelled)`으로 확정해서는 안 된다.

```text
control verdict: cancel_requested / handler_cancel_observed / task_state=CANCELED
effect verdict: receipt_absent / receipt_present / receiver_unreachable
```

MCP 처리기의 로컬 변수 미적용, A2A 서버의 메모리 속 작업 상태, HTTP 응답 코드, 외부 상용 서비스의 실제 업무 반영은 모두 서로 다른 저장소 경계 위에 놓여 있다. 만약 아랫줄에 `receipt_present`(영수증 이미 발급됨)가 찍혔다면 취소 요청과 별개로 `취소 전 이미 반영됨(committed_before_cancel)`을 기록하고 필요하면 보상 절차를 밟는다. 반대로 `receiver_unreachable`(수신자 조회 불가)이 찍혔다면 유일하게 정직한 결론은 성급한 재시도도, 희망 섞인 취소 완료도 아닌 `unknown`이다.
