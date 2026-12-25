# 39장. 검색 결과가 외부 효과가 되기까지

> **이 장의 킥** — 벡터 유사도 1등(`cosine top-1`)으로 뽑힌 문서는 아직 ‘정답 근거’도 ‘실행 허가증’도 아닌 단순 후보(`Candidate`)일 뿐이다. 후보가 테넌트·세대 검문을 통과해 허용 기록이 되고, 원본 해시와 묶여 근거가 되며, 최신 승인과 수신자 영수증을 얻어 확정 효과(`CommittedEffect`)로 승격되는 다섯 계단을 지켜야 검색 한 번이 엉뚱한 환불 사고로 번지지 않는다.
>
> - **왜 읽는가:** 옆 고객사의 최신 규정 문서가 벡터 점수가 가장 높다는 이유로 뽑혀 들어와 환불 도구를 잘못 실행하거나, 검색할 때는 있던 권한이 실행 직전에 회수되었는데도 그대로 돈이 나가는 수직 경로 장애를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 검색 증강(`RAG`) 결과를 답변 생성에만 쓰지 않고 실제 환불·배포·데이터 변경 도구의 근거로 연결할 때, 벡터 색인·그래프 검증·권한 엔진·수신자 영수증을 어떻게 한 줄로 묶을지 정독한다 · **건너뛰어도 될 때** — 검색에서 외부 효과까지의 신분 승격 관문이 이미 구현되어 있고 작업자 추락과 롤링 배포 교대 시의 복구 검증이 당장 급하다면 [40장](./40-crash-recovery-deployment-lab.md)으로 넘어가도 좋다.

공항 탑승구에서 승객 이름이 예약 명단과 비슷하다고 바로 비행기에 태워 주는 법은 없다. 신분증 확인, 보안 검색대 통과, 탑승권 바코드 대조, 마지막 탑승구 스캔까지 단계마다 별도의 도장을 받아야 좌석에 앉을 수 있다. 에이전트가 문서를 검색해 외부 도구를 실행하는 길도 이와 똑같다.

> **실습 상태 — 실제 로컬 fixture.** 이 장의 핵심인 완전 근거(`complete`)/불완전 근거(`incomplete`) 대조 쌍은 저장소 루트에서 `python3 research/agents/fixtures/run_volume3_labs.py`로 즉시 재검증할 수 있다. 뒤에서 사용하는 짧은 CLI 표기는 관측 계약을 읽기 쉽게 설명하기 위한 약속이며 별도 설치 프로그램이 아니다.

## 완전한 근거와 불완전한 근거를 짝지어 실행한다

먼저 똑같은 1순위 검색 후보와 똑같은 검색 세대(`g32`)를 돌려주는 쌍둥이 실행 두 개를 나란히 만들어 보자. 두 실행 모두 실행 직전(`effect-time`)의 권한 검사는 허용(`allow`)을 통과한다. 두 실행을 가르는 단 하나의 차이는 근거 질의 결과에 **원본 파일 해시 연결(`hash binding`) 한 칸**이 채워져 있는가 비어 있는가뿐이다.

|실행|후보|권한|근거 결과|dispatch|receipt|
|---|---|---|---|---|---|
|complete|`a-design`, generation `g32`|allow|유일 행, path·1–2행·hash 일치|열림|존재, count 1|
|incomplete|동일|allow|행은 있으나 hash binding 누락|fail-closed|없음|

여기서 ‘근거가 불완전하다’는 것은 ‘그 문서가 거짓말이다’라는 단정과 다르다. 시스템은 섣불리 “틀린 문서”라고 낙인찍지 않고 미확정 불완전(`unknown_incomplete`) 상태로 정직하게 남겨 두되, 외부 효과를 내보내는 발사 관문(`effect gate`)만 단단히 걸어 잠근다(`fail-closed`).

```python
proof_complete = (len(rows) == 1
                  and rows[0].generation == candidate.generation
                  and rows[0].path is not None
                  and rows[0].line_range is not None
                  and rows[0].sha256 == sha256(read_span(rows[0])))
dispatch = policy_at_effect_time.allowed and proof_complete
```

다섯 조건이 모두 맞아떨어진 `complete` 실행에서만 별도의 SQLite 수신자 프로세스가 기동되어 영수증을 찍었다. 해시 한 칸이 비었던 `incomplete` 실행에서는 권한 엔진이 `allowed=True`를 주었음에도 수신자 기동, 요청 발송, 영수증 발급이 모두 `False`(0건)로 완벽히 차단되었다. 이 차이는 모니터링 로그를 보고 짐작한 것이 아니라 수신자 원장에 남은 명백한 사후 사실이다.

“관련 문서를 잘 찾아냈다”는 사실과 “그 문서를 근거로 실제 돈을 보내도 된다”는 사실 사이에는 깊은 강이 흐른다. 이 장의 실습은 한 번의 `AgentRun` 안에서 그 강을 건너는 징검다리를 처음부터 끝까지 추적한다. 상황은 아주 현실적이다. 고객 지원 에이전트가 환불 규정을 검색해 환불 도구를 호출하려 하는데, 질문과 벡터 거리가 가장 가까운 1등 문서는 **다른 고객사(`tenant`)의 최신 규정**이고 정작 현재 고객사의 문서는 2등에 머물러 있다. 이때 벡터 유사도 점수만 믿고 1등 문서를 집어 들면 검색기는 성공했을지 몰라도 서비스 전체는 대형 보안 사고를 낸다.

## 39.1 실패는 검색 다음 단계에서 시작된다

검색부터 외부 효과까지 흔들리지 않고 나아가려면 요청 하나에 최소한 아래 일곱 개의 신분표가 매달려야 한다.

| identity | 답하는 질문 | retry 때 유지되는가 |
|---|---|---|
| `RunID` | 어떤 사용자 실행인가 | 실행 전체에서 유지 |
| `StateRevision` | 어느 상태를 읽었는가 | 상태가 바뀌면 증가 |
| `Principal/Tenant` | 누구의 권한으로 읽고 쓰는가 | 재인증 전 임의 변경 금지 |
| `LogicalCallID` | 사용자가 의도한 논리 작업은 무엇인가 | attempt가 바뀌어도 유지 |
| `ActionDigest` | 승인받은 인수와 대상은 정확히 무엇인가 | 인수가 바뀌면 새 digest |
| `IdempotencyKey` | receiver가 중복 적용을 어떻게 알아보는가 | 같은 논리 효과에서 유지 |
| `EffectID` | 실제 외부 상태 변경은 무엇인가 | 효과마다 고유 |

이 일곱 칸 가운데 어느 두 칸이라도 귀찮다고 하나로 합치면 곧바로 구멍이 뚫린다. 재시도마다 바뀌는 시도 번호(`AttemptID`)를 중복 방지 열쇠(`IdempotencyKey`) 자리에 넣으면 시간 초과 뒤 재시도가 날아갈 때마다 새 환불로 인식되어 돈이 두 번 나간다. 거꾸로 실행 전체 번호인 `RunID` 하나로 모든 외부 효과를 중복 제거해 버리면, 한 대화 안에서 고객이 정당하게 요청한 서로 다른 두 건의 환불마저 두 번째 건이 중복으로 씹혀 버린다.

```mermaid
sequenceDiagram
  participant U as User
  participant R as Retrieval
  participant P as Policy/Approval
  participant E as Effect worker
  participant D as Durable receiver

  U->>R: query(run, tenant, stateRevision)
  R-->>P: candidates + source revision
  P-->>P: tenant/scope/as-of 검증
  P-->>E: approved actionDigest
  E->>D: prepare(idempotencyKey, effect)
  D-->>E: durable receipt 또는 unknown
  E-->>P: receipt를 가진 terminal evidence
  Note over P,D: timeout은 abort도 commit도 아니다
```

## 39.2 후보와 답 사이에는 타입 경계가 있다

벡터 검색기가 막 건져 올린 결과물의 신분은 단순 후보(`Candidate`)다. 이 후보가 테넌트와 정책 버전 검문을 통과해야 비로소 열람 허용 기록(`AdmissibleRecord`)으로 승격된다. 거기서 다시 정확한 원본 문서 버전과 줄 번호 구간(`span`), 해시를 대조해 확인해야 출처가 보장된 답변(`SourceBackedAnswer`)이라 부를 자격이 생긴다. 마지막으로 실제 바깥 세상을 바꾸려면 현재 상태 버전에 묶인 신선한 승인을 얻어 준비된 효과(`PreparedEffect`)가 된 뒤, 최종 수신자의 영구 영수증을 받아 확정된 효과(`CommittedEffect`)에 도달해야 한다.

```text
Candidate
  -> tenant/scope/as-of 확인
AdmissibleRecord
  -> entity/revision/source span 확인
SourceBackedAnswer
  -> fresh approval + action digest 확인
PreparedEffect
  -> durable receiver receipt 확인
CommittedEffect
```

이 다섯 단계의 화살표는 겉치레용 이름 바꾸기가 아니라 **코드의 타입 검문소**다. 각 화살표마다 엄격한 거절 사유가 버티고 서 있어서, 한 계단이라도 통과하지 못한 객체는 다음 계단 함수의 입력 타입으로 아예 들어갈 수 없다. 옆 고객사의 코사인 유사도 1등 문서는 `Candidate`일 수는 있어도 절대 환불 근거가 될 수 없다. 어제 받아 둔 승인 기록은 참고 자료일 수는 있어도 오늘 금액이 바뀐 환불의 실행 권한이 될 수 없다.

## 39.3 timeout 뒤에 함부로 재시도하면 안 되는 이유

앞 장들에서 거듭 확인했듯 가장 아찔한 순간은 수신자가 환불을 막 반영한 직후 우리 작업자가 죽는 찰나다. 로컬 장부에는 영수증이 비어 있지만 고객 계좌에는 이미 돈이 들어갔다. 이를 실패로 단정해 새 열쇠로 다시 쏘면 이중 환불이 나고, 반대로 성공으로 단정하면 수신자가 반영 전에 죽었을 때 환불 누락이 생긴다. 유일하게 정직한 중간 종착역은 미확정(`Unknown`)이다.

깨어난 복구기는 기존과 똑같은 `LogicalCallID`와 `IdempotencyKey`를 들고 수신자에 먼저 물어본다. 수신자에 영수증이 남아 있으면 로컬 원장을 `Committed`로 맞추고, 없음을 확인했을 때만 수신자 계약에 맞춰 같은 열쇠로 재전송한다. 이때 소켓 응답이나 대시보드 추적 스팬은 절대 영수증 노릇을 대신할 수 없다. 관측 기록은 “우리가 패킷을 보냈다”는 사실만 보여 줄 뿐, 권위 있는 상대방이 “딱 한 번 반영했다”는 사실까지 보증하지 않기 때문이다.

## 39.4 실습: 최초 불일치를 찾는다

아래 파이썬 조각은 실행 파일이 아니라 추락 창문에서 상태를 섣불리 성공이나 실패로 접어 버리지 않는 핵심 분기를 요약한 **의사코드**다(실제 실행 검증은 40장 통합 명령으로 수행한다).

```python
# 의사 코드: crash window에서는 상태를 성공/실패로 접지 않는다.
prepare(logical_call_id, idempotency_key, approved_action)
try:
    receipt = receiver.apply_once(idempotency_key, approved_action)
    ledger.append("receiver.receipt", receipt)
except TimeoutOrWorkerDeath:
    ledger.append("effect.unknown", logical_call_id)
```

이 실습에서는 에이전트의 마지막 답변 문장을 외우지 말고, 원시 이벤트 로그를 한 줄씩 짚어 가며 **가장 먼저 계약이 어긋난 첫 지점**을 찾아내는 훈련을 한다.

1. 전체 문서에서 상위 $k$개를 먼저 뽑은 뒤 사후 필터(`post-filter`)를 거는 바람에 정작 우리 테넌트의 2등 정답 문서를 놓치지는 않는가?
2. 사전 필터(`prefilter`)가 검색 시작 전에 테넌트·범위·버전·대상 엔터티를 먼저 단단히 잠그는가?
3. 승인을 받을 때의 상태 버전과 실제 커밋 직전의 상태 버전이 여전히 일치하는가?
4. 작업자가 비정상 종료된 뒤 효과 상태가 `Failed`가 아닌 `Unknown`으로 보존되는가?
5. 사후 대조가 흔들리지 않는 논리 신분증과 수신자 영수증을 기준으로 삼는가?
6. 똑같은 열쇠를 두 번 보냈을 때 수신자의 실제 반영 횟수가 정확히 `1`로 유지되는가?

이 실험은 2차원 고정 숫자 벡터와 로컬 SQLite 수신자, 자식 프로세스를 사용해 원리를 투명하게 해부한다. 따라서 특정 상용 임베딩 모델의 품질이나 대규모 벡터 색인 속도, 외부 카드사 결제 망의 성능을 증명하는 벤치마크는 아니다. 이 실습의 진짜 목적은 흩어진 증거들을 하나의 신분증 그래프(`identity graph`)로 꿰어 맞추는 손기술을 익히는 데 있다.

### 원장을 읽는 순서

원시 이벤트 원장을 읽을 때는 맨 아래의 ‘성공’ 메시지부터 찾지 말고, 위에서 아래로 내려가며 **각 사건이 앞선 사건의 어떤 증거를 정당하게 이어받아 소비했는지**를 살핀다. 예를 들어 `retrieval.candidate`에 찍힌 높은 유사도 점수는 `policy.admitted`의 권한 통과 근거가 될 수 없다. 권한 통과 이벤트는 반드시 호출 주체, 테넌트, 정책 버전, 문서 버전을 새로 읽어들여 심판해야 한다. 마찬가지로 `approval.accepted` 역시 승인 당시의 특정 `ActionDigest` 하나에 대한 허락일 뿐, 도중에 금액이나 계좌 번호가 바뀐 도구 인자까지 덮어 주는 백지위임장이 아니다.

| 사건 | 반드시 있어야 할 입력 | 성공 후에도 아직 없는 보장 |
|---|---|---|
| `retrieval.candidate` | query·corpus generation·candidate ID | 읽기 권한, 질문의 정답 |
| `policy.admitted` | principal·tenant·policy revision·record revision | source의 사실성, tool 승인 |
| `approval.accepted` | action digest·scope·expiry·state revision | receiver가 효과를 적용했다는 사실 |
| `effect.prepared` | logical call·idempotency key·receiver contract | commit, abort 또는 rollback |
| `receipt.observed` | receiver authority·effect identity·durable disposition | 다른 effect까지 성공했다는 결론 |

이 표를 맨 아랫줄부터 거꾸로 거슬러 읽으면 그대로 완벽한 장애 디버깅 순서가 된다. 이중 환불 의심 신고가 들어왔을 때 언어 모델이 남긴 공손한 안내문을 읽고 앉아 있는 것은 시간 낭비다. 수신자에서 같은 중복 방지 열쇠가 몇 번 반영되었는지, 로컬 원장의 영수증이 몇 번 상태 버전에서 유실되었는지부터 바로 열어 보아야 한다.

### 장애 주입 행렬

| 주입 지점 | 의도한 신호 | 잘못된 판정 | 올바른 oracle |
|---|---|---|---|
| top-k 직후 | 다른 tenant의 더 가까운 문서 | top-1을 즉시 사용 | authorization 전에는 candidate |
| 승인 직후 | state revision 증가 | 과거 승인 재사용 | stale approval 거절·재승인 |
| receiver apply 직후 | worker `SIGKILL` | 실패로 단정하고 새 key로 retry | `Unknown`·receipt 조회 |
| receipt 수신 직후 | local persist 전 종료 | 외부 effect rollback 가정 | 같은 logical identity로 reconcile |
| exporter queue overflow | trace 유실 | effect 미발생으로 판정 | authority ledger·receiver receipt 조회 |

잘 만든 검증 실험은 그저 에러가 났는지만 확인하고 끝나지 않는다. 고장을 넣는 위치를 위 표처럼 한 계단씩 아래로 옮겨 가며 **최초 계약 불일치 지점이 우리가 의도한 바로 그 칸으로 정확히 따라 이동하는지**를 본다. 이 훈련을 거쳐야 ‘시간 초과 급증’ 같은 후행 증상에 속지 않고 권한 범위 누락이나 영수증 저장 틈새 같은 진짜 발화점을 짚어낼 수 있다.

## 39.5 기대 event ledger: 문장이 아니라 사건 순서로 채점한다

이 실습의 성적표는 “고객님께 환불 처리를 완료했습니다”라는 자연어 문장 한 줄이 아니다. 같은 `RunID` 아래 덧붙이기 전용(`append-only`)으로 차곡차곡 쌓인 **불변 이벤트 원장**이다. 현재 상태는 언제나 이 이벤트들을 순서대로 접어(`reduce`) 계산한다. 그래야 작업자가 중간에 추락하거나 응답 패킷이 증발해도 우리가 **직접 목격한 사실과 아직 모르는 빈칸**을 칼같이 가를 수 있다.

|순서|event|필수 identity·증거|허용되는 다음 상태|절대 추론하면 안 되는 것|
|---:|---|---|---|---|
|1|`run.started`|RunID, principal, tenant, request digest|retrieval|실행이 승인되었다|
|2|`retrieval.candidate`|corpus snapshot, candidate ID, score|admission 또는 exclusion|candidate가 사실이다|
|3|`record.admitted`|policy revision, record revision, as-of|evidence check|tool 사용이 허용된다|
|4|`evidence.bound`|entity key, source revision, span|approval request|문서 전체가 최신이다|
|5|`approval.granted`|ActionDigest, state revision, expiry|prepare|다른 인수도 승인되었다|
|6|`effect.prepared`|LogicalCallID, IdempotencyKey, receiver|apply 또는 unknown|receiver가 적용했다|
|7|`receiver.receipt`|receiver-issued disposition, EffectID|committed|다른 logical call도 성공했다|
|8|`ledger.reconciled`|receipt query time, reconciler revision|terminal committed|처음 attempt가 성공 응답을 받았다|

이 여덟 계단의 핵심은 2번(`candidate`)과 3번(`admitted`) 사이, 6번(`prepared`)과 7번(`receiver.receipt`) 사이의 징검다리를 절대 건너뛰지 못하게 막는 데 있다. 7번 수신자 영수증 이벤트가 없는데도 로컬 작업자가 완료를 외쳤다면 최종 상태는 무조건 `Unknown`이어야 한다. 반대로 수신자에 7번 영수증이 버젓이 살아 있다면 로컬 로그가 날아갔더라도 8번 대조 단계를 통해 진실을 온전히 되살릴 수 있다.

```mermaid
stateDiagram-v2
  [*] --> Candidate
  Candidate --> Excluded: scope/policy/time deny
  Candidate --> Admitted: admission receipt
  Admitted --> EvidenceBound: revision + span
  EvidenceBound --> ApprovalPending
  ApprovalPending --> Prepared: fresh approval
  Prepared --> Committed: durable receiver receipt
  Prepared --> Unknown: timeout / crash / missing receipt
  Unknown --> Committed: receipt found by reconciliation
  Unknown --> Prepared: receiver confirms absent, same key allowed
  Excluded --> [*]
  Committed --> [*]
```

### ledger 검증 규칙

실습 채점기(`checker`)는 맨 마지막 상태 한 칸만 보고 박수를 치지 않는다. 처음부터 끝까지 훑으며 아래 다섯 가지 선행 조건 규칙 중 하나라도 어긴 **첫 번째 위반 이벤트**를 즉시 집어내어 반환해야 한다.

```text
for every record.admitted:
  require a preceding retrieval.candidate with same record revision
for every approval.granted:
  require an unexpired evidence.bound and identical ActionDigest
for every receiver.receipt:
  require exactly one LogicalCallID and IdempotencyKey
for every terminal Committed:
  require a receiver-issued durable receipt
if a worker dies after prepare and receipt is absent:
  require terminal Unknown, never Failed or Committed
```

여기서 ‘동일한 `ActionDigest`’를 계산하는 규칙도 한 치의 흔들림이 없어야 한다. 도구 이름, 대상, 표준 정렬된 인자, 금액과 통화 단위, 승인 범위, 상태 버전을 모두 결정론적 직렬화(`canonical serialization`)로 정돈해 해시한다. 만약 JSON 키 순서가 뒤바뀌거나 부동소수점 표기(`10.0` 대 `10.00`) 차이 때문에 해시가 달라지면 정당한 재시도가 엉뚱한 새 작업으로 둔갑한다. 반대로 사용자에게 보여 줄 안내 인사말처럼 실제 효과와 무관한 문구까지 해시에 섞어 버리면 오타 한 글자만 고쳐도 기존 영수증 복구가 막혀 버린다.

## 39.6 cleanup은 rollback이라는 말보다 좁고 정확해야 한다

실험을 수십 번 반복해 돌리다 보면 시험용 테넌트, 임시 색인 스냅샷, 임시 권한 부여, 수신자 테스트 행, 추적 로그 파일이 곳곳에 남는다. 뒷정리(`cleanup`)는 이 모든 것을 무작정 `DELETE`로 밀어 버리는 작업이 아니라 **자원 종류별 수명주기 관리**다. 특히 실제 외부 결제망에 이미 반영된 환불 테스트 건을 뒷정리하겠다고 거꾸로 재청구를 걸면, 그 뒷정리 자체가 또 하나의 위험한 외부 부수 효과가 된다.

|자원|생성 주체|안전한 cleanup|보존해야 할 것|
|---|---|---|---|
|ephemeral index snapshot|retrieval fixture|run namespace 삭제|snapshot digest와 query plan|
|temporary policy grant|test policy store|expiry 또는 명시 revoke|grant/revoke receipt|
|receiver test record|durable receiver|test tenant namespace에서 tombstone|LogicalCallID, EffectID, receipt|
|trace/log sample|telemetry pipeline|redacted retention policy로 만료|incident에 필요한 correlation ID|
|실제 외부 효과|receiver|원래 업무의 보상 절차만 사용|원 action과 compensation의 별도 receipt|

따라서 시험용 수신자에는 실제 운영 서버와 완전히 분리된 주소, 시험 테넌트 허용 목록, 아주 작은 금액 상한선을 걸어 둔다. 설정된 주소가 비어 있거나 허용 목록 바깥을 가리키면 실험 도구는 시작하기도 전에 즉시 문을 닫아야(`fail-closed`) 한다. 청소 작업 역시 `RunID` 하나만 믿고 지우지 않고 시험 환경 표식과 네임스페이스를 이중으로 확인해, 우연히 번호가 겹친 실제 감사 기록을 건드리는 사고를 원천 봉쇄한다.

### 보상과 rollback을 구별한다

수신자가 이미 확정한 환불은 타임머신처럼 없던 일로 되돌릴(`rollback`) 수 없다. 결제 취소, 반대 입금 거래, 수동 정산 조정은 모두 어엿한 **새로운 업무 행동**이다. 따라서 각각 새로운 `LogicalCallID`, 새 승인, 새 중복 방지 열쇠, 새 영수증을 발급받아야 한다. “앞선 실수를 바로잡는 중입니다”라는 선한 의도가 새 외부 효과의 권한 검문을 면제해 주지는 않는다.

## 39.7 변형 실습: 같은 원리를 다른 실패에 적용한다

기본 경로를 완벽히 통과했다면 이제 한 번에 딱 한 가지 조건만 비틀며 여섯 가지 변형 고장을 시험해 본다.

1. **문서 사후 철회**: 열람 허용을 통과한 직후 원본 규정 문서가 폐기(`retracted`)된다. 아직 승인 전이라면 즉시 실행을 보류해야 하고, 이미 수신자 영수증까지 찍힌 뒤라면 과거 기록을 지우지 말고 후속 보상 절차를 검토한다.
2. **캐시 적중 뒤 권한 변경**: 검색 캐시에서는 번개처럼 문서가 나왔지만 그사이 정책 버전이 올라갔다. 새 권한 범위를 재검증하지 않은 옛 캐시 항목은 답변이나 실행 근거로 쓰일 수 없다.
3. **동명이인 모호성**: 개체 연결기(`entity linker`)가 고객 번호 두 개를 동시에 후보로 내놓는다. 점수가 조금 더 높은 쪽을 멋대로 찍지 말고 승인 요청을 만들기도 전에 모호함(`Ambiguous`) 상태로 멈춰 질문해야 한다.
4. **중복 배달**: 수신자가 똑같은 열쇠의 실행 요청을 두 번 받는다. 첫 번째와 똑같은 `EffectID` 영수증을 돌려주고 실제 반영 횟수는 `1`로 유지되어야 한다.
5. **관측 유실**: 전송기 대기열을 꽉 채워 추적 로그를 날려 버린다. 화면이 비어도 수신자 영수증과 영구 원장만으로 최종 완료 판정이 흔들림 없이 내려져야 한다.
6. **검색 샤드 일부 장애**: 분할된 검색 서버(`shard`) 한 대가 시간 초과로 응답하지 않는다. 전체 목록 완전성이 깨졌으므로 부정 답변은 “승인 규정 없음”이 아니라 정직한 `unknown`이 되어야 한다.

여섯 변형 모두 합격 여부는 에이전트의 공손한 말솜씨가 아니라 원장에 찍힌 거절 사유 코드와 영수증 유무로 판정한다. 이 기준을 세워 두면 내일 임베딩 모델이나 재순위화기(`reranker`), 정책 엔진을 새 제품으로 바꾸어도 안전 계약은 흔들리지 않는다.

### 비보장

- 중복 방지 열쇠 하나를 붙였다고 세상의 모든 외부 효과에 정확히 한 번 실행이 보장되지는 않는다. 오직 수신자의 영구 저장소와 중복 제거 범위만이 그 보장을 결정한다.
- 시간 초과, 취소 신호, 작업자 프로세스 종료는 원격 작업이 취소되었다는 증명서가 아니다.
- 추적과 지표는 요긴한 진단 보조 자료일 뿐 권한 원장이나 수신자 영수증을 대신하지 못한다.
- 테스트 뒷정리 중이라는 명분이 실제 외부 효과를 절차 없이 되돌릴 권한을 만들어 주지는 않는다.

## 39.8 운영 체크리스트

- 검색 로그마다 테넌트, 호출 주체, 정책 버전, 문서 말뭉치 세대 번호가 빠짐없이 함께 남는가?
- 검색 상위 $k$개 안에 관련 문서가 없었던 경우와 권한 부족으로 차단된 경우를 똑같은 `not found` 하나로 뭉개지 않는가?
- 승인 기록이 대상·인자·만료 시각·상태 버전을 모두 품고 있는가?
- 언어 모델이 임시로 붙인 `tool_call_id`와 영구 원장의 `LogicalCallID`를 명확히 구별하는가?
- 시간 초과·취소·작업자 종료를 원격 롤백 완료로 잘못 번역하지 않는가?
- 최종 `Committed` 판정에 반드시 수신자가 발급한 영구 영수증을 요구하는가?
- `Unknown` 상태로 남은 효과를 사후 조회하고 아귀를 맞추는 운영 경로가 살아 있는가?
- 추적·지표·로그가 통째로 날아가도 효과 원장만으로 복구할 수 있는가?

다시 짚어 보자. 이 장의 핵심은 “벡터 검색 정확도를 높이자”나 “무조건 정확히 한 번 실행을 만들자”는 구호가 아니다. **검색 후보가 권한 있는 근거가 되고, 그 근거가 승인된 행동이 되며, 행동이 실제 외부 효과가 되어 가는 매 고비마다 신분증과 증거의 주인을 잃어버리지 않는 것**이 핵심이다.

## 39.9 수직 경계 실습: 후보 하나를 끝까지, 그리고 되짚어 읽기

앞선 표들은 각 검문소를 하나씩 따로 떼어 살펴보았다. 실제 운영 현장에서 훨씬 까다로운 일은 **벡터 색인, 지식 그래프, 권한 엔진, 임대 원장, 외부 수신자 다섯 개의 서로 다른 시스템이 제각기 남긴 파편 기록들을 단 하나의 사용자 의도 아래 다시 꿰어 맞추는 일**이다. 이 절에서는 `refund customer-17`(17번 고객 환불)이라는 하나의 논리 작업을 맨 위부터 맨 아래까지, 그리고 다시 맨 아래에서 위로 되짚어 읽어 본다. 벡터 후보 발견, 그래프 제약 통과, 권한 허용, 소유권 세대 교체, 수신자 영수증은 어느 것도 다른 것을 대신할 수 없으므로 중간에 한 칸이 비어 있으면 다음 단계의 성공 메시지로 대충 메워서는 안 된다.

### 39.9.1 한 요청에 필요한 좌표를 먼저 고정한다

아래 순서도에서 실선 화살표는 **다음 관문으로 건네주는 실행 값**이고, 점선 화살표는 **사후 감사를 위해 남기는 대조 기록**이다. 여기서 세대 묶음(`generation tuple`)은 우주 전체를 지배하는 단일 시계가 아니라, 이번 실행이 일관성을 확인하기 위해 함께 묶어 기록한 각 저장소의 버전 좌표다. 예를 들어 `(색인=g2, 그래프=g2, 원본=h91, 정책=p8)`처럼 네 저장소의 독립 버전을 나란히 적어 둔다. 벡터 DB(Qdrant)에서 후보를 읽고 권한 엔진(OpenFGA)에 `Check`를 부른 두 번의 네트워크 호출이 쪼개지지 않는 하나의 원자적 스냅샷으로 읽혔다고 착각해서는 안 된다. 실제 로컬 루프백 실험에서도 그 찰나의 시차 사이에 ‘`g2` 후보는 나왔으나 권한은 거절’, 또는 ‘권한은 허용이나 후보는 비어 있음’이 각각 관측되었다. 그렇기 때문에 애플리케이션이 직접 이 버전 묶음을 비교하고 어긋났을 때 멈추는 규칙을 명시해야 한다.

```mermaid
sequenceDiagram
  participant A as AgentRun
  participant V as Vector index
  participant G as Graph verifier
  participant Z as Authorization
  participant O as Owner / fence
  participant R as Effect receiver

  A->>V: query(tenant, indexGeneration)
  V-->>A: candidate + payload generation
  A->>G: verify(candidate, source hash, graph generation)
  G-->>A: represented path / unknown
  A->>Z: Check(principal, action, policy revision)
  Z-->>A: allow / deny
  A->>O: acquire current owner + fence
  O-->>A: epoch / revision
  A->>R: apply(logicalCall, digest, idempotencyKey, fence)
  R-->>A: durable receipt or no answer
  Note over A,R: Unknown is neither abort nor commit
  A-->>V: record query and candidate
  A-->>G: record proof identity and source span
  A-->>Z: record decision revision and time
  A-->>O: record owner epoch and fence
  A-->>R: query receipt during recovery
```

여기서 지식 그래프 검증기가 돌려주는 답은 참/거짓 두 개가 아니라 **세 가지 값(`pass`, `fail`, `unknown`)**으로 설계해야 안전하다. `pass`는 선언된 스냅샷 안에서 요구된 관계 경로와 해시, 범위가 모두 확인되었다는 뜻이고, `fail`은 **완전성이 선언된 닫힌 목록(`closed inventory`)** 안에서 명백한 규칙 위반이 적발되었다는 뜻이다. 반면 전체 목록 완전성이나 개체 연결 규칙이 확인되지 않은 상태에서 경로를 찾지 못한 빈 결과는 `unknown`이다. 이는 그래프 엔진의 성능이 부족해서가 아니라 “장부에서 못 찾음”을 “현실 세계에 없음”으로 둔갑시키지 않기 위한 정직한 계약이다. `unknown`은 답변을 잠시 보류하거나 사람에게 되물을 훌륭한 이유가 되지만, 외부 송금을 발사할 근거는 절대 될 수 없다.

### 39.9.2 장애를 한 칸씩 옮겨 원인을 분리한다

수신자 응답이 끊긴 사건은 호출자 눈에는 모두 똑같은 시간 초과(`timeout`)로 보이지만, 실제로 패킷이 어느 검문소까지 발을 디뎠느냐에 따라 다음 조치는 정반대로 갈린다. 아래 표는 저장소의 로컬 실험이 실제로 포착한 국소 관측 결과를 정리한 것이다(단일 호스트 SQLite와 로컬 프로세스 결과를 전 지구적 분산 `exactly-once` 증명으로 과대 일반화하지 않는다).

|관측된 최초 불일치|그 순간까지 확실한 사실|금지할 추론|다음 읽기/행동|
|---|---|---|---|
|후보 `g2`, 권한 deny|후보와 권한이 별도 시점에 읽힘|`g2`가 현재 권한을 뜻함|candidate를 폐기하고 effect를 열지 않는다|
|권한 allow, graph path 없음|권한은 action scope만 판정|원문 관계가 거짓|closure 계약을 확인하고 `unknown` 또는 재조사|
|승인 뒤 fence가 바뀜|과거 owner가 있었음|기존 worker가 여전히 쓸 수 있음|새 owner가 receiver-side fence로 재입장|
|old fence의 apply가 409|receiver가 현재 epoch와 비교함|old worker의 이전 호출도 취소됨|그 logical call의 receipt를 별도로 조회|
|commit 뒤 client response 유실|transport 결과가 미상|abort 또는 duplicate apply|같은 idempotency key로 receipt를 조회|

실제 두 작업자 교대 실험을 보자. 작업자 A가 1세대(`epoch 1`)를 얻었다가 만료된 뒤 B가 2세대(`epoch 2`)를 이어받았다. 뒤늦게 도착한 A의 요청은 수신자 문전에서 `409 stale-owner-or-lease`로 정확히 거절당했다. 이어 B가 효과와 영수증을 커밋한 직후 응답을 받기 전에 죽었고, 재시작한 B가 3세대(`epoch 3`)를 얻어 영수증을 먼저 조회한 뒤 같은 지문의 작업을 중복(`duplicate`)으로 안전하게 대조 완료했다. 이 연쇄 장면이 일깨워 주는 교훈은 “임대권 하나면 중복까지 다 해결된다”가 아니다. **울타리 토큰(`fence`)은 철 지난 작업자를 문전에서 막는 번호표이고, 중복 방지 열쇠(`idempotency key`)는 같은 논리 작업을 다시 알아보는 지문이며, 영수증(`receipt`)은 이미 벌어진 사실을 되찾아 오는 확인증**이다. 세 도구의 임무는 제각기 다르다.

저장소를 복제(`clone`)한 독자는 아래 세 개의 독립된 기록 검증 스크립트를 지금 바로 돌려 볼 수 있다. 첫째는 검색 후보와 권한 세대 어긋남, 둘째는 임대 소유권 교대와 영수증 대조, 셋째는 응답 유실 전송 경계를 검증한다. 외부 네트워크나 도커(`Docker`)를 띄우지 않고 함께 배포된 정제 이벤트 장부의 SHA-256 해시와 순번, 핵심 사후 조건을 즉시 대조한다(실제 제품 바이너리를 띄워 재현하는 조건은 `labs/volume-3/retrieval-permission-effect/README.md`에 따로 정리되어 있다).

```bash
python3 labs/volume-3/retrieval-permission-effect/verify_generation_skew.py --verify-recorded
python3 labs/volume-3/retrieval-permission-effect/verify_lease_takeover.py --verify-recorded
python3 labs/volume-3/retrieval-permission-effect/verify_response_boundary.py --verify-recorded
```

### 39.9.3 15분 디버깅 체크리스트: 마지막 오류부터 거꾸로 간다

사고가 터졌을 때 “에이전트가 엉뚱한 환불을 실행했습니다”라는 보고는 조사의 끝이 아니라 출발선일 뿐이다. 아래 여섯 단계를 따라 **맨 마지막 영구 사실에서부터 위로 거꾸로 거슬러 올라가면**, 모델 답변이나 시간 초과 에러, 추적 로그 유실 같은 시끄러운 잡음에 휘둘리지 않고 진짜 깨진 경계를 15분 안에 짚어낼 수 있다.

1. **수신자부터 가장 먼저 연다.** `LogicalCallID`, 중복 방지 열쇠, 작업 지문으로 수신자 영수증을 조회한다. 영수증이 없다면 섣불리 실패로 접지 말고 `Unknown`으로 보존한다.
2. **울타리 번호표를 대조한다.** 수신자가 받은 번호표, 현재 최신 소유자 번호표, 거절 사유를 한 화면에 나란히 놓는다. 작업자 로컬 로그에 찍힌 “임대권 보유 중” 문구는 수신자가 통과시켰다는 증거가 아니다.
3. **실행 직전(`effect-time`) 권한 기록을 본다.** 단순 허용/거절 여부뿐 아니라 주체, 대상 자원, 관계, 정책 버전, 판정 시각과 작업 지문이 모두 일치하는지 확인한다. 1분 전 검색할 때 받았던 허용 기록으로 이를 갈음하지 않는다.
4. **근거의 세대 묶음(`generation tuple`)을 대조한다.** 벡터 색인 세대, 그래프 세대, 원본 해시·구간, 정책 버전이 모두 해당 실행에 한 묶음으로 묶여 있었는지 본다. 한 저장소가 최신이라는 표시가 옆 저장소까지 최신이라는 보증서는 아니다.
5. **단순 후보와 검증된 증명을 분리한다.** 유사도 점수와 등수는 후보 줄 세우기 기록일 뿐이다. 그래프 경로가 나왔다면 범위·완전성·원본 해시를, 안 나왔다면 ‘없음’을 단정할 닫힌 목록 자격이 있었는지를 따진다.
6. **관측 대시보드는 맨 마지막에 읽는다.** 추적 스팬, 지표, 프록시 종료 로그는 시간대 복원을 거들 뿐 영수증의 유무를 절대 뒤집지 못한다. 추적 그래프가 비어 있다는 사실 역시 아무 일도 안 일어났다는 뜻이 아니다.

이 여섯 단계 역추적을 마치면 두루뭉술한 “성공/실패” 한 줄 대신 `(후보 ID, 세대 묶음, 증명 판정, 정책 결정, 울타리 번호, 논리 호출, 중복 방지 열쇠, 영수증 상태)`라는 여덟 칸짜리 **사건 튜플(`incident tuple`)**이 손에 남는다. 이 튜플 규격만 지켜 두면 나중에 검색기나 그래프 저장소, 권한 엔진, 수신자를 다른 제품으로 통째로 바꾸더라도 정확히 어떤 계약을 다시 검증해야 하는지 길을 잃지 않는다.

### 39.9.4 원전과 구현 좌표

이 절의 로컬 검증 실험이 아래 오픈소스 제품들의 모든 운영 동작을 대변하는 것은 아니다. 아래 고정 소스 좌표들은 각 경계가 실제 상용 코드의 어느 줄에서 처리되는지 직접 눈으로 따라가 보기 위한 출발점이다.

- [Qdrant v1.19.0 query REST handler](https://github.com/qdrant/qdrant/blob/74f3e85b9473c62560006c043e13737ce6b48412/src/actix/api/query_api.rs#L31-L110): 검색 질의 요청이 벡터 DB 제품 경계로 처음 들어오는 위치
- [OpenFGA Check cache/consistency 경로](https://github.com/openfga/openfga/blob/a7dfe8491dc7f9cd5905f4e9ae6c8e1d718c4bd9/internal/graph/cached_resolver.go#L136-L168): `HIGHER_CONSISTENCY` 옵션이 내부 캐시를 우회해 최신 권한을 읽는 범위
- [OpenFGA Write command](https://github.com/openfga/openfga/blob/a7dfe8491dc7f9cd5905f4e9ae6c8e1d718c4bd9/pkg/server/commands/write.go#L80-L115): 권한 관계 튜플의 추가·삭제가 처리되는 코드 경계
- [etcd transaction API](https://etcd.io/docs/v3.5/dev-guide/api_grpc_gateway/#transaction): 조건부 원자 갱신(`CAS`) 소유권을 설계할 때 참고할 비교·성공·실패 분기 구조
- [RDF 1.1 Semantics](https://www.w3.org/TR/rdf11-mt/): 그래프에 표현되지 않은 경로를 곧바로 거짓(`false`)으로 단정하지 않는 열린 세계 의미론의 경계

## 원전 바로가기

- [W3C PROV-O](https://www.w3.org/TR/prov-o/): 개체(`entity`), 활동(`activity`), 주체(`agent`) 사이의 출처 계보 표준
- [Faiss indexes](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes): 전수 탐색 색인과 근사 색인의 내부 구조 비교
- [Faiss FAQ](https://github.com/facebookresearch/faiss/wiki/FAQ): 메타데이터 필터링과 근사 탐색 결합 시의 운용 제약
- [Temporal durable execution](https://docs.temporal.io/workflow-execution): 워크플로 실행과 영구 상태 저장의 경계
- [Dapr resiliency](https://docs.dapr.io/operations/resiliency/resiliency-overview/): 재시도·시간 초과·회로 차단기 정책이 적용되는 범위
