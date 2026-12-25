# 31장. 실패를 기다리지 말고 설계한다: fault injection과 recovery

> **이 장의 킥** — 탄탄한 복구 설계의 첫 질문은 “무엇이 에러를 냈는가”가 아니라 “우리가 지금 어떤 사실을 아직 모르는가”다. 고장을 무작위 파괴가 아니라 주입 위치·전달 결과·영구 상태·복구 주체의 곱집합 행렬로 설계하면, 맹목적 재시도 대신 영수증 조회와 안전한 보류(`Unknown`)를 고를 수 있다.
>
> - **왜 읽는가:** `HTTP 500이면 무조건 3회 재시도` 같은 단순 규칙이 부르는 이중 결제 사고와, 테스트에서는 통과했는데 실제 프로세스 강제 종료(`SIGKILL`)나 응답 유실 앞에서는 무너지는 허술한 예외 처리를 바로잡아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 배포 전 고장 주입 시험표(`fault matrix`)와 정기 복구 훈련(`recovery drill`)의 합격 기준을 세우거나, 눈감고 재시도하기보다 먼저 조회하기가 유리한 손익분기점이 궁금할 때 정독한다 · **건너뛰어도 될 때** — 복구 상태 전이와 고장 주입 틀이 이미 잡혀 있고 대시보드 지표·추적 로그와 실제 영수증 사이의 착시를 푸는 일이 급하다면 [32장](./32-trace-metric-log-receipt.md)으로 넘어가도 좋다.

## 네 run으로 만든 최소 fault matrix

고장 복구를 검증할 때 순조롭게 끝난 정상 실행 하나를 두고 “만약 여기서 끊겼다면 이렇게 됐을 것이다”라고 머릿속으로 여러 이야기를 지어내서는 안 된다. 아래 표의 네 가지 장애는 각각 고유한 실행 번호(`run_id`), 추적 번호(`trace_id`), 이벤트 순번 구간을 가진 독립된 실제 고장 주입 실행 결과다.

|fault|최초 관측|권위 있는 사후조건|최종 처리|
|---|---|---|---|
|allow 뒤 effect 직전 revoke|초기 allow|재확인 deny, receiver 미기동|dispatch 차단|
|commit 전 crash|connection lost|prepared, receipt 없음, count 0|동일 key retry 후 count 1|
|commit 후 응답 전 crash|connection lost|receipt 존재, count 1|lookup 후 duplicate 흡수|
|telemetry loss/redaction|응답·receipt 수신|export 2건 중 1건|효과는 존재, 관측은 불완전|

```mermaid
sequenceDiagram
  participant A as AgentRun
  participant P as Policy
  participant R as Receiver ledger
  A->>P: initial check → allow
  A->>P: effect-time check
  alt revoked
    P-->>A: deny, no dispatch
  else allowed
    A->>R: apply(same idempotency key)
    R->>R: effect + receipt commit
    R--xA: response may be lost
    A->>R: restart lookup(key)
  end
```

여기서도 취소(`cancellation`)와 롤백(`rollback`)의 차이가 선명히 드러난다. 첫 번째 실험(발사 직전 권한 회수)에서는 요청이 출발하기 전에 취소 요청과 확인이 모두 기록되어 잔여 작업(`residue`)이 0으로 깔끔히 막혔지만, 이미 수신자 서버에 발이 닿아 버린 호출에는 똑같은 결론을 적용할 수 없다.

에이전트 시스템의 복구 능력은 코드에 `try / except` 예외 처리 블록을 얼마나 길게 둘러쳤는가로 결정되지 않는다. 고장은 언어 모델 호출, 메시지 대기열, 사람 승인, 작업자 프로세스, 외부 수신자, 관측 수집기, 디스크 저장소 중 어디서든 예고 없이 터진다. 그중에서도 가장 까다로운 적은 에러 메시지가 아니라 **보이지 않는 결과**다. 작업자가 상대방 응답을 받지 못하고 죽었다고 해서 상대방이 요청을 반영하지 않았다는 결론은 절대 나오지 않는다. 그래서 탄탄한 복구 설계의 첫 질문은 “무엇이 실패했는가?”가 아니라 **“우리가 지금 어떤 사실을 아직 모르고 있는가?”**여야 한다.

이 장은 고장을 갑작스러운 예외 사건이 아니라 미리 정의된 **상태 전이**로 다루는 법을 설명한다. 우리의 목표는 모든 요청을 억지로 100% 성공시키는 것이 아니다. 중복 결제·중복 발송을 막고, 권한이 회수된 재시도를 차단하고, 관측 로그가 비었다고 아무 일도 없었다고 착각하는 실수를 막고, 철 지난 옛 작업자의 덮어쓰기를 거절하며, 아직 확인되지 않은 결과를 정직하게 미확정(`Unknown`)으로 남기는 것이다.

```mermaid
flowchart TD
  I[logical call] --> P[prepare: policy + action digest]
  P --> A[attempt n]
  A -->|response and receipt| C[committed]
  A -->|known reject| R[rejected]
  A -->|timeout / SIGKILL / lost response| U[unknown]
  U --> Q[query authoritative receiver]
  Q -->|receipt| C
  Q -->|no receipt + replay allowed| N[new attempt, newer fence]
  Q -->|inconclusive| U
  N --> A
```

## 31.1 failure taxonomy: 같은 `error`라는 단어를 없애라

운영 지침서나 대시보드에서 아래 여덟 가지 사건을 대충 `error_rate`(오류율)라는 한 바구니에 쓸어 담으면 복구 자동화는 엉뚱한 방향으로 폭주한다. 병원 응급실에서 골절과 감기와 식중독을 모두 ‘아픔’이라는 한 단어로 적고 똑같은 약을 처방하는 꼴과 같다.

|분류|예|즉시 retry 가능한가|권위 있는 다음 증거|
|---|---|---:|---|
|입력/계획 오류|schema가 맞지 않는 tool argument|아니오|validator 결과와 새 plan|
|정책 거절|approval 만료, tenant mismatch|아니오|새 policy decision|
|일시적 transport 오류|connection reset before send 확정|경우에 따라|transport contract|
|provider 결과 미상|timeout after send|아니오|provider/receiver receipt query|
|worker death|SIGKILL after prepare|아니오|durable ledger + receiver|
|stale ownership|old fencing token write|아니오|current fence comparison|
|관측 전달 실패|trace exporter queue overflow|아니오|execution/effect ledger|
|oracle 실패|test harness parse failure|아니오|독립된 oracle repair|

표의 세 번째 열을 보자. ‘즉시 재시도 가능 여부(`retryable`)’는 파이썬이나 자바의 예외 클래스 이름이 정해 주는 것이 아니라 **상대방 수신자와의 계약**이 결정하는 결과다. “HTTP 500 오류가 뜨면 무조건 3회 재시도한다” 같은 단순 규칙은 상대 서버가 이미 처리를 마친 직후 응답 단계에서만 500을 뱉는 틈새(`apply-before-response`)를 전혀 고려하지 못한다. 오직 중복 방지 열쇠(`idempotency key`)와 영구 영수증 조회가 뒷받침될 때만 같은 논리 작업을 안전하게 다시 내밀 길이 열린다. 외부 서비스가 그런 조회 수단을 제공하지 않는다면 자동 재시도는 단순 기술 옵션이 아니라 금전·업무 위험을 감수하는 경영 판단이며, 보상 취소·사람 승인·수동 대조 절차를 반드시 동반해야 한다.

## 31.2 실제 kill과 논리 시간 실험을 어떻게 읽을 것인가

30장에서 본 다중 프로세스 실험은 작업자 A가 임대권을 따낸 직후 실제 운영체제 `SIGKILL`을 맞고 사라지는 상황을 직접 연출한다. 이어서 영구 SQLite 원장의 논리 시계 눈금을 앞으로 밀어 만료시킨 뒤 작업자 B가 새 울타리 토큰을 받는다. 늦게 도착한 A의 쓰기는 수신자의 세대 번호 비교에서 거절되고, 뒤이은 재시도는 영수증을 조회해 앞선 미확정 시도의 최종 상태를 깔끔히 정리한다.

이런 실험 보고서를 읽을 때는 **무엇이 실제 물리 현상이고 무엇이 통제된 모의 장치인지**를 엄격히 가려 읽어야 한다.

|관찰|종류|말할 수 있는 결론|말할 수 없는 결론|
|---|---|---|---|
|child process의 SIGKILL|실제 process event|메모리만의 state를 신뢰할 수 없음|node outage의 시간 분포|
|SQLite durable row|실제 local storage event|fixture의 restart가 ledger를 다시 읽음|replicated DB durability|
|`0→6→12` tick|controlled logical time|expiry ordering이 재현됨|6ms failover, p99|
|stale token reject|실제 fixture receiver branch|receiver 비교가 필요한 이유|모든 provider API가 fencing 지원|
|retry receipt lookup|실제 fixture branch|unknown을 receiver evidence로 좁힘|network partition에서 항상 종결|

논리 시계(`logical clock`)를 쓰는 이유는 고장의 강도를 낮추려는 꼼수가 아니라 **원인을 순수하게 분리하기 위한 실험 설계**다. 실제 벽시계(`wall clock`)와 `sleep()`에 기대어 테스트를 짜면 운영체제 스케줄러 지연, CI 서버의 CPU 경합, 타이머 오차가 한데 뒤섞여 가끔씩만 실패하는 변덕스러운 테스트(`flaky test`)가 된다. 논리 시계 실험은 “임대 만료가 먼저인가, 옛 작업자의 지연 쓰기가 먼저인가”라는 순서 논리만 정밀하게 검증하고, 실제 물리적인 응답 속도(`latency SLO`)는 별도의 부하 시험과 분포 히스토그램으로 측정하는 것이 정석이다.

## 31.3 fault injection matrix를 코드보다 먼저 쓴다

고장 주입(`fault injection`)은 카오스(`chaos`)라는 화려한 이름을 빌려 아무 서버나 무작위로 부수는 놀이가 아니다. 건물의 소방 점검처럼 정확히 어느 밸브를 잠갔을 때 어느 비상등이 켜지고 어느 방화문이 닫혀야 하는지 **고장 주입 행렬(`fault injection matrix`)**을 코드보다 먼저 표로 작성해야 한다. 각 고장마다 주입 위치, 반드시 디스크에 남아야 할 증거, 절대 일어나면 안 되는 금지된 전이, 그리고 복구 책임 주체를 못 박아 둔다.

|주입 지점|주입|반드시 남아야 할 증거|절대 해서는 안 되는 전이|복구 owner|
|---|---|---|---|---|
|approval 전|policy service unavailable|no approval decision|tool call로 우회|planner/policy|
|prepare 뒤|worker SIGKILL|attempt=`unknown`|`failed`로 단정|reconciler|
|receiver apply 뒤|receipt response drop|same idempotency key|새 effect key로 replay|receiver query|
|lease expiry 뒤|old holder delayed packet|current fencing token|old write accept|receiver|
|log enqueue|bounded queue full|loss counter|log absence를 execution absence로 해석|telemetry owner|
|rollout drain|deadline 초과|orphan/unknown record|success/abort 추측|deployment reconciler|
|verifier|malformed report|oracle error type|pass score 생성|evaluation owner|

이 표는 사고가 터진 뒤에 반성문처럼 쓰는 사후 회고록이 아니다. 자동화 테스트 코드와 실제 운영 이벤트 스키마가 함께 지켜야 할 사전 설계 계약서다. 표의 모든 행에는 실행 번호(`RunID`), 논리 호출 번호(`LogicalCallID`), 시도 번호(`AttemptID`), 정책 버전, 상태 버전, 울타리 토큰, 중복 방지 열쇠가 꿰어져 있어야 한다. 그래야 “작업자 한 대가 중간에 죽어서 이어받았다”는 사건과 “다른 작업자가 똑같은 사용자 요청을 아예 별개의 새 작업으로 중복 시작했다”는 사건을 혼동하지 않고 가려낼 수 있다.

## 31.4 recovery는 재실행이 아니라 판정 순서다

가장 게으른 복구기는 오류가 나면 무조건 `retry()`부터 부르지만, 안전한 복구기는 탐정처럼 아래 여섯 단계의 조사 순서를 밟는다.

1. 영구 실행 원장(`durable execution ledger`)을 열어 해당 논리 호출과 마지막으로 확인된 상태를 읽는다.
2. 작업 지문(`action digest`)과 승인 버전이 지금도 유효한지 검사한다. 실행 인자가 바뀌었다면 그것은 재시도가 아니라 새 작업이다.
3. 수신자 서버가 제공하는 중복 방지·영수증 조회 API로 처리 여부를 먼저 물어본다.
4. 수신자에 이미 영수증이 남아 있으면 상태를 `Committed`(확정)로 맞춘다. 반대로 우리 대시보드에 추적 구간(`trace span`)이 찍혀 있더라도 영수증이 없다면 이 확인 단계를 건너뛸 수 없다.
5. 영수증이 없음을 확인했고 수신자 계약상 재전송이 안전할 때만, 새로운 시도 번호와 최신 울타리 토큰을 달아 같은 논리 작업을 다시 제출한다.
6. 수신자 서버가 응답하지 않아 조회 자체가 불가능하면, 추측으로 덮어쓰지 않고 `Unknown` 상태를 보존한 채 운영자 알림 마감 시한(`escalation deadline`)을 기록한다.

```mermaid
sequenceDiagram
  participant W as crashed worker
  participant L as execution ledger
  participant R as reconciler
  participant X as receiver
  W->>X: apply(key K, fence 7)
  Note over W: killed before response
  R->>L: read(logicalCallId)
  L-->>R: disposition=unknown, key=K
  R->>X: lookup(K)
  alt receipt exists
    X-->>R: receipt
    R->>L: committed(receipt)
  else receipt absent and replay allowed
    R->>X: apply(K, fence 8)
    X-->>R: receipt or unknown
  else lookup unavailable
    R->>L: preserve unknown + escalation
  end
```

여기서 새 울타리 토큰(7번 → 8번)은 옛 작업자의 뒤늦은 패킷을 막는 문지기일 뿐 영수증 조회를 대신하지 못한다. 중복 방지 열쇠(`K`) 역시 수신자의 중복 반영을 막는 안전핀일 뿐 사람의 승인이 아직 유효한지(`approval freshness`)를 대신 증명해 주지 않는다. 두 도구를 뭉뚱그리지 않고 각자의 본분대로 맞물려 써야 한다.

## 31.5 cancellation, compensation, rollback의 차이

사용자가 화면에서 취소 버튼을 눌렀을 때 시스템 안쪽에서 벌어질 수 있는 결말은 최소 네 갈래다. 아직 준비(`prepare`) 전이라면 아예 시작도 하지 않고 깔끔히 멈출 수 있다. 수신자 쪽 대기열에 들어갔지만 아직 실행 전이라면 취소 확인증을 받아 낼 수 있다. 하지만 이미 외부 효과가 확정(`commit`)된 뒤라면 취소 버튼은 지나간 시간을 되돌리지 못한다. 그때는 29장에서 배운 **보상 행동(`compensation`)**이 나서야 한다. 이때 보상 행동 역시 하나의 새로운 외부 효과일 뿐, 원래 행동을 거울처럼 완벽히 지워 주는 수학적 역함수라고 믿어서는 안 된다. 송금을 환불 처리하는 일은 회계 마감 기간, 이체 수수료, 이미 출발한 배송 트럭 때문에 애초에 송금하지 않았던 상태와 완전히 같아질 수 없기 때문이다.

|행동|무엇을 바꾸는가|필요한 증거|흔한 오해|
|---|---|---|---|
|cancel request|미래 작업을 멈추라고 요청|receiver acknowledgement|요청만으로 중단됐다고 믿음|
|abort before apply|아직 effect 없음|prepare state와 receiver no-receipt|timeout을 abort로 읽음|
|rollback|같은 transactional boundary를 되돌림|transactional commit model|외부 API에도 자동 존재한다고 가정|
|compensation|새로운 반대 방향 business effect|새 approval, new receipt|원래 effect가 사라졌다고 표현|

## 31.6 실습과 운영 체크리스트

아래 다섯 가지 실습은 “어쨌든 복구가 잘 돌아간 것 같다”는 막연한 인상이 아니라, 사고 조사를 버텨 낼 정확한 증거가 디스크에 남았는지를 확인한다.

1. 준비 직후(`after_prepare`), 수신자 반영 직후(`after_receiver_apply`), 로컬 영수증 저장 직후(`after_local_receipt`) 세 지점에서 작업자를 각각 죽여 본다. 서로 다른 세 사건이 똑같은 `failed` 한 줄로 뭉개지지 않는지 확인한다.
2. 수신자가 보내는 영수증 응답 패킷만 중간에서 버린다. 추적 로그나 소켓 끊김 오류만 보고 어림짐작하지 않고 반드시 열쇠 조회(`key lookup`)로 진실을 가리는지 확인한다.
3. 승인의 유효 시간을 만료시킨 뒤 재시도를 건다. 시효 지난 승인과 슬쩍 바뀐 인자가 자동으로 통과되지 않는지 확인한다.
4. 옛 세대 토큰을 든 프로세스의 패킷을 새 소유자 임명 뒤에 밀어 넣는다. 호출자 쪽 타이머가 아니라 수신자의 토큰 비교가 이를 쳐내는지 확인한다.
5. 관측 전송 대기열(`exporter queue`)을 꽉 채워 넘치게 만든다. 관측 유실 카운터와 실제 효과 원장이 분리되어 있어 대시보드가 ‘실패 0건’이라고 거짓 평화를 띄우지 않는지 확인한다.

물론 이 로컬 실습만으로 다중 노드 정족수 합의, 대륙 간 저장소 불일치, 실제 외부 상용 서비스의 취소 동작, 데이터베이스 발신함 원자성, 쿠버네티스 전체 노드 비우기(`drain`)까지 다 검증되는 것은 아니다. [Dapr의 resiliency 개념 문서](https://github.com/dapr/docs/blob/5958a7e19a04e199326a6c5321bdd7714ee83b4c/daprdocs/content/en/concepts/resiliency-concept.md#L12-L20)에 정리된 재시도·회복 탄력성 정책 역시 수신자의 중복 제거 계약이나 업무적 보상 로직을 저절로 만들어 주지는 않는다. 이런 비보장 한계를 운영 지침서에 솔직히 적어 두어야, 실제 장애가 났을 때 사람도 코드도 없는 사실을 지어내지 않는다.

## 31.7 recovery drill의 합격 기준

정기 복구 훈련(`recovery drill`)은 단순히 “테스트 스크립트가 에러 없이 끝났다”가 아니라, 아래 다섯 가지 **일어나지 말아야 할 부정적 조건**까지 모두 지켜졌을 때만 합격을 준다.
첫째, 중간에 죽은 시도가 저절로 `Committed`나 `Failed`로 둔갑하지 않는다.
둘째, 옛 토큰의 쓰기가 호출자 로그에서만 멈추는 게 아니라 수신자의 영구 저장 경계에서 확실히 거절된다.
셋째, 재시도 횟수가 늘어나도 실제 반영된 논리 효과 건수는 절대 늘어나지 않는다.
넷째, 관측 파이프라인을 일부러 망가뜨려도 효과 원장의 기록은 흔들리지 않는다.
다섯째, 영수증 조회가 먹통인 동안 자동화 코드가 답답함을 못 이겨 새 열쇠로 중복 쓰기를 저지르지 않는다.

|검사|관찰해야 하는 durable field|통과가 아닌 것|
|---|---|---|
|attempt kill|`disposition=unknown`, kill phase|process exit code만 존재|
|duplicate prevention|같은 key의 stable receipt|client가 retry를 안 했다는 log|
|fence rejection|received/current token와 reject reason|old worker가 조용히 끝남|
|approval freshness|action digest와 policy revision|user-facing confirmation text|
|telemetry loss|drop reason와 raw execution identity|dashboard trace가 없음|
|manual escalation|owner, deadline, query evidence|ticket만 생성됨|

훈련 결과는 사후 과학 수사(`forensic`)에도 그대로 쓸 수 있게 박제해 두어야 한다. 어떤 코드 커밋, 어떤 수신자 스키마, 어떤 외부 서비스 모드, 어느 고장 주입 단계, 어떤 재시도 정책으로 돌렸는지 고정해 두지 않으면 다음 주 배포에서 똑같은 안전성을 장담할 수 없다. 또한 실험실에서 특정 고장 메커니즘을 재현해 막아 냈다는 사실과, 실제 운영 트래픽에서 그 고장이 얼마나 자주 터지는가는 별개의 문제다. 앞의 것은 작동 원리 검증이고 뒤의 것은 실제 운영 표본 위에서 재는 신뢰도 통계다.

자동 복구가 한계에 부딪혀 사람 담당자에게 공을 넘길 때(`human escalation`)도 상태를 멋대로 단순화해서는 안 된다. 담당자 화면에 ‘재시도 버튼’을 편하게 띄워 주겠다며 `Unknown` 상태를 임의로 `Failed`로 바꿔치기하는 대신, 지금까지의 영수증 조회 결과, 승인 만료 여부, 남은 재시도 예산, 실행 가능한 보상 경로를 있는 그대로 펼쳐 보여 주어야 한다. 사람이 자동화의 빈틈을 메워 결단을 내릴 수는 있어도, 시스템이 잃어버린 영수증을 사람의 상상력으로 채우게 만들어서는 안 된다.

고장 주입 훈련에는 반드시 안전하게 격리된 시험 과녁이 필요하다. 실제 고객의 돈이 오가는 운영 수신자에 무작위로 `SIGKILL`이나 중복 패킷을 쏘아 대는 것은 검증이 아니라 인재(人災)다. 격리된 시험용 수신자, 가짜 합성 테넌트(`synthetic tenant`), 일회용 데이터베이스, 명시적 고장 플래그, 상한이 걸린 재시도 예산을 쓰고 훈련이 끝나면 영수증과 부수 효과를 깨끗이 청소한다. 이때 “테스트가 남긴 찌꺼기를 삭제했다”는 로그 한 줄 역시 완료 영수증이 아니므로, 뒷정리 호출에도 독립된 열쇠와 사후 확인을 붙인다. 일부러 고장을 일으키는 실험일수록 실험 도구 자체의 안전 울타리는 두 배로 엄격해야 한다.

## 31.8 fault matrix를 상태 전이의 곱으로 만든다

그저 생각나는 고장 이름을 열거하는 방식으로는 빈틈없는 시험 범위를 만들 수 없다. 체계적인 실험은 **고장 주입 지점($P$), 네트워크 전달 결과($D$), 영구 저장 상태($S$), 복구 실행 주체($R$) 네 축의 곱집합**으로 실험 칸(`Trial`)을 짠다.

$$
Trial=P\times D\times S\times R
$$

예를 들어 똑같은 ‘작업자 강제 종료(`worker kill`)’ 하나도 수신자 반영 전, 수신자 커밋 직후, 영수증 수신 직후, 로컬 원장 커밋 직후 중 어디서 죽었느냐($P, S$)에 따라 전혀 다른 시험이 된다. 네트워크 고장($D$) 역시 요청 유실, 응답 유실, 양방향 단절, 지연, 순서 뒤집힘으로 나뉜다. 물론 네 축의 모든 곱을 무식하게 다 돌릴 필요는 없고, 위험도 분석을 거쳐 두 축씩 짝지은 조합(`pairwise`)과 치명적인 3중 조합을 골라 집중 타격한다.

| 주입점 | 로컬 상태 | receiver 상태 | 올바른 terminal | 금지할 자동화 |
|---|---|---|---|---|
| prepare 전 kill | 없음 | 없음 | retryable candidate | 새 logical call 생성 |
| prepare 후 apply 전 | Prepared | 없음 확인 전 Unknown | reconcile | 즉시 Failed |
| apply commit 후 response loss | Prepared | receipt·count 1 | Unknown→Committed | 새 key retry |
| local commit 후 ack loss | Committed | receipt | 응답 재구성 | effect 재실행 |
| policy revoke 후 queue 대기 | Approved-old | 미실행 | stale rejection | 과거 승인 재사용 |
| exporter loss | 상태 유지 | 상태 유지 | telemetry gap | effect absence 판정 |
| minority partition | replica별 상이 | generation 상이 가능 | typed stale/unavailable | 낮은 consistency 결과 채택 |

### fault injector도 계약을 가져야 한다

고장을 일으키는 주입기(`fault injector`) 코드 자체도 엄격한 안전 계약을 따라야 한다.

```python
@contextmanager
def fault(name, target, deadline_s):
    assert target.environment == "disposable-lab"
    before = capture_processes_ports_and_rows(target)
    handle = enable_fault(name, target)
    try:
        yield handle
    finally:
        disable_fault(handle)
        assert wait_until_recovered(target, deadline_s)
        assert no_surviving_child_processes(target)
        persist_cleanup_diff(before, capture_state(target))
```

파이썬에 `finally:` 블록을 적어 두었다는 사실만으로 뒷정리가 성공했다고 믿으면 안 된다. 열어 둔 포트가 확실히 닫혔는지, 띄웠던 자식 프로세스가 유령처럼 살아남지 않고 모두 수거(`reap`)되었는지, 임시로 걸어 둔 네트워크 차단 규칙이나 프록시 설정이 말끔히 걷혔는지, 일회용 데이터 행들이 지정된 범위 안에서만 정확히 정리되었는지를 사후 조건(`postcondition`) 단언문으로 끝까지 확인해야 한다. 특히 정리 코드에서 넓은 경로(`/*`)나 값이 비어 있을지 모르는 변수를 삭제 대상으로 넘기는 일은 절대 금물이다.

### 실제 partition 결과를 읽는 순서

앞서 30.8절에서 본 세 노드 중 한 노드를 양방향 격리한 실험을 복구 관점에서 다시 읽어 보자. 고립된 노드의 느슨한 읽기는 성공했고 전원 읽기(`all read`)와 강한 쓰기는 실패했다. 연결된 다수파 두 노드의 강한 쓰기는 성공했지만 전원 읽기는 역시 실패했다. 그리고 단절을 풀자 세 노드의 데이터가 하나로 수렴했다. 이 네 가지 관찰은 서로 모순이 아니다. 읽기 일관성, 쓰기 순서 보장, 도달 가능한 복제본 개수라는 서로 다른 세 조건을 각각 정확히 검사했기 때문이다.

```mermaid
flowchart LR
  F[fault injected] --> A[API acknowledgement]
  A --> P[peer별 postcondition]
  P --> R[recovery convergence]
  R --> C[cleanup postcondition]
  A -. 단독으로 결론 금지 .-> X[rollback/commit 추측]
```

실험 기록지에는 네트워크 연결 구조(`topology`), 차단 방향(단방향인지 양방향인지), 차단한 계층, 당시 리더 노드의 위치, 정확한 질의 옵션을 빠짐없이 적어야 한다. 프로세스를 죽인 실험을 네트워크 단절이라고 적거나, 양방향 격리를 한쪽 패킷 유실이라고 대충 적어 두면 다음번 검증자가 전혀 다른 고장을 재현하게 된다.

### 복구 oracle을 결과 문자열에서 분리한다

복구가 성공했는지는 프로세스 종료 코드가 `0`인지나 상태 확인 주소(`/readyz`)가 `200 OK`를 뱉는지로 판정하지 않는다. 다음 일곱 가지 불변식(`invariant`)을 동시에 확인해야 진짜 복구 성공이다.

1. 고정된 효과 열쇠 하나에 대해 수신자의 실제 반영 횟수가 1 이하로 지켜졌는가.
2. 수신자의 영구 영수증과 로컬 최종 상태가 똑같은 효과 지문(`effect digest`)을 가리키는가.
3. 옛 울타리 세대(`fencing generation`)가 보낸 쓰기가 예외 없이 거절되었는가.
4. 보안 정책 세대 번호가 어긋난 후보 결과가 슬그머니 채택되지 않았는가.
5. 관측 유실 카운터와 실제 영구 효과 건수가 서로 섞이지 않고 독립적으로 기록되었는가.
6. 복구가 끝난 뒤 각 복제 노드가 보여 주는 데이터 집합과 세대 번호가 기대값으로 수렴했는가.
7. 뒷정리 뒤 살아남은 자식 프로세스, 열린 포트, 임시 방화벽 규칙이 하나도 남지 않았는가.

### retry budget을 fault 결과로 계산한다

인터넷 뱅킹에서 송금 버튼을 눌렀는데 화면이 하얗게 멈췄을 때, 통장 잔액 조회도 안 해 보고 송금 버튼을 연달아 누르는 사람은 없다. 재시도 횟수 $n$을 늘리면 성공 확률만 올라가는 게 아니라, 이미 돈이 빠져나갔는데 한 번 더 빠져나갈 위험과 대기열 부하도 함께 치솟기 때문이다. 시도 $i$의 실행 비용을 $c_i$, 중복 사고가 났을 때의 피해 손실을 $L_d$, 수신자에게 먼저 처리 여부를 물어보는 조회 비용을 $c_q$라 두면, 눈감고 재시도(`blind retry`)하는 것보다 **먼저 조회하기(`lookup-first`)**가 이득인 조건은 한 줄 부등식으로 정리된다.

$$
c_q < P(applied\mid timeout)\cdot L_d + c_{duplicate\ attempt}
$$

시간 초과가 났을 때 이미 반영되었을 확률에 중복 손실($L_d$)을 곱한 기댓값보다 조회 API 한 번 부르는 비용($c_q$)이 작다면 무조건 먼저 물어봐야 한다. 송금, 고객 메일 발송, 운영 서버 배포처럼 중복 피해($L_d$)가 엄청나게 큰 작업에서 푼돈 같은 조회 비용($c_q$)을 아끼려고 눈감고 재시도할 이유는 어디에도 없다. 만약 상대방이 조회 API를 아예 주지 않는다면, 그것은 개발자가 재시도 플래그 하나로 결정할 기술 문제가 아니라 사업부가 중복 위험을 승인할지 결정해야 할 업무 문제다.

### 회귀 suite 설계

- 결정론적 논리 시계 실험과 실제 운영체제 프로세스 강제 종료 실험을 회귀 테스트 모음에 둘 다 넣어 둔다.
- 고장 주입 전의 정상 기준선(`baseline`)과 고장 해제 뒤의 상태 수렴(`convergence`)을 하나의 명세서(`manifest`)에 묶어 검증한다.
- 의도적으로 유도한 실패 역시 정확한 오류 타입 단언문으로 검사하고, 셸 스크립트의 `|| true` 같은 구문으로 오류를 삼켜 버리지 않는다.
- 난수 시드(`seed`), 프로세스 번호, 포트, 임시 데이터 폴더 경로를 실행 신분증과 함께 기록해 언제든 재현할 수 있게 한다.
- 관측 로그를 판정 기준으로 쓰는 테스트와 관측 로그 유실 자체를 주입하는 테스트를 명확히 분리한다.
- “문제가 없었다”고 판정하는 부정 평가기는 전체 목록의 완전성(`inventory completeness`)이 확인되기 전에는 섣불리 ‘이상 없음(`false`)’ 판정을 내리지 않는다.

고장 주입의 진짜 목적은 에러 로그를 산더미처럼 만들어 내는 데 있지 않다. 실패가 정확히 어느 영구 저장 경계(`durable boundary`) 앞뒤에서 일어났는지 밝혀내어, **안전한 재시도·영수증 대조(`reconcile`)·담당자 호출(`escalation`) 셋 가운데 오직 올바른 길 하나만 고를 수 있게 만드는 데** 있다.

실험 보고서에는 ‘우리가 걸려고 의도한 고장’과 ‘실제로 관측된 고장’을 나란히 적는다. 종료 신호를 보낸 일(`kill requested`)과 프로세스가 실제로 수거된 일(`process reaped`), 차단 규칙을 등록한 일(`rule installed`)과 패킷이 실제로 막힌 일(`packet blocked`), 시간 초과를 겪은 일(`timeout observed`)과 수신자가 커밋한 일(`receiver committed`)은 모두 별개의 사건이다. 만약 단언문이 실패하면 가장 처음으로 기대와 어긋난 이벤트 순번, 노드 응답, 수신자 테이블 행을 한 묶음으로 남긴다. 마지막 결과 상태만 달랑 비교하면 중간에 중복 결제가 터졌다가 부랴부랴 환불 보상으로 덮인 아찔한 사고를 놓치게 된다. 좋은 회귀 검사는 최종 도착점뿐 아니라 **금지된 상태 전이가 도중에 단 한 번도 일어나지 않았음**을 끝까지 확인해야 한다.

이 규칙들을 배포 전 release checklist와 당직자 정기 훈련(`on-call drill`) 양쪽에 빠짐없이 심어 둔다.

### 코드 원전

- [Temporal TypeScript의 request retry 판정](https://github.com/temporalio/sdk-typescript/blob/1327f2d5ae77210555bbafc01fbdeaca3e9499eb/packages/client/src/grpc-retry.ts#L109-L167)
- [Temporal Go activity retry·heartbeat options](https://github.com/temporalio/sdk-go/blob/213f751d5117fd5621ef6dd55a21b78d605c9696/workflow/activity_options.go#L66-L90)
- [Dapr state API의 concurrency contract](https://github.com/dapr/docs/blob/5958a7e19a04e199326a6c5321bdd7714ee83b4c/daprdocs/content/en/reference/api/state_api.md#L454-L461)
