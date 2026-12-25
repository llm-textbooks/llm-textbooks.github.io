# 27장. interrupt·steer·resume: 멈춘 대화가 아니라 재개되는 프로그램

> **이 장의 킥** — 채팅창의 ‘멈춰’ 버튼은 글자 출력을 끊을 뿐 대기열에 올라간 도구 호출이나 이미 날아간 외부 요청을 시간 여행으로 지우지 못한다. `interrupt`, `steer`, `follow-up`, `cancel`, `resume` 다섯 동사의 상태 경계를 가르고 문맥 버전(`context_revision`)으로 옛 제안서를 걸러 내야 멈췄다 다시 달려도 두 번 실행되지 않는다.
>
> - **왜 읽는가:** 체크포인트 재개 때마다 중단점 앞쪽 코드가 다시 돌아 이메일이 두 번 발송되거나, “읽기 전용으로만 해”라고 방향을 틀었는데도 대기열에 있던 옛 삭제 명령이 그대로 발사되는 경주 버그를 잡아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 스트리밍 중 사용자 개입(`steer`), 취소 후 미확정 효과 대조, LangGraph·MCP·A2A의 취소 경계가 실제로 어디까지인지 궁금할 때 정독한다 · **건너뛰어도 될 때** — 실시간 개입 제어보다 사후 감사를 위한 이벤트 원장과 결정론적 상태 재생 구조가 먼저 필요하다면 [28장](./28-event-log-checkpoint-replay.md)부터 읽어도 좋다.

열심히 답변을 쏟아 내며 도구를 실행 중인 에이전트에게 사용자가 중간에 새 지시를 끼워 넣는 모습은 겉보기에 채팅창의 편리한 화면 기능처럼 보인다. 하지만 실행 엔진(`runtime`) 안쪽을 들여다보면 일시 정지(`interrupt`), 방향 전환(`steer`), 후속 작업 예약(`follow-up`), 취소(`cancel`), 재개(`resume`)는 저마다 전혀 다른 경주 현상(`race condition`)을 일으키는 복잡한 분산 제어 명령이다. 화면에 찍히던 글자 스트림을 멈춘 일, 지금 돌고 있는 도구 프로세스를 멈춘 일, 대기열에 줄 서 있던 다음 호출을 막은 일, 그리고 이미 상대방 서버(`receiver`)가 확정(`commit`)해 버린 외부 변화를 되돌리는 일은 완전히 다른 세계의 사건이다.

## 27.1 다섯 동사를 먼저 분리한다

바쁘게 돌아가는 주방에 손님이나 주방장이 신호를 보내는 다섯 가지 장면을 떠올려 보자. 가스불을 잠시 끄고 조리법 책갈피를 꽂아 두는 것(`interrupt`), 지금 끓이고 있는 국에 소금 대신 간장을 넣으라고 조리 방향을 트는 것(`steer`), 이 요리가 다 나가면 후식으로 과일을 내달라고 다음 주문을 걸어 두는 것(`follow-up`), 요리 자체를 그만두라고 취소하는 것(`cancel`), 그리고 아까 꽂아 둔 책갈피 자리부터 다시 요리를 이어 가는 것(`resume`)은 주방에 남기는 기록도, 책임지는 범위도 모두 다르다.

|동사|의미|반드시 남길 상태|자동으로 보장하지 않는 것|
|---|---|---|---|
|interrupt|현재 run의 제어 지점을 durable pause로 옮김|checkpoint, interrupt ID|외부 effect rollback|
|steer|현재 계획에 새 입력을 합류시킴|input ordering, applied revision|이미 생성된 tool call의 무효화|
|follow-up|현재 turn 뒤의 새 work를 예약|parent/child relation|현재 work의 취소|
|cancel|dispatch 또는 handler에 중단을 요청|cancel cause, observed phase|receiver commit 취소|
|resume|저장된 checkpoint에서 재개 work 생성|checkpoint generation, resume ID|exactly-once side effect|

이 다섯 동사를 엄격히 갈라놓지 않으면 사용자가 “잠깐 멈춰!”라고 외쳤을 때 시스템이 어디까지 약속했는지 아무도 설명할 수 없다. 화면에 글자가 더 이상 안 나온다는 이벤트 하나만 보고 상태를 `cancelled`(취소 완료)로 찍어 버리면, 뒤편 작업 대기열(`queue`)에 이미 올라간 삭제 작업자(`effect worker`)가 조용히 살아남아 일을 저지를 수 있다. 반대로 외부 서버에서 이미 결제가 확정된 뒤에 취소 요청이 도착했다면, 시스템이 기록해야 할 정직한 상태는 ‘되돌림 완료’가 아니라 **커밋 이후 취소 요청 도착(`cancel_requested_after_commit`)**이어야 한다.

```mermaid
stateDiagram-v2
  [*] --> Running
  Running --> Interrupting: interrupt request
  Interrupting --> Paused: checkpoint durable
  Interrupting --> Running: request loses race / rejected
  Running --> Cancelling: cancel request
  Cancelling --> Cancelled: no dispatch / handler abort observed
  Cancelling --> Unknown: effect boundary crossed
  Paused --> Resuming: resume identity admitted
  Resuming --> Running: checkpoint reloaded
  Resuming --> Stale: revision or capability changed
  Stale --> Paused: re-ask / re-plan
```

## 27.2 가장 위험한 것은 interrupt 이전의 코드다

체크포인트(`checkpoint`)를 지원하는 프레임워크를 처음 쓰면 개발자는 흔히 ‘코드 10번째 줄에서 멈췄다가, 재개하면 딱 11번째 줄부터 이어서 실행되겠지’라고 오해하기 쉽다. 하지만 실제 많은 워크플로 프레임워크는 재개될 때 그 단계의 함수(`node` 또는 `handler`)를 **맨 첫 줄부터 다시 실행**하면서 이전에 저장된 중단점 값을 채워 넣는 방식을 쓴다. 영화 촬영장에서 감독이 “컷!”을 외친 뒤 다시 찍을 때, 멈춘 대사부터가 아니라 그 장면(`scene`)의 첫 대사부터 다시 연기하는 것과 비슷하다. [LangGraph interrupts](https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/) 공식 문서 역시 `interrupt`가 체크포인트를 전제로 작동하며 `resume`이 노드 재실행 의미를 갖는다는 점을 분명히 밝히고 있다. 이 원리를 모른 채 `interrupt` 호출보다 앞줄에 이메일 발송, 데이터베이스 쓰기, 외부 결제 API 호출을 적어 두면, 재개할 때마다 똑같은 이메일과 결제가 두 번, 세 번 중복으로 발사된다.

안전한 구조는 읽기 전용 조사만 노드 안에서 수행하고, 외부 변화를 일으키는 작업(`effect`)은 중단점 뒤쪽의 독립된 논리 호출로 떼어 내는 것이다.

```text
node():
  evidence = collect_read_only()
  decision = interrupt(render(evidence))
  validate(decision)
  enqueue_effect(logical_call_id, idempotency_key)
```

물론 이렇게 떼어 놓았다고 해서 수신자 영수증(`receiver receipt`) 없이 자동으로 정확히 한 번 실행(`exactly-once`)이 완성되지는 않는다. 하지만 몇 번이고 처음부터 다시 돌아도 안전한 구간(`restartable node`)과 실제 바깥 세상을 바꾸는 경계(`side-effect boundary`)가 깔끔하게 분리되므로, 어느 자리에 중복 방지 열쇠(`idempotency_key`)와 사후 대조 절차를 두어야 할지 선명해진다. `interrupt()`에서 사람의 답변을 넘겨받은 직후, 실행 대기열에 넣기 전에 현재 보안 정책과 작업 지문(`action digest`), 작업자 임대권(`lease`)을 다시 검사하는 이유도 바로 이 재실행 경계를 안전하게 지키기 위해서다.

## 27.3 steer는 새 문장이 아니라 ordering 계약이다

에이전트가 한창 계획을 세우고 도구를 고르는 도중에 사용자가 “아니, 수정하지 말고 읽기 전용으로만 확인해!”라고 방향 전환(`steer`) 지시를 넣었다고 하자. 이때 런타임은 다음 네 가지 동작 중 정확히 어느 규칙을 따르는지 명확히 선언해야 한다.

1. 지금 돌고 있는 모델 추론이 끝난 뒤, 그다음 차례(`turn`)부터 새 지시를 반영한다.
2. 모델의 글자 생성만 즉시 끊고, 이미 만들어진 도구 호출은 그대로 내버려 둔다.
3. 아직 출발(`dispatch`)하지 않고 대기열에 머물고 있는 도구 제안서들을 모두 무효화하고 새 계획을 짠다.
4. 이미 실행이 시작된 도구 처리기(`handler`)에도 협조적 중단 신호(`cooperative cancellation`)를 보낸다.

네 가지 모두 기술적으로 구현할 수 있지만 안전성 결과는 하늘과 땅 차이다. 이를 질서 있게 다루려면 방향 전환 지시가 들어올 때마다 번호(`steer_seq`)를 1씩 단조 증가시키고, 모델이 만든 모든 도구 제안서에는 그 제안서가 참고한 **문맥 버전 번호(`context_revision`)**를 꼬리표로 붙인다. 그리고 스케줄러가 도구 제안서를 실제 실행기로 내보내기 직전에 현재 최신 문맥 버전과 제안서의 꼬리표 버전을 비교한다. 버전이 어긋난다면 옛 제안서는 실행하지 않고 **새 지시로 대체됨(`superseded`)** 상태로 장부에 남긴다. 이 단 한 줄의 버전 비교가 없으면, 사용자의 “읽기 전용으로만 해!”라는 새 제약 조건은 대화 기록장에만 예쁘게 적힐 뿐 대기열에 미리 들어가 있던 옛 삭제 명령은 예정대로 출발해 버린다.

오픈소스 에이전트 구현체인 `pi`의 확장 인터페이스를 보면 스트리밍 도중 끼어드는 `steer`와 현재 턴 뒤에 줄을 서는 `followUp`, 그리고 중단(`abort`) 이후 유휴 상태 대기를 코드로 뚜렷이 구분해 두었다. [pi mono repository](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent.ts#L283-L332)는 이러한 입력 수명주기를 실제 코드로 읽어 볼 수 있는 좋은 출발점이다. 다만 예제 확장 플러그인에 들어 있는 간단한 명령어 검문 코드를 호스트 운영체제 전체의 보안 격리 보장으로 과대 해석해서는 안 된다.

## 27.4 cancellation은 신호이고 receipt는 사실이다

취소 신호(`cancel signal`)는 이미 우체통에 넣은 편지를 쫓아가는 전보와 같다. 예의 바르게 신호를 자주 확인하는 협조적 처리기(`cooperative handler`)라면 곧바로 손을 멈추겠지만, 운영체제 커널 깊숙이 멈춰 서 있는 블로킹 시스템 콜, 별도 자식 프로세스, 이미 인터넷 너머로 날아간 원격 API 호출은 취소 신호를 보냈다고 즉시 멈추지 않는다. 그래서 취소가 일어난 단계(`phase`)마다 무엇을 눈으로 확인해야 취소 완료로 인정할지 판정 기준(`oracle`)을 나누어 두어야 한다.

|cancel 시점|기대되는 관측|최종 상태|
|---|---|---|
|proposal 전|logical call 없음|cancelled|
|queue 대기|dispatch 없음|cancelled|
|handler 시작 직후|abort acknowledged 또는 timeout|cancelled/unknown|
|receiver request 전|attempt 없음|cancelled|
|receiver apply 뒤|receipt query 필요|unknown→committed 또는 compensated|

Codex의 병렬 도구 실행 취소 테스트 코드를 보면 처리기가 시작되기 전에 취소된 경우와 이미 작업이 끝난 뒤에 취소가 도착한 경우를 엄격히 나누어 검증한다. [Codex parallel cancellation tests](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/parallel.rs#L419-L675) 이 코드에서 배워야 할 핵심은 취소 함수가 “호출에 성공하면 과거를 없던 일로 되돌려 준다”는 마법 주문이 아니라, 실행 수명주기의 어느 지점에서 브레이크가 걸렸는지에 따라 전혀 다른 관측 증거를 요구한다는 사실이다.

## 27.5 checkpoint는 transcript 백업이 아니다

체크포인트에 그저 지금까지 주고받은 대화 문장(`messages`)만 달랑 저장해 두면, 재개했을 때 모델이 그럴듯한 말투로 대화를 이어 갈 수는 있어도 **안전한 프로그램 실행**을 이어 갈 수는 없다. 안전한 재개를 위한 체크포인트는 최소한 다음 일곱 가지 기둥을 함께 담아야 한다.

|필드|왜 필요한가|
|---|---|
|run/turn/work identity|duplicate resume을 같은 work로 수렴|
|plan·context revision|steer 뒤 old proposal을 판별|
|pending tool call와 action digest|무엇이 아직 effect 전인지 판별|
|approval/consent receipt와 expiry|과거 Yes 재사용 방지|
|lease/fencing token|stale worker 차단|
|attempt history와 receiver receipt|blind replay 방지|
|redaction profile|새 작업자가 볼 수 있는 범위 유지|

체크포인트를 파일이나 데이터베이스로 저장하는 직렬화(`serialization`) 형식도 세월을 견뎌야 한다. 소프트웨어 버전을 올려 데이터 구조(`schema`)가 바뀐 뒤 옛날 체크포인트를 제대로 읽을 수 없다면, 런타임은 빈칸에 슬그머니 기본값(`default`)을 채워 넣어 돌리지 말고 **마이그레이션 필요(`migration_required`)** 상태로 즉시 멈춰야 한다. 빈칸에 기본 권한을 임의로 붙여 주거나 미결 상태였던 외부 호출 기록을 조용히 잊어버리는 어설픈 자동 변환은 아예 데이터가 날아가는 것보다 훨씬 위험하다.

## 27.6 fault lab: 재개가 안전한지 증명하는 반례

설계가 진짜로 안전한지는 다음 다섯 가지 고장 실험을 통과하는지로 판가름한다.

1. **중단점 앞쪽의 쓰기(interrupt 앞 write)**: 노드가 외부 서버로 기록 메시지를 먼저 보낸 다음 `interrupt`를 호출하도록 잘못 짜 본다. 두 번 재개했을 때 수신자 서버의 반영 횟수가 2로 늘어나는 버그를 직접 눈으로 확인한 뒤, 쓰기 작업을 중단점 뒤로 옮기고 중복 방지 열쇠를 붙여서 1로 수렴하는지 검증한다.
2. **방향 전환과 대기열 경주(steer와 queue race)**: 옛 도구 제안서를 실행 대기열에 넣은 직후 “읽기 전용으로만 해”라는 `steer` 입력을 밀어 넣는다. 발송기(`dispatcher`)가 버전 불일치를 잡아내어 옛 제안서를 `superseded`로 멈추면 합격이다.
3. **발송 직후 취소(cancel-after-send)**: 수신자 서버가 요청을 실제로 반영한 직후 응답 패킷만 가로막고 취소를 누른다. 호출자는 섣불리 ‘취소 성공’을 띄우지 말고 `unknown` 상태로 둔 뒤 수신자를 조회해 진실을 확인해야 한다.
4. **체크포인트 훼손(checkpoint 손상)**: 저장된 체크포인트에서 미결 영수증 필드를 일부러 지워 버린다. 재개 로직이 새 중복 방지 열쇠를 발급해 맹목적으로 재실행(`replay`)하면 불합격이고, 보류(`hold`)한 뒤 운영자에게 알리면 합격이다.
5. **이중 재개 클릭(double resume)**: 똑같은 재개 번호(`resume ID`)를 두 대의 작업자(`worker`)에게 동시에 전달한다. 울타리 번호(`fencing`) 검사를 통과한 단 한 대의 작업자만 실행 자격을 얻어야 한다.

이 실험들은 화면의 버튼이 예쁘게 눌리는지를 보는 시험이 아니다. 중단 요청(`interrupt_request`), 체크포인트 영구 저장(`checkpoint_persisted`), 취소가 관측된 단계(`cancel_observed_phase`), 제안서 대체(`proposal_superseded`), 수신자 영수증(`receiver_receipt`) 사이의 **인과 순서가 한 치의 어긋남 없이 맞물리는지**를 따지는 시험이다.

## 27.7 비교: 빠른 상호작용과 안전한 상호작용

|전략|반응성|효과 안전성|필요한 추가 계약|
|---|---|---|---|
|stream만 abort|높음|낮음|tool queue 분리 필요|
|turn 경계 steer|예측 가능|중간|사용자에게 지연 표시|
|proposal revision fence|높음|dispatch 전 강함|durable revision|
|handler cancellation|상황 의존|원격 effect에는 약함|phase receipt/status query|
|checkpoint+idempotency|낮은 구현 단순성|restart에 강함|receiver dedup, migration|

이 장의 설계가 보장하지 못하는 한계(`비보장`)도 명확히 짚어 두자. 프로세스가 강제 종료(`kill -9`)되거나 네트워크가 두 동강 나거나(`network partition`), 외부 서비스 제공자가 중복 방지 열쇠를 아예 지원하지 않는 경우에는 아무리 정교한 `cancel`과 `resume` 로직만으로도 외부 효과가 일어났는지 단정할 수 없다. 그렇기 때문에 미확정 대기열(`unknown queue`), 사후 상태 조회, 반대 동작으로 수습하는 보상 작업(`compensation`), 그리고 사람의 최종 개입 경로가 반드시 함께 준비되어 있어야 한다.

## 27.8 input ordering: 사용자의 마지막 말이 항상 마지막 상태는 아니다

인터넷을 거치는 화면에서는 사용자가 친 입력이 서버에 항상 친 순서대로 도착한다는 보장이 없다. 와이파이가 잠깐 끊겼다가 다시 붙는 사이에 예전에 보낸 방향 전환(`steer`) 패킷이 방금 보낸 새 지시보다 뒤늦게 도착할 수도 있고, 웹 브라우저가 응답이 없는 줄 알고 재전송한 클릭 이벤트가 두 번 들어올 수도 있다. 그래서 서버에 패킷이 도착한 시각(`arrival time`)만 믿고 줄을 세우면 순서가 뒤죽박죽이 된다. 대신 클라이언트가 매긴 일련번호(`client sequence`), 접속 세대 번호(`session epoch`), 그리고 서버가 정식으로 접수한 순번(`server accepted ordinal`)을 함께 기록해야 한다. 이미 반영한 지시의 고유 번호가 또 들어오면 중복으로 합치고, 예전 번호의 명령이 뒤늦게 도착하면 무조건 버리기보다 현재 실행 흐름이 어느 버전까지 읽었는지를 대조해 처리한다.

예를 들어 사용자가 다급하게 누른 ‘멈춰(`stop`)’와 곧이어 입력한 ‘계속하되 읽기 전용으로만 해(`continue but read-only`)’가 네트워크 지연 때문에 거꾸로 도착했다고 해 보자. 화면이 마지막으로 보낸 의도가 무엇인지와 스케줄러가 마지막으로 허가한 제안서가 무엇인지를 둘 다 대조할 수 있어야 한다. ‘가장 마지막 입력이 이긴다(`latest wins`)’는 규칙은 앞으로 세울 계획에는 적용할 수 있어도, 이미 외부 서버로 날아가 반영된 과거 행동까지 지워 주는 지우개는 아니다. 새 지시는 앞으로의 계획 버전을 바꿀 뿐이고, 과거에 시도한 발자취는 장부에 그대로 남는다.

```text
InputEvent(session_epoch, client_seq, input_id, kind, payload_digest)
AcceptedInput(server_ordinal, applied_context_revision)
Proposal(context_revision, proposal_id, action_digest)
DispatchCheck(current_context_revision, proposal.context_revision)
```

이 네 줄의 기록 구조가 갖춰져 있으면, 장애가 난 뒤 “분명 사용자가 멈춤 버튼을 눌렀는데 왜 외부 API가 호출됐지?”라는 질문에 추측 없이 답할 수 있다. 멈춤 이벤트가 네트워크에서 늦게 도착한 것인지, 발송기가 버전 대조(`DispatchCheck`)를 빼먹은 버그인지, 아니면 멈춤 버튼을 누르기 0.1초 전에 상대 서버가 이미 처리를 끝낸 것인지가 단번에 갈라지기 때문이다.

## 27.9 graceful interrupt와 hard kill의 다른 비용

협조적 취소(`cooperative cancellation`)는 실행 중인 처리기에게 뒷정리(`cleanup`)를 할 말미를 준다. 열어 둔 파일 핸들을 닫고, 로컬 데이터베이스 트랜잭션을 되돌리고(`rollback`), 데리고 있던 하위 작업들에게도 차례대로 취소 신호를 전파할 수 있다. 반면 프로세스를 강제로 내리치는 종료(`hard kill`)는 즉각 자원을 회수할 수 있지만 모든 뒷정리 코드를 건너뛴다. 따라서 협조적 중단 시험만 통과했다고 해서 복구 기능이 완벽하다고 믿으면 안 된다. 실제로 프로세스를 강제 종료한 뒤에도 디스크에 남은 체크포인트 앞부분(`prefix`), 임대권 만료, 수신자 영수증만으로 상태를 안전하게 복원할 수 있는지 시험해야 한다.

|종료 방식|장점|위험|관측해야 할 것|
|---|---|---|
|cooperative abort|cleanup 가능|handler가 signal 무시|abort ack, deadline|
|deadline timeout|자원 회수|late completion race|attempt phase, late receipt|
|process kill|최악 창 검증|local finalizer 미실행|durable prefix, receipt query|
|worker eviction|cluster 현실 반영|lease overlap|fencing token, owner epoch|

새로 투입된 재개 작업자(`resume worker`)가 체크포인트를 읽어 일을 이어받았다고 해서, 옛 작업자가 완전히 사라졌다는 보장은 없다. 메모리 정리(`GC pause`)나 네트워크 지연 때문에 잠깐 얼어붙어 있던 옛 작업자가 뒤늦게 깨어나 결과를 덮어쓰는 사고가 흔히 일어난다. 다음 30장에서 자세히 다룰 임대 소유권(`lease ownership`)과 수신자 쪽 번호표 검문(`fencing`)을 연결해 두지 않으면, 유령처럼 되살아난 옛 작업자가 엉뚱한 데이터를 발행할 수 있다. 취소와 재개는 신호 전달의 문제만이 아니라 분산 소유권 교대의 문제인 것이다.

## 27.10 대화 품질과 실행 안전을 함께 디버깅하기

사용자로부터 “방향 전환(`steer`) 지시를 넣었는데 에이전트가 무시하고 제멋대로 했어요”라는 신고가 들어오면, 에이전트가 남긴 대화 답변만 읽어 보아서는 원인을 찾을 수 없다. 다음 네 단계 순서로 장부를 짚어 내려간다.
1. 먼저 입력 접수 장부(`input acceptance ledger`)에서 해당 지시가 몇 번 순번(`server ordinal`)으로 접수되었는지 찾는다.
2. 그 순번이 문맥 조립기(`context assembly`)에 들어가 몇 번 문맥 버전(`context_revision`)을 만들었는지 확인한다.
3. 그 버전 이후에 만들어진 제안서들과 옛 제안서들의 대체(`superseded`) 판정 기록을 검사한다.
4. 마지막으로 실제 외부 실행 시도와 수신자 영수증을 대조한다.

이 순서를 밟으면 “모델이 말을 안 들었다”는 막연한 한탄 대신, 화면 전송·문맥 조립기·스케줄러 검문소·외부 실행 경계 중 **정확히 어느 층에서 사용자의 새 제약 조건이 증발했는지** 집어낼 수 있다. 현장에서 이렇게 찾아낸 버그는 프롬프트 문구 탓이 아닌 경우가 대부분이다. 옛 제안서를 취소시킬 소유권 연결이 빠져 있거나, 대기열 메시지에 작업 지문 대신 자연어 설명만 들어 있거나, 체크포인트 구조에 문맥 버전을 저장하는 칸이 빠진 상태 모델 결함인 경우가 훨씬 많다.

## 27.11 cancel residue를 수치로 남긴다

취소 버튼을 누른 뒤 응답이 올 때까지 걸린 시간만 재면 “취소 신호가 빨리 전달되었다”는 사실밖에 알 수 없다. 진짜 중요한 지표는 **취소가 정식으로 접수된 시각 $t_c$ 이후에도 관성처럼 밀려 출발하거나 확정되어 버린 잔여 작업(`cancel residue`)이 얼마나 되는가**이다. 이를 두 가지 합계로 정의한다.

$$
R_{work}=\sum_i w_i\,\mathbf{1}[start_i>t_c],\qquad
R_{effect}=\sum_j cost_j\,\mathbf{1}[commit_j>t_c].
$$

여기서 $\mathbf{1}[\cdot]$은 괄호 안의 조건이 참이면 1, 거짓이면 0이 되는 표시 함수다. $R_{work}$는 취소 접수 시각($t_c$) 이후에 뒤늦게 시작되어 낭비된 연산량과 도구 호출 비용이고, $R_{effect}$는 취소 접수 이후에 실제로 외부 세상에 반영(`commit`)되어 버린 변화의 비용이다. 주의할 점은 상대방 서버가 이미 취소 전에 반영한 일을 우리 쪽이 뒤늦게 조회해 알게 된 경우다. 이때 반영 시각 `commit_j`는 우리 서버가 로그를 찍은 시각이 아니라 **수신자 서버의 기록 시각 또는 일련번호**로 판정해야 한다. 로컬 추적 구간(`span`)이 닫힌 시각을 그대로 쓰면 서버 간 시계 오차(`clock skew`)나 로그 전송 지연 때문에 정상 작업을 취소 후 오작동으로 잘못 집계하게 된다. 이와 함께 사용자가 체감하는 접수 응답 시간(`time-to-ack`), 스케줄러가 새 작업 진입을 잠그는 시간(`time-to-quiesce`), 모든 하위 작업이 종료 상태에 이르는 배수 시간(`time-to-drain`), 그리고 외부 영수증 대조까지 마무리되는 시간(`time-to-reconcile`)도 각각 따로 잰다.

경주 실험(`race test`)에서는 코드 중간에 멈춤턱(`barrier`)을 걸어 아슬아슬한 타이밍을 일부러 만들어 시험한다. (1) 외부 요청 발송 직전 취소, (2) 발송 직후 응답 도착 전 취소, (3) 영수증 저장 직후 응답 전달 전 취소, (4) 체크포인트 저장 직전 방향 전환, (5) 옛 작업자 임대권 만료 직후 재개를 차례로 돌려 본다. 판정 기준은 달랑 `cancelled` 한 단어가 아니라 `(접수 순번, 제안서 버전, 시도 단계, 울타리 세대 번호, 수신자 영수증)` 다섯 값의 묶음이다. 특히 (2)번과 (3)번은 호출자 눈에는 똑같은 시간 초과처럼 보이지만 수신자 쪽에 남은 진실이 정반대이므로 정확히 갈라내야 한다.

```text
CancelAccepted does not imply HandlerStopped.
HandlerStopped does not imply ChildStopped.
ChildStopped does not imply EffectAbsent.
EffectAbsent is claimable only from the receiver contract or bounded reconciliation.
```

“취소 접수가 처리기 정지를 뜻하지 않는다. 처리기 정지가 하위 작업 정지를 뜻하지 않는다. 하위 작업 정지가 외부 효과 부재를 뜻하지 않는다. 외부 효과가 없었다는 주장은 오직 수신자 계약이나 범위가 확정된 대조 절차를 통해서만 할 수 있다.” 이 네 문장을 테스트 코드의 단언문(`assertion`)으로 박아 두면, “취소 버튼이 성공했으니 아무 일도 안 일어났겠지”라고 넘겨짚는 회귀 버그를 뿌리 뽑을 수 있다. 대조 절차가 아직 끝나지 않았다면 최종 상태 이름표는 `CancelledUnknownEffect`(취소되었으나 외부 효과 미확정)처럼 모르는 바를 정직하게 남겨 두어야 하며, 재개할 때도 새 호출로 덮어쓰지 않고 기존 효과 열쇠를 먼저 조회해야 한다.

### protocol 취소와 프로그램 재개의 교차walk

|관측|확실히 말할 수 있는 것|말할 수 없는 것|
|---|---|---|
|MCP cancelled notification|특정 request ID 결과를 쓰지 않겠다는 의사|handler 중단·외부 rollback|
|A2A `CANCELED`|Task가 terminal state에 들어감|모든 child/tool effect가 취소됨|
|`AbortController.abort()`|signal listener가 통지됨|listener가 없는 작업의 종료|
|checkpoint 저장|재개 입력점이 durable함|interrupt 전 effect의 exactly-once|
|span status error|관측 span이 오류로 끝남|실행이 없었음·receipt가 없음|

특히 MCP 표준 명세서를 읽어 보면 취소 알림(`notifications/cancelled`)이 이미 요청 처리가 다 끝난 뒤에 도착할 수도 있다고 명시되어 있다. 따라서 다음 그림처럼 프로토콜 차원의 요청 취소 알림과 수신자 쪽의 실제 효과 대조를 두 단계로 분리해야 한다.

```mermaid
sequenceDiagram
  participant U as User
  participant A as Agent runtime
  participant M as MCP tool
  participant R as Receiver
  U->>A: cancel
  A-->>M: notifications/cancelled(requestId)
  M-->>A: may stop, ignore, or have finished
  A->>R: query(effectKey)
  alt no durable effect
    A->>A: cancelled
  else receipt exists
    A->>A: committed_before_cancel
  else receiver unknown
    A->>A: reconcile_required
  end
```

실제 오픈소스 코드들을 읽을 때도 이 구분을 잣대로 삼는다. `pi` 계열 코드에서 `AbortSignal`이 도구 콜백 함수 안쪽까지 끊기지 않고 전달되는지, Codex에서 병렬 작업 합류(`parallel join`)가 뒤처진 작업(`loser task`)을 어떻게 정리하는지, 실행 러너가 진행 상황과 체크포인트를 어느 저장소에 적는지를 함수 단위로 따라가 본다. 이름은 똑같은 `cancel()` 메서드라도 신호 전달, 태스크 합류 대기, 영구 체크포인트 기록, 수신자 번호표 검문 중 어느 층위의 일인지 먼저 표시해 두어야 헷갈리지 않는다. 비공개 관리형 코어(예: Claude Code의 내부 관리 엔진)처럼 공개 소스로 전체 경로를 확인할 수 없는 시스템은 공개된 훅(`hook`)과 공식 문서가 약속한 계약 이상을 멋대로 추측해 의존하지 않는다.

## 27.12 cancel을 받아들이는 층을 실행 기록으로 판독한다

실제 SDK 실행 기록을 뜯어보면 똑같은 ‘취소’라도 서로 다른 층에서 브레이크가 걸리는 모습을 볼 수 있다. Rust MCP(`rmcp`) 실험 기록에서는 시간 초과 직후 취소 알림을 보냈고, 서버 처리기가 외부 효과를 일으키기 전에 요청 문맥의 취소 토큰을 감지해 멈췄다. 반면 A2A HTTP 실험 기록에서는 실행기 훅과 작업 저장소(`task store`)가 차례로 `CANCELED` 상태를 기록했다. 앞의 것은 **협조적 처리기의 자발적 중단**이고, 뒤의 것은 **작업 상태 저장소의 상태 전이**다. 둘 중 어느 것도 이미 외부 수신자에 반영된 결과를 되돌려(`rollback`) 주지는 않는다.

```mermaid
sequenceDiagram
  participant C as control plane
  participant H as handler / executor
  participant T as task store
  participant R as effect receiver
  C->>H: cancel request or signal
  H-->>C: handler observed (optional)
  H->>T: task state=CANCELED (protocol-specific)
  C->>R: query(idempotency key)
  alt receipt absent
    C-->>C: cancelled only after bounded receiver contract
  else receipt present
    C-->>C: committed before cancel
  else query unavailable
    C-->>C: CancelledUnknownEffect
  end
```

이 순서도에서 `task state=CANCELED`는 A2A 작업 저장소가 말하는 상태이고, `handler observed`는 `rmcp`의 협조적 처리기가 보고한 사실이다. 외부 효과 수신자(`effect receiver`)는 이 두 사실을 저절로 알지 못한다. 그렇기 때문에 취소 접수 시각(`cancel_acknowledged_at`), 처리기 감지 시각(`handler_observed_at`), 작업 상태 조회 시각(`task_state_read_at`), 영수증 조회 시각(`receipt_lookup_at`)을 대충 하나의 타임스탬프 칸에 덮어쓰지 않고 각각 나누어 기록한다.

### 공개 기록을 이용한 regression assertion

다음 검증 명령은 외부 서버를 새로 띄우지 않고 로컬에 보관된 정제된 실행 장부(`ledger`)만으로 회귀 검증을 수행한다. MCP 경로에서 외부 효과 전에 취소가 감지된 기록(`request_context_cancelled_before_effect`)과, A2A 경로에서 `WORKING → CANCELED → CANCELED`로 이어지는 상태 재조회 순서를 확인한다. 실행하기 전에 [bundle의 보관 범위와 원전 좌표](/labs/volume-3/runtime-cancellation-observability/README.txt)를 먼저 읽어 두고, 이 로컬 검증 통과를 실제 운영 환경의 취소 지연 시간이나 영구 복구 성능 점수로 부풀려 해석하지 않는다.

```bash
python3 labs/volume-3/runtime-cancellation-observability/verify_recorded_wave78.py \
  --case rmcp-timeout-cancel --verify-recorded
python3 labs/volume-3/runtime-cancellation-observability/verify_recorded_wave78.py \
  --case a2a-http-task-cancel --verify-recorded
```

회귀 테스트 모음에는 반드시 아슬아슬한 반대쪽 타이밍도 함께 넣어 두어야 한다. 외부 효과가 확정된 직후 응답 패킷만 유실되는 경우와, 이미 끝난(`terminal`) 작업에 뒤늦게 취소 요청이 도착하는 경우다. 이 두 가지 반례가 빠져 있으면, “취소가 잘 된다”는 테스트는 사실 신호가 운 좋게 일찍 도착한 순탄한 길(`happy path`)만 시험한 반쪽짜리 검증에 머문다.

### 장을 닫기 전 체크리스트

- [ ] `interrupt`, `steer`, `follow-up`, `cancel`, `resume` 다섯 동작의 이벤트 이름과 상태 소유자가 각각 분리되어 있는가?
- [ ] 재실행 가능한 노드의 `interrupt` 지점보다 앞줄에 외부 효과(`effect`) 코드가 놓여 있지 않은가?
- [ ] 방향 전환 버전(`steer revision`)을 제안서 생성 시점과 발송 직전 양쪽에서 대조하는가?
- [ ] 취소가 걸린 단계(`phase`)에 따라 `cancelled`와 미확정 상태(`unknown`)를 엄격히 구분하는가?
- [ ] 체크포인트가 미결 작업·영수증·임대권(`lease`)·민감 정보 가림 규칙을 모두 담고 있는가?
- [ ] 이중 재개(`double resume`), 발송 직후 취소(`cancel-after-send`), 스키마 변환 실패를 고장으로 주입해 시험했는가?
- [ ] 화면의 취소 성공 표시를 외부 수신자의 자동 롤백으로 오해하지 않는가?

### 원전

- [LangGraph interrupts](https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/)
- [Codex parallel cancellation tests](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/parallel.rs#L419-L675)
- [pi agent core](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent.ts#L283-L332)
- [Temporal failure detection](https://docs.temporal.io/encyclopedia/detecting-workflow-failures)
- [MCP cancellation의 race 규칙](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/3ff697dcbea0804f3f397b864cfbbaaa10cba71a/docs/specification/2025-06-18/basic/utilities/cancellation.mdx#L7-L49)
