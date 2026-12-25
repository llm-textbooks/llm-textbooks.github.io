# 3장. 프레임워크의 경계에서 과신을 멈추는 법

> **이 장의 킥** — 두 프레임워크에 똑같이 `session`, `cancel`, `memory`라는 버튼이 달려 있어도 하나는 화면만 멈추는 초인종이고 다른 하나는 철 지난 쓰기를 잠그는 자물쇠일 수 있다. 기능 이름표를 걷어 내고 13개 실행 경계를 증거 등급(`Implemented` / `HostOwned` / `DocumentationOnly`)으로 채점하면 홍보 문구에 속지 않는다.
>
> - **왜 읽는가:** 외부 에이전트 라이브러리나 MCP·A2A 규약을 도입할 때 “유명한 도구니까 취소와 복구도 알아서 해 주겠지”라고 믿었다가 우리 서버가 메워야 할 구멍(`HostOwned`)을 놓치는 사고를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — Codex, pi-agent, Jikji, Claude Code 등 여러 도구의 실제 보장 범위를 비교하거나 사내에 새 에이전트 프레임워크 도입을 검토 중일 때 · **건너뛰어도 될 때** — 외부 도구 비교보다 당장 모델에 들어가는 프롬프트와 문맥 조립 파이프라인 설계가 급하다면 [4장](./04-context-assembly.md)으로 직행해도 좋다.

> 선수 지식: [1장](./01-agent-run.md)의 실행 단위와 [2장](./02-react-state-machine.md)의 전이 함수. 이 장에서는 이름이 같은 API를 비교하지 않고, 누가 상태를 소유하고 어느 전이를 증명하는지 비교한다.

여러 에이전트 프레임워크를 나란히 놓고 고를 때 가장 위험한 착각은 “둘 다 `session`이라는 기능이 있으니 비슷하게 돌아가겠지”라고 넘겨짚는 일이다. 가전제품에 똑같이 ‘절전 모드’ 버튼이 붙어 있어도 어떤 기기는 화면만 끄고 어떤 기기는 전원 자체를 차단하듯, 소프트웨어에서 이름표가 같다고 책임지는 범위까지 같아지지는 않는다. 어떤 라이브러리의 `session`은 화면과 모델 호출을 잠시 묶어 두는 메모리 속 임시 변수일 뿐이고, 다른 시스템의 `run`은 서버가 꺼졌다 켜져도 이어 달릴 수 있는 디스크 장부 항목(`journal entry`)일 수 있다. 마찬가지로 공식 문서에 적힌 훅(`hook`) 설명이 내부 스케줄러의 작동 방식을 증명해 주지 않으며, 자바스크립트의 `AbortSignal`을 전달한다는 코드가 원격 데이터베이스에 이미 써 버린 값을 되돌려 주는 영수증이 되지도 않는다.

이 장의 목표는 어느 프레임워크가 일등인지 성적표를 매기는 데 있지 않다. 한 도구에서 확인한 성질을 다른 도구로 옮겨 적용할 때, 어디까지가 코드로 증명된 사실이고 어디부터가 우리의 희망 섞인 추측인지 차갑게 가려내는 눈을 기르는 데 있다. 이 분별력이 서 있어야 여러 프레임워크와 프로토콜을 엮어 멀티 에이전트 시스템을 짜더라도 안전 경계가 무너지지 않는다.

## 3.1 실패 장면: 이름은 같고 복구는 다르다

두 개발팀이 장애 회의에서 나란히 “문제가 생겨서 하위 에이전트(`child agent`)를 즉시 취소했습니다”라고 보고했다고 해 보자. A팀은 부모 에이전트가 하위 에이전트의 취소 토큰(`cancellation token`)에 중단 신호를 보냈다는 로그 한 줄을 증거로 내민다. 반면 B팀은 하위 에이전트의 저장소 체크포인트를 종료(`closed`) 상태로 잠그고, 상대방 수신 서버가 옛 순번표(`fencing token`)를 들고 온 뒤늦은 쓰기 요청을 문전박대했다는 영수증을 증거로 내민다. 두 팀 모두 ‘취소’라는 똑같은 두 글자를 썼지만, A팀은 내 프로그램 안에서 “멈춰 달라”는 벨을 눌렀다는 뜻이고, B팀은 철 지난 일꾼(`stale writer`)이 바깥세상을 더 이상 건드리지 못하게 자물쇠까지 잠갔다는 뜻이다.

이 차이를 구별하지 못하면 운영자는 A팀의 대시보드 화면이 멈춘 것만 보고 바깥세상의 작업도 깨끗이 멈췄으리라 안심해 버린다. 그 뒤에 찾아오는 결말은 흔히 중복 배포, 두 번 발송된 고객 안내 메일, 주인을 잃고 떠도는 작업 잠금(`고아 lease`)이다. 그래서 프레임워크 비교는 홍보 브로셔의 기능 목록이 아니라 아래 여섯 가지 소유권 질문에서 출발해야 한다.

| 질문 | 확인할 owner | 필요한 근거 | 이름만 보고 하면 안 되는 추론 |
|---|---|---|---|
| 누가 turn을 시작하는가 | admission loop | 함수와 상태 전이 | `thread`가 durable run이다 |
| 누가 prompt를 조립하는가 | context builder | request builder 코드 | history가 항상 통째로 간다 |
| 누가 도구를 허용하는가 | registry/policy | admission 코드와 test | schema가 보이므로 실행 가능하다 |
| 누가 결과를 순서화하는가 | reducer/join | concurrency code | 병렬 실행이면 결과도 병렬 순서다 |
| 누가 외부 효과를 확인하는가 | receiver/ledger | receipt·idempotency test | tool success log가 commit이다 |
| 누가 재개하는가 | persistence/recovery | checkpoint/journal path | event emission이 persistence다 |

## 3.2 비교를 위한 13개 경계

한 번의 `AgentRun`을 서로 다른 프레임워크끼리 공정하게 대조하려면 실행 흐름을 열세 마디로 잘라 보면 충분하다. 요청 입장(`admission`), 문맥 조립(`context assembly`), 모델 호출(`model dispatch`), 스트림 조립(`stream reduction`), 도구 입장 허가(`tool admission`), 도구 실행(`tool execution`), 관측값 합류(`observation join`), 문맥 압축(`compaction`), 하위 위임(`delegation`), 영속 저장(`persistence`), 장애 복구(`recovery`), 최종 종료(`terminalization`), 관측 신호(`telemetry`)가 그 열세 칸이다.

조사표를 채울 때 각 칸에는 다음 네 가지 등급 가운데 딱 하나만 적는다. 코드로 직접 구현이 확인되면 `Implemented`, 프레임워크 바깥을 감싸는 우리 애플리케이션이 직접 책임져야 하면 `HostOwned`, 공개 문서에만 적혀 있고 내부 코드는 볼 수 없으면 `DocumentationOnly`, 아직 공개 근거에서 확인하지 못했으면 `NotObserved`다. 여기서 빈칸이나 `NotObserved`는 “그 기능이 없다”는 비난이 아니라 “지금 가진 공개 증거만으로는 단정할 수 없다”는 정직한 표시다.

```mermaid
flowchart LR
  A[admission] --> B[context assembly]
  B --> C[model dispatch]
  C --> D[stream reduction]
  D --> E[tool admission]
  E --> F[tool execution]
  F --> G[observation join]
  G --> C
  B -. budget .-> H[compaction]
  F -. child .-> I[delegation]
  A & G & F --> J[persistence]
  J --> K[recovery]
  K --> L[terminalization]
  A & C & F & L --> M[telemetry]
```

위 도식은 세상의 모든 프레임워크가 열세 가지를 다 갖추고 있다거나 똑같은 순서로 돈다는 주장이 아니다. 우리가 도입하려는 도구에서 어느 칸이 비어 있는지 찾아내는 점검표다. 특히 영속 저장(`persistence`)과 관측(`telemetry`)은 에이전트 루프 바깥의 호스트 서버가 맡도록 비워 둔 라이브러리가 많다. 그럴 때는 “유명한 도구니까 알아서 저장해 주겠지”라고 기대하는 대신 표에 또렷이 `HostOwned`(호스트인 우리가 직접 짜야 함)라고 적어 두는 편이 훨씬 안전하다.

## 3.3 Codex: turn과 step context의 경계

고정 커밋의 Codex 코드를 열어 보면 `start_or_steer_turn` 계열 함수가 새로운 대화 차례(`turn`) 시작, 이미 돌고 있는 차례의 방향 전환(`steer`), 그리고 기록된 차례 번호의 복구(`recovery`)를 서로 다른 경로로 엄격히 나눈다. [Codex thread admission](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/codex_thread.rs#L342-L430) 여기서 눈여겨볼 대목은 “사용자의 새 채팅 입력”과 “끊긴 실행의 복구”를 똑같은 통로로 섞어 넣지 않는다는 점이다. 만약 복구를 하면서 가짜 사용자 메시지를 대화록 끝에 덧붙여 버리면, 대화 기록과 사건의 인과관계가 뒤틀리기 때문이다.

이어 `run_turn` 함수는 샘플링 전 문맥 압축, 필수 MCP 서버 확인, 포착된 `StepContext`, 도구 목록 구성, 모델 스트림 호출을 한 줄기로 엮는다. [Codex turn entry](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L155-L255)

도구 라우터와 등록소는 모델의 제안을 실행 요청 객체로 바꾸고 인자 검증과 훅 검문을 수행한다. [Codex router and registry](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/router.rs#L302-L387) 여기까지는 입장·문맥·스트림·도구 문지기에 대해 우리가 눈으로 직접 확인할 수 있는 탄탄한 공개 코드 근거다.

하지만 이 코드를 근거로 삼아 “원격 API 호출도 중복 없이 딱 한 번만 실행된다”거나 “모든 모델 제공자에서 취소가 즉시 먹힌다”, “외부 서버에 쓴 데이터도 알아서 되돌려진다”고 건너뛰어서는 안 된다. Codex의 이벤트 기록 경로가 실행 이벤트를 롤아웃 파일과 추적 경로로 내보내더라도, 그것이 외부 상대방 서버의 데이터베이스와 한 트랜잭션으로 묶여 있다는 뜻은 아니기 때문이다. [Codex event persistence](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/mod.rs#L2043-L2145)

## 3.4 pi-agent: loop가 보이는 만큼만 말한다

pi-agent의 공개 TypeScript 코드는 `입력 변환(transform) → LLM 메시지 형식 변환 → 시스템 지시문·메시지·도구 묶음 → 모델 제공자 스트림 호출`로 이어지는 문맥 조립 파이프라인을 군더더기 없이 보여 준다. [pi-agent context assembly](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L279-L310)

모델이 내놓은 도구 호출은 인자 검증과 중단 신호(`abort`) 확인을 거치며, 여러 도구를 병렬로 돌리는 모드에서도 작업이 끝난 시간 순서가 아니라 원래 모델이 호출한 순서대로 결과 메시지를 맞추어 대화록에 넣는다. [pi-agent parallel reducer](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L487-L552)

이 코드는 대화록 순서 보장(`transcript ordering`)에 대한 확실한 직접 근거다. 반면에 서버 프로세스가 죽었다가 다시 켜졌을 때 끊긴 실행을 어떻게 이어 달리는지, 밖으로 내보낸 이벤트가 어느 디스크나 데이터베이스에 영구 저장되는지, 도구가 외부 API에 남긴 변화를 어떻게 수습하는지는 이 루프 코드만 보고 알 수 없다. 왜냐하면 그 영역은 라이브러리를 감싸고 도는 바깥 애플리케이션의 몫이기 때문이다. 따라서 비교표에서는 이런 칸을 솔직하게 `HostOwned`나 `NotObserved`로 남겨 두어야 한다.

## 3.5 Jikji: 분산 요청 identity는 출발점이다

Jikji의 원격 실행기(`remote runner`) 코드는 고객사(`tenant`)·실행(`run`)·호출(`call`) 식별자와 중복 방지 열쇠(`idempotency key`)를 네트워크 요청 구조체에 실어 보내는 경계를 투명하게 공개한다. [Jikji remote execution request](https://github.com/jikji-labs/jikji/blob/d0cb4997e1882f9f5fc28b0b601ddf97317baf43/jikji/pkg/toolnode/remote_runner.go#L91-L100) 덕분에 요청을 받는 원격 노드는 “어느 고객사의 어느 논리 호출에서 온 요청인지” 정확히 전달받는다. 다만 그 열쇠를 며칠 동안 기억할지, 수신자 쪽 중복 차단 테이블이 어떻게 잠금을 걸지, 바깥세상의 부수 효과와 실행 장부가 한 묶음으로 저장되는지까지는 요청 봉투 구조체 하나만 보고 단정할 수 없다.

분산 시스템에서는 이 구분이 특히 결정적이다. 중복 방지 열쇠(`idempotency key`)는 편지 봉투 겉면에 적어 넣는 **명사(이름표)**이고, 정확히 한 번 실행(`exactly-once`)은 발신자·수신자·영구 장부·사후 대조 절차가 모두 맞물려 돌아가야 성립하는 **프로토콜 전체의 성질**이다. 코드에서 이름표 변수 하나를 찾았다고 해서 시스템 전체가 중복 없는 실행을 달성했다고 발표하는 실수를 경계해야 한다.

## 3.6 Claude Code: 공개 계약과 내부 구현을 섞지 않는다

Claude Code의 공개 저장소에는 설정(`settings`), 훅(`hooks`), 플러그인, 스킬, MCP 연동, 하위 에이전트 구성을 안내하는 풍부한 확장 표면이 담겨 있다. [Claude Code fixed public revision](https://github.com/anthropics/claude-code/tree/f275fa282e76c5e5456912268f2c367a7f4f4797) 다만 그 자료들은 사용자가 바깥에서 맞물려 쓰는 공개 문서이자 설정 계약이다. 문서에 특정 훅 이벤트가 설명되어 있다고 해서, 비공개 제품 엔진 내부에서 그 훅과 작업 스케줄러, 체크포인트 저장, 권한 강제가 정확히 어떤 코드 순서로 맞물려 도는지까지 들여다본 것은 아니다.

이런 대상을 만났을 때 “소스 코드가 안 보이니 그런 안전장치는 없을 것이다”라고 깎아내리는 것도 오류이고, “유명한 상용 제품이니 내부에서 완벽하게 막아 주겠지”라고 맹신하는 것도 오류다. 앞의 태도는 근거 부재를 기능 부재로 착각한 것이고, 뒤의 태도는 희망 사항을 설계 근거로 삼은 것이다. 두 함정을 모두 피하려고 쓰는 등급이 바로 `DocumentationOnly`(공개 문서 계약으로만 확인됨)다. 이 표기는 제품의 좋고 나쁨을 따지는 말이 아니라, 우리가 설계서에서 인용할 수 있는 증거의 종류를 정확히 밝히는 말이다.

## 3.7 실습: framework boundary 카드 만들기

내일 당장 처음 보는 에이전트 프레임워크를 검토하게 되더라도 홍보용 첫 페이지부터 읽지 말자. 대신 외부 상태를 바꾸는 쓰기 도구 하나(예: 설정 배포)를 정해 놓고 아래 경계 카드를 한 줄씩 채워 본다. 물음표(`?`)가 남는 칸은 조사의 실패가 아니라 우리가 직접 확인하거나 보강해야 할 다음 작업 목록이다.

```yaml
operation: deploy-config
admission_owner: "?"
context_snapshot_owner: "?"
tool_schema_owner: "?"
approval_owner: "?"
logical_call_identity: "?"
attempt_identity: "?"
receiver_receipt: "?"
recovery_owner: "?"
cancel_semantics: "signal-only | receiver-confirmed | ?"
evidence:
  code: pinned URL + lines
  test: pinned URL + oracle
  docs: fixed revision URL
non_guarantees:
  - external rollback
```

카드를 다 채웠을 때 물음표가 여러 개 남았다고 해서 그 프레임워크를 버려야 한다는 뜻은 아니다. 물음표가 찍힌 칸을 우리 서버 코드로 직접 감싸 메우거나, 운영 수칙으로 울타리를 치거나, 위험한 자동 실행 대상에서 빼면 된다는 뜻이다. 특히 결제 승인·운영 배포·권한 변경처럼 되돌리기 어려운 작업은 `receiver_receipt: ?`(수신자 영수증 미확인)인 상태 그대로 무인 자동화에 올리지 않는 편이 현명하다.

## 3.8 고장 주입: 추상화가 새는 위치를 찾는다

겉으로는 매끈해 보이는 추상화 계층도 아래 여섯 가지 고장을 집어넣어 보면 어디서 물이 새는지 금세 드러난다.

| fault | 관측할 것 | framework에 묻는 질문 |
|---|---|---|
| 모델 스트림 EOF | terminal item 전의 event sequence | 다음 turn이 열리는가, partial call이 실행되는가 |
| abort | dispatch 전/후 handler lifecycle | signal인가 실제 receiver stop인가 |
| child 지연 반환 | parent snapshot/version | stale result가 새 state에 merge되는가 |
| tool result reorder | transcript order, call association | completion order와 display order가 분리되는가 |
| host restart | durable checkpoint, retry identity | 누가 resume하며 effect key를 보존하는가 |
| hook reject after execution | handler와 model output | visibility 차단을 rollback으로 오독하지 않는가 |

Codex 공개 테스트는 취소 요청이 도구 실행 허가 전에 들어왔을 때와 실행 완료 뒤에 들어왔을 때 서로 다른 수명 주기 기록을 남긴다는 점을 직접 검증한다. [Codex cancellation tests](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/parallel.rs#L419-L675)

또한 pi-agent가 길이 제한으로 잘린 응답의 도구 호출을 차단하는 울타리 코드는 불완전한 인자를 억지로 실행하지 않는 명확한 기준을 보여 준다. [pi-agent length fence](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L220-L240) 이처럼 코드와 테스트가 직접 증명한 범위까지만 믿고 그 바깥 환경으로 섣불리 부풀리지 않는 절제가 기술 비교의 핵심이다.

## 3.9 비교표: 기능이 아니라 증거를 나란히 놓기

| 축 | Codex 공개 코드 | pi-agent 공개 코드 | Jikji 공개 코드 | Claude Code 공개 저장소 |
|---|---|---|---|---|
| admission | 구현 관찰 가능 | active run loop 관찰 가능 | run loop 조사 가능 | 문서 표면 |
| context assembly | captured step context | transform→provider input | prompt/token 계약 일부 | 문서 표면 |
| tool admission | router/registry | validation/hook | remote dispatch identity | 구성 문서 |
| parallel reduction | in-flight futures 및 test | 원래 호출 순서 reducer | 구현별 확인 필요 | 문서 표면 |
| cancel | token과 lifecycle test | AbortSignal 전달 | 경계별 확인 필요 | 문서 설명 범위 |
| durable recovery | event 경로는 관찰, 외부 효과 별도 | host 소유 | journal/receiver를 별도 확인 | 공개 내부 근거 없음 |

표에 적힌 “관찰 가능”이라는 말은 “모든 예외 상황까지 완벽하게 해결되었다”는 찬사가 아니다. 공개된 소스 코드에서 그 경계가 어떻게 짜여 있는지 눈으로 읽고 확인할 수 있다는 뜻일 뿐이며, 실제 운영 환경의 설정·모델 제공자·외부 플러그인 조합에 따라 동작은 얼마든지 달라질 수 있다.

## 3.10 현장 체크리스트

### 같은 이름을 실제 계약으로 다시 읽기

에이전트 실행기뿐 아니라 도구 연결 표준인 MCP, 에이전트 간 통신 규약인 A2A, 관측 표준인 OpenTelemetry까지 함께 엮으면 비슷한 단어가 더욱 자주 겹친다. 아래 표로 각 계층의 진짜 뜻을 발라낸다.

|표면 이름|Codex·pi·Jikji에서 먼저 찾을 곳|MCP·A2A·관측 계층에서의 뜻|끝내 별도로 확인할 것|
|---|---|---|---|
|run / task|turn admission, agent loop, workflow runner|MCP request ID, A2A `Task.id`|logical call·attempt·effect ID|
|context|prompt builder와 reducer|A2A `context_id`, MCP `_meta`|권한 주체·정책 revision|
|cancel|abort handle 소유자와 join|MCP `notifications/cancelled`, A2A CancelTask|receiver가 commit을 멈췄다는 증거|
|success|terminal reducer|MCP tool result, A2A `COMPLETED`|외부 시스템의 durable receipt|
|trace|event emitter/exporter|OpenTelemetry trace/span|누락 없는 authority ledger|

MCP 공식 사양을 읽어 보면 취소 알림(`notifications/cancelled`)이 이미 처리가 끝난 요청보다 늦게 도착할 수 있으며, 수신자가 취소 불가능한 작업에 대해서는 알림을 무시할 수도 있다고 솔직하게 명시해 두었다. A2A 규약의 `CANCELED` 역시 작업(`Task`) 객체의 종료 상태 표시일 뿐이다. 두 표준 가운데 어느 것도 외부 데이터베이스 쓰기나 카드 결제를 자동으로 무효화해 주는 롤백 계약이 아니다. 마찬가지로 OpenTelemetry의 추적 번호(`trace`/`span`)는 흩어진 로그를 한 줄로 이어 주지만 실행 권한을 부여하지는 않는다. 그렇기 때문에 프레임워크의 `runId` 하나를 이 세 표준의 ID 자리에 똑같이 복사해 쓰기보다는, 각각 어떤 번호와 대응하는지 명시적인 연결표(`mapping`)를 두는 편이 훨씬 안전하다.

```mermaid
flowchart LR
  R[application run] -->|maps to| Q[MCP request]
  R -->|maps to| T[A2A task]
  R -->|correlated by| S[trace/span]
  Q --> L[logical tool call]
  T --> L
  L --> A[attempt]
  A --> E[external effect]
  E --> P[receiver receipt]
  S -. observes .-> A
  S -. does not authorize .-> E
```

다시 한 번 강조하면 Claude Code 공개 저장소에는 설정 예제와 훅·연동 규약이 잘 정리되어 있지만, 상용 코어 스케줄러의 내부 코드 전체가 공개되어 있지는 않다. 그러므로 공개 훅 문서에서 본 이벤트 이름만 가지고 내부 대기열, 체크포인트, 취소 처리, 외부 효과 차단막의 구조를 넘겨짚지 않는다. 이런 경우 가장 정확한 기술 방식은 “표면 연동은 공개 계약으로 확인, 코어 내부 동작은 공개 근거로 판정 불가”다.

1. 이름표가 같은 기능끼리 묶지 않고 실제 상태 전이(`state transition`)가 같은지 비교했는가?
2. 소스 코드·자동화 테스트·안내 문서의 세 가지 증거 등급을 섞지 않고 분리했는가?
3. 이벤트를 밖으로 내보내는 일(`event emission`)과 디스크에 영구 저장하는 일(`durable persistence`)을 구분했는가?
4. 중단 요청 신호를 보낸 것(`cancel signal`)과 상대방이 실제로 멈췄음을 확인한 것(`receiver-confirmed stop`)을 구분했는가?
5. 도구 명세 노출, 사람 승인, 샌드박스 격리, 완료 영수증을 서로 같은 뜻으로 바꿔 부르지 않았는가?
6. 우리가 직접 짜야 할 `HostOwned`나 미확인 상태인 `NotObserved` 칸을 희망 섞인 ‘지원됨’으로 채우지 않았는가?
7. 고정 커밋 링크를 눌러 핵심 함수와 테스트 코드를 언제든 다시 열어 볼 수 있는가?

## 이 장의 원전 바로가기

1. [Codex thread admission](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/codex_thread.rs#L342-L430)
2. [Codex context/tool path](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L155-L255)
3. [pi-agent loop and reducer](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L279-L310)
4. [Jikji remote runner](https://github.com/jikji-labs/jikji/blob/d0cb4997e1882f9f5fc28b0b601ddf97317baf43/jikji/pkg/toolnode/remote_runner.go#L91-L100)
5. [Claude Code public repository](https://github.com/anthropics/claude-code/tree/f275fa282e76c5e5456912268f2c367a7f4f4797)
6. [MCP cancellation 2025-06-18](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/3ff697dcbea0804f3f397b864cfbbaaa10cba71a/docs/specification/2025-06-18/basic/utilities/cancellation.mdx#L7-L49)
7. [A2A Task와 TaskState](https://github.com/a2aproject/A2A/blob/c0f30b35390c59d2cc398a1100823a9115b97a20/specification/a2a.proto#L150-L210)
