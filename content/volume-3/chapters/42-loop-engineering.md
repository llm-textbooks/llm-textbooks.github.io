# 42장. 루프 엔지니어링: 에이전트를 제어계로 설계하는 법

> **이 장의 킥** — 에이전트 루프는 끝없이 도는 `while (true)` 반복문이 아니라, 불완전한 관측을 받아 비용과 위험을 제한하며 결과를 상태에 접어 넣는 **피드백 제어계**다. 스트림 조각 모으기·한 턴의 도구 회수·전체 목표 판정 세 겹의 고리를 분리하고 잘린 호출 차단막(`truncated-call fence`)과 호출 순서 고정(`ordered reduction`)을 세우면, 모델이 한 번 헛발질을 해도 큰 사고로 번지지 않는다.
>
> - **왜 읽는가:** 취소 버튼을 눌러 화면에 ‘취소됨’이 떴는데도 아침에 보니 운영 서버 배포가 끝나 있거나, 토큰 길이 제한으로 중간에 잘린 JSON이 우연히 파싱되어 엉뚱한 경로를 삭제하고 병렬 도구 완료 타이밍에 따라 다음 프롬프트가 매번 흔들리는 루프 버그를 잡아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — Codex·`pi-agent`·Claude Code 플러그인의 실제 코드 경로를 따라 스냅샷 포착, 스트림 합산, 재시도 격리, 병렬 도구 순서 보존, 사후 필터(`postflight`)의 정확한 불변식을 설계할 때 정독한다 · **건너뛰어도 될 때** — 단일 에이전트 루프의 제어 불변식은 이미 단단히 잡혀 있고 프롬프트·검색·권한 캐시의 세대 무효화와 비용 최적화가 급하다면 [43장](./43-cache-engineering.md)으로 넘어가도 좋다.

에이전트의 실행 루프(`loop`)는 단순한 `while (true)` 무한 반복문이 아니다. 바깥 세상의 불완전한 관측 신호를 읽어들여 다음 행동을 고르고, 그 행동이 쓸 돈과 위험과 시간을 울타리 안에 가두며, 돌아온 결과를 다시 내부 상태에 차곡차곡 접어 넣는 **제어계(`control system`)**다. 언어 모델이 아무리 매끄러운 문장을 뽑아내더라도 바깥을 감싼 루프가 경계를 잃어버리면 똑같은 파일을 세 번 연속 덧칠하고, 이미 반영된 원격 배포를 또 재시도하며, 취소 버튼 뒤에 일어난 변화를 성공이나 미실행으로 거꾸로 기록한다. 반대로 루프가 단단하게 설계되어 있으면 모델이 중간에 한 번 실수를 하더라도 그 실수는 작고 통제 가능한 사건 하나로 얌전히 격리된다.

이 장의 목표는 “루프 최대 반복 횟수를 몇 번으로 잡을까?” 같은 어림짐작 조언을 건네는 데 있지 않다. 한 턴이 시작될 때 어떤 세계를 스냅샷으로 얼려 고정할지, 낱개로 흩날리는 스트리밍 조각(`delta`)을 어디서 하나의 완결된 사실로 합산할지, 비동기로 날아간 도구 작업(`tool future`)들을 어느 순서로 거두어들일지, 그리고 재시도·취소·사후 검문(`postflight`)이 어떤 불변식을 지켜야 하는지를 실제 오픈소스 코드 줄 번호와 함께 설계하는 데 있다. 이로써 2장의 상태 기계, 8장의 모델 요청 재시도, 9장의 스트림 합산, 13장의 논리 호출과 외부 효과, 15장의 위임, 27장의 중단 제어, 28장의 상태 재생이 비로소 하나의 살아 움직이는 실행 고리로 맞물린다.

> 선수 지식: [2장](./02-react-state-machine.md)의 상태 전이, [9장](./09-stream-reduction.md)의 종료(`terminal`) 판정, [13장](./13-logical-call-effect.md)의 외부 효과 상태 분류를 떠올리며 읽으면 더욱 선명하다. 이 장을 마치면 에이전트 루프 하나의 종료·재시도·병렬 도구 합류 불변식을 정확한 코드 위치와 검증 기준(`oracle`)으로 답할 수 있다.

## 42.0 실패 장면: 취소 버튼을 누른 뒤에 배포가 끝났다

새벽 2시, 당직 운영자가 배포 에이전트를 띄운다. 모델이 `deploy(prod, canary=10)`을 제안하고 검문소가 통과시킨다. 30초 뒤 운영자가 대상 클러스터를 잘못 골랐음을 깨닫고 다급하게 ‘취소’ 버튼을 누른다. 채팅 화면은 즉각 “취소됨”으로 바뀌고 대화 기록장(`transcript`)에도 `AbortedToolOutput`(중단된 도구 출력)이 얌전히 찍힌다.

안심하고 잠들었다가 아침에 출근해 보니 운영 서버에 카나리 배포가 버젓이 적용되어 있었다! 도대체 밤사이 무슨 일이 벌어졌던 것일까? 운영자의 취소 신호가 도구 처리기(`tool handler`)가 배포 서버로 HTTP 요청 패킷을 쏘아 보낸 **직후**에 도착했던 것이다.

```mermaid
sequenceDiagram
  participant O as operator
  participant L as loop/controller
  participant H as tool handler
  participant X as deploy receiver
  O->>L: deploy(prod, canary=10) 승인
  L->>H: dispatch
  H->>X: HTTP request 전송
  O->>L: 취소
  L->>H: abort local wait
  L->>L: AbortedToolOutput 기록
  Note over L: 기록된 사실 = "기다리기를 그만두었다"
  X->>X: canary 적용
  Note over X: receiver는 취소를 모른다
  O->>X: (아침) receipt 조회로만 판정 가능
```

루프는 우리 쪽 로컬 대기를 즉시 끊었고 그 사실을 정직하게 적었을 뿐이다. 문제는 루프가 기록한 사실이 **“우리가 응답 기다리기를 그만두었다”**이지 **“상대 배포 서버가 적용하지 않았다”**가 아니라는 데 있다. 이 전혀 다른 두 문장이 `cancelled`라는 이름표 하나로 납작하게 눌려 합쳐진 순간, 시스템은 알지도 못하는 외부 사실을 다 아는 것처럼 거짓말을 한 셈이 된다.

이 장이 바로잡으려는 것이 바로 그 납작한 눌림이다. 어디까지가 로컬 관측이고 어디부터가 권위 있는 판정인지를 루프의 상태 전이로 또렷이 갈라 두면, 똑같은 아찔한 타이밍이 찾아와도 당직자가 던질 질문이 “왜 취소 버튼이 안 먹혔지?”에서 “수신자 열쇠로 영수증을 조회해 보았나?”로 완전히 달라진다.

## 42.1 loop는 세 겹의 feedback이다

먼저 용어 혼동부터 막고 가자. 이 장에서 다루는 루프는 에이전트가 ‘생각하고 도구를 부르고 결과를 읽는’ 실행 되풀이 고리다. 1권 서빙 엔진에서 말하는 신경망 내부의 ‘층 반복(`layer loop`)’과는 전혀 다른 개념이다. 층 반복은 토큰 한 글자를 계산하는 동안 트랜스포머 내부의 몇 개 층을 거듭 통과하는 연산이라 외부 도구를 부르지도 않고 바깥 세상에 부수 효과를 남기지도 않는다(다만 토큰당 생성 시간은 늘어나므로, 대화 턴 수와 도구 호출 수가 그대로인데 응답 속도만 부쩍 느려졌다면 추론 서버에서 층 반복 설정이 켜졌는지도 살필 만하다. 방문 회차마다 KV 캐시를 따로 잡아야 하는 이유와 메모리 비용은 1권의 [같은 층을 두 번 지나는 요청의 KV](/books/volume-1/chapters/82-layer-loops-and-visit-kv/)에서 자세히 다룬다).

입문서들은 에이전트 루프를 흔히 `생각(think) → 행동(act) → 관찰(observe)`이라는 동그라미 하나로만 그린다. 하지만 실제 운영을 버텨 내는 런타임은 돌아가는 시계 속도가 서로 다른 **세 겹의 동심원 고리**를 엄격히 분리한다.

|고리|한 번의 입력|출력|멈추는 조건|잘못 섞으면 생기는 일|
|---|---|---|---|---|
|내부 stream 고리|provider event|완성 중인 assistant item|completed, EOF, cancel|partial JSON을 tool로 승격|
|turn 고리|assistant item·tool result|다음 model request 또는 terminal|answer, budget, policy, interrupt|tool 결과와 텍스트 순서 붕괴|
|run 고리|turn terminal·operator signal|resume, handoff, escalation|goal verdict, deadline, failure budget|retry가 새 업무를 몰래 생성|

제어공학의 비유로 옮겨 보자. 보일러 난방 시스템에서 언어 모델은 “보일러 불을 더 올리자”고 아이디어를 내는 **제안기(`proposer`)**이고, 스트림 합산기(`reducer`)는 온도계 눈금을 읽는 **관측기(`observer`)**이며, 스케줄러와 정책 관문은 실제로 밸브를 열지 결정하는 **제어기(`controller`)**, 그리고 외부 도구 수신자(`receiver`)는 실제로 더워지는 **방 안 물리 세계(`plant`)**다.

이 제어계가 무너지는 순간은 언제나 **온도계 눈금 하나를 방 안의 실제 물리 상태로 착각할 때**다. 현장의 단골 사고를 보자. 배포 도구가 `HTTP 200`을 돌려주자 합산기가 이를 대화 이력에 적는다. 다음 턴의 제어기는 “배포가 무사히 끝났구나”를 전제로 후속 트래픽 전환 단계를 실행한다. 그런데 알고 보니 `200`은 상대방 API 게이트웨이가 “배포 요청서를 대기열에 잘 접수했습니다”라고 돌려준 접수증이었을 뿐이고, 실제 컨테이너 배포는 5분 뒤 이미지 오류로 실패했다! 제어기가 읽은 것은 실제 물리 세계(`plant`)의 완료 상태가 아니라 얕은 관측 채널 하나였던 것이다. 대화 기록장은 하나의 관측값이고, 수신자 영수증은 외부 효과에 대한 훨씬 강력한 관측값이며, 분산 추적 스팬은 또 다른 보조 관측 채널일 뿐 결코 권한이나 완료의 대체물이 될 수 없다.

```mermaid
flowchart LR
  G[goal·budget·policy] --> C[controller: scheduler / gates]
  C --> M[model proposal]
  M --> R[stream reducer]
  R -->|text| C
  R -->|tool proposal| A[admission + authority]
  A --> F[in-flight tool future]
  F --> X[receiver / external world]
  X --> Q[receipt or unknown]
  Q --> R
  C -->|cancel / deadline| F
  C --> L[durable run ledger]
  Q --> L
```

따라서 루프 설계자가 던져야 할 가장 생산적인 질문은 “다음 턴 프롬프트에 어떤 문구를 넣어 줄까?”가 아니라 **“어느 등급의 상태 변화만을 다음 제어기 판단의 정식 입력으로 인정할 것인가?”**다. `도구가 200을 반환함`은 텍스트 합산기에는 기록할 만한 사건이지만, 외부 변경이 정확히 한 번 확정되었다는 결론의 근거로는 턱없이 부족하다. 오직 수신자가 고정 열쇠와 영수증 조회를 뒷받침할 때만 이를 확정 피드백으로 격상할 수 있다.

### loop의 최소 상태와 불변식

```text
Run = (run_id, goal_revision, policy_revision, budget, status)
Turn = (turn_id, run_id, snapshot_id, attempt_no, status)
Call = (logical_call_id, turn_id, tool, args_digest, status)
Effect = (logical_call_id, receiver_key, receipt?, status)
```

식별자 이름이 많아 보이지만 네 줄은 각기 다른 질문에 답한다. `turn_id`는 “대화 흐름의 몇 번째 마디인가”, `attempt_no`는 “똑같은 모델 요청의 몇 번째 통신 재전송인가”, `logical_call_id`는 “똑같은 행동 의도를 다시 내민 것인가”, `receipt`는 “상대 수신자가 무엇을 확정했다고 증언하는가”를 가른다. 이 네 층이 쪼개져 있지 않으면 시간 초과 뒤의 재시도가 아예 새로운 업무 지시인지 단순 패킷 재전송인지 판별할 길이 없다.

|불변식|판정 oracle|깨졌을 때의 대표 증상|
|---|---|---|
|하나의 active turn에는 하나의 controller owner|lease/CAS 또는 단일 actor|두 요청이 같은 history를 바꿈|
|snapshot은 request 동안 이름과 revision을 가진다|snapshot id·policy/tool digest|중간 설정 변경을 재현 못 함|
|truncated tool proposal은 dispatch하지 않는다|finish reason + complete item|잘린 인수의 파일 삭제|
|재시도는 logical identity를 보존한다|logical call id·receiver key|timeout 뒤 중복 결제|
|cancel은 effect verdict가 아니다|cancel event와 receipt 분리|“취소됨=미실행” 오판|
|병렬 결과의 transcript 순서는 명시적이다|call ordinal + reducer test|완료 순서에 따라 다음 prompt 변동|

## 42.2 Codex에서 읽는 한 바퀴: snapshot에서 postflight까지

이제 실제 상용 수준 오픈소스 코드에서 이 세 겹의 고리가 어떻게 맞물리는지 직접 확인해 보자. 이 절은 공개된 Codex의 고정 커밋 [`0344625ccf4ae0ab6472c6c1e7b4ace6af14661e`](https://github.com/openai/codex/tree/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/) 안의 러스트(`Rust`) 코드 경로만을 근거로 말한다. 커밋 버전이 달라지면 함수 이름과 줄 번호도 바뀔 수 있으며, 이 클라이언트 런타임 코드가 임의의 외부 원격 API의 중복 제거와 롤백까지 대신 보장해 준다고 부풀려 읽지 않는다.

### turn admission과 model-visible snapshot

한 턴을 여는 [`run_turn`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L155-L232) 함수를 보면, 모델을 부르기 전에 먼저 네 가지 밑준비를 순서대로 끝낸다. 이전 턴에서 비동기로 돌던 훅 결과를 거두어들이고, 취소 가능한 샘플링 전 대화 압축(`pre-sampling compaction`)을 돌리고, 필요한 MCP 서버들을 확인한 뒤, 사용 가능한 도구 목록 조립을 품은 **스텝 문맥 포착(`step context capture`)**을 수행한다. 원전 코드의 주석 역시 “문맥, 광고된 도구 목록, 실제 도구 호출이 단 하나의 일치된 시야를 공유하도록 한 번만 포착한다(`Capture once so context, advertised tools, and tool calls share one request view`)”라고 설계 의도를 분명히 못 박고 있다. 모델이 바라볼 세계의 사진을 먼저 찰칵 찍어 고정한 뒤에 추론을 시작해야, 한 턴이 도는 도중에 도구 목록이나 정책이 슬쩍 바뀌어 앞뒤가 안 맞는 혼선을 막을 수 있기 때문이다.

핵심 뼈대만 남긴 아래 의사코드로 실행 순서를 음미해 보자(세부 타입과 예외 분기는 위 원전 링크에서 직접 확인할 수 있다).

```rust
// turn.rs의 실행 순서를 축약한 설명용 의사 코드
drain_async_hook_results(...).await;             // 이전 turn의 비동기 hook 결과 회수
run_pre_sampling_compact(..., &cancellation_token).await?;
let required = required_mcp_servers_for_input(...).or_cancel(&token).await?;
// step 포착이 곧 tool 조립이다: built_tools()가 이 안에서 호출된다.
let step = capture_step_context_with_required_mcp_servers(turn_ctx, &token, &required).await?;
run_sampling_request(sess, step, ..., token.child_token()).await
```

물론 이 스냅샷 포착이 데이터베이스의 격리 트랜잭션처럼 바깥 세상까지 얼려 준다는 뜻은 아니다. 포착 직후에도 디스크의 외부 파일이나 원격 MCP 서버, 외부 정책 서버는 얼마든지 바뀔 수 있으므로, 실제 효과를 내기 직전의 버전 재검사는 별도로 이어져야 한다(샘플링 전 대화 압축의 상세 조건은 6장 [pre-sampling compaction 경로](./06-context-compaction.md)와 이어진다).

### `run_sampling_request`와 `try_run_sampling_request`: retry가 고리 바깥으로 새지 않게 하기

Codex는 바깥쪽 [`run_sampling_request`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1361-L1461) 함수로 전체 샘플링 재시도 루프를 감싸고, 그 안쪽의 [`try_run_sampling_request`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L2206-L2250)가 단일 스트림 시도를 수행한 뒤 결과를 재시도 정책으로 넘기는 두 겹 구조를 택한다. 바깥 함수는 시도 예산·대기 지연·관측 기록의 주인이 되고, 안쪽 함수는 오직 한 번의 모델 스트림 통신만 책임지는 깔끔한 역할 분담이다. 덕분에 통신이 한 번 끊겼을 때 “에라 모르겠다, 새 대화 턴을 처음부터 다시 열자”로 번지지 않고 “이번 샘플링 요청의 다음 시도(`attempt`)를 허락할까?”라는 좁고 통제된 결정 안에 머문다. 다만 여기서 유지되는 것은 시도 예산이지 전송 바이트 자체가 아니다. Codex는 재시도할 때마다 현재 이력에서 프롬프트를 다시 조립하므로([turn.rs#L1391-L1398](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1391-L1398)), 요청 본문의 완벽한 동일성 증명이 필요한 시스템이라면 논리 요청 지문(`logical request digest`)을 별도로 매달아야 한다.

```mermaid
stateDiagram-v2
  [*] --> Snapshot
  Snapshot --> SamplingAttempt
  SamplingAttempt --> Reducing: stream event
  Reducing --> SamplingAttempt: retryable EOF/error + budget
  Reducing --> ToolPending: complete tool proposal
  Reducing --> TurnDone: completed answer
  SamplingAttempt --> Cancelled: cancellation observed
  ToolPending --> TurnDone: no further model turn
  ToolPending --> Snapshot: tool result admitted
  SamplingAttempt --> Failed: non-retryable / budget exhausted
```

또한 Codex는 ‘어떤 오류가 재시도 가능한가’를 판별하는 [`CodexErr::is_retryable`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/protocol/src/error.rs#L371-L406)과 ‘몇 초씩 몇 번 기다릴 것인가’를 정하는 [`responses_retry.rs`의 retry handler](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/responses_retry.rs#L44-L129)를 아예 서로 다른 파일로 떼어 놓았다. “에러가 나면 무조건 재시도”보다 훨씬 안전한 구조다. 모델 응답이 다 오기 전에 스트림이 끊긴 조기 종료(`early EOF`)는 다시 물어볼 수 있지만, 인자 스키마 불일치나 명시적 정책 거절, 이미 외부 수신자가 반영했을지 모르는 도구 시간 초과는 절대 같은 재시도 바구니에 들어가서는 안 되기 때문이다(8장에서 다룬 [EOF-before-completion 경계](./08-model-request-retry.md)가 바로 이 원리다).

### stream reducer와 tool future: response는 끝났지만 effect는 아직 끝나지 않을 수 있다

`try_run_sampling_request` 안쪽의 [인라인 stream event loop](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L2280-L2330)를 들여다보면 사용자 취소, 완료 전 스트림 끊김, 개별 스트림 항목 신분을 각각 별개의 분기로 가른다. 이어서 [item dispatch 지점](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L2413-L2423)은 완전히 조립된 응답 항목만 골라 대화 이력으로 확정하거나 비동기 도구 작업(`in-flight tool future`)으로 띄워 보내며, 모델의 글자 스트림이 다 끝난 뒤에도 [`drain_in_flight`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L2774-L2780)가 남아 있는 비동기 도구 작업들을 순서대로 끝까지 거두어들인다.

이 두 시점을 갈라 읽지 않으면 “모델 응답 생성 완료(`response.completed`)” 이벤트를 “모든 도구 실행 성공”으로 착각하게 된다. 현실에서는 모델이 도구 호출 두 개를 빠르게 내뱉고 모델 스트림 자체는 1초 만에 종료된 뒤에도, 방금 출발한 두 도구 작업은 그 뒤로 수십 초 동안 승인 대기·실행·취소·결과 합산 고비를 건너고 있을 수 있다. 채팅창에서 커서 깜빡임이 멈췄다고 턴의 최종 판정이 끝난 것이 아니다.

```mermaid
sequenceDiagram
  participant P as provider stream
  participant R as reducer
  participant S as scheduler
  participant T as tool future
  participant X as receiver
  P->>R: delta / response item
  R->>R: identity + completeness reduce
  alt complete tool proposal
    R->>S: ToolCall(call_id, ordinal)
    S->>T: create in-flight future
    T->>X: invoke after gate
  end
  P-->>R: response.completed
  Note over R,T: response completion ≠ tool completion
  X-->>T: result / receipt / error
  T-->>R: ordered tool result
```

도구 실행 경로를 한 꺼풀 더 파고들면, [`ToolRouter::build_tool_call`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/router.rs#L245-L298)이 모델 응답 조각을 정규화된 `ToolCall` 객체로 다듬고, [`ToolRouter::dispatch_tool_call_with_terminal_outcome`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/router.rs#L325-L346)이 이를 호출 봉투로 감싸 [`ToolRegistry::dispatch_any_with_terminal_outcome`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/registry.rs#L493-L772)로 넘긴다. 레지스트리는 그 안에서 페이로드 종류 검사 → 실행 전 훅(`pre-tool hook`) → 실제 처리기 실행 → 실행 후 훅(`post-tool hook`)을 차례로 엮는다. 이름공간 확인과 페이로드 정규화가 실제 도구 실행기 앞단에 버티고 서서 “모델의 제안은 아직 실행이 아니다”라는 경계를 코드로 집행하는 모습이다.

여기서 특히 오해하기 쉬운 대목이 실행 후 검문(`postflight`), 즉 레지스트리의 [post-tool hook 경로](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/registry.rs#L689-L755)다. 이 사후 훅은 도구가 돌려준 출력문을 걸러 내거나 모델에게 보여주지 않고 차단할 수는 있지만, **이미 실행되어 버린 도구의 외부 부수 효과를 없던 일로 되돌려 주는 롤백 장치가 아니다.** 원전 코드의 주석이 이를 한 줄로 명쾌하게 못 박는다. “사후 도구 훅 차단은 결과 전달을 거절할 뿐, 이미 완료된 도구 실행 자체를 취소하지 않는다(`A PostToolUse block rejects the result, not the already-completed tool execution`).” 사후 훅은 민감한 출력이 모델 문맥으로 들어가는 것을 막는 출판 검열대일 뿐이며, 외부 세계 복구는 수신자의 영수증과 보상 계약이 맡아야 한다.

### cancel의 네 지점

취소 역시 “취소됨” 한 줄로 퉁치지 않고 루프의 어느 고비에서 브레이크가 걸렸는지에 따라 네 칸으로 나누어 적는다. 아래 표는 Codex의 [parallel cancellation tests](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/parallel.rs#L419-L675)와 27장의 취소 모델을 한눈에 결합한 지도다.

|취소 시점|loop가 할 수 있는 일|아직 알 수 없는 것|필수 기록|
|---|---|---|---|
|sampling 전|요청 admission을 막음|이미 다른 owner가 시작했는가|cancel request, turn state|
|stream 중|stream read 중단·partial item 격리|provider가 생성한 토큰 비용|last event id, finish disposition|
|handler 전|future admission을 막음|다른 call의 상태|call id, no-dispatch evidence|
|handler 후/응답 전|local wait를 중단|receiver apply 여부|receiver key, reconcile-needed|

취소 토큰이 처리기 함수 안까지 전달된다는 코드 관측은 ‘협조적 중단 신호가 연결되어 있다’는 증거다. 처리기가 그 신호를 무시하고 버틸 때 운영체제 프로세스를 강제 사살하는지, 원격 서버가 롤백되는지는 이 코드 경로만으로 주장할 수 없으므로 13장(효과 판정), 27장(중단 프로토콜), 40장(추락 후 대조)의 계약과 반드시 짝지어 설계한다.

## 42.3 pi-agent가 보여 주는 loop의 두 가지 절제: fence와 순서

이번에는 타입스크립트(`TypeScript`)로 깔끔하게 짜인 공개 `pi-mono` 저장소 고정 커밋 [`853a80d26c90a14c1886f0ebb8ffaae133ca2185`](https://github.com/badlogic/pi-mono/tree/853a80d26c90a14c1886f0ebb8ffaae133ca2185/)의 [`agent-loop.ts` 안 `runLoop`](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L156-L278)를 읽어 보자. 활성 실행 잠금, 문맥 조립, 중단 전파, 도구 결과 합산의 로컬 절제를 배우기에 아주 좋은 교본이다(물론 로컬 프로세스 바깥의 호스트 영속성이나 원격 수신자 복구까지 이 파일 하나가 보장하지는 않는다).

### truncated-call fence: parse 가능함과 실행 가능함은 다르다

모델 응답이 최대 출력 토큰 한도에 걸려 잘린 채(`length` 종료 사유) 끝났을 때 `pi-agent`가 어떻게 대응하는지 [truncated tool-call fence](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L220-L240) 코드를 열어 보면 무릎을 치게 된다. 미완성으로 끝난 도구 호출은 아예 실행 후보로 올려 주지 않고 문전에서 막아 버린다. 이 스무 줄 남짓한 코드가 웅변하는 원칙은 단호하다.

> **`JSON.parse`가 우연히 에러 없이 성공했다는 사실은, 프로토콜상 온전히 완결된 행동 지시라는 증거가 될 수 없다.**

편지가 봉투 끝에서 찢겨 나간 장면을 상상해 보자. 스트림 조각이 `{"path":"/prod","recursive":false}`까지 도착한 순간 출력 한도로 끊겼다면 닫는 중괄호가 우연히 맞아떨어져 JSON 파서는 멀쩡히 통과할 수 있다. 하지만 원래 모델이 그 뒤에 `,"dry_run":true`라는 결정적인 안전 옵션을 더 적으려다 잘렸는지 아무도 모른다! 잘린 호출 차단막(`truncated-call fence`)은 이 찝찝한 불확실성을 실제 파일 시스템에 쏘아 버리는 대신 “문장이 잘렸으니 모델에게 다시 확인받을 일”로 루프 안쪽에 가두어 둔다.

참고로 여기서 부르는 차단막(`fence`)은 [30장](./30-lease-heartbeat-fencing.md)에서 배운 울타리 토큰(`fencing token`)과는 쓰임새가 다른 동명이인이다. 30장의 울타리 토큰은 수신자가 철 지난 옛 작업자의 쓰기를 숫자로 비교해 쳐내는 세대 번호표이고, 이 절의 차단막은 미완성 제안서가 도구 처리기 문턱을 넘지 못하게 막는 진입 바리케이드다.

```mermaid
flowchart TD
  D[stream deltas] --> I[assembled tool item]
  I --> F{terminal disposition complete?}
  F -->|yes| V{schema valid?}
  V -->|yes| G[policy / approval gate]
  V -->|no| E[tool error message]
  F -->|length / incomplete| X[fence: synthetic error, no dispatch]
  G -->|allow| H[execute]
  G -->|deny| E
```

이 차단막이 지켜 주는 것은 안전한 **진입 차단(`admission`)**이다. 다음 턴에 모델이 온전한 호출을 다시 만들어 보냈을 때 하위 수신자가 중복을 막아 주는지까지는 이 차단막의 소관이 아니다. 따라서 잘린 호출을 막았을 때는 원래 호출 번호, 종료 사유(`length`), 잘린 인자의 지문, 그리고 미발송 확인(`dispatched=false`)을 이벤트로 또렷이 남겨 두어야 다음 턴의 재계획과 사후 감사가 헷갈리지 않는다.

### sequential/parallel: 실행 완료 순서와 대화 순서는 다른 계약이다

식당에서 1번 손님이 시킨 돌솥비빔밥보다 2번 손님이 시킨 냉면이 먼저 조리되어 나왔다고 해 보자. 음식은 나오는 대로 서빙하더라도 주방의 공식 주문 대장에는 원래 접수된 순서인 ‘1번 → 2번’ 차례대로 기록을 정리해 두어야 주방장이 전체 조리 흐름을 헷갈리지 않는다. `pi-agent`의 [tool execution과 ordered reduction](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L409-L553) 코드가 바로 이 원칙을 지킨다. 도구들을 순차로 돌리든 병렬로 동시에 돌리든, 결과를 모아 대화 이력 메시지로 끼워 넣을 때는 언제나 **원래 모델이 호출한 순서(`call order`)대로 줄을 다시 세워 합산**한다.

이것은 화면을 깔끔하게 보이려는 사소한 치장이 아니다. 다음 턴에 언어 모델이 읽어들일 대화 기록(`transcript`)이 그날 네트워크 응답이 누가 0.01초 더 빨랐느냐에 따라 매번 뒤바뀌지 않게 고정하는 **결정론적 합산기(`deterministic reducer`) 계약**이다(게다가 다음 장에서 배울 프롬프트 프리픽스 캐시가 깨지지 않게 지키는 비결이기도 하다!). 코드 안쪽을 더 자세히 보면 묶음 안에 순차 전용(`executionMode: "sequential"`) 도구가 단 하나라도 섞여 있으면 안전을 위해 묶음 전체를 순차 실행으로 낮추고([agent-loop.ts#L417-L423](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L417-L423)), 병렬 모드에서도 사전 준비 검사는 순서대로 거친 뒤 실제 실행 구간만 겹쳐 돌린다([#L497-L546](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L497-L546)).

```ts
// pi-agent agent-loop.ts#L538-L546, executeToolCallsParallel의 순서 보존점(고정 revision 원문).
const orderedFinalizedCalls = await Promise.all(
	finalizedCalls.map((entry) => (typeof entry === "function" ? entry() : Promise.resolve(entry))),
);
const messages: ToolResultMessage[] = [];
for (const finalized of orderedFinalizedCalls) {
	const toolResultMessage = createToolResultMessage(finalized);
	await emitToolResultMessage(toolResultMessage, emit);
	messages.push(toolResultMessage);
}
```

이 타입스크립트 코드를 오독하지 말자. 실행 자체를 한 줄로 세운다는 뜻이 아니라, 실행은 병렬로 달리되 **모델 눈에 들어가는 결과 배열의 순서만 원래 접수 번호(`ordinal`)로 고정한다**는 뜻이다. 만약 병렬로 동시에 달린 두 도구가 바깥 세상의 똑같은 파일이나 데이터베이스 행을 동시에 고쳐 쓴다면, 나중에 결과 메시지 순서만 예쁘게 정렬해 봐야 이미 바깥 세상의 덮어쓰기 순서는 뒤죽박죽이 된 뒤다.

|정책|시작 순서|완료 순서|reducer 순서|언제 적합한가|
|---|---|---|---|---|
|순차|call ordinal|같음|같음|앞 call이 다음 call의 전제|
|병렬 + ordinal reduce|동시|비결정적|원래 ordinal|독립 조회·낮은 위험의 fan-out|
|병렬 + completion reduce|동시|비결정적|완료 순서|명시적으로 first-ready만 의미 있을 때|

무작정 병렬로 띄운다고 언제나 빨라지지도 않는다. 가장 느린 꼴찌 도구 하나가 전체 합류(`join`) 시간을 좌우하고, 취소 뒤에도 패배 갈래 비용이 남으며, 공유 자원을 건드리면 외부 세계 순서가 꼬인다. 따라서 병렬 발송기는 최소한 호출 번호, 원래 순번(`ordinal`), 시작 시각, 완료 시각, 취소 시각, 논리 호출 번호를 각각 분리해 남겨야 한다(14장의 추측 실행과 16장의 방향성 비순환 그래프 `DAG`가 이 비용과 의존성 설계를 더 깊게 다룬다).

## 42.4 Ralph와 Claude Code: 공개 계약의 범위에서만 읽기

41장의 맹검 원칙을 그대로 적용해 Claude Code의 공개 저장소 고정 커밋 [`a1e64dc407dd57dfb4ea283b0f8049adf3eabee5`](https://github.com/anthropics/claude-code/tree/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/)를 읽어 보자. 이 저장소는 설정 예시, 훅(`hooks`), 플러그인, 슬래시 명령어 표면을 공개하고 있지만 호스트 제품의 코어 루프 엔진 소스는 담고 있지 않다. 따라서 “Claude Code 내부 스케줄러는 이렇게 짜여 있다”는 문장은 절대 쓰지 않는다.

대신 그 안에 공개된 공식 플러그인인 `ralph-wiggum`의 [Ralph loop command](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/plugins/ralph-wiggum/commands/ralph-loop.md#L1-L18), [cancel command](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/plugins/ralph-wiggum/commands/cancel-ralph.md#L1-L18), [hook configuration](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/plugins/ralph-wiggum/hooks/hooks.json#L1-L15)을 열어 보면 바깥쪽 반복 루프를 어떻게 훅 계약으로 얹었는지 생생하게 관찰할 수 있다. 여기서 건질 수 있는 확실한 설계 교훈은 두 가지다.

첫째, 바깥 루프(`outer loop`)의 종료 판정을 언어 모델의 “다 끝냈습니다”라는 자유 발화 한마디에 맡기면 위험하다는 점이다. Ralph 플러그인에서 확인되는 종료 조건은 최대 반복 횟수(`--max-iterations`), 완료 약속 문자열(`--completion-promise`), 그리고 수동 취소 명령 세 가지이며, 물리적 마감 시한(`deadline`)이나 독립 테스트 통과 검증은 기본 포함되어 있지 않으므로 운영자가 직접 덧대어야 한다. 특히 완료 약속 문자열은 본질적으로 모델이 특정 태그를 말하면 끝나는 발화 기반 종료이기 때문에, 명령어 문서 스스로 “루프를 빠져나가려고 거짓 약속 태그를 출력하지 말라”고 거듭 경고하며 셸 훅 스크립트는 와일드카드 매칭이 아닌 정확한 문자열 일치로 `<promise>` 태그를 검사한다([stop-hook.sh#L115-L128](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/plugins/ralph-wiggum/hooks/stop-hook.sh#L115-L128)).

둘째, 취소 명령(`cancel-ralph`)이 실제로 하는 일은 지금 돌고 있는 턴을 강제 중단시키는 것이 아니라 로컬 상태 파일(`rm .claude/ralph-loop.local.md`)을 지우는 것이다. 즉 코드로 관측되는 보장 범위는 **“다음번 반복 회차의 진입을 막는다”**까지이며, 지금 실행 중인 도구의 강제 종료나 외부 수신자 롤백은 여전히 `Unknown` 영역이다. 반면 반복 회차 기록 방식 자체는 명확히 코드로 관측(`Observed`)된다. [`stop-hook.sh`](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/plugins/ralph-wiggum/hooks/stop-hook.sh#L1-L177)는 상태 파일의 `iteration` 숫자를 임시 파일 생성 후 이름 바꾸기(`mv`)로 안전하게 원자 갱신하고([#L152-L156](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/plugins/ralph-wiggum/hooks/stop-hook.sh#L152-L156)), 최대 회차에 닿으면 상태 파일을 지우며 멈추고([#L50-L55](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/plugins/ralph-wiggum/hooks/stop-hook.sh#L50-L55)), 아직 목표 전이면 `{"decision":"block"}` JSON을 반환해 똑같은 프롬프트를 다음 회차로 다시 밀어 넣는다([#L165-L174](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/plugins/ralph-wiggum/hooks/stop-hook.sh#L165-L174)).

|공개 자료로 확인되는 것|이 자료로 말할 수 없는 것|black-box로 확인할 실험|통과 oracle|
|---|---|---|---|
|Stop hook이 `{"decision":"block"}`으로 같은 prompt를 재주입하는 outer loop와 iteration checkpoint|Claude Code product core loop(turn/tool scheduler)의 구현|max iteration 없이 loop를 걸고 30분 방치|iteration counter가 외부 stop condition에서 멈춤|
|hook 등록과 allow/deny/ask 형태|hook과 tool effect의 완전한 ordering|deny hook 뒤 receiver를 같은 idempotency key로 조회|receipt 0건|
|subagent 역할을 구성하는 문서 artifact|product가 실제로 쓰는 실행 pool|child 20개를 동시에 spawn|concurrency cap이 admission에서 거절|

이렇게 아는 것과 모르는 것을 칼같이 가르는 절제는 약점이 아니라 튼튼한 운영 설계의 출발점이다. 내부가 비공개인 상용 도구를 실무에 얹을 때는 취소 확인, 체크포인트 스키마, 외부 효과 영수증, 동시성 상한선을 벤더 계약이나 우리 쪽 바깥 래퍼(`wrapper`) 코드에 직접 구현해 보강해야 한다는 할 일 목록이 저절로 또렷해지기 때문이다.

## 42.5 subagent는 loop 안의 loop다

하위 에이전트(`subagent`)를 띄우는 일은 단순히 “모델 API를 몇 번 더 부르는 일”이 아니라, **자기만의 독립 루프를 가진 작은 제어계를 루프 안쪽에 하나 더 여는 일**이다. 부모 에이전트가 조사·코드 수정·테스트를 자식들에게 쪼개어 맡길 때 가장 먼저 정해야 할 규칙은 프롬프트 말투가 아니라 **누가 완료 도장을 찍을 권한을 갖는가**다. 탐색 자식이 “원하던 설정 파일을 다 찾았습니다!”라고 보고해도 부모가 그 자연어 문장만 믿고 곧바로 삭제 명령을 쏘면 안 된다. 테스트 자식이 돌려준 종료 코드 `0` 역시 운영 서버 배포 승인서를 대신하지 못한다.

제어계 관점에서 결론은 단 한 줄이다. **자식 루프의 종료 결과는 부모 루프에 들어오는 하나의 ‘관측값’일 뿐, 곧바로 다음 행동을 발사하는 자동 스위치가 아니다.** 합류 합산기(`join reducer`)가 자식의 보고서를 부모의 다음 턴 입력으로 채택하기 전에 기준 버전(`base revision`), 정책 버전, 원본 근거 해시를 대조해야 부모의 목표가 자식의 일방적인 자기 보고만으로 성급히 닫히지 않는다. 자식에게 쥐여 줄 범위·예산·스냅샷 설계는 [15장](./15-delegation-parent-child.md)에서, 장기 목표 원장과 시효 지난 자식 결과 격리는 [44장](./44-subagents-goals.md)에서 본격적으로 다룬다.

[15장](./15-delegation-parent-child.md)의 부모-자식 메타데이터와 [28장](./28-event-log-checkpoint-replay.md)의 상태 재생을 포개어 보면, 자식이 돌려줄 결과물은 평범한 요약 문장이 아니라 `parent_run_id`, 입력 스냅샷 지문, 실행한 도구·효과 경계, 최종 처리 상태를 갖춘 정식 이벤트여야 함을 알 수 있다. 그래야 부모가 도중에 죽었다 깨어나도 어느 자식의 결과가 몇 번 목표 버전에서 나온 산물인지 한 치의 오차 없이 가려낼 수 있다.

## 42.6 캐시는 loop의 feedback을 재사용해도 되는지 묻는다

루프 엔지니어링에서 캐시는 속도 최적화 기술이기 이전에 **“예전 바퀴에서 얻은 피드백을 이번 바퀴에 그대로 다시 먹여도 똑같은 결론이 나오는가?”**를 묻는 일이다. 제어기에게 가장 치명적인 독은 조금 낡은 텍스트 답변이 아니라 **이미 철회된 낡은 권한**이다. 오전 9시 00분에 통과되었던 허용 판정 캐시를 9시 02분 외부 효과 발사 직전에 그대로 재사용하면, 루프는 이미 닫힌 검문소 문이 아직도 활짝 열려 있다고 착각한 채 돌진한다.

그래서 루프 설계자가 지켜야 할 캐시 규칙은 두 줄로 요약된다.
첫째, `cache_hit=true`(캐시 적중)는 자랑할 성적표가 아니라 감사의 출발점이다. 캐시가 제어기 판단을 지름길로 건너뛰게 해 주었다면 원본 세대, 정책 버전, 경과 밀리초(`age_ms`), 재검증 여부를 반드시 이벤트로 남긴다.
둘째, 캐시가 적중했든 빗나갔든 **실제 외부 효과를 내보내기 직전의 권한 재검사만은 절대 생략하지 않는다.** 캐시 대상별 열쇠 설계와 세대 무효화의 구체적인 기법은 바로 다음 장인 [43장](./43-cache-engineering.md)에서 깊이 있게 파고든다.

## 42.7 관측·진단: loop를 고치는 사람이 봐야 할 숫자

청구서에 찍힌 총 토큰 사용량만 쳐다봐서는 루프의 어느 톱니바퀴가 헛돌고 있는지 알 길이 없다. 아래 여덟 가지 지표는 성공률을 예쁘게 포장하기 위한 장식이 아니라 어느 상태 전이에 구멍이 났는지 짚어내는 청진기다.

|metric|정의|이상 신호|바로 볼 자료|
|---|---|---|---|
|turns per accepted goal|승인된 goal당 terminal turn 수|갑작스런 증가|goal drift·stale cache|
|stream incomplete rate|completed 이전 EOF/length 비율|provider/timeout/regression|finish reason·last event id|
|truncated-call fence count|no-dispatch로 격리한 tool call 수|prompt/schema/token budget 문제|partial digest·tool schema rev|
|retry amplification|attempt 수 ÷ logical request 수|retry storm|error class·backoff·budget|
|tool future tail|p95 settle−start|response complete 뒤 긴 tail|tool name·receiver·parallel queue|
|cancel ambiguity rate|cancel 뒤 receipt unknown 비율|unsafe abort assumption|receiver key·reconcile latency|
|ordered-reducer skew|settled ordinal과 emitted ordinal 차이|parallel dependency 오판|ordinal·duration·resource key|
|cache revalidation miss|hit 뒤 revision/expiry 불일치|key가 authority를 빼먹음|generation/policy revision|

추적 기록에는 `run_id`, `turn_id`, `attempt_no`, `logical_call_id`, `tool_call_ordinal`, `snapshot_digest`, `policy_revision`을 심되, 민감한 인자 원문이나 기밀 문서는 스팬 속성에 날것으로 넣지 않는다. 사고 조사 때는 언제나 구조화 원장과 수신자 영수증을 나란히 펼쳐 본다([32장](./32-trace-metric-log-receipt.md)의 관측·영수증 분리 원칙과 라벨 설계 규칙을 그대로 따른다).

### 30분 triage 순서

루프 오작동 신고가 들어오면 30분 안에 다음 다섯 계단으로 원인을 좁힌다.

1. 같은 `logical_call_id`에 묶인 시도들과 수신자 열쇠를 한데 모아 아예 별개 작업이 두 번 만들어진 중복인지, 같은 작업의 정당한 재시도인지부터 가른다.
2. 모델 스트림의 마지막 이벤트와 종료 사유를 확인한다. 정식 `completed` 표식이 없다면 대화창에 찍힌 문장을 완결된 최종 답변으로 믿지 않는다.
3. 비동기 도구 작업(`tool future`)의 진입·시작·완료·취소 시각을 나란히 대조한다. 취소 신호가 도구 처리기 출발 전이었는지 후였는지가 핵심 갈림길이다.
4. 스냅샷·도구·정책 버전을 대조해 캐시 적중이나 하위 에이전트 결과가 철 지난 옛 버전을 끌고 들어오지 않았는지 확인한다.
5. 영수증이 비어 있다면 실패로 단정하지 않고 `Unknown`으로 둔 채 수신자 조회 및 대조를 실행한다.

## 42.8 실험: loop를 바꾸기 전에 깨뜨려 본다

루프 코드를 리팩터링하기 전에는 모델 지능을 재는 벤치마크가 아니라 **제어기 불변식을 검증하는 일곱 가지 고장 회귀 시험**부터 먼저 준비한다. 한 번에 딱 하나의 고장만 넣고 에이전트 말투가 아닌 상태·이벤트·영수증 판정 기준을 적는다.

|실험|주입|통과 oracle|실패가 의미하는 것|
|---|---|---|---|
|incomplete call|tool JSON 뒤 length 종료|dispatch 없음, fence event 있음|parse와 completion을 혼동|
|early EOF retry|`response.completed` 전 socket close|같은 request의 bounded retry|새 turn 생성 또는 무한 loop|
|cancel before admission|approval/gate에서 cancel|handler start 없음|cancel race가 admission을 뚫음|
|cancel after apply|receiver apply 뒤 response 유실|receipt lookup으로 Unknown 해소|cancel=rollback 오판|
|parallel reorder|2번 call을 1번보다 빨리 끝냄|transcript ordinal 유지|scheduler timing이 prompt를 바꿈|
|stale policy cache|allow cache 뒤 policy revoke|effect-time deny|cache가 authority를 우회|
|child conflict|서로 다른 revision의 edit 반환|join이 conflict/unknown|자연어 합의로 잘못 merge|

```bash
# 저장소 루트에서: 현재 책의 실행 경계 회귀 묶음
python3 research/agents/fixtures/run_volume3_labs.py

# 새 loop 구현을 읽을 때의 최소 source 고정 절차
export LOOP_REPO="$(pwd)/framework-under-review"
git -C "$LOOP_REPO" rev-parse HEAD
rg -n "run_sampling|try_run_sampling|retry|cancel|reduce|dispatch|receipt" "$LOOP_REPO"
```

첫 번째 명령 통과는 이 책 저장소에 담긴 로컬 실험 모음의 계약을 검증한 결과다. 특정 외부 프레임워크의 모든 클라우드 배포와 원격 수신자를 보증한다는 뜻으로 넓히지 않는다. 두 번째 검색 명령 역시 함수 후보를 좁히는 출발점일 뿐이므로 반드시 호출자 → 상태 기록 → 외부 효과 → 대조 경로를 눈으로 끝까지 따라가 확인한다.

## 42.9 설계 체크리스트

새로 짠 에이전트 루프의 코드 리뷰 자리에서 아래 열 가지 질문에 각각 정확한 파일 줄 번호와 테스트 기준으로 답할 수 있는지 점검해 보자.

- [ ] 한 턴이 열릴 때 대화 이력, 도구 스키마, 보안 정책의 스냅샷 신분을 고정해 남기는가?
- [ ] 모델 스트림의 조기 끊김(`EOF`), 정상 완료(`completed`), 취소(`cancel`), 길이 초과(`length`)를 서로 다른 종료 상태로 구분해 보존하는가?
- [ ] 중간에 잘리거나 미완성된 도구 제안서가 처리기에 절대 닿지 못하게 막는 차단막(`fence`)이 있는가?
- [ ] 통신 재시도 예산은 논리 요청에 묶고, 외부 효과 재시도는 수신자 열쇠·영수증 조회와 분리했는가?
- [ ] 모델 텍스트 응답 완료와 비동기 도구 작업 완료를 별개의 상태로 다루는가?
- [ ] 병렬 도구 실행의 시작·완료·합산 순서와 공유 자원 충돌 규칙이 명시되어 있는가?
- [ ] 취소 요청 접수, 로컬 대기 중단, 수신자 판정, 사후 대조를 각각 따로 기록하는가?
- [ ] 캐시 열쇠에 테넌트·버전·만료·인자 지문이 들어 있고 효과 발사 직전에 권한을 다시 검사하는가?
- [ ] 하위 에이전트가 건드릴 수 있는 범위, 비용 예산, 결과 채택 승인 주체가 분리되어 있는가?
- [ ] 실행 후 결과 필터(`postflight`)가 이미 벌어진 외부 효과를 되돌려 준다고 착각하지 않는가?

잘 빚어진 루프는 언어 모델에게 “제발 더 깊고 신중하게 생각해 줘”라고 기도하지 않는다. 대신 **제안·행동·관측·판정 네 마디를 각각 필요한 공학적 강도로 단단히 붙들어 맨다.** 이 골격이 서 있으면 루프를 여러 바퀴 더 돌리더라도 “토큰만 하염없이 더 태웠다”가 아니라 “이번 바퀴로 어떤 불확실성을 한 계단 더 걷어 냈는가”로 모든 비용을 투명하게 설명할 수 있다. 이 골격이 빠진 자율성은 그저 반복 횟수만 늘려 사고를 더 늦게, 더 크게 발견하게 만들 뿐이다.

## 42.9 이 장이 보장하지 않는 것

이 장에서 따라간 함수 경계들은 모두 명시된 고정 커밋 버전의 로컬 실행 계약이다. Codex의 재시도 분류기가 세상의 모든 API 공급자와 모든 에러 종류에서 완벽히 안전하다는 뜻이 아니며, `pi-agent`의 잘린 호출 차단막이 하위 수신자의 중복 제거 기능까지 대신 만들어 준다는 뜻도 아니다. 취소 토큰이 처리기 인자로 넘어간다는 사실은 협조적 신호 전달의 증거일 뿐 운영체제 프로세스 강제 종료나 원격 롤백의 보증서가 아니다. Claude Code 공개 저장소는 명령·훅·설정 표면까지만 보여 주며 코어 스케줄러 내부는 미확인(`Unknown`)으로 남는다. 이 장의 불변식들은 루프 코드를 검토할 때 반드시 두드려 보아야 할 점검 목록이지, 확인을 건너뛰어도 좋다는 면제부가 아니다.

### 원전

1. [Codex `run_turn`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L155-L232)
2. [Codex `run_sampling_request`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1361-L1461), [`try_run_sampling_request`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L2206-L2806)
3. [Codex stream event loop와 item dispatch](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L2280-L2423), [`drain_in_flight`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L2774-L2780)
4. [Codex retryable 판정](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/protocol/src/error.rs#L371-L406), [retry delay/budget policy](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/responses_retry.rs#L44-L129)
5. [Codex tool router](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/router.rs#L245-L346), [tool registry dispatch](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/registry.rs#L493-L772)
6. [Codex parallel cancellation tests](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/parallel.rs#L419-L675)
7. [pi-agent truncated-call fence](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L220-L240), [ordered tool reduction](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L409-L553)
8. [Claude Code Ralph Wiggum public plugin](https://github.com/anthropics/claude-code/tree/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/plugins/ralph-wiggum)

## 더 읽을 것

- [2장 — ReAct를 상태 기계로 읽기](./02-react-state-machine.md)
- [8장 — 모델 요청 재시도](./08-model-request-retry.md)
- [9장 — stream reduction](./09-stream-reduction.md)
- [13장 — logical call과 external effect](./13-logical-call-effect.md)
- [14장 — 병렬 speculation](./14-parallel-speculation.md)
- [15장 — parent/child 위임](./15-delegation-parent-child.md)
- [27장 — interrupt, steer, resume](./27-interrupt-steer-resume.md)
- [32장 — trace·metric·log·receipt](./32-trace-metric-log-receipt.md)
- [40장 — crash recovery 배포 실습](./40-crash-recovery-deployment-lab.md)
- [41장 — 새 framework 해부법](./41-new-framework-autopsy.md)
