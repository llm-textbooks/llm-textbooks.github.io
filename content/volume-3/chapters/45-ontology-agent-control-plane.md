# 45장. 온톨로지를 에이전트의 제어면으로 쓰는 법

> **이 장의 킥** — 온톨로지를 에이전트에 붙이는 진짜 목적은 “관련 문서를 더 많이 찾아 프롬프트에 넣어 주는 거대 백과사전”을 만드는 데 있지 않다. 지식·출처 근거·권한 정책·실행 상태 네 개의 그래프를 분리하고 세대 번호와 시간 유효성을 맞물려 놓아, **근거가 부족하거나 시효가 지난 후보가 실제 외부 행동으로 넘어가는 순간을 기계가 문전에서 붙잡아 세우는 제어면(`control plane`)**을 세우는 데 있다.
>
> - **왜 읽는가:** 벡터 유사도 점수(`0.91`)가 높다는 이유 하나로 동명이인 고객의 주문을 집어 들고, 이번 주에 취소로 정정된 지난달 결제 문서를 인용하며, 아침 교대 때 회수된 상담원 권한으로 환불을 실행해 버리는 복합 사고를 원천 차단해 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 3권 전체를 관통한 상태·권한·시간·출처·영수증 계약을 지식 그래프와 온톨로지 제어면 하나로 집대성하고, 열린 세계(`open-world`) 부정 질의와 세대 어긋남(`GENERATION_SKEW`) 방어 규칙을 설계할 때 정독한다 · **건너뛰어도 될 때** — 네 그래프 분리 원리가 이미 익숙하고 당장 사내 시스템에 적용할 최소 도입 순서와 여섯 가지 회귀 반례만 빠르게 챙기고 싶다면 45.8절과 45.10절부터 바로 읽어도 좋다.

“에이전트에 온톨로지(`ontology`)를 연결한다”는 말을 들으면 사람들은 흔히 “지식 그래프에서 관련 배경지식을 찾아 프롬프트에 더 풍부하게 넣어 주는 기술”을 떠올린다. 하지만 그것은 온톨로지의 가장 얕은 쓰임새일 뿐이다. 실제로 돈을 보내고 데이터를 바꾸는 실행형 에이전트 앞에는 훨씬 날카롭고 좁은 다섯 가지 질문이 버티고 서 있다.

고객 환불 한 건을 처리하는 장면을 보자.
첫째, 상담원이 말한 “방금 그 고객”은 고객 관리 시스템(`CRM`)의 정확히 몇 번 계정인가?
둘째, 그 주문이 결제 완료되었다는 기록은 오늘 이 시각에도 여전히 유효한 사실인가?
셋째, 이 상담원은 10초 전에 주문서를 열람할 자격이 있었는데 지금 환불 버튼을 실행할 자격도 살아 있는가?
넷째, 시간 초과 뒤에 다시 날아간 호출은 아까 그 환불의 재시도인가, 두 번째 중복 환불인가?
다섯째, 에이전트가 말한 “환불 처리했습니다”라는 문장은 어떤 수신자 영수증으로 참·거짓을 가릴 수 있는가?

온톨로지의 진짜 자리는 언어 모델을 대신해 글을 짓는 자리가 아니라, **바로 이 다섯 질문에 기계가 빈틈없는 타입과 논리로 답하게 만드는 제어면(`control plane`)** 자리다.

> 선수 지식: [22장](./22-vector-limits.md)의 검색 후보와 정답의 구분, [23장](./23-graph-reasoner-temporal.md)의 열린 세계 가정과 시간 유효 범위, [13장](./13-logical-call-effect.md)의 외부 효과 신분 체계를 함께 떠올리면 3권 전체의 퍼즐이 하나로 맞춰진다.

따라서 이 장에서 다루는 온톨로지는 벡터 검색을 없애고 대체하는 경쟁자가 아니다. 벡터 검색이 빠르게 건져 올린 후보들 가운데 **근거가 비어 있거나 권한·시효가 어긋난 후보가 실제 외부 실행으로 넘어가는 찰나를 기계적으로 붙잡아 세우는 검문소**다. 제대로 붙잡아 세우려면 백화점 상품 안내 책자(무엇을 아는가: **지식**), 몇 페이지에서 읽었는지 적은 출처 메모(어디서 읽었는가: **근거**), 오늘 근무자의 환불 한도 출입증(누가 할 수 있는가: **정책**), 그리고 카드사 취소 전표 대장(실제로 무슨 일이 벌어졌는가: **실행 상태**) 네 가지를 각각 서로 다른 타입으로 갈라놓아야 한다. 이 네 장부를 한 공책에 뒤섞어 적는 순간 “내용이 관련 있다”는 사실이 “실행해도 허용된다”는 허가증으로 조용히 둔갑해 버린다.

## 45.0 실패 장면: 어제의 허가로 오늘의 환불을 실행하다

실제 복합 실패 장면을 하나 보자. 상담원이 채팅창에 “이 고객 환불해 줘”라고 입력한다. 에이전트는 벡터 검색으로 유사도 `0.91`짜리 주문 문서를 멋지게 찾아내고, 문서 속 “결제 완료” 문장을 정확히 인용한 뒤, 환불 도구를 호출해 “환불 처리를 완료했습니다”라고 매끄럽게 답한다. 겉으로 보면 근거 문서도 있고 출처 인용도 달린 모범 답변처럼 보인다.

그런데 뚜껑을 열어 보니 세 군데가 동시에 틀려 있었다!
첫째, 검색기가 찾아온 문서는 글자만 비슷한 **동명이인** 다른 고객의 주문서였다.
둘째, 인용한 “결제 완료” 문장은 지난달에는 사실이었지만 **이번 주 월요일에 주문 취소로 이미 정정된 과거 기록**이었다.
셋째, 요청한 상담원의 환불 실행 권한은 **오늘 아침 근무 교대 때 회수**되었는데, 시스템이 검색 단계의 문서 열람 허용을 환불 실행 허가로 그대로 돌려 썼다.

이 세 가지 사고 가운데 어느 하나도 언어 모델이 한국어 문장을 이상하게 지어내서 터진 사고가 아니다. 개체를 하나로 확정하는 일(`entity resolution`), 사실의 유효 시점을 따지는 일(`valid time`), 실행 직전에 권한을 다시 묻는 일(`effect-time recheck`) 세 가지가 모두 ‘벡터 유사도 0.91’이라는 숫자 하나에 납작하게 눌려 생략되었기 때문에 터진 구조적 사고다.

```mermaid
flowchart LR
  Q["환불해 줘"] --> V[vector 후보: score 0.91]
  V -->|점수 하나로 통과| X[환불 실행]
  X --> F1[동명이인 주문<br/>entity 미판정]
  X --> F2[취소로 정정된 결제<br/>valid time 미검사]
  X --> F3[교대 때 회수된 권한<br/>effect-time recheck 생략]
  V -.->|제어면이 요구하는 경로| E[entity resolution]
  E -.-> T[valid/recorded time gate]
  T -.-> A[effect-time authorization]
  A -.-> C[commit + receipt]
```

## 45.1 네 그래프를 한 덩어리로 만들지 않는다

에이전트가 읽는 상품 카탈로그 정보나 에이전트가 방금 실행한 결제 영수증이나 둘 다 그래프 데이터베이스의 `(주어, 서술어, 목적어)` 삼중항(`triple`) 형식으로 적을 수는 있다. 하지만 적는 문법이 같다고 해서 의미의 층위까지 같은 것은 결코 아니다. 안전한 온톨로지 제어면은 최소한 아래 네 층의 그래프를 엄격히 분리해 다룬다.

|그래프|핵심 개체|답하는 질문|대표적인 오독|
|---|---|---|---|
|지식·검색|`Entity`, `Claim`, `Relation`, `SourceSpan`|무엇과 무엇이 관련되는가|관련 edge를 최신 사실로 간주|
|근거·provenance|`Evidence`, `SourceRevision`, `ExtractionActivity`|누가 어느 원문 revision에서 무엇을 얻었는가|인용이 있다는 이유로 참이라 간주|
|실행·효과|`AgentRun`, `StateRevision`, `LogicalToolCall`, `Attempt`, `Effect`, `Receipt`|무엇을 시도했고 외부 세계에는 무엇이 commit됐는가|tool result를 실제 effect receipt로 간주|
|정책·capability|`Principal`, `Capability`, `PolicyDecision`, `Consent`, `Scope`|누가 언제 무엇을 볼 수 있고 실행할 수 있는가|검색 시점의 허용을 실행 시점 권한으로 재사용|

```mermaid
flowchart LR
  R[request + principal + as-of] --> S[scope 고정]
  S --> V[lexical / vector 후보]
  V --> E[entity resolution]
  E --> G[graph join + temporal gate]
  G --> P[provenance closure]
  P --> C[plan preconditions + capability]
  C --> A[effect-time authorization]
  A --> X[tool execution]
  X --> T[receipt + state revision]
  T --> Q[postcondition / evaluation]
```

이 긴 파이프라인에서 벡터 검색은 맨 앞단에서 가능성이 있는 재료들을 넓게 건져 올리는 **후보 생성기**다. 코사인 거리가 가깝다는 사실은 “객관적 진실이다”, “지금도 유효한 최신 정보다”, “이 고객사에게 열람이 허락되었다”, “도구 실행 권한이 있다”라는 네 문장 중 어느 하나도 증명하지 못한다. 근사 탐색(`ANN`)을 전수 탐색(`exact kNN`)으로 바꾼다 해도 근사 오차만 사라질 뿐 동명이인 연결 오류, 시효 만료, 접근 권한, 출처 누락, 논리 조건 조합 문제는 고스란히 남는다([22장](./22-vector-limits.md)과 [23장](./23-graph-reasoner-temporal.md)에서 다룬 후보 축소 원리를 이제 외부 효과 직전의 최종 관문으로 연결하는 것이다).

## 45.2 실행 결론에는 검색 점수보다 긴 identity가 필요하다

운영 현장에서 참고한 문서 번호(`document_id`) 달랑 하나만 로그에 남겨 두어서는 한 시간 뒤에도 왜 그 환불이 승인되었는지 똑같이 재현할 수 없다. 문서는 수시로 개정되고, 권한은 회수되며, 지식 그래프와 벡터 색인은 서로 다른 시각에 빌드되어 배포되기 때문이다. 따라서 [42장](./42-loop-engineering.md)에서 고정한 실행 신분증(`run_id`, `turn_id`, `logical_call_id`, `attempt_id`, `receipt`) 위에 온톨로지 제어면의 **지식·시간·출처·권한 좌표**를 포개어 아래와 같은 완전한 판정 신분 묶음을 만든다(뒤쪽 절반인 세대 번호·시간·원본 해시가 바로 이 장이 완성하는 좌표다).

```text
(run_id, turn_id, branch_id, state_revision,
 logical_call_id, attempt_id, principal, tenant,
 policy_generation, graph_generation, vector_generation,
 valid_time, recorded_time, tool_id, tool_version,
 idempotency_key, source_revision, source_span_hash)
```

여기서도 논리 호출(`LogicalToolCall`)과 개별 시도(`Attempt`)의 분리는 필수다. 시간 초과 뒤의 통신 재시도나 병렬 헤징(`speculative hedge`)은 여러 번의 `Attempt`를 만들지만 고객 계좌에 찍히는 환불 효과는 단 하나여야 한다. 거꾸로 도구 이름과 금액 인자가 우연히 똑같더라도 고객이 두 건의 주문을 각각 환불해 달라고 두 번 명시적으로 요청했다면 논리 호출은 엄연히 두 개여야 한다. 인자 문자열 해시만으로 무작정 합쳐 버리면 고객의 정당한 두 번째 환불 요청까지 증발해 버린다.

검색 경로를 통해 올라온 대상 `d`에 대해 세대 `g`에서 외부 효과를 허락하는 최종 검문식(`admit`)을 의사 코드로 적어 보면 일곱 개의 조건이 한눈에 맞물린다(첫 줄의 `candidate`는 후보의 출신 세대를 고정할 뿐 승인 근거가 아니며, 사용자가 고유 번호로 직접 지목한 대상 역시 그에 맞는 출처 확인 술어로 똑같은 관문을 거친다).

```text
admit(effect, d, g) =
  candidate(d, vector_generation=g)
  AND authorized(principal, action, d,
                 policy_generation=g, at=commit_time)
  AND valid_at(d, requested_time, graph_generation=g)
  AND provenance_closed(d, source_revision, source_span_hash)
  AND preconditions_hold(state_revision)
  AND inventory_complete_if_negative(g)
  AND idempotency_reservation(logical_call_id)
```

일곱 조건 중 하나라도 명백한 거짓(`FALSE`)이면 즉시 거부한다. 더 중요한 규칙은 **자료가 비어 있거나 목록 완전성·세대 일치가 확인되지 않을 때 억지로 거짓이나 참으로 꾸미지 않고 `UNKNOWN`(보류)으로 문을 닫는 것**이다. 언어 모델이 매끄러운 추론 문장으로 빈칸을 그럴듯하게 메웠다는 이유로 실행 관문을 열어 주어서는 절대 안 된다.

## 45.3 loop의 어디에 연결하는가

매 대화 턴마다 온톨로지 저장소에 질의를 한 번 던지는 것만으로는 제어면이 되지 못한다. 에이전트 루프 안에서 판단의 성격이 바뀌는 **네 군데의 고비**마다 각기 다른 검문을 걸어야 한다.

### 45.3.1 context 조립 전: identity와 노출 범위

사용자가 대화에서 부른 “그 고객”, 검색 문서에 적힌 `customer`, CRM 도구가 요구하는 `account`가 진짜로 같은 한 사람(실체)을 가리키는지 개체 해석기(`resolver`) 버전과 함께 먼저 판정한다. 동명이인이 있거나 별칭 연결 확신도가 낮으면 어림짐작으로 돌진하는 대신 25장에서 배운 구체화 질문(`clarification`) 가지로 꺾는다. 이때 테넌트와 호출자 권한 범위는 검색이 끝난 뒤 결과지를 가리는 장식이 아니라, 애초에 검색할 모집단(`universe`) 자체를 잠그는 사전 입력이어야 한다.

### 45.3.2 계획 직후: 선행 조건을 typed edge로 만든다

계획 단계에서도 `"고객에게 환불한다"`라는 자연어 줄글만 달랑 저장하지 않고, 실행에 필요한 선행 조건들을 타입이 살아 있는 그래프 간선(`typed edge`)으로 박아 둔다.

```text
PlanStep(refund)
  requiresFact          Order.paid
  requiresCapability    refund:create
  requiresConsent       UserConsent(current)
  requiresStateRevision order:r17
  producesEffect        RefundIntent
```

각 선행 조건 검사는 `TRUE`, `FALSE`, `UNKNOWN` 셋 중 하나를 돌려준다. 여기서 `UNKNOWN`은 막다른 에러가 아니라 다음 루프 행동을 깔끔하게 정해 주는 나침반이다. 무엇이 `UNKNOWN`인지에 따라 추가 문서 조회, 사용자 되묻기, 사람 검토자 호출, 안전 정지 중 정확한 길을 고른다.

### 45.3.3 도구 실행 직전: 권한을 다시 판정한다

10초 전 검색 단계에서 주문서를 읽을 수 있었다고 해서 지금 환불 돈을 쏠 권한까지 자동 보장되지는 않는다. 그 10초 사이에 근무 교대로 권한이 회수되었을 수도 있고 옆 상담원이 먼저 환불해 주문 상태 버전(`order:r17 → r18`)이 올라갔을 수도 있다. 따라서 도구 발사 직전 검문(`tool preflight`)에서 권한 증표, 정책 세대 번호, 사용자 동의, 현재 상태 버전, 중복 방지 예약을 반드시 다시 확인한다.

42장과 44장에서 읽은 `pi-agent`의 공개 루프 코드를 보면 이 검문소를 끼워 넣을 자리가 손에 잡힐 듯 선명하다. 고정 커밋 `853a80d26c90a14c1886f0ebb8ffaae133ca2185`의 `agent-loop.ts`에서는 도구 찾기 → 인자 검증 → `beforeToolCall` 훅 → 차단 및 중단 확인이 실제 도구 함수 실행보다 정확히 앞줄에 서 있다([source](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L598-L666)). 이 코드는 온톨로지 권한 엔진이 기본 내장되어 있다는 뜻이 아니라, 호스트 애플리케이션이 정책 어댑터와 세대 울타리(`generation fence`)를 꽂아 넣을 정확한 배선 위치를 보여 준다.

### 45.3.4 실행 직후: observation이 아니라 receipt를 연결한다

사후 훅(`afterToolCall`)에 성공 텍스트가 넘어왔다는 로컬 관찰과 외부 수신자가 실제로 커밋했다는 사실은 끝까지 구별한다. 수신자 영수증에는 수신자 쪽 자원 번호, 확정된 버전, 중복 방지 열쇠, 확정 시각, 작업 지문이 담겨야 하며, 상태 합산기는 이를 받아 `효과 의도(EffectIntent) → 시도(Attempt) → 영수증(Receipt) → 새 상태 버전(StateRevision)` 사슬을 완결하거나 영수증이 없을 경우 `UNKNOWN_EFFECT`로 정직하게 남겨 둔다.

## 45.4 Open Ontologies가 제공하는 것과 제공하지 않는 것

43장에서도 인용한 오픈소스 Open Ontologies(고정 커밋 `d423869aa071afebf0806e7e79e724be5fe81ac6`)는 이러한 하이브리드 제어면의 부품들을 실제 러스트 코드로 관찰하기 좋은 구현체다. 다만 41장의 맹검 원칙대로 개별 라이브러리가 해 주는 일과 운영자가 바깥에서 직접 닫아야 할 경계를 정확히 가려 읽어야 한다.

|구현 경로|관측되는 동작|운영자가 별도로 닫아야 할 경계|
|---|---|---|
|[`src/graph.rs#L61-L130`](https://github.com/fabio-rovai/open-ontologies/blob/d423869aa071afebf0806e7e79e724be5fe81ac6/src/graph.rs#L61-L130)|in-memory Oxigraph store 또는 RocksDB 기반 persistent store, Turtle 전체 parse 뒤 insert|persistent directory가 multi-writer transaction·복제를 보장하지 않음|
|[`src/vecstore.rs#L322-L424`](https://github.com/fabio-rovai/open-ontologies/blob/d423869aa071afebf0806e7e79e724be5fe81ac6/src/vecstore.rs#L322-L424)|exact, HNSW, Poincaré/product score 후보화|score는 진실·권한·시간 유효성 판정이 아님|
|[`src/shacl.rs`](https://github.com/fabio-rovai/open-ontologies/blob/d423869aa071afebf0806e7e79e724be5fe81ac6/src/shacl.rs)|선언한 shape의 constraint 검사|선언하지 않은 정책·사실성·완전성을 보장하지 않음|
|[`src/temporal.rs#L1866-L1942`](https://github.com/fabio-rovai/open-ontologies/blob/d423869aa071afebf0806e7e79e724be5fe81ac6/src/temporal.rs#L1866-L1942)|valid/recorded time 기반 named graph scope|현재 projection과 과거 질의의 generation 정합성은 호출자가 고정|
|[`src/plugins.rs#L132-L215`](https://github.com/fabio-rovai/open-ontologies/blob/d423869aa071afebf0806e7e79e724be5fe81ac6/src/plugins.rs#L132-L215)|fresh WASM instance, fuel, 제한된 ABI/return|plugin isolation이 state persistence나 business authorization을 뜻하지 않음|

첫째 줄을 보자. Turtle 로더가 문서 전체를 끝까지 구문 분석한 뒤에야 그래프에 집어넣는 구조는 깨진 파일이 절반만 적재되는 사고를 막아 주지만, **그래프 저장소 갱신과 옆에 있는 벡터 색인 교체를 하나의 원자적 트랜잭션으로 묶어 주지는 않는다.** 그렇기 때문에 질의를 던질 때 두 저장소의 세대 번호가 똑같이 `g`로 맞물려 있는지 호출자가 직접 대조해야 한다.

```text
vector_hit(d, g)
AND graph_allow(d, g)
AND inventory_complete(g)
AND requested_generation = g
```

만약 `doc-1`이라는 문서를 아직 갱신 전인 1세대 벡터 색인(`g1`)에서 찾아내고 권한은 새로 바뀐 2세대 그래프(`g2`)에 물어 허용 판정을 내린다면, 현실에 단 한 순간도 존재한 적 없는 누더기 혼합 스냅샷 위에서 결정을 내리는 셈이 된다. 두 세대 번호가 어긋나 있을 때 택할 유일하게 안전한 길은 같은 세대로 다시 맞추어 조회하거나 **세대 어긋남(`GENERATION_SKEW`)** 상태로 보류하는 것이다.

## 45.5 부정 질의는 데이터 완전성 계약을 요구한다

33장과 39장에서 다룬 닫힌 세계 완전성 규칙이 그래프 질의 언어인 SPARQL에서 어떻게 작동하는지 보자. SPARQL로 `NOT EXISTS`(조건에 맞는 데이터가 존재하지 않음) 질의를 던져 결과가 텅 비어 나왔다고 해서 곧바로 “이 소프트웨어에는 금지된 외부 의존성이 하나도 없다!”고 결론 내리면 큰코다친다. 웹 온톨로지 표준(RDF)의 기본 철학인 **열린 세계 가정(`open-world assumption`)**에서는 “장부에 아직 적히지 않았다”와 “현실 세계에 존재하지 않는다”가 완전히 다른 말이기 때문이다. 창고의 절반만 재고 조사를 마친 상태에서 불량품 기록이 안 보인다고 ‘불량 제로’ 도장을 찍을 수 없는 것과 같다.

제한된 범위 안에서 안전하게 ‘없음(`false`)’이라는 닫힌 세계 결론을 내리려면 반드시 아래 다섯 가지 완전성 메타데이터가 그래프에 먼저 선언되어 있어야 한다.

- 어느 자산 책임자(`inventory owner`)가 어느 범위를 전수 등록 완료라고 보증했는가
- 조사 대상 기간(`coverage window`)과 데이터 수집 수위표(`ingestion watermark`)는 어디까지인가
- 정확히 어떤 관계 술어(`predicate`)와 어느 테넌트에 한해서만 완전한가
- 원본 버전과 그래프 세대 번호는 무엇인가
- 그 이후 대체(`supersession`)나 삭제 묘비(`tombstone`)가 빠짐없이 반영되었는가

이 다섯 가지 보증서가 없다면 빈 검색 결과의 정직한 이름은 `NOT_FOUND`(없음 확정)가 아니라 **`UNKNOWN`(아직 모름)**이어야 한다. “충돌하는 경쟁 라이브러리 없음”, “미승인 외부 의존성 없음”, “이 고객에게 중복 가입된 다른 계정 없음”처럼 ‘없음’을 근거로 위험 행동을 허가하는 부정 결론일수록 이 철칙을 목숨처럼 지켜야 한다.

그래프 모양 검사 표준인 **SHACL** 역시 똑같은 한계를 지닌다. 이력서 서식 검사기가 “이름 칸과 전화번호 칸이 양식대로 빠짐없이 적혀 있음(`conforms=true`)”이라고 초록불을 켰다고 해서 그 이력서에 적힌 경력이 진짜 사실이라는 보증은 되지 못한다. SHACL 통과는 오직 내가 선언해 둔 모양(`shape`)과 대상 노드 범위 안에서 구조 제약을 어기지 않았다는 뜻일 뿐, 모양 규칙에 적지 않은 술어나 시효 만료, 원본 사실 여부까지 검증했다는 만능 증명서가 아니다.

## 45.6 memory를 사실 저장소 하나로 만들지 않는다

에이전트의 ‘기억(`memory`)’이라는 한 단어 속에도 수명과 신뢰 등급이 전혀 다른 다섯 종류의 데이터가 섞여 산다.

|memory class|예|필요한 관계|action 근거 자격|
|---|---|---|---|
|turn working state|현재 tool call의 partial argument|run/turn/branch, expiry|그 turn 안에서도 terminal fence 필요|
|episodic observation|지난 실행의 결과 문자열|attempt, observed-at|receipt 없이는 외부 commit 근거 아님|
|model summary|compaction 요약|producer model, source message range|원문 provenance를 대신하지 못함|
|durable preference|사용자 언어 선호|principal, consent, retention|민감 행동 권한으로 확대 금지|
|source-grounded fact|계약 만료일|source revision/span, valid time|policy와 freshness를 통과하면 사용 가능|

세 번째 줄인 **모델 요약문(`model summary`)**을 특히 조심하자. 예전 대화 압축 요약본 안에 “계약 만료일은 12월 말임”이라는 문장이 적혀 있다고 해서 그 문장이 지금도 참이라는 보장은 없다. 원본 계약서 문서 버전이 개정(`supersede`)되는 순간, 그 옛 원본에서 파생되어 나온 요약문 속 주장도 줄줄이 시효 만료(`stale`) 딱지가 붙어야 한다. 데이터 삭제 역시 벡터 DB에서 임베딩 한 줄만 지웠다고 끝나지 않는다. 지식 그래프 간선, 키워드 색인, 대화 요약본, 추적 로그 본문, 평가 표본, 하위 캐시에 이르기까지 **파생 계보 간선(`derivation edge`)을 끝까지 따라가며 삭제 표식(`tombstone`)을 전파**해야 진짜 삭제가 완성된다.

## 45.7 서브에이전트와 graph: branch 수가 근거 수는 아니다

찬성표 머릿수와 독립 근거 개수가 다르다는 원리는 [17장](./17-debate-vote-verifier.md)과 38장에서 세웠고, 합류 시점의 낡은 자식 격리는 [44장](./44-subagents-goals.md)에서 다루었다. 온톨로지 제어면은 여기에 결정적인 무기 하나를 더해 준다. 바로 그 독립성 판정을 사람의 눈대중이 아니라 **출처 계보 그래프(`provenance graph`)의 조상 접기 연산**으로 순식간에 자동 계산할 수 있다는 점이다! 세 명의 작업자 자식이 각자 다른 문장으로 보고서를 써 왔더라도 `derivedFrom`(파생 출처) 간선을 거슬러 올라갔을 때 똑같은 원본 문서 `SourceRevision S7` 한 뿌리에서 만났다면, 그래프 엔진은 공통 조상을 하나로 접어 실질 독립 근거 수를 즉시 `1`로 판정한다.

```mermaid
flowchart TD
  S[SourceRevision S7] --> C1[Candidate A]
  S --> C2[Candidate B]
  C1 --> W1[Worker 1 answer]
  C2 --> W2[Worker 2 answer]
  W1 --> J[Verifier]
  W2 --> J
  J -->|두 표가 아니라 하나의 공통 근거|D[Decision]
```

하위 에이전트 실행 노드마다 `parent_run_id`, 분기 출발 상태 버전, 정책·그래프·벡터 세대 번호, 위임 범위, 예산, 기대 결과물 타입을 간선으로 매달아 두면, 합류(`join`) 시점에 그래프 질의만으로 다음 세 가지 치명적 위반을 단번에 걸러 낼 수 있다.

1. 부모가 위임해 준 권한 상한선(`delegated capability`)을 넘어선 외부 효과가 끼어 있는가?
2. 부모가 이미 취소 명령을 내린 논리 호출을 자식이 뒤늦게 커밋하지는 않았는가?
3. 검증기가 읽고 심사한 결과물과 수신자 영수증이 정확히 같은 시도(`attempt`)를 가리키고 있는가?

시효가 지난 자식이 모아 온 배경 설명은 참고 메모로 남길 수 있을지언정, 실제 외부 효과 확정은 수신자 쪽 조건부 갱신(`CAS`) 검문소에서 가차 없이 거절되어야 한다. 그래프에 `derivedFrom` 출처 간선이 예쁘게 연결되어 있다는 사실이 곧 상태 병합 허가권은 아니다.

## 45.8 실전 반례 여섯 개

온톨로지 제어면을 배포하기 전에 반드시 자동화 테스트로 박아 두어야 할 여섯 개의 결정적 반례다(저장소의 `labs/volume-3/execution-control` 하네스가 실제로 검증하는 시나리오들이기도 하다).

### 반례 1: 검색 뒤 권한 철회

벡터 검색으로 후보 문서를 건져 올린 직후 사용자의 역할을 박탈(`revoke`)한다. 합격 기준은 검색 추적 기록은 남되, 커밋 직전 정책 검문에서 거절(`deny`)되고 수신자 영수증은 정확히 `0건`인 것이다. 검색 시점의 허용을 재사용해 통과시키면 실패다.

### 반례 2: g1 vector와 g2 graph

`doc-1`은 `g1`에서는 허용이었으나 최신 `g2`에서 거절로 바뀌었고, `doc-2`는 `g2`에서 허용인 표본을 만든다. 세대 울타리(`generation fence`)가 없으면 `g1` 벡터 색인에서 튀어나온 `doc-1`이 잘못 승격된다. 엄격한 제어면에서는 `doc-2`만 통과하거나 재색인 동기화를 기다리며 `GENERATION_SKEW`로 보류해야 한다.

### 반례 3: 빈 그래프의 `NOT EXISTS`

목록 완전성(`inventory completeness`)이 `false`인 빈 그래프에 부정 질의를 던졌을 때 결과는 반드시 `UNKNOWN`이어야 한다. 오직 책임자와 수위표가 선언되어 완전성이 `true`인 닫힌 표본에서만 부정 결론(`false`) 도장을 허락한다.

### 반례 4: crash 뒤 pending tool

외부 효과 준비(`prepare`) 직후 로컬 영수증 저장 전에 프로세스를 강제 종료한다. 재개 루프는 기존과 똑같은 `logical_call_id`와 중복 방지 예약 열쇠로 수신자를 먼저 조회해야 하며, 새 호출을 만들어 두 번 쓰기를 일으키면 즉시 불합격이다.

### 반례 5: 원문 교체 뒤 살아 있는 요약

원본 근거 사실과 대화 압축 요약문이 똑같은 주장을 담고 있게 만든 뒤 원본 문서 버전을 새 판본으로 교체(`supersede`)한다. 옛 원본에서 파생된 주장은 즉시 `stale`로 표시되어야 하며, 요약문에 남아 있는 옛 문장만 믿고 행동을 허가하면 실패다.

### 반례 6: SHACL green의 과대 해석

SHACL 모양 규칙에 정의되지 않은 엉뚱한 창작 술어를 그래프에 몰래 끼워 넣는다. SHACL 모양 검사는 `conforms=true`로 무사통과하더라도, 출처 계보 검증기(`provenance verifier`)가 원문 근거 없는 주장임을 잡아내어 거부해야 합격이다. 서식 통과와 사실 증명을 분리하는 핵심 시험이다.

## 45.9 운영 지표: 검색 품질만 보면 실패를 놓친다

|지표|세는 것|높거나 낮을 때 물을 질문|
|---|---|---|
|`entity_ambiguity_rate`|resolver가 단일 identity로 닫지 못한 비율|질문으로 돌렸는가, 임의 선택했는가|
|`generation_skew_rejects`|graph/vector/policy 세대 불일치 거부|배포 지연인가, fence가 제대로 작동한 것인가|
|`provenance_closure_rate`|claim→span→revision 경로가 닫힌 비율|인용 숫자와 독립적으로 측정했는가|
|`unknown_by_reason`|freshness·ACL·inventory·span 부족별 UNKNOWN|안전한 보류와 검색 장애를 구별했는가|
|`stale_branch_commit_rejects`|오래된 fork의 effect 차단|receiver CAS가 실제로 있었는가|
|`duplicate_effect_count`|하나의 logical call에서 중복 commit|retry와 hedge를 attempt로 분리했는가|
|`policy_recheck_latency`|effect-time authorization 비용|cache 최적화가 철회를 숨기지 않는가|
|`receipt_reconciliation_gap`|trace success와 receiver receipt 불일치|unknown effect queue가 소유자를 갖는가|

온톨로지 질의 지연을 아껴 보겠다고 권한 결정을 몇십 분씩 길게 캐시하면 그 시간만큼 권한 박탈의 사각지대가 넓어진다. 캐시 열쇠에는 주체·테넌트·자원·동작·정책 세대·관련 상태 버전을 모두 넣고, 실제 바깥 세상을 바꾸는 행동 앞에서는 어설픈 시간 `TTL` 대신 커밋 시점 세대 대조를 최우선으로 둔다. 이 여덟 지표 역시 [32장](./32-trace-metric-log-receipt.md)에서 세운 네 기록 분리 원칙 위에 서 있으며, 마지막 줄의 `receipt_reconciliation_gap`이 대시보드 추적 성공과 실제 수신자 영수증 사이의 괴리를 상시 감시한다.

## 45.10 도입 체크리스트와 순서

처음부터 회사 전체의 모든 업무 지식을 다 담는 거대한 만능 도메인 온톨로지를 설계하려 들면 프로젝트가 시작도 하기 전에 무게에 짓눌려 좌초한다. **실행 안전성을 지탱하는 가장 가늘고 단단한 척추(`spine`) 일곱 마디**부터 순서대로 세운다.

1. `Run – Turn – Branch – LogicalCall – Attempt – Receipt`로 이어지는 여섯 실행 신분증을 먼저 고정한다.
2. `Principal – Capability – PolicyDecision – Consent` 권한 사슬을 도구 발사 직전 검문소(`preflight`)에 직결한다.
3. 행동 근거가 되는 모든 주장에 `SourceRevision – SourceSpan` 해시 연결을 강제하고, 비어 있을 때 멈추는 `UNKNOWN` 상태를 정식 출구로 열어 둔다.
4. 그래프·벡터·정책 세 개의 세대 번호를 모든 질의와 추적 기록에 분리해 찍는다.
5. ‘없음’을 근거로 삼아야 하는 자산 목록에만 책임자가 서명한 명시적 완전성(`completeness`) 계약을 둔다.
6. 낡은 분기(`stale fork`), 검색 후 권한 철회, 추락 후 재시도, 세대 어긋남 네 가지를 매 커밋마다 도는 CI 회귀 시험으로 박제한다.
7. 이 일곱 척추가 흔들림 없이 돌아간 뒤에야 비로소 세부 업무 어휘(`domain vocabulary`)와 추론 규칙을 살로 붙여 넓혀 간다.

### 이 장이 보장하지 않는 것

타입이 매겨진 간선과 세대 울타리는 위험한 실행을 **문전에서 붙잡아 세울 검문소 자리**를 만들어 줄 뿐, 그 자리에 사람이 써 넣은 업무 규칙 자체가 현명하다고 대신 보증해 주지는 않는다. SHACL의 `conforms=true`는 선언된 모양 안에서만 참이고, SPARQL `NOT EXISTS`의 빈 결과는 자산 책임자가 완전성을 보증한 울타리 안에서만 ‘없음(`false`)’이 된다. Open Ontologies의 공개 코드는 그래프와 벡터 저장소의 깔끔한 경계를 보여 주지만 두 저장소의 동시 원자 교체를 대신 해결해 주지 않으며, 플러그인의 웹어셈블리(`WASM`) 샌드박스 격리는 업무 권한 심사와 전혀 다른 층위의 기술이다. 무엇보다 외부 수신자가 영수증을 발급해 주지 않는다면 이 장의 그 어떤 정교한 온톨로지 술어도 미확정(`UNKNOWN`)을 완료(`TRUE`)로 둔갑시킬 수 없다.

훌륭한 온톨로지는 세상의 모든 지식을 외우고 있는 거대한 백과사전이 아니다. **언어 모델이 무엇을 추측했고 시스템이 무엇을 검증했는지, 누가 무엇을 허락했고 외부 수신자가 무엇을 실제로 확정했는지, 그리고 내일 어느 원본 문서 한 줄이 정정되면 오늘 내린 결론을 정확히 되짚어 거두어들일 수 있는지를 끝까지 잃어버리지 않는 뼈대**다. 에이전트와 온톨로지가 제대로 맞물렸는지 판정하는 기준은 그래프에 노드가 몇억 개 들어 있느냐가 아니다. **불충분한 근거가 단 한 번이라도 실행 관문을 넘어가지 못하게 막아 서는가**, 바로 그 한 가지로 판가름 난다.

## 원전과 더 읽을거리

- [W3C SPARQL 1.1 Query Language](https://www.w3.org/TR/sparql11-query/): 그래프 조인, 속성 경로, `NOT EXISTS`의 공식 명세다. 질의 문법 자체가 데이터 완전성을 저절로 부여하지 않음을 함께 새겨 읽는다.
- [W3C SHACL](https://www.w3.org/TR/shacl/): 선언된 그래프 모양(`shape`)에 대한 구조 제약 검증 의미를 규정한다.
- [W3C PROV-O](https://www.w3.org/TR/prov-o/): 개체(`entity`), 활동(`activity`), 주체(`agent`) 사이의 출처 계보를 표현하는 표준 어휘의 출발점이다.
- [NIST SP 800-207, Zero Trust Architecture](https://csrc.nist.gov/pubs/sp/800/207/final): 네트워크 위치 기반의 암묵적 신뢰 대신 자원·행동마다 매번 정책을 다시 묻는 제로 트러스트 원칙의 배경이다.
- [HNSW, arXiv:1603.09320](https://arxiv.org/abs/1603.09320): 근사 최근접 이웃(`ANN`) 벡터 탐색의 속도와 재현율 맞교환 원리를 이해하기 위한 고전 원전이다.
- [ReAct, arXiv:2210.03629](https://arxiv.org/abs/2210.03629): 추론(`reasoning`)과 행동(`acting`)을 번갈아 수행하는 에이전트 상호작용의 출발점이나, 영구 외부 효과와 영수증 계약까지 증명하는 논문은 아니다.
- [Graph of Thoughts, arXiv:2308.09687](https://arxiv.org/abs/2308.09687): 그래프 형태의 사고 상태 확장을 보여 주지만, 이 장에서 다룬 출처 계보·권한 제어면 그래프와는 목적과 층위를 구별해 읽어야 한다.
