# 43장. 캐시 공학: 빠른 재사용과 오래된 결정을 같은 것으로 부르지 않는다

> **이 장의 킥** — 에이전트에서 캐시는 요금과 지연을 확 줄여 주는 효자인 동시에, 이미 철회된 옛 권한과 정정된 문서를 감쪽같이 되살려 내는 가장 조용한 오류 증폭기다. 프롬프트 앞부분·턴 연결 상태·도구 스키마·검색 후보·벡터와 그래프 색인·외부 효과 여섯 저장물을 가르고, **“무거운 계산과 후보는 캐시하되 권한 확인과 영수증 조회는 매번 새로 한다”**는 원칙을 지켜야 빠른 거짓말을 막을 수 있다.
>
> - **왜 읽는가:** `sha256(prompt)` 하나로 응답 캐시를 걸었다가 1분 전에 권한이 박탈된 직원에게 기밀 문서를 그대로 보여 주거나, 대화 요약 압축(`compaction`) 과정에서 미확정(`Unknown`) 배포 상태를 ‘완료’ 한 줄로 뭉개 버리는 캐시 사고를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 프롬프트 프리픽스 캐시 안정화, 조향 프로필(`livectl`)과 KV 캐시 열쇠 설계, 벡터 세대와 그래프 세대를 분리한 검색 후보 캐시, 동시 요청 합치기(`single-flight`)의 보안 경계가 궁금할 때 정독한다 · **건너뛰어도 될 때** — 캐시 열쇠와 세대 무효화 설계가 이미 잡혀 있고 장기 목표를 향해 하위 에이전트(`subagent`)들을 분기·합류·정산하는 구조가 급하다면 [44장](./44-subagents-goals.md)으로 넘어가도 좋다.

에이전트 시스템에서 캐시(`cache`)는 클라우드 청구서를 반 토막 내 주는 고마운 장치인 동시에, 가장 소리 없이 사고를 키우는 오류 증폭기다. 똑같은 질문을 2분 간격으로 두 번 받았다고 해서 아까 꺼내 둔 답을 그대로 다시 내주어도 된다는 법은 없다. 첫 질문 직후에 그 사용자의 열람 권한이 회수되었을 수도 있고, 호출할 도구의 필수 인자 스키마가 업데이트되었을 수도 있으며, 지식 그래프의 원본 근거가 정정되었을 수도 있기 때문이다. 그렇다고 겁을 먹고 매번 모든 것을 백지부터 새로 계산하면, 변하지도 않는 수천 토큰짜리 시스템 지시문과 도구 설명서를 매 턴 반복 전송하고, 똑같은 문서를 거듭 임베딩하며, 이미 끝난 무거운 조회를 되풀이하는 막대한 비용을 치러야 한다.

공항 출입국 심사대를 떠올리면 균형점이 선명해진다. 여권 사진을 판독하고 지문을 대조하는 무거운 계산은 사전 등록 기록을 재사용해 줄을 빨리 빼더라도, “이 승객이 오늘 아침 출국 금지 명단에 오르지 않았는가?”를 확인하는 최종 보안 조회까지 어제 기록으로 건너뛰어서는 절대 안 된다. 캐시 설계의 첫 질문 역시 “무엇을 메모리에 저장할까?”가 아니라 **“어떤 사실을 재사용해도 지금 이 순간 똑같은 의미를 유지하는가?”**여야 한다. 이 장은 프롬프트 앞부분(`prefix`), 모델 턴 상태, 스키마와 도구, 검색 후보, 벡터와 그래프 색인, 그리고 외부 효과라는 여섯 경계를 정밀하게 분해한다. 특히 맨 마지막인 외부 효과는 응답 캐시가 아니라 수신자의 중복 방지·영수증 계약으로 다루어야 한다. 이 구분을 놓치는 순간 `캐시 적중(cache hit)`을 `안전한 실행 완료`로 착각하게 된다.

> 선수 지식: [4장](./04-context-assembly.md)의 문맥 조립, [6장](./06-context-compaction.md)의 문맥 압축, [13장](./13-logical-call-effect.md)의 논리 호출과 영수증, [21장](./21-embedding-vector-search.md)–[24장](./24-hybrid-retrieval.md)의 검색 경계를 먼저 읽으면 이해가 한결 깊어진다.

## 43.1 먼저 분해한다: 여섯 저장물은 서로 다른 계약을 가진다

현장에서 뭉뚱그려 “캐시를 붙이자”고 말할 때, 그 말 속에는 사실 수명과 정답 기준이 전혀 다른 여섯 가지 저장물이 섞여 있다.

|저장물|재사용 단위|정답성의 기준|무효화의 주된 원인|잘못 재사용했을 때|
|---|---|---|---|---|
|prompt prefix|토큰의 공통 앞부분|동일한 요청 의미|instructions·tools·model 설정 변화|비용 절감 실패 또는 provider 오류|
|turn/model state|한 모델 turn의 연속 상태|동일한 live turn|turn 종료·연결 단절·입력 불일치|다른 turn의 문맥 혼합|
|schema/tool metadata|도구 설명·검증 규칙|호출 가능성|tool version·policy 변화|낡은 인수로 실행|
|retrieval result|후보/문서 조각|근거의 적합성·권한|source·ACL·index generation 변화|철회된 근거 노출|
|vector/graph index|근접 이웃·관계 경로|index/graph snapshot|embedding·graph generation 변화|새 지식을 못 보거나 잘못 연결|
|effect result|외부 변경의 결과|receiver의 durable receipt|receiver state·business rule|중복 결제·배포·메일|

표의 맨 마지막 줄을 특히 경계해야 한다. 배포 요청 `POST /deploy`가 돌려준 `HTTP 200` 응답 본문을 일반 웹 캐시처럼 메모리에 담아 두는 일은, 실제 배포가 정확히 한 번만 적용되었다는 증거가 전혀 되지 못한다. 외부 효과는 반드시 동일한 **`LogicalCallID`**와 중복 방지 열쇠로 수신자에 재조회하고 수신자가 발급한 영수증이나 사후 상태를 읽어야 한다. 이 장에서 말하는 캐시 적중(`cache hit`)은 어디까지나 **“무거운 중간 계산을 생략할 후보”**일 뿐, 바깥 세상에 대한 최종 판결문이 아니다.

```mermaid
flowchart TD
  Q[request] --> P[prompt-prefix reuse]
  P --> T[turn state: live turn only]
  T --> R[retrieval cache]
  R --> G[graph/vector generation check]
  G --> A[policy and tool admission]
  A --> X[tool attempt]
  X --> E[receiver receipt / reconciliation]
  P -. cost optimization .-> C[cache metrics]
  R -. candidate only .-> A
  E -. not a response cache .-> C
```

모든 에이전트 제품이 위 순서도와 똑같은 내부 배선을 갖는 것은 아니지만, **`검색 캐시(retrieval cache) → 실제 효과(effect)` 사이에 정책 및 도구 검문소(`policy and tool admission`)를 절대 생략해서는 안 된다**는 설계 대원칙만은 예외가 없다. 1분 전 검색할 때 허용되었던 문서가 지금 커밋 순간에도 여전히 허용되는지, 캐시된 도구 스키마가 지금도 유효한지를 실행 직전에 다시 확인해야 한다.

## 43.2 cache key는 해시 문자열이 아니라 의미 보존 서명이다

캐시 열쇠를 `sha256(prompt)` 하나로 달랑 만들면 구현은 5분 만에 끝나지만 실제 행동과 권한을 가르는 결정적 변수들을 다 놓치게 된다. 반대로 겁이 나서 테넌트, `RunID`, 현재 초 단위 시각까지 모조리 열쇠에 쑤셔 넣으면 적중률이 0%로 떨어져 캐시가 있으나 마나가 된다. 훌륭한 캐시 열쇠는 **재사용했을 때 결과의 의미와 자격을 바꾸는 변수는 빠짐없이 넣고**, `trace_id`처럼 결과와 무관한 관측용 꼬리표는 과감히 빼는 **의미 보존 서명**이다.

검색 후보 캐시 열쇠의 개념 모델을 예로 들어 보자(실제 필드 이름은 각 서비스 계약에 맞춘다).

```text
retrieval_key = H(
  canonical_query,
  tenant_id,
  principal_scope_digest,
  retrieval_policy_revision,
  embedding_model_revision,
  vector_index_generation,
  graph_generation,
  source_visibility_generation,
  ranking_configuration_digest
)
```

여기서 `principal_scope_digest`는 사용자의 원본 권한 목록(`ACL`)이나 이메일 주소를 캐시 저장소 열쇠에 날것으로 노출하지 않기 위해 표준화해 뽑은 안전 지문이다. 단, 두 요청의 범위 지문이 우연히 같다고 해서 두 사용자의 모든 권한이 영구히 동등하다는 뜻으로 오용해서는 안 된다. 권한 판정 자체를 캐시하려면 정책 엔진이 직접 관리하는 만료·철회 이벤트 기반의 전용 결정 캐시 계약이 따로 있어야 한다.

또한 **세대 번호(`generation`)는 단순 유효 시간(`TTL`)보다 훨씬 강력하고 정확한 무효화 축**이다. `5분 TTL`은 그저 “5분이 지나면 다시 물어보겠다”는 느슨한 시간 상한선일 뿐이다. 만약 기밀 문서가 삭제·정정되거나 퇴사자의 권한이 즉시 박탈되었는데 5분 TTL에만 기대고 있다면, 시스템은 꼬박 5분 동안 철회된 기밀을 합법적인 것처럼 내어 주게 된다. 반면 열쇠나 검증식에 `graph_generation=42`가 박혀 있으면 최신 세대가 `43`으로 올라가는 즉시 1초의 지체도 없이 옛 캐시를 빗나감(`miss`) 처리하거나 재검증 후보로 강등할 수 있다. 물론 사소한 데이터 한 줄 바뀔 때마다 전사 전역 세대 번호 하나를 통째로 올리면 모든 캐시가 한꺼번에 깨지는 무효화 폭풍이 일어난다. 따라서 테넌트별, 문서 모음별, 정책 영역별로 세대 번호를 계층화해 꼭 영향받은 구역만 정밀하게 갱신한다.

### 키의 두 층: 공유 가능한 것과 개인적인 것

언어 모델에게 보내는 프롬프트를 층위별로 썰어 보면 대개 세 토막으로 나뉜다.

```text
[stable: system instructions | tool schemas | public product policy]
[tenant/policy scoped: allowed corpus digest | feature flags]
[private: user request | retrieved evidence | ephemeral tool output]
```

잘 변하지 않는 공통 시스템 지시문과 도구 스키마는 맨 앞줄(`prefix`)에 차곡차곡 모으고, 고객사별 설정은 중간에, 매번 바뀌는 개인 질문과 검색 결과·현재 시각은 맨 뒷줄로 밀어 배치한다. 이렇게 줄을 세우면 추론 엔진의 **프롬프트 프리픽스 KV 캐시 적중률**이 극대화될 뿐 아니라 보안 경계도 한눈에 또렷해진다. 만약 적중률을 조금 더 높여 보겠다고 고객사 A가 검색해 온 전용 문서를 맨 앞 ‘공통 프리픽스’ 자리로 끌어올려 고객사 B와 캐시를 공유하려 든다면, 그것은 성능 최적화가 아니라 명백한 데이터 유출 사고다. 프리픽스 순서를 다듬는 일은 문장 배치를 예쁘게 하는 미용 작업이 아니라 **신분과 권한의 공유 범위를 물리적으로 가르는 설계**다.

### 모델을 고쳐 부르는 설정도 열쇠다

35장에서도 보았듯 오픈 가중치 모델을 자체 GPU 서버에서 직접 서빙할 때는 캐시 열쇠에 아주 중요한 축이 하나 더 추가된다. 요청마다 모델 내부 신경망 값에 방향 벡터를 더해 말투나 안전 성향을 실시간으로 조절하는 **조향 프로필(`steering profile`)**이다. 프롬프트 글자와 모델 가중치 이름이 토씨 하나 안 틀리고 똑같더라도, 적용된 조향 프로필이 다르면 조향된 층 뒤쪽부터 서버 메모리에 계산되어 쌓이는 KV 프리픽스 상태 숫자가 완전히 달라진다! 열쇠에서 조향 프로필을 빼먹으면 조향된 에이전트가 남긴 KV 캐시를 평범한 기본 에이전트가 그대로 이어받아 쓰는 조용한 오염이 일어난다. 에러 한 줄 안 나고 캐시 적중률 그래프만 높게 찍히니 더 무서운 버그다.

그렇다고 요청의 모든 옵션을 무턱대고 열쇠에 다 집어넣으면 적중률이 바닥을 친다. 무엇을 넣고 무엇을 뺄지는 옵션 이름이 아니라 **“그 옵션이 해당 캐시 저장물의 실제 값을 바꾸는가?”**로 판정한다. 그래서 똑같은 설정이라도 저장물이 ‘프리픽스 KV 상태’냐 ‘완성된 최종 텍스트 응답’이냐에 따라 정답이 정반대로 갈린다!

|설정|prefix 상태의 열쇠|완성된 응답 cache의 열쇠|까닭|
|---|---|---|---|
|활성 조향 프로필의 내용 요약|넣는다|넣는다|두 값을 모두 바꾼다|
|temperature, top_p, seed|뺀다|넣는다|prompt를 읽은 상태는 같고, 거기서 고르는 token만 달라진다|
|출력 길이 상한|뺀다|넣는다|답이 잘리는 자리를 바꾼다|
|읽기만 하는 감시 설정|뺄 수 있다|뺄 수 있다|값은 그대로다. 감시 결과가 차단이나 재시도로 이어지면 그 정책을 넣는다|
|trace ID|뺀다|뺀다|관측용이다|

두 번째 줄을 음미해 보자. 샘플링 온도(`temperature`)나 난수 시드(`seed`)는 프롬프트를 읽어들여 만든 KV 텐서 값 자체는 1비트도 바꾸지 않고 그 뒤 마지막 토큰 주사위를 굴릴 때만 쓰이므로, 프리픽스 KV 캐시 열쇠에서는 **빼야** 공유 효율이 살고 완성 응답 캐시 열쇠에는 **넣어야** 맞다. 또한 조향 프로필을 열쇠에 넣을 때는 `calm-v1` 같은 파일 이름이 아니라 **프로필 내용의 해시 요약**을 넣어야 한다. 이름은 그대로 둔 채 안쪽 벡터 숫자만 고쳤을 때 이름 열쇠는 옛날 KV 상태를 계속 내주기 때문이다. 아울러 프로필 해시를 넣었다고 고객사 격리가 저절로 되는 것도 아니므로, 같은 프로필을 쓰는 두 고객사 간 타이밍 추론까지 막아야 한다면 테넌트 축을 반드시 따로 섞는다(추론 엔진의 어느 코드 줄에 이 해시를 심고 어떻게 검증하는지는 [1권의 prefix sharing 장](/books/volume-1/chapters/35-prefix-sharing-hash-partial-block/) 마지막 절에서 수식과 함께 자세히 유도한다).

## 43.3 Codex 공개 코드에서 읽는 prefix와 turn-state의 경계

실제 프로덕션 코드가 이 경계를 어떻게 다루는지 고정 커밋 `0344625ccf4ae0ab6472c6c1e7b4ace6af14661e`의 Codex 러스트 소스로 확인해 보자. Codex는 모델 응답 요청에 `prompt_cache_key`를 실어 보낸다. [키 선택 코드](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/client.rs#L540-L552)를 보면 사용자가 지정한 덮어쓰기 값이 있으면 우선 쓰고, 없으면 내부 출처와 부모 스레드 ID를, 그마저 없으면 세션 ID를 바탕으로 흔들리지 않는 열쇠를 빚어 `build_responses_request`의 요청 속성으로 담아 보낸다([요청 조립 경로](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/client.rs#L1012-L1031)).

41장의 맹검 원칙대로 이 코드에서 확실히 말할 수 있는 사실은 **“클라이언트가 일관된 캐시 열쇠 문자열을 서버에 제시한다”**까지다. 서버 쪽에서 실제로 적중했는지, 서버 메모리에 몇 분간 머무는지, 어떤 알고리즘으로 밀려 나는지(`eviction`), 요금이 몇 퍼센트 할인되는지는 클라이언트 코드만 보고 단정할 수 없으므로 반드시 API 응답의 사용량(`usage`) 필드나 청구서 계측이라는 독립 증거로 확인해야 한다.

훨씬 더 엄격한 상태 경계는 `ModelClientSession`에서 볼 수 있다. [세션 구조와 주석](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/client.rs#L302-L329)을 읽어 보면 웹소켓 연결과 고정 헤더(`x-codex-turn-state`)를 들고 있으면서도, 이 세션을 **오직 한 턴 안에서만 쓰고 다른 턴 사이에는 재사용하지 못하도록** 명시적으로 금하고 있다. 나아가 한 턴 안에서 증분 이어 달리기(`continuation`)를 할 때도 [property 비교 함수](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/client.rs#L351-L406)가 모델 이름, 지시문, 도구 목록, 도구 선택 옵션, 병렬 호출 허용 여부, 추론 강도, 저장 여부, 스트림 여부, 티어, 프롬프트 캐시 키, 출력 스키마까지 열두 가지 속성이 이전 요청과 토씨 하나 안 틀리고 똑같은지 일일이 대조한다.

```rust
// 개념을 보여 주기 위한 축약; 실제 비교 항목은 아래 원전을 확인한다.
if !responses_request_properties_match(previous, next) {
    // 같은 연결이 있어도 증분 continuation으로 간주하지 않는다.
    // 실제 코드는 None을 반환해 증분 delta 재사용을 포기하고
    // 같은 연결로 전체 input을 다시 보낸다.
    return None;
}
```

하나라도 달라졌으면 웹소켓 선이 멀쩡히 살아 있어도 증분 상태 재사용을 즉시 포기(`None`)하고 전체 입력을 처음부터 다시 실어 보낸다. **“네트워크 소켓이 연결되어 있으니 이전 문맥 상태도 안전하게 이어지겠지”라는 안이한 가정이 얼마나 위험한지** 코드가 직접 보여 주는 대목이다. 소켓 연결 재사용, 한 턴 안의 증분 상태 이어 달리기, 프롬프트 프리픽스 캐시, 대화 이력 저장소는 넷 다 수명주기가 다른 별개의 자원이다.

|구분|살아 있는 동안|동일성 검사|종료/무효화|
|---|---|---|---|
|transport connection|socket|연결 상태|network/retry 정책|
|turn state|한 turn|request property·input prefix|turn terminal/abort|
|prompt cache|provider cache일 수 있음|cache key와 provider 계약|서버 정책·key 변화|
|conversation history|thread/session 기록|application context builder|compaction·branch·policy|

42장에서도 보았듯 Codex의 턴 루프는 샘플링 직전에 압축과 스텝 문맥 포착을 거쳐 요청을 새로 조립하며([`run_turn`의 pre-sampling compact와 step context capture](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L167-L216)), 재시도 때도 현재 이력에서 프롬프트를 다시 빚는다([sampling request 경로](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1386-L1408)). 따라서 프리픽스 캐시를 최적화하려 할 때도 무작정 옛 이력을 해시해 재사용할 것이 아니라, 대화 압축을 거친 뒤에도 흔들리지 않는 표준 프롬프트 앞부분이 무엇인지부터 먼저 설계해야 한다.

## 43.4 compaction은 cache eviction이 아니라 의미 보존 변환이다

대화가 길어져 모델의 문맥 창(`context window`)이 꽉 차면 오래된 대화를 줄여야 한다. 이때 많은 개발자가 이를 일반 메모리 캐시에서 가장 오래 안 쓴 항목을 버리는 **`LRU eviction`(오래된 순 폐기)처럼 다루는 치명적인 실수**를 저지른다. 창고에서 오래된 잡동사니를 버리는 것과 옛 서류철을 인수인계 요약본으로 줄이는 것은 차원이 다르다! 오래된 앞쪽 대화 속에는 아직 유효기간이 살아 있는 사용자의 승인서, 도구 실행 영수증, 아직 매듭짓지 못한 미확정(`Unknown`) 작업 번호가 들어 있을 수 있기 때문이다. 대화 압축(`compaction`)의 성공 기준은 토큰 숫자가 얼마나 줄었는지가 아니라, **앞으로의 안전한 판단에 꼭 필요한 사실과 그 출처 계보가 훼손 없이 살아남았는가**에 있다.

실제 오픈소스들도 압축을 여러 갈래의 명시적 변환 경로로 다룬다. Codex에는 토큰 예산에 맞춰 새 창을 여는 [token-budget compaction](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/compact_token_budget.rs#L21-L93), 압축 분기와 훅을 관리하는 [compaction dispatch와 hook 경계](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/compact.rs#L174-L243), 로컬 요약문으로 이력을 교체하는 [local summary와 history replacement](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/compact.rs#L352-L399), 원격 압축 수명주기를 다루는 [remote compaction lifecycle](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/compact_remote.rs#L53-L170)이 각각 분리되어 있다. 똑같이 ‘압축(`compact`)’이라 불러도 요약 알고리즘과 출처 보존 범위는 경로마다 다르다.

`pi-agent` 역시 하네스 압축 모듈에서 메시지 구간을 변환하며([pi-agent compaction 경로](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/harness/compaction/compaction.ts#L707-L794)), 압축 도중 취소 신호가 들어오면 어설픈 반쪽 요약문을 남기는 대신 명시적 중단 오류 상태로 돌려주고([aborted 처리](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/harness/compaction/compaction.ts#L578-L579)) 이를 전용 테스트로 검증한다([aborted compaction test](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/test/harness/compaction.test.ts#L647-L672)). 변환 도중의 중단조차 별도 상태로 격리해야 문맥 오염을 막을 수 있음을 잘 보여 준다.

### compaction artifact의 최소 계약

따라서 대화를 압축할 때는 줄글 요약문 하나만 달랑 남기지 말고, 아래 YAML 예시처럼 **절대 뭉개지면 안 되는 구조화 사실들을 별도 금고 칸(`preserved_facts`, `unresolved`)으로 박제**해 함께 남긴다.

```yaml
compaction:
  compaction_id: cmp-20260902-17
  input_event_range: [evt-104, evt-191]
  base_state_revision: 812
  policy_revision: policy-57
  summary_digest: sha256:...
  preserved_facts:
    - fact_id: receipt-91
      kind: receiver_receipt
      source_event: evt-144
      validity: confirmed
    - fact_id: approval-44
      kind: approval
      source_event: evt-151
      expires_at: 2026-09-02T10:20:00Z
  unresolved:
    - logical_call_id: call-38
      disposition: Unknown
  transform_status: completed
```

이 기록의 목적은 옛 대화 원문을 도로 다 쑤셔 넣자는 것이 아니다. 나중에 모델이 만들어 낸 흐릿한 요약 문장(“아까 배포가 잘 끝났던 것 같음”)을 권위 있는 완료 영수증 대용으로 쓰지 못하게 막는 출처 방어선이다. 미확정(`Unknown`) 외부 효과, 만료 시각이 달린 승인서, 실제 도구 버전은 몇 번을 압축해도 반드시 타입이 살아 있는 상태 필드로 보존해야 한다.

## 43.5 도구와 스키마 cache: JSON Schema가 허가증은 아니다

도구 설명서와 JSON 스키마는 길이가 길고 자주 안 바뀌기 때문에 프롬프트 맨 앞 프리픽스 캐시에 올려 두기 딱 좋은 단골손님이다. 하지만 **프리픽스 캐시에서 도구 스키마가 적중했다고 해서 지금 그 도구를 실행해도 좋다는 허락이 떨어진 것은 절대 아니다.** 그사이 도구 서버에 필수 인자가 추가된 새 버전이 배포되었을 수도 있고, 해당 고객사의 기능 스위치(`feature flag`)가 꺼졌을 수도 있으며, 실행 시점 보안 정책이 바뀌었을 수도 있기 때문이다.

42장에서 본 Codex 도구 레지스트리의 [payload kind 검사](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/registry.rs#L564-L579), [pre-tool-use hook](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/registry.rs#L582-L634), [post-tool-use hook](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/registry.rs#L689-L756) 경로를 캐시 관점에서 다시 짚어 보자. 첫째, 레지스트리 공통 입구 자체에는 범용 JSON 스키마 검사기가 없고 개별 도구 처리기의 역직렬화 코드에 인자 검증이 흩어져 있으므로, 아래 도식의 ‘현재 스키마 검증(`current schema validation`)’은 Codex 기본 내장 기능이라기보다 우리가 반드시 세워야 할 설계 권고다. 둘째, 사후 훅에서 결과를 거절해도 이미 실행된 외부 변화는 되돌아가지 않는다. 그러므로 캐시된 옛 스키마를 보고 모델이 호출을 제안했더라도 매 시도마다 아래 가운데 세 검문소(현재 스키마 검증 → 현재 정책·동의 확인 → 고정 논리 열쇠 부여)는 한 단계도 건너뛰지 말고 통과시켜야 한다.

```mermaid
flowchart LR
  S[cached schema / tool description] --> M[model proposes call]
  M --> V[current schema validation]
  V --> P[current policy and consent]
  P --> K[stable logical key]
  K --> X[receiver attempt]
  X --> R[receipt or Unknown]
  S -. never substitutes for .-> P
```

실무에서 도구 메타데이터 캐시 열쇠에는 도구 이름뿐 아니라 불변 스키마 해시, 정책 세대 번호, 권한 범위를 함께 넣는다. 도구 **실행 결과 자체**를 캐시할 때는 한층 더 까다로워야 한다. 환율 조회 `get_exchange_rate(base=KRW)`처럼 시시각각 변하는 읽기는 기준 시각(`as-of time`)과 데이터 출처 버전을 달아 두고, 저장소 목록 조회 `list_repositories()`처럼 호출자 권한에 따라 결과가 달라지는 읽기는 호출자 범위와 권한 판정 유효성을 분리한다. 그리고 데이터를 바꾸는 쓰기(`write`) 도구는 성공 응답을 일반 캐시에 담아 재방출하는 대신 언제나 고정된 논리 호출 열쇠로 수신자 영수증을 조회하는 정석을 따른다.

## 43.6 검색 cache는 답 cache가 아니라 후보 cache다

검색 증강(`RAG`) 서비스에서 `질의어 → 상위 k개 문서 조각` 결과를 캐시하면 임베딩과 벡터 탐색 비용을 크게 아낄 수 있다. 하지만 [22장](./22-vector-limits.md)에서 확인했듯 벡터 거리가 가깝다는 사실은 권한·유효 시점·사실 여부를 전혀 알지 못한다. 검색 캐시가 돌려준 것은 정답이 아니라 **초벌 후보 목록**일 뿐이다.

공개된 Open Ontologies 러스트 구현을 보면 RDF Turtle 문서를 끝까지 파싱한 뒤 그래프에 넣는 경계([Turtle parse/insert](https://github.com/fabio-rovai/open-ontologies/blob/d423869aa071afebf0806e7e79e724be5fe81ac6/src/graph.rs#L108-L130))와 전수 벡터 탐색([exact vector search](https://github.com/fabio-rovai/open-ontologies/blob/d423869aa071afebf0806e7e79e724be5fe81ac6/src/vecstore.rs#L322-L335)) 및 근사 탐색([HNSW 경로](https://github.com/fabio-rovai/open-ontologies/blob/d423869aa071afebf0806e7e79e724be5fe81ac6/src/vecstore.rs#L337-L369))이 깔끔히 나뉘어 있다. 물론 이는 색인 알고리즘의 코드 경계를 보여 주는 근거이지, 캐시 무효화나 권한 검증을 제품이 알아서 다 해 준다는 뜻은 아니다.

따라서 안전한 검색 캐시 레코드에는 문서 텍스트만 달랑 넣지 않고 최소한 다음 여섯 가지 출생증명서를 함께 담아 둔다.

|필드|왜 필요한가|
|---|---|
|candidate IDs와 chunk/source revision|문서가 교체·삭제됐는지 확인|
|vector index generation·embedding revision|공간 자체가 바뀐 miss 판정|
|graph generation·valid time|관계와 시간적 주장 재검사|
|retrieval configuration digest|k, filter, reranker가 달라졌는지 판정|
|principal scope/policy decision reference|같은 후보라도 노출 가능 여부 재검사|
|created_at·soft/hard expiry|stale-while-revalidate의 안전 상한|

실전 권장 흐름은 한 문장으로 요약된다. **“무거운 후보 탐색은 캐시에서 재사용하되, 열람 허가(`admission`) 검문은 매번 지금 시점 기준으로 새로 한다.”**

```text
1. canonical query와 scope로 candidate cache를 조회한다.
2. generation이 다르면 miss 또는 bounded stale 후보로 표시한다.
3. 현재 ACL/policy와 valid time으로 후보를 다시 거른다.
4. source revision과 citation span을 확인한다.
5. 재랭킹·답변에는 admissible 후보만 넣는다.
6. effectful answer라면 effect-time policy를 다시 확인한다.
```

물론 캐시 적중 뒤에도 3–6번 검문을 매번 돌리려면 약간의 지연 비용이 든다. 하지만 바로 그 작은 비용이 **캐시가 보안 검문소를 뚫는 뒷문(`authorization bypass`)으로 변질되지 않게 막아 주는 보험료**다. 기밀 등급이 높은 사내 문서고라면 아예 후보 캐시 자체를 테넌트·권한별로 물리 분리하거나 개별 암호화 저장소에 가두고, 공용 캐시에는 누구나 읽어도 되는 전체 공개 문서만 올리는 것이 훨씬 명쾌하고 안전하다.

## 43.7 그래프 generation과 vector generation을 한 숫자로 합치지 않는다

벡터 색인을 새 임베딩 모델로 다시 구웠다고 해서 지식 그래프 안의 사실 관계가 바뀐 것은 아니다. 반대로 지식 그래프에 “A 규정은 B 규정으로 대체됨(`supersededBy`)”이라는 관계 한 줄이 추가되었다고 해서 벡터 임베딩 모델이 바뀐 것도 아니다. 만약 귀찮다고 이 두 세대 번호를 `knowledge_version`이라는 숫자 하나로 뭉뚱그려 합쳐 버리면, 한쪽만 살짝 바뀌어도 멀쩡한 반대쪽 캐시까지 통째로 날아가고 장애가 났을 때 벡터 문제인지 그래프 문제인지 가려낼 눈도 잃게 된다.

```mermaid
flowchart TD
  D[source document revision] --> E[embedding pipeline]
  E --> V[vector generation]
  D --> C[claim extraction]
  C --> G[graph generation]
  P[policy/ACL change] --> A[admission generation]
  V --> K[candidate cache key]
  G --> K
  A --> K
  K --> H{fresh enough?}
  H -->|yes| F[revalidate candidate and cite]
  H -->|no| R[retrieve/rebuild]
```

시간의 축도 두 개로 나누어야 한다. Open Ontologies의 시간 질의 평가 코드([temporal evaluation 코드](https://github.com/fabio-rovai/open-ontologies/blob/d423869aa071afebf0806e7e79e724be5fe81ac6/src/temporal.rs#L1866-L1942))와 시간 범위 이탈 방어 테스트([temporal scope escape 방어 테스트](https://github.com/fabio-rovai/open-ontologies/blob/d423869aa071afebf0806e7e79e724be5fe81ac6/src/temporal.rs#L2289-L2323))를 보면 유효 시각(`valid time`)이 질의 의미 자체에 반드시 포함되어야 함을 알 수 있다. 따라서 “그래프 캐시가 적중했다”고 말할 때는 시스템에 기록된 시각(`recorded_at`) 기준인지 실제 효력이 살아 있는 시각(`valid_at`) 기준인지가 함께 붙어야 한다. 작년에는 참이었지만 올해 폐지된 옛 사규를 오늘 답변의 근거로 써 버리는 사고는 대개 이 두 시간표를 구분하지 않을 때 터진다(벡터 세대와 그래프 세대가 서로 어긋났을 때 실행을 보류하는 제어 평면 판정식 자체는 [45장](./45-ontology-agent-control-plane.md)에서 정식으로 완성한다).

### stale-while-revalidate의 안전한 한계

웹 서비스에서 흔히 쓰는 ‘일단 살짝 낡은 캐시 값을 먼저 빨리 내어 주고 뒤편에서 조용히 새 값을 갱신하기(`stale-while-revalidate`)’ 기법은 공개 블로그 글 제목이나 썸네일 이미지처럼 조금 늦게 바뀌어도 아무 해가 없는 곳에서는 아주 유용하다. 하지만 아래 다섯 가지 영역에서는 **낡은 값 임시 제공(`stale serving`)을 기본 금지**해야 한다.

- 접근 제어 목록(`ACL`), 사용자 동의, 허용/거절 보안 정책과 권한 증표(`capability`)
- 계좌 잔액, 재고 수량, 실시간 단가, 장애 상태처럼 곧바로 실행 결정을 가르는 읽기 값
- 사람 승인 기록, 임대권(`lease`), 울타리 토큰(`fencing token`), 수신자 완료 영수증
- 원본이 삭제·정정되었거나 법적 보존 잠금(`legal hold`)이 걸린 문서 인용
- 도구 인자 스키마와 외부 쓰기 연산의 최종 대상 주소

여기서 ‘금지한다’는 말은 무조건 느린 동기 조회로만 버티라는 뜻이 아니라, 원본 저장소가 느릴 때 안전 차단(`fail-closed`), 대기열 보류, 사람 승인 전환, 읽기 전용 축소 모드 가운데 어느 안전 출구를 택할지 미리 못 박으라는 뜻이다. 화면 귀퉁이에 작게 `stale=true`(오래된 정보일 수 있음) 배지 하나만 슬쩍 달아 놓고 실제 송금이나 삭제 쓰기를 그대로 발사하는 것은 축소 모드가 아니라 직무 유기다.

## 43.8 Claude Code는 공개 계약까지만 비교한다

42장에 이어 Claude Code의 공개 저장소 고정 커밋 `a1e64dc407dd57dfb4ea283b0f8049adf3eabee5`를 캐시 관점에서 다시 살펴보자. 이 공개 저장소에는 플러그인과 설정, 훅, 스킬 표면만 들어 있을 뿐 호스트 본체의 프롬프트 캐시 키 조합식, 무효화 순서, 요약 알고리즘, 체크포인트 디스크 동기화(`fsync`) 코드는 공개되어 있지 않다. 이 책이 비공개 내부를 억지로 추측하지 않는 이유는 제품을 과소평가해서가 아니라, 캐시 공학에서는 열쇠 필드 순서 하나가 보안 판정을 뒤집기 때문이다.

대신 공개 문서에서 확인 가능한 사실만 정확히 짚는다. 고정 커밋의 [CHANGELOG](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/CHANGELOG.md#L632-L668)에는 `/goal`의 백그라운드 점검, 작업 도구 가시성, 그리고 분기(`fork`) 실행이 대화 및 프롬프트 캐시를 상속한다는 릴리스 노트가 적혀 있다. 프롬프트 캐시 지표, 캐시 읽기 단가, 도구 정의와 압축 관련 변경 이력도 문서화되어 있다. 이들은 사용자에게 노출된 제품 동작의 공식 기록이지만, 내부 캐시 열쇠에 어떤 필드가 들어가는지나 멀티테넌트 격리가 어떻게 구현되었는지를 거꾸로 증명해 주지는 않는다.

마찬가지로 Ralph Wiggum 플러그인의 [plugin README](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/plugins/ralph-wiggum/README.md#L3-L27)가 보여 주는 것은 종료 훅을 이용한 프롬프트 재주입 표면이지 호스트 본체의 영구 재개나 전역 캐시 정책이 아니다(종료 훅의 코드 관측 범위는 [42장](./42-loop-engineering.md)에서, 플러그인 로컬 상태 파일과 호스트 체크포인트 내구성의 층위 차이는 [44장](./44-subagents-goals.md)에서 이어 다룬다).

따라서 기술 검토 보고서에 적을 수 있는 정직한 판정은 아래 표처럼 좁고 단단해야 한다.

|문장|판정|그래서 운영에서 해야 할 것|
|---|---|---|
|“공개 release note가 prompt cache를 언급한다.”|문서화됨|release note의 날짜와 배포 시점을 함께 기록|
|“fork가 어떤 prompt cache key를 상속한다.”|공개 코드만으로 미판정|fork 뒤 policy를 revoke하고 effect가 막히는지 측정|
|“hook이 반복 prompt를 막거나 허용할 수 있다.”|plugin 계약 범위에서 코드로 관측 가능|hook 결과를 audit ledger에 별도 event로 기록|
|“hook 거절이 이미 수행된 외부 effect를 rollback한다.”|근거 없음|deny 뒤 receiver를 idempotency key로 조회해 반증|
|“Claude Code core가 특정 TTL로 cache를 무효화한다.”|근거 없음|TTL 가정 대신 wrapper에 generation fence를 둔다|

## 43.9 cold/warm을 하나의 latency로 뭉개지 않는다

캐시가 진짜로 돈값과 속도 값을 하고 있는지 보려면 전체 평균 응답 시간 숫자 하나만 쳐다봐서는 안 된다. 캐시가 데워진 적중(`warm hit`) 응답은 번개처럼 빨라졌어도 무효화 폭풍이 원본 DB를 눕히고 있을 수 있고, 프롬프트 캐시로 아낀 모델 요금보다 검색 캐시 빗나감으로 늘어난 재검색 비용이 더 클 수도 있다. 차가운 첫 요청(`cold`)과 데워진 요청(`warm`), 그리고 캐시 판정 결과를 쪼개어 계측한다.

|지표|권장 분해|무엇을 찾는가|
|---|---|---|
|cache lookup latency|cache_type, outcome, tenant_tier|cache 자체의 병목|
|hit ratio|eligible/served/miss를 분리|키 설계 실패와 eligibility 변동|
|freshness age|source/policy/graph/vector 별|오래된 값의 범위|
|invalidation lag|mutation→invalidation observed|철회가 언제까지 노출되는가|
|single-flight wait|key class, outcome|stampede·head-of-line blocking|
|prompt token/cost|cold/warm, model, request class|실제 비용 절감|
|retrieval admission reject|cached/fresh, reason enum|cache가 권한 bypass인지|
|unknown effect|cache 여부와 무관하게 별도|응답 reuse로 숨긴 불확실성|

32장과 36장에서 거듭 강조했듯 프로메테우스 지표 라벨에는 캐시 열쇠 원문, `RunID`, 사용자 ID, 프롬프트, 문서 URL을 절대 넣지 않는다. 캐시 종류, 닫힌 결과값(`hit`, `miss`, `stale_rejected`, `coalesced`, `bypass`), 닫힌 사유 코드, 고객사 등급 정도로만 라벨을 묶고 개별 열쇠 추적은 접근 통제된 감사 원장에서 비밀키 해시(`HMAC digest`)로 대조한다.

```text
agent_cache_requests_total{
  cache_type="retrieval_candidate",
  outcome="stale_rejected",
  reason="policy_generation_mismatch",
  tenant_tier="enterprise"
} 1
```

또한 흔히 쓰는 단순 적중률(`hits / 전체 요청 수`) 숫자 하나에도 속지 말자. 애초에 캐시 대상이 아닌 일회성 쓰기 요청 비중이 늘어나면 캐시 엔진이 아무리 멀쩡해도 단순 적중률은 뚝 떨어진다. 아래 세 비율을 분리해 보아야 정확하다.

```text
eligible_hit_ratio = eligible_hits / eligible_lookups
served_stale_ratio = stale_served / eligible_lookups
unsafe_bypass_rate = admission_rejected_after_cache / cached_candidates
```

세 번째 줄인 ‘캐시에서 나온 후보가 사후 권한 검문에서 기각된 비율(`unsafe_bypass_rate`)’을 보자. 이 값은 낮게 관리해야 하지만 무조건 0으로 만들겠다며 검문을 느슨하게 풀면 본말이 전도된다. 이 숫자가 올라간 것은 오히려 우리의 사후 권한 검문소가 철회된 문서를 제때 잘 걸러 내고 있다는 고마운 방어 신호일 수도 있다. 지표는 유죄 판결문이 아니라 다음 조사의 출발점이다.

## 43.10 비용 모델: hit 하나가 절약하는 것과 새로 만드는 것을 같이 센다

캐시 도입이 실제로 남는 장사인지 따져 보는 기대 절감액 공식은 다음과 같다.

```text
expected_saving
 = P(hit) × (cold_compute_cost - warm_lookup_cost)
 - invalidation_cost
 - refresh_cost
 - stale_incident_expected_cost
```

기획서에서 가장 자주 누락되는 항이 바로 맨 마지막 줄인 **낡은 데이터 사고의 기대 손실(`stale_incident_expected_cost`)**이다. 연예 뉴스 요약이 30초 늦게 갱신되는 비용과 퇴사자 결제 승인 차단이 30초 늦게 반영되는 사고 비용은 단위가 다르다. 또한 프롬프트 프리픽스 캐시의 금전 절감 역시 사용하는 모델 공급자의 과금표에서 캐시 적중 입력 토큰 단가가 실제로 할인 적용될 때만 청구서에 찍힌다. 만약 로컬 토크나이저 직렬화나 사내 네트워크 대기열이 진짜 병목인 시스템이라면 프리픽스 캐시 키를 아무리 잘 붙여도 `p99` 응답 속도는 거의 줄지 않을 수 있다.

인기 있는 똑같은 질문이 동시에 수백 건 몰려 캐시 빗나감이 한꺼번에 터질 때는 대표 요청 딱 한 건만 원본 검색기로 보내고 나머지 요청들은 옆에서 결과를 함께 기다리게 묶는 **단일 비행 합치기(`single-flight / coalescing`)** 기법이 큰 힘을 발휘한다. 단, 이때도 두 가지 안전장치를 빼먹으면 안 된다. 첫째, 합치기 열쇠에 테넌트 좌표를 빠뜨리면 옆 회사 요청과 한데 묶여 기밀이 섞인다. 둘째, 앞장선 대표 요청(`leader`)이 시간 초과로 죽었을 때 뒤따라 기다리던 요청(`waiter`)들을 영원히 멈춰 세우지 않고 마감 시한 안에 깔끔한 오류로 풀어 주어야 한다.

```mermaid
sequenceDiagram
  participant A as request A
  participant B as request B
  participant C as cache coordinator
  participant R as retriever
  A->>C: lookup(K, generation=42)
  B->>C: lookup(K, generation=42)
  C->>R: one refresh
  Note over C: B waits only within deadline
  R-->>C: candidates + source revision
  C-->>A: 후보 반환과 정책 재검사
  C-->>B: 후보 반환과 정책 재검사
```

도서관 서고에 대표 한 명만 다녀오게 심부름을 합쳤더라도(`shared work`), 돌아온 책을 기다리던 A와 B에게 나눠 주기 직전에는 **A와 B 각자에게 그 책을 읽을 열람 권한이 있는지 신분증을 개별적으로 다시 확인**해야 한다(`shared work ≠ shared authorization`). 또한 대표 요청이 서고에 다녀오는 사이에 이미 세대 번호가 `43`으로 올라갔을 수도 있으므로, 캐시에 새 값을 적을 때도 무조건 덮어쓰지 않고 시작 당시 세대와 현재 세대를 비교(`CAS`)해 기록한다.

## 43.11 실패 장면으로 설계를 시험한다

다섯 가지 현실 장애 장면을 머릿속으로 돌려 보며 우리 캐시 설계에 구멍이 없는지 점검해 보자.

### 장면 1: 권한 철회 뒤 cache hit

오전 9시 00분에 직원 A가 기밀 문서 D를 정당하게 조회해 캐시에 `질의=q, 정책=17`로 후보 D가 저장되었다. 9시 01분에 인사 발령으로 A의 열람 권한이 회수되었다. 9시 02분에 A가 똑같은 질의 `q`를 다시 날린다. 만약 질의 문자열만 열쇠로 쓴 허술한 캐시라면 D를 그대로 내어 준다. 반면 정책 세대 번호를 열쇠에 넣고 사후 허가 검문을 거치는 설계는 캐시에서 후보 D가 튀어나오더라도 검문소에서 즉시 탈락시킨다. 이때 로그에 찍힌 “캐시 적중 뒤 빈 답변 반환”은 버그가 아니라 보안 방어벽이 완벽히 작동했다는 훈장이다.

### 장면 2: schema deploy와 낡은 도구 인수

정오 배포를 통해 운영 배포 도구 `deploy(target, region)`에 변경 승인 티켓 번호(`change_ticket`)가 필수 인자로 추가되었다. 아직 옛 도구 스키마를 프리픽스 캐시에 품고 있던 모델이 예전 습관대로 티켓 번호 없이 도구 호출을 제안한다. 이때 실행 앞단의 최신 스키마 검증기가 이를 정확히 거절하고 새 스키마 안내를 돌려주어 모델이 다시 계획을 세우게 만들면 정상이다. 만약 “프리픽스 캐시에서 검증된 도구니까”라며 스키마 검사를 생략했다면 빠른 실행이 아니라 검문 우회 사고가 된다.

### 장면 3: compaction 뒤 사라진 Unknown

외부 배포 요청이 시간 초과로 끊겼고 수신자 영수증은 아직 확인되지 않았다(`Unknown`). 그 직후 문맥 창이 차서 대화 압축기가 돌았는데, 요약 모델이 앞뒤 맥락을 대충 뭉뚱그려 “배포 작업 진행 완료”라고 한 줄로 적어 버렸다! 다음 턴의 에이전트는 이미 끝난 줄 알고 영수증 확인도 없이 후속 작업을 진행한다(반대로 요약문이 “배포 실패”라고 단정해 버리면 재시도가 나가 이중 배포가 터진다). 43.4절에서 본 것처럼 압축 결과물에 `Unknown / PendingReconciliation` 상태와 논리 열쇠를 구조화 필드로 박제해 두어야만 이 사고를 막을 수 있다.

### 장면 4: vector rebuild와 citation mismatch

임베딩 모델을 업그레이드해 벡터 색인 세대를 새로 구웠는데, 옛 후보 캐시에 적혀 있던 문서 조각 번호(`chunk_04`)를 그대로 가져다 썼다. 번호 이름은 우연히 살아 있을지 몰라도 새로 자른 조각 경계가 세 줄씩 밀려 엉뚱한 문단을 가리키고 있을 수 있다. 따라서 인용 출처 검증은 단순 조각 번호가 아니라 불변 원본 문서 버전과 구간 해시 지문(`span digest`)을 대조해야 한다.

### 장면 5: cache stampede가 retry storm을 부른다

전 직원이 아침마다 조회하는 인기 열쇠의 유효 시간이 정각 9시 00분 00초에 일제히 만료되면서 수천 개의 요청이 동시에 원본 검색 서버로 돌진한다(`cache stampede`, 캐시 쇄도). 원본 서버가 숨이 막혀 `429` 오류를 뱉자 에이전트들의 자동 재시도가 불에 기름을 부어 대기열이 마비된다. 단일 비행 합치기(`single-flight`), 만료 시각 무작위 분산(`jitter`), 테넌트별 예산, 그리고 민감 영역의 안전 차단을 함께 걸어야 한다. 단, 만료 시각에 흔들림(`jitter`)을 준다는 핑계로 권한 박탈(`revoke`) 반영까지 늦추어서는 절대 안 된다. 권한과 영수증 무효화는 타이머가 아니라 즉시 전파되는 이벤트나 실행 직전 강제 재검사로 처리한다.

## 43.12 구현 실습: cache record를 failure-aware하게 만든다

아래 JSON 구조는 특정 상용 캐시 제품의 문법이 아니라 **고장 원인을 스스로 설명할 수 있는 캐시 레코드 계약**의 본보기다. 열쇠 해시와 실제 데이터(`payload`) 사이에 판단 근거(`basis`) 칸을 따로 두어, 나중에 캐시가 왜 빗나갔고 왜 기각되었는지 운영자가 한눈에 읽어 낼 수 있게 만든다.

```json
{
  "cache_type": "retrieval_candidate",
  "key_version": 3,
  "key_digest": "hmac-sha256:...",
  "created_at": "2026-09-02T01:00:00Z",
  "soft_expires_at": "2026-09-02T01:02:00Z",
  "hard_expires_at": "2026-09-02T01:05:00Z",
  "basis": {
    "tenant": "tenant-opaque-7",
    "policy_generation": 57,
    "scope_digest": "hmac-sha256:...",
    "vector_generation": 144,
    "graph_generation": 88,
    "source_visibility_generation": 901
  },
  "payload": {
    "candidates": [
      {"source_revision": "doc-4@19", "span_digest": "sha256:..."}
    ]
  }
}
```

캐시 테스트는 `GET` 조회가 200을 빨리 돌려주는지 재는 시험이 아니다. 아래 일곱 가지 고장을 하나씩 주입하고 기대 판정이 정확히 나오는지 확인한다.

|fault|주입|expected oracle|
|---|---|---|
|policy revoke|policy generation을 증가|cached candidate가 admission에서 reject되고 raw corpus는 노출되지 않음|
|source correction|source revision 변경|old citation span은 answer context에 들어가지 않음|
|vector rebuild|vector generation 증가|entry miss 또는 명시 stale disposition|
|refresh timeout|origin timeout|hard expiry 이후 fresh처럼 응답하지 않음|
|leader crash|single-flight leader 종료|waiter가 deadline/typed error를 받고 duplicate uncontrolled refresh를 만들지 않음|
|tool schema deploy|schema digest 변경|model proposal 전에 current validation이 작동|
|receiver timeout|attempt 뒤 연결 단절|cached success가 아니라 receipt lookup/Unknown으로 분류|

짧은 파이썬 의사코드로 적어도 이 경계는 다섯 줄이면 선명하게 드러난다.

```python
entry = cache.get(key)
if entry and entry.basis.vector_generation == current.vector_generation:
    candidates = entry.payload.candidates
else:
    candidates = retrieve_and_store(key, current)

admissible = [c for c in candidates if policy_allows_now(c, principal)]
# write는 이 아래에서 current policy, stable logical key, receipt를 다시 다룬다.
```

네 번째 줄의 `policy_allows_now(c, principal)`(지금 이 순간에도 정책이 허락하는가)를 캐시 레코드 안에 구워 넣은 옛 참/거짓 변수 하나로 대체하지 않는 것이 이 코드의 심장이다. 만약 정책 엔진 부하를 줄이려고 권한 결정 자체에도 캐시를 두어야 한다면, 그 캐시 역시 결정 주체·범위·정책 세대·만료·즉시 철회 통로·장애 시 차단 모드를 갖춘 독립 부품으로 정식 설계한다.

## 43.13 운영 체크리스트

### 설계 전

- [ ] 도입하려는 캐시마다 재사용 단위와 **정답성 판정 기준(`oracle`)**을 한 문장으로 적었는가?
- [ ] 캐시 열쇠에 테넌트·범위·정책·원본·벡터·그래프·도구 버전 가운데 의미를 바꾸는 축이 모두 들어갔는가?
- [ ] 계산 작업 합치기(`shared computation`)와 열람 권한 나누기(`shared authorization`)를 엄격히 분리했는가?
- [ ] 단순 `TTL`로 막을 수 없는 권한 철회·문서 정정·세대 교대에 세대 번호나 즉시 무효화 통로가 있는가?
- [ ] 외부 쓰기 효과의 결과를 일반 응답 캐시가 아니라 중복 방지 열쇠와 수신자 영수증으로 다루는가?

### 배포 전

- [ ] 차가운 요청과 데워진 요청, 캐시 가능 요청과 불가 요청, 적중·빗나감·세대 불일치 기각을 분리해 계측하는가?
- [ ] 프롬프트 원문, 캐시 열쇠 원문, 사용자 ID가 시계열 지표 라벨에 새어 나가지 않는가?
- [ ] 대화 압축(`compaction`)이 영수증·승인서·`Unknown` 상태를 뭉뚱그린 자연어 한 줄로 납작하게 뭉개지 않는가?
- [ ] 도구 스키마 캐시 적중 뒤에도 최신 스키마 검증과 실행 직전 권한 검사가 그대로 살아 있는가?
- [ ] 연성 만료(`soft expiry`)와 강성 만료(`hard expiry`)의 동작 차이, 원본 서버 시간 초과 시의 안전 모드를 문서화했는가?
- [ ] 단일 비행(`single-flight`) 리더 추락, 대기자 마감 시한, 테넌트 분리 여부를 고장 주입으로 시험했는가?

### incident 중

- [ ] “캐시에서 적중해 나온 값”과 “권위 있는 원본의 현재 최신 진실”을 혼동하지 않았는가?
- [ ] 잘못 나간 낡은 답변이 몇 번 세대 번호와 어느 만료 시각을 기준으로 통과되었는지 즉시 답할 수 있는가?
- [ ] 정책·문서·도구 배포 시점부터 실제 캐시 무효화가 끝날 때까지의 시차(`invalidation lag`)를 재고 있는가?
- [ ] 적중률 숫자를 높여 보려고 사후 권한 검문소를 우회하지는 않았는가?
- [ ] 시간 초과 뒤 외부 효과가 이미 반영되었는지 캐시 대신 수신자 영수증으로 직접 조회했는가?

## 43.14 이 장이 보장하지 않는 것

아무리 정교한 복합 열쇠와 세대 번호, 짧은 유효 시간을 조합해도 분산 시스템의 빛의 속도 지연과 모든 찰나의 시차를 0으로 없앨 수는 없다. 외부 상용 모델 공급자의 프롬프트 캐시가 내부적으로 어떤 테넌트 격리와 보관 기한, 할인 정산을 적용하는지는 반드시 해당 공급자의 공식 약관과 실측 청구서로 따로 확인해야 한다. 공개된 Codex 클라이언트가 `prompt_cache_key`를 보낸다는 코드 사실은 서버 쪽 캐시 동작의 증명서가 아니며, Claude Code의 공개 릴리스 노트와 플러그인 역시 호스트 내부 캐시 구현의 증명서가 아니다. `pi-agent`의 공개 루프와 압축 코드 또한 호스트 재부팅 영속성과 외부 수신자 효과 계약을 대신 보장하지 않는다.

결국 캐시 공학의 목표는 세상의 모든 계산을 무조건 아껴 재사용하는 데 있지 않다. **다시 써도 안전한 무거운 계산은 최대한 싸고 빠르게 재사용하되, 매번 확인해야 할 권한과 외부 효과는 조금의 요령도 피우지 않고 정직하게 다시 묻는 데** 있다. 이 선만 분명히 지키면 겉보기 적중률 숫자는 몇 퍼센트 낮아질지 몰라도, 우리 시스템은 번개처럼 빠른 거짓말 대신 언제든 근거를 댈 수 있는 안전한 최신성을 얻게 된다.

## 이 장의 원전 바로가기

1. [Codex `ModelClientSession` 계약](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/client.rs#L302-L329), [request property 비교](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/client.rs#L351-L406)
2. [Codex prompt cache key 선택](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/client.rs#L540-L552)
3. [Codex Responses request 조립](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/client.rs#L1012-L1031)
4. [Codex turn loop의 pre-sampling compact](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L167-L216)
5. [Codex compaction dispatch](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/compact.rs#L174-L243), [local summary와 history replacement](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/compact.rs#L352-L399)
6. [Codex tool registry dispatch/hook 경계](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/registry.rs#L493-L772)
7. [pi-agent compaction](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/harness/compaction/compaction.ts#L707-L794)
8. [Open Ontologies exact/HNSW vector search](https://github.com/fabio-rovai/open-ontologies/blob/d423869aa071afebf0806e7e79e724be5fe81ac6/src/vecstore.rs#L322-L369)
9. [Open Ontologies temporal evaluation](https://github.com/fabio-rovai/open-ontologies/blob/d423869aa071afebf0806e7e79e724be5fe81ac6/src/temporal.rs#L1866-L1942)
10. [Claude Code public release notes (pinned)](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/CHANGELOG.md)
11. [Claude Code Ralph Wiggum public plugin](https://github.com/anthropics/claude-code/tree/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/plugins/ralph-wiggum)
