# 24장 하이브리드 검색의 올바른 순서: 넓게 찾되, 근거가 될 때만 채택한다

> **이 장의 킥** — 하이브리드 검색의 핵심은 키워드 점수(`BM25`)와 벡터 점수(`cosine`)를 적당한 비율로 섞는 순위 공식(`RRF`)에 있지 않다. 후보를 찾을 때는 서로 다른 약점을 메우도록 **합집합으로 넓게 그물을 던지되**, 최종 근거로 채택할 때는 권한·시간·개체·출처가 모두 맞아떨어지는 **교집합으로 좁게 문을 닫는 파이프라인 순서**에 있다.
>
> - **왜 읽는가:** 검색이 잘 안 된다며 벡터 검색 위에 그래프와 리랭커만 겹겹이 덧대어 꼬리 지연(`p99`)과 비용만 키우거나, 네트워크로 격리된 복제 노드에서 옛 권한 세대(`g1`) 문서를 그대로 내보내는 분산 검색 사고를 해결한다.
> - **읽기 가이드:** **꼭 읽을 때** — 어휘 검색(`BM25`)·밀집 벡터 검색·리랭커·지식 그래프 조인을 하나의 상용 에이전트 검색 파이프라인으로 조립하고 운영 진단 카드를 만들 때 · **건너뛰어도 될 때** — 검색과 근거 채택 파이프라인(5부)을 모두 마쳤다면 에이전트가 언제 스스로 멈춰 사람에게 되묻고 승인을 받아야 하는지 다루는 6부 시작 [25장](./25-ask-or-act.md)으로 넘어가면 된다.

하이브리드 검색(`hybrid retrieval`)을 흔히 키워드 점수(`BM25`)와 벡터 유사도 점수를 알맞은 가중치로 더하는 수학 공식 정도로만 소개하곤 한다. 하지만 에이전트 시스템에서 하이브리드 검색의 진짜 본질은 서로 다른 검색기들이 저마다의 사각지대를 메우며 후보를 건져 올리게 한 뒤, 그 후보가 답변이나 도구 실행의 근거로 올라서기 직전에 **권한·유효 시간·개체 신원·원본 출처** 네 개의 빗장을 순서대로 닫는 파이프라인 설계다. 이 앞뒤 순서를 거꾸로 세우면 오프라인 벤치마크 점수는 높게 나와도 운영 현장에서는 기밀이 새어 나가거나 정작 읽을 수 있는 최신 근거가 상위 `k`칸 밖으로 밀려 사라진다.

## 24.0 후보의 합집합과 답의 교집합

세 가지 검색 도구는 잘하는 일이 뚜렷이 갈린다. 키워드 어휘 검색(`lexical search`)은 정확한 에러 코드, 티켓 번호, 희귀한 고유명사를 한 글자도 안 틀리고 집어내는 데 강하다. 밀집 벡터 검색(`dense search`)은 단어가 완전히 달라도 뜻이 통하는 풀어 쓴 문장(`paraphrase`)을 넓게 찾아오는 데 강하다. 지식 그래프 조인(`typed graph join`)은 동명이인을 가려내고 방향성 있는 다중 관계를 대조하는 데 강하다.

중요한 사실은 이 세 도구가 처음에 쏟아 내는 결과물이 모두 **후보(`Candidate`)**일 뿐이라는 점이다. 후보를 모을 때는 한쪽이 놓친 자료를 다른 쪽이 건져 주도록 **합집합(`union`)**으로 넓게 모으되, 최종 답변의 근거로 통과시킬 때는 정책·시간·출처 조건을 빠짐없이 만족하는 **교집합(`intersection`)**에서만 골라내야 한다.

```mermaid
flowchart LR
  Q[query / principal / tenant / as-of] --> SC[scope and policy gate]
  SC --> L[lexical retrieval]
  SC --> D[dense retrieval]
  L --> U[candidate union + dedup]
  D --> U
  U --> RR[rerank: evidence relevance]
  RR --> G[typed graph join]
  G --> T[valid time + revision]
  T --> P[source span / provenance]
  P --> A{admissible and supported?}
  A -->|yes| O[citable answer]
  A -->|no| X[unknown / escalation]
```

위 도식 맨 앞머리에 `범위 및 정책 문지기(scope and policy gate)`가 버티고 서 있는 이유는 자잘한 속도 튜닝 때문이 아니다. 호출자의 소속 고객사·접근 자원·현재 정책 버전이 애초에 **검색을 시작할 우주**를 결정하기 때문이다. 물론 사내 레거시 검색 엔진이 질의 시점 사전 필터(`pre-filter`)를 지원하지 못하는 환경도 있을 수 있다. 그럴 때는 전체 통합 색인을 그냥 쓰면서 안전하다고 눈감지 말고, 고객사별 물리 샤드 분리·암호화된 개별 색인·허용 목록 내 검색 제한, 혹은 엄격한 후처리 필터 뒤 후보 부족 시 정직하게 `unknown`을 돌려주는 타협안과 위험 범위를 설계서에 투명하게 못 박아야 한다.

## 24.1 fusion은 relevance 후보를 늘릴 뿐이다

서로 눈금이 다른 키워드 검색 등수와 벡터 검색 등수를 깔끔하게 하나로 합치는 대표적인 공식이 상호 순위 결합(`RRF`, Reciprocal Rank Fusion)이다.

$$
\operatorname{RRF}(d)=\sum_{r\in\{lex,dense\}}{1\over k+\operatorname{rank}_r(d)}.
$$

`RRF`는 두 검색기의 제각각인 원점수 척도를 억지로 정규화하지 않고도 몇 등을 했는지(`rank`)만으로 안정적인 통합 순위를 매겨 준다. 이 밖에도 보정 가중 합산, 교차 인코더 리랭커(`cross-encoder`), 후기 상호작용 모델 등 다양한 결합 기법이 있지만, 어느 공식을 쓰든 합산 점수가 `0.87`로 높게 나왔다는 사실은 ‘먼저 검토해 볼 만한 유력 후보’라는 순위 신호일 뿐 답변의 적법성이나 진실성 증명이 아니다.

|기법|강점|대표적인 실패|다음 gate가 검사할 것|
|---|---|---|---|
|lexical|ID, exact phrase, error code|paraphrase·형태 변형|entity key와 revision|
|dense|의미적 근접성|tenant 혼입·stale·negation|policy/time/provenance|
|RRF/union|한 retriever의 miss 완화|중복 후보·verifier context 팽창|dedup과 marginal evidence|
|reranker|질문-문서 관계를 더 정밀 평가|학습 편향·비용·긴 context truncation|span과 factual/authority predicates|
|typed graph join|명시적 multi-hop 관계|entity resolution·edge freshness 오류|source span, temporal scope|

특히 키워드 검색과 벡터 검색이 둘 다 똑같이 폐기된 옛날 규정 문서를 1등으로 물어 왔을 때 `RRF` 점수는 두 배로 훌쩍 뛰지만, 독립된 근거가 두 개 생긴 것이 아니라 낡은 문서 하나를 두 번 추천받은 것뿐이다. 따라서 후보 출처 기록(`CandidateProvenance`)에 어느 검색기가 어떤 재작성 질의와 어느 스냅샷에서 찾아왔는지 해시와 함께 적어 중복을 걷어 내야 한다. 답변 생성기가 목말라하는 것은 후보 머릿수가 아니라 **새롭게 추가된 적격 근거(`marginal admissible evidence`)**다.

## 24.2 반례로 순서를 고정한다

21–22장에서 살펴본 세 가지 탐색 경로를 한 표에 모아 대조해 보면 왜 ‘일단 넓게 검색하고 나중에 권한 필터 걸기’가 위험한지 완전히 고정된다.

|경로|먼저 하는 일|실패 반례|올바른 해석|
|---|---|---|---|
|A|global top-k → auth filter|타 tenant·revoked·stale 문서가 k칸을 소진|허용 recall이 사라진 정책-ordering loss|
|B|scope/auth → exact search|허용 최신 문서가 반환|같은 vector metric 아래의 기준선|
|C|scope/auth → approximate search|visit budget이 target을 건너뜀|ANN approximation loss|

경로 A와 경로 C는 둘 다 사용자에게 빈 바구니를 돌려줄 수 있지만 병의 뿌리가 전혀 다르다. 그래서 운영 대시보드의 핵심 성적표도 아래 다섯 줄로 쪼개어 걸어 둔다.

```text
authorized_recall@k      = allowed gold found / allowed gold
approximation_loss       = scoped_exact_recall - scoped_ann_recall
policy_ordering_loss     = scoped_exact_recall - global_then_filter_recall
source_backed_precision  = cited supported answers / emitted answers
unknown_rate             = requests correctly withheld for insufficient proof / requests
```

여기서 `unknown_rate`(판단 보류 비율)가 올라갔다고 해서 무조건 검색팀을 다그쳐서는 안 된다. 원문 인용 구간이 빠졌거나 유효 기한이 지났거나 완결 재고가 없는 부정 질문 앞에서 에이전트가 섣부른 거짓말 대신 정직하게 브레이크를 밟은 건강한 결과일 수 있기 때문이다. 보류 사유를 `권한`, `최신성`, `개체 모호함`, `인용 구간 누락`, `부정 재고 불완전`, `순수 검색 미스` 여섯 칸으로 나누어 집계해야 개선 예산을 엉뚱한 곳에 쏟지 않는다.

## 24.3 graph join 뒤에는 provenance를 다시 확인한다

하이브리드 후보들을 지식 그래프와 조인하면 “문서 A에 개체 X가 등장하고 그래프에 `X → Y` 간선이 있다”는 멋진 다리가 놓인다. 하지만 23장에서 보았듯 앞단 추출기가 동명이인 `X`를 잘못 연결했거나 그 간선이 작년 구버전에서만 유효하던 선이었다면, 그래프 조인은 오히려 가장 그럴듯한 오답을 빚어낸다. 그래서 후보에서 최종 답변까지 올라가는 다섯 계단은 각각 독립된 타입 객체로 검증을 거쳐야 한다.

```text
Candidate(chunk, score, indexSnapshot)
  -> AdmissibleRecord(record, policyDecision, policyRevision)
  -> TemporalFact(subject, predicate, object, validInterval, graphSnapshot)
  -> SourceBackedFact(..., sourceRevision, spanLocator)
  -> Answer(claim, supportingFactIds, synthesisRevision)
```

이 계단 구조의 핵심은 `정책 판정`과 `원본 버전`을 프롬프트 속 자연어 당부 말씀으로만 넘기지 않고 코드의 구조화된 필드로 붙들어 두는 것이다. 그래야 중간에 취소나 재시도가 일어나거나 리랭커 모델을 새것으로 갈아 끼우더라도 입장 자격 심사를 흔들림 없이 다시 수행할 수 있다.

### speculation은 기본값이 아니다

14장에서 계산했듯 여러 질의 재작성과 여러 색인·그래프 경로를 동시에 쏘아 올리는 병렬 확장(`fan-out`)은 조건이 맞을 때만 지연을 줄여 준다. 세 갈래가 결국 똑같은 문서 조각 하나를 들고 돌아오는데 뒷단 검증기가 세 갈래의 긴 출력을 전부 읽어야 한다면 일은 세 배로 하고 건진 고유 근거는 하나뿐이다. 공용 색인 샤드와 리랭커 GPU 대기열을 함께 쓰고 있다면 응답 시간조차 줄지 않고 줄만 길어진다.

다중 검색 확장을 기본값으로 켜려면 아래 다섯 가지 조건을 실제 운영 숫자로 먼저 입증해야 한다.

1. 각 갈래가 실제로 서로 다른 실패 사각지대(예: 정확한 에러 코드 vs 의미 풀어 쓰기)를 메우는가?
2. 첫 번째 **적격 근거**가 확보된 즉시 나머지 패자 갈래들이 실제로 취소되어 멈추는가?
3. 뒷단 검증기에 들어가는 입력이 날것의 갈래 출력 합산이 아니라 출처 보존 중복 제거를 거친 깔끔한 근거 묶음인가?
4. 모든 외부 쓰기 효과는 검색 갈래 내부가 아니라 별도의 단일 확정 게이트 뒤에 격리되어 있는가?
5. 꼬리 지연(`p95`/`p99`), 패자 잔여 연산량, 큐 대기 시간, 고유 적격 수확량이 직렬 기준선보다 실제로 더 나은가?

## 24.4 실행 설계: query plan을 관측 가능한 계약으로 만든다

하이브리드 검색 요청 한 건이 지나갈 때마다 아래 여섯 가지 조사 산출물(`artifact`)이 남도록 설계하면 어떤 기묘한 오답도 5분 안에 역추적할 수 있다.

|artifact|필수 필드|조사에 쓰는 질문|
|---|---|---|
|retrieval plan|query digest, rewrite ID, lexical/dense revision, snapshot, k/visit budget|무엇을 어느 index에서 찾았나|
|candidate ledger|candidate ID, per-retriever rank/score, dedup key|왜 이 후보가 context에 들어왔나|
|admission receipt|principal scope, policy revision, decision time|누가 읽기를 허용했나|
|graph proof path|hop tuple, graph snapshot, valid interval|관계와 시간은 무엇인가|
|citation ledger|source revision, span locator, quote/synthesis mapping|답의 어느 부분을 어디서 뒷받침하나|
|final decision|answer/unknown, rejection reasons, model revision|왜 단정하거나 보류했나|

물론 이 모든 내부 기록을 언어 모델 프롬프트에 다 욱여넣으라는 뜻이 아니다. 민감한 보안 정책 세부 사유는 보호된 감사 저장소에 두고 모델에게는 최소한의 적격 근거만 건네며, 관측 추적에서도 개인정보와 비밀키를 철저히 마스킹한다.

## 24.5 실습: hybrid pipeline의 두 가지 의도적 실패

22장의 반례 픽스처 위에서 어휘 검색과 벡터 검색을 출처 기준으로 중복 제거해 합치고 리랭커와 시간·출처 게이트를 통과시키는 파이프라인을 세운다.

```python
# 의사 코드: 각 후보에 retriever provenance를 보존한 채 합친다.
candidates = deduplicate(lexical(scope, q) + dense(scope, q), key=canonical_span)
ranked = rerank(q, candidates)
answerable = [x for x in ranked if x.valid_as_of(as_of) and x.has_source_span]
```

그 위로 네 가지 고장을 하나씩 차례로 흘려보낸다.

1. **구식 만점 후보(`stale source`)**: 리랭커가 1등으로 뽑아 올리는 최고점 후보의 `validTo`를 어제 날짜로 바꾼다. 시간 검문소가 가차 없이 탈락시켜야 한다.
2. **출처 끊긴 간선(`missing provenance`)**: 지식 그래프 연결선은 남겨 두되 원본 `sourceSpan` 좌표를 지운다. 간선 하나만 믿고 인용 가능한 사실로 승격되면 불합격이다.
3. **불완전 부정 재고(`incomplete negative inventory`)**: 승인 간선과 완결 재고 선언을 함께 지운다. 반환값은 `false`가 아니라 `unknown`이어야 한다.
4. **쌍둥이 다중 확장(`duplicate fan-out`)**: 세 갈래가 모두 똑같은 조각을 찾아오게 만든다. 갈래 수 `3`이 아니라 고유 적격 수확량이 `1`로 찍히는지 확인한다.

## 24.6 비용은 평균 latency가 아니라 임계 경로와 꼬리에서 결정된다

하이브리드 파이프라인의 총 응답 시간은 개별 검색기들의 평균 시간을 단순히 더한 값이 아니다. 어휘 검색과 벡터 검색을 나란히 병렬로 띄우면 첫 단계의 이상적인 소요 시간은 둘 중 더 늦게 끝나는 쪽인 $\max(T_{lex}, T_{dense})$에 가까워 보인다. 하지만 뒤에서 같은 CPU·GPU·벡터 샤드·리랭커 배치 대기열을 나눠 쓰고 있다면 한 갈래가 벌인 과도한 확장이 옆 갈래의 대기열 체류 시간($T_{queue}$)을 길게 늘려 놓는다.

$$
T_{end} = T_{admission} + \max(T_{lex},T_{dense}) + T_{merge} + T_{rerank} + T_{verify} + T_{queue}.
$$

위 회계 식에서 $T_{queue}$는 모든 단계 사이사이에 숨어 꼬리 지연(`p99`)을 키우는 주범이다. 취소 신호가 실제 원격 워커까지 전달되지 않으면 이미 탈락한 패자 갈래의 잔여 연산이 바로 다음 고객 요청의 앞길을 가로막는 대기열이 된다. 따라서 HTTP 전체 왕복 시간 하나만 재지 말고 요청 시작·큐 진입·후보 준비·검문 판정·취소 확인 시각을 마디마디 끊어 기록해야 어디서 꼬리가 길어졌는지 잡아낼 수 있다.

|비용 항목|낮추는 선택|뒤따르는 위험|반드시 함께 볼 지표|
|---|---|---|---|
|dense 후보 수|작은 `k`·작은 visit budget|admissible gold miss|scoped exact overlap|
|rerank 길이|작은 candidate window|조건·예외 span 탈락|source-backed recall|
|fan-out branch|동시 rewrite·다중 shard|queue contention·중복 evidence|unique yield / cancelled work|
|graph hop 수|짧은 path 우선|필요한 provenance 생략|hop별 span coverage|
|validation|비동기 처리|답이 gate보다 먼저 나감|admission-before-emission violation|

특히 맨 아랫줄의 유혹—속도를 높인다며 검증 게이트를 비동기로 빼고 답변부터 먼저 화면에 쏘아 보내는 선택—은 검문소를 아예 철거한 것과 다름없으므로 `검문 전 출력 위반(admission-before-emission violation)` 지표로 철저히 감시해 `0건`을 유지해야 한다.

### tail experiment: 한 변수만 바꾼다

꼬리 지연 실험을 설계할 때는 정책과 문서 스냅샷을 똑같이 못 박고 예열된 캐시(`warm cache`)와 빈 캐시(`cold cache`)를 섞지 않으며, 타임아웃 실패 요청을 통계에서 슬쩍 빼지 않은 채 아래 네 계단을 공정하게 비교한다.

1. 어휘 검색 단독(`lexical only`) — 정확한 식별자와 에러 코드 질의 기준선.
2. 벡터 검색 단독(`dense only`) — 풀어 쓴 표현 질의 기준선.
3. 합집합 + 리랭커(`union + rerank`) — 결합이 실제로 고유 근거 수를 늘리는지 측정.
4. 합집합 + 타입 그래프 조인 + 출처 검문소 — 실제 운영 답변 송출 경로.

검증 단계를 빼먹어 빨라진 경로와 검증을 다 지킨 경로의 `p99`를 단순 속도 경쟁으로 비교하는 것은 반칙이다.

```mermaid
flowchart TD
  Q[동일 query·scope·snapshot] --> A[serial lexical baseline]
  Q --> B[serial dense baseline]
  Q --> C[parallel union]
  C --> D[dedup]
  D --> E[rerank]
  E --> F[typed/time/span gate]
  A --> M[측정 ledger]
  B --> M
  F --> M
  M --> N[p50/p95/p99 + admissible yield]
```

## 24.7 순서 실험은 정답 수뿐 아니라 누출 표면을 비교한다

똑같은 문서 집합 위에서 `전체 검색 → 필터`와 `범위 고정 → 검색`을 맞비교할 때는 정답 재현율뿐 아니라 **기밀 누출 표면(`leakage surface`)**을 함께 채점표에 올려야 한다. 앞의 순서는 금지된 문서가 후보 장부, 캐시 열쇠, 리랭커 입력, 처리 시간 편차에 흔적을 남기지만 뒤의 순서는 애초에 탐색 우주에서 금지 문서를 지우고 출발한다.

|실험군|허용 문서 recall|금지 candidate 노출|tail 위험|허용 가능한 결론|
|---|---:|---:|---:|---|
|global→filter|별도 측정|ID·count·score·timing|높음|안전한 prefilter의 대체가 아님|
|scope→exact|기준선|0을 목표|중간|encoder/chunk 진단의 기준|
|scope→ANN|exact와 비교|0을 목표|budget 의존|근사 손실을 수치화|
|scope→hybrid→gate|answer 기준 측정|0을 목표|reranker·join 의존|운영 candidate 경로|

캐시 역시 이 순서 규율 안에 들어와야 한다. 권한 철회나 원본 문서 폐기는 캐시 만료 시간(`TTL`)이 다 되기를 느긋하게 기다려 줄 수 있는 변화가 아니므로 정책 버전과 스냅샷 세대가 바뀌는 즉시 캐시 열쇠가 무효화되어야 한다. 또한 검색 갈래 안에서 감사 로그 쓰기나 캐시 채우기 같은 부수 효과를 직접 일으키면 취소된 뒤에도 흔적이 남으므로 검색 갈래는 철저히 순수 읽기 전용으로 묶어 둔다.

## 24.8 운영자가 보는 진단 카드

새벽에 하이브리드 검색 경보가 울렸을 때 수십 개 그래프를 한꺼번에 펼치지 말고 아래 다섯 문항을 위에서 아래로 짚어 내려가면 헛손질 없이 범인을 잡는다.

1. 정식 `답변` 비율이 줄고 `unknown` 보류가 늘어난 것인가, 아니면 틀린 답이 나간 것인가? 두 현상을 하나의 ‘실패율’로 섞지 않는다.
2. 범위 고정 정밀 검색 기준선조차 정답을 놓쳤는가? 그렇다면 색인이나 리랭커가 아니라 인코더·청킹·원본 데이터·권한 범위 문제다.
3. 정밀 검색은 찾았는데 `ANN`만 놓쳤는가? 색인 빌드 버전, 양자화 압축, 방문 예산(`hnsw_ef`), 샤드 건강 상태를 본다.
4. 후보 목록에는 잘 올라왔는데 뒷단 게이트가 거절했는가? 정책·시간·개체·인용 구간 중 어느 사유 코드가 막았는지 본다.
5. 정확도는 그대로인데 `p99` 꼬리 지연만 튀었는가? 큐 대기 시간, 패자 취소 확인 지연, 공용 리랭커 GPU 포화도를 본다.

이 5단계 진단 카드가 현장에서 특히 귀한 이유는, 원인을 모른 채 검색기를 하나 더 덧대는 처방이 대개 증상만 잠시 가리고 병을 키우기 때문이다. 벡터 검색 누락에 엉뚱하게 그래프 홉을 늘리거나 정책 거부 문제에 비싼 리랭커를 추가하면 요금과 지연만 두 배가 되고 진짜 원인은 그대로 남는다.

### 비보장

- 결합(`fusion`) 점수가 높다고 해서 서로 독립된 근거가 여러 개 모였다는 뜻은 아니다.
- 병렬 검색 확장이 항상 전체 응답 시간을 줄여 주지는 않으며 공유 병목 위에서는 오히려 꼬리 지연을 악화시킨다.
- 캐시 적중(`cache hit`)이 현재 호출자와 최신 정책·버전 아래에서도 여전히 적격 근거라는 보장은 아니다.
- 평균 지연 시간(`mean latency`) 단축이 `p99` 안정, 취소 잔여 작업 해소, 보안 누출 표면 감소를 뜻하지는 않는다.

## 24.9 분산 검색과 정책 투영이 만날 때

단일 서버를 넘어 여러 복제 노드로 구성된 실제 분산 벡터 검색 클러스터에서는 어떤 일이 벌어질까? Qdrant `v1.19.0` 프로세스 세 개로 단일 샤드·복제본 3개·쓰기 일관성 정족수(`write consistency factor`) 2인 로컬 클러스터를 직접 띄워 시험해 보았다. 노드 하나를 강제 종료한 동안에도 살아남은 두 노드는 기존 문서와 새 문서를 정상 조회했고, 죽었던 노드를 다시 살려내자 세 노드의 가시 문서 집합이 `[101, 202, 303]`으로 깔끔히 수렴했다. 물론 이는 프로세스 1대 재시작 관측일 뿐 임의의 네트워크 단절에서의 엄격한 선형화 가능성(`linearizability`) 증명은 아니다.

그래서 두 번째 실험에서는 네트워크 네임스페이스를 갈라 노드 한 대를 나머지 과반수 두 대와 양방향으로 완전 격리(`partition`)시켜 보았다. 격리된 외톨이 노드에 정족수 1짜리 느슨한 읽기를 보내자 `200 OK`로 옛 데이터를 돌려주었지만, 전체 일관성(`consistency=all`) 읽기와 강한 쓰기는 `500` 오류로 정직하게 멈췄다. 과반수 두 대 쪽에서는 `consistency=all` 읽기는 실패하고 정족수 2를 만족하는 강한 쓰기는 성공했으며 격리 해제 뒤 세 노드가 다시 하나로 수렴했다. Qdrant의 [read resolve 경로](https://github.com/qdrant/qdrant/blob/74f3e85b9473c62560006c043e13737ce6b48412/lib/collection/src/shards/replica_set/execute_read_operation.rs#L83-L108) 소스를 읽어 보면 읽기 일관성 모드마다 요구하는 응답 노드 수와 결과 병합 규칙이 어떻게 달라지는지 직접 확인할 수 있다.

여기서 에이전트 보안에 가장 치명적인 세 번째 반례가 등장한다. 바로 **뒤처진 정책 투영(`stale policy projection`)**이다. 네트워크가 끊기기 직전 세대 `g1`에서는 해당 고객사 문서가 열람 허용(`allow`) 상태였는데, 끊긴 동안 과반수 노드 쪽에서 정책이 세대 `g2` 거부(`deny`)로 철회되었다고 하자. 이때 격리된 외톨이 노드에 세대 조건 없이 단순 테넌트 네이티브 필터만 걸어 질의하면 외톨이 노드는 옛날 `g1` 허용 문서를 아무 의심 없이 그대로 내어준다! 반면에 질의 조건에 **`policy_generation = g2` 세대 울타리를 함께 못 박은 질의**는 외톨이 노드에서도 즉시 빈 결과로 안전하게 문을 닫았고(`fail-closed`), 클라이언트 후처리 필터 방식은 이미 금지된 본문을 네트워크로 다 건네받은 뒤에야 지웠으므로 후보 노출을 막지 못했다.

```mermaid
sequenceDiagram
  participant C as Client
  participant M as Majority
  participant I as Isolated replica
  C->>M: policy g2 = deny (strong write)
  C->>I: native tenant filter, generation 없음
  I-->>C: stale g1 payload 반환
  C->>I: tenant filter AND generation=g2
  I-->>C: empty → unknown/fail closed
```

이 실험이 남기는 교훈은 묵직하다. **저장소의 읽기 일관성 옵션과 정책 세대 울타리는 서로 직교하는 별개의 안전장치다.** 강한 읽기 일관성은 몇 대의 복제본에 물어볼지를 정해 주지만 질의가 요구해야 할 최신 정책 세대 번호를 스스로 알아내 주지 못하며, 반대로 세대 필터는 뒤처진 복제본에서 구식 데이터 유출을 막아 주지만 과반수 노드의 가용성까지 만들어 주지는 않는다. 둘을 함께 엮어야 분산 검색이 안전해진다.

## 24.10 안전한 hybrid admission 식

5부 전체의 결론을 두 줄의 수식으로 매듭짓자. 벡터·키워드·그래프 후보를 넓게 합치는 `Fuse` 단계와 최종 근거로 허락하는 `A` 단계를 명확히 분리한다.

\[
C=\operatorname{Fuse}(C_{dense},C_{sparse},C_{graph})
\]

\[
A=\{x\in C\mid tenant(x)=u\land gen(x)=g^*\land valid(x,t)\land complete(source(x))\}
\]

윗줄의 `Fuse`는 놓치는 후보를 줄이는 검색 최적화이고, 아랫줄의 집합 $A$는 한 치도 양보할 수 없는 안전 계약이다. 결합 점수가 아무리 만점이어도 요구 세대 $g^*$와 어긋나거나 출처 완결성이 깨진 후보는 집합 $A$에 발을 들일 수 없다. 그리고 통과한 집합 $A$가 공집합(`빈 집합`)일 때 에이전트가 가야 할 길은 “그런 사실은 없습니다(`false`)”라는 거짓 단정이 아니라 `unknown` 보고, 복제 세대 재동기화, 권한 재확인 가운데 하나다.

### 운영자가 그대로 실행할 진단 순서

1. 매 검색 응답마다 실제로 응답한 복제 노드(`peer`), 일관성 모드, 컬렉션 세대 번호를 함께 기록한다.
2. 밀집 벡터·희소 키워드·그래프 각 검색기가 뽑은 원래 후보 ID를 순위 결합 뒤에도 지우지 않고 보존한다.
3. 색인 네이티브 필터 적용 전후의 개수 변화를 남기되 탈락한 금지 문서의 본문은 절대 외부 클라이언트로 내보내지 않는다.
4. 현재 기대하는 정책 세대(`expected policy generation`)를 검색 조건문에 직접 박아 넣고, 세대가 뒤처진 노드의 응답은 일반 0건이 아니라 `구식 세대(stale)` 상태로 분류한다.
5. 원본 파일 해시와 인용 구간 위치가 빠진 후보는 답변 생성기 프롬프트에 들어가기 전에 격리한다.
6. 색인 쓰기 타임아웃이나 `500` 에러를 자동 롤백으로 넘겨짚지 말고 논리 식별자로 저장소 상태를 다시 조회한다.
7. 장애 복구된 노드를 클러스터에 합류시킬 때는 단순 포트 응답(`readiness`)만 보지 말고 가시 문서 ID 집합과 세대 번호가 과반수 노드와 완전히 수렴했는지 확인한다.

### 과잉 일반화를 막는 실험 기록

프로세스 강제 종료, 양방향 네트워크 단절, 한쪽 방향만 끊기는 비대칭 패킷 유실, 디스크 멈춤은 저마다 전혀 다른 분산 고장이다. 한 가지 고장 실험에 통과했다고 다른 고장에서도 쿼럼이 완벽하다고 부풀려 적지 말자. 엔진 바이너리 커밋, 포트 토폴로지, 샤드·복제 설정, 일관성 파라미터, 고장 시작·종료 시각, 노드별 응답과 복구 후 수렴 상태를 빠짐없이 남겨야 “검색 결과가 어제와 달라졌어요”라는 모호한 제보를 근사 오차·뒤처진 투영·정책 거부·복제 가용성 네 칸으로 정확히 갈라 고칠 수 있다.

## 장을 닫기 전 체크리스트

- [ ] 어휘 검색·벡터 검색·순위 결합·리랭커의 출력이 모두 아직 검증 전인 `후보(Candidate)` 타입으로 다루어지는가?
- [ ] 범위와 권한 검사가 가능한 한 탐색 우주 자체를 먼저 좁히며, 불가피하게 후처리를 쓸 때 노출 위험과 보류 규칙을 명시했는가?
- [ ] 필터 순서 탓에 잃은 손실과 `ANN` 근사 탐색 탓에 잃은 손실을 별도 계기판으로 측정하는가?
- [ ] 지식 그래프의 모든 연결 홉마다 개체 표준 키, 화살표 방향, 유효 기간, 원문 인용 구간을 대조하는가?
- [ ] 다중 검색 확장의 성패를 띄운 갈래 수가 아니라 새로 확보한 고유 적격 근거 수와 꼬리 지연(`p99`)으로 채점하는가?
- [ ] 취소된 패자 갈래의 잔여 연산량과 큐 대기 시간을 평균값이 아닌 `p95`/`p99`와 함께 감시하는가?
- [ ] 근거가 부족할 때 억지 추측 답변 대신 `unknown`과 구체적 사유 코드를 남기는가?
- [ ] 기대 정책 세대, 원본 해시, 인용 좌표가 빠진 후보를 외부 효과 경계 앞에서 확실히 가로막는가?
- [ ] 검색된 후보가 실제 외부 행동 근거로 승격될 때 그래프·벡터·정책 세대가 모두 일치하는지 최종 고정하는가? ([45장](./45-ontology-agent-control-plane.md))

## 원전

- [Faiss FAQ](https://github.com/facebookresearch/faiss/wiki/FAQ)
- [RDF 1.1 Semantics](https://www.w3.org/TR/rdf11-mt/)
- [SPARQL 1.1 Query](https://www.w3.org/TR/sparql11-query/)
- [PROV-O](https://www.w3.org/TR/prov-o/)
