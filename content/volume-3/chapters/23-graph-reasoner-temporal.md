# 23장 그래프·추론·시간 질의: 연결을 증명으로 오인하지 않는 법

> **이 장의 킥** — 지하철 노선도에서 두 역이 두 정거장 만에 이어져 있다고 해서 앞 역이 뒤 역의 고장을 일으켰다는 인과관계가 증명되지는 않으며, 노선도에 아직 안 그려진 마을이 현실에 존재하지 않는 것도 아니다. 지식·출처·실행·권한 **네 종류의 그래프**를 갈라놓고 열린 세계(`open-world`)의 빈칸과 시간 스냅샷, 검증 유보(`SHACL null`)를 정직하게 다루어야 그래프 RAG가 설득력 있는 허구 제조기가 되지 않는다.
>
> - **왜 읽는가:** 동명이인이나 같은 약어를 쓰는 두 고객사를 하나의 노드로 잘못 합쳐(`entity merge`) 엉뚱한 승인 경로를 만들어 내거나, 그래프에 간선이 없다는 이유만으로 “승인 기록 없음(`false`)”이라 단정하는 추론 사고를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — GraphRAG, 온톨로지(`RDF`/`SPARQL`/`SHACL`), 시점 기준(`as-of`) 지식 그래프 질의를 에이전트의 근거 검증 계층에 도입하려 할 때 · **건너뛰어도 될 때** — 그래프 추론과 시간 스냅샷 규칙은 이미 잡혀 있고 키워드·벡터·그래프 세 검색기를 어떤 순서로 결합해 운영 파이프라인을 완성할지 궁금하다면 [24장](./24-hybrid-retrieval.md)으로 넘어가도 좋다.

벡터 검색이 넓은 바다에서 관련 있어 보이는 문서 후보들을 그물로 건져 올렸다면, 그래프(`graph`)는 그 후보들을 **개체 신원·관계의 방향·유효 시간·원본 출처**라는 촘촘한 틀에 맞추어 걸러 내는 데 강점이 있다. 하지만 시스템에 지식 그래프를 붙였다고 해서 추론이 마법처럼 늘 참이 되거나, 두 노드 사이에 선(`edge`)이 안 보인다고 현실에서 거짓이 되거나, 출처 연결선이 있다고 세상의 모든 반례를 다 모았다는 완결성이 생겨나지는 않는다. 그래서 이 장은 그래프 질의를 “에이전트가 얼마나 많은 지식을 아는가”가 아니라 **“정확히 어떤 전제와 스냅샷 아래에서 무엇을 판정했는가”**라는 엄격한 눈으로 읽는다.

## 23.0 네 graph를 구별한다

하나의 에이전트 서비스 안에는 똑같이 ‘그래프’라고 부르지만 꼭짓점과 화살표의 뜻이 완전히 다른 네 종류의 그래프가 나란히 살아 숨 쉰다.

|구조|node와 edge가 뜻하는 것|답할 수 있는 질문|답할 수 없는 질문|
|---|---|---|---|
|knowledge graph|entity와 typed fact|누가 무엇과 어떤 관계인가|추출 오류가 없다는 보장|
|provenance graph|entity, activity, agent의 유래|이 claim은 어느 revision/span에서 왔는가|모든 source를 수집했다는 보장|
|execution graph|task, tool call, retry, effect|어떤 실행이 어떤 effect를 일으켰는가|사실 진술의 진위|
|authorization graph|principal, role, resource, delegation|누가 어떤 action을 할 수 있는가|검색 relevance|

```mermaid
flowchart TB
  Q[question + principal + as-of] --> R[retrieval candidate]
  R --> K[knowledge graph<br/>typed entity join]
  Q --> Z[authorization decision<br/>policy revision]
  K --> T[temporal filter<br/>valid interval]
  Z --> T
  T --> P[provenance graph<br/>source revision + span]
  P --> D{enough evidence?}
  D -->|yes| A[citable answer]
  D -->|no| U[unknown / escalate]
  A --> E[execution graph<br/>only if an action follows]
```

똑같은 `Document-42`라는 꼭짓점이 네 그래프에 모두 등장하더라도 화살표의 이름표를 생략한 채 뭉뚱그려 이어 붙이면 위험한 합선이 일어난다. “검색에서 그 문서가 뽑혔다”는 연결선과 “그 문서가 이 사용자에게 삭제 권한을 부여한다”는 연결선은 하늘과 땅만큼 다른 술어(`predicate`)다.

## 23.1 open world: 없는 edge는 false가 아니다

앞 장들에서도 만났듯 시맨틱 웹 `RDF`의 표준 의미론은 우리 눈에 관측되지 않은 삼중항(`triple`)을 성급히 거짓으로 닫지 않는 **열린 세계 가정(`open-world assumption`)** 위에 서 있다. 그래프 저장소를 뒤졌더니 `ex:Ticket42 ex:hasExternalApproval ?x`라는 승인 간선이 한 줄도 안 나왔다는 ‘관측’에서 “따라서 42번 티켓은 외부 승인을 받은 적이 없다!”라는 ‘부정 사실’로 건너뛰려면, 반드시 **“세상의 모든 외부 승인이 빠짐없이 이 그래프에 적재되어 있다”는 완결 재고(`complete inventory`) 전제**가 다리를 놓아 주어야 한다.

코드 리뷰에서 이 다리가 빠진 비약을 즉시 잡아내려면 그래프 판정 함수의 반환값을 참·거짓 두 칸 대신 아래 세 값(`3-valued logic`)으로 설계하는 편이 가장 확실하다.

```text
true     : 명시된 source와 temporal scope에서 supporting edge를 확인
false    : 완결 재고가 같은 scope에서 counter-edge/부재를 판정
unknown  : edge가 관측되지 않았거나 재고의 범위·완결성이 부족
```

그래프 질의 언어인 SPARQL의 `FILTER NOT EXISTS` 구문 역시 “지금 내가 열어 놓은 질의 데이터셋 안에서 해당 패턴이 안 보인다”는 집합 연산일 뿐, 현실 세계에서 그 사실이 거짓임을 선포하는 마법 도장이 아니다. 쿼리를 짤 때마다 [SPARQL 1.1 Query](https://www.w3.org/TR/sparql11-query/) 표준의 데이터셋 범위와 `GRAPH`, `NOT EXISTS`가 맞물리는 정확한 의미를 먼저 확인해야 하는 이유다.

### named graph와 default graph는 서로 바꿔 쓸 수 없다

이름 붙은 그래프(`named graph`) 기능을 쓰면 출처별·고객사별·버전별·적재 배치별로 그래프 방을 깔끔하게 칸막이해 나눌 수 있다. 그런데 주의할 점은 방 이름을 지정하지 않았을 때 조회되는 기본 그래프(`default graph`) 안에 무엇이 들어 있는지가 저장소 엔진 설정과 쿼리의 데이터셋 선언절에 따라 천차만별로 달라진다는 사실이다. 어떤 저장소는 모든 이름 붙은 방들의 합집합을 기본 그래프로 보여 주고, 어떤 저장소는 텅 빈 방을 기본 그래프로 둔다.

따라서 “SPARQL 쿼리를 날렸는데 결과가 0건이에요!”라는 장애를 조사할 때는 쿼리 패턴 문법만 뜯어고치기 전에 내가 지금 어느 방(`named` / `default` / `union`)을 열어 놓고 찾았는지부터 확인해야 한다.

|증상|성급한 해석|먼저 확인할 것|
|---|---|---|
|결과가 비었다|사실이 없다|dataset, `GRAPH`, tenant/revision scope, timeout|
|결과가 너무 많다|추론기가 과잉 추론한다|default union, graph isolation, duplicate source revision|
|다른 실행과 결과가 다르다|SPARQL nondeterminism|snapshot ID, load order, inference profile, parameter bytes|

## 23.2 rule, tableaux, SHACL은 같은 검증기가 아니다

온톨로지와 그래프 생태계에서 흔히 쓰이는 세 가지 추론·검증 도구는 저마다 푸는 질문이 전혀 다르다. **RDFS/OWL RL 규칙 추론기**는 명시된 규칙을 따라 숨은 함의(`entailment`, 예: “A가 B의 하위 부서이면 A 소속 직원은 B 소속이기도 하다”)를 새로 펼쳐 늘린다. **OWL DL 타블로(`tableaux`) 추론기**는 개념 정의들 사이에 논리적 모순이 없는지 만족 가능성(`satisfiability`)을 따진다. 반면에 **SHACL**은 지금 들어온 데이터 노드가 필수 항목과 자료형 모양(`shape`) 제약을 제대로 갖췄는지 검사하는 서식 검문소다. 세 도구는 서로를 보완할 뿐 어느 하나가 다른 둘의 빈자리를 자동으로 메워 주지 못한다.

|도구|주 질문|성공이 뜻하는 범위|성공이 뜻하지 않는 것|
|---|---|---|---|
|RDFS/OWL RL rules|무슨 triple이 entail되는가|선택한 profile의 rule closure|원 source의 진실·모든 OWL DL 결론|
|OWL DL tableaux|OWL DL 지식 모델이 만족 가능한가|선택한 DL semantics의 consistency 판단|운영 데이터의 policy authorization|
|SHACL|data node가 shape를 만족하는가|지원되는 constraint의 validation|world closure·완전한 vocabulary 차단|

특히 실무에서 조심할 함정은 추론 엔진이 내가 요청한 고급 추론 프로파일을 지원하지 못할 때 에러를 내는 대신 슬그머니 단순 `RDFS`나 추론 없음(`no-inference`) 모드로 낮춰(`fallback`) 돌려 버리는 경우다. 자동 검증 파이프라인(CI)에는 반드시 **요청한 프로파일(`requested_profile`)과 엔진이 실제로 수행한 프로파일(`profile_used`) 두 가지를 나란히 기록**해야 설정 오타가 ‘모순 없음 통과’로 둔갑하는 일을 막을 수 있다.

### SHACL의 `null`은 통과가 아니다

SHACL 검증기가 자신이 해석할 수 없는 제약 조건이나 타깃을 만났을 때 `conforms: false` 대신 `conforms: null`(판정 불능)과 건너뛴 제약 개수(`skipped constraints`)를 돌려줄 때가 있다. 여기서 `null`은 합격이 아니라 **심사 유보**다. 따라서 안전한 입장 문지기는 오직 `conforms == true`이면서 동시에 건너뛴 제약이 정확히 `0개`일 때만 통과 도장을 찍어야 한다.

```mermaid
flowchart LR
  I[RDF data] --> L[load]
  L --> S[SHACL report]
  S -->|true and no skipped| Q[SPARQL integrity query]
  S -->|false| F[reject + report]
  S -->|null or skipped| U[unknown; deny or escalate]
  Q -->|empty violation rows| P[policy-specific pass]
  Q -->|rows returned| F
```

또한 SHACL 서식 검사를 `true`로 완벽히 통과했다고 해서 서식표에 적지 않은 엉뚱한 추가 속성까지 하나도 없다는 뜻은 아니며, 서식 통과증을 보안 접근 제어 허가증으로 돌려 써서도 안 된다.

## 23.3 시간은 filter 하나가 아니라 snapshot 계약이다

시간 조건 질의(`temporal query`)를 제대로 다루려면 요청에 기준 시각 `asOf=2026-09-01T...` 한 줄만 넘겨서는 부족하다. 그 사실이 **현실 세계에서 효력을 갖는 유효 시간(`valid time`)**과 **우리 시스템이 그 사실을 수집해 알게 된 기록 시간(`transaction/ingestion time`)**, 원본 문서 버전, 그래프 스냅샷 번호 네 가지를 구분해 잡아야 한다. 어제 일어난 장애 조치가 오늘 아침에야 뒤늦게 일지에 기입되었다면 유효 시간은 어제지만 시스템 수집 시간은 오늘이기 때문이다.

```sparql
SELECT ?claim ?span WHERE {
  GRAPH ?g {
    ?claim :about :Policy42 ; :validFrom ?from ; :sourceSpan ?span .
    OPTIONAL { ?claim :validTo ?to }
  }
  FILTER (?from <= ?asOf && (!BOUND(?to) || ?asOf < ?to))
}
```

위 SPARQL 예제를 실제 운영에 쓸 때는 변수 `?g`가 정확히 어느 고객사의 어느 승인된 스냅샷 방만 가리키는지 바깥에서 단단히 묶어 주어야 남의 고객사 그래프와 섞이지 않는다. 또한 종료 시각 `validTo`가 경계 시각을 포함하는지(`<=`) 빼는지(`<`), 시간대(`timezone`)가 모두 `UTC`로 통일되었는지도 API 계약에 못 박아 둔다.

### source-backed path의 최소 단위

그래프를 두세 다리 건너(`multi-hop`) 얻어 낸 답변이라면 건너간 다리 한 칸(`hop`)마다 반드시 아래 여덟 가지 신분증이 빠짐없이 남아 있어야 한다.

```text
(subject, predicate, object, direction, valid interval,
 source revision, span locator, extraction/curation method)
```

두 개체를 잇는 경로가 두 칸으로 짧다고 해서 인과성이 생기는 것은 아니다. `보고서 A가 서비스 B를 언급함`과 `서비스 B가 장애 C를 언급함` 두 다리를 이었다고 해서 `A가 C를 일으켰다`는 결론은 절대 나오지 않는다. 인과관계를 답하려면 관계 술어 자체가 인과를 뜻해야 하고 화살표 방향·시간 선후·원본 출처가 그 인과를 직접 뒷받침해야 한다.

## 23.4 실습: 빈 결과·null·profile fallback을 서로 다른 실패로 만든다

명령줄 도구(CLI)로 그래프 적재(`load`) → `SHACL` 검증 → `SPARQL` 무결성 질의를 차례로 돌릴 때는 세 단계가 실제로 똑같은 저장소 인스턴스를 바라보고 있는지부터 확인해야 한다. 메모리 기반 단발성 프로세스를 세 번 따로 띄우면 세 번째 질의 프로세스는 텅 빈 새 메모리를 보고 “위반 건수 0건!”이라며 거짓 합격을 외치기 쉽다.

따라서 실습의 진짜 합격 조건은 셸 종료 코드 `exit 0` 하나가 아니라 아래 네 줄이다.

1. 모든 명령 응답 봉투에 파싱·실행 에러가 0건인가?
2. SHACL 보고서의 `conforms`가 명시적 `true`이고 건너뛴 제약이 `0`인가?
3. ‘규칙 위반 행을 찾아라’라는 무결성 질의가 정상 실행된 결과로 빈 배열을 돌려주었는가?
4. 실행한 쿼리 원문, 적재 순서, 원본 해시, 실제 적용된 추론 프로파일이 매니페스트에 기록되었는가?

특히 배치 인터페이스에 쿼리 문자열 대신 `.rq` 파일 경로 문자열을 잘못 넘겨 난 구문 에러를 ‘위반 0건’으로 오독하지 않도록 반례 테스트를 꼭 한 줄 넣어 두자.

## 23.5 추출은 사실의 복사가 아니라 가설 생성이다

언어 모델이나 정보 추출기를 돌려 자연어 문서에서 `(주어, 술어, 목적어)` 삼중항을 뽑아냈다고 해서 그래프가 현실 세계를 거울처럼 그대로 복제한 것은 아니다. 추출기는 문장과 표를 관계 **후보(가설)**로 바꿀 뿐이고, 개체 연결기(`entity linker`)는 텍스트 속 이름을 표준 개체 ID에 어림잡아 매달 뿐이다. 두 단계 모두 늘 흔들린다. 본문 속 `"Apple"`이 IT 기업인지 과일인지 사내 프로젝트 암호명인지, `"owner"`라는 단어가 법적 소유권자인지 당직 운영자인지 코드 작성자인지는 문서 맥락마다 다르다.

그래서 추출된 모든 그래프 간선에는 최소한 아래 여섯 가지 꼬리표를 달아 두어야 한다.

|필드|목적|없을 때 생기는 오답|
|---|---|---|
|`assertionId`|원자 주장 식별|재추출 뒤 어느 사실이 바뀌었는지 모름|
|subject/object canonical key|동명이인·별칭 분리|서로 다른 고객과 조직을 조인|
|predicate vocabulary revision|관계 의미의 버전 고정|`owner` 의미가 바뀌어도 같은 edge로 취급|
|confidence와 extraction method|자동 추출·수동 검토 구분|약한 후보를 승인 근거로 사용|
|source revision/span|검토 가능한 원문 위치|수정된 문장의 낡은 edge가 남음|
|valid/observed interval|현실 시간과 수집 시간 분리|정정을 과거 사실로 오해|

모델이 매긴 추출 확신도 점수가 `0.95`를 넘었다고 해서 그 후보 간선을 곧장 권한 그래프의 정식 인가 간선으로 자동 승격시키면, 모델의 동명이인 착각 하나가 곧바로 권한 탈취 보안 버그로 직결된다. 민감한 술어는 반드시 사람의 원문 대조 검수를 거쳤거나 정형 원본에서 결정론적 파서가 뽑아냈다는 조건이 붙어야만 정식 간선으로 받아 준다.

### entity resolution의 세 가지 안전한 결과

개체 연결(`entity resolution`)의 결과는 `일치함`과 `불일치` 두 칸이 아니라 **`정확히 일치(exact)`, `모호함(ambiguous)`, `미등록 개체(unresolved)`** 세 칸이어야 한다. 만약 두 고객사가 우연히 똑같은 영문 세 글자 약어를 쓰고 있을 때 연결기가 `모호함`으로 멈추는 대신 점수가 살짝 더 높은 한쪽 회사 ID에 억지로 갖다 붙여 버리면, 그 뒤를 잇는 다중 홉 그래프 탐색은 A사의 구매 요청서와 B사의 임원 승인서를 한 줄로 매끄럽게 엮어 **소름 끼치도록 설득력 있는 가짜 근거 경로**를 창조해 낸다. 경로가 짧고 점수가 높을수록 사람 눈에는 오히려 더 완벽한 진짜처럼 보이기 때문에 더욱 치명적이다.

```mermaid
flowchart LR
  S[원문 span] --> X[mention 추출]
  X --> C{canonical 후보}
  C -->|하나, 강한 식별자| E[exact link]
  C -->|여러 개| A[ambiguous: 질문·scope 추가]
  C -->|없음| U[unresolved: 새 entity 후보]
  E --> V[typed edge + source span]
  A --> N[답 보류 또는 사용자 확인]
  U --> Q[격리된 추출 후보]
```

권한 부여·대금 지급·의료 기록처럼 사고 비용이 막대한 영역에서는 같은 대상을 둘로 쪼개 놓는 실수(`false split`)보다 남남인 두 대상을 하나로 잘못 합치는 실수(`false merge`)의 대가가 비교할 수 없을 만큼 비싸므로 의심스러울 때는 언제나 `모호함(ambiguous)`으로 보류하고 되물어야 한다.

## 23.6 drift는 graph가 오래되었다는 한마디보다 구체적이다

그래프가 현실과 어긋나는 현상(`drift`)은 막연히 “데이터가 낡았다”는 한마디보다 훨씬 구체적인 네 갈래로 일어난다. 원본 문서 내용이 바뀐 **원본 변화(`source drift`)**, 관계 술어와 서식의 뜻이 바뀐 **스키마 변화(`schema drift`)**, 조직 합병·분할로 표준 ID가 바뀐 **개체 변화(`entity drift`)**, 그리고 추론 엔진 버전이나 프로파일이 바뀐 **추론 변화(`inference drift`)**다.

|변화|반드시 기록할 비교쌍|재계산 범위|안전한 기본값|
|---|---|---|---|
|source revision|old/new digest, changed span|그 span에 의존한 assertion|낡은 edge를 current answer에서 제외|
|predicate 정의|vocabulary revision, mapping|해당 predicate를 쓴 path|호환 mapping이 검토될 때까지 unknown|
|entity merge/split|old/new canonical key|link와 downstream join|과거 path를 새 identity로 자동 승계하지 않음|
|reasoner/profile|requested/actual profile, version|derived triple과 validation report|새 closure를 별 snapshot으로 저장|

문서 삭제와 철회 역시 중요한 변화다. 오늘 규정집에서 옛 문장이 삭제되었다고 해서 지난달에 그 규정을 근거로 적법하게 처리했던 역사적 사실까지 없었던 일이 되지는 않는다. 그래서 지금 당장 질문에 답하는 **현재 서빙 그래프**와 과거 실행 근거를 보존하는 **추가 전용 출처 감사 원장(`provenance ledger`)**의 보존 정책을 두 벌로 나누어야 한다. 서빙 그래프에서는 철회된 간선을 즉시 내려 오늘 답변에 안 쓰이게 막되, 감사 원장에는 지난달 어느 실행이 몇 번 버전 간선을 읽고 판단했는지 그대로 남겨 두어야 사후 감사가 가능하다.

### SHACL `null`과 profile fallback의 운영 절차

운영 파이프라인에서 검증 결과가 `null`, `skipped`, `unsupported`로 찍히면 절대 성공 카운터를 올리지 않고 아래 의사 코드처럼 파생 주장을 즉시 격리한 뒤 해당 결론을 `unknown`으로 닫는다.

```text
accept validation only if
  report.conforms is true
  and report.skipped_constraints == 0
  and resolved_profile == requested_profile
  and snapshot_digest == expected_snapshot_digest
else
  quarantine the derived assertions; return unknown for dependent claims
```

### 비보장

- 추출기의 확신도 점수와 개체 연결 점수는 원본 문서의 진실성이나 보안 권한을 보장하지 않는다.
- SHACL 서식 통과가 어휘 밖의 숨은 속성이 없다거나 그래프 전체 재고가 완결되었다는 뜻은 아니다.
- 추론 프로파일의 조용한 하향 대체(`fallback`)는 단순 속도 조정이 아니라 파생 사실의 뜻을 바꾸는 중대한 호환성 변경이다.
- 원본 문서가 개정되었다는 이유로 과거 실행이 참고했던 출처 감사 이력까지 덮어써 지워서는 안 된다.

## 23.7 named graph는 출처 이름표가 아니라 질의 범위다

네 칸짜리 쿼드(`quad`) $(s, p, o, g)$에서 네 번째 칸인 그래프 이름 $g$는 보기 좋으라고 달아 둔 장식용 꼬리표가 아니라 **질의의 영토 경계**다. 똑같은 삼중항이 디스크에 저장되어 있어도 쿼리가 기본 그래프만 보는지, 특정 이름의 방만 여는지, 여러 방을 합쳐 보는지에 따라 결과가 보였다 사라졌다 한다. 즉 “저장소에 들어 있다”와 “이번 질의 범위 안에서 참이다”를 엄격히 가려야 한다.

```sparql
SELECT ?claim ?source WHERE {
  GRAPH ?g {
    ?claim ex:supportedBy ?source ;
           ex:validFrom ?from .
    OPTIONAL { ?claim ex:validUntil ?until }
    FILTER (?from <= ?asOf && (!BOUND(?until) || ?asOf < ?until))
  }
  VALUES ?g { ex:reviewedSources ex:runtimeObservations }
}
```

위 쿼리가 빈 결과를 돌려주었을 때 가능한 사유는 최소 네 가지다. 실제로 사실이 없을 수도 있고, `VALUES ?g`에 지정한 방 목록이 틀렸을 수도 있고, `asOf` 유효 기간 바깥일 수도 있으며, 필요한 그래프 배치가 아직 메모리에 적재되지 않았을 수도 있다. 이 네 가지를 뭉뚱그려 `false` 하나로 접어 버리면 열린 세계 데이터 위에서 위험천만한 거짓 부정이 만들어진다.

### 시간 snapshot은 단일 시계가 아니다

따라서 운영 환경의 그래프 스냅샷 $S$는 벽시계 시각 하나가 아니라 아래 다섯 요소가 맞물린 묶음(`tuple`)으로 고정해야 한다.

\[
S=(t_{asof}, G_{included}, r_{source}, g_{ingest}, r_{policy})
\]

기준 시각 $t_{asof}$가 똑같더라도 포함된 그래프 집합 $G_{included}$, 원본 버전 $r_{source}$, 적재 세대 $g_{ingest}$, 정책 버전 $r_{policy}$ 중 하나가 다르면 답도 달라진다. 실제 오픈소스 온톨로지 엔진의 고정 커밋인 [snapshot query 구현](https://github.com/fabio-rovai/open-ontologies/blob/d423869aa071afebf0806e7e79e724be5fe81ac6/src/temporal.rs#L1835-L1962)과 [입력 검증](https://github.com/fabio-rovai/open-ontologies/blob/d423869aa071afebf0806e7e79e724be5fe81ac6/src/inputs.rs#L1168-L1186) 코드를 함께 열어 읽어 보면, 시간 질의 문법을 파싱해 실행해 주는 기능과 그 데이터 재고의 의미적 완결성을 보증하는 일이 왜 별개의 책임인지 한눈에 들어온다.

### 완전성은 세 층으로 보고한다

그래프 검증 보고서를 낼 때는 ‘완전함’을 아래 세 층으로 쪼개어 적어야 빈틈이 보이지 않는다.

1. **재고 완전성(`inventory completeness`)**: 판단에 필요한 그래프 방과 원본 버전들이 빠짐없이 다 적재되었는가?
2. **서식 완전성(`shape completeness`)**: 필수 속성·개수 제약·자료형이 SHACL 서식을 모두 통과했는가?
3. **증명 경로 완전성(`proof completeness`)**: 최종 결론을 떠받치는 원본 인용 사슬이 첫 다리부터 끝 다리까지 한 군데도 끊기지 않았는가?

```mermaid
flowchart LR
  I[inventory manifest] -->|완전| G[named graph scope]
  I -->|누락| U1[unknown: incomplete inventory]
  G --> T[temporal snapshot]
  T --> S[shape validation]
  S -->|통과| P[source-backed path]
  S -->|위반| U2[unknown / repair queue]
  P -->|완전| C[qualified conclusion]
  P -->|끊김| U3[unknown: provenance gap]
```

## 장을 닫기 전 체크리스트

- [ ] 지식·출처·실행·권한 네 그래프의 간선 타입이 서로 섞이지 않게 분리되어 있는가?
- [ ] 간선이 보이지 않을 때 기본값을 `unknown`으로 두며, `false` 단정에는 완결 재고 보증을 요구하는가?
- [ ] 모든 질의에서 기본 그래프와 이름 붙은 그래프 합집합 범위를 명시적으로 선언했는가?
- [ ] 기준 시각(`as-of`), 원본 버전, 적재 세대, 정책 버전 네 가지를 한 스냅샷 좌표로 기록하는가?
- [ ] 순수 조건 불일치 빈 결과와 재고 미적재로 인한 불완전 상태를 구별하는가?
- [ ] 서식 검사(`SHACL`), 규칙 추론, 원본 경로 검증을 별도 단계로 기록하는가?
- [ ] 요청한 추론 프로파일과 엔진이 실제 수행한 프로파일을 나란히 남기는가?
- [ ] SHACL의 `false`뿐 아니라 `null`과 제약 건너뜀(`skipped`)까지 모두 문 닫힘(`fail-closed`)으로 처리하는가?
- [ ] 동명이인 개체 연결에서 무리한 강제 병합 대신 `모호함(ambiguous)` 보류 상태와 출처를 두었는가?
- [ ] 그래프가 내놓은 모든 결론에서 원본 문서 버전과 정확한 줄·구간 범위로 즉시 거슬러 올라갈 수 있는가?

## 원전

- [RDF 1.1 Semantics](https://www.w3.org/TR/rdf11-mt/)
- [SPARQL 1.1 Query](https://www.w3.org/TR/sparql11-query/)
- [PROV-O](https://www.w3.org/TR/prov-o/)
