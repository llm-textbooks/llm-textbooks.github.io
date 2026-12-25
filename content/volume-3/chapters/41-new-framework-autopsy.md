# 41장. 새 프레임워크 해부법: 이름이 아니라 실행 계약을 읽는 맹검 루브릭

> **이 장의 킥** — 새로운 에이전트 프레임워크가 내세우는 “자율적(`autonomous`)·영속적(`durable`)·안전한(`secure`)”이라는 화려한 수식어는 홍보 문구일 뿐 증거가 아니다. 브랜드 이름표를 가린 채 12개 질문과 반례를 들이대어 커밋 고정 코드로 직접 확인한 사실(`Observed`)과 알 수 없는 빈칸(`Unknown`)을 90분 안에 발라내면, 유행이 아무리 바뀌어도 현혹되지 않고 부품을 안전하게 골라 쓸 수 있다.
>
> - **왜 읽는가:** 깃허브 스타 수와 `README`의 멋진 아키텍처 그림만 믿고 새 프레임워크를 도입했다가, 정작 운영 단계에서 중복 실행 방지나 취소 전파, 멀티테넌트 격리가 빠져 있어 처음부터 다시 짜는 시행착오를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 사내에 새 에이전트 SDK나 오픈소스 런타임을 도입하기 전 기술 실사(`due diligence`)를 맡았거나, 낯선 코드베이스의 실행 경계를 30–90분 만에 세로로 해부하는 실전 요령이 궁금할 때 정독한다 · **건너뛰어도 될 때** — 프레임워크 감식 기준은 이미 익혔고 에이전트 내부 실행 루프를 제어공학 관점으로 정교하게 빚는 법이 급하다면 [42장](./42-loop-engineering.md)으로 바로 넘어가도 좋다.

매주 새로운 에이전트 프레임워크가 쏟아져 나올 때마다 대문에는 어김없이 “멀티 에이전트”, “완전 자율(`autonomous`)”, “영구 복구(`durable`)”, “장기 기억(`memory`)”, “철통 보안(`secure`)” 같은 근사한 단어들이 먼저 걸린다. 중고차를 보러 갔을 때 반짝거리게 닦아 놓은 외관과 홍보 브로셔를 보는 것과 비슷하다. 그 단어들은 조사를 시작할 단서일 뿐 그 자체로 아무런 공학적 증거가 되지 못한다. 이 장은 유명한 브랜드 이름과 벤치마크 광고 숫자를 모두 가린 상태에서도 프레임워크의 진짜 내장을 냉정하게 판독할 수 있는 **맹검 채점표(`blind rubric`)**를 제시한다. 목적은 프레임워크들의 인기 순위를 매기는 데 있지 않다. 어떤 홍보 주장을 믿으려면 어떤 코드와 문서, 실행 기록이 뒷받침되어야 하는지, 그리고 끝내 확인하지 못한 경계를 어떻게 정직한 미확인(`unknown`)으로 남겨 둘지 익히는 데 있다.

## 41.1 조사 전에 금지할 것

낯선 프레임워크 저장소를 처음 열었을 때 가장 먼저 경계해야 할 습관이 세 가지 있다.
첫째, `README.md`에 그려진 예쁜 상자 화살표 그림을 실제 코드로 구현된 증명서처럼 읽지 않는다.
둘째, 5분짜리 따라 하기(`quickstart`) 예제가 내 노트북에서 한 번 잘 돌아갔다고 해서 재시도, 취소, 권한 통제, 멀티테넌트 격리까지 다 검증되었다고 넘겨짚지 않는다.
셋째, 반대로 코드 검색어 몇 번 쳐 보고 안 나온다고 해서 성급하게 “이 프레임워크는 그 기능을 지원하지 않는다”고 단정하지도 않는다. 공개 저장소 바깥의 비공개 클라우드 관리형 서버가 처리하는 동작과 아예 구현 자체가 없는 상태는 엄연히 다르기 때문이다.

따라서 조사 보고서의 모든 문장은 아래 네 가지 증거 등급 중 하나로 명확히 이름표를 달아 적는다.

|결론 등급|허용되는 근거|표현 예|
|---|---|---|
|Observed|pinned source + 재현 가능한 실행 artifact|“이 revision의 이 함수는 … 한다”|
|Documented|공식 versioned 문서/명세|“공식 문서는 … 를 계약으로 적는다”|
|Design transfer|다른 원전에서 가져온 적용 제안|“이 구조에 적용하려면 … 가 필요하다”|
|Unknown|공개 근거가 없거나 경계가 닫히지 않음|“이 자료만으로는 판정 불가”|

특히 코드로 관측됨(`Observed`)과 문서에 적혀 있음(`Documented`)을 대충 버무려 “완벽히 보장함”이라고 쓰지 않도록 주의한다. 단위 테스트 통과는 그 특정 입력 표본을 통과했다는 증거일 뿐이고, 소스 코드는 그 커밋 버전의 실행 경로를 보여 줄 뿐이며, 실제 상용 클라우드 환경에는 코드 바깥의 배포 정책이 덧씌워져 있을 수 있다.

## 41.2 맹검 루브릭: 열두 개의 질문

차량 정비사가 보닛을 열고 12개 핵심 부위를 차례로 두드려 보듯, 어떤 프레임워크든 아래 12개 축의 질문을 던져 실제 증거물을 찾는다.

|축|질문|찾을 artifact|대표 반례|
|---|---|---|---|
|run identity|Run과 attempt를 분리하는가|state type·event schema|retry마다 새 run|
|state ownership|누가 state를 write하는가|reducer/CAS/transaction|마지막 writer wins|
|context|prompt 조립과 compaction이 revisioned인가|context builder·tests|요약이 authority를 덮음|
|tool schema|인수 검증과 capability가 분리되는가|schema·registry·permission gate|모델 JSON=권한|
|approval|digest·scope·expiry·revision을 묶는가|approval type·recheck|넓은 승인 재사용|
|effect|logical call/key/receipt가 있는가|receiver contract·idempotency test|timeout=abort|
|retry|attempt budget와 classification이 있는가|backoff code·error taxonomy|무한 retry|
|parallelism|loser cancel과 budget accounting이 있는가|scheduler·cancellation path|fan-out이 항상 빠름|
|memory|tenant·freshness·deletion lifecycle이 있는가|key derivation·tombstone|embedding 삭제=모두 삭제|
|retrieval|candidate와 admissible evidence를 구분하는가|filter·provenance·temporal gate|top-1=답|
|observation|trace와 authority ledger를 분리하는가|exporter·receipt store|span 없음=미실행|
|deployment|drain·orphan·compatibility가 있는가|shutdown·rollout code|restart=복구|

```mermaid
flowchart TD
 N[New framework claim] --> B[Blind rubric question]
 B --> S[Find pinned primary source]
 S --> C[Locate concrete function and test]
 C --> E[Construct counterexample]
 E --> R{artifact closes boundary?}
 R -->|yes| O[Observed, bounded claim]
 R -->|partly| D[Documented or design transfer]
 R -->|no| U[Unknown and follow-up]
 O --> X[Cross-link to AgentRun path]
 U --> X
```

## 41.3 조사 순서: README에서 시작하되 거기서 끝내지 않는다

해부는 다섯 차례의 탐색(`pass`)으로 좁혀 들어간다.
1. **1차 탐색**: `README`와 패키지 설정 파일(`package.json`, `Cargo.toml`, `pyproject.toml`)에서 구현 언어, 시작 진입점, 예제, 테스트 실행 명령, 버전을 적는다.
2. **2차 탐색**: 심장부인 상태 루프를 찾는다. `run`, `step`, `execute`, `reduce`, `dispatch`, `resume`, `checkpoint` 같은 함수 이름은 좋은 검색 실마리지만 이름만 보고 믿지는 않는다. 실제로 어디서 상태를 고쳐 쓰는지, 추가 전용 이벤트인지, 트랜잭션 경계와 재개 토큰이 있는지 눈으로 확인한다.
3. **3차 탐색**: 도구 등록과 네트워크 전송 경로를 따라간다.
4. **4차 탐색**: 재시도, 취소 신호 전파, 종료 배수(`shutdown`) 코드를 읽는다.
5. **5차 탐색**: 추적·지표·로그 수집 경로를 확인한다.

```bash
export REPO_DIR="$(pwd)/framework-under-review"
git -C "$REPO_DIR" rev-parse HEAD
rg -n "idempot|receipt|logical.?call|retry|cancel|drain|lease|fenc" "$REPO_DIR"
rg -n "reduce|checkpoint|resume|transaction|compare.?and.?swap" "$REPO_DIR"
rg -n "approval|permission|capability|tenant|scope" "$REPO_DIR"
rg --files "$REPO_DIR" | rg 'test|spec|example|readme'
```

여기서 **판정 기준(`expected oracle`)**은 검색어 결과가 수백 줄 쏟아져 나오는 것이 아니다. 각 주장마다 **40자리 고정 커밋 해시, 상대 파일 경로, 정확한 줄 번호 구간, 함수·클래스 이름, 입출력 타입, 실패 방식**을 한 장의 증거 카드로 뽑아내는 것이다. 줄 번호 구간이 수백 줄로 너무 넓어 핵심 동작이 흐려지면 실제 분기가 일어나는 20–30줄로 다시 좁힌다. 시시각각 바뀌는 `main` 브랜치 링크가 있다면 반드시 고정 커밋 해시 링크로 바꾼다.

## 41.4 한 주장씩 반례를 먼저 만든다

코드를 읽기 전에 먼저 **깨뜨릴 질문(반례)**부터 종이에 적어 두면 홍보 용어에 휘둘리지 않는다. 예를 들어 “영구 워크플로(`durable workflow`) 지원!”이라는 문구를 보면 곧바로 이렇게 묻는다. “수신자가 외부 효과를 막 반영한 직후 작업자 프로세스가 강제 종료되었을 때, 재시작한 코드가 수신자 영수증을 어떻게 찾아 대조하는가?” “멀티 에이전트 협업!”이라고 하면 “두 에이전트가 똑같은 상태 버전을 동시에 고쳐 쓰려 할 때 충돌이 어떻게 잡히는가?”를 묻고, “장기 메모리!”라고 하면 “고객사 A의 검색 열쇠가 고객사 B의 캐시 항목을 절대 읽지 못하는가?”를 먼저 묻는다. 이런 날카로운 반례 없이 소스 코드를 열면 내가 보고 싶어 하는 그럴듯한 함수 이름만 눈에 들어오는 확증 편향에 빠진다.

|claim|최소 반례|판정에 필요한 evidence|불충분한 evidence|
|---|---|---|---|
|durable|apply 뒤 kill|stable key + receiver lookup + reconcile|checkpoint log 하나|
|secure tool|prompt injection|capability/approval recheck|tool schema JSON|
|parallel|loser가 늦게 완료|cancel propagation + cost ledger|async gather|
|shared memory|tenant collision|key scope + read/write test|embedding namespace 이름|
|consensus|stale writer|CAS/quorum/fencing contract|agent vote count|
|observable|exporter outage|ledger와 telemetry loss behavior|trace screenshot|

이렇게 깐깐하게 따지는 목적은 남이 만든 프레임워크를 깎아내리려는 데 있지 않다. 세상의 모든 소프트웨어에는 책임지는 울타리가 있고, 그 울타리 바깥을 정직하게 `Unknown`으로 표시해 두어야만 우리가 그 바깥에 어떤 안전장치를 덧대어 조립할지 설계가 나오기 때문이다.

## 41.5 코드에서 function 단위로 읽는 법

핵심 함수를 찾았을 때는 “대충 도구를 실행해 주는 함수구나” 하고 넘어가지 말고, 함수 맨 위부터 아래로 내려가며 **입력 신분 → 상태 읽기 → 권한 검문 → 외부 호출 → 영구 기록 → 오류 분류** 여섯 단계가 어느 줄에 있는지 표로 채워 본다.

|질문|기록 예|왜 필요한가|
|---|---|---|
|입력 identity|run, principal, tenant, attempt|caller가 바꿀 수 있는 좌표 확인|
|읽는 revision|state/policy/schema/index|stale 판단의 기준|
|검사|schema, scope, expiry|자연어 지침이 아닌 gate 찾기|
|외부 호출|receiver, provider, queue|effect 경계 표시|
|persist|event/receipt/checkpoint|crash window 계산|
|오류 분류|retryable, rejected, unknown|재시도와 escalation 규칙|

예를 들어 어떤 프레임워크의 실행 루프가 허술하게 `try { tool() } catch { retry() }`로 짜여 있다면 즉시 두 가지 급소가 보인다. 첫째, `tool()`이 외부 서버에 이미 반영된 직후 응답만 끊겨 `catch`로 빠졌는지 확인하는 길이 없다. 둘째, 어떤 에러든 가리지 않고 재시도 묶음에 쓸어 담고 있다. 상위 논리 호출에서 내려준 고정된 중복 방지 열쇠조차 없다면, 이 재시도는 프레임워크의 안전장치가 아니라 외부 API 공급자가 알아서 중복을 막아 주기만을 바라는 요행에 기대고 있는 셈이다.

## 41.6 실습: 맹검 scorecard를 작성한다

아래 JSON 양식은 등수를 매기는 성적표가 아니라 **실사 원장(`investigation ledger`)**이다. 상태(`status`) 칸에는 어설픈 합격/불합격 대신 `Observed`, `Documented`, `Unknown`을 적으며, 실패 상황을 직접 재현해 보지 않았다면 능력 점수를 함부로 매기지 않는다.

```json
{
  "claim": "effect recovery",
  "status": "Unknown",
  "source_revision": "<40-hex commit>",
  "anchor": "path/to/file:line-line",
  "counterexample": "worker dies after receiver apply",
  "observed_boundary": "local retry only",
  "missing_evidence": "durable receiver receipt lookup",
  "follow_up": "run controlled failpoint test"
}
```

실사 카드에 `Unknown`이 여러 개 찍혀 나오는 것은 조사자의 무능이나 실패가 아니다. 현장에서 가장 위험한 실사 보고서는 모르는 빈칸을 대충 ‘지원함(`pass`)’으로 채워 올리는 보고서다. 기술 도입 의사결정은 바로 이 `Unknown` 칸들을 우리 팀의 자체 래퍼(`wrapper`) 코드나 운영 지침서, 벤더 기술 지원 계약으로 메울 수 있는지를 보고 내리는 것이다.

### fault injection: README happy path를 뒤집는다

새 프레임워크의 기본 예제 코드를 내려받아 돌려 볼 때는 순탄한 예제 그대로 끝내지 말고 다음 다섯 가지를 한 번에 하나씩만 비틀어 넣어 본다.

1. 멀쩡한 모델 응답 대신 스키마에 어긋난 엉터리 도구 인자를 밀어 넣어 사전 스키마 검문소가 막아 서는지 본다.
2. 도구 응답이 돌아오기 직전에 취소 명령을 날리고 원격 수신자가 실제로 멈췄는지 별도로 확인한다.
3. 도구가 수신자에 반영된 직후 로컬 프로세스를 강제 종료하고 재시작·재개 경로가 어떻게 움직이는지 본다.
4. 똑같은 중복 방지 열쇠에 새로운 시도 번호(`attempt`)를 달아 보내 중복이 흡수되는지 확인한다.
5. 추적 전송기(`exporter`)를 완전히 끄고도 효과 원장이 최종 판정을 온전히 지켜 내는지 확인한다.

다섯 실험 모두 확인해야 할 정답은 에이전트의 자연어 대답이 아니라 상태 전이 타입, 수신자 영수증, 충돌 거절 기록, 관측 유실 카운터다. 만약 프레임워크가 이런 내부 증거를 밖으로 전혀 꺼내 주지 않는다면 “나쁜 프레임워크다”라고 감정적으로 평할 것이 아니라 **“사고 조사가 가능한 관측 경계가 노출되어 있지 않다”**고 건조하고 정확하게 기록한다.

## 41.7 비교표를 공정하게 만드는 법

후보 프레임워크 A와 B의 함수 이름이나 설정 모양이 서로 다를 때 억지로 필드 이름을 일대일로 꿰맞추려 애쓰지 않는다. 대신 **똑같은 반례 고장을 던졌을 때 어떤 등급의 증거가 남는가**를 기준으로 나란히 놓는다. 예컨대 A에는 내장 영수증 API가 코드로 확인(`Observed`)되고 B에는 외부 저장소를 끼워 넣는 어댑터 인터페이스만 열려 있다면, A는 ‘관측된 내장 경계’, B는 ‘설계 이식 필요(`Design transfer`)’라고 적는다. 이는 B가 무조건 위험하다는 뜻이 아니라, B에 끼워 넣을 외부 저장소의 수신자 계약을 따로 검증하기 전에는 둘을 동급 보장으로 묶을 수 없다는 공정한 판정이다.

|비교 항목|A|B|공정한 결론|
|---|---|---|---|
|run resume|checkpoint observed|문서의 resume claim|동등 보장으로 합치지 않음|
|tool policy|inline schema|external gateway|권한 owner가 다름|
|effect retry|key observed|미확인|B는 Unknown|
|telemetry|spans observed|logs only|effect evidence와 별도 평가|

## 41.8 낯선 코드베이스를 90분 안에 세로로 자른다

수만 줄짜리 낯선 오픈소스 저장소를 받아 들었을 때 90분 안에 핵심을 파악하는 시간 배분표다.
- **첫 15분**: 커밋 해시, 빌드 설정, 의존성 잠금 파일(`lockfile`), 시작 진입점만 딱 고정한다.
- **다음 20분**: 사용자 요청 한 건이 실행 신분증을 발급받아 모델 호출 루프로 들어가는 한 줄기 길만 판다.
- **남은 55분**: 그 줄기를 따라 도구 발송과 권한 훅 → 취소 신호 → 영구 저장 → 관측 전송을 차례로 이어 붙인다.

이 파일 저 파일을 가로로 넓게 기웃거리는 것보다, **요청 한 건이 입구에서 영수증까지 관통하는 세로 단면도를 끊기지 않게 그리는 것**이 백배 빠르고 정확하다.

```bash
git -C "$REPO_DIR" rev-parse HEAD
rg -n "class .*Agent|func .*Run|async .*run|session.?id|run.?id" "$REPO_DIR"
rg -n "tool.*execute|dispatch|beforeTool|permission|sandbox" "$REPO_DIR"
rg -n "AbortSignal|context\.Cancel|cancel|shutdown|drain" "$REPO_DIR"
rg -n "checkpoint|resume|append|jsonl|transaction|receipt" "$REPO_DIR"
rg -n "trace|span|metric|event.*emit|retry|backoff" "$REPO_DIR"
```

위 검색 명령은 어디까지나 함수 후보 위치를 찾는 금속 탐지기일 뿐이다. 찾은 함수를 누가 부르고(`caller`) 그 함수가 누구를 부르는지(`callee`) 위아래로 따라가 실제 상태 변경과 외부 호출, 디스크 쓰기가 일어나는 정확한 줄을 좁혀 잡는다.

### 함수 카드

핵심 함수 하나를 해부할 때마다 아래 여덟 칸짜리 카드를 채운다.

| 필드 | 기록할 내용 |
|---|---|
| identity in/out | session, run, attempt, logical call 중 무엇을 받는가 |
| scheduling | single active run, queue, pool, distributed lease 중 무엇인가 |
| cancellation | signal 전달 대상과 무시될 때의 경계 |
| authority | 기본 정책인지 선택 hook인지, effect 직전 재검사인지 |
| persistence | append 시점, fsync/transaction, resume generation |
| failure | retry 분류, backoff, unknown 보존, compensation |
| evidence | pinned URL, 함수명, 좁은 행 범위, 실행 test |
| negative boundary | 이 함수가 보장하지 않는 가장 가까운 오해 |

예를 들어 발송기가 `tool.execute(args, signal)` 형태로 취소 신호(`signal`)를 넘겨주는 코드를 보았다면 ‘협조적 취소 신호 전달’은 `Observed`로 적을 수 있다. 하지만 도구 쪽이 그 신호를 무시하고 버틸 때 강제로 프로세스를 죽여 주는지는 별개의 문제다. `beforeToolCall` 훅이 열려 있다면 검문소를 세울 자리는 있는 셈이지만, 아무 설정도 안 한 기본 상태에서 운영체제 샌드박스가 켜져 있다는 뜻은 아니다. 추가 전용 JSONL 세션 파일이 있다면 대화 이어 쓰기는 가능하지만 외부 효과의 정확히 한 번 실행까지 해결해 주지는 않는다.

### negative boundary를 쓰는 법

거대한 저장소 전체를 샅샅이 다 읽지 않은 상태에서 “이 제품은 권한 기능이 없다”라고 단정하면 오판하기 쉽다. 대신 **“인용한 코어 발송 경로(`core dispatch path`) 안에는 자체 권한 판정이 없으며 선택적 외부 훅으로 위임한다”**처럼 내가 직접 확인한 코드 경로로 주어를 좁혀 적는다. 예제 폴더(`examples/`)에 들어 있는 장난감 샌드박스 코드를 코어 엔진의 기본 보장으로 부풀리지 않고, 테스트용 가짜 객체(`test double`)의 동작을 실제 운영 구현으로 착각하지 않는다.

```mermaid
flowchart LR
  E[entry point] --> I[run identity]
  I --> S[scheduler/queue]
  S --> M[model turn]
  M --> T[tool prepare]
  T --> P[permission/effect gate]
  P --> X[external effect]
  X --> D[durable result/receipt]
  D --> R[resume/recovery]
  E -.-> O[telemetry]
  X -.-> O
  R -.-> O
```

위 세로 경로의 화살표마다 실제 소스 코드 줄 번호를 매달고, 코드 근거를 못 찾은 화살표는 `README` 홍보 문구로 메우는 대신 정직하게 `Unknown`으로 비워 둔다.

### test 선택 순서

저장소에 딸린 테스트 코드를 돌려 볼 때도 순서가 있다.

1. 외부 API를 부르지 않는 순수 단위 테스트를 먼저 돌려 수명주기 이벤트와 중복 실행 방지 잠금(`active-run guard`)을 확인한다.
2. 병렬·순차 도구 실행 테스트를 돌려 결과 정렬 순서와 저장 순서를 확인한다.
3. 취소 테스트를 돌려 중단 신호가 모델 공급자·훅·도구 중 어디까지 닿는지 본다.
4. 세션 파일 해독 테스트를 돌려 깨진 파일이나 미래 버전 스키마 앞에서 안전 차단(`fail-closed`)되는지 본다.
5. 재시도 테스트를 돌려 모델 통신 오류와 도구 외부 효과 오류가 한통속으로 섞이지 않는지 본다.
6. 샌드박스·승인 테스트를 돌려 권한 상한선과 대기·거절 처리를 본다.

만약 로컬 환경에 해당 언어의 테스트 러너가 깔려 있지 않아 실행하지 못했다면 이를 제품의 결함으로 적지 않는다. 체크아웃 커밋, 잠금 파일, 부족한 실행 파일, 시도한 명령어를 ‘실행 제약(`execution blocker`)’으로 투명하게 남겨 둔다. 임의로 최신 패키지를 새로 설치하면 고정된 환경 조건이 깨지므로 별도로 승인된 실험으로 분리해 다룬다.

### 두 프레임워크를 비교할 때의 함정

한 프로세스 메모리 안에서만 도는 작업 대기열과 서버가 죽어도 살아남는 분산 영구 대기열을 둘 다 비교표에 “스케줄러: O”라고 동그라미 쳐 버리면 가장 결정적인 차이가 증발한다. 사용자 입력 방향 전환(`steering`) 대기열과 에이전트 간 작업 인계, 자바스크립트 `AbortSignal`과 운영체제 프로세스 강제 종료, 메모리 이벤트 알림과 영구 관측 전송 역시 각각 급이 다른 장치다. 공정한 비교표의 가로줄은 비슷한 기능 이름이 아니라 **똑같은 고장 반례**로 맞추어야 한다.

| counterexample | 물을 source path | runtime oracle |
|---|---|---|
| prompt 중복 호출 | active-run guard | 둘째 호출 typed reject |
| parallel tool 하나 실패 | batch finalizer | result order·error 보존 |
| tool이 cancel 무시 | process/sandbox owner | deadline 뒤 survivor 여부 |
| restart 뒤 pending session | loader/reducer | transcript와 effect 분리 |
| exporter 실패 | sink/backpressure | run 결과와 drop counter 독립 |
| stale approval | effect-time gate | receiver 미호출 |

### autopsy 종료 조건

아래 여섯 조건이 갖춰지면 프레임워크 해부를 마무리한다.

- 핵심 아홉 개 이상 축마다 직접 확인한 소스 줄 번호 구간 또는 명확한 조사 제약 사유가 적혀 있다.
- 모든 소스 링크는 변하는 브랜치가 아니라 40자리 고정 커밋 해시와 줄 범위를 가진다.
- 최소 한 개의 정상 경로 테스트와 한 개의 고장 경로 테스트를 실제로 돌려 확인했다.
- 공식 문서 주장, 정적 코드 관측, 실제 런타임 실행 관측을 같은 증거 등급으로 섞지 않았다.
- 선택적 확장 플러그인과 코어 기본값, 대화 기록과 외부 효과 영수증을 엄격히 구별했다.
- 조사 중 만든 임시 인증서, 프로세스, 클론 폴더를 안전 범위 안에서 깨끗이 치웠다.

훌륭한 코드 해부 보고서는 모든 칸을 아는 체하며 빽빽이 채운 문서가 아니다. **직접 눈으로 확인한 세로 실행 경로는 함수 줄 번호까지 깊숙이 파고들고, 미처 확인하지 못한 경계는 다음 조사자가 10분 만에 이어서 시험할 수 있을 만큼 또렷하게 남겨 둔 문서**다.

## 41.9 cleanup과 공개 가능한 조사 패키지

실사가 끝났다고 해서 내려받은 저장소 통째나 임시 발급받은 API 키, 시험 프롬프트 원문, 고객 추적 로그를 사내 위키나 외부에 그대로 올려서는 안 된다. 공개 가능한 실사 패키지에는 오직 고정 커밋 해시, 파일 경로와 줄 번호, 해가 없는 최소 합성 재현 코드(`synthetic reproduction`), 민감 정보를 가린 출력, 그리고 맹검 실사 카드만 담는다. 조사의 재현성이란 민감한 원본 데이터를 여기저기 복사해 뿌리는 것이 아니라, 제3자가 똑같은 커밋 버전 위에서 안전한 가짜 표본으로 똑같은 경계를 다시 확인해 볼 수 있게 만드는 것이다.

```bash
git -C "$REPO_DIR" status --short
git -C "$REPO_DIR" rev-parse HEAD > framework-revision.txt
rm -rf "$REPO_DIR/.lab-state"
```

삭제 명령을 치기 전에도 셸 변수 `$REPO_DIR`이 우리가 의도한 바로 그 조사 폴더를 가리키는지 한 번 더 확인한다. 공용 작업 디렉터리나 홈 폴더, 시스템 캐시 루트를 재귀 삭제하는 일은 절대 조사 절차에 들어가지 않는다.

## 41.10 최종 체크리스트와 비보장

### 30분 source-digging 실전표

당장 오늘 오후 회의에 올라온 새 프레임워크를 딱 30분 만에 훑어야 한다면, `README`에서 `agent`, `task`, `memory` 같은 흔한 단어를 검색하며 시간을 허비하지 말고 5분 단위로 아래 여섯 개의 함수 사슬을 실제 심벌 이름으로 채워 넣어 보자.

|분|찾을 것|합격 증거|즉시 만드는 반례|
|---:|---|---|---|
|0–5|public entry → run admission|run/attempt ID 생성 위치|같은 ID로 retry 두 번|
|5–10|context builder → model request|revision·tenant 전달|steer 직전/직후 race|
|10–15|tool registry → permission gate|schema와 authority 분리|등록됐지만 금지된 tool|
|15–20|cancel owner → handler join|phase별 terminal state|cancel-after-send|
|20–25|effect call → receiver receipt|idempotency key·재조회|commit 뒤 response drop|
|25–30|event → exporter|drop·sampling·redaction 정책|span drop 뒤 ledger 비교|

```mermaid
flowchart TD
  E[entrypoint] --> I[identity creation]
  I --> C[context assembly]
  C --> P[policy/tool admission]
  P --> X[tool execution]
  X --> F[external effect]
  F --> R[receiver receipt]
  X -. event .-> O[telemetry exporter]
  K[cancel API] -->|trace owner| X
  K -. must be proved separately .-> F
```

실제 대표 프레임워크들에 이 잣대를 대어 보면 결이 선명히 드러난다. Codex를 읽을 때는 스레드·턴 진입, 도구 라우터, 병렬 취소, 하위 작업 재개를 각각 다른 러스트 함수로 따라간다. `pi`를 읽을 때는 에이전트 루프, 상태 합산기(`reducer`), `AbortSignal`, 병렬 도구 스케줄링을 한 줄로 잇는다. Jikji를 읽을 때는 워크플로 러너와 원격 러너, 진행 체크포인트가 어느 저장소 경계를 쓰는지 본다. 반면 Claude Code처럼 코어가 비공개인 제품은 공개된 훅·설정 파일·SDK 계약까지만 검증하고 비공개 스케줄러와 내부 저장 방식은 정직하게 **판정 불가(`Unknown`)**로 적는다.

표준 프로토콜의 식별자 이름도 꼼꼼히 따져 본다. MCP의 `request ID`는 JSON-RPC 요청-응답 짝맞춤 열쇠이고 도구의 `isError`는 도구 실행 수준의 실패 표시다. A2A의 `Task ID`와 `context ID`는 각각 개별 작업과 문맥 묶음을 가리킨다. OpenTelemetry의 `trace/span ID`는 관측용 꼬리표다. 만약 새로 나온 프레임워크가 이 네 가지를 귀찮다고 `run_id` 변수 하나에 다 뭉개어 저장하고 있다면, 단순 별칭인지 아니면 충돌 범위와 수명주기가 진짜로 같아도 안전한지 반드시 반례로 시험해야 한다.

- [ ] 인용한 모든 소스 코드 링크가 40자리 고정 커밋 해시를 가리키는가?
- [ ] 홍보 문구(`marketing claim`)와 직접 읽은 코드 관측(`Observed`)을 같은 등급에 놓지 않았는가?
- [ ] 평가한 모든 기능 주장마다 구체적인 고장 반례가 하나씩 붙어 있는가?
- [ ] 상태 소유자, 외부 수신자, 정책 소유자, 관측기를 각각 다른 주체로 찾아냈는가?
- [ ] 공개 코드에 안 보인다는 이유만으로 성급히 기능 부재로 단정하지 않았는가?
- [ ] 미확인 영역(`Unknown`)과 후속 실험 과제를 실사 카드에 빠짐없이 남겼는가?
- [ ] 프레임워크들을 겉보기 함수 이름 대신 외부 효과·복구·권한 경계로 비교했는가?

물론 이 맹검 루브릭으로도 비공개 클라우드 백엔드 내부, 공개되지 않은 운영 배포 정책, 교묘한 오픈소스 공급망 해킹(`supply-chain compromise`), 실제 대규모 고객 트래픽 아래에서의 상위 1% 지연 시간까지는 판정할 수 없다. 또한 특정 줄 번호에 안전 코드가 들어 있다는 사실이 모든 기본 설정에서 그 스위치가 켜져 있음을 보증하지도 않는다. 좋은 프레임워크 해부서는 세상의 모든 답을 다 아는 척하는 문서가 아니라, **우리의 다음 검증 실험이 정확히 어느 급소를 찔러야 하는지 선명하게 비춰 주는 지도**다.

## 원전 바로가기

- [Pi agent loop: event와 state 전이](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L156-L273)
- [Pi reducer: state reduction 경계](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/harness/reducer.ts#L312-L391)
- [Claude Code strict settings example](https://github.com/anthropics/claude-code/blob/f275fa282e76c5e5456912268f2c367a7f4f4797/examples/settings/settings-strict.json#L1-L28)
- [SWE-bench harness: patch와 test outcome 분리](https://github.com/SWE-bench/SWE-bench/blob/9d38c55881d3ee5c25bad64d736c4440fa5b82d9/swebench/harness/run_evaluation.py#L288-L381)
- [MCP tool error 계약](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/3ff697dcbea0804f3f397b864cfbbaaa10cba71a/docs/specification/2025-06-18/server/tools.mdx#L384-L430)
- [A2A canonical Task/상태 정의](https://github.com/a2aproject/A2A/blob/c0f30b35390c59d2cc398a1100823a9115b97a20/specification/a2a.proto#L150-L210)
- [OpenTelemetry GenAI agent/tool 모델의 현재 deprecated 위치](https://github.com/open-telemetry/semantic-conventions/blob/e9d0607d95d879d4c565b5a25a565fe0c995ec61/model/gen-ai/deprecated/spans-deprecated.yaml#L531-L635)
