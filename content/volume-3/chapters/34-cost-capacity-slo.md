# 34장. 비용·용량·SLO: 빠르게 보이는 시스템과 실제로 견디는 시스템

> **이 장의 킥** — 평균 응답 시간이 짧다고 버텨 내는 시스템이 아니다. 여러 갈래를 동시에 찔러 보는 추측 실행(`speculation`)의 취소 찌꺼기와 재시도 되먹임이 어느 단계 대기열을 막고 미확정(`Unknown`) 건수를 키우는지 장부로 발라내야, 폭주 속에서도 무너지지 않는 진짜 용량과 서비스 수준 목표(`SLO`)를 세울 수 있다.
>
> - **왜 읽는가:** 평시 평균 사용률은 48%로 여유로워 보이는데 피크 시간만 되면 상위 1%(`p99`) 응답이 터져 나가고, 한 고객사의 병렬 호출 때문에 다른 고객사의 짧은 읽기 요청까지 줄줄이 멈춰 서는 용량 산정 실패를 해결해 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 에이전트 서비스의 단계별 대기열 용량 산정, 추측 분기(`fan-out`)와 재시도의 숨은 비용 정산, 오류 예산(`error budget`)과 복구 목표(`RPO/RTO`) 계약이 필요할 때 정독한다 · **건너뛰어도 될 때** — 용량과 SLO 계산식이 이미 서 있고 한 쿠버네티스 클러스터에 여러 고객사(`tenant`)를 격리해 배포하는 경계가 당장 급하다면 [35장](./35-multitenant-deployment.md)으로 바로 가도 좋다.

에이전트 서비스가 쓰는 돈과 시간은 언어 모델 API를 한 번 부르는 값으로 끝나지 않는다. 뒤편에서는 계획기(`planner`)가 요청을 여러 조각으로 쪼개고, 작업자(`worker`)들이 병렬로 도구를 두드리고, 검증기(`verifier`)가 결과를 다시 읽으며, 실패한 재시도가 외부 API 대기열을 밀어 올리고, 관측 데이터 전송기가 로그 버퍼를 가득 채운다. 최종 작업 성공률만 쳐다보면 이 거대한 물밑 작업량이 전혀 보이지 않는다. 평균 지연 시간만 쳐다보면 가장 오래 기다린 소수의 사용자(`tail user`)와 배포 교체 도중 주인을 잃은 고아 작업(`drain orphan`)이 평균 뒤에 가려진다. 따라서 에이전트 용량 계획(`capacity planning`)은 “GPU나 API 할당량을 몇 개 더 살까?”를 묻기 전에, **어떤 요청이 관문을 통과(`admission`)했고, 어느 줄에서 얼마를 기다렸으며, 어디에서 결과 미확정(`unknown`)으로 남았는가**를 묻는 일에서 출발해야 한다.

이 장에서는 실제 물리 측정과 통제된 시뮬레이션을 엄격히 갈라 다룬다. 아래에서 살펴볼 결정론적 부하 장부(`load ledger`)는 진입 허가, 외부 공급자 속도 제한, 대기열 배압(`backpressure`), 타 테넌트 권한 거절, 종료 시한 초과 고아 작업을 한 치의 흔들림 없이 재현한다. 여기에 적힌 시간 값은 `simulated_*_ms`라고 이름 붙인 모의 입력값이며, 파이썬 스크립트가 장부 파일을 쓰는 데 걸린 로컬 실행 시간은 서비스 지연이나 상위 1% 꼬리 지연(`p99`), 서비스 수준 목표(`SLO`), 오류 예산 계산에 절대 섞어 넣지 않는다. 이 경계를 흐리는 순간 작은 실험용 스크립트의 숫자가 마치 실제 운영 서버의 `p99` 성적표인 것처럼 둔갑해 돌아다니기 시작한다.

```mermaid
flowchart LR
  Q[request] --> A{tenant admission}
  A -->|deny| D[typed denial]
  A -->|accept| P{provider quota}
  P -->|defer| R[rate-limit queue]
  P -->|admit| W[worker queue]
  W -->|full| B[backpressure reject]
  W --> X[run / tool effect]
  X --> S[service + queue histogram]
  X --> O[receipt / unknown ledger]
  S --> G[SLO view]
  O --> G
  G --> C[capacity and cost decision]
```

## 34.1 SLO는 평균값이 아니라 약속의 경계다

서비스 수준 목표(`SLO`)를 세우려면 먼저 무엇을 잴지 뜻하는 서비스 수준 지표(`SLI`) 사건부터 칼같이 정의해야 한다. 그저 “응답이 빨랐다”가 아니라 어느 요청이 측정 대상(`eligible`)인지, 초시계를 언제 눌러 언제 멈추는지, 오류와 미확정(`unknown`) 건을 분모에 어떻게 넣을지를 못 박아야 한다. 에이전트 실행(`AgentRun`)에는 첫 글자가 화면에 찍히기 전, 도구 실행 응답을 기다리는 중, 외부 효과의 영수증을 사후 대조하는 중처럼 서로 다른 여러 종료선(`terminal`)이 존재한다. 사용자가 채팅창에서 답을 읽기까지 걸린 시간과 뒤편 영수증 대조까지 완전히 마무리된 시간을 대충 합쳐 평균 내 버리면 두 현상 모두 설명할 수 없게 된다.

|지표|권장 event 경계|분모|주의할 점|
|---|---|---|---|
|admission latency|request accepted 또는 typed reject|모든 admission attempt|denial을 server error와 혼동하지 않음|
|queue wait|admitted 시각→worker start|실제로 queue에 든 run|queue full reject에는 wait가 없음|
|time to first useful output|request start→정의된 first token/plan|interactive run|stream 시작이 effect success는 아님|
|terminal response latency|start→answer terminal|response contract run|unknown effect를 success로 세지 않음|
|effect reconciliation age|unknown 발생→authoritative disposition|unknown effect|user latency와 별도|
|cost per completed task|model+tool+storage+egress의 명시 범위|completed/typed outcome strata|token만 비용의 전부가 아님|

SLO는 단순히 `p99 < 3초` 같은 구호 한 줄이 아니라 **오류 예산(`error budget`)을 어디에 얼마나 태울지 정하는 운영 정책**이다. 측정 대상에서 무엇을 뺄지(`exclusion`) 정하는 규칙이 고객에게 불리한 장애를 슬쩍 감추는 눈속임 도구가 되어서는 안 된다. 외부 공급자 할당량 지연, 대기열 만원 거절, 권한 차단, 배포 교체 중 고아 작업은 각각 원인이 적힌 명확한 결과 타입(`typed outcome`)으로 집계한다. 이 중 어느 항목을 가용성 예산 차감에 넣을지는 제품 약관이 정하겠지만, 결과가 확인되지 않은 미확정(`unknown`) 건을 슬그머니 ‘성공’ 칸으로 빼돌리는 짓은 통계 기법이 아니라 사실 왜곡이다.

## 34.2 결정론적 부하 ledger가 보여 주는 것

실습용 부하 장부를 들여다보자. 여기에는 `tenant-a`의 요청 두 건과 `tenant-c`의 요청 한 건만 진입 관문을 통과(`admission`)한다. 반면 `tenant-b`가 보낸 세 건은 각각 외부 공급자 속도 제한에 걸려 미뤄진 요청 하나, 작업자 대기열이 꽉 차 배압으로 거절된 요청 하나, 그리고 남의 집(`tenant-a`) 신분증을 내밀었다가 교차 테넌트 위반으로 차단된 요청 하나로 갈라진다. 관문을 통과한 세 실행의 모의 대기 시간은 `0 / 3 / 6ms`, 모의 서비스 처리 시간은 `4 / 7ms`로 입력되어 있다. 그리고 서버 종료 마감 시한(`drain deadline`)을 넘긴 `run-c1`은 억지 성공이나 취소로 둔갑하지 않고 고아 `unknown` 상태로 남아 영수증 대조 대기열로 넘어간다.

|운영 축|ledger에서 관측한 것|그 관측이 증명하지 않는 것|
|---|---|---|
|tenant admission|일부 요청만 accept|real IdP, namespace isolation|
|provider limit|한 요청 `deferred_provider_rate_limit`|실제 provider quota/429/retry|
|backpressure|queue-full typed reject|pod autoscaling throughput|
|tenant denial|cross-tenant credential 거절|모든 receiver authorization|
|tail rule|eligible 3개 중 breach와 orphan을 구분|production p99/network jitter|
|sampling|selected trace 일부만 보존|exporter durability/collector ingestion|
|rollout drain|deadline 뒤 unknown and reconcile|remote tool cancellation|

이 모의 장부에서 SLO 측정 대상 3건 가운데 지연 기준 초과가 1건, 고아 미확정이 1건 나왔을 때 “오류 예산 2/3 소진”이라고 계산되는 것은 어디까지나 **이 실험 규칙 아래에서 장부 셈법이 정확히 맞물려 돌아간다는 논리 검증**이다. 이를 실제 고객 서비스 약관(`SLA`)이나 월간 오류 예산 소진 속도(`burn rate`) 수치로 읽으면 안 된다. 실제 운영 지표를 내보내려면 실제 트래픽 시각, 표본 추출 및 유실 분모, 백분위수 계산 방식, 배포 버전, 리전, 외부 공급자 등급, 재시도와 취소의 회계 규칙이 모두 갖춰져야 한다.

## 34.3 Little의 법칙은 시작점이지 capacity 답안지가 아니다

대기열 이론의 가장 유명한 기초 공식인 **리틀의 법칙(`Little's Law`)**을 떠올려 보자. 식당이 안정적으로 돌아갈 때 식당 안에 동시에 머물고 있는 평균 손님 수($L$)는 초당 새로 들어오는 손님 도착률($\lambda$)에 손님 한 명이 대기하고 식사하며 머무는 평균 체류 시간($W$)을 곱한 값($L = \lambda W$)과 같다. 이 공식을 쓰면 각 단계에 동시에 몇 개의 작업 슬롯이 필요한지 어림셈으로 빠르게 검산해 볼 수 있다. 예를 들어 외부 도구 응답을 기다리는 시간($W$)이 두 배로 길어지면, 손님이 똑같은 속도로 들어와도 서버 메모리에 동시에 떠 있는 실행 수($L$)가 두 배로 불어난다.

하지만 에이전트 트래픽은 잔잔한 강물이 아니다. 손님이 한꺼번에 우르르 몰려오고(`bursty arrival`), 어떤 작업은 몇 분씩 자리를 차지하는 긴 꼬리 분포(`heavy-tail`)를 보이며, 한 요청이 여러 갈래로 새끼를 치고(`fan-out`), 느려진 탓에 터진 시간 초과가 재시도를 불러 대기열을 다시 덮치는 악순환(`retry feedback`)을 만든다. 평균값 하나만 넣고 계산한 좌석 수로는 이 폭풍을 제어할 수 없다.

```mermaid
flowchart TD
  I[arrival burst] --> Q[queue grows]
  Q --> W[wait grows]
  W --> T[client timeout]
  T --> R[retry / duplicate pressure]
  R --> P[provider quota contention]
  P --> Q
  Q --> B[backpressure / admission control]
  B --> F[fairness and degraded mode]
```

위 악순환 고리를 보면 재시도(`retry`)는 공짜로 얻는 가용성이 아님을 알 수 있다. 영수증 확인도 없이 시간 초과마다 재시도를 쏘아 대면 중복 사고 위험이 커질 뿐 아니라 외부 API 할당량 경합까지 부채질해 원래 줄 서 있던 요청들마저 다 같이 느려진다. 여러 갈래를 동시에 던져 보는 추측 실행(`speculative branch`) 역시 꼭 필요한 곳에만 제한적으로 쓰되, 취소 뒤에도 관성으로 돌아간 잔여 비용, 검증기 비용, 캐시 오염, 도구 부수 효과를 빠짐없이 비용 장부에 달아 두어야 한다. 몇 개의 갈래를 띄웠고, 몇 개를 취소했으며, 채택률은 얼마였고, 이긴 갈래(`winner`)뿐 아니라 버려진 패배 갈래(`loser`)가 태운 토큰과 도구 비용이 얼마였는지 적지 않은 채 “병렬로 돌렸더니 빨라졌다!”고 자랑하는 보고서는 반쪽짜리다.

## 34.4 capacity는 공정성과 권한의 문제이기도 하다

“먼저 온 순서대로 한 줄로 서세요(`global FIFO queue`)”라는 규칙이 언제나 공정한 것은 아니다. 마트 계산대가 딱 세 개뿐인데 한 손님이 수레 스무 대 분량의 물건을 싣고 와 세 계산대를 모두 점령해 버리면, 우유 한 팩만 사려는 뒤쪽 손님들은 하염없이 갇혀 버린다(`head-of-line blocking`). 에이전트 서비스에서도 엄청나게 긴 문맥과 느린 외부 도구를 쓰는 한 고객사(`noisy neighbor`, 시끄러운 이웃)가 모든 작업자 슬롯을 독차지하면 다른 고객사의 가벼운 읽기 요청까지 다 같이 마비된다. 테넌트별 동시 실행 상한, 가중 공정 대기열(`weighted fair queue`), 작업 등급별 예산, 길이 제한 대기열(`bounded queue`)은 이런 줄 막힘을 덜어 주는 핵심 장치다.

물론 격리는 줄 세우기만으로 끝나지 않는다. 한 테넌트의 자원 번호, 캐시 열쇠, 추적 라벨, 검색 후보 문서가 옆 테넌트로 새어 나가지 않도록 진입 관문 앞과 최종 수신자 앞 양쪽에서 권한을 거듭 확인해야 한다.

|제어|보호하는 것|새로 만드는 trade-off|반드시 기록할 항목|
|---|---|---|---|
|tenant concurrency cap|noisy neighbor|idle capacity가 남을 수 있음|tenant wait/reject rate|
|bounded queue|memory collapse, unbounded wait|즉시 reject 증가|queue depth, reject reason|
|provider token bucket|quota exhaustion|defer/starvation|refill policy, deferred age|
|priority lane|urgent read or recovery|low-priority starvation|priority justification|
|context/tool budget|cost explosion|quality degradation|budget exhaustion type|
|admission policy|unsafe write under overload|user-visible denial|policy revision and principal|

우선순위 차선(`priority lane`) 역시 단순한 속도 조절 손잡이가 아니다. 미확정 결과를 수습하는 복구·대조 작업에 최우선 차선을 내주면 `unknown` 위험은 빨리 걷어 낼 수 있지만 새로 들어온 대화형 사용자는 조금 더 기다려야 한다. 서버 과부하 때 위험한 외부 쓰기 작업을 우선 차단하면 당장의 기능 성공률 숫자는 낮아져도 시스템의 안전성은 굳건히 지켜진다. 그렇기 때문에 업무 응답 SLO, 안전 SLO, 사후 대조 SLO를 하나의 백분율 숫자로 뭉뚱그려 합치지 않는다.

## 34.5 비용 ledger: token, tool, cache, 사람의 비용을 분리한다

클라우드 모델 청구서에 찍히는 과금 토큰 수는 가장 눈에 잘 띄는 비용이지만 전체 운영비의 전부가 아니다. 입출력 토큰, 캐시 적중 토큰, 임베딩 생성과 벡터 검색, 외부 도구 API 수수료, 디스크 저장소와 외부 전송료(`egress`), 모니터링 데이터 수집 비용, 재시도, 검증기, 그리고 마지막으로 검토자(사람)가 투입한 시간까지 정책 범위 안에서 갈래별로 쪼개어 적어야 한다. 만약 특정 항목의 정확한 단가를 당장 매기기 어렵다면 `unknown_cost_component`(미산정 비용 항목)로 남겨 두어야지, 숫자 `0`을 적어 넣어 공짜인 것처럼 착시 효과를 내서는 안 된다.

|비용 항목|단위 예|누구에게 귀속하는가|왜 별도인가|
|---|---|---|---|
|model inference|tokens, requests, GPU-seconds|planner/worker/verifier|fan-out이 숨어 있음|
|tool execution|calls, seconds, bytes|logical effect|external quota/side effect와 연결|
|retrieval/cache|queries, storage bytes, hit/miss|run+tenant|hit은 authorization proof가 아님|
|retry/reconcile|attempts, lookup calls|unknown outcome|불확실성의 운영 비용|
|telemetry|spans/log bytes, cardinality|service plane|observability delivery가 effect와 다름|
|human escalation|minutes, approval count|risk class|자동화 score에서 사라지기 쉬움|

캐시가 적중(`cache hit`)해 응답 속도와 토큰 비용이 극적으로 줄어들더라도 모델 버전, 테넌트, 호출 주체, 정책 범위가 어긋나 있다면 절대 재사용해서는 안 된다. 캐시 열쇠(`cache key`)에 모델 버전과 프롬프트 틀뿐 아니라 권한 범위와 원본 데이터 스냅샷 세대 번호까지 함께 구워 넣어야 하는 이유가 여기에 있다. 캐시에서 빨리 꺼내 왔다는 사실이 곧 그 답과 권한, 승인이 지금 이 순간에도 유효하다는 뜻은 아니기 때문이다.

## 34.6 Prometheus와 telemetry: histogram만으로 완결되지 않는다

프로메테우스 히스토그램(`Prometheus histogram`)은 상위 꼬리 지연 시간을 집계하는 훌륭한 도구지만, 구간 눈금(`bucket` 경계)을 어떻게 자르느냐와 라벨 종류 수를 어떻게 묶느냐에 따라 지표의 정밀도가 완전히 달라진다. 구간을 너무 듬성듬성 자르면 정작 중요한 SLO 목표치 언저리의 아슬아슬한 변화가 뭉개져 안 보이고, 욕심을 부려 개별 테넌트나 `runId`를 라벨로 박아 넣으면 시계열 개수가 폭발해 모니터링 서버가 먼저 뻗어 버린다. 대표 예시(`trace exemplar`) 연결 역시 원인 추적을 거들 뿐 모든 요청을 빠짐없이 이어 주는 전수 조인 계약은 아니며, 32장에서 살펴본 대로 수집 파이프라인의 추출과 유실은 원래 실행 수와 다른 별도의 분모를 만든다.

따라서 건강한 운영 대시보드에는 최소한 다음 여섯 개의 패널을 나란히 배치해 교차 확인한다.

1. 진입 통과(`admitted`)·속도 제한 유예(`deferred`)·배압 거절(`rejected`)·권한 차단(`denied`) 건수를 사유별로 나누어 본다.
2. 대기열에서 줄 서 기다린 시간(`queue wait`)과 실제 일한 시간(`service duration`)을 서로 다른 두 개의 히스토그램으로 쪼개어 본다.
3. 미확정 외부 효과(`unknown effect`)가 얼마나 오래 방치되고 있는지와 영수증 대조 성공률을 본다.
4. 모델·도구·재시도·검증기 비용을 논리 호출 단위로 묶어 본다.
5. 표본 추출된 추적 건수와 영구 원장의 실제 실행 건수, 전송기 유실 건수를 한 화면에서 대조한다.
6. 테넌트 간 공정성, 낮은 우선순위 작업의 굶주림(`starvation`), 외부 공급자 할당량 고갈 속도를 살핀다.

## 34.7 실습: 부하 수치에 이름을 붙인다

1. 관문 통과 요청, 할당량 유예 요청, 대기열 만원 거절 요청, 교차 테넌트 권한 차단 요청을 각각 고유한 이벤트 타입으로 분리해 기록한다.
2. 모의 대기 시간과 처리 시간에는 반드시 `simulated_*_ms`라는 이름표를 붙이고 로컬 파이썬 실행 시간과 섞지 않는다.
3. 배포 종료 마감 시한(`drain deadline`)을 넘긴 작업은 외부 효과 결과를 `Unknown`으로 남기고 영수증 대조 대기열에 정확히 밀어 넣는다.
4. 추적 표본 추출 비율을 10%로 확 줄이더라도 원본 실행 원장의 전체 통과 분모는 1도 줄어들지 않는지 확인한다.
5. `p50 / p95 / p99` 지연 수치를 보고서에 실을 때는 표본 개수, 히스토그램 구간 설정, 시간 초과 절단(`censoring`) 처리 규칙, 리전 및 공급자 버전을 반드시 함께 명기한다.
6. 추측 분기와 재시도에서 탈락한 패배 갈래(`loser`)의 지출을 최종 승리 요청의 원가 계산에서 슬쩍 빼지 않는다.

## 34.8 비보장과 체크리스트

이 장의 결정론적 부하 장부는 실제 쿠버네티스 클러스터, 오토스케일러, 상용 모델 API, 사내 네트워크에 실전 부하를 쏘아 측정한 벤치마크가 아니다. [Kubernetes controller의 rate-limiting queue 사용](https://github.com/kubernetes/kubernetes/blob/98e9da3000734733127c8ac3bdb77b42ad61c31b/pkg/controller/deployment/deployment_controller.go#L479-L519) 코드는 컨트롤러가 속도 제한 대기열로 상태를 맞추는 실제 구현 사례를 보여 주지만, 우리 에이전트 서비스의 초당 처리량을 보증해 주지는 않는다. 실험에 입력한 `4ms / 7ms`나 `0 / 3 / 6ms`를 성능 벤치마크 수치로 인용하지 않는다.

* SLO 계산 분모에 정당한 거절, 시간 초과, 미확정 외부 효과를 각각 어떻게 반영할지 명문화된 계약이 있는가?
* 대기열 대기 시간, 순수 처리 시간, 영수증 대조 경과 시간, 사용자 체감 응답 시간을 별개의 지표로 분리해 보여 주는가?
* 진입 관문 제어·테넌트 격리·최종 수신자 권한 검사가 서로 다른 세 겹의 방어선임을 유지하고 있는가?
* 비용 결산 보고서에 재시도, 버려진 추측 분기, 검증기, 관측 데이터 수집, 사람 검토 비용을 숨김없이 포함했는가?
* 용량 실험 그래프와 문장마다 실제 물리 시계 측정인지 통제된 모의실험인지 명확히 표시했는가?

좋은 SLO는 겉보기 지표를 예쁘게 마사지하는 홍보 문구가 아니다. 트래픽 폭주와 장애 한복판에서 **누가 줄을 서 기다리고, 누가 문전에서 거절당하며, 무엇이 미확정으로 남고, 그 대가로 얼마의 비용을 더 치렀는지를 정직하게 드러내는 운영 계약**이다.

## 34.9 speculation은 latency를 사는 fan-out 지출이다

급한 약속 장소에 빨리 가려고 택시 앱 세 개로 동시에 택시 세 대($n=3$)를 부르는 장면을 떠올려 보자. 가장 먼저 도착한 한 대만 골라 타면 내가 기다리는 시간은 분명 짧아지지만, 취소 연락을 받기 전에 이미 출발해 버린 나머지 두 대의 호출 수수료와 도로 혼잡 비용은 고스란히 치러야 한다. 에이전트에서 독립된 분기 $n$개를 동시에 띄우는 **추측 실행(`speculation`)**도 똑같다. 첫 성공까지의 시간은 줄어들지 몰라도 한 번의 시행에 드는 기대 총비용은 아래 합계처럼 불어난다.

$$
E[C_{trial}]=\sum_{i=1}^{n}P(i\text{가 취소 전 시작})\cdot(C^{token}_i+C^{tool}_i+C^{queue}_i)
$$

취소가 협조적 신호로만 전달되는 환경에서는 1등 갈래(`winner`)가 결정되어 취소 알림을 뿌린 뒤에도, 이미 출발해 버린 외부 도구와 모델 API 스트림이 멈추지 않고 토큰과 요금을 계속 태울 수 있다. 그래서 병렬 분기 예산은 단순히 최대 갈래 수(`max_branches`) 하나로만 막지 않고, 최대 실제 시작 호출 수(`max_started_calls`), 최대 토큰 합계(`max_tokens`), 최대 도구 비용(`max_tool_cost`), 취소 유예 시간(`cancel_grace_ms`)으로 세밀하게 쪼개어 상한을 건다.

### queue budget과 SLO

리틀의 법칙 $L=\lambda W$에서 체류 시간 $W$ 자리에 순수 작업 시간만 대입하면 대기열에서 줄 서 기다린 시간이 감쪽같이 사라지는 함정에 빠진다. 고객과 약속한 전체 마감 시한 $D$를 지키려면 진입 관문은 세 구간의 상위 99% 꼬리 시간을 모두 더한 값이 시한 안에 들어오는지 보수적으로 확인해야 한다.

$$
W_{queue,p99}+W_{service,p99}+W_{reconcile,p99}\le D
$$

네트워크 단절이나 철 지난 정책 세대 때문에 안전 차단(`fail-closed`)당한 요청이 곧바로 재시도로 되돌아오면, 클러스터 입장에서는 그것도 똑같은 새 손님 도착(`arrival`)이다. 한도 없는 자동 재시도는 겨우 숨을 고르며 회복 중인 클러스터에 다시 부하 폭탄을 퍼붓는다. 따라서 테넌트별 재시도 예산, 지수 백오프, 무작위 흔들림(`jitter`), 회로 차단기 상태를 모두 용량 장부 안에 함께 묶어 관리해야 한다.

| 예산 | 측정 단위 | 초과 시 행동 |
|---|---|---|
| queue | 대기 ms·depth | admission reject 또는 degrade |
| fan-out | 시작 branch·동시 tool | 새 branch 금지 |
| token | input/output tokens | 작은 context·종료 |
| reconciliation | receiver 조회 수·시간 | unknown으로 승격 |
| telemetry | exporter queue·drop | 효과 경로는 계속, 경보 발생 |

### RPO/RTO를 SLO 옆에 둔다

복구 시점 목표(`RPO`) 역시 “최대 5분 치 데이터 손실”처럼 뭉뚱그려 적을 수 없다. 내부 체크포인트 이벤트, 외부 영수증, 보안 정책 세대 번호마다 허용할 수 있는 손실 한도가 전혀 다르기 때문이다. 복구 시간 목표(`RTO`) 또한 서버 포트가 다시 열린 시각과 미확정 작업들의 대조까지 안전하게 끝난 시각을 뚜렷이 가른다. 웹 서버 포트는 열려 200 응답을 주는데 뒤편에 철 지난 복제 노드와 미확정 결제들이 잔뜩 남아 있다면, 기계적으로는 켜졌을지 몰라도 업무 복구는 아직 끝나지 않은 것이다.

```mermaid
flowchart LR
  A[admission] --> Q[tenant queue]
  Q --> F[bounded fan-out]
  F --> X[tool/provider]
  X --> R[receipt reconcile]
  R --> S[SLO postcondition]
  T[telemetry] -. drop 가능 .-> S
```

## 34.10 stage별 queueing model로 병목을 찾는다

에이전트 런타임을 커다란 단일 블랙박스 서버 하나로 보지 말고, 진입 관문($Q_a$), 언어 모델($Q_m$), 검색기($Q_r$), 외부 도구($Q_t$), 검증기($Q_v$), 영수증 대조기($Q_c$) 여섯 개의 요금소가 그물처럼 연결된 **다단계 대기열 네트워크(`queueing network`)**로 바라보자. 한 요청이 내부에서 루프를 돌거나 여러 갈래로 쪼개지면 똑같은 요금소를 여러 번 방문하게 된다. 단계 $j$를 요청 한 건이 평균 $V_j$번 방문하고 한 번 통과할 때마다 평균 $S_j$초씩 걸린다면, 요청 한 건이 그 단계에 요구하는 총 일감은 $D_j = V_j S_j$다. 그 단계에 배치된 일꾼(슬롯) 수가 $m_j$개일 때, 일꾼 1인당 부담이 가장 큰 단계가 가장 먼저 숨이 차 포화 상태에 빠진다.

$$
U_j=\lambda V_j S_j/m_j
$$

여기서 평균 가동률 $U_j$가 `1`(100%)보다 한참 작다고 안심해서는 안 된다. 작업 시간이 긴 꼬리 분포를 띠고 추측 분기의 패배 갈래들이 취소 신호를 늦게 받아 자리를 비켜 주지 않으면, 순간적인 방문 횟수 $V_j$가 급등하며 `p99` 지연 시간이 순식간에 무너진다. 그래서 각 요금소 단계마다 도착 건수, 시작 건수, 완료 건수, **취소 신호는 보냈지만 아직 돌고 있는 건수(`canceled-but-running`)**, 마감 시한 초과 건수를 각각 따로 세어야 병목의 진범을 잡을 수 있다.

| stage | admission budget | 실행 budget | 포화 시 degrade |
|---|---|---|---|
| model | token estimate·provider quota | concurrent streams | 작은 context·낮은 tier |
| retrieval | candidate k·query count | index concurrency | exact 금지·k 축소가 아닌 read-only fallback |
| tool | authority class·cost ceiling | receiver slots | queue 또는 승인 요청 |
| verifier | evidence count·deadline | parallel checks | unknown, 임의 approve 금지 |
| reconcile | unknown effect count | lookup QPS | bounded backoff·사람 인계 |

### fan-out의 실제 잔여 비용

병렬 분기 $n$개 중 첫 성공이 나오자마자 나머지 패배 갈래들에 취소 명령을 날려도 이미 엎질러진 비용은 남는다. 분기 $i$가 시작된 시각 $a_i$, 취소 명령이 내려진 시각 $c_i$, 그리고 실제로 프로세스나 스트림이 완전히 멈춘 시각 $z_i$를 기록해 두면, 취소 이후에도 헛돌며 낭비된 잔여 시간의 합은 $\sum_i (z_i - c_i)^+$가 된다(여기서 $(\cdot)^+$는 양수일 때만 더한다는 뜻이다). 모델 토큰 스트리밍, 원격 배치 작업, 로컬 자식 프로세스마다 완전히 멈췄음을 증명하는 종료 영수증이 제각각이므로, 절대 `cancel()` 함수를 호출한 시각을 곧바로 비용 종료 시각으로 착각해 0원 처리하지 않는다.

```text
if queue_wait_p99 > queue_budget:
    reject before model/tool allocation
if active_fanout >= tenant.fanout_cap:
    do not start another speculative branch
on winner:
    signal losers
    account until each loser reaches terminal receipt
```

### error budget을 결과 유형별로 태운다

가용성 SLO를 집계할 때 미확정(`unknown`) 건을 성공으로 쳐 주면 실제 위험이 은폐되고, 그렇다고 일반 서버 크래시와 똑같은 실패로만 묶어 벌점을 매기면 위험 앞에서 안전하게 브레이크를 밟은 정직한 시스템을 벌주는 꼴이 된다. 따라서 대시보드는 근거가 확인된 성공, 보안 정책 거절, 용량 초과 거절, 시간 초과, 외부 공급자 장애, 미확정 외부 효과를 여섯 갈래로 또렷이 나눈다. 각 갈래가 소비하는 예산도 다르다. 미확정 효과는 즉시 사후 대조 일꾼 용량을 끌어다 쓰고, 용량 초과 거절은 진입 제어 튜닝 신호로, 보안 정책 거절은 방어막이 정상 작동했다는 건강 신호로 읽는다.

복구 시간(`RTO`) 보고 역시 `HTTP 포트 열림`, `신규 진입 허용`, `미확정 외부 효과 대조 완료`, `전 테넌트 정책 세대 수렴` 네 개의 이정표 시각을 나누어 적는다. 복구 시점(`RPO`)도 내부 이벤트, 외부 영수증, 관측 로그별로 각각 몇 건을 잃었는지 따로 적는다. “15분 만에 장애 복구 완료”라는 뭉뚱그린 한 줄 보고서로는 과연 어느 방어선까지 정상으로 돌아왔는지 아무도 알 수 없다.

### capacity 실험 설계

```mermaid
flowchart TD
  B[고정 arrival trace] --> C[control: fanout 1]
  B --> F[variant: bounded fanout]
  C --> M[stage ledger]
  F --> M
  M --> O{동일 utility oracle?}
  O -->|no| X[비용 비교 무효]
  O -->|yes| P[p50/p95/p99·token·tool·residue 비교]
```

용량 비교 실험을 할 때는 요청 도착 시간표(`arrival trace`), 문제 난이도 구성, 모델 버전, 캐시 초기 상태, 도구 지연 모의 조건, 그리고 정답 채점 기준(`utility oracle`)을 양쪽 모두 똑같이 고정한다. 처리량 숫자를 높이려고 쉬운 질문을 더 섞어 넣거나 실패한 병렬 갈래를 분모에서 슬쩍 빼 버리면 공정한 용량 비교가 깨진다. 또한 예열 구간(`warm-up`), 안정 가동 구간(`steady state`), 과부하 폭주 구간, 회복 구간을 각각 별도의 창으로 쪼개어 분석한다.

### 운영 진단 질문

현장에서 지연 경보가 울리면 아래 여섯 질문을 순서대로 던져 병목 지점을 좁혀 간다.

- 대기열 줄(`queue depth`)은 길게 늘어섰는데 정작 작업 시작 속도가 낮다면, 동시성 잠금(`semaphore`)·외부 할당량·먹통이 된 작업자 셋 중 무엇이 길을 막고 있는가?
- 외부 모델 API 응답 속도는 평소처럼 빠른데 전체 체감 `p99`만 치솟았다면, 내부 줄 서기 시간과 패배 분기의 취소 찌꺼기가 얼마나 자리를 차지하고 있는가?
- 재시도 비율이 뛴 시각에 새로운 효과 열쇠(`unique effect key`)가 함께 늘었는가(위험한 중복 시도), 아니면 같은 열쇠의 영수증 조회만 늘었는가(안전한 대조)?
- 특정 테넌트의 독점과 거절 사유가 전체 평균 그래프 뒤에 가려져 있지는 않은가?
- 관측 전송기가 로그를 버리는 바람에 지표 계산의 분모 자체가 줄어든 착시는 아닌가?
- 작업자 서버를 수평 확장(`scale-out`)한 직후 오히려 하위 수신자의 초당 조회 한도나 영수증 대조 대기열이 새로운 병목으로 터지지 않았는가?

결국 용량 계획의 정답은 “작업자 컨테이너를 몇 개 띄울까?”라는 단순 산수가 아니다. **어느 단계에 어떤 권한의 일감을 얼마나 들여보내고, 마감 시한 안에 끝나지 못한 일감을 어떤 안전한 최종 상태로 매듭지을지 정하는 설계**다.

### 수치 예제: 평균은 충분하지만 tail은 실패하는 경우

간단한 산수로 평균의 함정을 직접 확인해 보자. 초당 8개의 요청이 들어오고, 평소 요청 한 건이 모델 요금소를 평균 2번 방문해 한 번에 120ms(0.12초)씩 쓴다면 요청당 모델 소요 시간은 240ms(0.24초)다. 동시 스트림 슬롯이 4개 준비되어 있다면 평균 가동률은 $8 \times 0.24 / 4 = 0.48$, 즉 48%밖에 안 된다. 이 평균 숫자만 보면 서버가 절반 넘게 놀고 있는 태평성대처럼 보인다. 하지만 전체 요청 중 단 5%가 검증기 재호출 루프에 걸려 모델을 8번씩 방문하고 외부 도구 시간 초과 뒤 영수증 대조 슬롯까지 붙들고 늘어지면 어떻게 될까? 상위 1%(`p99`) 구간의 방문 횟수와 대기 시간은 평균 공식이 예측한 평화로운 숫자를 비웃듯 수직으로 치솟는다. 부하 장부에 평균값 대신 방문 횟수 분포 히스토그램과 분기별 시작·종료 시각을 남기는 이유가 바로 이 5%의 꼬리 괴물을 잡기 위해서다.

자동 확장기(`autoscaler`) 역시 대기열 길이 하나만 보고 서버를 늘려서는 안 된다. 대기열 입구 앞에서 진입 거절이 일어나고 있으면 대기열 길이는 0에 가까운데 실제 고객 수요는 폭발 중일 수 있고, 반대로 외부 모델 API의 `429 Too Many Requests` 오류 때문에 재시도가 대기열을 부풀리고 있을 때는 우리 작업자 컨테이너를 백 대 더 띄워 봐야 외부 할당량은 1도 늘어나지 않는다. `유효 도착 → 관문 통과 → 작업 시작 → 유의미한 완료 → 미확정 잔여분` 다섯 숫자의 흐름을 한 줄로 이어 보아야 비로소 어디를 늘리고 어디를 조일지 올바른 방향이 나온다.

월말 비용 회고 회의에서도 성공한 요청 한 건당 평균 단가만 보고해서는 안 된다. 취소된 패배 분기, 비싼 검색을 다 해 놓고 마지막 권한 검사에서 기각된 요청, 철 지난 정책 때문에 다시 돈 재시도, 영수증 사후 조회, 사람 검토자가 쓴 시간을 원인별로 꼬리표 붙여 결산한다. 이 영수증 내역서가 있어야 추측 분기를 줄일지, 권한 검사를 검색 앞단으로 당길지, 수신자 조회 API를 개선할지 돈이 되는 투자 우선순위를 정할 수 있다.

물론 비교할 때는 측정 기간과 환율, 클라우드 모델의 단가 개정 버전까지 함께 고정해 두는 것을 잊지 않는다.

## 원전 바로가기

- [Kubernetes HPA의 queue·reconcile 경계](https://github.com/kubernetes/kubernetes/blob/98e9da3000734733127c8ac3bdb77b42ad61c31b/pkg/controller/podautoscaler/horizontal.go#L223-L306)
- [OpenTelemetry BatchSpanProcessor의 queue/export contract](https://github.com/open-telemetry/opentelemetry-specification/blob/29ae8c7710d2ea52e21a5ff81fb1cd657bcd3306/specification/trace/sdk.md#L420-L482)
- [Prometheus instrumentation·cardinality guidance](https://github.com/prometheus/docs/blob/6ee5b68a4660d0b4e7999c9ae8ddb025ca400aef/docs/practices/instrumentation.md#L175-L200)
