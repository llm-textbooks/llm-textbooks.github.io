# 16장. Planner의 DAG는 세계의 의존성 그래프가 아니다

> **이 장의 킥** — 요리 레시피 도면에 ‘양파 썰기’와 ‘고기 굽기’ 사이에 화살표가 안 그어져 있다고 해서 도마 하나와 가스불 하나뿐인 부엌에서 두 요리가 충돌 없이 동시에 끝나는 것은 아니다. 계획기(`planner`)가 그린 작업 그래프(`DAG`)는 데이터 입출력 순서만 선언할 뿐이므로, 도면 바깥에 숨은 API 할당량·파일 잠금·병합 순서 법칙을 스케줄러가 따로 지켜야 병렬 실행이 자폭으로 끝나지 않는다.
>
> - **왜 읽는가:** 도면상 독립인 두 작업자를 동시에 띄웠다가 똑같은 외부 API의 초당 호출 제한을 갉아먹어 둘 다 타임아웃이 나거나, 먼저 끝난 작업 순서대로 덮어쓰다가 네트워크 지연에 따라 최종 결과가 매번 바뀌는 장애를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 계획기-작업자(`planner-worker`) 아키텍처나 작업 의존성 그래프(`DAG`) 실행 엔진을 설계하고 병렬 합류 규칙을 세울 때 · **건너뛰어도 될 때** — 작업 그래프 스케줄링은 이미 정리되어 있고 여러 에이전트가 토론·투표·검증기로 답을 고르는 집단 의사결정의 함정이 궁금하다면 [17장](./17-debate-vote-verifier.md)으로 넘어가도 좋다.

“1단계로 자료를 검색하고, 2단계로 핵심을 요약한 뒤, 3단계로 최종 보고서를 작성한다”는 계획표는 사람 눈에 참 깔끔하게 읽힌다. 하지만 계획기가 그린 도면에서 작업 A와 작업 B 사이에 연결 화살표(`edge`)가 없다고 해서, 두 작업이 현실 세계에서도 같은 인증 열쇠, 같은 초당 호출 한도(`rate-limit bucket`), 같은 로컬 파일, 같은 낡은 스냅샷을 나눠 쓰지 않는다는 뜻은 결코 아니다. 튼튼한 계획기-작업자(`planner-worker`) 시스템은 계획기가 선언한 선후 관계를 실행 가능한 상태 전이로 옮기되, 도면에 적히지 않은 숨은 자원 충돌은 철저히 보수적으로 감싸 안아야 한다. 일감을 화살표대로 쪼개어 병렬로 던지는 것만으로는 절반도 채 오지 못했다.

## 16.1 task graph가 답하는 질문

개별 작업 꼭짓점 `v`를 `(id, purpose, inputs, outputs, predecessor, budget, effectClass)` 일곱 항목의 묶음으로 적고, 방향성 비순환 그래프 `G=(V,E)`의 화살표 `(u,v)`를 “작업 `v`가 출발하려면 선행 작업 `u`의 특정 산출물이 먼저 준비되어야 한다”는 선언으로 정의해 보자. 이 그래프 덕분에 스케줄러는 지금 당장 출발선에 세울 수 있는 준비 작업 집합(`Ready`)을 깔끔한 수식 한 줄로 뽑아낼 수 있다.

\[
Ready = \{v \mid \forall u:(u,v)\in E,\ terminal(u)\land admissible(output_u)\}.
\]

식 안을 자세히 보면 단순히 선행 작업 `u`가 끝났다(`terminal`)는 조건뿐 아니라 그 산출물이 검증을 통과해 채택 가능(`admissible`)해야 다음 작업의 문이 열린다. 그런데 이 `Ready` 집합에 들어왔다는 사실이 내용의 진실성이나 시스템 자원의 안전까지 보증해 주지는 않는다. 계획기가 머릿속으로 도면을 그릴 때는 미처 알 수 없었던 디스크 파일 잠금, 외부 벤더 할당량, 검색 문서 속 프롬프트 주입, 동일 데이터베이스 행 충돌, 실시간 정책 변경은 모두 화살표 집합 `E` 바깥에 숨어 있기 때문이다. 그래서 스케줄러는 도면의 `Ready` 판정 뒤에 자원 그룹·고객사 할당량·외부 효과 울타리·취소 규칙을 따지는 **별도의 입장 검문소(`admission`)**를 한 단 더 두어야 한다.

```mermaid
flowchart TD
 P[Planner: declared tasks] --> G[Task DAG]
 G --> R[Ready-set calculator]
 R --> A[Admission: budget / quota / capability]
 A --> W[Workers]
 W --> O[Private observations]
 O --> V[Verifier + join]
 V -->|admissible| N[Next ready tasks]
 V -->|stale/failed| X[replan / compensate]
 H[Hidden dependency: same API, lock, snapshot] -.not represented.-> G
```

논문 [LLMCompiler](https://arxiv.org/abs/2312.04511v3)는 계획기, 작업 인출 유닛, 병렬 실행기 세 모듈로 도구 호출 오케스트레이션을 짜는 명쾌한 직관을 보여 주고, [Graph of Thoughts](https://arxiv.org/abs/2308.09687v4) 역시 추론 단계를 일직선 사슬이 아닌 그래프 꼭짓점과 의존성으로 엮어 결합·개선하는 틀을 제시한다. 다만 두 연구의 아이디어를 운영 서버로 가져올 때는 분명한 선을 그어야 한다. 연구 논문의 그래프 모델이 실무 스케줄러의 숨은 자원 충돌 탐지기나 외부 쓰기 트랜잭션까지 저절로 제공해 주지는 않는다.

## 16.2 실패 장면: edge가 없어서 동시에 망한 두 worker

현장에서 실제로 벌어지는 아찔한 자충수를 하나 보자. 계획기가 작업 A(‘현재 보안 정책 문서 검색’)와 작업 B(‘실시간 배포 상태 조회’) 사이에 아무 데이터 의존성이 없으니 둘을 완벽한 독립 병렬 작업으로 선언했다. 그런데 막상 뚜껑을 열어 보니 두 도구 모두 뒤에서 초당 10회(`10 RPS`) 제한이 걸린 똑같은 외부 API 계정을 공유하고 있었다. 먼저 출발한 작업 A가 검색 질의를 열 갈래로 확장해 할당량을 순식간에 바닥내 버리는 바람에, 나란히 출발한 작업 B는 응답 시간 초과로 뻗어 버렸다. 그러자 계획기는 B의 실패 보고를 받고 “현재 배포 서버의 생사를 알 수 없음!”이라는 심각한 오판을 내린다. 바깥 배포 서버는 멀쩡히 잘 돌고 있었는데, **우리 스케줄러가 스스로 만든 병렬 경합이 관측 실패를 빚어낸 것**이다.

이 문제의 해법은 언어 모델에게 세상의 모든 숨은 자원 구조를 독심술처럼 알아맞히라고 다그치는 것이 아니다. 도구 등록 명세서에 미리 `속도 제한 그룹(rateLimitGroup)`, `인증 대상(credentialAudience)`, `데이터 스냅샷`, `외부 효과 영역(sideEffectDomain)`, `배타 잠금 키(exclusiveKey)`를 적어 두고, 아직 성격을 잘 모르는 낯선 도구는 낙관적인 독립 취급 대신 보수적인 직렬 그룹으로 묶어 두는 것이다. 그러면 도면상 출발 준비(`DAG-ready`)가 끝난 작업이라도 입장 검문소에서 잠시 순서를 기다리며(`deferred`) 서로의 발을 밟지 않게 된다.

|판정|의미|scheduler 행동|
|---|---|---|
|DAG-ready|선언된 predecessor가 끝남|admission으로 보냄|
|admitted|resource/capability/budget 통과|worker에 dispatch|
|observed|worker가 결과 또는 실패 반환|private queue에 둠|
|admissible|source·revision·schema 통과|downstream 입력으로 승격|
|committed|receiver receipt 확인|effect ledger를 닫음|

## 16.3 worker 결과에는 값보다 계약이 먼저 온다

작업자(`worker`)가 달랑 `"배포 상태 정상입니다"`라는 문자열 한 줄만 부모에게 던져 주면 계획기는 다음 화살표로 넘어가도 안전한지 판단할 근거가 전혀 없다. 작업자가 돌려주는 결과 봉투(`envelope`) 겉면에는 작업 번호, 상위 실행 번호, 읽은 입력 해시와 버전, 실행한 도구 시도 번호들, 출력 스키마 버전, 원문 출처 좌표, 관측 시각, 종료 사유, 상관 코호트, 소모 비용이 빠짐없이 찍혀 있어야 한다. 여기서 ‘성공’이란 프로세스 종료 코드 `0`이 아니라 **약속된 결과 계약을 모두 채운 검증 가능한 관측**을 뜻한다.

```python
# 축약 예제다. dataclass import와 Replan·Revalidate 구현이 없어 그대로 실행되지는 않는다.
@dataclass
class TaskResult:
    task_id: str
    run_id: str
    input_revision: str
    output: object
    schema_revision: str
    source_spans: list[str]
    terminal: str              # succeeded, failed, cancelled, unknown
    cost: dict
    effect_receipts: list[str]

def downstream_input(result, current_revision):
    if result.terminal != "succeeded":
        return Replan("no admissible observation")
    if result.input_revision != current_revision:
        return Revalidate(result)
    if not result.source_spans:
        return Replan("unsupported result")
    return result.output
```

위 코드는 설계 검토를 돕는 뼈대 모형일 뿐 원격 수신자의 영구 저장이나 취소 보장을 대신 증명해 주지는 않는다. 오히려 경계가 또렷이 적혀 있기 때문에 날카로운 리뷰 질문을 던지기 쉬워진다. 만약 `terminal = "cancelled"`(취소됨)로 돌아왔는데 작업자가 취소 직전에 이미 외부 쓰기를 출발시켰다면 `effect_receipts`는 어디서 대조할 것인가? 작업 도중 기준 버전이 올라갔다면 무조건 버릴 것인가, 호환 규칙으로 재검증(`Revalidate`)할 것인가?

## 16.4 병렬성의 이득은 join 이후에 계산한다

14장에서도 보았듯 계획기가 일꾼 열 명을 한꺼번에 풀어 가장 먼저 들어온 결과 하나만 쓰고 아홉 개를 버린다면, 아홉 명이 태운 토큰과 도구 실행 시간, 검증 비용, 취소 잔여 비용은 고스란히 청구서에 남는다. 병렬 작업 그래프의 진짜 순이익은 1등 도착 시각이 아니라 제한 시간 안에 **합류 검문을 무사히 통과할 결과**를 얻을 확률과 총비용의 차이로 따져야 한다.

\[
Benefit = P(admissible\ before\ deadline)\times savedLatency
- (workerCost + verifyCost + cancellationResidue + contentionCost).
\]

이 계산에서 작업자들 사이의 오류 상관관계(`correlation`)를 빼먹으면 장밋빛 착시에 빠진다. 똑같은 모델 버전과 프롬프트, 똑같은 문서 스냅샷을 나눠 가진 일꾼 세 명의 답안은 세 번의 독립 관측이 아니다. 공정하게 성능을 비교하려면 총 토큰 예산을 똑같이 묶어 둔 상태에서 단일 작업자, 진짜 독립된 작업자들, 같은 자료를 공유한 작업자들, 그리고 계획기-작업자-검증기 조합을 나란히 대조해야 한다.

## 16.5 dataflow가 effect ordering을 대신하지 않는다

‘코드 빌드 작업이 끝나야 테스트 작업을 돌릴 수 있다’는 데이터 흐름(`dataflow`) 화살표와, ‘담당자 승인 영수증이 확인된 뒤에야 운영 서버 배포를 실행할 수 있다’는 외부 효과 순서(`effect ordering`)는 겉모양은 같은 화살표여도 본질이 완전히 다르다. 앞의 화살표는 입력 파일이 준비되었는지를 따지는 기술적 선후 관계이고, 뒤의 화살표는 권한·중복 방지·수신자 강제가 걸린 보안 통제선이다. 일반 작업자가 배포 계획서를 멋지게 짜 올리는 일은 준비(`prepare`) 단계까지는 될 수 있어도, 실제 반영(`commit`) 방아쇠는 반드시 단일 확정 권한자가 최신 정책과 상태 버전을 다시 대조한 뒤에만 당겨야 한다.

```mermaid
sequenceDiagram
 participant P as Planner
 participant B as Build worker
 participant T as Test worker
 participant C as Commit authority
 participant R as Receiver
 P->>B: task(build)
 B-->>P: artifact + digest
 P->>T: task(test, digest)
 T-->>P: evidence + verdict
 P->>C: request commit
 C->>C: recheck policy/revision/budget
 C->>R: commit(idempotency key)
 R-->>C: durable receipt
 C-->>P: committed or unknown
```

## 16.6 관측: task graph와 trace graph를 섞지 않는다

계획기가 선언한 작업 그래프의 화살표(`predecessor`)와 분산 추적 화면에 찍힌 스팬의 부모-자식(`span parent`) 관계는 우연히 모양이 닮아 보여도 서로 다른 기록이다. 추적 스팬은 어느 함수 안에서 어느 비동기 호출이 시간상 열렸는지를 보여 줄 뿐 논리적 데이터 의존성의 증명이 아니다. 작업자가 실패해 재시도할 때도 반드시 새 시도 번호(`attempt ID`)를 붙여 구분해야 하며, 지표에는 대기열 체류 시간·입장 거절 수·활성 작업자 수·합류 지연·검증 지연·구식 결과 비율·주인 잃은 외부 효과 비율을 남긴다. 물론 추적 속성이나 지표 꼬리표에 프롬프트 원문과 인증 비밀키, 개인 식별자를 넣지 않는 철칙은 여기서도 예외가 없다.

특히 OpenTelemetry 공식 사양은 추적 수집 여부(`sampling decision`)가 스팬 생성 시점에 결정되어 하위 기록과 내보내기에 영향을 준다고 명시한다. [OpenTelemetry SDK trace specification](https://github.com/open-telemetry/opentelemetry-specification/blob/29ae8c7710d2ea52e21a5ff81fb1cd657bcd3306/specification/trace/sdk.md#L288-L346) 즉 추적 대시보드에서 특정 작업 스팬이 안 보인다는 사실은 표본 추출에서 빠졌다는 뜻일 수 있으므로 절대 “그 작업이 실행되지 않았다”는 증거로 읽으면 안 된다. 지속 장부의 종료 레코드와 관측 텔레메트리는 서로의 빈틈을 메우는 보완 관계다.

## 16.7 실습: 계획을 실행 전에 깨뜨려 보기

새 워크플로를 운영에 올리기 전에 아래 여섯 걸음으로 도면을 먼저 흔들어 보자.

1. 모든 작업 꼭짓점마다 입력·출력 버전과 필수 출처 요건을 표로 적는다.
2. 화살표 하나마다 “선행 작업의 정확히 어느 출력 필드 때문에 이 순서가 필요한가?”를 한 문장으로 적어 본다. 적지 못하면 가짜 화살표다.
3. 각 작업이 부르는 도구마다 할당량 버킷·인증 주체·스냅샷·외부 효과 영역을 표시한다.
4. 화살표가 없는데 똑같은 자원 그룹을 쓰는 두 작업을 찾아 입장 제한 그룹으로 묶는다.
5. 작업자 하나를 결과 전송 직전에 강제 종료시키고 합류기가 성급한 실패 대신 `unknown`을 유지하는지 확인한다.
6. 합류 직전에 정책 버전을 하나 올리고 철 지난 작업 결과가 다음 단계 입력으로 승격되지 않는지 확인한다.

|검사|통과 기준|실패하면|
|---|---|---|
|cycle|ready set이 0인데 unfinished task 없음|plan reject|
|schema|downstream이 typed result만 읽음|replan|
|budget|verify reserve가 남음|새 fork 중지|
|effect|prepare와 commit authority 분리|manual approval|
|orphan|receipt 조회 전 success 금지|reconcile queue|

## 16.8 계획을 artifact로 취급하는 법

계획기가 뱉어 낸 계획을 자유로운 자연어 할 일 목록(`bullet list`)으로만 남겨 두면 나중에 작업자가 무슨 약속을 지켰는지 검증할 방법이 없다. **계획서(`plan`) 자체를 버전과 스키마가 있는 정식 실행 산출물(`artifact`)로 다루어야 한다.** 계획 버전, 작업 번호, 선행 작업 번호 목록, 입출력 자료형 계약, 자원 사용 선언, 예상 외부 효과 등급, 중단 조건을 구조화해 저장한다. 실행 도중에 계획을 고쳐야(`replan`) 한다면 옛 그래프를 슬쩍 덧칠하지 말고 새 계획 버전을 발급해, 이미 끝난 작업이 엉뚱한 새 그래프의 결과물처럼 둔갑하지 않게 해야 한다. 이는 언어 모델이 처음부터 완벽한 그래프를 그려 낼 것이라 믿어서가 아니라, 오히려 잘못 그린 계획을 즉시 눈으로 포착하기 위해서다.

계획 변경 차이(`plan diff`)를 심사할 때도 작업 제목의 띄어쓰기가 바뀐 것과 ‘배포 작업 앞에 걸려 있던 테스트 통과 의존성 화살표가 삭제된 것’은 무게가 완전히 다르다. 뒤의 변경은 실행 안전망 자체를 걷어 내는 일이다.

### planner를 평가하는 실용 지표

‘전체 작업 중 몇 개가 완료되었는가’는 계획기 실력을 재는 가장 둔한 자다. 훨씬 날카로운 운영 지표는 선언된 화살표 바깥에서 뒤늦게 터진 숨은 자원 충돌 비율, 재계획 사유 분포, 검증기가 문 앞에서 막아 낸 불량 후속 입력 건수, 검증 예비 예산 고갈 빈도, 주인 잃은 시도 건수, 계획 버전이 불필요하게 출렁인 횟수다. 동시 실행 숫자는 높은데 최종 합류 시간(`join latency`)이 전혀 줄지 않았다면 계획기는 쓸모 있는 일 대신 바쁜 혼잡만 만들어 낸 셈이다. 거꾸로 되돌릴 수 없는 쓰기 작업 앞에 일부러 직렬 안전 울타리를 세워 `p99` 지연이 조금 늘어난 것은 최적화 실패가 아니라 정당한 안전 비용이다.

### 수직 walkthrough

“새로 출시된 모델 API 문서의 사내 호환성을 평가해 보고서를 올려라”라는 업무를 따라가 보자. 계획기는 (1) 공식 문서 수집, (2) 스키마 대조, (3) 읽기 전용 호환성 점검 실행, (4) 보고서 초안 작성 네 단계를 그린다. (1)과 (2)는 데이터 화살표상으로는 독립이지만 똑같은 외부 문서 서버 할당량과 기준 스냅샷을 쓰므로 입장 검문소가 같은 할당량 그룹으로 묶어 조율한다. (3)번 점검 작업은 앞선 둘의 결과 중 검증을 통과한 산출물만 입력으로 건네받는다.

이어 (4)번 초안 작성에서 원본 출처 좌표가 빠진 주장이 섞여 있으면 검증기가 퇴짜를 놓고, 마지막 사내 게시판 발행(`publish`)은 사람 승인과 현재 정책 버전을 다시 확인한 뒤에야 나간다. 작업 그래프는 전체 흐름의 뼈대를 보여 주되 출처 신선도와 발행 권한은 별도의 문지기가 끝까지 책임진다.

### merge law가 없는 DAG는 순서가 숨어 있는 목록이다

병렬로 달린 여러 작업자의 결과를 하나로 합치는 병합 함수 $m$을 짤 때는 기초 대수에서 친숙한 **연산 법칙**이 그대로 강력한 무기 역할을 한다. 세 결과를 합칠 때 앞의 둘을 먼저 합치나 뒤의 둘을 먼저 합치나 결과가 같은 결합법칙 $m(m(a,b),c)=m(a,m(b,c))$이 성립하는지, 그리고 누가 먼저 도착하든 결과가 바뀌지 않는 교환법칙 $m(a,b)=m(b,a)$이 성립하는지 따져 보아야 한다. 만약 스케줄러는 작업 완료 순서를 전혀 보장하지 않는데 병합기를 ‘나중에 도착한 값이 무조건 덮어쓰기(`last write wins`)’로 짜 놓으면, 그날그날의 미세한 네트워크 지연에 따라 최종 보고서 결론이 뒤바뀌는 유령 버그가 생긴다. 메시지 큐가 같은 결과를 두 번 배달할 수 있는 환경이라면 똑같은 값을 두 번 합쳐도 변하지 않는 멱등성 $m(a,a)=a$까지 갖추어야 완벽하다.

```python
# 의사코드다. reducer의 법칙과 consumed_proofs 갱신은 별도 구현·검증 대상이다.
def join(parent, child):
    assert child.plan_revision == parent.plan_revision
    assert child.input_digest == parent.expected_digest[child.node_id]
    assert child.proof_id not in parent.consumed_proofs
    return reducer(parent, child)  # reducer의 algebraic law는 별도 test
```

```mermaid
flowchart LR
  P[plan rev 8] --> W1[worker A]
  P --> W2[worker B]
  W1 --> J{join predicate}
  W2 --> J
  J -->|proof identity·revision OK| V[verifier]
  J -->|stale/duplicate| Q[quarantine]
  V -->|admissible| N[next node]
```

하위 작업자가 받아 온 MCP 도구 응답이나 A2A 작업 완료 신호는 다음 꼭짓점을 열기 위한 입력 재료를 얻었다는 뜻일 뿐 후속 외부 효과의 영수증이 아니다. 계획기가 중간에 취소시킨 작업자 역시 멈추기 직전까지 큐 조각이나 외부 쓰기를 남겼을 수 있으므로, 고장 테스트에서는 패자 취소 신호 뒤에 CPU와 도구 시도가 얼마나 더 미끄러져 나갔는지 잔여량을 따로 계측한다.

#### DAG fault checklist

- 똑같은 근거 ID(`proof ID`)를 두 작업자가 중복으로 들고 왔을 때 정확히 한 번만 합산되는가?
- 작업자 A와 B의 도착 순서를 거꾸로 뒤집어도 최종 병합 결과가 한 글자도 흔들리지 않는가?
- 계획 버전이 `rev 8`에서 `rev 9`로 바뀐 뒤 늦게 도착한 `rev 8` 결과가 다음 작업 꼭짓점을 잘못 열지 못하는가?
- 취소 확인 신호 뒤에 실제로 더 소모된 잔여 연산과 요금이 빠짐없이 측정되는가?
- 외부 변화를 일으키는 마지막 효과 꼭짓점이 실행 직전에 최신 정책과 수신자 울타리를 다시 확인하는가?

### 장을 닫기 전 체크리스트

- [ ] 작업 그래프의 모든 화살표가 막연한 순서가 아니라 구체적인 출력 데이터 의존성을 가리키는가?
- [ ] 두 작업 사이에 화살표가 없다는 사실을 공유 자원 충돌이 없다는 증명으로 착각하지 않았는가?
- [ ] `준비됨(ready)`, `입장 허용(admitted)`, `관측됨(observed)`, `채택 가능(admissible)`, `확정됨(committed)` 다섯 상태가 분리되어 있는가?
- [ ] 작업자 결과 봉투에 입력 버전·스키마·원문 출처·시도 식별자가 모두 담겨 있는가?
- [ ] 앞단 작업자들의 토큰 소모가 뒷단 검증기를 돌릴 예비 예산(`verify reserve`)까지 갉아먹지 못하게 막았는가?
- [ ] 작업자 재시도가 똑같은 외부 효과를 두 번 중복 반영하지 않는가?
- [ ] 추적 표본 추출로 빠진 스팬 빈칸을 작업 미실행으로 오독하지 않는가?
- [ ] 그래프의 마지막 꼭짓점 종료가 아니라 별도의 완료 증명(`completion proof`)으로 상위 목표를 닫는가? ([44장](./44-subagents-goals.md))

### 원전

- [LLMCompiler](https://arxiv.org/abs/2312.04511v3)
- [Graph of Thoughts](https://arxiv.org/abs/2308.09687v4)
- [OpenTelemetry trace SDK](https://github.com/open-telemetry/opentelemetry-specification/blob/29ae8c7710d2ea52e21a5ff81fb1cd657bcd3306/specification/trace/sdk.md#L288-L346)
- [pi-agent tool execution ordering](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L409-L553)
- [MCP tool result와 tool error](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/3ff697dcbea0804f3f397b864cfbbaaa10cba71a/docs/specification/2025-06-18/server/tools.mdx#L384-L430)
