# 20장. Mailbox, reducer, CRDT, consensus는 서로 다른 약속이다

> **이 장의 킥** — 편지가 개인 사서함에 들어온 것(**액터 우편함**), 내 수첩에 순서대로 합산한 것(**리듀서**), 여러 지점의 포스트잇 판이 순서와 무관하게 같은 집합으로 맞춰지는 것(**CRDT**), 분산 서버 과반수가 장부의 똑같은 줄 번호에 도장을 찍은 것(**합의 프로토콜**)은 전혀 다른 네 가지 약속이다. 에이전트 몇 마리가 다수결 투표를 했다고 Raft 합의가 되지 않고, 집합이 수렴했다고 바깥 티켓 API가 딱 한 번 호출되는 것도 아니다.
>
> - **왜 읽는가:** 멀티 에이전트 아키텍처 문서에서 `Actor`, `CRDT`, `Raft Consensus` 같은 묵직한 분산 시스템 용어를 홍보 문구처럼 섞어 쓰다가 메시지 중복 배달이나 리더 교체 순간에 두 번 실행되는 사고를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 메시지 큐·액터 모델 기반 에이전트 런타임을 짜거나 다중 노드 상태 동기화(`CRDT` vs `Consensus`) 중 우리 실패 모델에 맞는 도구를 골라야 할 때 · **건너뛰어도 될 때** — 분산 에이전트 조율보다 당장 벡터 임베딩과 지식 그래프·하이브리드 검색 파이프라인의 안전 설계가 급하다면 5부 시작인 [21장](./21-embedding-vector-search.md)으로 바로 넘어가도 좋다.

## 20.0 티켓 닫기 요청이 두 번 도착한 한 실행

고객 지원 실행 `run-ticket-20`에 “42번 상담 티켓을 종료(`close`)해 달라”는 메시지가 들어왔다고 해 보자. 네트워크가 잠깐 흔들리는 바람에 똑같은 메시지가 우편함에 두 번 배달되었고, 설상가상으로 첫 번째 처리기는 외부 티켓 서버를 호출한 직후 크래시로 죽어 버렸다. 이 한 장면을 수습하려면 네 가지 전혀 다른 질문을 분리해야 한다. 액터(`actor`) 계층에는 우편함 주인과 재시작 격리 규칙이 필요하고, 리듀서(`reducer`)에는 입력 순서가 결과를 바꾸는지 따지는 연산 규칙이 필요하며, 만약 상태 복제본이 여러 서버에 흩어져 있다면 `CRDT`와 `합의(consensus)` 중 어느 실패 모델을 택할지 골라야 한다. 그리고 맨 마지막으로 실제 티켓 종료가 끝났는지는 오직 외부 티켓 서버의 **수신자 영수증(`receiver receipt`)**만이 답해 줄 수 있다.

한결같은 `AgentRun` 좌표로 이 사건을 꿰어 보자. `run_id → 우편함/작업 → 상태 세대 → 명령 권한 → 처리기 시도/효과 열쇠 → 배달·내부 반영·수신자 영수증 → 재시작/사후 대조` 순서다. 액터가 깔끔하게 재시작되었다는 로그도, 과반수 쿼럼(`quorum`)이 합의했다는 로그도, 화면의 완료 안내문도 상대방 티켓 서버의 완료 영수증을 대신할 수 없다.

```mermaid
flowchart LR
 R[run-ticket-20] --> M[mailbox / message m42]
 M --> H[handler attempt 1]
 H --> S[durable state generation]
 H --> E[receiver effect key]
 E --> X[crash / unknown]
 X --> R2[restart + reconcile]
 R2 --> Q{receipt?}
 Q -->|yes| D[mark applied once]
 Q -->|no| N[new safe attempt]
```

“여러 에이전트의 작업 결과를 하나로 모은다”는 두루뭉술한 한 문장 속에는 사실 네 가지 완전히 다른 기술이 덮여 있다. **액터(`actor`)**는 자기 전용 우편함(`mailbox`)에서 편지를 한 통씩 꺼내 읽으며 다음 상태 변경·편지 발송·하위 액터 생성을 결정하는 계산 모델이다. **리듀서(`reducer`)**는 한 곳에서 줄지어 들어오는 값들에 연산자를 차례로 적용해 누적하는 함수다. **충돌 없는 복제 데이터 타입(`CRDT`)**은 여러 복제 서버가 똑같은 갱신 묶음을 건네받았을 때 도착 순서가 뒤바뀌거나 중복되어도 결국 똑같은 상태로 만나도록 수학적 병합 법칙을 강제하는 자료구조다. **합의(`consensus`)**는 서버 일부가 죽거나 끊기는 장애 속에서도 복제된 장부의 똑같은 칸(`index`)에 똑같은 명령을 영구 확정하는 분산 프로토콜이다. 이 네 단어를 아무렇지 않게 섞어 쓰면 시스템이 실제로는 전혀 지켜 주지 않는 안전 보장을 독자와 운영자가 머릿속으로 상상하게 된다.

## 20.1 actor는 thread pool이 아니다

칼 휴잇(`Carl Hewitt`)의 고전 [Actor Model](https://arxiv.org/pdf/1008.1459) 원전은 액터 하나가 편지 한 통을 받았을 때 할 수 있는 일을 세 가지로 명쾌하게 정리한다. 다른 액터에게 새 편지 보내기, 새로운 액터 만들기, 그리고 다음 편지를 받을 때 자신이 어떻게 행동할지 상태 바꾸기다. 액터마다 고유 신원과 전용 우편함이 철저히 격리되어 있는 이유가 바로 여기에 있다. 단순히 스레드 여러 개가 공용 작업 대기열(`shared thread-pool queue`) 하나를 같이 퍼가는 구조를 짜 놓고 액터 모델이라고 부른다고 해서 감독(`supervision`), 우편함 격리, 고장 봉쇄가 저절로 생겨나지는 않는다.

```mermaid
flowchart LR
 S[Sender] --> M[Actor A mailbox]
 M --> A[Actor A: one message transition]
 A --> M2[Actor B mailbox]
 A --> ST[Actor A owned state]
 F[Supervisor] -->|restart / stop| A
```

우편함의 순서 보장 역시 막연히 “세상의 모든 편지가 시간순으로 처리된다”는 뜻이 아니다. 같은 발신자가 보낸 편지끼리만 순서가 지켜지는지, 긴급 우선순위 편지가 새치기를 할 수 있는지, 네트워크 재전송이 중복 편지를 넣는지, 받는 액터가 편지 번호로 중복을 걸러 내는지를 프로토콜에 또박또박 적어야 한다. **`편지 배달됨(delivered)`과 `내부 상태 반영됨(applied)`, `외부 효과 확정됨(effect committed)`은 세 번의 서로 다른 사건이다.**

## 20.2 reducer는 CRDT가 아니다

18장에서도 살펴본 LangGraph의 `BinaryOperatorAggregate` 채널은 지정한 연산자로 값을 차곡차곡 합산한다. [고정 구현](https://github.com/langchain-ai/langgraph/blob/11ee185999b86bfea2d8c0e69cef9a5e37acf686/libs/langgraph/langgraph/channels/binop.py#L65-L155) 코드는 단일 프로세스 안의 로컬 누적을 이해하는 훌륭한 기준점이다. 하지만 흔히 쓰는 문자열 이어 붙이기나 리스트 추가(`append`)는 도착 순서와 중복에 극도로 민감하다. 복제 서버 `A`에는 `[x, y]` 순서로 들어오고 복제 서버 `B`에는 `[y, x]` 순서로 들어왔을 때 두 서버의 상태는 영영 달라진다.

반면에 샤피로(`Shapiro`) 등이 정립한 상태 기반 CRDT 원전은 병합 함수가 **교환법칙(`commutative`)·결합법칙(`associative`)·멱등법칙(`idempotent`)** 세 가지를 모두 만족하고, 누락된 조각을 주기적으로 주고받아 결국 모든 복제본이 같은 갱신 집합을 갖게 된다는 조건을 요구한다. [A comprehensive study of CRDTs](https://hal.inria.fr/inria-00555588/document) 논문이 바로 그 수학적 자격 조건을 증명한다. 하지만 여기서도 에이전트 특유의 함정을 잊으면 안 된다. 에이전트들이 낸 자연어 주장들을 수학적 합집합(`set union`)으로 합쳐 모든 서버의 집합을 똑같이 수렴시켰더라도, 그 집합 안에 “배포를 승인함”과 “배포를 금지함”이 나란히 들어 있다면 업무 의미상으로는 여전히 충돌 상태다. **데이터 복제본이 하나로 수렴했다는 사실이 곧 정책적으로 올바른 정답이 나왔다는 증명은 아니다.**

|기제|최소 보장|없으면 안 되는 추가 조건|
|---|---|---|
|mailbox|owner가 message를 처리하는 경계|delivery/dedup/supervision|
|reducer|정해진 local apply|operator ordering semantics|
|CRDT|replica state convergence|merge laws + anti-entropy|
|consensus|같은 log command/order|quorum, durable replication, leader rules|

## 20.3 vote와 consensus의 실패 장면

에이전트 세 마리가 ‘운영 배포 실행’ 안건을 놓고 다수결 투표를 벌여 `2 대 1`로 가결되었다고 해 보자. 이 사건의 정확한 뜻은 “후보 선택기가 다수표를 얻은 문자열 하나를 골랐다”는 것뿐이다. 팔로워 저장소 서버 두 대 이상이 디스크 로그에 그 명령을 영구 기록했는지, 리더 서버가 갑자기 죽고 새 리더가 뽑힌 뒤에도 똑같은 명령이 유실 없이 이어지는지, 모든 상태 기계가 똑같은 일련번호 순서로 명령을 적용하는지는 저 `2 대 1` 투표에 한 방울도 들어 있지 않다. 분산 합의의 표준 원전인 Raft 논문의 [§5.3–5.4](https://raft.github.io/raft.pdf)를 읽어 보면 과반수 로그 복제, 커밋 인덱스 전진, 팔로워 전파, 순서가 고정된 상태 기계 반영이 얼마나 엄격한 불변식으로 맞물려 있는지 확인할 수 있다. 언어 모델 세 개의 다수결 숫자가 쿼럼 과반수(`2/3`)와 겉모양만 닮았다고 해서 분산 합의(`consensus commit`)라고 불러서는 안 된다.

거꾸로 진짜 Raft 클러스터가 어떤 명령을 완벽하게 과반수 합의로 확정 저장했다고 해서, 그 명령을 제안한 언어 모델의 판단이 역사적·업무적 진실이라는 보장이 생기지도 않는다. 분산 합의는 **“여러 서버가 틀려도 똑같은 순서로 같이 기록한다”**는 약속일 뿐 내용의 참·거짓을 가리는 검증기(`verifier`)가 아니다. 사실 검증과 복제 로그 순서를 모두 잡고 싶다면 검증기 통과 영수증과 합의 로그 번호를 한 원장에 나란히 연결하되 한쪽으로 다른 쪽을 대신하려 들지 말아야 한다.

## 20.4 failure isolation과 supervision

액터 `A`의 우편함에 스키마가 깨진 불량 편지(`poison message`, 독극물 메시지) 한 통이 들어왔을 때 어떻게 처리할지 미리 정해 두어야 한다. 우편함 전체를 멈춰 세울 것인가, 그 불량 편지만 별도의 사후 조사함(`dead-letter queue`)으로 빼낼 것인가, 아니면 액터를 깨끗한 이전 스냅샷에서 재시작할 것인가? 이때 액터 재시작이 안전하려면 처리 시도 번호와 외부 효과 중복 방지 열쇠가 반드시 분리되어 있어야 한다. 그렇지 않으면 크래시 직전에 외부 API로 이미 요청을 쏘고 죽은 액터가 재시작되자마자 똑같은 외부 요청을 한 번 더 쏘아 올리게 된다. 즉 액터 감독(`supervision`)은 단순한 `try-catch` 예외 처리기가 아니라 **내부 상태와 외부 효과를 함께 맞추는 대조 정책**이어야 한다.

```python
# 의사코드다. already_applied와 persist_transition의 transaction 경계는 생략했다.
def handle(message, state):
    if already_applied(message.id):
        return state
    transition = reduce(state, message)
    persist_transition(message.id, transition)
    # external effect must use separate receiver deduplication
    return transition
```

위 코드는 단일 노드 안에서의 중복 메시지 반영 차단 경계를 보여 준다. 바깥세상으로 나갔다가 생사를 모르게 된 원격 효과는 불량 편지함(`dead-letter`)에 버릴 대상이 아니라 사후 대조 대기열(`reconciliation queue`)로 넘겨 끝까지 추적해야 할 대상이다.

## 20.5 실습과 metric

세 단계 비교 실습을 직접 돌려 보면 네 개념의 경계가 손에 잡힌다. 첫째, 로컬 리듀서에 리스트 추가(`append`)와 집합 합집합(`set-union`)을 각각 넣어 중복 배달과 순서 뒤바뀜 앞에서 결과가 어떻게 갈라지는지 본다. 둘째, 두 복제본에 똑같은 갱신 조각들을 서로 거꾸로 된 순서로 흘려보내 CRDT 병합 법칙을 만족할 때만 한 상태로 만나는지 확인한다. 셋째, `2/3` 찬성 투표를 만든 직후 팔로워 디스크 기록 확인 없이 리더를 강제 종료시켜 단순 투표 결과가 합의 확정 영수증으로 둔갑하지 않는지 확인한다.

운영 지표로는 우편함 대기 깊이와 최고령 체류 시간, 배달 재시도 수, 중복 폐기 수, 불량 편지 격리 수, 액터 재시작 횟수, 상태 세대 번호, CRDT 병합 충돌, 쿼럼 응답 지연, 커밋 인덱스 격차, 외부 효과 대조 대기 수를 함께 본다. 우편함이 비어 있어 대기 길이가 `0`이라는 사실은 편지를 빨리 꺼내 갔다는 뜻일 뿐 상대방 서버에 올바르게 반영되었다는 뜻이 아니다.

## 20.6 같은 incident를 네 방식으로 읽기

맨 처음 보았던 “고객 티켓을 닫아 달라”는 편지가 두 번 도착한 사건을 다섯 개의 안경으로 차례로 읽어 보자.

- **액터 우편함 관점**: 우편함 주인이 이미 처리한 메시지 번호임을 알아보고 내부 상태 전이를 딱 한 번만 일으켜야 한다.
- **리듀서 관점**: 똑같은 입력이 두 번 들어왔을 때 누적 연산자 결과가 두 배로 불어나지 않는지 따진다.
- **CRDT 관점**: 두 지역 복제본이 중복 갱신을 서로 다른 순서로 받고 합쳐도 똑같은 ‘닫힘’ 상태로 수렴하는지 본다.
- **합의 프로토콜 관점**: 티켓 종료 명령이 복제 로그의 정확히 몇 번 칸(`log index`)에 과반수 확정되었는지 본다.
- **외부 효과 관점**: 실제 외부 티켓 SaaS 서버가 중복 방지 열쇠를 확인해 티켓 종료 API를 딱 한 번만 반영하고 영수증을 주었는지 확인한다.

사건은 하나인데 던져야 할 질문은 다섯 개다. 이 분해 능력이 새벽 장애 대응의 성패를 가른다. “액터가 정상 재시작했습니다”, “Raft 로그가 커밋되었습니다”, “CRDT 상태가 수렴했습니다”라는 세 줄의 초록색 로그가 다 찍혀 있어도, 무권한 종료 명령을 정당화해 주지 못하고 외부 티켓 API의 완료 영수증을 대신해 주지도 못한다.

### ordering의 범위를 문장으로 써라

설계서에 덜렁 `선입선출(FIFO) 보장` 다섯 글자만 적어 두면 사고가 난다. 발신자별 순서 보장인지, 우편함 전체 순서인지, 긴급 제어 메시지가 추월할 수 있는지, 재시작 직후 미확인 메시지가 앞에 다시 끼어드는지까지 문장으로 풀어야 한다. 또한 우편함에서 `10`번 편지를 꺼내 내 메모리는 고쳤는데 뒤이은 원격 API 호출이 실패했을 때 내 로컬 상태와 원격 수신자 상태가 갈라지는 틈을 어떻게 수습할지(보상 작업 또는 `unknown` 보류)를 외부 효과 프로토콜로 명시해야 한다.

### 작은 law test가 큰 오해를 막는다

병합 함수를 짰다면 `merge(a,b) == merge(b,a)`, `merge(merge(a,b),c) == merge(a,merge(b,c))`, `merge(a,a) == a` 세 줄짜리 속성 테스트를 반드시 코드에 박아 두자. 셋 중 하나라도 깨지면 절대 설계서에 CRDT라고 적지 않는다. 리듀서에는 동일 순서 재실행 테스트와 순서 뒤섞기 테스트를 따로 두고, 우편함에는 중복·지연·독극물 메시지 테스트를, 합의 계층에는 리더 교체와 미확정 엔트리 폐기 테스트를 각각 분리해 둔다. 이 서로 다른 검증들을 “분산 테스트 통과”라는 두루뭉술한 한 줄로 뭉뚱그리지 말자.

## 20.7 failure model에서 기제를 고른다

단일 서버 프로세스 안에서 소유권만 깔끔히 나누면 되는 문제라면 액터 우편함과 로컬 영속 상태 전이만으로도 충분히 단단하고 빠르다. 네트워크가 두 동강 난 동안에도 각 지역 서버가 멈추지 않고 쓰기를 받아야(`availability under partition`) 한다면 자료형 특성에 맞춰 CRDT를 고르고, 반대로 은행 잔고 차감이나 권한 부여처럼 전 세계에서 단 하나의 엄격한 실행 순서(`total order`)가 생명인 명령이라면 지연을 감수하고 합의 프로토콜을 고른다. 무엇을 고르든 자연어 메모들이 하나로 합쳐졌다는 사실과 그것을 ‘검증된 사실로 채택’하는 결정은 별개다.

### supervision은 재시작 횟수가 아니다

감독 정책(`supervisor policy`)의 알맹이는 ‘죽으면 무조건 다시 띄우기’가 아니다. 재시도 예산, 지수 대기 시간, 독극물 메시지 격리 임계치, 복원할 스냅샷 기준, 보상 책임자, 사람 경보 조건이 다 들어 있어야 한다. 스키마가 깨진 불량 입력이나 권한 없는 요청 때문에 에러가 난 액터를 무한정 되살려 돌리는 일은 복구가 아니라 똑같은 잘못을 고속 반복하는 공격이나 다름없다. 격리된 사후 조사함(`dead-letter queue`) 역시 버리는 쓰레기통이 아니라 데이터 손상·스키마 변경·정책 거부·수신자 장애를 원인별로 분류해 둔 정식 조사 대기열이어야 한다.

### consensus를 도입하기 전의 비용

쿼럼 기반 합의 프로토콜은 왕복 지연 시간, 네트워크 단절 시 가용성 저하, 디스크 비용, 높은 운영 난이도라는 비싼 값을 치르고 사는 중장비다. 에이전트 아키텍처 도면에 멋삼아 Raft 상자를 그려 넣기 전에, 정말 전역 절대 순서가 필요한 명령인지, 단일 소유자 큐나 맨 끝 수신자 DB의 직렬화·펜싱만으로 이미 충분히 풀리는 문제는 아닌지부터 차분히 따져 보자. 특히 에이전트 셋이 내놓은 자연어 답변 중 하나를 고르는 일에 분산 합의 알고리즘을 들이대는 것은 번지수를 완전히 잘못 찾은 설계다. 거기 필요한 도구는 Raft가 아니라 17장의 근거 검증기다.

### 실전 review table

|문장|추가로 확인할 evidence|
|---|---|
|"message를 보냈다"|mailbox delivery/attempt ID|
|"state가 바뀌었다"|durable apply receipt/generation|
|"replica가 수렴했다"|merge laws와 anti-entropy trace|
|"합의됐다"|quorum log index/follower acknowledgement|
|"변경이 끝났다"|external receiver receipt|

### agent system에서의 practical boundary

대다수의 실무 에이전트 오케스트레이션은 **단일 소유자 액터 우편함 + 엄격한 타입 결과 봉투 + 지속 외부 효과 원장** 세 가지 조합에서 출발하는 것이 가장 가볍고 튼튼하다. 복제본 수렴(CRDT)이나 분산 합의는 실제로 여러 서버 노드가 동시에 쓰기 소유권을 나눠 가져야 하는 명확한 요구사항과 실패 모델이 생겼을 때 비로소 도입해도 늦지 않는다. ‘멀티 에이전트’라는 이름만 보고 처음부터 무거운 분산 합의 엔진을 짊어질 이유는 없다.

### 관측과 privacy

우편함을 오가는 메시지 본문 전체를 추적 시스템에 통째로 복사해 남기면 디버깅은 편해 보여도 고객 원문과 비밀 인자가 관측 저장소 전체로 퍼져 액터 격리 벽을 무너뜨린다. 추적과 지표에는 메시지 ID 해시, 종류, 크기 구간, 종료 사유 코드만 남기고 원문은 접근 통제된 감사 금고에서만 열람하게 해야 한다.

### deployment와 version skew

무중단 롤링 배포(`rolling update`) 도중에는 구버전 액터 처리기와 신버전 처리기가 같은 우편함 계통의 메시지를 함께 다루는 과도기가 반드시 생긴다. 메시지 스키마, 상태 스키마, 중복 방지 열쇠 규칙이 버전을 넘어 호환되지 않으면 구버전에서 실패한 재시도가 신버전 처리기에서 전혀 다른 행동 해시를 만들어 중복 실행을 일으킬 수 있으므로 세대 번호와 스키마 버전을 원장에 함께 적어야 한다.

### 인과관계의 최소 보존

메시지의 부모 ID나 추적 스팬 부모는 사건의 전후 흐름을 엮어 보는 유용한 실마리지만 그 자체가 인과관계의 확정 증명은 아니다. 발신 에이전트가 텍스트 속에 “A 때문에 B가 터졌다”고 적은 주장과 수신 액터가 실제로 어떤 명령을 순서대로 반영했는지는 철저히 구분해 기록해야 한다.

### delivery, merge, agreement, truth를 네 층으로 분리한다

한 줄의 수식으로 네 층의 경계를 못 박아 두자. 우편함 배달이 곧 정확히 한 번의 외부 효과를 뜻하지 않고, 복제 상태 수렴이 곧 사실적 진실을 뜻하지 않으며, 쿼럼 합의가 곧 실행 권한 허가를 뜻하지 않는다.

\[
\text{delivery}\not\Rightarrow\text{exactly-once effect},\quad
\text{convergence}\not\Rightarrow\text{factual truth},\quad
\text{consensus}\not\Rightarrow\text{authorization}.
\]

우편함 처리기가 재실행될 수 있는 모든 환경에서는 **메시지 고유 번호(`message ID`)와 외부 효과 열쇠(`effect key`)를 별도로 관리**해야 한다. 똑같은 메시지가 재전송되어 같은 효과를 재시도할 수도 있지만, 서로 다른 두 메시지가 우연히 똑같은 티켓 종료 효과를 중복 요청할 수도 있기 때문이다.

## 20.8 실행: 서로 다른 test가 서로 다른 문장을 막는다

먼저 동반 계약 픽스처 `research/agents/fixtures/test_coordination_primitives_contract.py`를 돌려 네 개념이 서로 치환될 수 없음을 눈으로 확인해 보자.

```bash
uv run --with pytest --with rdflib \
  pytest -q research/agents/fixtures/test_coordination_primitives_contract.py
```

합격 기준은 네 가지다. 집합 합집합은 교환·결합·멱등 법칙을 모두 통과하지만 리스트 추가(`append`) 리듀서는 순서가 바뀌자마자 깨진다; 기본 우편함은 `("m2", "m1", "m2")` 같은 순서 뒤집힘과 중복 배달을 있는 그대로 노출한다; 단순 다수결 투표에는 커밋 인덱스와 영수증이 없으며 오직 복제 로그 모델만 과반수 확인과 `commit/1` 영수증을 남긴다.

이어서 두 번째 픽스처로 1장부터 이어 온 표준 `AgentRun`의 추락·재시작 복구 경계를 검증한다.

```bash
uv run --with pytest --with rdflib \
  pytest -q research/agents/fixtures/test_canonical_agentrun_vertical_wave29.py
```

18개 사건의 일련번호, 세 갈래가 공유한 단 하나의 근거 신원, 취소 뒤 남은 잔여 작업 조각, 그리고 수신자 프로세스가 재시작된 뒤에도 변함없이 유지되는 `apply_count_after_restart == 1`과 동일한 `receipt_id`를 확인한다. [LangGraph reducer의 고정 코드](https://github.com/langchain-ai/langgraph/blob/11ee185999b86bfea2d8c0e69cef9a5e37acf686/libs/langgraph/langgraph/channels/binop.py#L65-L155), [Raft 논문](https://raft.github.io/raft.pdf), [Actor Model 원전](https://arxiv.org/pdf/1008.1459) 세 원전을 나란히 펼쳐 읽되 각각이 책임지는 로컬 누적·복제 로그·액터 계산 모델의 울타리를 넘겨 부풀리지 않는 기준점이 된다.

### 복구: 어느 층이 미확정인지 먼저 기록한다

서버가 죽었다 살아난 직후 던져야 할 첫 질문은 “일단 다시 실행할까?”가 아니다. 편지 배달이 미확정인지, 액터 로컬 상태 반영이 미확정인지, 복제 로그 합의가 미확정인지, 아니면 맨 끝 원격 수신자 효과가 미확정인지부터 층위를 가려야 한다. 원격 변경이 걸려 있다면 언제나 효과 열쇠로 수신자 영수증부터 먼저 조회하고, 이미 영수증이 있다면 새 처리기는 재실행 대신 기존 영수증을 장부에 연결만 하고 닫는다.

## 20.9 실행 ledger: restart, merge, term을 한 incident에 겹치지 않게 둔다

마지막 수직 실습 픽스처는 재시작·CRDT 순열·합의 임기(`term`) 교체가 한 사건 안에서 겹칠 때 한 층의 성공을 다른 층의 성공으로 착각하는 버그를 잡아낸다.

```bash
uv run --with pytest --with rdflib \
  pytest -q research/agents/fixtures/test_actor_crdt_consensus_vertical_wave43.py
```

|사건|관찰 값|이 값이 말하지 않는 것|
|---|---|---|
|duplicate + crash|`receiver apply_count_after_restart == 1`|actor library가 exactly-once를 제공한다는 주장|
|poison message|`dead-letter:schema-invalid`, restart 1회|dead letter가 이미 발행한 effect를 되돌린다는 주장|
|CRDT permutation|set union은 6개 순열에서 하나의 final state|외부 append effect도 같은 순서라는 주장|
|term change|index 11은 quorum 2로 commit, token 7 write는 token 8 receiver가 거절|Raft commit이 외부 API 완료 receipt라는 주장|

픽스처 속 재시작 경로는 일부러 **외부 전송 직후 로컬 기록 직전 크래시**를 일으킨다. 따라서 로컬 처리기의 완료 플래그는 믿을 수 없으며, 2세대 액터는 깨어나자마자 아래 순서로 수신자 영수증을 먼저 조회해 중복 실행 없이 상태를 복원한다.

```python
# 동반 fixture의 축약본: 실제 receiver는 in-process ledger다.
receiver_receipts[effect_key] = "receipt-ticket-42-close-001"
event("handler-crash-after-dispatch", durable_disposition="unknown")

# actor generation 2
event("reconciliation-query", receiver_receipt_found=True)
durable_messages[message_id] = "applied-from-receipt"
event("duplicate-dropped", durable_disposition="applied-from-receipt")
```

여기서 절대 뒤집으면 안 되는 핵심 순서는 **`크래시 → unknown 기록 → 수신자 영수증 조회 → 영속 상태 복원 → 뒤따라온 중복 편지 폐기`**다. 만약 영수증 조회도 하기 전에 중복 편지부터 그냥 버려 버리면, 아까 죽기 직전에 실제 티켓이 닫혔는지 안 닫혔는지 확인할 단서 자체가 영영 사라진다.

CRDT 순열 실험도 날카로운 교훈을 준다. `{"alpha", "beta", "gamma"}` 세 원소의 합집합은 여섯 가지 도착 순열(`3! = 6`) 모두에서 한 치의 오차 없이 똑같은 집합으로 수렴한다. 하지만 그 세 글자가 순서대로 실행되어야 하는 외부 명령이었다면 바깥세상에는 여섯 가지 서로 다른 실행 궤적을 남긴다.

```text
alpha -> beta -> gamma
gamma -> beta -> alpha
... (총 6개 순서)
```

즉 **내부 복제 상태가 하나로 수렴(`state convergence`)했다는 사실이 곧 순서에 민감한 배포·결제·티켓 명령까지 안전하게 정리(`effect convergence`)되었다는 뜻은 아니다.** 순서가 곧 의미인 외부 명령에는 순서가 박힌 로그, 수신자 측 중복 방지, 명시적 보상 계약이 따로 있어야 한다.

마지막 임기(`term`) 교체 장부는 `7`번 임기 리더가 노드 `n1, n2` 과반수 확인으로 `11`번 로그를 확정한 직후 끊기고, 새로 선출된 `8`번 임기 리더가 수신자 펜스 토큰을 `8`번으로 올리는 장면이다. 뒤늦게 깨어난 `7`번 임기 일꾼의 쓰기는 수신자 문 앞에서 펜스 번호 미달로 거절되고, `8`번 임기 대조기는 이미 발급되어 있던 `receipt-deploy-11` 영수증을 안전하게 찾아 연결한다. 이 한 장면을 지탱하는 세 개의 열쇠를 나란히 비교해 보자.

```text
replicated command: (term=7, log_index=11, quorum=2)
authority epoch:     receiver_fence_token=8
effect observation:  receipt_id=receipt-deploy-11
```

한 장애 보고서 안에 나란히 등장하더라도 세 열쇠의 임무는 제각각이다. 로그 인덱스는 명령 순서를, 펜스 토큰은 철 지난 옛 리더 차단을, 영수증은 수신자의 실제 반영을 증명한다.

### Akka source를 읽을 때의 실무 질문

실제 상용 액터 프레임워크인 고정 커밋의 [Akka Typed `SupervisorStrategy.scala`](https://github.com/akka/akka/blob/a7ebe0ca46a55d62270b959942e6698727e400aa/akka-actor-typed/src/main/scala/akka/actor/typed/SupervisorStrategy.scala#L16-L40) 코드를 열어 보면 오류 발생 시 현재 상태를 유지한 채 다음 편지로 넘어가는 `resume`, 상태를 초기화하고 다시 띄우는 `restart`, 아예 멈추는 `stop` 세 가지 전략이 명확히 나뉘어 있다.

같은 파일 아래쪽의 [restart stash contract](https://github.com/akka/akka/blob/a7ebe0ca46a55d62270b959942e6698727e400aa/akka-actor-typed/src/main/scala/akka/actor/typed/SupervisorStrategy.scala#L274-L288) 주석을 읽어 보면, 액터가 재시작을 준비하는 짧은 동안 새로 도착한 편지들을 임시 보관함(`stash`)에 쌓아 두었다가 재시작된 액터에 건네줄 수 있으며 보관함 용량을 넘치면 편지가 버려질(`drop`) 수 있음이 솔직하게 적혀 있다.

그래서 액터 기반 에이전트를 운영 리뷰할 때는 “죽으면 자동 재시작되나요?”라는 얕은 질문 대신 아래 네 가지를 물어야 한다.

- 재시작 도중 밀려드는 편지의 임시 보관 상한선과 넘쳤을 때의 폐기 처분 기록은 무엇인가?
- 재시도해도 영원히 실패할 독극물 메시지(스키마 오류·권한 거부)와 일시적 수신자 장애를 같은 재시도 큐에 섞어 넣지 않았는가?
- 액터가 재시작해 세대가 올라간 뒤에도 직전 세대가 쓰던 외부 효과 열쇠와 영수증 조회 계약이 끊기지 않고 이어지는가?
- 하위 자식 액터를 멈추거나 유지하는 선택이 이미 바깥으로 출발한 외부 효과 시도의 책임 주체를 흐려 놓지 않는가?

### 장을 닫기 전 체크리스트

- [ ] 액터 소유자, 우편함 순서 보장 범위, 감독 및 독극물 격리 정책을 명시했는가?
- [ ] 로컬 리듀서의 대수적 연산 법칙(교환·결합·멱등)과 입력 순서 민감도를 테스트했는가?
- [ ] CRDT의 상태 병합 법칙과 누락 갱신 동기화(`anti-entropy`) 조건을 구분했는가?
- [ ] 에이전트들의 다수결 투표 선택을 분산 합의 확정(`consensus commit`)이라고 잘못 부르지 않았는가?
- [ ] 분산 합의 로그 확정을 내용의 사실 검증(`factual verification`) 완료와 혼동하지 않았는가?
- [ ] 액터 재시작과 메시지 재전송이 수신자 측 외부 효과 중복 제거와 단단히 연결되어 있는가?

### 원전

- [Actor Model](https://arxiv.org/pdf/1008.1459)
- [CRDTs](https://hal.inria.fr/inria-00555588/document)
- [Raft](https://raft.github.io/raft.pdf)
- [LangGraph reducer](https://github.com/langchain-ai/langgraph/blob/11ee185999b86bfea2d8c0e69cef9a5e37acf686/libs/langgraph/langgraph/channels/binop.py#L65-L155)
