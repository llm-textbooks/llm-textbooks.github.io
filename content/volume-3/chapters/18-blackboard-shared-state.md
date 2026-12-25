# 18장. Shared state는 합의가 아니라 쓰기 권한의 문제다

> **이 장의 킥** — 여러 작업자가 한 회의실의 공용 칠판(`blackboard`)에 자유롭게 메모를 붙일 수 있게 해 두면, 가장 늦게 들어온 조수가 방금 확정된 최신 공지 위에 옛날 포스트잇을 덮어붙여 버린다. 공용 상태는 ‘모두가 편하게 읽는 게시판’으로 설계할 것이 아니라 **누가 몇 번 세대(`generation`)를 보고 어떤 자격으로 쓸 수 있는지 따지는 조건부 쓰기(`CAS`)와 오염 격리 검문소**로 설계해야 한다.
>
> - **왜 읽는가:** `last-write-wins`(나중에 쓴 놈이 이김) 방식의 공유 딕셔너리를 썼다가 느린 에이전트가 최신 정책을 옛 값으로 되돌리거나, 이미 삭제 도장(`tombstone`)이 찍힌 사실을 뒤늦은 재시도가 좀비처럼 되살려 내는 사고를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — LangGraph 채널·공용 메모리·블랙보드 아키텍처처럼 여러 작업자가 하나의 상태 판을 함께 읽고 고치는 멀티 에이전트를 구현할 때 · **건너뛰어도 될 때** — 공용 칠판 대신 작업 공고와 입찰·낙찰(`contract-net`)로 일꾼을 동적 배정하는 방식이 궁금하다면 [19장](./19-contract-net-auction.md)으로, 액터 우편함과 분산 CRDT·쿼럼 합의 비교가 궁금하다면 [20장](./20-actor-mailbox-crdt-consensus.md)으로 넘어가도 좋다.

## 18.0 같은 판을 본 두 worker가 다른 결론을 쓸 때

실행 번호 `run-incident-18`이 두 개의 조사 작업자 `A`와 `B`를 동시에 띄웠다고 해 보자. 둘 다 세대 번호 `state_generation=g18`인 똑같은 공용 칠판(`board`)을 읽고 출발했는데, `A`는 검증된 안전한 최신 관찰을 적어 올렸고 느리게 돌아온 `B`는 철 지난 관찰을 적어 올리려 한다. 설상가상으로 `B`가 긁어 온 텍스트 속에는 외부 프롬프트 주입 흔적까지 묻어 있었다. 이때 공용 칠판의 역할은 두 문장 중 더 매끄러운 글을 고르는 백일장 심사위원이 아니다. **누가 쓸 권한이 있는가, 몇 번 세대를 전제로 작성했는가, 그리고 어떤 레코드만 최종 결정 권한자의 눈에 보이게 올려 줄 것인가**를 가르는 엄격한 문지기다.

이 장을 관통하는 추적 좌표는 `run_id → 작업자 갈래 → 칠판 세대(board generation) → 쓰기 권한 → 쓰기 시도 → 채택 레코드 또는 격리함(quarantine) → 종료·복구`로 이어진다. 그리고 칠판의 메모가 실제 외부 작업으로 이어지는 순간, 칠판 쓰기 완료와 상대방 수신자 영수증을 다시 한 번 칼같이 분리한다. 공용 칠판 한구석에 `approved`(승인됨) 여덟 글자를 적어 넣었다고 해서 바깥세상의 서버 변경이 끝난 것은 절대 아니다.

```mermaid
flowchart LR
 R[run-incident-18] --> A[worker-a / g18]
 R --> B[worker-b / g18]
 A --> W[write attempt: expected generation]
 B --> W
 W -->|authority + CAS| V[visible fact / next generation]
 W -->|taint| Q[quarantine]
 W -->|stale| S[rejected-stale-cas]
 V --> D[decision authority]
 D --> E[effect attempt]
 E --> RC[receiver receipt / reconcile]
```

블랙보드(`blackboard`) 아키텍처는 여러 전문 작업자가 하나의 칠판 위에 자기가 찾은 단서와 가설을 붙여 놓으면 다음 작업자가 그 단서를 이어받아 문제를 풀어 나가는 고전적이고도 유용한 구조다. 에이전트들이 일일이 그물망처럼 서로 귓속말 메시지를 주고받지 않아도 되니 구조가 한결 간결해진다. 하지만 그만큼 그림자도 짙다. 굼뜬 작업자가 최신 결론 위를 옛 메모로 덮어쓰고, 권한 없는 출처의 글이 확정 사실처럼 둔갑하며, 이미 취소된 갈래가 흘리고 간 메모가 다음 계획기의 전제로 스며든다. 따라서 공유 상태를 설계할 때는 “모두가 볼 수 있어 편리하다”에 취하기 전에 **“누가 어느 세대 위에 무엇을 적을 자격이 있는가”**부터 못 박아야 한다.

## 18.1 한 key의 값만 저장하면 사라지는 다섯 가지

공용 칠판의 한 칸을 파이썬 딕셔너리처럼 `board["answer"] = 텍스트`로만 짜 놓으면 구식 덮어쓰기와 타 고객사 정보 유출이 일상적인 정상 경로가 되어 버린다. 안전한 칠판 레코드에는 본문 값(`value`) 옆에 반드시 `키 이름`, `소속 테넌트`, `세대 번호`, `작성자 신원`, `읽은 입력 버전`, `정보 등급`, `원본 출처`, `오염 표식(taint)`, `만료 시각`, `가시성 범위`가 한 세트로 붙어 다녀야 한다.

```mermaid
flowchart LR
 W1[Worker A] -->|proposal, base=7| G[Write gate]
 W2[Worker B] -->|proposal, base=7| G
 G -->|CAS success| B[Blackboard generation=8]
 G -->|stale base| R[Reject / re-read]
 B --> V[Visibility + provenance verifier]
 V --> P[Planner-readable state]
 V --> Q[Quarantine]
```

위 그림의 쓰기 문지기가 사용하는 핵심 잠금장치가 바로 **조건부 교체(`CAS`, Compare-And-Swap)**다. 작업자가 “내가 출발할 때 본 칠판이 `7`번 세대였으니 지금도 `7`번일 때만 내 글을 반영하고 `8`번으로 올려 달라(`baseGeneration == currentGeneration`)”고 요청하는 방식이다. 단일 저장소 안에서 앞선 수정을 실수로 덮어쓰는 사고(`lost update`)를 아주 깔끔하게 막아 준다. 다만 여기서도 과신은 금물이다. 로컬 `CAS` 연산 하나가 들어 있다고 해서 여러 서버에 걸친 분산 합의(`consensus`), 복제 서버 간 자동 수렴, 대륙 간 정족수(`quorum`) 보장까지 저절로 생기는 것은 아니다.

## 18.2 실패 장면: 늦은 조사자가 새 정책을 지운다

구체적인 충돌 장면을 따라가 보자. 작업자 `A`와 `B`가 나란히 칠판의 `7`번 세대를 읽고 조사를 떠났다. 발 빠른 `A`가 방금 개정된 최신 보안 정책을 찾아 칠판에 적으면서 세대를 `8`번으로 올려놓았다. 한참 뒤 긴 검색을 마친 `B`가 돌아와 자기가 아까 보았던 `7`번 세대 문맥에 맞춘 요약문을 같은 칸에 써 넣는다. 만약 칠판이 ‘나중에 쓴 값으로 무조건 덮어쓰기(`last-write-wins`)’ 방식이라면 굼뜬 `B`가 `A`의 최신 정책을 흔적도 없이 지워 버린다. 반면 `CAS` 문지기가 서 있다면 `B`는 `기대 세대 불일치(stale write rejection)` 통보를 받고 멈춰 서서, `8`번 칠판을 새로 읽고 다시 판단하거나 자기 초안을 폐기하게 된다. 이 사고는 모델의 추론 실력이 부족해서가 아니라 **시간의 소유권(`time ownership`)**을 놓쳐서 터지는 사고다.

이때 **철 지남(`stale`)**과 **오염됨(`tainted`)**도 엄격히 다른 상태표로 구분해야 한다. `stale`은 내용 자체는 정당했지만 출발 기준 세대가 이미 지나 버린 결과물이라 최신 칠판을 다시 읽고 재검증하면 살려 쓸 여지가 있다. 반면에 `tainted`는 외부 불신 도구의 프롬프트 주입, 다른 테넌트 문서 혼입, 스키마 위반처럼 계획기가 읽는 공간으로 절대 승격시켜서는 안 되는 위험물이다. 위험물을 격리함(`quarantine`)으로 보내는 일은 흔적 없이 지워 버리는 삭제와 다르다. 보안 감사를 위해 격리함에 원형을 보존하되 일반 에이전트들의 열람 권한만 좁게 잠가 두어야 한다.

|상태|의미|허용되는 다음 행동|
|---|---|---|
|proposal|worker의 private observation|verify, discard|
|accepted|현재 generation에서 검증됨|planner read|
|stale|base가 오래됨|re-read, revalidate|
|tainted|신뢰 경계 위반|quarantine, investigate|
|tombstoned|삭제/철회됨|read 금지, purge workflow|

## 18.3 reducer와 CRDT를 혼동하지 말 것

LangGraph의 [`BinaryOperatorAggregate`](https://github.com/langchain-ai/langgraph/blob/11ee185999b86bfea2d8c0e69cef9a5e37acf686/libs/langgraph/langgraph/channels/binop.py#L65-L155) 채널 코드를 읽어 보면 들어오는 값들을 정해진 이항 연산자(`operator`, 예: 리스트 이어 붙이기)에 순서대로 먹여 누적하는 로컬 리듀서(`reducer`) 구현을 확인할 수 있다. 하지만 코드에 누적 리듀서가 있다고 해서 여러 분산 복제본들이 메시지 도착 순서나 중복 배달과 무관하게 언제나 똑같은 상태로 수렴한다는 뜻은 아니다. 상태 기반 충돌 없는 복제 데이터 타입(`CRDT`)이 성립하려면 병합 연산이 교환·결합·멱등 법칙을 모두 만족해야 하고 누락된 갱신을 서로 맞추는 전파(`anti-entropy`) 조건까지 뒷받침되어야 한다. [Shapiro et al.](https://hal.inria.fr/inria-00555588/document)의 고전 논문이 바로 이 엄격한 수학적 경계를 밝혀 준다.

더구나 에이전트들이 작성한 자연어 메모들을 수학적 합집합(`set union`)으로 합쳐 놓으면, 집합 연산으로는 충돌 없이 매끄럽게 합쳐질지 몰라도 내용상으로는 “즉시 배포하라”와 “절대 배포하지 말라”는 정반대 지시가 한 칠판에 나란히 살아남는 의미적 모순이 벌어진다. 데이터 병합 대수 법칙과 업무 정책의 정합성은 별개의 문제이므로, 어떤 사실을 확정 상태로 올릴지는 합집합 연산자가 아니라 검증기와 권한 주체가 판정해야 한다.

## 18.4 terminal oracle: worker 종료가 record 승인인가

작업자 프로세스가 에러 없이 종료(`exit 0`)되었다는 로그가 곧 칠판 기록이 저장소에 안전하게 박제되고 계획기 눈에 보이게 되었다는 증거는 아니다. 쓰기 시도, 저장소 수신 확인(`ack`), 가시성 세대 등재, 계획기의 실제 열람, 그리고 외부 효과 영수증을 다섯 단계로 나누어 적어야 한다. 만약 작업자가 쓰기 요청을 던진 직후 죽어 미확정 쓰기 흔적이 남을 수 있는 구조라면, 후임 작업자가 같은 키에 덮어쓰기를 재시도하기 전에 반드시 쓰기 장부부터 대조해야 한다.

```python
# 의사코드다. board의 권한 검사·격리·CAS 저장 계약은 구현체가 제공해야 한다.
def publish(board, proposal, writer):
    assert writer.tenant == proposal.tenant
    if proposal.tainted:
        return board.quarantine(proposal, reason="untrusted")
    if not board.can_write(writer, proposal.key):
        return Denied("write authority")
    return board.compare_and_swap(
        key=proposal.key,
        expected_generation=proposal.base_generation,
        record=proposal,
    )
```

위 함수가 성공(`Applied`)을 돌려주었더라도 그것은 지금 연결된 칠판 저장소 한 곳이 쓰기를 받아 적었다는 확인일 뿐, 백업본·읽기 복제본·별도 검색 색인에까지 반영이 끝났다는 보증은 아니다.

## 18.5 관측과 장애 주입

운영 계기판에는 `CAS` 충돌 횟수(`blackboard_cas_conflict_total`), 오염 격리 횟수(`blackboard_taint_quarantined_total`), 현재 가시 세대 번호, 타 고객사 접근 차단 횟수, 구식 읽기 횟수, 결과 미확정 쓰기 횟수 여섯 지표를 띄운다. 칠판에 적힌 값 원문이나 프롬프트를 지표 꼬리표에 넣지 않고, 추적 스팬에는 키의 해시 지문과 세대 번호만 남긴다.

직접 돌려 볼 고장 실습에서는 두 작업자가 똑같은 세대를 읽은 뒤 서로 다른 값을 동시에 쓰게 만든다. 먼저 도착한 첫 작업자만 성공하고 0.01초 늦은 두 번째 작업자는 명확히 충돌(`conflict`) 판정을 받아야 한다. 이어 오염 표식이 붙은 제안을 밀어 넣어 계획기의 읽기 경로에 절대 노출되지 않고 격리함으로 직행하는지 확인하고, 마지막으로 저장소 확인 직후 작업자를 강제 종료시켜 재조회 시의 종료 진실이 흔들리지 않는지 점검한다.

## 18.6 blackboard의 읽기 경계와 retention

공용 칠판에 올라온 글이라고 해서 방 안의 모든 에이전트가 다 읽어도 되는 전체 공개 문서는 아니다. 개별 작업자의 거친 조사 메모 속에는 도구 인자, 고객 원문, 인증 주변 정보가 섞여 있기 쉽다. 그래서 검증을 통과한 확정 사실 칸에는 최소한의 원문 좌표와 정책 버전만 깔끔히 노출하고, 날것의 관찰 기록은 더 엄격한 별도 열람 등급 아래에 잠가 둔다. 남의 고객사 칠판 키는 아예 검색 후보 목록에도 뜨지 않게 막는 사전 필터와 실제 읽기 직전의 권한 검사를 두 겹으로 걸어야 한다.

7장 기억 수명 주기에서 보았듯 칠판 데이터 삭제 역시 `DELETE key` 한 줄로 끝나지 않는다. 메인 칠판 테이블, 검색용 임베딩 파생본, 추가 전용 감사 로그, 캐시, 백업본의 수명이 저마다 다르기 때문이다.

|복사본|주 목적|삭제 판정에 필요한 증거|
|---|---|---|
|primary record|현재 coordination|tombstone 또는 purge receipt|
|vector derivative|후보 검색|derivative identity와 index delete 결과|
|audit ledger|사후 조사|retention rule과 restricted visibility|
|backup/replica|복구|backup lifecycle owner의 purge evidence|

### visibility generation은 time travel을 막는다

계획기가 칠판의 `8`번 세대를 한창 읽고 있는 도중에 옆 작업자가 `9`번 세대 값을 새로 써 넣었다고 하자. 이때 계획기가 앞 절반은 `8`번 기준, 뒤 절반은 `9`번 기준으로 반씩 섞어 읽으면 시간 여행을 한 것처럼 앞뒤가 안 맞는 사실 묶음이 만들어진다. 따라서 한 단계의 판단을 시작할 때 읽기 기준 세대를 고정하거나 합류 시점에 모든 입력 조각의 세대 호환성을 따져야 한다.

똑같은 시간 여행 버그가 칠판 바깥의 **캐시(`cache`)**에서도 자주 터진다. `8`번 세대에서 계산해 넣어 둔 캐시 후보를 `9`번 세대의 결정 근거로 아무 의심 없이 꺼내 쓰면 칠판이 아무리 정교해도 캐시가 과거를 현재로 되살려 놓는다. 세대 번호를 캐시 열쇠의 핵심 축으로 묶어 철 지난 후보가 자연스럽게 캐시 미스(`miss`)로 걸러지게 만드는 설계는 [43장](./43-cache-engineering.md)에서 본격적으로 다룬다.

### blackboard를 쓰지 말아야 할 때

단독 쓰기 작업이나 아주 작은 단발성 읽기 질의에까지 거창한 공용 칠판을 차려 놓으면 불필요한 경합과 개인정보 보존 부담만 늘어난다. 소유권 격리가 깔끔한 20장의 액터 우편함(`actor mailbox`)이 훨씬 알맞은 문제도 많다. 반대로 여러 독립 조사자가 오랜 시간에 걸쳐 가설과 원문 좌표를 한자리에 모아 대조해야 할 때는 공용 칠판이 복잡한 그물망 통신을 획기적으로 줄여 준다. 유행하는 패턴 이름이 아니라 “공유 가변 상태가 정말 꼭 필요한가, 그리고 쓰기 충돌·가시성·파기 책임을 감당할 준비가 되었는가”로 구조를 골라야 한다.

### review checklist를 실행으로 바꾸기

칠판 계약 테스트에는 타 테넌트 쓰기 차단, 구식 세대 덮어쓰기 거절, 오염 관찰 격리, 폐기 도장(`tombstone`) 레코드의 캐시 우회 노출 차단 네 가지 부정 시험을 먼저 심는다. 시각 기록 역시 `관측 시각(observedAt)`, `제출 시각(submittedAt)`, `저장 시각(storedAt)`, `공개 시각(visibleAt)` 네 개를 섞지 않고 나누어 적어야 뒤늦은 작업자 판정이 흔들리지 않는다.

### 어떤 record를 shared fact로 만들 것인가

작업자 에이전트가 자연어로 길게 풀어 쓴 요약문은 엄밀히 말해 ‘공유 확정 사실’이 아니라 ‘파생 제안서’에 가깝다. 반면에 원본 파일 해시, 빌드 아티팩트 버전, 테스트 종료 코드처럼 기계적으로 대조할 수 있는 값은 깔끔한 타입 사실(`typed fact`)이 된다. 이 둘을 똑같은 키 공간에 뒤섞어 두면 계획기는 누군가의 주관적 요약 문장을 검증된 상태 조건문처럼 믿어 버린다. 그래서 레코드 종류를 `관찰(Observation)`, `검증된 사실(VerifiedFact)`, `결정(Decision)`, `효과 영수증(EffectReceipt)` 네 칸으로 나누고 칸마다 쓸 수 있는 자격을 분리하자. 일반 작업자는 관찰 칸에만, 검증기는 검증된 사실 칸에만, 결정 주체는 결정 칸에만, 수신자 어댑터는 영수증 칸에만 쓰도록 길을 갈라놓으면 권한 감사가 놀랄 만큼 단순해진다.

또한 `CAS` 충돌이 유난히 잦다면 재시도 횟수만 늘릴 것이 아니라 키를 너무 넓게 잡지 않았는지 돌아보아야 한다. 전역 키 `current_plan` 하나에 일꾼 다섯 명이 동시에 달려들어 고치는 구조 대신, 작업자별 제안 키(`proposal/worker-a`)에 각자 적게 하고 검증기가 한 번에 명시적으로 합류(`join`)시키는 구조가 충돌을 뿌리부터 없애 준다.

### 복구의 순서

칠판 저장소가 장애로 재시작된 직후에는 성급하게 계획기에게 읽기 문부터 열어 주지 않는다. 먼저 스키마 버전, 고객사 이름 공간 격리, 폐기 도장, 세대 번호 연속성을 점검하고 추락 직전에 걸쳐 있던 미확정 쓰기들을 사후 대조 대기열로 모은 뒤에야 읽기 문을 연다. 공개 세대 번호를 과거 숫자로 거꾸로 되돌리는 롤백은 살아 있던 다른 작업자들의 기준 세대와 정면충돌을 일으키므로 반드시 새로운 시대 번호(`epoch`)를 발급해 구분해야 한다.

### board migration

무중단 운영 중에 칠판 스키마를 바꿀 때는 구버전 작성자와 신버전 독자가 한동안 공존하게 된다. 레코드 봉투마다 스키마 버전을 적고 구버전 데이터를 신버전으로 올릴(`upcast`) 때 오염 표식과 권한·출처 필드가 느슨하게 풀리지 않도록 보안 변환으로 엄격히 심사해야 한다.

### capacity와 backpressure

칠판 저장소가 느려질 때 모든 작업자가 일제히 재시도를 쏟아부으면 쓰기 폭풍(`write storm`)이 일어난다. 대기열 깊이와 `CAS` 충돌률을 보며 키별 직렬화나 입장 지연(`backpressure`)을 걸되, 부하를 줄이려고 불가피하게 데이터를 버려야(`drop`) 할 때도 낮은 신뢰도의 임시 관찰을 버린 것인지 외부 효과 영수증을 놓친 것인지 등급별로 기록해야 한다.

### blackboard write에는 generation과 authority를 함께 묶는다

아무 조건 없는 `put(key, value)` 함수만 달랑 있는 공유 저장소에서는 이미 취소 판정을 받은 옛 작업자가 뒤늦게 깨어나 최신 결론을 덮어쓰는 사고를 막을 방법이 없다. 최소한의 안전한 쓰기 계약은 아래 일곱 인자를 한 묶음으로 요구한다.

```text
compare_and_put(
  key, value,
  expected_generation,
  writer_principal,
  lease_id, fencing_token,
  source_digest, proof_id
)
```

여기서 임대권(`lease`)은 작업자가 “아직 내 차례가 살아 있다”고 믿는 유효 시간이고, **펜싱 토큰(`fencing token`)**은 저장소 쪽에서 철 지난 옛 작업자를 문전박대하기 위해 단조 증가시키는 순번표다. 임대권 시계만 작업자 혼자 확인하고 쓰기를 받아 주면, 가비지 컬렉션(`GC`)이나 네트워크 지연으로 잠깐 얼어붙었다 깨어난 옛 프로세스가 만료 직후 옛 값을 밀어 넣는 사고를 막지 못한다.

|merge 방식|필요 법칙|깨뜨릴 fault|
|---|---|---|
|append log|event identity·dedup|같은 delivery 두 번|
|set union|교환·결합·멱등|순서 뒤집기·중복|
|LWW register|완전한 clock/order 정의|clock skew·동률|
|custom reducer|명시한 algebraic law|모든 permutation property test|

## 18.7 실행과 관측: 한 process fixture가 말하는 정확한 범위

이 책의 동반 픽스처인 `research/agents/fixtures/test_blackboard_runtime_wave5.py`는 거창한 분산 합의 엔진이 아니라 단일 프로세스 안에서 쓰기 권한, 낙관적 `CAS`, 오염 격리, 종료 판정관을 강제하는 작고 선명한 반례 실험이다. 이 좁은 증명 범위를 먼저 못 박아 두어야 로컬 테스트 통과를 다중 서버 일관성의 증명으로 부풀리지 않게 된다.

```bash
uv run --with pytest --with rdflib \
  pytest -q research/agents/fixtures/test_blackboard_runtime_wave5.py
```

합격 판정 순서는 정확히 `committed` → `rejected-stale-cas` → `quarantined-taint` → `rejected-authority` 네 걸음이다. 최종적으로 계획기 눈에 보이는 값은 `safe-a` 딱 하나와 세대 `1`이어야 하며, 두 작업자 중 한 명만 종료를 보고한 시점에서는 전체 상태가 `not-terminal`로 남아야 한다.

앞서 인용한 [LangGraph `BinaryOperatorAggregate`의 고정 구현](https://github.com/langchain-ai/langgraph/blob/11ee185999b86bfea2d8c0e69cef9a5e37acf686/libs/langgraph/langgraph/channels/binop.py#L65-L155)은 채널에 값을 누적하는 깔끔한 메커니즘을 보여 주지만, 작성자 권한 심사·오염 격리·세대 `CAS`까지 그 채널 하나가 다 맡아 준다는 뜻은 아니다. 프레임워크 코드를 읽을 때 바로 이 빈칸을 스스로 찾아내어 메우는 감각이 이 장의 핵심 목표다.

### 복구: stale write를 merge하지 말고 다시 평가한다

`rejected-stale-cas` 판정은 작업자가 거짓말을 했다는 벌점이 아니라, 출발할 때 들고 간 칠판 세대가 그사이 낡았으니 현재 결정에 바로 쓸 수 없다는 안내판이다. 복구 일꾼은 최신 칠판 세대를 새로 읽어 출처 신선도와 권한 범위를 다시 확인한 뒤 새 시도 번호로 제안서를 다시 빚는다.

## 18.8 재시작까지 넣은 작은 수직 실습: 삭제된 사실을 늦은 writer가 되살리지 못하게 하기

앞 절의 메모리 실습에서 한 발 더 나아가 데이터베이스 파일을 닫았다가 다시 열어도(프로세스 재시작) 똑같은 안전 경계가 지켜지는지 확인해 보자. 이 실습은 파이썬 기본 내장 SQLite 파일 하나만 써서 **영속 행 하나 위에서 `CAS`·폐기 도장(`tombstone`)·재시작 사후 대조를 분리해 시험하는 원리**를 또렷이 관찰한다.

시나리오는 흥미진진하다. `worker-a`와 `worker-b` 둘 다 세대 `0`(`policy-v0`)을 읽고 출발한다. 먼저 도착한 `A`가 `policy-v1-from-a`를 써 넣어 세대를 `1`로 올린다. 뒤이어 기준 세대 `0`을 들고 온 `B`는 당연히 `rejected-stale-cas`로 거절된다. 직후 데이터 삭제 요청이 들어와 세대 `1` 레코드에 폐기 도장(`tombstone`)을 찍으며 세대를 `2`로 올린다. 마지막으로 한참 동안 멈춰 있던 또 다른 옛 작업자가 기준 세대 `1`을 들고 와 `late-resurrection`(뒤늦은 부활) 값을 쓰려 시도한다. 이때 칠판은 평범한 세대 불일치(`stale`)보다 훨씬 단호한 **`rejected-tombstone`(폐기된 항목 쓰기 거부)** 판정을 내려야 한다. 이미 법적·정책적으로 폐기된 레코드 위에는 최신 세대를 다시 읽어 재시도하는 길조차 영구히 닫혔다는 뜻이다.

```mermaid
sequenceDiagram
    participant A as worker-a
    participant B as worker-b
    participant S as SQLite board
    A->>S: CAS(base=0, policy-v1-from-a)
    S-->>A: committed, generation=1
    B->>S: CAS(base=0, policy-v1-from-b)
    S-->>B: rejected-stale-cas
    Note over S: tombstone(base=1), generation=2
    B->>S: CAS(base=1, late-resurrection)
    S-->>B: rejected-tombstone
    Note over S: close → reopen
    S-->>S: unknown intent → abandoned-tombstone
```

내부 함수를 들여다보면 `_cas_write(conn, key, expected, value)`가 해당 행의 현재 세대와 폐기 여부를 먼저 확인하고 조건부 `UPDATE`가 정확히 1개 행을 바꿨을 때만 확정을 돌려준다. `_tombstone(conn, key, expected)` 함수 역시 똑같이 세대 조건을 걸어 철 지난 옛 삭제 요청이 그사이 새로 쓰인 값을 잘못 날리지 못하게 막는다. 별도의 `attempts` 테이블은 프로세스가 죽기 직전에 `unknown-after-crash`로 남은 로컬 의도를 적어 두었다가, 재시작 직후 대상 키에 이미 폐기 도장이 찍힌 것을 확인하면 무작정 재실행하는 대신 `abandoned-tombstone`(폐기로 인한 영구 포기)으로 안전하게 닫는다.

```bash
uv run --with pytest \
  pytest -q research/agents/fixtures/test_blackboard_sqlite_vertical_wave43.py
```

이 실습의 핵심 판정 기준은 아래 다섯 단계의 처분 코드가 단 하나도 서로 섞이지 않는 것이다.

|순서|전이|oracle|다음 행동|
|---:|---|---|---|
|1|A, base 0 write|`committed`|generation 1을 visible snapshot으로 사용|
|2|B, base 0 write|`rejected-stale-cas`|최신 source와 generation을 다시 읽어 새 proposal 생성|
|3|base 1 tombstone|`tombstoned`|일반 reader에서 제외하고 purge workflow로 전달|
|4|base 1 late write|`rejected-tombstone`|자동 merge·재시도 금지|
|5|restart의 unknown intent|`abandoned-tombstone`|재생성 대신 operator review 또는 별도의 restore 정책|

여기서 **`rejected-stale-cas`와 `rejected-tombstone`을 구별하는 감각**이 실무에서 엄청난 차이를 만든다. 앞의 것은 “네가 참고한 판이 한 세대 옛날 것이니 최신 판을 읽고 다시 와라”라는 재도전 신호지만, 뒤의 것은 “그 주제는 이미 철회·폐기되었으니 아무리 훌륭한 답을 들고 와도 자동 복원할 수 없다”는 영구 정지 신호다. 만약 폐기 도장을 평범한 세대 충돌로 처리해 버리면 고객 탈퇴나 보안 사고 청소 직후에 느림보 작업자의 재시도가 삭제된 데이터를 칠판 한복판에 좀비처럼 되살려 놓는 심각한 복구 버그가 터진다.

재시작 복구 순서 역시 절대 앞뒤를 바꾸지 않는다. (1) 저장소를 열고 스키마와 테넌트 격리를 확인한다 → (2) 폐기 도장과 세대 번호를 점검한다 → (3) 추락 직전의 `unknown-after-crash` 의도들을 대조 대기열로 모은다 → (4) 모든 정리가 끝난 뒤에야 비로소 계획기에게 읽기 문을 연다. 만약 그 미확정 의도가 칠판 바깥의 외부 API 호출까지 건드렸다면 26장과 29장에서 다루듯 반드시 상대방 수신자 영수증을 조회해 대조해야 한다.

다시 한 번 [LangGraph `BinaryOperatorAggregate`의 고정 source](https://github.com/langchain-ai/langgraph/blob/11ee185999b86bfea2d8c0e69cef9a5e37acf686/libs/langgraph/langgraph/channels/binop.py#L65-L155)와 나란히 견주어 보자. 한 슈퍼스텝(`super-step`) 안의 중복 덮어쓰기를 막고 연산자로 값을 모으는 채널의 로컬 규칙은 그 자체로 요긴하지만, 디스크 위에서의 세대 `CAS`·폐기 도장 부활 차단·작성자 권한·재시작 대조는 그 위에 우리 서비스가 직접 세워야 할 영속 소유권 규칙이다. 두 층의 보장을 한 뭉치로 섞지 않을 때 공유 상태가 비로소 안전해진다.

### 장을 닫기 전 체크리스트

- [ ] 칠판의 모든 레코드에 테넌트, 세대 번호, 작성자, 원본 출처, 가시성 범위가 적혀 있는가?
- [ ] 기준 세대가 낡은 쓰기(`stale`), 오염된 쓰기(`tainted`), 폐기된 항목 쓰기(`tombstoned`)가 서로 다른 처분 코드로 갈라지는가?
- [ ] 단일 저장소의 로컬 `CAS` 보장을 다중 서버 CRDT나 분산 합의로 부풀려 설명하지 않았는가?
- [ ] 병합 리듀서가 작업 도착 순서에 좌우되지 않는지 순서 뒤섞기 테스트로 확인했는가?
- [ ] 출처가 불확실하거나 오염된 관찰이 계획기 읽기 경로로 직행하지 않고 격리함을 거치는가?
- [ ] 메인 칠판의 쓰기 완료 확인과 복제본·백업·파생 색인 전파 완료를 별도 조건으로 구분하는가?

### 원전

- [LangGraph BinaryOperatorAggregate](https://github.com/langchain-ai/langgraph/blob/11ee185999b86bfea2d8c0e69cef9a5e37acf686/libs/langgraph/langgraph/channels/binop.py#L65-L155)
- [A comprehensive study of CRDTs](https://hal.inria.fr/inria-00555588/document)
- [LangGraph EphemeralValue](https://github.com/langchain-ai/langgraph/blob/11ee185999b86bfea2d8c0e69cef9a5e37acf686/libs/langgraph/langgraph/channels/ephemeral_value.py#L15-L79)
