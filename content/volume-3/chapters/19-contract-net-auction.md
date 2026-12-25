# 19장. ‘경매’라는 비유가 책임을 지려면 낙찰 뒤가 있어야 한다

> **이 장의 킥** — 이삿짐 견적 앱에서 “가장 싸고 빠르게 해 드립니다”라고 외친 업체에 낙찰(`award`) 버튼을 눌렀다고 이사가 끝난 것이 아니다. 실제 트럭을 배차해 묶어 두는 **용량 예약(`reservation`)**, 시간 초과 후 재입찰 시 옛 낙찰자의 뒤늦은 진입을 막는 **펜싱 번호표(`fencing token`)**, 그리고 짐이 무사히 도착했다는 **수신자 영수증(`receipt`)**까지 이어져야 경매 비유가 실제 운영 프로토콜이 된다.
>
> - **왜 읽는가:** 에이전트들에게 자유 텍스트로 예상 비용·시간을 말하게 해 최저가를 고른 뒤, 낙찰자가 중간에 멈춰 재경매를 열었는데 되살아난 옛 낙찰자가 새 결과를 덮어쓰거나 영수증 없이 정산이 끝나는 사고를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 능력이 서로 다른 여러 에이전트·모델 노드 중 작업별로 최적의 담당자를 동적으로 입찰·배정(`Contract-Net` / `Selector`)하는 구조를 설계할 때 · **건너뛰어도 될 때** — 모든 작업자의 역할이 고정되어 있어 경매 배정이 필요 없다면 액터 우편함과 CRDT·분산 합의의 경계를 다루는 [20장](./20-actor-mailbox-crdt-consensus.md)으로 바로 넘어가도 좋다.

## 19.0 가장 싼 bid가 가장 먼저 멈춰야 하는 장면

장애 완화 실행 `run-remediation-19`에서 계획기가 세 작업자에게 “이 장애 수습 작업을 누가 맡겠는가?”라고 입찰 공고를 띄웠다고 해 보자. 작업자 `A`는 가장 저렴한 예상 비용을 적어 냈지만 앞선 실패와 똑같은 구식 자료 코호트를 재탕하고 있었고, 작업자 `B`는 비용이 조금 더 드는 대신 검증 가능한 여유 용량 증명서를 함께 제출했다. 만약 선택기(`selector`)가 숫자만 보고 덜컥 `A`를 골랐더라도 시스템은 아직 실제 작업을 시작한 것이 아니다. 개별 작업 갈래, 입찰이 전제로 삼은 상태 세대(`state_generation`), 낙찰을 결정할 권한 주체(`decision_authority`), 실제 작업자의 실행 시도(`attempt`), 그리고 최종 수신자 영수증(`receipt`)이 차례대로 맞물려야 비로소 한 건의 계약이 완수된다.

```mermaid
flowchart LR
 R[run-remediation-19] --> C[call for proposal / g19]
 C --> B[verified bids]
 B --> RS[capacity reservation]
 RS --> A[award authority]
 A --> L[lease + fence]
 L --> AT[worker attempt]
 AT --> RC[receiver receipt]
 RC -->|missing| RE[reconcile or re-auction]
```

**낙찰(`award`)은 누구에게 맡기기로 골랐다는 선택 기록이고, 영수증(`receipt`)은 바깥세상의 작업이 실제로 끝났다는 효과 기록이다.** 이 두 문장의 주어를 섞어 버리면 “낙찰자를 뽑았으니 장애 조치도 완료됐다”는 위험한 착각이 태어난다.

여러 에이전트에게 일감을 공고하고 가장 싸거나 가장 알맞은 입찰서(`bid`)를 골라 맡기는 그림은 참 직관적이다. 하지만 다음 발언자를 고르는 단순 선택기에 ‘에이전트 시장(`market`)’이라는 거창한 이름을 붙이는 순간 꼭 챙겨야 할 핵심 상태들이 시야에서 사라진다. 제출된 견적서는 몇 초 뒤까지 유효한가? 낙찰자는 약속한 GPU와 API 할당량을 실제로 예약해 두었는가? 제한 시간(`lease`)이 끝나 새 낙찰자를 뽑았을 때 옛 낙찰자의 뒤늦은 덮어쓰기는 누가 막는가? 끝난 뒤 실제 소모 비용은 무엇을 근거로 정산하는가?

이 장은 계약망(`contract-net`)과 경매(`auction`)를 유용한 조율 어휘로 빌려 오되, 시중에 완벽한 상용 LLM 시장 런타임이 이미 완성되어 있다고 부풀리지 않는다. 여기서 다루는 상태 기계와 고장 실습은 고전 멀티 에이전트 통신 원전(FIPA/JADE)과 현대 에이전트 선택기 코드 사이의 빈틈을 메우는 **설계 다리**다. 현재 공개된 일반 LLM 에이전트 프레임워크 코드가 영구 입찰 장부·용량 예약·임대 펜싱·수신자 정산까지 한 통으로 다 구현해 둔 사례는 아직 관측되지 않았기 때문이다.

## 19.1 proposal 선택과 계약 lifecycle은 다르다

고전 멀티 에이전트 표준인 FIPA 계약망 상호작용 프로토콜(`Contract Net Interaction Protocol`)은 관리자의 제안 요청 공고(`CFP`, Call For Proposals), 참여자의 입찰 또는 거절, 관리자의 수락·거절 통보, 그리고 후속 작업 수행으로 이어지는 대화 순서를 깔끔하게 규정한다. [보존된 FIPA Contract Net 원문](https://web.archive.org/web/20240101000000id_/http://www.fipa.org/specs/fipa00029/SC00029H.html)이 바로 그 메시지 안무의 뿌리이고, 자바 에이전트 프레임워크인 JADE는 이 대화를 행동 클래스로 구현해 제공한다. 다만 통신 메시지 규격이 정의되어 있다고 해서 에이전트가 부른 가격이 강제력 있는 확정 요금이 되거나, 작업자의 “다 했습니다”라는 완료 메시지가 곧 수신자 서버의 완료 영수증이 되는 것은 아니다.

```mermaid
stateDiagram-v2
 [*] --> Announced
 Announced --> BidSubmitted: scoped bid
 BidSubmitted --> Reserved: selected + reservation
 Reserved --> Awarded: lease/fence issued
 Awarded --> Running
 Running --> Completed: receiver receipt
 Running --> Expired: heartbeat/lease lost
 Expired --> Reauction
 Completed --> Settled
 BidSubmitted --> Rejected
 Reserved --> Revoked: policy/budget change
 Revoked --> Reauction
```

위 상태 전이도에서 가장 눈여겨볼 구간은 **`선택됨(selected)`과 `낙찰 부여됨(awarded)` 사이의 간격**이다. `selected`는 순위 계산기가 1등 후보를 점찍은 상태일 뿐이다. 거기서 실제 자원 예약을 걸고(`Reserved`), 호출 주체·권한 범위·예산을 다시 확인한 뒤 유효 기한 임대권(`lease`)과 펜싱 번호표(`fencing token`)를 함께 손에 쥐여 주어야 비로소 실행 권리가 생기는 `Awarded`로 넘어간다. 마찬가지로 `Completed`는 작업자의 자화자찬 보고가 아니라 상대방 수신자가 행동 해시를 영구 인정한 상태여야 한다.

## 19.2 실패 장면: 오래된 winner가 새 winner를 덮는다

작업자 `A`가 펜싱 번호표 `17`번을 받아 낙찰자로 작업을 시작했다고 하자. 그런데 도중에 네트워크가 흔들려 `A`의 임대 시간이 만료되었고, 관리자는 재경매를 열어 새 작업자 `B`에게 다음 번호표인 `18`번을 내주었다. 잠시 뒤 네트워크 단절에서 깨어난 옛 낙찰자 `A`가 뒤늦게 결과물을 들고 수신자 서버에 쓰기를 시도한다. 만약 수신자 서버가 번호표 숫자를 대조하지 않는다면, 단지 시간상 `B`보다 조금 늦게 도착했다는 이유만으로 옛 낙찰자 `A`가 새 낙찰자 `B`의 최신 작업 결과를 덮어써 버린다. **펜싱(`fencing`)의 진짜 목적은 옛 작업자를 말로 설득해 멈추게 하는 것이 아니라, 수신자 서버가 낡은 번호표를 단 요청을 문 앞에서 가차 없이 거절하게 만드는 것이다.**

```python
# 의사코드다. dedup의 원자성과 DurableCommit의 저장 경계는 receiver에서 구현해야 한다.
def accept_completion(receipt, current_fence):
    if receipt.fence_token < current_fence:
        return Reject("stale winner")
    if not dedup(receipt.action_digest):
        return Replay("already settled")
    return DurableCommit(receipt)
```

이 짧은 코드가 일깨워 주는 설계 진실은 분명하다. 앞단에 아무리 세련된 계약망 경매 대화를 붙여 놓아도 맨 뒷단의 수신자 서버에 `fence_token < current_fence` 검문소를 세우지 않으면 재경매의 안전성은 전혀 확보되지 않는다.

## 19.3 bid는 자유 텍스트가 아니라 검증 가능한 offer다

언어 모델이 채팅창에 “제가 10초 안에 토큰 500개로 깔끔히 끝내겠습니다!”라고 호언장담하는 문장은 아직 정식 입찰서가 아니라 근거 없는 구두 제안일 뿐이다. 시스템이 수락할 수 있는 정식 입찰서(`bid`) 봉투 안에는 맡을 작업 해시, 기준 입력 스냅샷, 예상 자원 소모량, 필요 권한 범위, 예산 예약 번호, 완료 기한, 견적 자체의 유효 만료 시각(`expiry`), 그리고 지금 당장 가용하다는 증거가 구조화된 필드로 들어 있어야 한다. 만약 서로 다른 작업자 둘이 사실은 뒤에서 똑같은 GPU 할당량과 똑같은 API 계정을 끌어다 쓰면서 제각기 입찰서를 냈는데 예약 장부(`reservation ledger`)가 없다면, 두 명에게 동시에 일을 맡기는 순간 과다 예약(`oversubscription`)으로 둘 다 멈춰 서게 된다.

|필드|왜 필요한가|누락 시 실패|
|---|---|---|
|task/input digest|무엇을 맡는지 고정|다른 task로 bait-and-switch|
|expiry|stale offer 차단|오래된 가격·권한 수락|
|capacity reservation|동시 약속 방지|oversubscription|
|capability scope|effect boundary|winner가 범위 확장|
|fence token|late writer 차단|reauction 뒤 overwrite|
|receipt digest|settlement 근거|자기 보고를 완료로 오인|

## 19.4 bid gaming과 collusion은 model prompt로 끝나지 않는다

현실의 경매 시스템에서는 작업자가 일단 낙찰만 따내려고 터무니없이 낮은 예상 비용을 적어 낸 뒤 막상 시작하고 나서는 재시도를 열 번씩 돌리며 예산을 초과하거나(입찰 왜곡, `bid gaming`), 같은 모델·프롬프트 코호트에 속한 에이전트들이 서로의 제안을 최고점으로 밀어주는 담합(`collusion`) 유사 현상이 쉽게 벌어진다. 이를 프롬프트에 “정직하게 견적을 내라”고 훈계해서 막을 수는 없다. 입찰 평가자와 실제 수행자를 분리하고, 사전 견적과 사후 실제 소모량 사이의 오차(`calibration error`)·타임아웃 빈도·영수증 달성률을 작업자별로 누적 기록해 다음 입찰 점수에 반영해야 한다.

특히 낙찰자 선정을 17장에서 본 다수결 투표처럼 굴리면 입찰 독립성까지 함께 무너진다. 세 후보가 입을 모아 똑같은 예상 비용을 불렀다는 현상은 시장의 건전한 가격 발견(`price discovery`)이 아니라 셋 다 똑같은 프롬프트 틀에서 나온 쌍둥이 숫자일 가능성이 훨씬 높다.

## 19.5 실습: 계약 lifecycle을 일부러 깨기

결정론적 상태 기계 픽스처 위에서 다섯 가지 반칙을 차례로 찔러 넣어 보자. 마감 시각이 지난 지각 입찰서는 낙찰 심사 전에 거절되어야 하고, 용량 예약 없이는 낙찰장이 발급되지 않으며, 도중에 보안 정책 버전이 바뀌면 임대권이 즉시 회수되고, `18`번 펜스가 열린 뒤 도착한 `17`번 완료 보고는 퇴짜를 맞으며, 수신자 영수증 없는 완료 보고는 정산(`settled`) 단계로 넘어가지 못해야 한다.

운영 지표 역시 `경매 성공 횟수` 하나로 뭉뚱그리지 말고 입찰 제출 수, 기한 만료 입찰 수, 예약 충돌 수, 낙찰 회수 수, 구식 펜스 거절 수, 영수증 누락 수, 재경매 발동 수, 견적 오차율을 각각 나누어 기록한다.

## 19.6 언제 경매를 쓰지 말아야 하는가

작업 절차가 뻔하고 매달린 일꾼들의 비용과 능력이 고만고만하다면 경매 프로토콜은 아무 실익 없이 입찰 왕복 지연과 조율 복잡도만 보태는 사치다. 그럴 때는 단순 순번 배정(`round-robin`)이나 고정 라우팅이 백번 투명하고 빠르다. 반면에 일꾼마다 위치한 국가(`data residency`), 장착된 GPU 종류, 접근 가능한 사내 보안 도구, 현재 대기열 길이가 제각각이고 큰 업무를 독립 조각으로 나눌 수 있을 때 비로소 입찰 구조가 제값을 한다. 그때도 언어 모델이 즉석에서 부른 자연어 예상 시간을 곧장 가격표로 믿지 말고, 스케줄러가 과거 실행 로그에서 직접 잰 실제 소요 시간과 현재 큐 대기 시간으로 보정한 추정치를 써야 한다.

입찰 평가기의 채점 기준도 한 점수로 뭉개지 않는다. ‘가장 빠른 일꾼’, ‘가장 싼 일꾼’, ‘사고 위험이 가장 낮은 일꾼’, ‘출처 커버리지가 가장 넓은 일꾼’은 서로 다른 목표다. 먼저 권한·데이터 거주지·예산 상한 같은 **절대 조건(`hard gates`)**을 통과하지 못한 후보는 가차 없이 탈락(`fail-closed`)시키고, 살아남은 적격 후보들 사이에서만 비용·속도의 **상대 순위(`soft selection`)**를 매기는 2단 구조가 안전하다.

```mermaid
flowchart LR
 C[CFP: task/scope/deadline] --> H{hard gates\ncapability, residency, budget}
 H -->|deny| X[refuse]
 H -->|pass| B[calibrated bid]
 B --> R[reservation ledger]
 R --> S[soft selection]
 S --> A[award + fence]
 A --> E[execute]
 E --> D{receiver receipt?}
 D -->|yes| T[settle]
 D -->|no| Q[reconcile / reauction]
```

### 정산은 billing record보다 넓다

최종 정산(`settlement`)은 단순히 요금 청구서 한 장 끊는 일이 아니다. 정확히 어떤 입력 해시를, 어떤 권한과 펜스 번호 아래에서, 어느 수신자가 어떤 행동 해시로 확정 처리했는지를 한 줄로 닫아 봉인하는 원장 사건이다. 도중에 실패한 일꾼이 토큰 요금은 이미 썼는데 외부 효과는 0건일 수도 있고, 반대로 외부 효과는 반영되었는데 일꾼의 과금 로그만 유실될 수도 있으므로 재무 과금·관측·실행 정합성 세 장부를 숫자 하나로 합쳐서는 안 된다.

### 설계 전이를 검증하는 질문

원전인 FIPA와 JADE가 물려준 유산은 메시지 대화 순서의 뼈대이고, 현대 프레임워크의 선택기 코드가 해 주는 일은 다음 발언자 한 명을 고르는 부분이다. 거기서 실제 운영 가능한 경매형 위임 시스템으로 건너가려면 **예약 저장소, 펜싱 검사 수신기, 영구 영수증, 시계 오차·네트워크 단절 정책, 견적 조작 감사, 입찰 기밀 보호** 여섯 가지를 우리가 직접 설계해 채워 넣어야 한다. 이 목록을 명확히 적어 두어야 고전 프로토콜 이름을 빌려 아직 짜지도 않은 안전 보장을 있는 것처럼 착각하는 실수를 막을 수 있다.

### privacy와 timeout

입찰서 속에는 각 노드의 남은 용량, 고객사 배치 위치, 단가, 장애 상황 같은 민감한 운영 정보가 담길 수 있으므로 평가기는 선정에 꼭 필요한 최소 속성만 읽고 탈락한 경쟁자들에게 남의 입찰 내역을 돌려주지 않는다. 또한 낙찰 마감 시간이 지나도록 답이 없을 때도 곧장 실패 확정으로 닫지 않는다. 이미 수신자 요청이 떠났다면 상태는 `unknown`일 수 있으므로, 새 펜스 번호로 재경매는 열되 옛 낙찰자의 흔적은 영수증 조회와 사후 대조로 끝까지 매듭지어야 한다.

### bid 평가를 재현하는 ledger

나중에 감사관이 “왜 그날 B 일꾼이 아니라 A 일꾼에게 일을 맡겼는가?”라고 물었을 때 똑같이 재현해 보이려면 공고(`CFP`) 버전, 적격 참여자 집합, 절대 조건 탈락 사유, 입찰 만료 시각, 순위 계산식 버전, 예약 스냅샷, 선정 시각을 보관해야 한다. 동점자 처리(`tie-break`)에 난수를 썼다면 시드 값까지 함께 남긴다.

### 계약 단계별 fault injection

공고 직후 관리자를 죽였을 때, 용량 예약 직후 죽였을 때, 낙찰 직후 작업자를 죽였을 때, 완료 전달 직후 수신자를 죽였을 때 네 장면 각각에서 시스템이 없는 사실을 지어내지 않고 정직한 미확정 경계를 유지하는지 시험한다.

### 예산 고갈은 refusal로 끝날 수 있다

모든 입찰 공고가 반드시 낙찰자를 내야 하는 것은 아니다. 뒷단 검증기와 사후 대조기를 돌릴 비상 예비 예산이 빠듯하다면 관리자는 아무리 훌륭한 입찰서가 들어와도 유찰(`refuse`/`defer`)시킬 줄 알아야 한다. 경매 시스템의 건강함을 낙찰 성사율 하나로만 채점하면 정당한 안전 브레이크가 장애처럼 보이게 된다.

### 비용 모델의 drift

모델 요금제 변경, 캐시 적중률 변화, 외부 도구 대기열 혼잡에 따라 일꾼들의 예상 비용 모델은 시간이 갈수록 실제와 어긋난다(`drift`). 입찰 당시 견적과 정산된 실제 소모량을 코호트별로 대조해 견적을 상습적으로 낮춰 부르는 일꾼에게 불이익이 가도록 보정해야 한다.

### 문서화할 비보장

이 장의 계약망 상태 기계는 입찰서의 법적 강제력, 경제학적 유인 양립성(`incentive compatibility`), 악의적 비잔틴 입찰자 방어, 전역 시계 동기화, 다중 리전 정확히 한 번 정산까지 자동 보장하지는 않는다. 프로토콜 이름표 뒤에 이 비보장 한계를 숨기지 않고 설계서 첫머리에 못 박는 것이 정직한 공학의 출발점이다.

### award는 권한이 아니라 lease 제안이다

낙찰자에게 영구 면허증을 내주지 말고 `(낙찰 번호, 작업 해시, 임대 만료 시각, 펜싱 토큰, 예산 예약 번호)` 다섯 항목이 적힌 한시적 임대 증표를 발급하자. 그리고 맨 끝의 수신자 서버는 입찰 점수나 A2A 작업 상태 문자열이 아니라 오직 **펜싱 토큰 번호와 효과 열쇠**만 보고 문을 열어 준다.

```mermaid
sequenceDiagram
  participant M as Manager
  participant W1 as Bidder 1
  participant W2 as Bidder 2
  participant R as Receiver
  M->>W1: CFP(taskDigest, deadline)
  M->>W2: CFP(taskDigest, deadline)
  W1-->>M: bid(capacity, expiry)
  W2-->>M: bid(capacity, expiry)
  M->>W1: award(lease=7, fence=42)
  M->>W2: reject
  M-->>W1: cancel after reauction
  W1->>R: commit(effectKey, fence=42)
  R-->>W1: reject if current fence=43
```

재경매를 열 때 옛 낙찰자에게서 “네, 취소 알겠습니다”라는 답장이 올 때까지 하염없이 기다려서는 안 된다. 먼저 수신자 쪽에 새 펜싱 세대(`43`번)를 공표해 옛 세대(`42`번)를 물리적으로 잠가 버린 뒤에 새 낙찰자를 출발시켜야 한다.

## 19.7 실행: protocol 이름을 effect guarantee로 바꾸지 않는 test

동반 픽스처 `research/agents/fixtures/test_contract_net_auction_wave7.py`는 입찰 창, 용량 예약, 낙찰, 임대 펜스, 정산 영수증, 재경매 사이에서 **절대 허용하면 안 되는 반칙 전이**들을 못 박은 결정론적 상태 기계 테스트다. 즉 `낙찰 ≠ 자원 예약`, `완료 메시지 ≠ 수신 영수증`, `권한 회수 ≠ 정산 완료`라는 세 가지 복구 경계를 검증한다.

```bash
uv run --with pytest --with rdflib \
  pytest -q research/agents/fixtures/test_contract_net_auction_wave7.py
```

지각 입찰과 무예약 낙찰 거부, 검증 없는 최저가 자기 보고 거부, 무영수증 정산 거부, 만료 임대 거부, 재경매 뒤 구식 펜스 거부를 모두 통과하고 마지막에 새 작업자의 새 펜스와 새 영수증이 갖춰졌을 때만 비로소 `SETTLED`가 찍혀야 합격이다.

실제 오픈소스 에이전트 팀 코드에서 다음 발언자를 고르는 표면 구조는 [AutoGen `SelectorGroupChat` 고정 코드](https://github.com/microsoft/autogen/blob/027ecf0a379bcc1d09956d46d12d44a3ad9cee14/python/packages/autogen-agentchat/src/autogen_agentchat/teams/_group_chat/_selector_group_chat.py#L152-L308)에서 생생하게 읽어 볼 수 있다. 이 선택기 코드가 대화 차례 배정을 깔끔하게 처리해 주지만 용량 예약 테이블이나 수신자 펜싱까지 함께 제공한다는 뜻은 아니므로, 바로 그 간격을 우리 서비스의 상태 원장으로 채워 넣어야 한다.

### 복구: revoke, expiry, re-auction의 질문을 분리한다

낙찰받은 작업자와의 연락이 끊겼다고 해서 기존 영수증 조회 없이 성급히 백지화하지 않는다. 가장 먼저 `(논리 효과 열쇠, 펜스 번호)`로 수신자 서버부터 조회한다. 이미 영수증이 찍혀 있다면 작업은 무사히 끝난 것이므로 뒤늦은 관측으로 합류시켜 닫고, 영수증이 없고 임대 시간도 이미 만료되었을 때만 예약을 해제하고 새 세대와 더 큰 펜스 번호로 깨끗한 재경매 라운드를 연다.

## 19.8 실행 실습: 낙찰자는 죽고, 영수증은 남는다

메모리 속 상태 기계만으로는 분산 환경의 가장 아슬아슬한 찰나를 다 보기 어렵다. 수신자 서버가 실제 변경을 디스크에 막 반영한 직후 작업자나 조율기가 죽어 버리면, 밖에서는 성공 답장도 실패 답장도 보이지 않는다. 이때 덮어놓고 재경매를 돌려 똑같은 작업을 다시 쏘는 일은 복구가 아니라 중복 사고 도박이다.

두 번째 동반 실습은 실제 임시 SQLite `WAL` 데이터베이스 파일과 네 개의 입찰자 자식 프로세스, 프로세스 간 큐(`multiprocessing.Queue`), 세 개의 수신자 자식 프로세스를 실제로 띄워 이 순간을 재현한다. 외부 네트워크나 LLM을 부르지 않기 때문에 **로컬 수신자가 펜스 번호와 영수증을 어떤 순서로 대조해 중복과 역전을 막는지**가 유리 상자처럼 투명하게 드러난다.

```mermaid
sequenceDiagram
  participant A as worker-a (cheap, false proof)
  participant C as worker-c (winner, fence 1)
  participant D as worker-d (new winner, fence 2)
  participant M as coordinator + SQLite
  participant R as receiver
  A-->>M: bid(cost=1, capabilityProof=0)
  M-->>A: reject: unverifiable offer
  M->>C: award + lease(fence=1)
  M->>M: lease expires, release, re-auction
  M->>D: award + lease(fence=2)
  C->>R: commit(effectKey, fence=1)
  R-->>C: reject: stale fence
  D->>R: commit(effectKey, fence=2)
  R->>M: durable receipt written
  Note over R,M: coordinator acknowledgement is lost, child exits 23
  M->>R: restart: query receipt(effectKey)
  R-->>M: existing receipt, applyCount=1
```

### 실행 명령

```bash
uv run --with pytest --with rdflib \
  pytest -q research/agents/fixtures/test_contract_net_auction_sqlite_wave44.py
```

실행 결과 원본 증거는 아래 경로에 기록된다.

```text
research/agents/runtime-evidence/contract-net-auction-sqlite-wave44/raw.json
research/agents/runtime-evidence/contract-net-auction-sqlite-wave44/manifest.json
```

### oracle: 어느 결과가 정상인가

이 멀티프로세스 실습은 아래 네 가지 판정이 한 치의 오차도 없이 동시에 관측될 것을 요구한다.

|장면|입력|반드시 관측할 결과|그 결과가 없을 때의 의미|
|---|---|---|---|
|거짓으로 싼 bid|`cost=1`, `capabilityProof=0`|`lying-or-stale` 거절|selector가 최저가 자기 보고를 사실로 취급한다|
|늦은 bid|`submitted_at=11`, `reply_by=10`|`late` 거절|deadline이 기록일 뿐 admission 경계가 아니다|
|이전 winner|lease expiry 뒤 `fence=1` write|receiver의 `stale-fence` 거절|re-auction이 늦은 write를 막지 못한다|
|적용 뒤 crash|`fence=2` apply 후 receiver child exit `23`|재시작 receipt 조회, replay `apply_count=1`|응답 손실을 실패로 오인하거나 duplicate effect를 만든다|

실습 코드는 똑같은 낙찰 통보가 두 번 배달되는 `duplicate-award-delivery` 상황도 일부러 집어넣는다. 똑같은 `(effect_key, fence)` 조합이 두 번 도착하면 수신자는 작업을 두 번 실행하는 대신 아까 써 둔 영수증을 차분히 다시 내어준다. 반면에 `fence` 숫자가 현재 기준보다 작다면 영수증 유무를 따지기도 전에 ‘이미 철 지난 옛 권한’이라는 이유로 문 앞에서 거절한다. **중복 요청 걸러 내기**와 **소유권 세대 심판**은 서로 다른 두 개의 자물쇠다.

### 복구 절차: timeout을 실패로 닫지 않는다

1. 작업자 타임아웃이 나면 입찰 장부가 아니라 `(effect_key, fence)`를 들고 수신자부터 먼저 조회한다.
2. 수신자에 이미 영수증이 남아 있다면 절대 재실행하지 않고 로컬 장부에 `영수증으로 대조 복원됨(reconciled-from-receipt)` 처분을 적는다.
3. 영수증이 없고 아직 기존 작업자의 임대 시간이 살아 있다면 성급히 새 낙찰자를 뽑지 않고 기존 작업자의 생존과 예약을 먼저 살핀다.
4. 임대 시간이 확실히 만료되었을 때만 예약을 풀고 더 높은 새 펜스 번호를 발행해 다음 경매 라운드를 연다.
5. 새 낙찰자가 뜬 뒤 뒤늦게 날아온 옛 낙찰자의 완료 요청은 취소 응답 여부에 기대지 않고 수신자의 펜스 번호 검사로 확실히 차단한다.

여기서 자식 프로세스가 내고 죽는 종료 코드 `exit 23`은 ‘디스크에 영수증은 이미 찍혔는데 조율기에게 알리는 답장만 날아간 실제 크래시’를 재현하기 위한 장치다. 물론 원격 파일 시스템의 전원 차단 내성이나 대륙 간 시계 오차, 실제 화폐 정산은 이 로컬 실습 바깥의 영역임을 분명히 기억해 두자.

### 원전의 위치와 이 실습의 거리

[보존된 FIPA Contract Net 명세](https://web.archive.org/web/20240101000000id_/http://www.fipa.org/specs/fipa00029/SC00029H.html)는 공고·제안·수락·완료의 대화 형식을 정의하고, [JADE `ContractNetInitiator` API](https://jade.tilab.com/doc/api/jade/proto/ContractNetInitiator.html)는 발주자 측 콜백 틀을 제공한다.

또한 [AutoGen selector](https://github.com/microsoft/autogen/blob/027ecf0a379bcc1d09956d46d12d44a3ad9cee14/python/packages/autogen-agentchat/src/autogen_agentchat/teams/_group_chat/_selector_group_chat.py#L152-L217)는 그룹 채팅에서 다음 발언 후보를 추려 한 명을 지목한다.

이 세 원전 가운데 어느 것도 위 실습에서 우리가 직접 세운 예약 테이블, `active_fence` 단조 증가 검문소, 수신자 영수증 행, 추락 후 대조 복구를 내장해 주지는 않는다. 따라서 “계약망 패턴을 도입했다”는 말과 “안전한 경매형 작업 위임을 완성했다”는 주장을 결코 같은 뜻으로 쓰지 않는 절제가 경매 비유를 진짜 시스템 설계로 바꾸는 첫걸음이다.

### 장을 닫기 전 체크리스트

- [ ] 공고·입찰·낙찰 상태와 실제 바깥세상의 효과 영수증이 별개의 상태로 나뉘어 있는가?
- [ ] 모든 입찰서에 만료 시각, 권한 범위, 실제 용량 예약, 대상 입력 해시가 들어 있는가?
- [ ] 임대 기한이 끝난 옛 낙찰자의 뒤늦은 쓰기를 수신자 서버가 펜스 번호로 직접 차단하는가?
- [ ] 재경매가 열렸을 때 옛 라운드의 결과가 새 라운드 상태를 덮어쓰지 못하는가?
- [ ] 작업자가 적어 낸 예상 비용·시간과 실제 정산 결과의 오차를 사후에 계측해 보정하는가?
- [ ] 완제품 상용 LLM 시장 런타임이 공개 근거에 없다는 비보장 경계를 설계서에 명시했는가?

### 원전

- [보존된 FIPA Contract Net Interaction Protocol](https://web.archive.org/web/20240101000000id_/http://www.fipa.org/specs/fipa00029/SC00029H.html)
- [JADE Contract Net behavior](https://jade.tilab.com/doc/api/jade/proto/ContractNetInitiator.html)
- [AutoGen group-chat selector](https://github.com/microsoft/autogen/blob/027ecf0a379bcc1d09956d46d12d44a3ad9cee14/python/packages/autogen-agentchat/src/autogen_agentchat/teams/_group_chat/_selector_group_chat.py#L152-L308)
