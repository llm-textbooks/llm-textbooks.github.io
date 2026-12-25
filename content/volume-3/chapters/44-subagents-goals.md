# 44장. 서브에이전트와 목표: 많은 대화를 하나의 완료 증명으로 바꾸기

> **이 장의 킥** — 하위 에이전트 다섯 명이 각자 “제 몫을 다 끝냈습니다”라고 보고한 문장들을 모아 놓은 합계는 결코 전체 목표의 완료(`GoalComplete`)가 아니다. 옛 스냅샷에서 분기(`fork`)한 자식의 관찰을 합류 검증기(`join verifier`)로 재검증해 낡은 결론을 격리(`quarantine`)하고, 영수증 대조용 비축 예산까지 남겨 두어야 어수선한 다중 대화가 단 하나의 **완료 증명서**로 수렴한다.
>
> - **왜 읽는가:** 자식 에이전트들이 “코드 수정 완료”, “테스트 통과”, “배포 요청 발송”이라고 보고해 목표를 성공으로 닫았는데 정작 배포 서버는 시간 초과로 요청을 받은 적조차 없거나, 부모 세션이 닫힌 뒤 백그라운드 자식이 고아가 되어 밤새 클라우드 요금을 태우는 사고를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 장기 실행 목표(`/goal`), 백그라운드 하위 에이전트(`subagent`), 대화 분기(`fork`)와 합류(`join`), 예산 비축분 설계와 완료 증명 스키마를 구축할 때 정독한다 · **건너뛰어도 될 때** — 하위 에이전트 수명주기와 목표 완료 원장이 이미 갖춰져 있고 지식·출처·권한·실행 상태를 온톨로지 제어면으로 묶는 마지막 설계가 궁금하다면 [45장](./45-ontology-agent-control-plane.md)으로 넘어가도 좋다.

하위 에이전트(`subagent`)는 단순히 프롬프트 여러 개를 동시에 던지는 병렬 호출이 아니다. 목표(`goal`) 역시 할 일 메모장 맨 위에 적어 둔 그럴듯한 제목 한 줄이 아니다. 이 둘을 그렇게 가볍게 다루면 다섯 명의 작업자 에이전트가 각자 매끄러운 완료 보고 문장을 돌려준 순간 시스템이 덜컥 ‘전체 목표 달성!’ 축포를 터뜨리게 된다.

건물 공사 현장에 비유해 보자. 금요일 저녁 배포 현장에서 자식 에이전트 셋이 각각 “코드 수정 완료”, “단위 테스트 통과”, “배포 요청 전송 완료”라고 보고를 올렸다. 세 자식은 아무도 거짓말을 하지 않았다. 그런데 월요일 아침에 열어 보니 실제 배포 수신자 서버(`receiver`)는 요청을 받은 적이 없었다! 세 번째 자식이 요청을 보낸 직후 시간 초과로 응답이 끊겼는데 아무도 사후 영수증 조회를 하지 않고 퇴근해 버린 것이다. 진정한 의미의 운영 완료란 이 영수증 대조까지 끝마친 상태를 뜻한다. 즉 **정당한 권한 주체가 현재 유효한 보안 정책 아래에서 산출물을 검증했고, 모든 외부 효과마다 수신자 영수증이 매달려 있으며, 그 판정 근거를 한 달 뒤에 다시 꺼내 보아도 똑같이 입증할 수 있는 상태**다.

이 장은 `생성(spawn) → 작업(work) → 메시지 소통(message) → 합류(join) → 검증(verify) → 확정(commit) → 목표 종료(close)`로 이어지는 일곱 마디를 하나의 엄격한 실행 프로토콜로 다룬다. 특히 대화 분기(`fork`), 백그라운드 실행, 예산 통제, 취소, 재개는 곁가지 편의 기능이 아니라 이 프로토콜을 움직이는 핵심 상태 전이다. 특정 프레임워크의 함수 이름을 달달 외우는 대신, 어떤 새 구현체를 열어 보더라도 어느 함수를 따라가고 비어 있는 안전장치를 우리 애플리케이션 층에서 어떻게 메워야 하는지 꿰뚫어 보는 눈을 기르는 것이 목표다.

> 선수 지식: [15장](./15-delegation-parent-child.md)의 부모-자식 신분 사슬과 [26장](./26-approval-consent-receipt.md)의 승인·영수증 분리를 먼저 떠올리면 좋다. 이 장을 마치면 ‘자식 세션의 종료(`child terminal`)’와 ‘상위 목표의 완료(`goal terminal`)’를 완전히 다른 두 사건으로 설계하고 기록할 수 있다.

> **근거의 경계.** 이 장의 Codex 코드 관찰은 공개 고정 커밋 [`0344625`](https://github.com/openai/codex/tree/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e), `pi-agent` 관찰은 [`853a80d`](https://github.com/badlogic/pi-mono/tree/853a80d26c90a14c1886f0ebb8ffaae133ca2185)를 기준으로 삼는다. Claude Code는 공개 커밋 [`a1e64dc`](https://github.com/anthropics/claude-code/tree/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5)의 변경 이력·플러그인·훅 계약만 다루며, 비공개 관리형 코어 스케줄러나 스냅샷 저장 포맷, 내부 캐시 무효화 동작은 공개 소스로 판정할 수 없음을 분명히 해 둔다(‘공개 코드에 안 보인다’는 말은 ‘기능이 없다’는 뜻이 아니다).

## 44.1 성공한 child와 완료한 goal은 다르다

아래 두 수식에서 `ChildTerminal`은 개별 자식 세션이나 모델 호출이 에러 없이 끝났다는 로컬 사건이고, `GoalComplete`는 우리가 최종적으로 책임져야 할 업무 목표 달성이다.

$$
GoalComplete \ne \sum ChildTerminal=success.
$$

자식들의 성공 보고를 단순 합산하는 대신, 목표 $g$의 완료를 다섯 기둥의 논리곱(`AND`)으로 정의해야 빈틈이 사라진다.

$$
GoalComplete(g) = A(g) \land E(g) \land V(g) \land P(g) \land R(g).
$$

여기서 $A$는 약속한 산출물(`artifact`)이 실제로 존재하는가, $E$는 요구된 근거와 외부 영수증(`evidence / receipt`)이 갖춰졌는가, $V$는 최신 버전 기준에서 독립 검증기(`verifier`)가 합격을 주었는가, $P$는 완료 결정 권한을 가진 주체(`principal`)가 승인했는가, 그리고 $R$은 이 모든 판정을 나중에 재현할 영구 기록(`durable record`)이 남았는가를 뜻한다. 읽기 전용 조사 목표라면 $E$는 원본 문서의 출처 구간 해시일 것이고, 운영 배포 목표라면 수신자 영수증과 배포 후 건강 관측 창(`health window`) 통과 기록이어야 한다. 성격이 전혀 다른 두 완료를 대충 `success: true` 한 칸으로 뭉뚱그리는 순간 사고가 시작된다.

```mermaid
stateDiagram-v2
  [*] --> Proposed
  Proposed --> Active: scope + budget + owner admitted
  Active --> Delegating: spawn/fork child
  Delegating --> Active: child message / join result
  Active --> AwaitingApproval: effect needs consent
  AwaitingApproval --> Active: scoped approval
  Active --> Verifying: claimed deliverables available
  Verifying --> Completed: completion proof accepted
  Verifying --> Active: evidence missing / stale / conflict
  Active --> Cancelling: interrupt or budget exhausted
  Cancelling --> Reconcile: remote effect may be unknown
  Reconcile --> Active: retry/replan allowed
  Reconcile --> Cancelled: all logical calls reconciled
  Active --> Failed: unrecoverable proof
  Completed --> [*]
  Cancelled --> [*]
  Failed --> [*]
```

종착역을 완료(`Completed`), 취소(`Cancelled`), 실패(`Failed`) 세 갈래로 엄격히 나누는 이유는 각각 운영자가 이어서 해야 할 질문이 다르기 때문이다. 완료는 산출물과 영수증 검증이 모두 끝났다는 뜻이다. 취소는 작업을 멈추기로 했고 이미 출발한 외부 효과가 없거나 모두 영수증 대조까지 정리되었다는 뜻이다. 실패는 핵심 조건식이 끝내 충족되지 못했다는 확정 판정이다. 반면 **시간 초과(`timeout`)는 이 셋 중 어느 것도 아니다.** 그저 통신선 너머의 관측이 끊겼다는 신호일 뿐이므로 대조(`Reconcile`) 상태를 거쳐야만 종착역으로 갈 수 있다.

### 44.1.1 목표 원장은 parent의 메모가 아니다

목표 원장(`goal ledger`)에는 [42장](./42-loop-engineering.md)에서 세운 실행 신분증 위에 목표 관리 전용 좌표들을 덧입힌다. 아래 표에서 `goal_*`, 예산 봉투(`budget_envelope`), 완료 증명 지문(`completion_proof_digest`)이 목표 원장 고유의 세 기둥이고, 나머지는 하부 실행 원장과 끊김 없이 맞물리는 연결축이다.

|필드|왜 필요한가|나쁜 대체물|
|---|---|---|
|`goal_id`, `goal_revision`|목표 문구·acceptance criteria 변경을 구별|자연어 제목|
|`root_run_id`, `branch_id`, `parent_run_id`|누가 어떤 fork에서 일을 했는지|agent display name|
|`principal`, `tenant`, `policy_generation`|누구의 권한으로 시작했는지|대화 속 사용자 이름|
|`budget_envelope`, `spent`|child 합계가 parent cap을 넘지 않게 함|token 사용량 하나|
|`logical_call_id`, `attempt_id`, `effect_key`|재시도와 외부 효과의 중복을 분리|tool call index|
|`state_revision`, `source_revision`|stale branch를 판별|마지막 수정 시각|
|`completion_proof_digest`|무엇을 보고 완료라 했는지|`done=true`|

원장을 추가 전용 이벤트 로그로 만들라는 원칙만으로는 절반밖에 말하지 않은 셈이다. 이벤트들을 접어 만든 현재 요약판과 원본 이벤트 사이의 회계 규칙까지 정해야 한다. 예를 들어 자식을 띄우기 전에 반드시 예산 예약(`budget_reserved`) 이벤트를 먼저 적고, 자식이 끝났다는 `child_terminal` 신호만 보고 남은 예약분을 성급히 전액 환불해 주어서는 안 된다. 바로 뒤에 이어질 합류 검증기 실행과 수신자 영수증 조회에도 예산이 들기 때문이다. 마지막 완료 도장을 찍은 주체와 당시 정책 세대 번호까지 함께 남겨 두어야, 나중에 감사할 때 “작업자 자식이 다 했다고 주장함”과 “책임 주체가 완료 증명을 검토해 최종 승인함”을 명확히 가려낼 수 있다.

## 44.2 fork는 복제본이 아니라 분기된 인과성이다

대화와 문맥을 복제해 새 가지를 치는 **분기(`fork`)**는 아주 매력적인 도구다. 똑같은 버그를 두고 서로 다른 두 가지 가설을 동시에 추적해 보거나, 위험한 리팩터링 계획을 원본 실행 흐름을 어지럽히지 않고 안전하게 모의 검토해 볼 수 있기 때문이다. 하지만 위험은 **분기되어 나갔던 자식의 결론을 현재 본류(`main branch`) 대화 끝에 아무 검사 없이 풀칠해 덧붙이는(`append`) 순간** 터진다.

설계 사무소 비유를 떠올려 보자. 오전 9시에 부모 본류가 70번 도면(`s=70`)과 12번 안전 규정(`p=12`) 상태일 때 조사 자식 팀을 현장으로 분기해 내보냈다. 자식이 조사를 하는 세 시간 동안 본부에서는 고객 요구가 바뀌어 71번 도면(`s=71`)과 한층 엄격해진 13번 안전 규정(`p=13`)으로 이미 판이 넘어갔다. 낮 12시에 복귀한 자식이 내민 보고서는 더 이상 현재 최신 세계의 사실이 아니다. 그것은 어디까지나 **“과거 70번 스냅샷 세계에서 바라본 관찰 기록”**일 뿐이다.

```mermaid
sequenceDiagram
  participant P as parent branch/main
  participant L as goal ledger
  participant C as child branch/research
  participant V as join verifier
  participant X as receiver
  P->>L: 예산 예약과 상태 snapshot
  P->>C: fork(scope=read-only, deadline)
  P->>L: main advances to s=71,p=13
  C-->>V: candidate + source revisions + fork base
  V->>V: compatibility(s70→s71), policy, provenance
  alt observation accepted
    V-->>P: promoted fact at s=72
  else stale or tainted
    V-->>L: quarantine(reason)
  end
  P->>X: only a fresh, separately admitted write
  X-->>P: effect receipt
```

합류 검문식(`join predicate`)은 단순히 버전 번호가 똑같은지만 보는(`s70 == s71`) 기계적 등호가 아니다. 자식이 읽고 참고한 원본 파일 집합(`read_set`)이 그사이 바뀌었는지, 본류가 고친 필드가 자식의 결론과 실제로 충돌하는지, 새 정책 `p=13`이 해당 작업 부류의 권한을 축소했는지를 따지는 **호환성 관계**여야 한다. 이를 판정하려면 자식이 들고 오는 결과물 봉투에 최소한 출발 기준 상태 버전(`base_state_revision`), 읽은 원본 버전 집합, 권한 범위 지문, 정책 세대 번호, 전제 가정 지문이 적혀 있어야 한다.

```python
# 설명용 의사코드: text는 결코 merge key가 아니다.
def join_child(parent, result, ledger):
    assert result.parent_run_id == parent.run_id
    if not compatible(result.base_revision, parent.state_revision, result.read_set):
        return ledger.quarantine(result, "stale_branch")
    if result.policy_generation != parent.policy_generation:
        return ledger.quarantine(result, "policy_changed")
    if not verify_sources(result.source_spans, result.claims):
        return ledger.quarantine(result, "insufficient_evidence")
    return ledger.promote_observation(result)  # 아직 외부 write가 아니다.
```

어긋난 자식 결과는 버리거나 몰래 합치지 않고 사유표를 붙여 **격리실(`quarantine`)**에 보관하며, 무사히 통과하더라도 그것은 ‘검증된 관찰로 승격(`promote_observation`)’된 것일 뿐 곧바로 외부 쓰기가 발사되는 것은 아니다.

상용 도구의 릴리스 노트에 적힌 “분기(`fork`)가 대화 및 프롬프트 캐시를 상속합니다” 같은 문구는 비용과 속도를 아껴 주는 반가운 기능 안내지만, 그 문구가 곧 분기된 자식의 쓰기 자격이나 안전한 상태 병합, 최신 정책 통과까지 보장한다는 뜻은 절대 아니다. 운영 설계에서는 분기 캐시 적중을 정답성이나 권한의 근거로 삼지 않는다.

## 44.3 Codex에서 읽을 수 있는 loop와 goal의 좁은 사실

42장에서 자세히 해부한 Codex 공개 커밋의 [`run_turn`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L155-L602)을 이제 다중 에이전트와 목표 관리의 시선으로 넓혀 읽어 보자. `run_turn`은 매 바퀴마다 현재 대화 이력·우편함(`mailbox`)·토큰 상태를 살피며 다음 샘플링으로 갈지, 문맥을 압축할지, 멈출지를 고른다. [`run_sampling_request`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1361-L1461)는 재시도마다 현재 이력으로 요청을 다시 빚으면서 초기 프롬프트와 미결 항목을 챙긴다.

도구 출력 회수 역시 질서 정연하다. [`try_run_sampling_request`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L2206-L2806)는 스트림에서 도구 작업을 띄운 뒤 `FuturesOrdered` 큐로 순서를 지켜 거두어들인다. 병렬 발송기([`parallel.rs`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/parallel.rs#L42-L264))는 병렬 안전 도구에는 공유 읽기 잠금(`read lock`)을, 단독 실행 도구에는 배타적 쓰기 잠금(`write lock`)을 걸어 동시 접근을 통제하고 취소 시 `AbortedToolOutput`을 남긴다. 여기까지가 로컬 발송 수명주기의 관측 범위이며, 원격 수신자의 실제 반영과 롤백 여부는 여전히 별도 영수증 프로토콜의 몫이다.

### 44.3.1 subagent API는 조직도이지 transaction manager가 아니다

Codex의 V2 멀티 에이전트 도구 코드를 따라가 보면 하위 에이전트를 다루는 다섯 가지 동사가 뚜렷이 나뉘어 있다. [spawn 선언](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/handlers/multi_agents_spec.rs#L100-L141), [send_message 선언](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/handlers/multi_agents_spec.rs#L181-L211), [wait 선언](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/handlers/multi_agents_spec.rs#L280-L290), [canonical naming 규칙](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/handlers/multi_agents_spec.rs#L739-L750), 그리고 실제 구현인 [`spawn` handler](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/handlers/multi_agents_v2/spawn.rs#L93-L269)와 [`wait` handler](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/handlers/multi_agents_v2/wait.rs#L128-L205)를 열람하면 부모-자식 트리 구성, 메시지 넣기, 후속 지시, 중단, 우편함 활동 대기가 각각 독립된 도구 연산으로 빚어져 있다.

여기서 각 함수의 의미를 정확히 좁혀 읽어야 실수가 없다.
- `spawn`이 성공했다는 것은 자식이 일을 시작할 자리가 마련되었다는 진입 허가일 뿐이다.
- `send_message`가 성공했다는 것은 자식 우편함에 편지가 들어갔다는 뜻일 뿐 자식이 그 지시를 읽고 실행까지 마쳤다는 뜻이 아니다(실제로 도구 설명문 자체가 “새 턴을 강제로 깨우지 않음(`Does not trigger a new turn`)”이라고 못 박고 있다!).
- 특히 V2의 `wait_agent`를 주목하자. 이 함수는 특정 자식이 완전히 끝날 때까지 기다리는 전통적인 스레드 합류(`join`)조차 아니다! 기다릴 대상 인자 없이 오직 `timeout_ms` 하나만 받아 `{message, timed_out}`을 돌려주며, 우편함에 새 소식이 왔거나 방향 전환이 들어왔거나 제한 시간이 찼다는 **알림 관측기**로 작동한다(참고로 구형 V1 `wait_agent`는 대상 목록을 받아 종료 상태를 기다렸으므로, 함수 이름이 같아도 버전마다 계약 의미가 이렇게 달라진다!).

결국 프레임워크가 제공하는 멀티 에이전트 API는 소통 채널을 터 주는 **회사 조직도**이지, 결과의 정합성과 커밋을 책임지는 **분산 트랜잭션 관리자**가 아니다. 따라서 우리 애플리케이션은 그 조직도 위에 아래 여섯 계단의 검증·확정 계층을 직접 얹어야 한다.

```text
spawn_child(goal, snapshot, scope, child_budget) -> child_run_id
send_message(child_run_id, question, message_id) -> delivery status
wait(child_run_id) -> child terminal observation
verify(child_artifact, current_state, current_policy) -> accepted | rejected
commit_by_owner(effect_key) -> receiver receipt
close_goal(proof_digest, decision_actor) -> terminal goal event
```

Codex에 기능 플래그(`feature gate`) 뒤편으로 들어 있는 `goal` 확장 도구 역시 똑같은 눈으로 읽는다. [`create`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/ext/goal/src/tool.rs#L191-L232) 경로는 아직 끝나지 않은 활성 목표가 있으면 덮어쓰기를 거절하고 영구 스레드 목표를 생성한다. [`accounting.rs`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/ext/goal/src/accounting.rs#L177-L207)는 부모 자신과 모든 자손(`descendant`)이 쓴 토큰 증분과 소요 시간을 합산해 진행 스냅샷을 계산하고, 실제 디스크 기록은 이를 넘겨받은 [tool.rs의 usage 기록 경로](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/ext/goal/src/tool.rs#L340-L353)가 `state_db`에 적는다. 계산 층과 저장 층을 분리해 “목표 단위로 자손들의 토큰 비용까지 한눈에 집계할 수 있다”는 깔끔한 코드 근거를 보여 주지만, 모든 배포판에서 이 플래그가 켜져 있다거나 이 토큰 합계가 외부 SaaS 이용료와 사람 검토 시간, 클라우드 인프라 청구서까지 다 대변한다는 뜻은 아니다.

실전 운영에서는 예산을 사후 지출 영수증이 아니라 **사전 진입 비축금(`admission reserve`)**으로 굴려야 안전하다. 등산할 때 정상에 오르는 데 체력을 100% 다 써 버리면 내려오다 조난당하는 것과 같다.

$$
reserve(c) + estimatedJoin(c) + rollbackReserve(c) \le remaining(goal).
$$

새 자식 $c$를 띄우려면 자식이 쓸 예약 예산($reserve$)에다 나중에 결과를 합류 검증할 예산($estimatedJoin$)과 실패 시 수습·대조할 비상금($rollbackReserve$)까지 모두 더한 값이 목표의 남은 예산 안쪽에 들어와야 한다. 자식이 예산 한도 안에서 아슬아슬하게 답을 가져왔는데 정작 합류 검증기를 돌릴 예산이 바닥나 멈춰 버린다면 돈만 쓰고 결과는 못 쓰는 가장 허무한 실패가 된다.

## 44.4 Claude Code: 공개 변경 이력은 계약이지 core의 X-ray가 아니다

42장과 43장에 이어 Claude Code 공개 저장소 커밋 `a1e64dc407dd57dfb4ea283b0f8049adf3eabee5`의 [CHANGELOG](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/CHANGELOG.md)를 목표와 하위 에이전트 관점에서 살펴보자. 변경 이력에는 `/goal` 오류 수정과 장시간 백그라운드 중간 점검(`check-in`), 태스크 도구 가시성, 분기(`fork`) 시 대화 및 프롬프트 캐시 상속, 백그라운드에서 의미 없는 빈 반복(`filler busy-loop`) 방지, 하위 에이전트 자동 이어 달리기 같은 **사용자 체감 표면의 진화**가 꼼꼼히 적혀 있다.

하지만 릴리스 노트 한 줄이 코어 내부를 비추는 엑스레이 사진은 아니다. 공개 문서로 알 수 있는 것과 블랙박스 실험으로 직접 두드려 확인해야 할 것을 아래 표로 가른다.

|확인 가능한 공개 표면|공개 근거만으로 판정할 수 없는 것|black-box로 확인할 실험과 통과 oracle|
|---|---|---|
|fork/background/subagent/goal의 UX 변화|host scheduler가 child를 어떤 queue로 배치하는가|background 30분 경계에서 budget report가 도착하는가|
|prompt-cache 관련 release note|정확한 cache key, TTL, invalidation 순서|fork 후 policy revoke 시 effect가 거절되는가|
|hook event와 allow/deny/ask 형태|internal tool effect와 hook의 완전한 ordering|cancel 직후 같은 idempotency key로 receiver 조회 시 receipt 부재|
|resume/compaction 관련 문서 변화|checkpoint fsync, snapshot merge, receiver reconciliation|compaction 뒤 source citation이 살아 있는가|

앞서 본 Ralph Wiggum 플러그인의 [`hooks.json`](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/plugins/ralph-wiggum/hooks/hooks.json)과 [`stop-hook.sh`](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/plugins/ralph-wiggum/hooks/stop-hook.sh#L13-L176) 역시 이 층위 차이를 또렷이 보여 준다. 셸 스크립트가 임시 파일을 `mv`로 원자 교체하는 코드는 ‘플러그인 자신의 반복 카운터 파일을 안전하게 고쳐 쓴다’는 훌륭한 관찰이지만, 그것이 호스트 본체의 전체 체크포인트 내구성이나 외부 API 원자성까지 증명해 주지는 않는다.

훅(`hook`) 또한 유용한 정책 확장 지점이지만 최종 수신자 권한 검문의 대체물이 아니다. 공식 [hook development](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/plugins/plugin-dev/skills/hook-development/SKILL.md) 가이드는 `PreToolUse`의 허용·거절·질문·입력 수정과 `Stop / SubagentStop`, `PreCompact` 이벤트 및 병렬 훅 병합 표면을 자세히 안내한다. 이때 예제 플러그인에 나오는 ‘오류 시 통과(`fail-open`)’ 처리를 플랫폼 전체의 기본 보안 정책으로 오해하지 않도록 주의한다. 따라서 코어가 비공개인 도구를 현장에 투입할 때는 공개 계약을 인수 테스트 기준으로 삼고, 비공개 영역은 위 표의 블랙박스 고장 주입 시험으로 직접 검증해 우리 쪽 영구 원장과 짝지어 운영한다.

## 44.5 pi-agent: 작고 보이는 loop를 과장하지 않는다

반대로 `pi-agent`는 루프 전체가 투명한 타입스크립트 소스로 열려 있어 실험용 기준점으로 삼기 좋다. [`Agent`](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent.ts#L347-L591) 클래스가 진입과 스냅샷, 수명주기, 합산기를 보여 주고, [`agent-loop.ts`](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L156-L757)가 문맥 변환, 스트림, 잘린 호출 차단막, 순차·병렬 발송, 실행 전후 훅(`beforeToolCall / afterToolCall`)을 깔끔히 가른다.

42장에서 확인했듯 이 패키지에서 가장 빛나는 두 보석인 ‘잘린 호출 차단막’과 ‘병렬 도구 결과의 호출 순서 복원’을 멀티 에이전트 합류 관점으로 가져오면 중요한 결론 하나가 나온다. **자식 에이전트가 부모에게 돌려준 도구 결과 배열의 순서는 호출이 접수된 순서일 뿐, 외부 수신자 서버에 실제로 커밋된 시간 순서가 아니다.** 목표 원장은 언제나 수신자 영수증으로만 실제 커밋 순서를 판정해야 한다.

또한 투명한 작은 루프에 없는 기능을 있는 것처럼 과장해서도 안 된다. 이 단일 패키지 안에는 내장 하위 실행 소유권 관리자나 분산 작업 대기열, 프로세스 간 영구 재생기, 수신자 중복 제거기, 멀티 에이전트 목표 원장이 기본 내장되어 있지 않다. 따라서 `pi-agent`를 멀티 에이전트 제어 평면의 엔진으로 삼으려면 그 바깥에 다음 여섯 겹의 갑옷을 우리가 직접 둘러 주어야 한다.

1. 자식 실행 등록소와 부모 소유권 연결
2. 버전 번호가 박힌 스냅샷과 합류 검증기(`join verifier`)
3. 영구 목표·이벤트 원장
4. 수신자 맞춤형 중복 방지 열쇠와 영수증 저장소
5. 정책 세대 번호와 실행 직전 권한 재검문
6. 프로세스 추락 뒤 미결 논리 호출을 수습하는 대조 작업자

작고 투명한 코어가 이 여섯 층을 어설프게 감추지 않는 것은 오히려 큰 장점이다. 프레임워크가 책임지지 않는 빈칸이 한눈에 보이므로 우리 팀이 채워야 할 애플리케이션 계약서를 한 줄도 빠뜨리지 않고 작성할 수 있기 때문이다.

## 44.6 background, message, join, cancel의 실제 상태 전이

하위 에이전트를 백그라운드(`background=true`)로 띄우는 일은 단순히 “화면을 안 막고 나중에 알림을 띄워 주는 편리한 UI 기능”이 아니다. 호출자(부모)와 실행자(자식)의 **생존 수명(`liveness`)을 두 동강으로 분리하는 중대한 아키텍처 결정**이다. 줄을 풀어 놓는 순간 분리된 소유권 주체, 생존 맥박(`heartbeat`), 강제 마감 시한, 고아 처리 정책(`orphan policy`) 네 가지를 즉시 원장에 적어 넣어야 한다. 만약 부모 세션이 사용자의 창 닫기로 사라졌을 때 백그라운드 자식을 함께 취소할지, 독립 조사 작업으로 끝까지 살려 둘지, 발생하는 토큰 비용을 누구 예산에서 깎을지 정해 두지 않으면 백그라운드 기능은 순식간에 클라우드 요금을 태우는 미아 생성기가 된다.

```mermaid
flowchart TD
  S[spawn admitted] --> H{background?}
  H -->|no| J[parent waits / joins]
  H -->|yes| O[durable owner + lease + heartbeat]
  O --> M[message append with message_id]
  M --> W[child work]
  W --> T{terminal observation}
  T -->|result| Q[join queue]
  T -->|timeout/lost| R[reconcile + receiver lookup]
  J --> Q
  Q --> V{fresh, authorized, proven?}
  V -->|yes| C[owner commits or promotes]
  V -->|no| X[quarantine / replan]
  C --> G[goal proof]
```

에이전트끼리 주고받는 메시지 역시 채팅 문자열 끝에 한 줄 덧붙이는 것으로 때우면 안 된다. 고유 `message_id`, 발신자, 지정 수신자, 생성 시각, 원인이 된 부모 이벤트, 열람 범위, 본문 지문을 갖춘 정식 봉투에 담는다. 최소 한 번 배달(`at-least-once`) 대기열을 쓴다면 받는 자식은 `message_id`로 중복 편지를 걸러 내고, ‘편지가 우편함에 배달됨’과 ‘자식이 그 지시를 계획에 실제로 채택함’을 별개 상태로 기록한다. 자식이 똑같은 재촉 메시지를 두 번 받았다고 해서 외부 결제 도구를 두 번 부르지 않도록 도구 계층에는 별도의 `logical_call_id`와 `effect_key`가 버티고 서 있어야 한다.

취소 신호가 들어왔을 때 목표 원장이 이를 처리하는 순서도 명확하다([42장](./42-loop-engineering.md)의 네 지점 취소 행렬과 그대로 맞물린다). 아직 도구 발송 전이라면 새 시도를 막는 것으로 깔끔히 끝난다. 이미 발송한 뒤 자식 프로세스가 죽었다면 정직한 상태는 `unknown`이다. 이때 복구기는 절대 새 효과를 발사하지 않고 기존 `effect_key`로 수신자 영수증을 조회한다. 수신자가 이미 반영했다고 답하면 영수증을 가져와 상태를 복원하고, 본 적 없다고 확인해 주면 같은 열쇠로 안전하게 재시도하며, 조회가 불분명하면 사람 책임자에게 올린다. 화면에 빨리 `cancelled`를 띄우는 것보다 백배 중요한 대조(`reconciliation`) 절차다.

## 44.7 goal completion proof를 설계하는 법

목표 완료 증명(`completion proof`)은 언어 모델이 스스로 매긴 자기만족 성적표가 아니다. 목표의 종류마다 미리 못 박아 둔 **완료 조건식(`predicate`)과 객관적 증거 묶음**이다.

|goal class|완료 predicate|최소 proof|
|---|---|---|
|조사|모든 required claim이 근거·revision과 연결|claim/source span/verifier result|
|코드 변경|요구 artifact가 승인된 tree에 있고 test 통과|commit digest/test log/reviewer decision|
|배포|원하는 revision이 health/SLO 조건에서 관찰됨|deployment receipt/health window/rollback plan|
|데이터 변경|receiver가 단 한 logical effect를 적용|effect key/receiver receipt/reconciliation record|
|중단|pending effect가 없거나 모두 unknown으로 escalation|cancel ledger/receipt queries/escalation owner|

말이 아니라 아래 JSON처럼 기계가 재검증할 수 있는 구조화 데이터로 완료 증명서를 발행한다.

```json
{
  "goal_id": "g-2026-09-02-42",
  "goal_revision": 3,
  "decision": "complete",
  "decided_by": "root-owner",
  "policy_generation": 91,
  "artifacts": [{"uri": "git:...", "digest": "..."}],
  "verifications": [{"name": "golden-lab", "result": "pass", "log_digest": "..."}],
  "effects": [{"logical_call_id": "lc-7", "effect_key": "ek-7", "receipt": "r-18"}],
  "unresolved": [],
  "created_at": "2026-09-02T...Z"
}
```

일곱 번째 줄의 미해결 목록(`"unresolved": []`)이 완전히 비어 있는지 여부는 언제나 자동으로 판정할 수 있는 것이 아니다. 예를 들어 외부 요청이 시간 초과로 끊겼는데 상대 서버가 영수증 조회 API를 아예 제공하지 않는다면 `unknown` 항목은 자동으로는 영영 비울 수 없다. 이때 정직한 시스템은 억지로 `"complete"` 도장을 찍는 대신 사람 책임자에게 결재를 올리고 완료 증명서에 그 경위를 있는 그대로 남긴다. 없는 확신을 꾸며 내지 않는 절제다.

### 44.7.1 budget ledger는 비용 절감기가 아니라 안전장치다

목표 예산 원장은 단순히 돈을 아끼는 구두쇠 장치가 아니라 폭주를 막는 안전벨트다. 모델 입출력 토큰뿐 아니라 도구 호출 횟수, 동시 실행 슬롯, 총 경과 시간, 재시도 횟수, 사람 검토 대기 창, 외부 공급자 할당량을 함께 기록한다. 부모가 자식에게 100만큼의 예산을 예약해 주었는데 자식이 80만 쓰고 끝났다고 해서 남은 20을 그 즉시 다른 자식에게 홀랑 다 써 버리는 것도 위험하다. 비동기 스트림의 토큰 정산이 몇 초 늦게 도착할 수도 있고, 자식이 가져온 결과를 검증하고 영수증을 조회하는 뒷정리 비용이 아직 남아 있기 때문이다.

```text
available = hard_cap - settled - reserved - reconciliation_reserve
spawn allowed only if estimated_child + estimated_join <= available
```

가용 예산은 전체 상한(`hard_cap`)에서 이미 확정된 지출(`settled`), 실행 중 예약분(`reserved`), 그리고 **사후 대조 비축금(`reconciliation_reserve`)** 세 가지를 모두 뺀 나머지다. 예산이 바닥났다는 판정은 모델 오류가 아니라 정상적인 진입 통제 결정이다. 이때 **새로운 자식 생성(`spawn`)은 칼같이 막되, 이미 출발해 버린 도구의 영수증 조회와 안전 취소에는 비축금을 열어 주어야 한다.** 이 우선순위를 거꾸로 뒤집어 예산이 다 찼다고 영수증 조회까지 막아 버리면 푼돈 아끼려다 이중 결제 사고를 내게 된다.

## 44.8 목표가 실패하는 다섯 장면

현장에서 멀티 에이전트 목표 관리가 무너지는 대표적인 다섯 장면을 미리 눈에 익혀 두자.

### 장면 A: stale child가 최신 계획을 덮어쓴다

한참 전에 분기해 나간 자식의 결과가 부모 상태 끝에 그대로 덧붙여지면서(`append`) 방금 바뀐 최신 보안 정책과 정면충돌하는 사고다. 방어막은 출발 기준 버전·읽기 집합·정책 세대 번호를 대조하는 합류 검문소와 충돌 필드를 격리하는 병합 규칙이다. 두 문장의 임베딩 유사도가 높다는 것은 최신성 증명이 될 수 없다.

### 장면 B: background child가 고아가 된다

부모 대화창은 이미 닫혔는데 백그라운드 자식이 주인 잃은 미아가 되어 밤새 모델을 호출하며 요금을 태우는 사고다. 방어막은 영구 소유자 지정, 임대권과 맥박(`lease / heartbeat`), 고아 강제 종료 시한, 비용 귀속(`chargeback`) 계약이다. 맥박이 끊겼다는 사실 역시 자식이 얌전히 죽었다는 보증이 아니라 관측이 끊겼다는 신호이므로, 임대 만료 뒤 같은 효과를 수습하려면 수신자 울타리 토큰이나 중복 방지 열쇠가 필수다.

### 장면 C: cancel 뒤의 재시도가 두 번 쓴다

로컬 취소 예외(`AbortError`)가 뜬 것을 상대 서버 미실행으로 착각해 재시도하다 두 번 반영하는 고전적인 오류다. 논리 호출과 시도 번호 분리, 고정 효과 열쇠, 영수증 조회로 막으며 13장과 29장의 발신함·수신함(`outbox / inbox`) 패턴을 이 자리에 직결한다.

### 장면 D: goal이 child의 낙관적 self-report로 닫힌다

자식이 보낸 “테스트 모두 통과했습니다!”라는 텍스트 한 줄이 실제 테스트 실행 로그 해시나 커밋 지문도 없이 곧바로 목표 완료 이벤트로 둔갑하는 사고다. 목표 종류별 완료 증명 스키마와 독립 검증기로 막는다. 이때 검증기 역시 사실 여부를 채점할 뿐 보안 정책을 임의로 풀어 줄 권한은 없으므로 최종 결정 소유자와 역할을 나눈다.

### 장면 E: metric이 성공률만 보여 준다

자식 세션의 개별 종료 성공률은 99%로 평화로워 보이는데, 그 뒤편에서 시효 만료 기각(`stale rejection`), 미아 작업, 영수증 미확정, 검증기 시간 초과가 조용히 쌓이고 있는 착시다. 완료의 진짜 신뢰도를 재려면 성공률이 아니라 완료 증명 완결률과 대조 현황을 계측해야 한다.

## 44.9 운영 dashboard와 알림

시계열 지표 라벨에는 언제나 개수가 닫힌 값(`goal_class`, `tool_class`, `terminal_reason`, `tenant_tier`)만 쓰고, 무한히 늘어나는 `goal_id`나 분기 UUID는 라벨에서 빼내 추적·감사 원장의 해시 지문으로 보낸다([32장](./32-trace-metric-log-receipt.md)과 [43장](./43-cache-engineering.md)의 카디널리티 통제 규칙).

|metric|질문|즉시 볼 분해|
|---|---|---|
|`agent_goal_active`|멈추지 않은 목표가 얼마나 있는가|goal class, tenant tier|
|`agent_child_join_seconds`|join이 병목인가|outcome, worker class|
|`agent_child_stale_rejected_total`|fork가 너무 오래됐는가|reason, task class|
|`agent_effect_unknown_total`|복구가 필요한 외부 effect가 있는가|tool class, receiver|
|`agent_goal_proof_missing_total`|self-report로 닫히려 했는가|proof predicate|
|`agent_budget_reserve_ratio`|verification reserve가 남는가|goal class|
|`agent_orphan_reconciled_total`|background ownership이 회복되는가|terminal disposition|

당직자 호출 경보 역시 단순히 `자식 실패 > 0`에 걸지 않는다. 진짜 새벽에 사람을 깨워야 할 다섯 가지 위험 신호는 **`effect_unknown`이 마감 시한을 넘겨 방치됨, 완료 증명서 없이 목표 종료가 시도됨, 정책 세대 불일치 합류 거절이 급증함, 비축 예산이 0인데 진행 중 외부 효과가 남아 있음, 고아 작업 임대권이 만료됨**이다. 추적 기록에는 `goal_id` 해시와 함께 `root_run_id`, `branch_id`, `logical_call_id`, `attempt_id`, `effect_key`를 스팬 링크로 엮어 둔다.

## 44.10 새 framework를 열 때의 코드 탐사 순서

멀티 에이전트와 목표 관리를 표방하는 새 프레임워크를 만나면 홍보용 기능 비교표부터 그리지 말고 아래 일곱 순서로 실제 코드와 테스트를 추적한다.

1. `spawn`, `fork`, `resume`, `wait`, `interrupt` 처리기와 자식 신분증 발급 위치를 찾는다.
2. 자식에게 넘기는 스냅샷이 대화 문자열만 복사하는지, 정책·범위·예산·버전 번호를 함께 묶어 내리는지 본다.
3. 자식 결과를 부모 상태에 합치는 합산기(`reducer` 또는 `merge`) 함수를 열어 `append` 앞단에 합류 검증기가 서 있는지 확인한다.
4. 병렬 도구 실행의 결과 정렬 순서, 취소 경주, 잘린 도구 호출 차단 테스트가 있는지 찾는다.
5. 논리 호출·시도·효과 열쇠·영수증 데이터 모델과 수신자 재조회 경로를 찾는다.
6. 목표 생성, 미완료 목표 덮어쓰기 거절, 자손 예산 합산, 종료 갱신 코드를 찾는다.
7. 공개 소스에 드러나지 않는 스케줄러·체크포인트·효과 경로는 정직하게 ‘판정 불가(`Unknown`)’로 적고 블랙박스 고장 시험으로 메운다.

```mermaid
flowchart LR
  A[API: spawn/fork/message] --> B[identity + snapshot]
  B --> C[child loop / tool dispatch]
  C --> D[terminal observation]
  D --> E[join reducer]
  E --> F{fresh + policy + proof?}
  F -->|no| G[quarantine / replan]
  F -->|yes| H[owner admission]
  H --> I[receiver effect key]
  I --> J[receipt + reconciliation]
  J --> K[goal completion proof]
```

## 44.11 실전 체크리스트

- [ ] 목표마다 명확한 완료 조건과 증명 스키마가 있으며, 자식 종료와 목표 완료가 분리되어 있는가?
- [ ] 분기된 자식마다 루트·부모·브랜치 신분, 출발 스냅샷 버전, 읽기 집합, 정책 세대, 범위 지문이 붙어 있는가?
- [ ] 메시지 배달 완료, 지시 의미 채택, 실제 외부 효과 실행이 서로 다른 세 이벤트로 기록되는가?
- [ ] 합류(`join`) 단계가 현재 최신 상태·정책으로 재검증하며 철 지난 결과를 격리실(`quarantine`)로 빼는가?
- [ ] 자식은 제안과 관찰까지만 수행하고 실제 외부 쓰기는 지정된 효과 소유자(`effect owner`)가 검문해 발사하는가?
- [ ] 취소 직후 원격 효과를 섣불리 단정하지 않고 `unknown`으로 남긴 뒤 효과 열쇠로 영수증을 조회하는가?
- [ ] 전체 예산 안에 합류 검증과 사후 대조용 비축금이 따로 확보되어 상한 도달 뒤에도 안전한 마무리가 가능한가?
- [ ] 백그라운드 실행에 영구 소유자, 임대권, 맥박, 고아 시한, 비용 귀속 주체가 지정되어 있는가?
- [ ] 목표 완료 이벤트에 산출물·테스트·출처·영수증·검증기 지문이 담기고 미해결(`unresolved`) 항목이 숨김없이 드러나는가?
- [ ] 단순 성공률 외에 시효 만료 합류 기각, 고아 발생, 증명 누락, 미확정 효과, 비축금 고갈을 상시 관측하는가?
- [ ] 코어가 비공개인 상용 도구는 공개 계약과 블랙박스 실험 결과를 섞지 않고 분리 기록하는가?
- [ ] 작고 투명한 루프 엔진을 쓸 때 자식 소유권·영구 재생·영수증 프로토콜을 상위 애플리케이션 층에 명시적으로 구현했는가?

## 44.12 이 장이 보장하지 않는 것

목표 원장을 튼튼히 갖추었다고 해서 에이전트가 어려운 업무 목표를 마법처럼 늘 달성해 내는 것은 아니다. 원장은 **누가 어떤 객관적 증거를 바탕으로 완료 도장을 찍었는지** 나중에 한 치의 거짓 없이 되찾아 주는 장치일 뿐이다. 미해결 칸(`unresolved`)이 비어 있다는 표시 역시 상대 수신자가 조회 API를 제공할 때만 완전한 의미를 가지며, 조회 수단이 없는 외부 도구에서는 `unknown`이 사람 손으로 확인할 때까지 남는다. 예산 비축금은 중복 사고를 크게 줄여 주지만 외부 클라우드 공급자가 뒤늦게 정산해 보내는 사용량 폭탄까지 100% 미리 맞히지는 못한다. 또한 Codex의 `goal` 확장은 기능 플래그 뒤에 놓여 있어 모든 환경에 기본 활성화된 것이 아니며, Claude Code의 내부 스케줄러·체크포인트·캐시 무효화는 공개 자료로 판정할 수 없으므로 이 장의 블랙박스 실험은 우리 쪽 방어 계약을 세우는 절차이지 제품 내부 구현의 증명이 아니다.

## 44.13 다음으로: goal을 제어하는 지식은 무엇이어야 하는가

이 장에서 세운 목표 원장은 세상의 모든 잡다한 대화를 프롬프트에 쑤셔 넣는 기억 창고가 아니다. 목표, 실행 주체, 권한 증표, 원본 출처, 보안 정책, 버전 번호, 외부 효과, 수신자 영수증 사이의 관계를 정확히 맺어 주어 **“과연 어떤 후보 정보가 어떤 위험 행동의 적법한 근거가 될 수 있는가?”**를 통제하는 제어판이다. 이제 이 책의 마지막 장인 45장에서는 이 관계망을 지식 그래프와 온톨로지로 빚어 올릴 때 벡터 검색이 맡을 일과 절대 맡지 못할 일, 그리고 시간 유효성·출처 계보·권한을 실행 직전 검문소에 어떻게 완결된 제어면으로 연결하는지를 다룬다.

### 원전

- [Codex `run_turn`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L155-L602), [`run_sampling_request`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1361-L1461), [`try_run_sampling_request`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L2206-L2806)
- [Codex parallel tool dispatch](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/parallel.rs#L42-L264)
- [Codex multi-agent specification](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/handlers/multi_agents_spec.rs#L100-L141), [spawn handler](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/handlers/multi_agents_v2/spawn.rs#L93-L269), [wait handler](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/handlers/multi_agents_v2/wait.rs#L128-L205)
- [Codex goal tool](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/ext/goal/src/tool.rs#L191-L232), [goal accounting](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/ext/goal/src/accounting.rs#L177-L207)
- [Claude Code public changelog](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/CHANGELOG.md), [Ralph Wiggum Stop hook](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/plugins/ralph-wiggum/hooks/stop-hook.sh#L13-L176), [hook development contract](https://github.com/anthropics/claude-code/blob/a1e64dc407dd57dfb4ea283b0f8049adf3eabee5/plugins/plugin-dev/skills/hook-development/SKILL.md)
- [pi-agent `Agent` lifecycle/reducer](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent.ts#L347-L591), [agent loop and tool phases](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L156-L757), [parallel-order test](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/test/agent-loop.test.ts#L586-L680)
- [Prometheus metric and label practices](https://prometheus.io/docs/practices/naming/#labels)
