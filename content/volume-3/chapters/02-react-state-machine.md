# 2장. ReAct를 상태 기계로 다시 읽기

> **이 장의 킥** — “생각하고(`Reason`), 행동하고(`Act`), 관찰한다(`Observe`)”는 세 단어짜리 반복문은 프롬프트 표어일 뿐 장애 앞에서는 무력하다. `Act`를 실행 완료가 아닌 ‘심사 대기 제안서’로, `Observe`를 완료 영수증이 아닌 ‘다음 판단용 메모’로 강등시켜 상태 기계로 다시 그리면 끊긴 루프도 안전하게 복구할 수 있다.
>
> - **왜 읽는가:** 모델이 `write_file` JSON을 출력하던 중 스트림이 끊겼을 때 “아직 안 썼겠지” 혹은 “벌써 썼겠지”라고 동전 던지듯 추측하다가 두 번 덮어쓰는 사고를 원천 차단한다.
> - **읽기 가이드:** **꼭 읽을 때** — `while True` 한 줄로 짠 기본 에이전트 루프를 운영 환경에 올리기 전에 입장 검문소(`gate`)와 `Unknown` 복구 전이를 제대로 설계하고 싶을 때 · **건너뛰어도 될 때** — 단일 루프 상태 전이는 이미 정립했고 상용 오픈소스 프레임워크들의 실제 코드 경계가 궁금하다면 [3장](./03-framework-boundaries.md)으로 넘어가도 된다.

> 선수 지식: [1장](./01-agent-run.md)의 Run·Turn·logical call·receipt 구분. 이 장을 마치면 ReAct의 각 단계를 재시도와 복구가 가능한 상태 전이로 그릴 수 있다.

## boolean 대신 전이 함수를 둔다

실제 에이전트 실행 기록을 뜯어보면 초기 검사에서 `allowed=True`(허용됨) 판정을 받은 후보라고 해서 모두 실제 행동으로 이어지지는 않았다. 검색 후보 두 개가 1차 열람 권한 검사를 통과했더라도 원본 파일의 줄 번호와 해시값까지 온전히 맞아떨어진 근거는 딱 하나뿐이었고, 그 하나만 다음 실행 갈래의 입력으로 채택되었다. 그렇기 때문에 ReAct 루프의 ‘행동(`Act`)’ 단계는 참·거짓(`boolean`) 스위치 하나가 아니라 아래와 같은 **상태 전이 함수**로 읽어야 정확하다.

```python
# 의사 코드: 아래 event class와 예외는 상태 전이를 설명하는 표기다.
def advance(state, event):
    match state, event:
        case "proposed", SchemaValid(): return "admission_pending"
        case "admission_pending", ProofIncomplete(): return "blocked_unknown"
        case "admission_pending", PolicyDenied(): return "rejected"
        case "admission_pending", GatesPassed(): return "attempt_started"
        case "attempt_started", ReceiptSeen(): return "effect_committed"
        case "attempt_started", ConnectionLost(): return "unknown"
        case "unknown", ReceiptSeen(): return "effect_committed"
    raise IllegalTransition(state, event)
```

```mermaid
stateDiagram-v2
  Proposed --> AdmissionPending
  AdmissionPending --> BlockedUnknown: 근거 불완전
  AdmissionPending --> Rejected: 현재 정책 deny
  AdmissionPending --> AttemptStarted: 모든 gate 통과
  AttemptStarted --> Unknown: 응답 전 연결 단절
  AttemptStarted --> EffectCommitted: receipt
  Unknown --> Reconciling: 수신자 조회
  Reconciling --> EffectCommitted: receipt 발견
  Reconciling --> AttemptStarted: 미적용 확인 + 동일 key retry
```

이 상태 기계는 ‘관찰(`Observe`)’ 단계도 두 갈래로 명확히 나눈다. 도구 프로그램이 돌려준 문자열은 모델이 다음 생각을 이어 갈 때 참고하는 **관측 메모**이고, 상대방 시스템이 발급한 영수증(`receipt`)은 바깥세상이 실제로 바뀌었음을 보증하는 **사후 증명서**다. 앞의 메모가 뒤의 증명서를 대신할 수는 없다.

“생각하고(`Reason`), 행동하고(`Act`), 관찰한다(`Observe`)”는 세 단어는 에이전트의 기본 원리를 처음 떠올릴 때는 참 직관적이다. 하지만 새벽에 장애 경보가 울렸을 때는 이 짧은 표어가 아무런 답도 주지 못한다. 똑같은 도구 호출이 두 번 날아갔거나 모델의 답변 스트림이 허리에서 뚝 끊겼을 때, 무엇이 이미 바깥세상에 반영되었고 무엇이 모델의 혼잣말(제안)에 머물렀는지, 어느 장부를 믿고 수습해야 하는지 전혀 알려 주지 않기 때문이다.

그래서 이 장에서는 ReAct를 프롬프트 작성 요령이 아니라 **시스템 상태를 한 칸씩 옮기는 제어 루프**로 다시 읽는다. 여기서 `Reason`은 그럴듯한 독백 문장이 아니라 다음 상태 전이를 고르는 판단 근거이고, `Act`는 실행 완료가 아니라 아직 심사를 기다리는 행동 제안서이며, `Observe`는 완료 영수증이 아니라 다음 판단 단계에 집어넣을 관측값이다. 비행기 탑승에 비유하면 탑승권을 예매한 것(제안), 보안 검색대를 통과한 것(입장 허가), 탑승구로 걸어 들어간 것(시도 시작), 목적지에 실제로 내린 것(효과 확정)이 모두 다른 사건인 것과 같다. 이 단계들을 한 뭉치로 뭉뚱그리는 순간 재시도·권한 검사·취소·병렬 실행이 한꺼번에 엉킨다.

## 2.1 먼저 실패 장면을 고정한다

에이전트에게 “현재 운영 배포 설정을 읽고, 담당자 승인이 떨어지면 제한 시간(`timeout`)을 30초로 고친 뒤 변경 사실을 공지해 줘”라고 지시했다고 하자. 첫 번째 모델 응답은 파일 읽기(`read_file`)와 파일 쓰기(`write_file`)를 제안한다. 읽기 결과가 돌아오자 모델은 고쳐 쓸 새 설정값을 계산해 내보내기 시작한다. 바로 그때 네트워크 스트림 연결이 뚝 끊겼다. 현장에서 사람들은 흔히 두 극단 중 하나로 성급히 단정한다. “쓰기 응답이 다 끝나기 전에 끊겼으니 파일은 멀쩡할 거야.” 혹은 “화면에 `write_file` 글자가 찍혔으니 이미 덮어써졌을 거야.” 둘 다 위험한 추측일 뿐 근거가 없다.

모델 출력 스트림에 `write_file`이라는 JSON 문자열이 보였는지, 실행기가 그 제안을 심사해 통과(`admission`)시켰는지, 실제 파일 처리기(`handler`)가 돌기 시작했는지, 디스크의 파일 내용이 바뀌었는지, 그리고 그 결과가 다음 모델 호출의 입력으로 합쳐졌는지는 모두 별개의 사건이다. ReAct의 한 바퀴는 최소한 아래 다섯 마디로 쪼개어 기록해야 한다.

| 단계 | 상태 변화 | 반드시 남길 식별자 | 이것만으로는 알 수 없는 것 |
|---|---|---|---|
| 제안 | model item → proposed call | response item ID, call ID | 호출이 허용되었는가 |
| 입장 | proposed → admitted/rejected | policy revision, approval decision | handler가 끝났는가 |
| 시도 | admitted → attempt started | attempt number, cancellation epoch | 외부 효과가 commit됐는가 |
| 관측 | output → model-visible observation | observation ID, source call ID | observation이 최신 사실인가 |
| 종료 | active → terminal | terminal reason, durable offset | background 효과가 없는가 |

원전인 ReAct 논문은 추론 과정(`reasoning trace`)과 행동-관찰을 번갈아 배치하면 모델의 문제 해결력이 높아진다는 아이디어를 제시했지만, 그 아이디어 자체가 은행 거래 같은 트랜잭션 프로토콜을 뜻하지는 않는다. 논문 속 프롬프트에 적힌 `Observation` 한 줄을 분산 시스템의 수신자 영수증(`receipt`)과 같은 뜻으로 읽으면 곤란하다. [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629v3) 논문은 추론과 외부 도구 활용을 엮는 효과적인 틀을 보여 주지만, 바깥세상의 작업이 중복 없이 딱 한 번만 실행(`exactly-once`)된다고 보장해 주지는 않는다.

```mermaid
stateDiagram-v2
  [*] --> Captured: turn admitted
  Captured --> Sampling: context generation g 고정
  Sampling --> Proposed: tool call item 완성
  Sampling --> Failed: EOF / provider error
  Proposed --> Rejected: schema·policy·approval 거부
  Proposed --> Admitted: 현재 revision 재검사 통과
  Admitted --> Running: attempt n 시작
  Running --> Observed: result를 observation으로 합류
  Running --> Unknown: timeout / process crash
  Observed --> Sampling: 다음 model step
  Rejected --> Sampling: 거부 이유를 관측값으로 합류
  Unknown --> Reconciling: receiver 조회 또는 사람 확인
  Reconciling --> Observed: receipt 확보
  Reconciling --> Failed: 안전한 결론 불가
  Sampling --> Completed: final response
  Completed --> [*]
  Failed --> [*]
```

위 상태 전이도 한복판에 놓인 `Unknown`(확인 불가)은 설계 실수가 아니다. 요청 패킷은 상대 서버에 무사히 도착해 처리가 끝났는데 돌아오는 응답만 길에서 끊겼을 가능성을 정직하게 나타낸 칸이다. 만약 `Unknown`을 `Failed`(실패 확정)로 멋대로 바꾸고 앞뒤 안 가리는 재실행(`blind retry`)을 걸어 버리면, ReAct 루프에서 한 번만 하려던 행동이 바깥세상에서는 두 번의 중복 사고로 터질 수 있다.

## 2.2 왜 “생각”도 상태인가

“생각도 상태다”라는 말은 모델이 속으로 중얼거린 추론 문장(`chain-of-thought`)을 글자 하나 빠짐없이 데이터베이스에 영구 박제해야 한다는 뜻이 아니다. 여기서 말하는 상태란, 모델이 그 순간 어떤 선택지들을 눈앞에 펼쳐 놓고 있었으며 그 판단이 어느 시점의 문맥·도구 목록·권한 정책 버전 위에서 내려졌는지를 나중에 다시 맞추어 볼 수 있는 최소한의 기준 정보다. 직전 도구의 실행 결과가 다음 프롬프트에 덧붙는 순간, 모델의 다음 행동은 이전 행동에 영향을 받는다. 그래서 막연한 `reason → act → observe` 화살표 대신 아래처럼 세대 번호(`g`)가 명시된 함수 흐름으로 적는 편이 훨씬 정확하다.

```text
Step(g, input, toolset, policy) -> proposal
proposal + admission(current policy) -> attempt
attempt + receiver/result -> observation
observation + next context generation -> Step(g+1, ...)
```

현장에서 가장 자주 터지는 버그는 **모델이 행동을 제안했을 때의 옛날 권한을 실제 실행 순간까지 그대로 들고 가는 일**이다. 예를 들어 담당자가 화면에서 승인 버튼을 누르기를 10분 동안 기다리는 사이에, 다른 운영자가 대상 코드 브랜치를 잠그거나 보안 정책을 강화했다고 해 보자. 모델이 아까 만들어 둔 JSON 글자는 똑같더라도 지금 실행하면 전혀 다른 위험한 행동이 된다. 그렇기 때문에 바깥을 바꾸는 도구는 제안 당시의 문맥 세대(`proposal_generation`), 승인 버전(`approval_revision`), 대상의 현재 버전(`target_revision`)을 각각 적어 두었다가 실제로 도구를 쏘아 보내기(`dispatch`) 직전에 다시 대조해야 한다.

Codex의 고정 공개 커밋을 보면 `run_turn`이 이전 단계의 비동기 훅을 정리하고 필수 MCP 서버를 확정한 뒤, `StepContext`를 포착해 모델 호출을 출발시킨다. 즉 모델이 바라보는 세계는 두루뭉술한 채팅방 전체가 아니라 그 시점에 캡처된 단계 문맥이다. [Codex `run_turn`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L155-L255) 이 코드는 단계별 문맥을 책임지는 주인이 분명히 있음을 보여 준다. 다만 스냅샷을 찍은 뒤에도 바깥세상은 계속 움직이므로, 실행 직전의 재검증까지는 스냅샷 혼자서 보장해 주지 못한다.

## 2.3 도구 호출은 문법이 아니라 입장 절차다

모델이 빈칸 하나 틀리지 않은 완벽한 JSON 형식으로 도구 호출을 출력했더라도 곧장 실행기에 넘기면 위험하다. 최소한 도구 이름이 유효한지, 인자 자료형이 맞는지, 이번 차례에 허용된 도구 목록에 들어 있는지, 호출 주체와 테넌트 권한이 맞는지, 승인 범위를 벗어나지 않는지, 수정 대상 파일 버전이 그대로인지, 동시 실행 한도를 넘지 않는지를 차례로 검문해야 한다. 이 검문소는 언어 모델의 지능을 못 믿어서 두는 장치가 아니라, **권한을 허락할 결정권자가 애초에 모델이 아니기 때문에** 꼭 필요한 장치다.

Codex 코드를 따라가 보면, 스트림에서 넘어온 응답 항목을 실행 작업으로 띄우기 전에 라우터(`router`)가 먼저 세션, 대화 차례, 단계 문맥, 취소 토큰, 호출 번호(`call_id`), 도구 이름, 인자 꾸러미를 하나로 묶어 `ToolInvocation`을 조립한다. [Codex tool router](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/router.rs#L302-L387)

뒤이어 등록소(`registry`)가 목록에 없는 도구 이름이나 형식이 다른 인자를 퇴짜 놓고 실행 전 훅(`pre-tool hook`)을 돌린다. [Codex registry preflight](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/registry.rs#L493-L650)

이 두 함수의 분업 속에는 꼭 기억해야 할 설계 원칙이 들어 있다. **도구 설명서를 보여 준 것(`schema exposure`)은 실행을 허락한 것(`authorization`)이 아니다.** 식당 메뉴판에 주류 메뉴가 적혀 있어 손님이 이름을 읽고 주문할 수 있다고 해서, 신분증 확인 없이 곧장 술을 내주어도 된다는 뜻이 아닌 것과 같다. 모델에게 `delete_branch` 도구의 설명서를 보여 주는 일은 모델이 그 명령을 문법에 맞게 발음할 수 있게 해 줄 뿐이고, 실제 실행 허가는 등록소와 정책 문지기가 쥐고 있다. 거꾸로 권한이 있더라도 도구 설명서 버전이 어긋나면(`schema drift`) 모델이 엉뚱한 인자를 채워 보낼 수 있으므로, 문법 검사·권한 검사·대상 최신성 검사는 서로 독립된 세 개의 문지기로 서 있어야 한다.

| gate | owner | 입력 | 거부 시 모델에 보여 줄 것 | 거부 시 절대 하지 말 것 |
|---|---|---|---|---|
| 구조 gate | schema validator | name, JSON args | parse/validation error | 부분 JSON 실행 |
| 권한 gate | policy/approval | principal, scope, action | denial reason의 안전한 요약 | schema 노출을 승인으로 간주 |
| 최신성 gate | target owner | revision, lease/fence | stale-target error | 오래된 승인으로 commit |
| 효과 gate | receiver/ledger | idempotency/effect ID | receipt 또는 unknown | executor exit 0만 믿기 |

## 2.4 실습: 작고도 안전한 ReAct 원장

아래 의사 코드는 거창한 인공지능 모델을 흉내 내는 코드가 아니라, 각 상태를 누가 책임지는지 또렷이 드러내는 최소 실행기 뼈대다. 여기서 `call_id`는 사용자가 의도한 논리 행동 번호를, `attempt`는 몇 번째 전송 시도인지를, `effect_id`는 상대방 수신자와 맞춘 실제 외부 변화 번호를 뜻한다.

```python
# 의사 코드: authorize·record_prepare·observation은 경계의 소유자를 나타낸다.
def dispatch(proposal, state, receiver):
    assert proposal.context_generation == state.generation
    decision = authorize(state.principal, proposal.action, state.policy_revision)
    if not decision.allowed:
        return observation("rejected", proposal.call_id, decision.reason)

    key = f"{state.run_id}:{proposal.call_id}"
    record_prepare(key, state.policy_revision, proposal.target_revision)
    try:
        receipt = receiver.execute_once(key, proposal.payload)
    except TimeoutError:
        return observation("unknown", proposal.call_id, "query receiver before retry")
    record_commit(key, receipt.effect_id)
    return observation("observed", proposal.call_id, receipt.summary)
```

위 코드에서 `receiver.execute_once(key, ...)` 한 줄이 안전하게 작동하려면 상대방 수신자가 그 열쇠(`key`)를 장부에 적어 두고 같은 열쇠로 두 번째 요청이 오면 중복 실행을 막아 준다는 탄탄한 전제가 깔려 있어야 한다. 보내는 쪽에서 HTTP 헤더에 똑같은 문자열을 실어 보냈다는 사실만으로는 저절로 이루어지지 않는다. Jikji의 원격 도구 실행기가 `tenant_id`, `run_id`, `call_id`와 선택적 중복 방지 열쇠를 요청에 담아 보내는 것도 상대방이 같은 작업을 식별할 재료를 건네주는 출발점이다. [Jikji remote runner](https://github.com/jikji-labs/jikji/blob/d0cb4997e1882f9f5fc28b0b601ddf97317baf43/jikji/pkg/toolnode/remote_runner.go#L91-L100) 상대방 서버가 그 열쇠를 어느 저장소에 며칠 동안 보관하며 중복을 걸러 내는지는 수신자 구현과 고장 테스트로 끝까지 확인해야 한다.

## 2.5 관측값은 사실의 등급을 가져야 한다

흔히 ReAct 프롬프트 예제에서 보듯 `Observation: deployment completed`(관찰: 배포 완료됨)처럼 단정적인 한 줄 문자열만 모델에 넘기면 읽기는 편해도 사고를 부르기 쉽다. 안전한 관측값은 아래 JSON처럼 어디서 확인한 정보인지, 무엇은 아직 모르는지, 다음에 무엇을 하지 말아야 하는지까지 함께 꼬리표로 달아 준다.

```json
{
  "call_id": "notify-17",
  "attempt": 1,
  "disposition": "unknown",
  "evidence": "client timeout after dispatch",
  "next_action": "receiver status lookup required",
  "model_visible_summary": "알림 전송 결과를 확인하지 못했습니다. 재전송하지 마세요."
}
```

관측 메모를 만드는 주체와 실제 외부 효과를 확정하는 주체를 갈라놓으면, 언어 모델도 “아직 결과를 확인하지 못했습니다”라고 정직하게 답할 수 있고 복구 모듈도 무작정 재전송하는 대신 상태 조회 절차를 밟을 수 있다. 분산 추적 구간(`trace span`)은 이 일련의 사건들을 시간순으로 엮어 보는 데 큰 도움을 주지만 그 자체가 완료 영수증은 아니다. [W3C Trace Context](https://www.w3.org/TR/2021/REC-trace-context-1-20211123/) 표준과 OpenTelemetry의 에이전트 스팬 규약은 관측 기록의 형식을 통일해 줄 뿐, 외부 결제망이나 메신저 서버가 요청을 딱 한 번만 반영했다는 사실까지 증명해 주지는 않는다. [OpenTelemetry GenAI agent spans](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/)

## 2.6 고장 주입으로 루프의 거짓말을 찾는다

아무 장애도 없는 화창한 날의 정상 경로만 돌려 보면 어떤 허술한 ReAct 반복문도 완벽해 보인다. 아래 여섯 가지 고장 상황을 일부러 집어넣고 통과해야 비로소 믿을 만한 상태 기계라고 부를 수 있다.

| 주입 | 확인할 oracle | 올바른 다음 전이 | 금지된 결론 |
|---|---|---|---|
| tool JSON을 반만 수신 | validator error, handler start 없음 | rejected → next sampling | 파싱 가능한 조각을 실행 |
| approval 대기 중 cancel | dispatch event 없음 | terminal cancelled | 모든 branch가 없었다고 단정 |
| handler 뒤 network timeout | receiver receipt 부재 | unknown → reconcile | 실패이므로 안전한 replay |
| post-tool hook 거부 | handler complete + output blocked | execution과 visibility 분리 | 외부 효과도 rollback |
| stale target revision | revision mismatch | reject/replan | 오래된 proposal commit |
| stream EOF | `response.completed` 전 종료 기록 | retryable error 또는 failed | partial assistant text를 완료로 표시 |

앞서 1장에서도 보았듯 Codex 등록소의 실행 후 훅(`post-tool hook`) 주석은 결과 노출을 막는 일이 이미 끝나 버린 도구 실행까지 되돌리지는 못한다고 분명히 밝혀 둔다. [Codex registry postflight](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/registry.rs#L651-L773)

또한 병렬 취소 테스트는 실행 출발(`dispatch`) 전에 취소가 걸렸을 때와 처리기 완료 뒤에 취소가 걸렸을 때를 별개의 수명 주기로 검증한다. [Codex parallel cancellation tests](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/parallel.rs#L419-L675) 이 두 코드 좌표는 ‘취소’가 단일 스위치가 아니라 어느 순간에 도착했느냐에 따라 뜻이 달라지는 사건임을 보여 주는 직접 근거다.

### 2.6.1 이력 세 장을 손으로 판정하기

똑같은 논리 호출 번호(`logical call ID`) 하나를 놓고 종이 위에 세 가지 사건 이력을 직접 적어 보자. 첫째는 `제안됨 → 거절됨`, 둘째는 `제안됨 → 전송됨 → 영수증 도착`, 셋째는 `제안됨 → 전송됨 → 응답 시간 초과`다. 첫째 이력은 거절 사유를 참고해 새로운 제안을 다시 짤 수 있고, 둘째 이력은 영수증을 관측 결과로 합류시키며 끝난다. 반면 셋째 이력은 상대방 수신자의 처리 상태를 먼저 조회하기 전에는 절대 재전송 버튼을 누를 수 없어야 한다. 세 이력 모두 시도 번호(`attempt`)와 대상 버전(`target revision`)을 따로 적어 둔다.

이 연습에서 핵심 검사 기준은 로그 줄 수가 아니라 **사건의 선후 순서**다. 전송(`dispatch`)보다 먼저 찍힌 유령 영수증, 1차 시도의 뒤늦은 영수증을 2차 시도의 성공으로 잘못 갖다 붙이는 일, 시간 초과를 아무 확인 없이 곧장 실패 확정으로 바꾸는 일을 모두 ‘깨진 이력(`invalid history`)’으로 잡아내야 한다. 이 작은 손 판정표가 흔들리지 않아야 모델에게 보여 주는 자연어 관측문도 복구 엔진을 속이지 않는다.

## 2.7 복구와 비보장

ReAct 루프의 한 단계가 멈췄을 때는 종료 상태를 아래 네 가지로 분명히 갈라 말해야 한다.

| 표기 | 뜻 | 복구 원칙 |
|---|---|---|
| `rejected` | 실행 전 gate가 막음 | 이유를 관측값으로 넣고 재계획 |
| `failed` | 알고 있는 실패, 효과 미시작 또는 명시 실패 | retry policy 범위에서 재시도 가능 |
| `unknown` | 시작·commit 여부를 판정 못 함 | 조회·dedup·사람 승인 전 재시도 금지 |
| `committed` | receipt가 effect identity를 확인 | 모델에 결과 합류, 중복 호출 방지 |

세상의 모든 외부 도구를 데이터베이스 트랜잭션처럼 깔끔하게 되감을 수는 없다. 이미 발송된 안내 이메일, 카드 결제 승인, 고객 상담 티켓 생성, 운영 서버 배포는 문제가 생겼을 때 수습용 보상 작업(`compensation`)을 별도로 설계해야 한다. 보상 작업은 아까 한 행동을 마법처럼 지우는 지우개가 아니라, 새로운 권한 심사와 새로운 완료 영수증을 요구하는 **독립된 새 행동**이다. 취소(`cancel`)와 보상(`compensation`)이 서로 다른 말이라는 경고를 상태 표에 못 박아 두는 이유가 여기에 있다.

## 2.8 프레임워크 비교: loop의 표면과 책임의 깊이

| 구현 | 공개적으로 확인되는 ReAct 경계 | 여기서 주장하지 않는 것 |
|---|---|---|
| Codex | turn·captured context·stream item·router/registry·cancel test | 모든 remote tool의 exactly-once |
| Jikji | run/call identity를 포함한 remote request 경계 | receiver 저장소와 효과의 원자성 |
| pi-agent | active run·argument validation·abort propagation·ordered reduction | host persistence·외부 rollback |
| ReAct 논문 | reasoning/action/observation의 방법론 | runtime durability protocol |

특히 pi-agent 코드를 보면 모델 답변이 최대 토큰 길이 제한에 걸려 허리에서 잘린 경우, 덜 끝난 도구 호출을 억지로 실행하지 않고 즉시 실패로 막아 버리는 안전 울타리(`fence`)가 들어 있다. [pi-agent truncated tool fence](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L220-L240) JSON 괄호를 대충 닫아 문법만 복구할 수 있는 것(`parse-safe`)과 실제로 실행해도 안전한 것(`execute-safe`)은 전혀 다른 문제임을 일깨워 주는 명쾌한 구현 사례다.

## 2.9 현장 체크리스트

1. 방금 멈춘 `Act`는 모델 제안, 입장 허가, 실행 시도, 외부 효과 확정 가운데 정확히 어느 문턱까지 갔는가?
2. 논리 호출 번호(`logical call ID`)와 재시도 횟수(`attempt`)를 서로 다른 칸에 기록했는가?
3. 현재 정책·승인·대상 파일 버전을 도구를 실제로 출발시키기 직전에 다시 대조하는가?
4. 도구가 출력한 안내 문구가 아니라 수신자 영수증(`receipt`)으로 최종 반영 여부를 판정하는가?
5. 시간 초과를 `unknown`으로 남기고 상대방에게 처리 상태를 물어보는 조회 경로가 준비되어 있는가?
6. 모델에 넘기는 관측값(`observation`)에 정보의 출처·확인 시각·불확실성 여부가 함께 적혀 있는가?
7. 잘린 JSON, 철 지난 옛 제안, 실행 후 노출 거부, 전송 직후 강제 종료 고장을 직접 주입해 보았는가?
8. 관측용 추적 번호(`trace ID`)를 권한 증표나 중복 방지 열쇠로 돌려 쓰지 않았는가?

## 이 장의 원전 바로가기

1. [ReAct 논문](https://arxiv.org/abs/2210.03629v3)
2. [Codex turn entry](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L155-L255)
3. [Codex router](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/router.rs#L302-L387) · [registry](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/registry.rs#L493-L773)
4. [Jikji remote request boundary](https://github.com/jikji-labs/jikji/blob/d0cb4997e1882f9f5fc28b0b601ddf97317baf43/jikji/pkg/toolnode/remote_runner.go#L91-L100)
5. [pi-agent loop](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L220-L310)
