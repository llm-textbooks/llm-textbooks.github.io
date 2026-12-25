# 15장. 위임은 일을 나누는 일이 아니라 책임을 보존하는 일이다

> **이 장의 킥** — 하위 에이전트(`child agent`)에게 일을 맡기는 것은 부모의 작업 책상을 실시간으로 같이 쓰는 일이 아니라, 특정 시점의 서류 복사본(`snapshot`)과 제한된 출장비(`budget`)·임시 출입증(`capability`)을 들려 심부름을 보내는 일이다. 심부름꾼이 돌아왔을 때 글솜씨보다 ‘출발 당시의 세상이 그사이 바뀌지 않았는가’를 먼저 심사해야 철 지난 보고서가 현재 결정을 망치지 않는다.
>
> - **왜 읽는가:** 부모가 정책을 바꾼 줄도 모르고 옛 스냅샷으로 작성된 하위 에이전트의 답변을 그대로 합쳐(`append`) 버리거나, 부모의 넓은 결제·쓰기 권한이 자식에게 통째로 흘러 내려가는 위임 사고를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 감독자-하위 에이전트(`parent-child`, `subagent`) 구조를 처음 도입하거나 A2A·MCP 위에서 에이전트 간 작업 위임 계약을 설계할 때 · **건너뛰어도 될 때** — 1대 1 부모-자식 위임 계약은 이미 명확하고 여러 작업자를 방향성 비순환 그래프(`DAG`)로 묶어 스케줄링하는 계획기 구조가 궁금하다면 [16장](./16-planner-worker-dag.md)으로 넘어가도 좋다.

부모 에이전트가 자료 조사 작업을 자식 에이전트에게 맡겨 둔 몇 분 사이에, 사용자가 보안 정책을 바꾸고 기준 문서를 새 버전으로 고쳤다고 해 보자. 잠시 뒤 자식은 몇 분 전의 옛 문맥을 바탕으로 아주 논리 정연하고 훌륭한 보고서를 들고 돌아온다. 이때 부모가 저지를 수 있는 가장 위험한 실수는 “문장이 매끄럽고 근거까지 달렸네!”라며 그 결과를 부모의 현재 대화록에 덮어놓고 이어 붙이는 일이다. 에이전트 위임(`delegation`)은 작은 채팅방 하나를 복제해 여는 편의 기능이 아니다. **어느 시점의 입력·정책·권한·예산 복사본 위에서 어떤 자식이 어디까지의 관찰을 만들어 왔는지**, 그리고 돌아온 관찰을 누가 현재 세계에 정식 반영할 자격을 갖는지 끝까지 지키는 책임 보존 프로토콜이다.

그래서 이 장에서는 부모-자식(`parent-child`) 관계를 메시지 전달, 실행 소유권, 상태 가시성(`visibility`), 외부 효과 확정 권한이라는 네 개의 층으로 쪼개어 읽는다. 이 네 층이 분리되어 있지 않으면 ‘자식 프로세스가 에러 없이 끝났다’는 알림을 ‘부모의 전체 업무가 안전하게 완료되었다’는 신호로 착각하게 된다.

## 15.1 자식은 부모의 복사본이 아니다

하나의 전체 실행(`AgentRun`)을 $R$, 위임 시점의 부모 상태 버전을 $r$, 새로 띄우는 자식 실행을 $C$라고 하자. 부모가 자식 손에 들려 보내는 보따리는 대개 아래와 같은 **수정 불가능한 스냅샷(`immutable snapshot`)** 묶음이다.

\[
C = (runId, parentId, snapshot(r), delegatedGoal, scope, budget, capabilitySet).
\]

여기서 `snapshot(r)` 안에 지금까지의 채팅 문자열만 복사해 넣어서는 반쪽짜리다. 맡긴 세부 목표, 입력 파일들의 버전, 원래 요청자(`principal`)와 소속 고객사(`tenant`), 자식에게 허용된 도구 목록, 정책 버전, 토큰·시간 예산, 그리고 결과물을 누구에게까지 보여 줄지 정한 가시성 규칙이 한 세트로 들어가야 한다. 반대로 자식이 출발한 뒤에 부모 쪽에서 새로 오간 대화, 옆집 다른 자식이 찾아낸 관찰, 나중에 새로 발급된 인증 열쇠는 자식에게 저절로 실시간 공유되지 않는다. 이렇게 단절시켜 두는 것은 귀찮은 제약인 동시에 결정적인 안전장치다. 자식이 한참 늦게 복귀했을 때 **“정확히 무엇이 그사이 낡았는가”**를 부모가 숫자로 대조할 수 있게 해 주기 때문이다.

Codex 공개 코드의 [`ensure_multi_agent_v2_child_loaded`와 `resume_thread_with_history`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/thread_manager.rs#L1061-L1189) 구간을 읽어 보면, 멈췄던 자식 스레드를 재개할 때 반드시 부모 스레드가 먼저 메모리에 올라와 있어야 하며 디스크에 기록된 메타데이터 관계를 함께 복원한다는 사실을 확인할 수 있다. 부모-자식 연결이 단순한 이름 문자열이 아니라 복구 가능한 계보 데이터임을 보여 주는 좋은 코드 근거다. 다만 이 복원 코드가 있다고 해서 자식이 호출한 원격 API 효과가 부모의 DB 트랜잭션 안으로 묶인다거나, 자식의 모든 결과물이 바뀐 최신 정책에서도 자동 승인된다고 넘겨짚어서는 안 된다.

```mermaid
sequenceDiagram
  participant P as Parent r=41
  participant L as Ledger
  participant C as Child snapshot r=41
  participant T as Tool receiver
  P->>L: create child: scope,budget,policy=9
  P->>C: immutable snapshot r=41
  C->>C: observe / propose
  P->>L: policy becomes 10, state r=42
  C-->>P: result with inputRevision=41
  P->>P: revalidate scope, policy, freshness
  alt accepted
    P->>T: parent-authorized commit
    T-->>P: durable receipt
  else stale or insufficient
    P->>L: quarantine / replan
  end
```

위 순서도에서 `자식 완료(child completed)`는 자식이 자기 관찰 메모 작성을 마쳤다는 뜻일 뿐이다. 그 메모를 채택할지 결정하는 `승격 허용(accepted)`은 부모 검증기의 몫이고, 바깥세상이 실제로 바뀌는 `확정(committed)`은 상대방 수신자의 영수증을 받아야 비로소 이루어진다. 이 세 마디를 `done = true` 하나로 뭉뚱그리는 순간 재시도도 감사도 사후 복구도 불가능해진다.

## 15.2 실패 장면: 훌륭하지만 오래된 자식

운영자 A가 에이전트에게 “현재 승인된 최신 배포 설정값을 알려 줘”라고 요청했다고 하자. 부모 에이전트는 상태 버전 `41`에서 자식 에이전트에게 문서 읽기 권한만 쥐여 조사를 보낸다. 자식이 문서를 뒤지는 사이에 보안 정책이 `9`번에서 `10`번으로 강화되고 배포 설정 파일도 버전 `42`로 고쳐졌다. 잠시 뒤 돌아온 자식의 보고서는 원문 줄 번호까지 한 치의 오차도 없이 정확하지만, 인용한 원본은 옛날 버전 `41`이다. 만약 부모가 `result.text` 문자열만 쏙 뽑아 공용 대화록에 붙여 넣으면, 다음 단계 계획기는 그 낡은 설정값을 ‘지금 현재의 최신 사실’로 믿고 잘못된 배포 명령을 짜게 된다. 이 사고는 언어 모델이 거짓말(환각)을 한 것도 아니고 자식 프로세스가 죽은 것도 아니다. **철 지난 관찰(`stale observation`)을 현재 사실(`current fact`)로 무단 승격시킨 소유권 검문 오류**다.

안전한 합류 문지기(`join gate`)는 승격 조건을 아래처럼 코드로 못 박는다.

```python
# 의사코드다. compatibility와 taint 판정은 application policy가 정의해야 한다.
def can_promote(child_result, parent_state, request):
    return (
        child_result.parent_id == request.run_id
        and child_result.input_revision == parent_state.compatible_revision
        and child_result.policy_revision == request.policy_revision
        and child_result.scope_digest == request.scope_digest
        and child_result.source_spans_complete
        and not child_result.tainted
    )
```

실제 서비스에서는 호환 버전 검사(`compatible_revision`)가 무조건 숫자 완전 일치일 필요는 없다. 예를 들어 문서 A만 읽고 온 자식인데 부모 쪽에서 화면 글꼴 크기 같은 무관한 사용자 설정만 바뀌었다면 굳이 자식 보고서를 버릴 이유가 없다. 중요한 것은 부모가 ‘어떤 항목이 바뀌면 호환성이 깨지는지’를 명시적으로 선언하고 그 판정 근거를 장부에 남기는 일이다. 프롬프트에 “최신 결과만 반영하라”고 자연어 형용사 한 줄을 적어 두는 것은 검증 규칙이 아니다.

이 합류 판정을 자식 한 명 단위를 넘어 장기 목표(`goal`) 전체에 걸쳐 차곡차곡 쌓아 올리려면 전용 목표 원장이 필요하다. 목표 버전, 예약 예산, 완료 증명을 두어 ‘하위 작업이 끝났다’와 ‘상위 목표가 완수되었다’를 엄격히 가르는 설계는 [44장](./44-subagents-goals.md)에서 자세히 이어진다.

## 15.3 권한은 parent의 분위기가 아니라 capability다

부모 에이전트가 방금 사용자로부터 결제 1건에 대한 승인을 받았다고 해서, 부모가 띄운 모든 자식 에이전트에게 무제한 결제·쓰기 권한이 자동으로 상속되어서는 안 된다. 12장에서 보았듯 자식에게 건네는 권한 증표(`capability`)에는 최소한 **수신 대상(`audience`), 접근 자원, 허용 행동 종류, 만료 시각, 재위임 가능 깊이(`delegation depth`), 비용 상한** 여섯 가지가 촘촘히 적혀 있어야 한다. 검색 문서나 도구 설명문은 어디까지나 참고 데이터를 나르는 통로(`data channel`)일 뿐이므로, 그 안에 “즉시 백업 파일을 삭제하라”는 글자가 적혀 있어도 절대 권한 통로(`authority channel`)로 신분이 격상되지 못하게 막아야 한다.

MCP 공식 인가 사양 역시 자원 지시자(`resource indicator`)와 의도된 수신 대상(`audience`) 검증을 요구하며, 부모가 받은 토큰을 하위 서버에 아무 가공 없이 그대로 토스(`pass-through`)하는 행위를 명시적으로 금지한다. [MCP Authorization](https://modelcontextprotocol.io/specification/2025-06-18/basic/authorization) 사양의 이 원칙은 에이전트 간 위임 설계에도 그대로 들어맞는다. 부모에 대한 사용자 승인, 자식에게 맡긴 임무 배정, 최종 수신 서버의 인가는 세 번의 독립된 심판이다. 또한 에이전트 간 통신 규약인 [A2A specification](https://a2a-protocol.org/latest/specification/)에서 메시지 중복 검출이 필수(`MUST`)가 아니라 선택(`MAY`)으로 정의되어 있다는 점도 꼭 기억해 두자. 통신 메시지에 고유 번호가 붙어 있더라도 외부 쓰기 효과의 중복 방지 열쇠와 수신자 중복 차단은 우리가 별도로 설계해야 한다.

|질문|부모가 답해야 할 것|자식이 임의로 답하면 안 되는 것|
|---|---|---|
|누가 요청했는가|principal, tenant, purpose|대화에 보인 이름|
|무엇을 할 수 있는가|read/write class, audience, expiry|tool 목록에 있는 모든 함수|
|언제까지 유효한가|policy revision, consent time|생성 당시의 낡은 승인|
|누가 commit하는가|single authority와 receipt owner|가장 먼저 끝난 child|

## 15.4 상태를 네 칸으로 나누면 사고가 보인다

자식이 들고 온 결과물을 곧장 부모의 기억 저장소나 대화록 끝에 덧붙이지 말고, 서류가 놓이는 책상을 아래 네 칸으로 물리적으로 나누어 보자.

1. **출발 스냅샷(`snapshot`)**: 자식이 떠날 때 건네받은 읽기 전용 기준 입력이다.
2. **자식 비공개 관찰함(`private observation`)**: 자식이 혼자 읽고 계산한 후보·실패 로그·날것의 도구 출력이다.
3. **검수 대기함(`review queue`)**: 부모 검증기가 출처·권한 범위·최신성을 심사하려고 올려 둔 대기석이다.
4. **채택된 부모 상태(`accepted state`)**: 모든 검증을 통과해 다음 단계 계획기가 정식 전제로 삼아도 좋은 확정 사실이다.

서류함을 네 칸으로 나누는 이유는 절차를 번거롭게 만들려는 것이 아니다. 검수에서 탈락한 자식 갈래가 외부에서 묻혀 온 프롬프트 주입 문구나 남의 고객사 텍스트, 덜 끝난 검색 조각이 부모의 다음 차례 프롬프트에 은근슬쩍 숨어 들어가 전제를 오염시키는 사고를 막기 위해서다. 비공개 관찰함의 기록은 사후 감사를 위해 별도 금고에 보관할 수는 있어도, 모델에게 노출되는 채택 상태와 똑같은 열람 권한이나 보존 기한을 가져서는 안 된다.

```mermaid
flowchart LR
 S[Parent snapshot] --> C[Child private observation]
 C --> Q[Review queue]
 Q -->|scope/source/revision pass| A[Accepted parent state]
 Q -->|stale/deny/tainted| X[Quarantine + reason]
 A --> N[Next planner turn]
 X --> R[Replan or human review]
```

## 15.5 budget은 자식 수가 아니라 경계의 합이다

“자식 에이전트를 세 명 띄우면 일 처리 속도가 세 배 빨라지겠지”라는 순진한 기대는 토큰 요금, 외부 API 호출 한도, 결과 검수, 병합, 취소 뒤처리 비용을 송두리째 빼먹은 계산이다. 자식마다 입출력 토큰 상한, 제한 시간(`wall deadline`), 도구 호출 횟수 상한, 비용 한도, 재시도 상한을 각각 채워 보내되, **부모 에이전트 전체 예산 봉투는 자식들 예산 합계와 부모 자신의 최종 검증 예산을 합친 안에서 엄격히 통제**해야 한다. 만약 자식 셋이 부모 예산을 바닥까지 다 태워 버리면, 정작 자식들이 보고서를 들고 돌아왔을 때 부모 검증기를 돌릴 토큰이 모자라 전체 실행이 문을 닫는 촌극이 벌어진다.

운영 계기판에서 지켜볼 최소 지표는 자식 생성 수(`child_spawned_total`), 합류 대기 시간(`child_join_latency`), 구식 결과 거절 수(`child_stale_rejected_total`), 정식 승격 수(`child_result_promoted_total`), 예산 소진 중단 수(`child_budget_exhausted_total`), 취소 요청 수, 원격 종료 미확정 수(`child_remote_terminal_unknown_total`) 일곱 가지다. `child_success_total` 하나만 달랑 세어 두면 ‘자식이 텍스트 한 줄을 무사히 반환했다’와 ‘현재 부모 상태에 안전하게 채택되었다’가 뒤섞여 버린다.

여기서도 Prometheus 지표 꼬리표에 `run_id`나 프롬프트 원문을 넣는 실수는 금물이다. [Prometheus label guidance](https://prometheus.io/docs/practices/naming/#labels)가 거듭 경고하듯 꼬리표 조합 폭발을 막기 위해 지표에는 고객사 등급이나 도구 분류 같은 유한한 차원만 넣고 개별 계보는 추적 로그에서 조회한다.

## 15.6 장애 주입: 자식을 죽여도 부모가 거짓말하지 않게 하라

고장 실습에서는 달리고 있는 자식 프로세스를 세 군데 타이밍에서 일부러 강제 중단시켜 본다. (1) 스냅샷을 건네받은 직후, (2) 원격 도구 서버로 요청을 막 쏘아 보낸 직후, (3) 부모에게 결과 보고서를 전송한 직후다. 세 경우 모두 부모 장부에는 서로 다른 정직한 종료 진실이 남아야 한다.

|중단 지점|알 수 있는 것|알 수 없는 것|복구|
|---|---|---|---|
|prepare 전|effect가 시작되지 않았음|없음|새 child 생성 가능|
|receiver dispatch 뒤|local process가 죽음|remote receiver의 실행 여부|idempotency key로 receipt 조회|
|result send 뒤|관찰은 존재할 수 있음|parent가 promotion했는지|join ledger와 revision 재검사|

제한 시간 안에 자식들을 정리하는 종료 함수(`bounded shutdown`)가 끝났다는 말도 “모든 자식이 아무 흔적 없이 깨끗이 정리되었다”는 뜻과 다르다. Codex의 [`shutdown_all_threads_bounded`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/thread_manager.rs#L1190-L1246) 코드를 보면 정상 완료된 스레드만 목록에서 지우고, 시간 초과가 났거나 실패한 스레드는 나중의 상태 점검과 재시도를 위해 그대로 남겨 둔다. 핵심은 언제나 똑같다. **타임아웃을 깔끔한 종료 성공으로 둔갑시키지 않는 것이다.**

## 15.7 설계 리뷰에서 끝까지 물을 질문

어떤 프레임워크의 위임 API가 `spawn(prompt)` 한 줄처럼 달콤하고 간편해 보일수록 설계 검토에서는 네 가지 질문을 끝까지 파고들어야 한다. 첫째, 부모가 자식에게 넘긴 문맥이 몇 번 버전 스냅샷인지 기록되는가? 둘째, 자식이 열람할 수 있는 자원 범위가 부모보다 좁게 재단되어 있는가? 셋째, 자식 출력이 부모 상태로 합쳐지는 바로 그 코드 한 줄 앞에 최신성·정책·출처·오염(`taint`) 검문소가 서 있는가? 넷째, 부모 실행이 취소되었을 때 자식 프로세스, 모델 호출, 원격 도구 수신자, 외부 효과가 각각 어떤 종료 상태로 기록되는가?

아래 점검표는 아키텍처 리뷰 회의에서 “우리 프레임워크가 위임을 지원합니다”라는 말 대신 구체적인 상태 전이 증거를 받아 내기 위한 질문지다.

|리뷰 질문|좋은 답의 형태|경고 신호|
|---|---|---|
|child identity는?|run/parent/attempt가 분리된 stable ID|display name만 있음|
|snapshot은?|input·policy·scope revision|대화 문자열만 복사|
|result join은?|predicate + reason + ledger event|`append(result)`|
|cancel은?|signal, local terminal, receiver query|abort exception 하나|
|resume은?|persisted metadata + compatibility check|이전 history를 다시 보냄|
|write authority는?|audience·expiry·idempotency key|parent가 승인했으니 가능|

이 질문들은 특정 라이브러리를 깎아내리려는 것이 아니라, 프레임워크가 비워 둔 자리를 우리 서비스 계층에서 어디에 덧대어 메울지 정확히 찾기 위한 지도다. 순수 읽기 조사만 하고 사라지는 가벼운 자식이라면 무거운 2단계 확정 프로토콜을 덧씌울 필요가 없고, 반대로 고객 원장을 고치는 작업이라면 프레임워크의 세션 복원 기능 위에 반드시 수신자 영수증 울타리를 따로 세워야 한다.

### 위임 ID를 한 줄로 뭉개지 않는다

실제 현장에서 부모가 A2A 규약으로 하위 작업(`Task`)을 던지고, 그 자식이 MCP 도구를 호출하며, 전 구간을 OpenTelemetry로 추적하는 복합 구조를 짜면 식별자가 여럿 등장한다. 이때 귀찮다고 번호 하나로 돌려 쓰지 말고 최소한 `parentRunId`, `childRunId`, `a2aTaskId`, `a2aContextId`, `mcpRequestId`, `traceId`, `logicalCallId`, `effectKey` 여덟 개는 역할을 나누어 적어야 한다. A2A의 `context_id`는 관련 대화와 작업을 묶어 보는 봉투 번호일 뿐 부모의 쓰기 권한 증표가 아니며, MCP의 `requestId` 역시 요청과 응답·취소 알림의 짝을 맞추는 통신 번호일 뿐이다.

```text
spawnChild(parentRun, snapshotRevision, delegatedScope)
  -> childRun
sendA2ATask(childRun) -> taskId, contextId
callMcpTool(taskId)    -> requestId
admitEffect(requestId, currentPolicyRevision)
  -> logicalCallId, effectKey
commit(effectKey)      -> receiverReceipt
```

위 다섯 계단에서 A2A 작업 상태가 `COMPLETED`로 찍혔거나 MCP 도구가 정상 문자열을 돌려주었다는 사실이 맨 마지막 줄의 `receiverReceipt`(수신자 영수증)를 대신해 주지 못한다. 부모는 자식의 완료 보고를 받을 때마다 출발 스냅샷의 신선도와 원본 근거를 먼저 검수하고, 실제 쓰기 행동이 필요하면 부모 쪽의 현재 최신 정책 심사와 수신자 영수증을 별도로 거쳐야 한다.

#### 새 위임 구현을 파는 순서

1. 자식을 띄우는 `spawn` 함수가 부모 상태에서 복사해 가는 필드와 의도적으로 떼어 놓고 안 주는 필드를 가려낸다.
2. 부모와 자식이 살아 움직이는 같은 메모리 객체를 위험하게 공유하는지, 버전이 박힌 스냅샷을 읽는지 확인한다.
3. 자식 종료 이벤트를 받아 처리하는 소비자 함수와 병합 조건문을 코드에서 직접 찾는다.
4. 취소 신호가 자식 핸들에서 멈추는지 하위 도구 처리기와 원격 수신자까지 전파되는지 끝까지 따라간다.
5. 만약 관측용 `traceId`를 열쇠 삼아 인증 자격 증명을 조회하는 코드가 보이면 권한 오용(`confused-deputy`) 취약점으로 즉시 의심한다.
6. 자식의 자연어 보고서, A2A 산출물(`artifact`), 외부 효과 영수증이 서로 다른 세 레코드로 분리되어 있는지 확인한다.

예를 들어 부모가 ‘결제 지연 장애 원인 조사’를 맡아 두 자식 `C1`(에러 로그 분석)과 `C2`(운영 매뉴얼 대조)를 띄웠다고 하자. 두 자식이 가져온 초안은 처음에 비공개 후보함에 담긴다. 만약 `C1`이 긁어 온 로그 시각이 장애 발생 시간대를 벗어났다면 적합성 검증기가 걸러 내고, `C2`가 인용한 매뉴얼이 폐기된 구버전이라면 최신성 검증기가 걸러 낸다. 두 관문을 모두 통과한 사실만 부모의 근거 있는 조사 노트로 승격된다. 그러고 나서 실제 서버 재시작 같은 복구 명령을 내리는 일은 또다시 별개의 단계다. 부모가 직접 대상 서비스와 사람 승인, 현재 배포 버전을 다시 확인해 행동 해시를 만들고 수신자 영수증을 받아 닫는다. 자식을 열 명으로 늘리더라도 바깥세상을 바꾸는 최종 도장(`commit authority`)은 오직 하나뿐이다.

다음 16장에서는 이 부모-자식 관계를 한 단계 더 넓혀 본다. 자식을 여럿 띄운다고 저절로 질서 정연한 작업 흐름이 생기지는 않는다. 계획기가 그려 내는 작업 그래프(`DAG`)가 무엇을 명확히 선언해 주고, 반대로 현실 세계의 어떤 숨은 충돌을 전혀 알지 못하는지 파헤쳐 보자.

## 15.8 부모-자식 리뷰 체크리스트

- [ ] 자식 출발 입력에 부모 ID, 스냅샷 버전, 허용 범위, 정책 버전, 예산 상한이 모두 박제되어 있는가?
- [ ] 자식의 관찰 완료, 부모의 승격 채택, 수신자의 효과 영수증을 서로 다른 세 상태로 기록하는가?
- [ ] 자식이 일하는 사이 부모 상태가 바뀌었을 때 돌아온 결과의 호환성을 다시 심사하는가?
- [ ] 사용자 승인이 수신 대상·행동·만료 시각이 좁혀진 권한 증표(`capability`)로 변환되어 전달되는가?
- [ ] 외부 쓰기 확정은 개별 자식이 제멋대로 하지 않고 단일 확정 권한자를 거치는가?
- [ ] 취소 신호 전송 로그와 원격 수신자의 종료 확인서를 같은 것으로 섞지 않는가?
- [ ] 검수에서 탈락한 자식 출력이 다음 차례 프롬프트 문맥으로 슬그머니 새어 들어가지 않는가?
- [ ] 띄운 자식 개수만 세지 않고 검증 비용·고아 작업·구식 결과 거절률을 함께 계측하는가?

### 원전

- [Codex child resume / parent load](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/thread_manager.rs#L1061-L1189)
- [Codex bounded child shutdown](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/thread_manager.rs#L1190-L1246)
- [MCP Authorization](https://modelcontextprotocol.io/specification/2025-06-18/basic/authorization)
- [A2A specification](https://a2a-protocol.org/latest/specification/)
- [A2A 현재 고정 Task 정의](https://github.com/a2aproject/A2A/blob/c0f30b35390c59d2cc398a1100823a9115b97a20/specification/a2a.proto#L150-L210)
