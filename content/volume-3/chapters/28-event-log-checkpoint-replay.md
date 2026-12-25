# 28장. event log·checkpoint·replay: 기록이 있다고 재현되는 것은 아니다

> **이 장의 킥** — 재생(`replay`)은 언어 모델과 외부 API를 다시 불러 비슷한 답을 뽑아 보는 주사위 굴리기가 아니라, 녹화된 기보를 다시 놓듯 고정된 이벤트와 합산기(`reducer`)만으로 당시 내부 지식의 경계를 100% 똑같이 복원하는 계산이다.
>
> - **왜 읽는가:** 텍스트 로그는 수만 줄 남겼는데 정작 사고 당시 어느 정책 버전에서 왜 도구가 실행됐는지 재현하지 못하거나, 복구 재생을 돌렸다가 실제 송금 API가 한 번 더 발사되는 대형 사고를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 이벤트 로그·체크포인트·영수증 저장소의 역할 분담, 스키마 진화 원칙, 외부 네트워크를 막은 정기 재생 훈련(`replay drill`) 설계가 필요할 때 정독한다 · **건너뛰어도 될 때** — 단일 런타임의 상태 재생은 익숙하고 여러 외부 서비스에 걸친 분산 트랜잭션과 보상 취소(`saga`)가 당장 급하다면 [29장](./29-outbox-inbox-saga.md)으로 넘어가도 좋다.

“로그를 다 남겨 두었으니 언제든 똑같이 재현할 수 있다”는 말은 현장에서 대개 반만 맞거나 아예 틀린다. 터미널 표준 출력(`stdout`)에 모델이 뱉어 낸 문장이 찍혀 있고 분산 추적기(`trace`)에 실행 구간(`span`)이 남아 있어도, 정작 중요한 단서들은 빠져 있기 일쑤다. 당시 몇 번 버전의 보안 정책에서 어떤 도구 제안서가 통과되었는지, 도구 실행 결과가 문맥에 합쳐지기 직전에 서버가 죽었는지, 아니면 상대방 시스템(`receiver`)이 이미 송금이나 배포를 확정(`commit`)했는지는 일반 텍스트 로그만으로 알 수 없다. 사건 기록장(`event log`), 중간 책갈피(`checkpoint`), 상태 재생(`replay`)은 각각 맡은 임무가 다르다. 이 장은 세 가지 기록 도구의 경계를 정확히 맞물리게 설계하는 법을 다룬다.

## 28.1 세 저장물의 역할

은행 통장을 관리하는 방식에 비유해 보면 세 저장물의 역할이 한눈에 구분된다. 통장에 찍힌 입출금 내역 한 줄 한 줄을 지우지 않고 끝없이 아래로만 덧붙여 적는 장부가 **추가 전용 이벤트 로그(`append-only event log`)**다. 매달 말일마다 지금까지의 잔액 합계를 따로 적어 두어 다음 달 계산을 첫 거래부터 다시 더하지 않게 해 주는 중간 합계표가 **체크포인트(`checkpoint`)**다. 그리고 타행 송금을 보냈을 때 상대 은행에서 발급해 준 이체 확인증이 **결과물 및 영수증 저장소(`artifact/receipt store`)**다.

|저장물|주 질문|필수 identity|실패하면 잃는 것|
|---|---|---|---|
|append-only event log|무슨 일이 어떤 순서로 관측됐나|event ID, run/work ID, ordinal|감사·원인 분석|
|checkpoint|어디서 재개할 수 있나|state revision, schema version|진행 중 계산|
|artifact/receipt store|무엇이 실제로 보이거나 commit됐나|digest, locator, receiver ID|근거·effect reconciliation|

만약 이벤트 로그를 데이터베이스의 한 행(`row`)을 계속 덮어쓰는 방식(`mutable row`)으로 구현하면 최신 상태는 빨리 읽을 수 있지만, 그 자리에 오기까지 `질문(Asked) → 거절(Denied) → 재질문(Reasked)`을 거쳤다는 중요한 역사는 흔적도 없이 사라진다. 반대로 모든 이벤트를 빠짐없이 저장해 두었더라도, 이벤트를 읽어 상태를 계산하는 상태 합산기(`reducer`) 안에 난수나 현재 시각이 섞여 있거나 재생 도중에 외부 API를 새로 호출해 버리면 똑같은 상태에 다시 도달할 수 없다. 이벤트 로그는 변하지 않는 역사이고, 체크포인트는 빠른 재개를 위한 책갈피이며, 영수증은 바깥 세상의 사실을 붙잡아 두는 독립된 닻이다.

```mermaid
flowchart LR
  E[append-only events] --> R[deterministic reducer]
  R --> S[current state]
  S --> C[checkpoint generation n]
  C --> W[resume worker]
  W --> E
  E --> A[raw artifacts / digests]
  A --> Q[receiver status query]
  Q --> R
```

## 28.2 event는 이름보다 ownership이 중요하다

초보적인 설계에서는 `tool_completed`(도구 완료)라는 뭉뚱그린 이벤트 하나에 실행 프로세스의 종료 코드, 모델에게 보여 줄 요약 결과, 그리고 외부 수신자의 커밋 영수증을 한꺼번에 쑤셔 넣는다. 이렇게 하면 각 사실을 누가 책임지고 관측했는지(`ownership`)가 사라진다. 대신 사실의 주인이 누구인지 드러나도록 이벤트를 잘게 쪼개야 한다.

```text
ProposalCreated(action_digest, context_revision)
PolicyDecided(decision_id, policy_revision, disposition)
EffectPrepared(logical_call_id, idempotency_key)
AttemptObserved(attempt_id, transport_outcome)
ReceiptObserved(receiver_id, effect_id, receipt_digest)
StateReduced(previous_revision, next_revision, reducer_revision)
CheckpointWritten(generation, state_digest)
```

이 목록을 찬찬히 읽어 보자. 네트워크 시도 결과인 `AttemptObserved(timeout)`는 영수증이 아니다. 우리 쪽 상태 합산기가 상태를 갱신했다는 `StateReduced(committed)` 역시 상대방 데이터베이스가 준 영수증을 직접 확인한 것이 아니라면 영수증이 될 수 없다. 이렇게 주인을 갈라놓아야 관측 수집 서버가 잠시 과부하로 추적 로그를 흘렸을 때도 추적 성공과 실제 외부 효과 성공을 헷갈리지 않을 수 있다.

## 28.3 order에는 세 종류가 있다

여러 서버에 흩어져 돌아가는 분산 런타임에서는 흔히 벽시계 시각(`timestamp`) 하나로 모든 사건을 줄 세우려 한다. 하지만 컴퓨터마다 시계가 미세하게 어긋나 있고(`clock skew`), 메시지 대기열은 순서를 뒤섞기도 하며, 로그 전송기는 묶음(`batch`)을 재전송하기도 한다. 따라서 최소한 세 가지 종류의 ‘순서’를 구분해 써야 한다.

|순서|예|쓸 수 있는 판정|
|---|---|---|
|local ordinal|한 reducer 안의 `event_no`|state transition 순서|
|causal relation|prepare가 attempt의 parent|어느 일이 다른 일을 가능케 했는가|
|wall time|receiver committed_at|SLO·incident timeline|

벽시계 시각(`wall time`)이 0.05초 늦게 찍혔다고 해서 인과관계상 뒤에 일어난 사건이라고 단정할 수는 없다. 반대로 한 줄기 논리 호출 안에서 순번(`local ordinal`)이 `1, 2, 4`처럼 3번이 이빨 빠진 듯 비어 있다면 전송 유실이나 기록기 버그가 분명하다는 강력한 신호다. 고유한 이벤트 번호(`idempotent event ID`), 생산자 일련번호, 영구 저장 확인 응답을 갖추어야 상태 재생기가 중복 도착한 이벤트를 하나로 합칠 수 있다. 또한 원본 장부에 덧붙이기(`append`)가 성공한 것과 그 뒤편의 검색·통계 화면(`downstream projector`) 갱신이 끝난 것도 별개의 지표로 나누어 보아야 한다.

## 28.4 replay는 모델을 다시 부르는 일이 아니다

‘재생(`replay`)’이라는 단어 아래에는 성격이 완전히 다른 두 작업이 섞여 쓰인다. 첫째는 **상태 재생(`state replay`)**으로, 이미 녹화된 이벤트 목록과 당시의 상태 합산기 버전(`reducer revision`)만을 사용해 특정 시점의 내부 상태를 한 치의 오차 없이 다시 계산해 내는 일이다. 둘째는 **행동 재실행(`behavior replay`)**으로, 똑같은 입력 프롬프트를 주고 언어 모델과 도구를 실제로 다시 호출해 비슷한 결과가 나오는지 살펴보는 실험이다. 바둑에 비유하면, 이미 둔 대국의 기보를 첫 수부터 그대로 다시 놓아 보며 57수 직후의 반상 모양을 정확히 복원하는 일이 `state replay`이고, 두 대국자를 다시 마주 앉혀 놓고 처음부터 새로 바둑을 두게 하는 일이 `behavior replay`다. 새로 바둑을 두면 모델 버전, 샘플링 난수, 외부 서버 응답, 시시각각 바뀌는 검색 결과 때문에 대개 똑같은 기보가 나오지 않는다. 이 행동 재실행을 감사 복구(`audit recovery`)라고 부르면 큰일 나는 이유다.

```text
state_replay(events, reducer_rev, checkpoint):
  assert event digests and schema are valid
  state = load(checkpoint)
  for event in events.after(checkpoint.ordinal):
      state = reduce(state, event)
  return state
```

이 상태 합산기(`reduce`)가 언제 돌려도 100% 똑같은 답을 내는 결정론적(`deterministic`) 함수가 되려면, 판단에 필요한 모든 재료가 이미 이벤트 안에 박제되어 있어야 한다. 예를 들어 과거 사건을 재생할 때 “이 작업이 허용되는가?”를 **오늘의 정책 엔진**에 다시 물어보지 않는다. 그날 기록된 `PolicyDecided` 이벤트와 당시 정책 버전을 그대로 읽는다. 도구 실행 결과 역시 실제 외부 도구를 다시 두드리지 않고, 결과물 지문(`artifact digest`)이 가리키는 변조 불가능한 당시 저장본을 읽어 온다. 만약 보관 기간이 지나 그 결과물 파일이 사라졌다면 빈 문자열(`""`) 같은 기본값을 임의로 채워 넣지 말고, **증거 불충분(`incomplete_evidence`)**으로 재생을 정직하게 멈춰야 한다.

## 28.5 checkpoint의 일관성 경계

체크포인트는 이벤트 로그의 특정 앞부분(`prefix`)과 톱니바퀴처럼 정확히 맞물려야 한다. 예를 들어 42세대 체크포인트(`generation=42`)를 저장할 때는 몇 번 순번 이벤트까지 합산했는지(`last_event_ordinal`), 완성된 상태의 해시 지문(`state_digest`), 합산기 버전(`reducer_revision`), 스키마 버전을 한 묶음으로 적는다. 만약 체크포인트 파일을 디스크에 먼저 썼는데 정작 원본 이벤트 로그 덧붙이기가 실패해 버리면, 나중에 깨어난 재개 작업자는 역사에 존재하지도 않는 유령 과거를 디딤돌 삼아 출발하게 된다. 반대로 원본 이벤트들은 온전히 남아 있는데 체크포인트만 깨졌다면, 1번 이벤트부터 차근차근 결정론적 상태 재생을 돌려 복원하는 느리지만 확실한 우회로가 준비되어 있어야 한다.

|장애 창|위험|회복 기준|
|---|---|---|
|event persist 전 kill|state가 보인 것처럼 기록|해당 transition 미적용|
|event 뒤 checkpoint 전 kill|긴 replay|event prefix에서 재계산|
|checkpoint 뒤 artifact loss|그럴듯한 재개|hold, artifact 복구|
|schema upgrade|default capability 주입|explicit migration 또는 reject|
|duplicate event delivery|두 번 effect처럼 reduce|event ID dedup|

체크포인트는 또한 민감한 비밀(`secret`)이 새어 나가기 쉬운 통로다. 사용자 프롬프트, 도구 인자, 검색해 온 기밀 문서 원문을 체크포인트마다 통째로 구워 넣으면 백업 저장소 자체가 거대한 정보 유출 표면이 된다. 따라서 일반 관측 지표에는 해시 지문과 사유 코드만 남기고, 원문 결과물은 보관 기한과 접근 권한, 가림 규칙(`redaction profile`)이 걸린 보호 저장소에 따로 격리한다. 권한이 낮은 분석가가 재생을 시도해 민감 필드가 가려진 탓에 상태를 끝까지 계산할 수 없다면, 억지로 추측하지 않고 **현재 접근 권한으로는 재생 불가(`not_replayable_under_current_access`)**라고 명확히 표시한다.

## 28.6 외부 효과는 event sourcing 밖에 있다

이벤트 로그를 처음부터 다시 읽어들인다고 해서 계좌 이체나 고객 이메일 발송이 한 번 더 실행되어서는 절대 안 된다. 상태 재생(`replay`)이 복원해야 하는 대상은 **우리 에이전트가 가졌던 의도와 당시까지 확인된 지식**이지, 바깥 세상의 물리적 행동 자체가 아니다. 바깥 세상에 일어난 변화의 현재 상태는 수신자의 영수증이나 상태 조회 API로 대조(`대사`)해 확인한다. 외부 효과를 다루는 상태 합산기의 안전한 판정 규칙은 네 줄이면 충분하다.

```text
if ReceiptObserved exists: effect = committed
elif AttemptObserved exists and transport is ambiguous: effect = unknown
elif Prepared exists: effect = pending
else: effect = absent
```

영수증 관측 기록이 있으면 `committed`(확정), 실행 시도는 했는데 통신 결과가 애매하면 `unknown`(미확정), 준비만 했으면 `pending`(대기), 그조차 없으면 `absent`(없음)다. 보기 불편한 `unknown`을 빨리 없애 버리고 싶다는 유혹에 빠져 상태 합산기(`reducer`) 안쪽에 몰래 재시도 호출을 숨겨 넣어서는 안 된다. 대조기(`reconciler`)를 별도의 독립 작업으로 띄워 수신자 서버에 물어보고, 상대 서버가 똑같은 중복 방지 열쇠에 대해 중복 실행을 막아 준다는 계약이 확인된 경우에만 안전하게 재발송한다. [Temporal heartbeat interface](https://github.com/temporalio/sdk-typescript/blob/1327f2d5ae77210555bbafc01fbdeaca3e9499eb/packages/workflow/src/workflow.ts#L254-L261)가 보여 주는 워크플로 진행 보고 기능은 작업자가 살아 있음을 알리는 맥박 신호일 뿐, 제3자 외부 서버의 완료 영수증을 대신할 수는 없다.

## 28.7 fault lab: replay가 거짓말하는 네 순간

다음 다섯 가지 고장을 일부러 일으켜 상태 재생기가 거짓 결론을 내리지 않는지 검증한다.

1. **이벤트 누락(event drop)**: `EffectPrepared`(효과 준비) 뒤에 이어져야 할 `AttemptObserved`(시도 관측) 이벤트를 일부러 지운다. 재생기가 이를 “아무 일도 안 일어남(`absent`)”으로 단정하지 않고 장부 순번 누락(`ledger gap`)으로 경보를 울려야 한다.
2. **중복 배달(duplicate delivery)**: 똑같은 이벤트 번호를 가진 기록을 두 번 덧붙인다. 합산된 최종 상태나 실행 시도 횟수 카운터가 2로 올라가면 실패다.
3. **결과물 변조(artifact mutation)**: 보관된 도구 실행 결과 파일의 내용을 한 글자 바꿔 지문이 어긋나게 만든다. 재생기가 해시 검사를 건너뛰고 변조된 파일을 그대로 읽어 성공 처리하면 감사 체계가 무너진 것이다.
4. **합산기 규칙 변질(reducer drift)**: 새로 고친 상태 합산기가 옛 이벤트에 없는 필드를 만났을 때 기본값으로 ‘허용(`allow`)’을 채워 넣게 해 본다. 옛 체크포인트는 명시적 마이그레이션 검토 없이는 재개되어선 안 된다.
5. **수신자 반영 직후 추락(receiver-after-crash)**: 상대 서버는 이미 처리를 확정했는데 우리 프로세스가 로컬에 `ReceiptObserved`를 적기 직전에 죽는다. 재생 직후의 정직한 판정은 `committed`가 아니라 `unknown`이어야 하며, 수신자 상태 조회를 마친 뒤에야 비로소 `committed`로 넘어가야 한다.

각 고장 시험에서 챙겨야 할 산출물은 에이전트의 마지막 인사말이 아니라, 고장 전 상태 지문(`before_state_digest`), 적용된 이벤트 번호 목록, 체크포인트 세대 번호, 결과물 지문, 재생 후 상태 지문(`after_state_digest`), 그리고 대조 판정 결과(`reconciliation_decision`)다. 이 여섯 가지 증거가 나란히 놓여야 장애 대응 담당자가 정확히 어느 지점에서 처음으로 사실과 기록이 어긋났는지 짚어낼 수 있다.

## 28.8 비교: log를 많이 남기는 것과 좋은 replay

|방식|장점|결정적 한계|
|---|---|---|
|stdout log|싸고 읽기 쉬움|정렬·schema·dedup 계약 없음|
|trace span|분산 경로 시각화|drop·sampling, state ownership 부재|
|snapshot만|빠른 resume|왜 그 상태인지 잃음|
|event log만|역사 보존|긴 replay와 schema migration 비용|
|event+checkpoint+artifact digest|감사와 복구를 연결|retention·privacy·운영 복잡성|

좋은 이벤트 소싱(`event sourcing`)은 세상의 모든 잔가지까지 전부 이벤트로 쪼개 저장하자는 맹목적인 신념이 아니다. **내부 상태를 바꾸는 입력과 바깥 세상의 사실을 확인하는 관측 경계를 또렷이 갈라서, 우리 힘으로 다시 계산할 수 있는 것과 상대방에게 다시 물어봐야 하는 것을 정직하게 나누는 설계**다.

## 28.9 schema evolution은 과거를 다시 해석하는 권한이다

이벤트의 데이터 형식(`schema`)을 고치는 일은 단순히 변수 이름을 예쁘게 다듬는 작업보다 훨씬 무거운 책임을 동반한다. 예를 들어 옛날 버전에 있던 `approved=true`라는 한 칸이 새 버전에서는 ‘사용자 동의 영수증이 있음’을 뜻하는지, ‘자동 정책 검사를 통과함’을 뜻하는지, 아니면 둘 다를 뜻하는지에 따라 재생 결과가 완전히 달라진다. 변환 스크립트(`migration`)가 옛 기록에 적혀 있지도 않은 사실을 지레짐작으로 채워 넣는 순간, 감사 역사는 조용히 위조된다. 따라서 이벤트 스키마를 바꿀 때는 버전 번호뿐 아니라 의미 변환 설명서, 정보 손실 여부(`lossy`), 작성자, 검증용 고정 표본(`fixture`)을 반드시 함께 남겨야 한다.

|변경|안전한 migration|위험한 migration|
|---|---|---|
|새 optional telemetry field|없음으로 명시|과거 값이 0이었다고 가정|
|approval 상태 분리|old event를 `ambiguous_legacy`로 보존|old allow를 fresh consent로 승격|
|digest 알고리즘 교체|old/new digest를 병존|new hash를 추정 생성|
|redaction 강화|replay access를 제한|원문을 새 store로 복사|
|reducer 버그 수정|새 reducer 결과를 별 run으로 기록|기존 history를 덮어쓰기|

상태 합산기 버전(`reducer revision`)은 단순한 깃(`Git`) 커밋 번호만을 뜻하지 않는다. 똑같은 이벤트 묶음을 넣었을 때 다른 상태를 만들어 낼 수 있는 **해석 규칙의 신분증**이다. 사고 원인을 분석할 때 “지금 배포된 최신 코드는 논리가 맞습니다”라는 대답은 사고 당시의 합산기 버전과 대조하지 않으면 아무 쓸모가 없다. 상태 재생 결과에는 언제나 합산기 버전과 읽어들인 이벤트 구간을 꼬리표로 붙이고, 실제 운영 중인 상태를 고쳐 써야 할 때는 별도의 승인·배포·되돌리기 계획을 세워 접근한다.

## 28.10 snapshot 검증과 compaction

서비스를 오래 운영해 이벤트 로그가 수억 줄로 불어나면, 최신 체크포인트만 남기고 오래된 이벤트들을 압축하거나 지우고(`compaction`) 싶은 유혹이 커진다. 하지만 오래된 이벤트를 지우는 일은 곧 사건 현장의 원본 증거를 폐기하는 작업임을 잊어서는 안 된다. 최소한 남겨 둔 체크포인트의 상태 지문이 어느 구간까지의 이벤트 해시 사슬(또는 머클 트리 루트, `Merkle root`)에서 나왔는지, 삭제된 원문 결과물의 보관 정책이 무엇이었는지, 법적 분쟁이나 장애 조사를 위해 보존 잠금(`incident hold`)이 걸린 실행 기록은 삭제 대상에서 안전하게 빠졌는지를 기록해야 한다. “어차피 최신 스냅샷이 있으니 옛날 로그는 필요 없다”는 말은 시효 지난 승인이 왜 통과되었는지, 중복 결제가 왜 터졌는지 추적할 길을 스스로 끊겠다는 선언과 같다.

실무에서는 자주 읽는 최근 이벤트 저장소(`hot event store`), 변조 불가능하게 압축해 얼려 두는 장기 보관소(`immutable archive`), 그리고 접근 통제가 걸린 민감 결과물 금고를 세 층으로 분리한다. 엘라스틱서치 같은 검색 색인(`search index`)은 어디까지나 빠른 조회를 돕는 찾아보기 카탈로그일 뿐 최종 감사 원본(`audit authority`)이 아니다. 색인은 언제든 깨져서 다시 만들 수 있으므로, 색인의 모든 항목은 원본 이벤트와 영수증의 위치(`locator`) 및 해시 지문을 정확히 가리켜야 한다. 특히 압축 정리를 할 때 ‘영수증이 없어서 `unknown`이었던 시점의 부정적 증거(`negative evidence`)’를 쓸모없는 실패 기록이라 여겨 지워 버리면, 나중에 과거의 미확정 보류 결정이 멀쩡한 성공이었던 것처럼 오해받을 수 있으니 주의해야 한다.

## 28.11 replay drill을 정기 운영으로 만들기

화재 대피 훈련을 불이 난 날 처음 해 보면 아무 소용이 없듯, 상태 재생(`replay`)도 대형 장애가 터진 날 처음으로 돌려 보아서는 절대 제대로 작동하지 않는다. 새 버전을 배포할 때마다 실제 운영 표본 몇 건을 골라 외부와 단절된 격리 환경에 복원하고, 체크포인트 이후의 상태 지문, 미결 호출 건수, 영수증 조회 결과, 권한별 가림 결과를 기준선(`baseline`)과 대조하는 **정기 재생 훈련(`replay drill`)**을 돌린다. 값이 어긋나면 단순히 ‘재생 테스트 실패’로 덮지 말고 이벤트 생산자, 결과물 보관 기간, 합산기 마이그레이션, 외부 영수증 계약 중 어느 주인의 규칙이 바뀌었는지 분류한다.

이 훈련에서 가장 중요한 안전장치는 **실제 외부 효과를 절대로 다시 발사하지 못하게 막는 것**이다. 격리 환경의 외부 네트워크 출구(`egress`)를 원천 차단하고, 재생 모드에서는 실제 도구 호출 함수가 불리는 즉시 강제 오류(`hard fail`)를 내도록 잠가 두어 실수로라도 외부 API가 호출되는 버그를 즉각 잡아낸다. 제대로 작동하는 재생 체계는 과거 시간을 되돌리는 타임머신이 아니라, 우리 시스템이 무엇을 확실히 알고 무엇을 모르는지 매주 점검하는 정직한 거울이다.

### 28.11.1 한 run을 격리해 다시 판정하기

직접 작은 재생 훈련을 설계해 보자. 완료 영수증이 깔끔하게 남은 호출 하나와, 시간 초과가 난 뒤 끝내 영수증을 받지 못한 호출 하나가 나란히 들어 있는 과거 실행 기록을 고른다. 외부 인터넷 출구를 완전히 막은 격리 컨테이너에서 체크포인트부터 상태 합산기(`reducer`)를 돌려 보고, `pending`, `committed`, `unknown` 목록과 최종 상태 지문이 원래 기준선과 토씨 하나 안 틀리고 일치하는지 대조한다. 이때 외부 실행 시도 카운터가 0보다 크면 재생 도중 실제 호출이 새어 나간 것이므로 훈련은 즉시 불합격이다.

이어서 두 번째 호출의 이벤트 한 줄을 일부러 지운 뒤 똑같이 재생을 돌려 본다. 상태 합산기는 비어 있는 구멍을 멋대로 ‘성공’으로 메우지 않고, 결과물 누락이나 `unknown` 상태로 정확히 멈춰 서야 한다. 이 실습은 외부 상대 서버의 상태를 되돌리거나 재현하는 마술이 아니라, **디스크에 남은 영구 기록만으로 우리가 아는 사실의 경계를 정확히 다시 그려 내는지** 확인하는 시험이다.

### replay drill 중간 점검

- [ ] 이벤트 로그, 체크포인트, 결과물·영수증 저장소의 소유자와 책임이 명확히 분리되어 있는가?
- [ ] 로컬 순번(`local ordinal`), 인과관계(`causal relation`), 벽시계 시각(`wall time`)을 섞어 쓰지 않는가?
- [ ] 상태 합산기(`reducer`)가 실제 모델·도구·정책 서버를 다시 부르지 않고도 상태를 재생할 수 있는가?
- [ ] 체크포인트가 마지막 이벤트 순번·상태 지문·스키마 버전·합산기 버전을 한 묶음으로 기록하는가?
- [ ] 사라진 결과물(`missing artifact`)과 스키마 불일치를 안전 차단(`fail-closed`)으로 다루는가?
- [ ] 외부 효과를 다시 실행하지 않고 수신자 영수증 조회로 대조(`reconcile`)하는가?
- [ ] 이벤트 유실·중복·변조·프로세스 강제 종료를 고장으로 주입해 시험했는가?

## 28.12 receipt가 없는 replay는 효과를 추측한다

작업자가 외부 수신자에 효과를 적용하는 `apply(K)` 호출을 보내고 우리 쪽 로컬 장부에 완료 기록을 적기까지, 아주 짧지만 치명적인 **세 군데의 추락 창문(`crash window`)**이 존재한다.

| 중단 지점 | receiver 상태 | 로컬 기록 | 재시작 때 안전한 행동 |
|---|---|---|---|
| apply 전 | 미적용 | 미완료 | 같은 idempotency key로 시도 가능 |
| apply 후 commit 전 | 적용됐을 수도 있음 | 미완료 | 재실행 전에 receiver 조회 |
| commit 후 응답 전 | 적용 | 완료 | 결과를 재구성하고 중복 apply 금지 |

```mermaid
sequenceDiagram
  participant W as Worker
  participant R as Receiver
  participant L as Durable log
  W->>R: apply(effect_key, generation)
  R-->>W: receipt
  Note over W: crash 가능
  W->>L: commit(receipt hash)
  Note over W: 응답 유실 가능
```

상대방 서버에서 HTTP 500 내부 오류나 시간 초과(`timeout`)가 돌아왔다고 해서 그것을 “아무 일도 반영되지 않았다는 롤백 영수증”으로 믿어서는 안 된다. 실제 복제형 벡터 데이터베이스 실험에서도 오류 응답이 떨어진 뒤 최종 데이터 포인트가 들어갔는지 별도로 다시 조회해 확인해야만 진실을 알 수 있었다. 따라서 복구 재생의 판단식은 우리 쪽 로컬 상태(`local_status`) 한 칸만 볼 것이 아니라, `(효과 열쇠, 수신자 사후 상태, 영수증, 울타리 세대 번호)` 네 가지를 함께 입력받아 결정해야 한다.

### RPO와 RTO를 event 종류별로 쓴다

재해 복구에서 정전이 났을 때 **“최대 얼마만큼의 기록 손실까지 감수할 수 있는가”를 뜻하는 복구 시점 목표(`RPO`, Recovery Point Objective)**와, **“사고 발생부터 안전한 정상 가동까지 몇 분 안에 복구할 것인가”를 뜻하는 복구 시간 목표(`RTO`, Recovery Time Objective)**도 에이전트 시스템에서는 하나로 뭉뚱그리지 않고 네 갈래로 쪼개어 적는다.

- **실행 이력 RPO**: 마지막 영구 저장(`durable append`) 직후 서버가 죽었을 때 잃어버릴 수 있는 내부 이벤트 개수
- **외부 효과 RPO**: 상대방 수신자에는 이미 반영되었지만 우리 쪽에 영수증이 미처 저장되지 못한 외부 변화 개수
- **재개 RTO**: 체크포인트를 불러온 순간부터 안전하게 다음 행동을 결정하기까지 걸리는 시간
- **대조(reconciliation) RTO**: 미확정(`unknown`) 건들에 대해 수신자 조회를 마치고 중복·누락 판정을 끝내기까지 걸리는 시간

관측 수집기(`telemetry exporter`)가 네트워크 병목으로 로그를 몇 줄 흘렸다고 해서 실제 계좌 이체가 사라진 것도 아니고, 반대로 대시보드에 추적 구간(`span`)이 예쁘게 찍혀 있다고 해서 상대 서버의 데이터베이스 커밋이 보장된 것도 아니다. 장애가 터졌을 때는 감사 장부(`audit log`), 수신자의 실제 사후 상태(`postcondition`), 그리고 관측 지표를 서로 독립된 세 개의 증인으로 세워 교차 심문해야 한다.

### replay 사후조건 체크리스트

- [ ] 똑같은 논리 효과 열쇠(`logical effect key`)에 대해 수신자 쪽 실제 반영 횟수가 기대값(예: 정확히 1회)과 일치하는가?
- [ ] 현재 체크포인트 세대(`generation`)보다 오래된 옛 작업자의 뒤늦은 쓰기 요청이 확실히 거절되는가?
- [ ] 우리 쪽 로컬 커밋 기록과 수신자 영수증 해시값이 끊어짐 없이 연결되는가?
- [ ] 관측 대시보드 데이터가 비어 있더라도 영구 장부 상태만으로 정확한 결론을 내릴 수 있는가?
- [ ] 복구 직후 대기(`pending`)·미확정(`unknown`)·완료(`completed`)가 서로 다른 상태로 보존되는가?
- [ ] 재생이 복원한 작업 신분증이 에이전트 루프의 `turn_id`·`attempt_no`·`logical_call_id`와 똑같은 좌표축을 공유하는가? ([42장](./42-loop-engineering.md))

### 원전

- [Temporal workflow execution timeouts](https://docs.temporal.io/encyclopedia/detecting-workflow-failures)
- [Temporal workflow interface](https://github.com/temporalio/sdk-typescript/blob/1327f2d5ae77210555bbafc01fbdeaca3e9499eb/packages/workflow/src/workflow.ts#L254-L261)
- [OpenTelemetry trace data model](https://opentelemetry.io/docs/specs/otel/trace/api/)
- [Martin Kleppmann, event sourcing discussion](https://martin.kleppmann.com/2015/03/04/turning-the-database-inside-out.html)
