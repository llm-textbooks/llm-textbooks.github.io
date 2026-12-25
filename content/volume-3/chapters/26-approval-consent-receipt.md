# 26장. 승인·동의·영수증: Yes가 외부 효과를 증명하지 않는 이유

> **이 장의 킥** — 사람이 누른 ‘예(Yes)’는 앞으로 행동해도 좋다는 허락일 뿐 이미 바깥 서버에 반영되었다는 완료 증명서가 아니다. 권한(`authorization`), 건별 동의(`consent`), 격리(`sandbox`), 중복 방지(`idempotency`), 수신자 영수증(`receipt`) 다섯 층을 쪼개 놓아야 시간 초과 뒤의 이중 결제와 시효 지난 승인의 오발사를 막을 수 있다.
>
> - **왜 읽는가:** “승인도 받았고 도구 호출도 에러가 안 났으니 배포됐다”는 흔한 운영 착각과, 잘린 승인 화면이나 기다리는 동안 바뀐 정책 때문에 엉뚱한 대상을 실행하는 보안 구멍을 해결해 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 사람 승인 UI와 실행 관문을 설계하거나, 시간 초과 뒤 무작정 재시도하다 중복 사고를 겪어 본 적이 있다면 정독한다 · **건너뛰어도 될 때** — 동의 영수증과 재검증 수식을 이미 구현했고 실행 도중 사용자가 끼어드는 중단·방향 전환 제어가 급하다면 [27장](./27-interrupt-steer-resume.md)으로 넘어가도 좋다.

승인(`approval`)은 앞으로 할 행동을 허락하는 결정이고, 영수증(`receipt`)은 이미 일어난 변화를 상대방 시스템(`receiver`) 쪽에서 확인해 준 완료 증명서다. 일상생활의 카드 결제에 비유하면 이해하기 쉽다. 손님이 단말기에 비밀번호를 누르고 서명한 일(`consent`)과, 실제로 가맹점 계좌에 결제 승인이 떨어져 종이 매출전표(`receipt`)가 찍혀 나온 일은 전혀 다른 단계다. 이 둘을 하나로 뭉뚱그리면 에이전트 운영에서 가장 흔한 거짓 보고가 탄생한다. 바로 “사람에게 승인을 받았고 도구 호출 함수도 에러 없이 끝났으니 배포가 완료되었다”는 착각이다. 승인 직후 격리 환경(`sandbox`)에서 네트워크가 막혔을 수도 있고, 반대로 우리 쪽 실행기에는 시간 초과(`timeout`)가 떴지만 상대방 서버는 이미 데이터베이스 반영(`commit`)을 끝마쳤을 수도 있다. 이 장은 허락, 시도, 실제 완료를 어설픈 ‘성공’ 한 줄로 뭉개지 않는 설계를 다룬다.

## 26.1 한 번의 Yes가 실제로 가리켜야 할 것

승인 요청 화면에 에이전트가 요약한 자연어 설명만 달랑 띄워 놓아서는 안 된다. 실행기가 실제로 쏘려는 작업과 검토자(사람)가 눈으로 보고 허락한 대상이 정확히 같은 것이었는지 나중에라도 대조해 볼 수 있어야 한다. 이를 위해 동의 영수증(`ConsentReceipt`)에는 다음과 같은 항목을 빠짐없이 묶어 둔다.

```text
ConsentReceipt {
  decision_id, run_id, logical_call_id,
  action_digest = H(operation, canonical_target, canonical_args, scope),
  policy_revision, checkpoint_revision,
  requested_at, decided_at, valid_until,
  disposition, presentation_digest, redaction_profile
}
```

여기서 핵심인 작업 지문(`action_digest`)은 단순히 함수 이름만 해시(`H`)한 값이 아니다. 요청이 우회되기 전후의 호스트 주소, 현재 작업 디렉터리(`cwd`), 심볼릭 링크를 끝까지 풀어낸 실제 경로(`resolved path`), 대상 테넌트, 셸 명령어 파싱 결과, 최종 네트워크 목적지처럼 **실제 업무 결과를 바꿀 수 있는 모든 핵심 요소**를 표준 형태(`canonicalize`)로 정돈해 하나로 묶은 지문이다. 반대로 요청 시각이나 화면 버튼 색상, 추적 번호(`trace ID`)처럼 작업의 본질과 무관하게 매번 바뀌는 값까지 해시에 섞어 버리면 똑같은 작업도 매번 다른 지문으로 찍혀 비교가 불가능해진다. 지문을 어떻게 뽑을지 설계하는 일은 겉치레용 보안 장식이 아니라, 중복 실행 방지(`idempotency`)와 동의의 효력 범위를 정하는 약속 언어다.

```mermaid
sequenceDiagram
  participant R as AgentRun
  participant P as Policy gate
  participant H as Reviewer
  participant L as Durable ledger
  participant X as Receiver
  R->>P: resolve action + current capability
  P-->>R: ASK(digest, policy rev, expiry)
  R->>L: persist Paused checkpoint
  R->>H: bounded presentation
  H->>L: allow / deny
  L->>R: resume(decision id)
  R->>P: revalidate digest + policy + lease
  alt fresh allow
    R->>X: attempt(idempotency key)
    X-->>R: durable receipt or timeout
  else stale / revoked / denied
    R->>L: no effect attempt
  end
```

## 26.2 authorization, consent, sandbox, receipt의 질문은 다르다

보안과 신뢰성을 이루는 다섯 가지 기제는 저마다 던지는 질문이 다르고, 통과했을 때 보장하는 범위도 다르다.

|기제|답하는 질문|성공해도 알 수 없는 것|주 상태 소유자|
|---|---|---|---|
|authorization|이 principal에게 이 scope가 있는가|사람이 지금 동의했는가|policy engine|
|consent|이 digest를 이 시점에 실행해도 되는가|process가 격리됐는가|approval ledger|
|sandbox|process가 어느 file/network/process에 닿는가|receiver가 commit했는가|executor/OS|
|idempotency|같은 의도를 중복 적용하지 않는가|행동이 적절했는가|receiver inbox|
|receipt|어느 effect가 durable해졌는가|다른 시스템도 atomic했는가|receiver|

이 표는 “방어벽을 여러 겹 쌓았으니 안심해도 된다”는 홍보 문구가 아니다. 문제가 터졌을 때 **어느 관문이 무엇을 놓쳤는지 정확히 짚어내기 위한 지도**다. 샌드박스 차단(`sandbox deny`)이 일어났다고 해서 사람이 내린 승인이 자동으로 철회된 것은 아니며, 사람의 승인(`approval allow`)이 떨어졌다고 해서 상대 서버의 완료 영수증(`receiver receipt`)이 생긴 것도 아니다. 특히 영수증을 받지 못한 채 응답 시간이 초과(`timeout`)되었을 때 이를 성급하게 ‘실패(`failed`)’로 단정하면, 재시도하는 순간 똑같은 결제가 두 번 나가는 중복 사고(`duplicate`)가 터진다. 결과를 아직 모른다는 뜻의 미확정 상태(`unknown`)는 다루기 번거롭지만, 거짓된 성공이나 성급한 실패 판정보다 훨씬 안전하고 값싼 상태다.

오픈소스로 공개된 Codex의 승인 처리 코드를 보면 실행 명령어, 작업 폴더(`cwd`), 구문 분석된 동작(`parsed action`)을 어떻게 화면 표시 경계로 묶어 다루는지 직접 확인할 수 있다. [Codex approval orchestration](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/orchestrator.rs#L56-L260)과 [approval types](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/approvals.rs#L495-L780)는 사용자 화면(UI)과 실제 명령 실행기 사이의 경계를 왜 분리해야 하는지 잘 보여 준다. 물론 이 클라이언트 쪽 코드가 외부 원격 API의 정확히 한 번 실행(`exactly-once`)이나 회사 전체의 감사 정책까지 대신 보장해 주는 것은 아니다.

## 26.3 stale receipt는 오류가 아니라 정상 방어다

검토자가 커피를 한 모금 마시며 승인 화면을 읽고 있는 짧은 몇 분 사이에도 바깥 시스템은 쉼 없이 변한다. 회사 보안 규칙(`policy rule`)이 갱신될 수도 있고, 발급된 권한 증표(`capability`)가 회수될 수도 있으며, 대상 별칭(`target alias`), 상위 작업의 임대권(`lease`), 체크포인트 계획 버전, 하위 에이전트의 위임 사슬이 바뀔 수도 있다. 그래서 사용자의 ‘예’ 응답을 받아 작업을 재개하기 직전에는 반드시 다음 다섯 가지 조건을 한 번 더 확인해야 한다.

$$
\operatorname{admit}(d)=
\operatorname{allow}(d)\land \operatorname{notExpired}(d)\land
\operatorname{sameDigest}(d,a)\land \operatorname{samePolicy}(d,p)\land
\operatorname{validLease}(r).
$$

허락 여부, 유효기간, 작업 지문 일치, 정책 버전 일치, 작업자 임대권 유효성 가운데 단 하나라도 어긋나면 실행을 멈춘다. 이때 이미 받은 ‘예(`allow`)’ 기록을 억지로 ‘거절(`deny`)’로 덮어쓰지 말고 **시효 어긋남(`stale`)**으로 또렷이 구분해 남겨야 한다. 식당 주문에 비유하면, 손님이 메뉴판을 보고 서명했는데 그사이 주방 재료가 바뀌어 요리가 달라졌다면 손님이 주문을 거절(`deny`)한 것이 아니라 옛 주문서의 시효가 어긋난(`stale`) 것이다. 이 둘을 갈라놓아야 운영 원인 분석도 정확해진다. `deny`가 많다면 권한 정책이나 에이전트의 목표 해석을 점검해야 하고, `stale`이 많다면 승인 대기 지연이나 자주 바뀌는 별칭 설계, 재개 흐름을 고쳐야 하기 때문이다.

|사건|잘못된 구현|안전한 disposition|
|---|---|---|
|target alias 변경|기존 Yes를 재사용|stale, 새 presentation|
|policy revision 변경|old allow를 우선|재평가 후 explicit compatibility 또는 stale|
|approval TTL 만료|지연된 queue에서 실행|expired, no attempt|
|동일 resume 두 번|두 handler dispatch|하나의 logical call로 dedup|
|capability 회수|receipt만 보고 실행|revoked, no attempt|

## 26.4 capability는 동의보다 넓고 role보다 좁다

전통적인 역할(`role`) 기반 권한은 관리하기 편하지만, 에이전트에게 ‘개발자(`developer`)’ 같은 포괄적인 역할을 통째로 쥐여 주는 것은 건물 전체 문을 다 열 수 있는 마스터키를 맡기는 것과 같다. 악의적인 문서 한 줄에 속아 프롬프트 인젝션이 일어나면 피해 반경이 걷잡을 수 없이 커진다. 대신 에이전트에게는 **특정 대상·동작·횟수·만료 시각을 좁혀서 찍어 준 제한된 출입증, 즉 `capability`**를 발급한다. “오늘 오후 3시까지 3층 창고 문을 딱 한 번만 열 수 있는 일회용 카드키”를 내어 주는 셈이다.

```text
Capability {
  subject, tenant, operation_class, target_constraint,
  max_effects, valid_until, issuer, policy_revision,
  delegation_parent, non_delegable
}
```

물론 이런 출입증(`capability`)을 손에 쥐고 있다고 해서 모든 위험 작업이 사람 동의 없이 자동 승인되는 것은 아니다. 시험용 결과물 업로드 출입증을 가진 것과 실제 운영 서버 배포에 대한 건별 동의(`consent`)를 받는 것은 별개의 결정이다. 반대로 운영 배포에 대해 한 번 ‘예’를 받았다고 해서 그것이 앞으로의 모든 배포를 허락하는 만능 출입증으로 둔갑해서도 안 된다. 상위 에이전트가 하위 에이전트(`child agent`)에게 일을 맡길 때도 추적 번호만 이어 붙이지 말고, 권한의 상한선(`delegation ceiling`)을 명시해 더 좁은 범위만 넘겨주어야 한다. 부모의 넓은 권한이 자식에게 그대로 복사되는 순간 최소 권한 원칙(`least privilege`)은 무너진다.

## 26.5 receipt: 수신자의 사실을 묻는다

네트워크 너머의 수신자(`receiver`)가 `(중복 방지 열쇠, 작업 지문)` 쌍인 `(idempotency_key, action_digest)`를 영구 저장소에 기록해 두고, 똑같은 요청이 다시 오면 새로 실행하는 대신 예전에 만들어 둔 영수증을 그대로 돌려준다면 어떻게 될까? 호출자(`caller`)는 응답이 끊겨 시간 초과가 나더라도 안전하게 사실관계를 대조(`대사`, reconciliation)할 수 있다.

```text
receive(key, digest):
  row = inbox.lookup(key)
  if row and row.digest == digest: return row.receipt
  if row and row.digest != digest: return conflict
  atomically write inbox(key, digest) and local business effect
  return receipt(effect_id, committed_at)
```

위 의사코드를 보면, 수신함(`inbox`)에 이미 같은 열쇠(`key`)가 있고 지문(`digest`)까지 똑같다면 기존 영수증을 즉시 돌려준다. 만약 열쇠는 같은데 지문(작업 내용)이 다르다면 누군가 열쇠를 잘못 재사용한 것이므로 충돌(`conflict`) 오류를 낸다. 처음 보는 열쇠라면 수신함 기록과 실제 업무 반영을 쪼갤 수 없는 한 묶음(`atomically`)으로 저장한 뒤 영수증을 발급한다.

주의할 점은 이 ‘한 묶음 저장(`atomic`)’이 수신자 자신의 데이터베이스 안에서만 성립한다는 사실이다. 수신자가 그 안에서 다시 외부 결제 서비스나 다른 SaaS를 호출하는 순간, 트랜잭션 경계는 또 한 번 쪼개진다. 그때는 다음 장들에서 다룰 발신함(`outbox`), 외부 서비스의 중복 방지 열쇠, 사후 대조 또는 보상 취소(`compensation`) 절차가 바통을 이어받아야 한다. 워크플로 엔진인 [Temporal activity retry options](https://github.com/temporalio/sdk-go/blob/213f751d5117fd5621ef6dd55a21b78d605c9696/workflow/activity_options.go#L83-L90)가 제공하는 재시도 설정은 어디까지나 작업을 언제 다시 스케줄링할지 정하는 규칙이지, 외부 수신자가 중복을 막아 준다는 증명서가 아니다.

## 26.6 관측과 fault injection

단순히 “승인이 몇 건 났는가”만 세어서는 잘못 나간 허용(`false allow`)을 찾아낼 수 없다. 제안 생성(`proposal_created`), 정책 판정(`policy_decided`), 화면 렌더링 완료(`presentation_rendered`), 동의 결정(`consent_decided`), 재검증 통과(`revalidation_passed`), 실행 시도(`effect_attempted`), 수신자 영수증 확인(`receiver_receipt_observed`), 사후 대조 완료(`reconciled`)라는 여덟 단계를 각각 독립된 이벤트로 기록해야 한다. 비밀번호나 원본 프롬프트 같은 민감 정보는 접근 통제가 걸린 감사 금고(`protected audit store`)에 따로 보관하고, 일반 관측 지표에는 해시 지문과 사유 코드, 가림 규칙 정보만 남긴다.

|fault|검사할 oracle|복구|
|---|---|---|
|allow 뒤 process kill|receipt 없으면 `unknown`|receiver status query|
|receiver commit 뒤 response loss|effect count=1, caller initially unknown|same key로 reconcile|
|payload가 같은 key로 변경|silent success 금지|conflict + escalation|
|approval UI target truncate|allow receipt 생성 금지|re-present|
|sandbox deny|attempt 없음 또는 bounded denial|policy와 sandbox profile 재검토|
|expired decision replay|effect attempt=0|새 ask|

고장 주입 시험에서 단순히 ‘성공 로그가 찍혔는가’는 판정 기준(`oracle`)이 될 수 없다. 거절되어야 마땅한 경로에서 실행 시도 횟수(`effect_attempted`)가 정확히 0이고 수신자 쪽에도 영수증이 전혀 생기지 않았는지, 응답 유실 경로에서 영수증을 확인하기도 전에 섣불리 완료(`committed`) 딱지를 붙이지 않았는지를 깐깐하게 대조해야 한다.

## 26.7 비교와 비보장

|설계|좋아 보이는 이유|빠지는 사실|
|---|---|---|
|UI audit log만 저장|누가 Yes 했는지 보임|무엇을 보았고 무엇을 실행했는지 불명|
|권한=승인|구현이 짧음|현재 사람의 동의와 action binding 부재|
|sandbox=안전|격리 효과가 큼|원격 side effect·receipt 부재|
|timeout=실패|queue가 단순|이미 commit한 effect의 duplicate 위험|
|retry=복구|일시 장애에 강함|receiver contract 없는 blind replay|

물론 이 장의 설계가 세상의 모든 문제를 마법처럼 해결해 주지는 않는다. 권한을 가진 사람이 내용을 잘못 읽고 승인 버튼을 누르는 실수, 운영체제 샌드박스 자체를 뚫고 나오는 취약점(`sandbox escape`), 수신자 서버가 거짓 영수증을 돌려주는 버그, 여러 외부 서비스를 한 번에 묶는 전역 원자성(`global atomicity`)까지는 자동으로 보장하지 못한다. 하지만 **‘누가 무엇을 허락했는가’와 ‘바깥 세상에 무엇이 실제로 일어났는가’를 분리해 기록**하기 때문에, 모르는 상태를 성공으로 속이지 않고 정직한 복구 절차를 시작할 수 있다.

## 26.8 동의 화면도 공격 표면이다

사람이 보고 누르는 승인 화면(UI) 역시 보안 경계의 중요한 한쪽 벽이다. 언어 모델이 그럴듯하게 요약한 자연어 설명이 실제 실행될 정규화 인자(`canonical action`)와 다르면, 검토자는 가짜 요약문을 보고 엉뚱한 계약서에 서명하는 셈이 된다. 긴 명령어를 보기 좋게 줄이거나 파일 경로 중간을 말줄임표(`...`)로 생략하는 것은 사소한 화면 디자인 문제가 아니다. 경로 맨 끝의 진짜 폴더 이름, 리다이렉트된 외부 호스트, 삭제될 파일 개수, 강제 삭제 플래그(`--force`) 같은 결정적 단서가 말줄임표 뒤로 숨어 버릴 수 있기 때문이다. 요약문은 사람의 빠른 이해를 거들 뿐, 원문 확인을 대신해서는 안 된다.

안전한 승인 화면은 작업의 목적과 영향 반경, 구조화된 대상, 정규화된 인자 또는 변경 비교표(`diff`), 권한 범위와 유효 시간(`TTL`), 다른 대안, 현재 남아 있는 불확실성을 하나의 결정 묶음으로 보여 준다. 사람이 실제로 화면에서 본 데이터의 지문(`presentation digest`)과 실행 작업 지문(`action digest`)을 둘 다 보관하는 이유가 여기에 있다. 또한 승인 기록에 비밀번호 원문(`raw secret`)을 그대로 적어 넣어서도 안 된다. 만약 비밀값을 별표(`***`)로 가렸더니 두 개의 서로 다른 대상 서버를 구별할 수 없게 된다면, 검토자에게 그 한계를 솔직히 알리고 별도의 보안 열람기를 열거나 안전 정지(`safe pause`)를 택해야 한다. ‘민감 정보 가림(`redacted`)’이라는 표시가 사라진 식별력을 되살려 주지는 않는다.

|UI 실패|겉보기 결과|안전한 처리|
|---|---|---|
|명령 끝이 잘림|reviewer가 넓은 wildcard를 못 봄|presentation invalid, 재요청|
|diff가 늦게 로드됨|빈 변경을 승인|render-complete digest 없으면 ask 유지|
|모델 요약과 canonical args 불일치|다른 action에 동의|hard error, dispatch 금지|
|권한 설명이 role만 표시|실제 host/scope 불명|effective capability 표시|
|reviewer identity 미확정|감사 attribution 손실|decision 미수락 또는 explicit anonymous policy|

## 26.9 policy migration과 긴 승인 대기

사람의 검토를 기다리는 대기열이 몇 시간씩 길어지는 조직에서는 기다리는 동안 회사 정책 버전이 올라가는(`policy migration`) 일이 일상적으로 일어난다. 정책 번호가 1만 올라가도 대기 중이던 모든 승인을 무조건 무효(`stale`)로 돌려 버리면 운영자는 똑같은 질문 더미를 끝없이 다시 심사해야 한다. 반대로 호환성을 너무 느슨하게 인정해 주면 긴급 권한 회수(`revoke`)가 먹히지 않는다. 그래서 정책 변경 시에는 `compatible_for_action_class`(해당 작업 부류에 한해 호환됨)처럼 범위가 좁고 감사 가능한 호환 규칙이 필요하다. 예를 들어 로그 보관 기간 규정만 바뀌었고 외부 네트워크 쓰기 허용 목록은 토씨 하나 바뀌지 않았다면, 정책 책임자가 호환 영수증(`compatibility receipt`)을 발행해 기존 동의를 이어 줄 수 있다. 이 영수증 역시 원래 승인을 몰래 덮어쓰는 숨은 플래그가 아니라, 옛 버전과 새 버전 사이의 호환 근거를 명시적으로 가리키는 기록이어야 한다.

반면 긴급 차단(`emergency revoke`)은 훨씬 단호하고 단순해야 한다. 차단 목록에 오른 대상이나 권한과 마주치면 예약된 재개 작업, 대기열에 들어간 실행 시도, 신규 권한 발급 모두 예외 없이 문을 닫아야(`fail-closed`) 한다. 다만 이미 수신자 서버로 넘어가 버린 호출은 권한 회수 버튼만으로 되돌릴(`undo`) 수 없다. 그 호출은 영수증 조회와 장애 대응 절차(`incident path`)로 넘겨 수습해야 한다. 앞으로의 출입증을 빼앗는 API와 이미 벌어진 일을 수습하는 복구 API를 하나로 섞어 설계하면 두 기능 모두 어설퍼진다.

## 26.10 reviewer도 관측 대상이지만 감시 대상은 아니다

승인 체계가 건강하게 돌아가는지 살피려면 검토 대기 시간, 시효 만료 비율(`stale rate`), 예외 강제 승인 비율(`override rate`)을 꾸준히 측정해야 한다. 하지만 “누가 거절을 많이 했는가”나 “누가 몇 초 만에 승인 버튼을 눌렀는가”를 개인 인사 평가나 생산성 점수로 매기기 시작하면, 심사는 순식간에 내용도 안 보고 도장만 찍어 주는 거수기(`rubber-stamp`)로 전락한다. 따라서 개인 식별 정보는 최소화하고, 작업 부류별 통계와 무작위 표본 감사를 통해 개인이 아니라 **화면 설계와 정책의 결함**을 찾아내야 한다. 고위험 오승인, 잘린 경로 표시, 영수증 불일치는 검토자의 부주의 탓으로 돌릴 일이 아니라 시스템 설계 결함으로 분류해 고쳐야 한다.

긴급 상황에서 정책을 우회하는 비상 승인(`emergency override`)에는 사유 기록, 좁은 범위, 짧은 만료 시각, 2인 교차 승인(`second reviewer`), 사후 감사 절차를 붙일 수 있다. 그렇다고 해서 두 사람이 ‘예’를 눌렀다고 수신자 완료 영수증이 두 장 생기는 것은 아니다. 여러 사람의 서명을 모으는 동의 층위와 실제 외부 변화를 확인하는 영수증 층위는 끝까지 별개의 세계다.

## 26.11 revision과 expiry를 상태 전이로 시험한다

승인은 참(`true`)/거짓(`false`) 한 칸짜리 스위치가 아니라, **특정 시점의 조건 묶음 전체에 찍어 준 서명**이다. 최소 유효성 판정식을 다음처럼 적어 보면 ‘예(Yes)’ 한 번 속에 숨어 있던 여섯 가지 전제가 또렷이 드러난다.

$$
Valid(d,t)=SigOK(d)\land d.actionDigest=a_{now}\land
d.policyRev\sim p_{now}\land t<d.expiresAt\land
\neg Revoked(d)\land Scope(d)\supseteq Effect(a_{now}).
$$

서명이 온전한지($SigOK$), 승인할 때의 작업 지문이 지금 실행하려는 작업 지문($a_{now}$)과 일치하는지, 정책 버전이 호환($\sim$)되는지, 만료 시각 전인지, 긴급 회수되지 않았는지, 그리고 허락받은 범위가 실제 효과 범위를 품고 있는지를 모두 만족해야 한다. 여기서 물결표($\sim$)는 무조건 버전 번호가 같아야 한다는 뜻이 아니라, 정책 소유자가 해당 작업 부류에 대해 명시적으로 인정한 좁은 호환 관계다. 물론 권한이 줄어들거나 허용 서버 목록이 바뀐 경우에는 호환 관계를 인정하지 않는다. 작업 지문에는 정규화된 대상, 인자, 파일 내용 해시(`content hash`), 수신자, 파괴적 작업 여부가 모두 들어가야 하며, 사람이 본 화면은 별도의 `presentationDigest`로 묶어 둘 중 하나라도 달라지면 옛 결정을 재사용하지 않는다.

```mermaid
stateDiagram-v2
  [*] --> Presented
  Presented --> Decided: signed answer
  Decided --> Revalidating
  Revalidating --> Admitted: digest/revision/scope/time valid
  Revalidating --> Stale: action or policy changed
  Revalidating --> Expired: now >= expiresAt
  Revalidating --> Revoked: emergency revoke
  Admitted --> Attempted
  Attempted --> Committed: receiver receipt
  Attempted --> Unknown: response lost
```

검증 시험에서는 정상 승인을 받은 직후 네 가지 변화를 하나씩 주입해 본다. 대상 파일 내용을 한 글자 고쳐 내용 해시를 흔들고, 정책 버전을 올리고, 단조 증가 시계(`monotonic deadline`)의 만료 시각을 넘기고, 발사 직전에 긴급 회수(`revoke`)를 걸어 본다. 네 경우 모두 정답은 **“새 승인 없이는 실행 시도(`effect attempt`) 0회”**다. 이어서 모든 검증을 통과한 정상 호출을 보낸 뒤 돌아오는 응답 패킷만 중간에서 버려 본다. 승인은 완벽하게 유효했더라도 최종 상태는 성공이 아니라 `Unknown`으로 남아야 한다. MCP 도구의 응답 성공이나 A2A 프로토콜의 작업 종료 상태 역시 수신자 업무 시스템이 발급한 커밋 영수증과 별개로 계약되어 있지 않다면 이 빈칸을 대신 채워 주지 못한다.

### 26.11.1 receipt 대사 연습

똑같은 작업 지문으로 정상 승인을 하나 만든 뒤, 요청을 발사(`dispatch`)한 직후 돌아오는 응답을 일부러 버려 보자. 에이전트가 다시 깨어났을 때 기존 승인 기록만 보고 성공으로 처리해서는 안 되며, 반드시 수신자 시스템에 효과 열쇠(`effect key`)로 처리 여부를 조회해야 한다. 수신자에 영수증이 남아 있으면 비로소 `Committed`로 상태를 잇고, 영수증이 없거나 조회 자체가 불가능하면 `Unknown` 상태를 그대로 유지한 채 사전에 약속된 대조(`reconciliation`) 절차로 넘긴다.

이어서 같은 실험에서 대상 파일 내용을 딱 한 글자만 바꾼 뒤 아까 받아 둔 ‘예’ 기록을 그대로 제출해 본다. 재검증 단계가 이를 `Stale`로 걸러 내고 실행 시도가 0회로 기록되어야 합격이다. 이 연습은 특정 외부 서버가 정확히 한 번 실행(`exactly-once`)을 지원한다는 증명이 아니라, 우리 런타임이 **사람의 동의·네트워크 전송 응답·수신자 완료 영수증을 서로 섞지 않고 별개의 장부로 다루는지** 확인하는 최소 계약 시험이다.

### 장을 닫기 전 체크리스트

- [ ] 동의 영수증(`consent receipt`)이 작업 지문·정책 및 체크포인트 버전·만료 시각을 모두 포함하는가?
- [ ] 사람이 본 화면 지문(`presentation digest`)과 실제 정규화 요청 지문(`canonical request digest`)을 따로 기록하고 대조하는가?
- [ ] 시효 어긋남(`stale`), 거절(`denied`), 기한 만료(`expired`), 권한 회수(`revoked`)를 하나의 실패 코드로 뭉개지 않는가?
- [ ] 하위 에이전트로의 권한 위임(`capability delegation`)에 대상 제한·유효 시간(`TTL`)·권한 상한선이 걸려 있는가?
- [ ] 응답 시간 초과(`timeout`) 뒤에 무작정 재시도하지 않고 수신자 영수증을 먼저 조회하는가?
- [ ] 같은 중복 방지 열쇠(`idempotency key`)에 다른 내용(`payload`)이 실려 올 때의 충돌을 시험하는가?
- [ ] 승인 성공 건수와 실제 외부 효과 완료 건수를 별도의 관측 지표로 집계하는가?

### 원전

- [Codex tool orchestrator](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/orchestrator.rs#L56-L260)
- [Codex approvals](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/approvals.rs#L495-L780)
- [Temporal activity options](https://github.com/temporalio/sdk-go/blob/213f751d5117fd5621ef6dd55a21b78d605c9696/workflow/activity_options.go#L83-L90)
- [NIST zero trust architecture](https://csrc.nist.gov/pubs/sp/800/207/final)
