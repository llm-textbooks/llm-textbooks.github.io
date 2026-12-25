# 8장. 재시도는 같은 요청을 다시 보내는 일이 아니다

> **이 장의 킥** — 전화 통화가 끊겼을 때 다시 거는 일은 ‘인사말을 다시 듣는 경우’와 ‘이미 방금 송금 버튼을 누른 뒤 끊긴 경우’에서 완전히 다른 행동이다. 모델 스트림 재시도(`model retry`)와 외부 도구 재실행(`tool retry`)의 번호표와 예산을 쪼개 놓지 않으면 선량한 재시도 로직이 곧 중복 사고 제조기가 된다.
>
> - **왜 읽는가:** 모델 스트림이 중간(`EOF`)에 끊겼을 때 앞선 스트림이 이미 도구 호출을 출발시켰는지 확인하지 않고 재호출했다가 똑같은 쓰기 작업이 두 갈래로 경주하는 현장의 단골 장애를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — LLM API 호출에 재시도·백오프(`backoff`)·예산 상한을 붙이거나 `429`/`5xx`/스트림 단절 대응 규칙을 짜고 있을 때 · **건너뛰어도 될 때** — 재시도 정책은 이미 정리되어 있고 실시간으로 쏟아지는 스트림 조각을 화면과 실행 장부로 나누어 합치는 방법이 궁금하다면 [9장](./09-stream-reduction.md)으로 넘어가도 좋다.

> 선수 지식: [1장](./01-agent-run.md)의 logical call·attempt와 [6장](./06-context-compaction.md)의 context generation. 이 장을 마치면 전송 재시도, 모델 재질문, 도구 재실행을 서로 다른 예산과 복구 절차로 분리할 수 있다.

## retry budget과 effect identity를 분리한다

재시도를 할지 말지는 에러 이름 하나만 보고 결정할 수 없다. 지금 하려는 일이 아까 묻던 질문에 새 네트워크 전송 시도(`transport attempt`)만 하나 더 붙이는 일인지, 끊긴 직전 스트림이 이미 외부 도구 실행을 출발시켰는지, 그리고 그 도구의 처리 결과를 상대방에게 조회할 수 있는지를 한꺼번에 따져야 한다.

```python
# 의사 코드: NewAttempt와 객체 필드는 retry policy의 계약을 나타낸다.
def retry_model(req, last_attempt, ledger, budget):
    if budget.exhausted or ledger.cancel_requested:
        return "stop"
    if last_attempt.tool_call_dispatched:
        return "reconcile_tool_effect_first"
    if not last_attempt.error.retryable:
        return "fail"
    return NewAttempt(logical_request_id=req.id,
                      context_generation=req.context_generation)
```

|바뀌는 것|유지해야 하는 것|새 logical request가 필요한 경우|
|---|---|---|
|provider request ID, attempt 번호, backoff|의도, prompt digest, context generation|사용자 steer, 도구 결과 합류, 정책상 새 질문|
|tool attempt 번호|logical call, action digest, idempotency key|대상·인수·행동이 달라짐|
|route/endpoint|tenant·권한·데이터 경계|route가 의미 자체를 바꿈|

실제 강제 종료 실험 두 가지를 대조해 보면 이 차이가 한눈에 들어온다. 요청을 보낸 쪽의 화면에 찍힌 에러는 둘 다 똑같은 `connection lost`(연결 끊김)였다. 하지만 첫 번째 실험은 상대방이 반영하기 직전에 끊겨 장부에 `prepared`(준비됨), 영수증 없음, 반영 횟수 `apply_count=0`이 남았고, 두 번째 실험은 반영 직후 답장만 오다가 끊겨 영수증 존재, `apply_count=1`이 남아 있었다. 첫 번째는 같은 중복 방지 열쇠(`key`)로 재시도해 깔끔히 1회 반영으로 끝났고, 두 번째 역시 중복 차단 덕분에 재전송 뒤에도 1회 반영을 지켰다. 여기서 꼭 기억할 교훈은 분명하다. **모델 호출 재시도 예산(`model retry budget`)이 아직 남아 있다는 사실이 곧 외부 도구를 다시 쏘아도 된다는 허가증은 아니다.**

“모델 호출이 실패했으니 한 번 더 보내자”는 말은 실무에서 너무 위험할 만큼 짧다. 도대체 어떤 요청을, 몇 번 문맥 세대로, 어느 모델 경로에, 얼마의 비용 한도 안에서 다시 보낸다는 말인가? 끊긴 첫 스트림이 이미 답변 글자 절반을 화면에 찍어 놓지는 않았는가? 그 와중에 도구 실행기가 이미 바깥으로 출발하지는 않았는가? 사용자가 그사이 취소 버튼을 누르지는 않았는가? 두 번째 시도에서 나온 모델 답변이 첫 번째와 달라져도 똑같은 성공으로 쳐도 되는가? 결국 재시도는 네트워크 코드 구석의 예외 처리 몇 줄이 아니라 `AgentRun`의 정체성을 다시 세우는 핵심 설계다.

그래서 이 장은 **논리 모델 요청(`logical model request`)**과 **전송 시도(`request attempt`)**를 두 겹으로 나눈다. 앞의 것은 이번 단계에서 모델에게 물으려던 ‘질문 한 건’이고, 뒤의 것은 그 질문을 실제 네트워크와 모델 제공자에 실어 보낸 ‘전송 한 번’이다. 이 둘을 한 번호로 뭉뚱그리면 요금 계산, 중복 실행, 취소 처리, 관측 지표, 사용자 화면의 대화록이 한꺼번에 엉켜 버린다.

## 8.1 EOF가 온 순간 무엇을 알 수 있는가

모델이 화면에 “설정 파일을 확인했고 다음 순서로 배포…”까지 글자를 찍다가 갑자기 스트림 끝(`EOF`, 연결 끊김)을 만났다고 해 보자. 화면에는 덜 끝난 문장 반쪽이 덩그러니 남아 있다. 이 현상 하나만 보고서는 아래 세 가지 가능성 가운데 어느 것이 진실인지 절대 단정할 수 없다.

1. 모델 제공자 서버가 문장 생성 자체를 끝마치지 못하고 멈췄다.
2. 모델 제공자는 끝까지 다 만들었지만 마지막 완료 이벤트 패킷만 네트워크에서 유실됐다.
3. 모델이 텍스트 뒤에 도구 호출 항목을 이미 내보냈고, 우리 실행기가 그것을 받아 도구를 돌리기 시작했다.

그렇기 때문에 `연결 끊김(EOF) → 무조건 재시도`는 언제나 안전한 공식이 될 수 없다. 아직 순수한 자연어 텍스트만 오가던 스트림이었다면 새 전송 시도를 띄워도 무방하다. 하지만 끊긴 스트림에서 나온 도구 호출 조각이 이미 라우터와 실행 경계를 넘어갔다면, 아무 확인 없이 띄운 두 번째 모델 호출이 또 다른 도구 제안을 내놓으면서 아까 출발한 첫 작업과 정면으로 경주(`race`)를 벌이게 된다. 바깥을 바꾸는 쓰기 작업이 걸려 있다면 반드시 13장에서 다룰 논리 호출과 외부 효과 대조가 먼저 이루어져야 한다.

```mermaid
sequenceDiagram
  participant S as Step owner
  participant P as Provider
  participant L as Attempt ledger
  participant R as Tool router
  S->>L: logicalRequest=m-41, attempt=1
  S->>P: prompt digest d17, context generation g8
  P-->>S: partial text / item
  alt response.completed 이전 EOF
    S->>L: attempt=1 stream_error
    S->>S: retry eligibility 판정
    S->>L: attempt=2, same logical request
    S->>P: 새 transport request
  else tool item 이미 dispatch됨
    S->>R: logical call identity를 별도 원장화
    S->>L: model retry와 effect retry를 분리
  end
```

## 8.2 코드가 말하는 범위

Codex의 고정 공개 커밋 코드를 열어 보면 샘플링 요청 루프가 전송 시도를 반복하면서 재시도 가능한 스트림 오류(`retryable stream error`)를 가려내고, 재시도가 허용되었을 때 대기 시각과 경과를 꼼꼼히 기록한다. [Codex sampling retry loop](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1361-L1468)

별도 파일로 분리된 재시도 정책은 최대 횟수 제한(`bounded retry`), 특정 연결 오류 재시도, 그리고 상한선이 걸린 지수 백오프 지연(`capped exponential delay`)을 정의한다. [Codex response retry policy](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/responses_retry.rs#L1-L150)

이 코드를 읽을 때 놓치지 말아야 할 핵심은 “에러가 나면 알아서 다시 보낸다”가 아니라 “정확히 어떤 오류만 재시도 자격을 얻으며, 어느 조건에서만 다음 시도의 문을 열어 주는가”다. 네트워크 전송 재시도가 성공했다고 해서 모델 제공자가 아까와 글자 하나 안 틀리는 똑같은 답변이나 도구 제안을 돌려준다는 보장은 없다. 더군다나 모델 스트림 재시도 코드가 원격 도구 서버의 외부 효과를 원자적으로 묶어 주거나 되돌려 주지는 못한다.

이어지는 스트림 이벤트 루프 코드는 공식 종료 신호인 `response.completed`가 도착하기 전에 연결이 끊기면(`EOF`) 이를 정상 종료가 아닌 스트림 오류로 판정하고, 사용자 취소 신호가 오면 대화 차례 중단(`turn abort`)으로 전환한다. [Codex stream event loop](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L2296-L2520)

또한 통합 테스트 코드는 정해진 모의 시나리오에서 스트림 오류가 난 뒤에도 세션이 먹통이 되지 않고 다음 새 대화 차례(`turn`)를 정상적으로 열 수 있음을 검증한다. [stream recovery test](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/tests/suite/stream_error_allows_next_turn.rs#L21-L120) 세션 회복력을 확인하는 좋은 테스트지만, 이 테스트 하나로 모든 제공자 장애나 반쯤 실행된 외부 도구의 안전까지 다 증명되었다고 부풀려서는 안 된다.

## 8.3 네 종류의 retry를 섞지 말 것

현장에서 사람들이 똑같이 ‘재시도’라고 부르는 동작은 실제로 아래 네 가지 서로 다른 계층의 일이다.

| 이름 | 안정적인 identity | 다시 해도 되는 조건 | 흔한 오해 |
|---|---|---|---|
| transport retry | request attempt | 아직 요청 결과를 확정 못 함 | 네트워크 retry가 model determinism을 준다 |
| model retry | logical model request | budget·cancel·context revision이 허용 | 새 답은 같은 답이다 |
| tool retry | logical tool call | receiver dedup/조회 가능 | timeout은 미실행이다 |
| workflow resume | checkpoint/work item | checkpoint와 policy가 현재도 유효 | 재개가 함수 중간부터 시작한다 |

특히 **모델 재시도**와 **도구 재시도**는 기록해야 할 장부 항목 자체가 다르다. 모델 재시도는 프롬프트 해시, 모델 이름, 제공자 버전 힌트, 디코딩 온도 설정, 소비 토큰 수를 남긴다. 반면 도구 재시도는 행동 내용 해시, 중복 방지 열쇠, 수신자 영수증, 최종 효과 처분 상태를 남긴다. 만약 로그에 `retry_count = 2`라는 숫자 하나만 덩그러니 적어 두면, “모델에게 두 번 다시 물었지만 안내 메시지는 딱 한 번만 보냈다”와 “모델은 한 번만 불렀는데 안내 메시지를 두 번 중복 발송했다”를 구별할 방법이 사라진다.

## 8.4 문맥이 움직이면 같은 요청이 아니다

1차 모델 호출이 실패하고 몇 초 숨을 고르는 사이에 사용자가 추가 지시(`steer`)를 입력하거나, 병렬로 돌던 다른 도구 결과가 도착하거나, 기억 항목이 삭제되거나, 보안 정책 버전이 올라갈 수 있다. 이때 “무조건 1차 시도의 옛 프롬프트를 그대로 복사해 다시 보내자”는 것도 위험하고, “무조건 최신 문맥으로 갈아 끼워 보내자”는 것도 애매하다. 앞의 방식을 택하면 방금 철회된 옛 권한이나 낡은 정보를 다시 밀어 넣게 되고, 뒤의 방식을 택하면 1차 시도와 2차 시도를 같은 요청의 재시도로 비교할 기준이 사라진다.

그래서 실행 장부에는 논리 요청과 개별 시도를 아래처럼 두 단으로 나누어 적는다.

```text
LogicalModelRequest {
  run_id, turn_id, step_id, context_generation,
  prompt_digest, tool_schema_digest, model_route,
  decoding_config_digest, retry_budget
}
ModelAttempt {
  logical_request_id, attempt_no, transport_route,
  started_at, first_event_at, terminal_event_at,
  outcome, error_class, usage, provider_revision_hint
}
```

만약 재시도 직전에 `context_generation`(문맥 세대)이 바뀌었다면 실행기는 두 갈래 중 하나를 명시적으로 택해야 한다. 첫째, 기존 스냅샷 기준의 재시도로 그대로 보내되 돌아온 제안을 현재 최신 정책 상태에 비추어 엄격히 재심사하는 길이다. 둘째, 기존 논리 요청은 종료(`terminal`)로 깨끗이 닫고 바뀐 새 문맥 세대 위에서 새로운 논리 요청 번호를 발급하는 길이다. 어느 길을 택했는지 기록해 두어야 성능 실험을 할 때도 순수 네트워크 재시도 효과와 문맥 변경 효과가 뒤섞이지 않는다.

## 8.5 backoff는 예의가 아니라 overload 제어다

외부 모델 서버가 휘청거릴 때 곧바로 재시도를 퍼붓는 일은 쓰러진 사람 등에 짐을 더 얹는 격이다. 대기 시간을 두 배씩 늘려 가는 지수 백오프(`exponential backoff`)는 상대 서버에 대한 막연한 예의가 아니라 **연쇄 붕괴를 막는 과부하 제어 장치**다. 콘서트 예매 서버가 잠깐 멈췄을 때 수만 명이 정확히 ‘2초 뒤, 4초 뒤’에 박자를 맞춰 동시에 새로고침을 누르면 서버는 영영 살아나지 못한다. 여기에 사람마다 무작위로 0.1–0.7초씩 박자를 흩뜨리는 지터(`jitter`, 무작위 흔들림)를 섞어 주어야 동시 재폭주를 흩어 놓을 수 있다. 물론 백오프 하나만 넣었다고 모든 고객사가 공평해지는 것은 아니므로 테넌트별 예산, 대기열 입장 제한, 회로 차단기, 제공자 속도 제한(`rate limit`)과 한 세트로 맞물려 돌아가야 한다.

| 신호 | 즉시 재시도의 위험 | 더 나은 반응 |
|---|---|---|
| connect reset | 일시 장애일 수 있음 | bounded exponential backoff + jitter |
| 429/rate limit | shared quota 고갈 | retry-after 존중, tenant budget 차감 |
| 5xx surge | provider overload | circuit breaker와 admission 조절 |
| client cancel | 사용자가 더 이상 원하지 않음 | 새 attempt 금지, in-flight 상태 분리 |
| EOF after partial item | 결론 불명 | item/dispatch ledger 확인 후 재개 결정 |
| auth/policy deny | 일시 오류가 아님 | retry하지 말고 명시적으로 종료 |

워크플로 엔진인 Temporal SDK의 코드를 보면 하위 네트워크 전송 재시도(`gRPC retry`)와 상위 업무 단계 재스케줄링을 철저히 분리해 다룬다. [Temporal TypeScript retry classification](https://github.com/temporalio/sdk-typescript/blob/1327f2d5ae77210555bbafc01fbdeaca3e9499eb/packages/client/src/grpc-retry.ts#L109-L167) 이 설계 감각을 빌려 오면, 클라이언트 쪽 재전송 루프를 아무리 정교하게 짜더라도 상대방 수신 서버의 업무상 중복 방지(`business idempotency`)를 대신 만들어 주지는 못한다는 사실이 더욱 또렷해진다.

## 8.6 실습: 같은 seed가 같은 실행을 뜻하지 않는 이유

작은 실험을 하나 직접 설계해 보자. 똑같은 프롬프트에 똑같은 난수 시드(`seed`)를 주고 두 번의 호출 시도를 보낸다. 설령 돌아온 답변 글자가 우연히 같더라도 그사이 모델 제공자의 내부 리비전 힌트(`provider_revision_hint`), 도구 스키마 해시, 문맥 세대가 달라졌다면 엄밀히 같은 조건의 재현 실험이 아니다. 반대로 두 시도의 답변 문장이 조금 달라졌더라도 뒤단의 정책 문지기가 위험한 제안을 둘 다 똑같이 차단(`deny`)했다면, 바깥세상의 안전이라는 관점에서는 두 실행 모두 완벽하게 일관된 결과를 낸 셈이다.

실험 장부에는 최소한 아래 여섯 가지를 빠짐없이 적는다.

1. 입력 메시지 항목들의 정렬 순서와 프롬프트 해시
2. 모델 라우팅 경로, API 버전, 호출 시각, 제공자가 돌려준 서버 지문(`fingerprint`)
3. 온도(`temperature`), `top-p`, 시드 적용 규칙, 최대 출력 토큰 제한
4. 도구 명세서와 도구 선택 강제 옵션(`tool_choice`), 병렬 도구 호출 허용 여부
5. 시도별 첫 토큰 도착·연결 끊김(`EOF`)·정상 완료 시각과 청구 토큰 사용량
6. 각 시도에서 나온 도구 호출 제안과 그 뒤의 입장 허가·외부 효과 확정 상태

이렇게 적어 두면 두 시도를 비교할 때 토씨 하나 안 틀리는 문자열 일치에만 매달리지 않고 제안된 행동 묶음, 정책 허용·거부 결과, 논리 호출 건수, 실제 발급된 외부 영수증 수, 총비용으로 입체적인 비교를 할 수 있다. 이 실험 틀은 10장의 확률적 제어 평가로 곧장 이어진다.

## 8.7 고장 주입 표

| 장면 | 관찰해야 할 oracle | 결코 추정하면 안 되는 것 |
|---|---|---|
| 첫 token 전 connection failure | attempt=1의 error class, attempt=2 생성 | provider가 아무 계산도 안 했다 |
| partial text 뒤 EOF | `response.completed` 부재, transcript 상태 | partial text가 최종 답이다 |
| tool item 직후 EOF | router admission/dispatch event | 도구가 실행되지 않았다 |
| retry 중 사용자 cancel | 이후 attempt admission 없음 | remote provider가 즉시 중단했다 |
| policy revision 변경 | old request를 새 action으로 commit하지 않음 | retry가 자동으로 최신 권한을 쓴다 |
| 429 burst | retry budget·queue delay·tenant fairness | backoff가 SLA를 보장한다 |

## 8.8 실무 체크리스트

- [ ] 논리 모델 요청 번호와 개별 네트워크 전송 시도 번호를 별도 식별자로 기록한다.
- [ ] 일시적 네트워크 오류(`retryable error`)와 권한 거부·사용자 취소·스키마 문법 오류를 명확히 갈라놓는다.
- [ ] 프롬프트·도구 스키마·문맥 및 정책 세대를 매 시도 기록과 한 묶음으로 박제한다.
- [ ] 중간에 끊긴 미완성 스트림 조각을 최종 완료된 답변처럼 대화록에 확정 저장하지 않는다.
- [ ] 모델 재시도 예산과 외부 도구 재시도 예산·지표를 서로 섞지 않고 분리한다.
- [ ] 대기 시간(`backoff`) 계산에 무작위 지터, 최대 대기 상한선, 테넌트·제공자별 예산을 함께 건다.
- [ ] 스트림 단절(`EOF`)과 사용자 취소 신호가 동시에 부딪히는 경합 상황을 고장 테스트로 검증한다.

## 8.9 비보장

아무리 정교한 재시도 정책도 일시적인 네트워크 흔들림을 완화해 줄 뿐, 정확히 한 번의 모델 생성이나 정확히 한 번의 외부 작업 반영(`exactly-once`)을 보장하지는 못한다. 난수 시드 고정, 온도 0 설정, 응답 캐시 역시 모델 제공자의 백엔드 업데이트나 라우팅 변경, 실시간 문맥 변화를 멈추게 하지는 못한다. 에이전트 안전을 지키는 최후의 보루는 모델 호출 재시도 루프가 아니라 **도구 입장 문지기와 수신자 영수증**이다.

## 8.10 비용 예산과 재시도의 정치학

재시도는 실패한 그 요청 하나만의 요금 문제로 끝나지 않는다. 제공자 서버가 부분 장애를 겪는 동안 공격적인 클라이언트 하나가 미친 듯이 재시도를 쏟아 내어 공용 할당량(`shared quota`)을 독식하면, 얌전히 기다리던 다른 고객사(`tenant`)의 정상 요청까지 줄줄이 밀려난다. 그렇기 때문에 재시도 예산은 개별 `Run` 단위에만 두지 말고 고객사별·모델 제공자별·전역 대기열 단위로 촘촘히 계단을 내려가며 걸어야 한다. “이건 아주 중요한 VIP 작업이다”라는 이유 역시 무제한 자동 재시도의 면죄부가 아니라, 담당자에게 즉시 경보를 올리거나(`escalation`) 예비 모델 경로로 우회할 근거가 되어야 한다.

| budget | 끊어야 할 폭주 | 기록할 값 |
|---|---|---|
| per attempt | runaway stream reconnect | elapsed, tokens, error class |
| per run | 한 사용자 요청의 비용 폭발 | attempts, cumulative usage |
| per tenant | noisy neighbor | admitted/denied/deferred |
| per provider | outage fan-out | 429/5xx, breaker state |
| global | control plane 자기 보호 | queue depth, tail wait |

재시도 한도를 다 쓰고 멈춰 설 때도 사용자 화면에 불친절하게 “오류 발생” 네 글자만 던져서는 곤란하다. 마지막으로 확인된 단계, 앞서 출발한 외부 작업의 완료 여부를 아직 모르는지(`unknown`), 안전하게 이어서 진행하려면 어떤 확인이 필요한지를 솔직하게 안내해야 한다. 특히 끊긴 시도 안에 도구 호출 제안이 들어 있었다면, 새 모델 호출을 띄우기 전에 직전 제안의 출발 여부부터 반드시 대조해야 한다.

## 8.11 replay와 재현의 차이

당시 보냈던 모델 요청 바이트를 고스란히 녹화해 두었다고 해서 한 달 뒤에 똑같은 결과를 그대로 재현(`replay`)할 수 있는 것은 아니다. 만료된 인증 비밀키, 현재 시각, 외부 검색 결과, 도구 응답, 제공자의 모델 가중치가 이미 달라졌을 수 있기 때문이다. 녹화된 재실행 픽스처(`replay fixture`)의 진짜 가치는 외부 모델 서버에서 똑같은 문장을 다시 뽑아내는 데 있지 않고, **우리 실행기의 이벤트 순서 처리·재시도 상태 전이·예산 차단기가 한 치의 오차 없이 결정론적으로 작동하는지 검증**하는 데 있다. 실제 운영 사고 원본 기록과 민감 정보를 덜어 낸 테스트용 재현 픽스처를 같은 이름으로 섞어 부르지 않는 편이 좋다.

모델 출력 문장이 매번 조금씩 달라진다고 해서 검증을 포기할 이유는 없다. 대신 어떤 출력이 오더라도 절대 깨지면 안 되는 시스템 불변식을 검증 기준으로 못 박는다. 예를 들어 “`response.completed` 없이 스트림이 끊기면 화면에 절대 성공 배지를 띄우지 않는다”, “취소 신호가 접수된 뒤에는 새 전송 시도가 절대 열리지 않는다” 같은 약속은 모델이 무슨 말을 하든 100% 재현하고 검증할 수 있는 단단한 계약이다.

### 재시도 결정을 사용자 언어로 번역하기

사용자가 화면에서 마주하는 안내 문구는 “재시도 2회 실패” 같은 개발자 로그가 아니라 “답변을 받아오던 연결이 끊겼으며, 방금 요청한 작업이 반영되었는지 확인하고 있습니다”처럼 다음 행동을 돕는 말이어야 한다. 단순 답변 글자 전송만 끊긴 것인지, 실제 외부 작업 결과가 미확정(`unknown`)인지, 자동 재시도 여유분이 남았는지를 가려 보여 주어야 사용자가 답답한 마음에 똑같은 요청을 새로 입력해 중복 사고를 일으키는 일을 막을 수 있다.

## 8.12 소스 디깅: retry loop의 네 경계

소스 코드에서 재시도 루프를 해부할 때는 논리 요청 객체 생성, 에러 종류 분류, 백오프 및 예산 차감, 새 전송 시도 입장 허가라는 네 군데 검문소를 차례로 찾는다. 프롬프트 해시가 똑같더라도 재시도 때마다 우회 경로(`route`)와 제공자 응답 번호는 새로 바뀔 수 있다. 무엇보다 도구 제안이 이미 실행기로 넘어갔다면 모델 재호출보다 외부 효과 상태 대조(`effect reconciliation`)가 무조건 앞선다.

```text
retryable = transport_class 허용 ∧ budget_remaining ∧ not_cancelled
          ∧ context_generation unchanged ∧ no_unreconciled_effect
```

[sampling loop](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1361-L1468) 코드에서는 시도 번호가 어디서 하나씩 올라가는지 확인하고, [retry policy](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/responses_retry.rs#L1-L150)에서는 재시도 허용 오류 분류와 최대 지연 시간 상한을 확인하며, [stream loop](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L2296-L2520)에서는 연결 단절(`EOF`)과 취소 신호가 각각 어떤 종료 상태로 귀결되는지 대조한다.

할당량 초과를 알리는 `429` 에러와 도구 출발 직후에 터진 응답 시간 초과를 똑같은 `retryable = true` 스위치 하나로 뭉뚱그려 처리해서는 절대 안 된다.

직접 짜 보는 실습용 가짜 서버(`stub`)에서는 네 가지 고장을 차례로 내보낸다. 글자 몇 개를 보낸 뒤 연결 끊기(`EOF`), 완료 직전 취소 끼워 넣기, `Retry-After` 헤더가 달린 `429` 응답 보내기, 도구 호출 항목 직후 연결 끊기다. 반쪽짜리 텍스트가 최종 답변으로 둔갑하지 않는지, 취소 뒤에 새 시도가 열리지 않는지, 미확인 외부 효과가 걸려 있을 때 무작정 재호출을 멈추고 보류하는지 확인한다. 장부에는 논리 요청·시도 번호, 문맥 세대, 해시 지문, 전송 경로, 오류 분류, 대기 시간과 누적 예산 소모량을 한 줄로 남긴다.
