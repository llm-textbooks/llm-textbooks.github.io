# 5장. 토크나이저·채팅 템플릿·도구 스키마: 모델이 실제로 읽는 계약

> **이 장의 킥** — 언어 모델은 파이썬 함수나 JSON Schema 문서를 직접 읽는 것이 아니라 채팅 템플릿과 토크나이저라는 ‘번역기’가 잘게 쪼갠 정수 번호열만 읽는다. 템플릿 공백 하나나 스키마 잘림 위치 하나가 모델 눈에는 아예 다른 프로그램으로 보이며, 문법이 맞는 JSON이라도 끝까지 완결되기 전에는 실행 명령이 될 수 없다.
>
> - **왜 읽는가:** “개발 환경에선 잘 부르던 도구를 운영 서버에선 왜 인자를 틀리지?”, “내 토큰 계산으론 남았는데 모델 서버는 왜 한도 초과라며 거절하지?”, “잘린 JSON을 자동 복구해 실행했다가 왜 사고가 났지?”에 대한 정확한 해답을 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 도구 호출 실패율이 갑자기 튀거나 모델·템플릿 버전을 바꿀 때마다 프롬프트 동작이 흔들리는 원인을 잡고 싶을 때 · **건너뛰어도 될 때** — 단일 요청의 토큰·스키마 계약은 안정되어 있고 긴 대화를 압축할 때 중요 상태가 증발하는 문제를 풀어야 한다면 [6장](./06-context-compaction.md)으로 넘어가도 좋다.

> 선수 지식: [4장](./04-context-assembly.md)의 context generation. 여기서는 조립된 객체가 문자열·토큰·도구 제안으로 바뀌는 경계와, 유효한 JSON이 곧 실행 허가가 아닌 이유를 추적한다.

도구 호출이 깨졌을 때 “언어 모델이 JSON 문법을 제대로 못 맞췄네”라고 넘어가면 진짜 원인의 절반을 놓치게 된다. 언어 모델은 파이썬 딕셔너리나 JSON Schema 문서를 사람 눈처럼 직접 읽지 않는다. 대신 대화 템플릿(`chat template`)이 빚어낸 긴 문자열이나 모델 제공자가 직렬화한 전송 형식(`wire format`)을 잘게 쪼갠 **정수 번호열(토큰 열)**로 읽는다. 똑같은 대화 내용과 똑같은 도구 객체를 넣었더라도 토크나이저 버전, 대화 템플릿, 특수 토큰 규칙, 도구 설명문, 길이 잘림(`truncation`) 위치 가운데 하나만 달라지면 모델 눈앞에 도착하는 입력은 완전히 다른 글이 된다.

그래서 이 장은 토큰화(`tokenization`)를 본론에 들어가기 전의 사소한 밑준비로 다루지 않는다. 에이전트 시스템에서 토크나이저와 스키마 렌더러는 **실행 권한을 주지는 않지만 모델이 구사할 수 있는 행동 어휘를 결정하는 번역기(컴파일러) 경계**다. 이 번역 과정을 들여다보지 않으면 “분명히 도구 목록을 넣어 줬는데 왜 한 번도 안 부르지?”, “실험실에서는 잘 나오던 JSON이 운영 서버에만 올리면 왜 깨지지?”, “내 계산으로는 토큰 예산이 넉넉한데 모델 서버는 왜 한도 초과라며 거절하지?” 같은 현장의 단골 미스터리를 풀 수 없다.

## 5.1 실패 장면: 같은 스키마가 다른 프로그램이 된다

운영 서버에 코드를 올리는 배포 도구 하나를 예로 들어 보자.

```json
{
  "name": "deploy",
  "description": "승인된 revision만 배포한다.",
  "parameters": {
    "type": "object",
    "properties": {"revision": {"type": "string"}},
    "required": ["revision"],
    "additionalProperties": false
   }
}
```

사내 테스트 환경에서는 템플릿 A가 이 명세서를 `<tool>…</tool>` 태그 안에 빠짐없이 감싸서 프롬프트에 넣었다. 그런데 실제 운영 환경에서는 템플릿 B가 글자 수를 아낀다며 `description` 줄을 빼 버리고 `revision` 항목도 꼭 채우지 않아도 되는 선택 입력처럼 느슨하게 풀어 적었다. 겉보기에는 두 환경 모두 똑같은 `deploy` 도구를 등록한 것 같지만, 모델이 실제로 건네받은 토큰 번호열은 전혀 다르다. 설상가상으로 모델이 `{"revision":"abc"`까지 출력하다가 최대 길이 제한에 걸려 문장이 뚝 끊겼는데, 친절한 파서(`parser`)가 닫는 괄호 `}`를 임의로 보태 복구하고 실행기가 그 반쪽짜리 인자를 그대로 실행해 버린다면 어떻게 될까? 이런 사고는 모델의 환각(`hallucination`) 탓이 아니라 렌더러·파서·실행기 사이의 번역 계약이 깨진 탓이다.

| 층 | 입력 | 출력 | owner | 대표 실패 |
|---|---|---|---|---|
| schema normalization | callable/dict | canonical tool schema | framework adapter | required/description drift |
| template rendering | roles, tools, docs | text/wire representation | tokenizer/template owner | role marker·escaping 오류 |
| tokenization | rendered input | input IDs, masks | tokenizer/provider adapter | special token 중복·count 불일치 |
| generation parsing | output IDs/text | proposed call | output parser | partial JSON accepted |
| tool admission | proposed call | admitted/rejected | registry/policy | schema를 authority로 오독 |
| execution | admitted call | observation/effect | executor/receiver | parser success를 commit으로 오독 |

## 5.2 왜 토큰화가 에이전트 안전과 연결되는가

토크나이저는 글자를 조각내어 사전 번호(정수)로 바꾸는 사전이고, 대화 템플릿은 누가 한 말인지 무대 대본처럼 배역 이름표를 붙여 한 줄로 엮는 연출가다. 모델은 “사용자 메시지 객체”라는 추상 개념을 이해하는 것이 아니라, 그 대본이 정수 번호열로 바뀐 최종 결과만 읽는다. 이 토큰화 경계가 실제 서비스 운영과 안전에 직결되는 이유는 세 가지다.

1. **화자 구분(의미 경계)**: 모델이 한 말(`assistant`)과 도구가 돌려준 결과(`tool`)를 가르는 특수 표시자(`marker`)가 엇갈리면, 모델은 외부 도구가 가져온 낯선 문서를 자기 자신이 아까 내린 결론으로 착각한다.
2. **용량 계산(예산 경계)**: 화면에 찍힌 한글 글자 수가 아니라 모델 제공자 서버가 자기네 토크나이저로 센 토큰 개수가 입력 한도 통과 여부를 결정한다.
3. **실행 자격(검증 경계)**: 모델이 내놓은 번호열이 아무리 그럴듯한 JSON 모양을 띠고 있어도, 끝까지 완결되었는지·명세에 맞는지·권한이 있는지 세 관문을 통과하기 전까지는 어디까지나 ‘제안서’에 불과하다.

```mermaid
flowchart LR
  A[roles + messages + tools] --> B[schema normalize]
  B --> C[chat template render]
  C --> D[tokenizer / provider serializer]
  D --> E[input IDs + generation boundary]
  E --> F[model output IDs]
  F --> G[complete call parser]
  G --> H[schema validator]
  H --> I[policy / approval gate]
  I --> J[tool attempt]
  J --> K[receiver receipt]
```

위 흐름도에서 스키마 검증기(`schema validator`) 앞쪽에 놓인 단계들은 어느 것도 실행 허가증이 아니다. 토크나이저가 `deploy`라는 단어를 깔끔하게 번호로 바꿨다고 해서 보안 정책이 통과된 것이 아니며, 파서가 JSON 객체를 조립하는 데 성공했다고 해서 상대방 서버가 실제 작업을 반영(`commit`)한 것도 아니다.

## 5.3 실제 구현: Transformers의 템플릿 경계

오픈소스 라이브러리인 Hugging Face Transformers의 고정 커밋 코드를 열어 보면 이 번역 과정이 손에 잡히듯 드러난다. `apply_chat_template` 경로는 먼저 대화 배역과 메시지, 도구 목록을 Jinja 템플릿 엔진으로 렌더링해 하나의 문자열로 만든 다음 토크나이저를 부른다. 이때 템플릿 단계에서 이미 문장 시작·끝을 알리는 특수 토큰(`special token`)을 심어 넣었다면, 뒤따르는 토크나이저가 똑같은 특수 토큰을 한 번 더 겹쳐 넣지 않도록 정교하게 조율한다. [Transformers chat template tokenization](https://github.com/huggingface/transformers/blob/4da05482135896a529d5536c3c003102d36528a2/src/transformers/tokenization_utils_base.py#L2989-L3131)

도구 역시 파이썬 함수(`callable`)나 딕셔너리를 표준 JSON Schema 모양으로 다듬은 뒤 템플릿 렌더러에 넘긴다. [Transformers tool-schema rendering](https://github.com/huggingface/transformers/blob/4da05482135896a529d5536c3c003102d36528a2/src/transformers/utils/chat_template_utils.py#L498-L587)

이 코드가 직접 증명하는 사실은 대화 배역·도구·명세서가 렌더러라는 깔때기를 거쳐 토큰 배열로 바뀐다는 점이다. 세상의 모든 모델 제공자가 똑같은 전송 형식을 쓴다거나, 이 렌더러가 보안 권한까지 검사해 준다는 뜻은 아니다. 특히 파이썬 함수의 주석(`docstring`)과 타입 힌트를 읽어 자동으로 스키마를 뽑아내는 기능을 쓸 때는, 라이브러리 버전을 올리는 것만으로도 변환 규칙이 미묘하게 달라져 모델이 읽는 바이트 열이 바뀔 수 있음을 기억해야 한다.

모델이 생성할 구간을 표시하는 어시스턴트 마스크(`assistant mask`) 코드도 눈여겨볼 만하다. 문자열 상의 글자 범위를 토큰 위치 마스크로 옮기는 코드 안에는 길이 잘림(`truncation`) 경계가 함께 맞물려 있다. [Transformers assistant mask and truncation](https://github.com/huggingface/transformers/blob/4da05482135896a529d5536c3c003102d36528a2/src/transformers/tokenization_utils_base.py#L3132-L3157) 모델 훈련 단계에서는 이 마스크가 어긋나면 어느 토큰에 오차(`loss`)를 매길지가 뒤틀리고, 에이전트 서빙 단계에서는 똑같은 경계가 “모델에게 정확히 어디서부터 새 답변을 이어 쓰라고 신호를 주었는가”와 맞닿는다.

## 5.4 schema는 API 문서가 아니라 변화하는 입력이다

사람이 읽는 API 문서는 오타 하나를 고쳐도 프로그램 동작이 바뀌지 않지만, 모델에게 넣는 도구 스키마는 아래 항목 가운데 하나만 손대도 모델이 받는 입력 토큰 열 자체가 달라진다.

| 변경 | 모델 행동에 미치는 가능성 | 실행기에서 별도 확인할 것 |
|---|---|---|
| `required` 추가 | 모델이 누락 필드를 채우려 함 | validator가 실제 required를 강제하는가 |
| description 수정 | action 선택 확률 변화 | description을 권한 설명으로 쓰지 않는가 |
| enum 축소 | 유효 action space 감소 | stale proposal을 다시 검증하는가 |
| tool 제거 | model이 이전 대화의 이름을 다시 낼 수 있음 | unknown tool이 안전하게 거부되는가 |
| template revision 변경 | role/token boundary 변화 | digest가 context generation에 남는가 |
| tokenizer revision 변경 | IDs·length·special token 변화 | provider count와 local count를 구분하는가 |

그렇기 때문에 운영 시스템에서는 도구 스키마를 정적인 설명서가 아니라 실시간 실행 설정값(`runtime configuration`)으로 다루어야 한다. 도구 묶음 해시(`toolset_digest`), 대화 템플릿 버전, 토크나이저 식별자, 렌더러 버전을 모두 4장에서 본 문맥 세대(`context generation`) 기록에 함께 묶어 둔다. 모델이 뱉어 낸 출력 텍스트만 달랑 저장해 두면 “어제까지 잘 쓰던 인자 이름을 왜 오늘 갑자기 틀렸지?”라는 질문 앞에서 원인을 되짚을 방법이 없다.

## 5.5 실습: schema/template drift를 검출하는 contract test

아래 계약 테스트는 특정 모델의 토크나이저에 종속되지 않고도 스키마 변경이 실행 문맥에 제대로 반영되는지 확인하는 최소 안전망이다. 실제 운영 환경에서는 프롬프트 원문을 아무 로그에나 남기지 말고 접근 권한이 걸린 보관소에만 둔다.

```python
# 의사 코드: render_tools·deploy_schema·build_context·validate는 예시 fixture다.
def test_tool_contract_changes_are_visible():
    schema_v1 = render_tools([deploy_schema(required=["revision"])])
    schema_v2 = render_tools([deploy_schema(required=["revision", "environment"])])
    assert sha256(schema_v1).hexdigest() != sha256(schema_v2).hexdigest()

    ctx1 = build_context(template="v4", tools=schema_v1)
    ctx2 = build_context(template="v4", tools=schema_v2)
    assert ctx1.toolset_digest != ctx2.toolset_digest
    assert validate({"revision": "a"}, schema_v2).is_error
```

이 짧은 테스트가 보증하는 것은 렌더러와 검증기가 스키마 버전 `v1`과 `v2`의 차이를 놓치지 않고 구별한다는 사실이다. 물론 이 테스트가 통과했다고 해서 모델이 언제나 완벽한 인자를 채워 낸다거나 바뀐 스키마가 쓰기 편하다는 뜻까지 증명되지는 않는다. 여기에 더해 옛 세대(`ctx1`)에서 만들어진 행동 제안서를 새 도구 명세(`schema_v2`)가 깔린 실행기에 밀어 넣었을 때 버전 불일치로 즉시 거절되는지 확인하는 고장 테스트를 한 줄 더 붙여야 안전하다.

## 5.6 partial JSON은 valid-looking과 executable의 차이다

실시간 스트리밍 환경에서 모델 출력은 조각(`delta`) 단위로 뚝뚝 끊어져 도착한다. `{"path":"prod`처럼 아직 덜 끝난 문자열 조각을 사용자 화면에 타자기처럼 미리 보여 주는 것은 괜찮지만, 실행기로 넘기는 일은 절대 금물이다. 스트림 조각이 실행 문턱을 넘기 전에는 반드시 아래 네 겹의 울타리를 차례로 통과해야 한다.

```text
stream delta -> complete response item?
  no  -> display as partial only
  yes -> JSON parse?
          no  -> structured error observation
          yes -> schema valid?
                  no  -> rejected observation
                  yes -> current policy / target checks
```

pi-agent 코드를 보면 모델 응답이 길이 한도(`length` 사유)에 걸려 도중에 멈췄을 때, 설령 겉보기에 JSON 괄호가 우연히 맞아 파싱이 되더라도 불완전한 도구 호출로 간주해 에러 처리하고 실행을 원천 차단하는 울타리를 둔다. [pi-agent truncated-call fence](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L220-L240) “JSON 파서가 에러를 안 냈다”는 조건보다 “통신 규약상 모델이 행동 제안 한 건을 온전히 끝마쳤는가”가 훨씬 더 엄격하고 우선하는 기준임을 잘 보여 준다.

## 5.7 token budget: 숫자는 하나가 아니다

대시보드에 `입력 토큰 = 12,000`이라는 숫자가 찍혔을 때, 우리는 습관처럼 하나의 절대적인 길이라고 믿기 쉽다. 하지만 현장에서 돌아다니는 ‘토큰 수’는 누가 언제 쟀느냐에 따라 최소 네 가지 서로 다른 숫자로 갈라진다.

| 숫자 | owner | 좋은 용도 | 나쁜 용도 |
|---|---|---|---|
| local estimate | client/history | compaction의 사전 경보 | provider hard limit 판정 |
| tokenizer IDs 길이 | local tokenizer | 같은 revision의 regression | 다른 provider 청구 예측 |
| provider usage | provider response | 비용·실제 요청 관측 | 숨은 server-side context 설명 |
| configured context window | model configuration | 최대 예산 계획 | 실제 현재 사용량 추정 |

여행 가방 무게에 비유해 보자. 집에서 손저울로 대충 재 본 무게(`local estimate`), 내 체중계에 올려 본 수치(`local tokenizer`), 공항 체크인 카운터의 공식 저울에 찍힌 무게(`provider usage`), 그리고 항공사가 규정한 수하물 허용 한도(`configured context window`)는 서로 조금씩 다를 수밖에 없다. Codex 역시 현재 활성 사용량, 압축 대상 범위, 전체 창 한도와 대화 이력 기반 추정치를 서로 다른 값으로 분리해 다룬다. [Codex context-window policy](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/context_window.rs#L52-L120) 여기서 얻을 실무 교훈은 분명하다. 로컬 추정치 숫자 하나를 절대적인 법칙처럼 믿지 말고 미리 짐을 줄이는 예비 경보음으로만 쓰되, 최종 통과·거절 판정은 공항 카운터에 해당하는 모델 제공자의 공식 응답을 기준으로 삼아야 한다.

## 5.8 관측과 보안

도구 설명문(`description`)이나 인자 속에는 사내 비공개 서버 주소, 데이터베이스 테이블 이름, 권한 구조 힌트가 은근슬쩍 들어가는 경우가 많다. 디버깅을 편하게 하겠다며 렌더링된 프롬프트 전문을 일반 관측 시스템에 통째로 쏟아 넣으면 보안 경계가 단번에 무너진다. 반대로 보안을 이유로 아무 기록도 남기지 않으면 템플릿이 바뀌어 터진 사고를 영영 재현할 수 없다. 해법은 ‘전부 공개’나 ‘전부 삭제’의 극단이 아니라 기록 계층마다 역할을 나누는 것이다.

| 기록층 | 저장할 것 | 피할 것 |
|---|---|---|
| metric | bounded tool kind, validation outcome, token bucket | raw args, run ID, prompt |
| trace | context generation, schema digest, decision code | secret, full user document |
| audit artifact | 접근 제어된 rendered artifact/reference | 무기한 공개 로그 |
| receiver ledger | effect ID, idempotency key, disposition | model reasoning 원문 |

Prometheus가 가짓수가 무한히 늘어나는 고카디널리티(`high-cardinality`) 꼬리표를 피하라고 경고하는 것도 서버 비용 때문만이 아니다. [Prometheus labels](https://prometheus.io/docs/practices/naming/#labels) 프롬프트 조각이나 도구 인자를 지표 꼬리표로 넣는 순간, 사내 모든 사람이 조회하는 모니터링 화면 전체로 민감 데이터가 복제되어 퍼지기 때문이다.

## 5.9 fault injection과 복구

번역 경계가 튼튼한지 확인하려면 아래 여섯 가지 어긋남을 일부러 주입해 본다.

| 주입 | oracle | 복구/차단 |
|---|---|---|
| template revision 변경 | rendered digest 변화 | 새 generation, old proposal 재검증 |
| tokenizer special token 중복 | IDs regression 실패 | tokenizer 호출 옵션 수정 |
| required field drift | validator rejection | 모델에 structured error, replan |
| truncated tool call | terminal item 없음/length reason | 실행 금지, 새 model attempt |
| provider count 불일치 | provider usage와 local estimate 분리 기록 | hard-limit owner의 결과를 따름 |
| schema에 없는 도구명 | registry rejection | unknown call을 실행하지 않음 |

이 장이 보장하지 않는 한계도 명확히 그어 두자. JSON Schema 검증을 통과했다는 사실은 업무상 실행 권한이 있다는 뜻이 아니며, 스키마가 빈틈없다고 해서 상대방 서버의 외부 효과가 원자적으로 처리된다는 뜻도 아니고, 토큰 개수가 예산 안에 들어왔다고 해서 문맥 내용이 참이라는 뜻도 아니다. 앞 단계의 통과 도장을 뒷단계의 면죄부로 승격시키지 않는 것이 핵심이다.

## 5.10 현장 체크리스트

1. 토크나이저, 대화 템플릿, 도구 스키마 각각의 버전이나 해시(`digest`)를 실행 기록에 남기는가?
2. 대화 템플릿이 특수 토큰을 직접 넣는지 여부와 토크나이저 호출 옵션을 짝지어 검증했는가?
3. 파이썬 함수에서 스키마를 뽑아내는 모듈과 최종 네트워크 전송 직렬화기의 책임 주체를 구분했는가?
4. 도중에 끊기거나 길이 제한에 걸린 불완전한 도구 호출은 어떤 일이 있어도 실행기로 넘기지 않는가?
5. 스키마 문법 검사, 권한 허가, 수신자 영수증 확인을 세 개의 독립된 문지기로 나누었는가?
6. 모델 제공자가 돌려준 실제 사용 토큰 수와 내 서버의 추정 토큰 수를 별도 지표로 기록하는가?
7. 도구 인자 원문이나 프롬프트를 통계 지표 꼬리표에 넣지 않았는가?
8. 옛 도구 명세 세대에서 만들어진 제안서가 바뀐 새 스키마 환경에서 그대로 실행되지 않도록 막았는가?

## 5.11 소스 디깅: 문자열이 token과 도구 계약이 되는 순간

토크나이저를 단순히 띄어쓰기 기준으로 단어를 자르는 가위 정도로만 생각하면, 왜 대화 템플릿이나 도구 명세의 작은 수정이 에이전트 실행 결과를 통째로 흔드는지 이해하기 어렵다. 모델 신경망에 실제로 들어가는 입력은 파이썬 객체가 아니라 특수 제어 토큰이 촘촘히 박힌 정수 배열이다. 직렬화 함수가 줄바꿈 공백 하나, 배역 표시 태그 하나, JSON 키 정렬 순서 하나만 바꾸어도 쪼개지는 토큰 조각과 전체 길이가 달라진다. 길이가 달라지면 한도 초과로 잘려 나가는 지점(`truncation`)이 옆으로 밀리고, 하필 그 가위질이 도구 호출 JSON의 허리 한가운데를 지나가면 문법과 실행 가능성까지 한꺼번에 깨진다.

```text
messages + tools
  ──ApplyChatTemplate──> rendered text
  ──Normalize/PreTokenize──> pieces
  ──Encode──> input_ids, attention_mask
  ──Truncate/Pad──> model request tensors
```

예를 들어 `"environment":"prod"`라는 문자열이 토큰 한 개로 묶일지 다섯 개로 쪼개질지는 어휘 사전(`vocabulary`)과 유니코드 정규화 규칙에 달려 있다. 하지만 에이전트 설계자에게 더 본질적인 질문은 그 필드가 스키마에서 필수(`required`)로 못 박혀 있는지, 그리고 대화 템플릿이 그 스키마를 어느 배역 칸에 어떤 이스케이프(`escaping`) 규칙으로 집어넣었는지다. 한 번의 모델 요청에 들어가는 전체 토큰 길이는 아래 여섯 덩어리의 합으로 분해해 볼 수 있다.

```text
N_total = N_special + N_instruction + N_history
        + N_tool_schema + N_tool_results + N_generation_prefix
```

이 합계가 허용 예산 `B`를 넘었을 때 어느 덩어리부터 깎아 낼지는 분명한 책임자가 정해야 한다. 아무 생각 없이 배열 뒤쪽에서 `B`개 토큰만 남기고 앞을 싹둑 자르면 가장 중요한 시스템 헌법(`N_instruction`)이 날아갈 수 있고, 반대로 앞쪽만 살리고 뒤를 자르면 길게 쏟아진 옛 도구 출력 때문에 정작 사용자의 방금 전 최신 질문이 잘려 나갈 수도 있다. 즉 길이 자르기는 단순한 배열 슬라이싱이 아니라 **의미 구획별 보존 정책**이어야 한다.

[Transformers의 `apply_chat_template` 경로](https://github.com/huggingface/transformers/blob/4da05482135896a529d5536c3c003102d36528a2/src/transformers/tokenization_utils_base.py#L2989-L3131)를 코드로 따라갈 때는 네 군데에 책갈피를 꽂아 보자. 어떤 템플릿을 고르는지, 도구와 참조 문서를 어떻게 넘기는지, 즉시 정수 번호로 토큰화할지 문자열만 반환할지, 그리고 답변 시작 프롬프트와 어시스턴트 마스크를 어떻게 계산하는지다.

이어 [tool schema 변환](https://github.com/huggingface/transformers/blob/4da05482135896a529d5536c3c003102d36528a2/src/transformers/utils/chat_template_utils.py#L498-L587) 코드로 넘어가 파이썬 함수의 타입 힌트와 독스트링이 어떤 규칙을 거쳐 JSON Schema로 번역되는지 확인한다. 자동 변환기는 무척 편리하지만 선택값(`nullable`), 열거형(`enum`), 중첩 객체의 미세한 뜻이 우리 서비스의 실제 실행 계약과 한 치도 어긋나지 않는지는 별도 계약 테스트로 못 박아야 한다.

[assistant mask와 truncation 구간](https://github.com/huggingface/transformers/blob/4da05482135896a529d5536c3c003102d36528a2/src/transformers/tokenization_utils_base.py#L3132-L3157) 역시 파인튜닝 훈련 때만 쓰는 코드로 넘기지 말자. 실제 서빙에서도 글자 위치(`character span`)와 토큰 위치(`token span`)의 짝이 어긋나면 어디서부터가 모델이 새로 만든 답변이고 어디서 도구 호출이 시작되었는지 정밀하게 해부하기 힘들어진다. Rust 기반 고속 토크나이저(`fast`)와 파이썬 토크나이저(`slow`), 유니코드 정규화, 템플릿 공백 제어 옵션이 바뀔 때마다 기준 픽스처(`golden fixture`) 대조가 꼭 필요한 까닭이다.

### schema digest는 무엇을 포함해야 하나

도구 이름만 해시 함수에 넣어서는 스키마 변경을 전혀 잡아내지 못한다. 최소한 정규화된 도구 이름, 설명문, 전체 JSON Schema, 기본값 처리 규칙, 정의되지 않은 추가 필드 허용 여부, 직렬화기 버전, 대화 템플릿 버전을 한 묶음으로 넣어 해시 지문을 뽑아야 한다.

```python
# 실행 가능한 최소 예: JSON 의미를 보존하는 canonical digest
import hashlib, json

def schema_digest(schema: dict, template_revision: str) -> str:
    payload = {"schema": schema, "template_revision": template_revision}
    encoded = json.dumps(payload, ensure_ascii=False,
                         sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()
```

위 코드에서 `sort_keys=True` 옵션은 딕셔너리 키 순서가 뒤바뀌어도 똑같은 해시가 나오게 정리해 주지만, 리스트(배열) 안의 원소 순서까지는 건드리지 않는다. 만약 `required` 배열이나 `enum` 목록의 순서가 바뀌어도 같은 의미로 취급하고 싶다면 JSON Schema의 각 키워드 문법을 정확히 이해한 별도 정규화 함수를 짜야 한다. 아무 배열이나 덮어놓고 알파벳순으로 정렬해 버리면 순서 자체가 의미를 갖는 튜플 검증이나 예시 순서까지 망가뜨릴 수 있기 때문이다.

### 반례 세 가지

첫째, 템플릿이 도구 스키마를 프롬프트에 잘 넣었지만 토큰 예산 초과로 잘림(`truncation`)이 하필 도구 설명문 끝과 `parameters` 시작 사이에서 일어난 경우다. 전체 토큰 수 지표는 정상 범위 안에 들어오지만, 정작 모델은 도구 이름만 보고 인자 이름을 눈대중으로 지어내게 된다. 뒤단 검증기가 막아 주더라도 헛된 재시도와 API 비용이 눈덩이처럼 불어난다.

둘째, `v1`에서는 `revision` 하나만 필수였던 스키마가 `v2`에서 `environment`까지 필수로 바뀐 경우다. 만약 프롬프트 캐시 열쇠(`cache key`)에 도구 이름만 적어 두었다면 캐시는 옛날 `v1` 바이트 열을 그대로 재활용한다. 그 결과 모델은 `v1` 규칙대로 인자를 내놓고 뒤단 `v2` 검증기는 필수값 누락이라며 퇴짜를 놓는데, 겉에서 보면 영락없이 “모델 지능이 갑자기 나빠졌다”는 오진으로 이어진다.

셋째, 실시간 스트림이 도구 호출 JSON의 마지막 닫는 중괄호 `}` 직전에서 끊긴 경우다. [pi-agent의 incomplete tool-call 경계](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L220-L240) 코드를 읽어 보면 덜 끝난 항목을 절대 완결된 호출로 승격시키지 않는 방어선을 확인할 수 있다. 화면에 99% 완성된 JSON이 찍혔다는 사실은 도구를 출발시킬 근거가 될 수 없다.

### 직접 실행하는 golden fixture

1. 한글, 자모 결합 문자, 이모지, 긴 파일 경로, 깊게 중첩된 JSON 인자를 고루 담은 기준 메시지·도구 세트를 하나 만든다.
2. 렌더링된 문자열 바이트의 SHA-256 해시, 정수 배열 `input_ids`, 총 토큰 개수, 도구 스키마 해시 네 가지를 정답표로 저장해 둔다.
3. 토크나이저 버전이나 대화 템플릿 버전 가운데 딱 하나만 바꿔 본 뒤 네 숫자 중 무엇이 흔들렸는지 기록한다.
4. 토큰 예산을 일부러 도구 스키마 한복판까지 낮춰 잘라 본다. 요청 조립기가 모델을 부르기도 전에 핵심 의미 구획이 잘려 나갔음을 스스로 감지하는지 확인한다.
5. 도구 호출 JSON 스트림을 첫 바이트부터 끝 바이트까지 한 바이트씩 끊어 가며 넣어 보고, 어떤 위치에서 끊기더라도 미완성 호출이 도구 실행기로 새어 나가지 않는지 검증한다.

실제 운영 중인 `AgentRun` 장부에 수만 개 토큰 번호를 일일이 영구 저장할 필요는 없다. 대신 각 모델 호출 시도가 사용한 토크나이저·템플릿·도구 묶음 버전, 입력 토큰 수, 잘림 발생 여부, 안전한 해시 지문만 남겨 두면 충분하다. 민감한 고객 원문을 한 글자도 열어 보지 않고도 “똑같은 질문이 왜 오늘은 다른 도구 제안을 냈는가?”를 코드와 기준 픽스처만으로 정확히 좁혀 낼 수 있다.

## 이 장의 원전 바로가기

1. [Transformers chat template/tokenization](https://github.com/huggingface/transformers/blob/4da05482135896a529d5536c3c003102d36528a2/src/transformers/tokenization_utils_base.py#L2989-L3131)
2. [Transformers tool schema rendering](https://github.com/huggingface/transformers/blob/4da05482135896a529d5536c3c003102d36528a2/src/transformers/utils/chat_template_utils.py#L498-L587)
3. [Transformers assistant mask/truncation](https://github.com/huggingface/transformers/blob/4da05482135896a529d5536c3c003102d36528a2/src/transformers/tokenization_utils_base.py#L3132-L3157)
4. [pi-agent incomplete tool-call boundary](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L220-L240)
5. [Codex context-window policy](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/context_window.rs#L52-L120)
