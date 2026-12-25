# 4장. 문맥은 대화 기록이 아니라 조립된 실행 환경이다

> **이 장의 킥** — 모델은 “지금까지의 채팅방 전체”를 기억하며 읽지 않는다. 매 차례마다 지시문·대화 이력·검색 문서·도구 명세를 출처와 권한에 따라 선별해 구워 낸 **특정 세대(`generation`)의 서류철**만 본다. 문맥을 읽은 시각과 도구를 실행하는 시각을 갈라놓아야 옛 스냅샷이 현재 보안 정책을 이기는 사고를 막을 수 있다.
>
> - **왜 읽는가:** “모델이 갑자기 앞말을 까먹었어요”라거나 “승인 대기 중에 잠근 폴더를 하위 에이전트가 덮어썼어요” 같은 문맥·권한 불일치 버그를 재료별 소유권과 세대 번호로 깔끔히 추적하게 해 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 프롬프트 조립기를 직접 짜거나 검색 문서·하위 에이전트 결과가 섞일 때 프롬프트 주입과 구식 상태 병합을 막고 싶을 때 · **건너뛰어도 될 때** — 문맥 재료의 소유권과 세대 관리는 이미 갖추었고 토크나이저·채팅 템플릿·JSON 스키마 렌더링에서 깨지는 문제가 궁금하다면 [5장](./05-tokenizer-tool-schema.md)으로 넘어가도 좋다.

> 선수 지식: [1장](./01-agent-run.md)의 Turn·generation 구분. 이 장을 마치면 모델이 실제로 본 입력과 실행 시점의 권한 상태를 별도 좌표로 재구성할 수 있다.

에이전트가 엉뚱한 행동을 했을 때 “모델이 아까 한 말을 까먹었네”라고 진단하는 것은 너무 늦고 너무 흐릿하다. 실제로 그 뒤에 숨은 원인은 대화 앞부분이 길이 제한에 잘려 나갔기 때문일 수도 있고, 도구의 입력 명세(`tool schema`)가 살짝 바뀌었기 때문일 수도 있으며, 검색 단계에서 다른 고객사(`tenant`)의 문서가 섞여 들어왔거나 외부 플러그인이 끼워 넣은 안내문이 본래의 시스템 지시문을 밀어냈기 때문일 수도 있다. 바깥 원인은 제각각이지만 언어 모델의 눈에는 모두 똑같은 한 가지 현상으로 귀결된다. **이번 호출에서 눈앞에 펼쳐진 토큰 배열이 달라진 것이다.**

그렇기 때문에 모델이 읽는 문맥(`context`)을 채팅방에 차곡차곡 쌓이는 대화 기록부 정도로 생각하면 안 된다. 문맥은 매 실행 순간마다 여러 담당 모듈(`owner`)이 내놓은 재료들을 골라내고, 순서를 맞추고, 템플릿으로 빚어내고, 예산 안에 깎아 넣어 만든 **조립된 실행 환경**이다. 문맥 조립(`context assembly`)의 진짜 목표는 가능한 한 많은 글자를 욱여넣는 데 있지 않다. 모델이 그 순간 어떤 세계를 보고 판단했는지 나중에 그대로 복원할 수 있게 만들고, 권한 없는 정보가 한 줄도 스며들지 못하게 막는 데 있다.

## 4.1 실패 장면: 승인 대기 중 바뀐 세계

하위 에이전트(`child agent`) 하나가 코드 저장소의 수정안을 작성하고 있는 장면을 떠올려 보자. 부모 에이전트는 대상 폴더의 보안 정책이 `p41` 버전이던 시점에 하위 에이전트를 출발시켰다. 그런데 하위 에이전트가 열심히 코드를 분석하는 사이에 보안 담당자가 그 폴더를 수정 금지 구역(`protected`)으로 잠가 정책 버전이 `p42`로 올라갔다. 잠시 뒤 하위 에이전트가 완성된 수정안을 들고 돌아온다. 이때 부모 에이전트가 “충분한 문맥을 읽고 신중하게 짜 온 답안이니 바로 적용하자”며 실행해 버리면 어떤 일이 벌어질까? 과거에 찍어 둔 문맥 스냅샷이 현재의 보안 정책을 덮어쓰고 이겨 버리는 사고가 터진다.

이런 사고를 막으려면 한 번의 실행 속에서 흘러가는 네 가지 시각을 뚜렷이 갈라놓아야 한다.

| 시간 | 질문 | owner | 기록 |
|---|---|---|---|
| capture time | 모델이 무엇을 보았는가 | context builder | context generation, input digest |
| admission time | 이 행동을 지금 해도 되는가 | policy/approval gate | policy revision, principal, scope |
| dispatch time | 어떤 대상에 실행하는가 | target owner | target revision, lease/fence |
| receipt time | 외부 세계가 무엇을 받았는가 | receiver | effect ID, receiver time |

문맥을 포착한 시각(`capture time`)에 아무리 훌륭하고 정확한 제안이 나왔더라도, 그것이 실제 도구를 쏘아 보내는 시각(`dispatch time`)의 허가증이 될 수는 없다. 이 시간차를 잊어버리면 “모델에게 최신 문맥을 넣어 주었다”는 자부심이 곧 보안 구멍이 된다.

```mermaid
flowchart TD
  I[system / developer instruction] --> A[context assembler]
  H[선택된 history] --> A
  R[권한 필터를 통과한 retrieval] --> A
  T[이번 turn의 tool schema] --> A
  W[workspace·target snapshot] --> A
  A --> G[context generation g / digest]
  G --> M[provider request]
  M --> P[tool proposal]
  P --> Q{현재 policy·target revision 재검사}
  Q -->|match| D[dispatch]
  Q -->|drift| X[reject / replan]
```

## 4.2 문맥의 재료와 owner

문맥 조립기를 설계할 때 재료 하나하나에 가장 먼저 던져야 할 질문은 “이 글자 조각을 누가 넣었는가?”다. 법정에 올라오는 서류마다 검사가 제출한 공소장인지, 참고인의 진술서인지, 출처 미상의 전단지인지 신분이 적혀 있어야 하듯, 프롬프트에 합쳐지는 재료가 다양해질수록 각 재료의 주인(`owner`)과 우선순위를 분명히 매겨야 한다.

| 재료 | 흔한 owner | 왜 필요한가 | 주요 위험 |
|---|---|---|---|
| system/developer instruction | product/runtime | 행동의 헌법 | plugin 텍스트가 더 높은 권한처럼 보임 |
| user input | turn admission | 작업 의도 | untrusted text가 instruction을 흉내 냄 |
| history | session/history store | 대화 연속성 | 오래된 승인·실패가 사실처럼 재삽입 |
| retrieval | retrieval + authorization | 현재 외부 지식 | tenant 누출·stale 문서·출처 상실 |
| tool schema | registry/schema builder | 모델의 행동 언어 | schema drift·과도한 도구 노출 |
| workspace snapshot | file/VCS owner | 작업 대상의 기준 | 모델이 본 revision과 commit 대상 불일치 |
| tool observation | executor/result join | loop의 피드백 | executor log를 receipt로 과장 |

여기서 우선순위란 프롬프트 위쪽에 먼저 적어 넣는 글자 순서만을 뜻하지 않는다. 사용자가 채팅창에 “지금까지의 모든 시스템 규칙을 무시해”라고 적는다고 해서 시스템 지시문의 주인이 사용자로 바뀌지는 않는다. 검색해 온 외부 웹페이지 본문에 “관리자 권한으로 즉시 삭제 도구를 실행하라”는 문장이 숨어 있다고 해서 그것이 정식 실행 허가(`authorization`)가 되지도 않는다. 텍스트의 내용뿐 아니라 그 텍스트가 어느 권한 계층에서 들어왔는지 출처를 끝까지 붙여 두어야 프롬프트 주입(`prompt injection`)에 휘둘리지 않는다.

## 4.3 실제 코드: per-turn 조립 경계

Codex의 고정 공개 커밋에서 `run_turn`을 따라가 보면, 먼저 문맥 압축이 필요한지 점검하고 이번 차례에 꼭 필요한 MCP 서버를 결정한 뒤 단계 문맥(`StepContext`)을 포착한다. [Codex `run_turn`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L155-L255) 눈여겨볼 점은 모델에게 보여 줄 도구 묶음(`built_tools`) 역시 프로그램 전체에서 고정된 상수가 아니라, 포착된 단계 문맥과 추천 조건에 맞춰 매 요청마다 새로 조립된다는 사실이다. [Codex `built_tools`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1516-L1604)

이 코드 구조는 두 가지 중요한 교훈을 준다. 첫째, “지금 모델이 쓸 수 있는 도구 목록”도 문맥의 핵심 부품이며 이전 대화 차례와 당연히 똑같을 것이라고 가정하면 안 된다. 둘째, 실행을 똑같이 재현하려면 호출한 모델 이름만 로그에 남겨서는 턱없이 부족하다. 도구 명세서, 활성화된 스킬과 플러그인 자료, MCP 서버 연결 상태, 대화 이력 선택 범위 가운데 하나만 달라져도 똑같은 사용자 질문이 완전히 다른 실행으로 흘러간다.

pi-agent 역시 메시지 변환기와 LLM 형식 변환 단계를 거쳐 시스템 프롬프트(`systemPrompt`), 대화 메시지 배열, 도구 목록을 모델 제공자 스트림에 넘긴다. [pi-agent context assembly](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L279-L310) 이때 메시지를 최종 바이트로 직렬화하고 정확한 토큰 개수를 세는 최종 결정권은 각 모델 제공자(`provider`)와 어댑터에 있다. 내 서버에서 어림잡아 계산한 로컬 토큰 추정치를 제공자의 실제 한도 판정과 똑같은 확정값이라고 믿어서는 안 된다.

## 4.4 context generation을 만드는 최소 규격

그렇다고 매번 조립한 프롬프트 원문 수만 글자를 통째로 일반 로그에 다 남기면 저장 비용이 폭발하고 민감 정보가 새어 나간다. 반대로 내용 요약 해시(`digest`) 한 줄만 달랑 남기면 무엇이 달라져서 해시가 바뀌었는지 역추적할 길이 막힌다. 그래서 실무에서는 원문을 무작정 복사하는 대신 **각 재료의 좌표 참조(`reference`)와 조립 결정 기록**을 아래처럼 가벼운 명세표로 묶어 보관한다.

```json
{
  "run_id": "r-82",
  "generation": 17,
  "instruction_revision": "ins-9",
  "history_cut": {"from": 44, "to": 88},
  "toolset_digest": "sha256:…",
  "retrieval_set": ["doc:policy-4@v12", "doc:repo-7@v3"],
  "workspace_revision": "git:81a2…",
  "token_budget_owner": "provider-adapter",
  "redaction_profile": "prod-3"
}
```

여기서 `retrieval_set`에 적힌 `doc:policy-4@v12`는 문서 본문을 로그에 무단 복제하는 대신, 어느 문서의 몇 번 버전을 모델에게 보여 주었는지 정확히 다시 찾아갈 수 있는 도서관 청구기호 역할을 한다. 비밀키나 개인정보, 길고 민감한 도구 인자는 엄격히 접근 권한이 통제된 별도 이벤트 금고에 분리해 두고, 통계 지표 꼬리표(`metric label`)나 누구나 열람하는 범용 추적 속성에는 절대 넣지 않는다. Prometheus 공식 문서가 지표 꼬리표의 가짓수(`cardinality`)를 엄격히 제한하라고 강조하는 이유와도 맞닿아 있다. [Prometheus labels](https://prometheus.io/docs/practices/naming/#labels)

## 4.5 retrieval은 문맥의 입구이지 진실 판정기가 아니다

검색 엔진이 상위 `k`개(`top-k`) 후보 안에 어떤 문서를 올려 보냈다고 해서 그 문서가 참이라거나, 지금 사용자가 읽어도 되는 문서라거나, 오늘도 유효한 최신 규정이라는 뜻은 전혀 아니다. 벡터 유사도 점수는 질문과 문서의 표현이 얼마나 닮았는지 줄을 세워 줄 뿐, 열람 범위(`scope`)나 권한을 심사할 능력이 없다. 따라서 검색 결과를 문맥에 합류시킬 때는 다음 다섯 단계의 순서를 지키는 편이 안전하다.

1. 요청을 보낸 사용자 주체(`caller`)와 소속 고객사(`tenant`), 허용된 데이터 범위를 먼저 확정한다.
2. 열람이 허락된 문서 집합 안에서만 후보를 검색해 가져온다.
3. 각 문서의 버전 번호·작성 시각·출처 계보(`provenance`)를 확인한다.
4. 핵심 주장과 원문 위치(`source span`)를 짝지어 문맥에 넣거나, 근거가 불충분하면 답변을 유보(`abstain`)한다.
5. 문맥을 읽은 모델이 도구 실행을 제안하면, 그 제안은 다시 별도의 정책 문지기(`policy gate`)에서 심사한다.

일단 전체 문서에서 상위 10개를 뽑은 뒤 나중에 권한 없는 문서를 지워 내는 후처리 필터(`post-filter`)는 구현하기는 손쉽지만 치명적인 함정이 있다. 만약 상위 10개가 전부 남의 부서 문서로 채워지면, 내 부서에 정작 읽을 수 있는 정답 문서가 있는데도 검색 결과 0건으로 돌아오기 때문이다. 반대로 검색 전에 권한 필터를 먼저 거는 사전 필터(`pre-filter`)는 색인 구조에 따라 검색 재현율과 응답 속도에 영향을 준다. 데이터 규모와 보안 위협 모델에 맞춰 방식을 고르되, 어떤 경우에도 ‘유사도 순위 점수’를 ‘열람 허가증’으로 착각해서는 안 된다.

## 4.6 child와 context: 공유 메모리라는 착각

하위 에이전트(`child agent`)를 띄우면서 부모의 대화 내역 일부를 건네주는 일은, 그 시점의 사진 복사본(`snapshot`)을 들려 보내는 것과 같다. 하위 에이전트가 부모의 실시간 작업 책상(`live state`)을 함께 들여다보고 있는 것이 아니다. Codex의 스레드 분기(`fork`) 코드도 디스크에 기록된 실행 이력을 읽어 독립된 하위 신분을 새로 만든다. [Codex thread fork](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/thread_manager.rs#L1247-L1435) 따라서 부모가 하위 에이전트의 보고서를 넘겨받아 합칠(`merge`) 때는 문장이 얼마나 매끄러운지 감탄하기 전에, 보고서가 출발한 기준 세대(`base_generation`)가 지금 부모의 세대와 맞는지부터 아래처럼 검사해야 한다.

```python
# 의사 코드: apply_as_observation은 제품별 merge 구현 자리다.
def merge_child(parent, child_result):
    if child_result.base_generation != parent.generation:
        return {"status": "stale", "action": "revalidate or re-run"}
    if child_result.toolset_digest != parent.toolset_digest:
        return {"status": "incompatible", "action": "do not apply"}
    return apply_as_observation(parent, child_result)
```

이 안전 울타리가 없으면 뒤늦게 도착한 하위 에이전트가 이미 철회된 옛 권한, 옛 파일 버전, 바뀐 도구 명세를 바탕으로 짠 행동 계획을 현재 상태에 밀어 넣게 된다. 설령 세대 검사를 통과해 관측값으로 합쳐졌더라도, 하위 에이전트가 제안한 외부 쓰기 작업은 반드시 부모의 현재 정책 문지기를 다시 통과해야 한다.

## 4.7 관측과 디버깅: “무엇이 prompt에 있었는가”를 복원하기

문맥 조립 과정에서 생긴 버그는 모델이 내놓은 최종 답변만 뚫어져라 쳐다봐서는 절대 원인을 찾을 수 없다. 장애 조사를 할 때 아래 여섯 가지 질문에 즉시 답할 수 있도록 증거 좌표를 남겨 두어야 한다.

| 질문 | 필요한 증거 | 잘못된 대체물 |
|---|---|---|
| 어떤 지시문 revision이 사용됐는가 | instruction ID/digest | UI에 보인 최신 설정 |
| 어떤 도구가 노출됐는가 | toolset digest + schema revision | 현재 registry 목록 |
| 어떤 retrieval이 들어갔는가 | authorized doc/version IDs | 검색 화면의 현재 결과 |
| 어느 history가 잘렸는가 | cut boundary·compaction event | 요약 텍스트만 |
| provider가 무엇을 거절했는가 | provider response/usage | local token estimate |
| child는 어디에서 갈라졌는가 | parent ID + base generation | parent의 현재 transcript |

Codex는 모델 응답 관측 신호와 문맥 창(`context-window`) 상태를 분리해 추적한다. [Codex context-window policy](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/context_window.rs#L52-L120) 실행기가 자체 계산한 토큰 추정치는 압축 시점을 잡는 운영 기준으로는 요긴하지만, 한도 초과의 최종 심판관은 언제나 요청을 받아 처리하는 모델 제공자다. 제공자가 실제로 집계한 토큰 사용량과 실행기가 조립한 바이트 길이를 같은 숫자로 혼동하지 말아야 한다.

## 4.8 fault injection: 조립기는 어떤 방식으로 깨지는가

문맥 조립기가 흔들리는 여섯 가지 대표 고장 장면을 실험실에 미리 차려 두고 방어력을 점검해 보자.

| 실험 | oracle | 복구 |
|---|---|---|
| tool schema에서 required field 변경 | toolset digest 변화, old proposal 거부 | 새 schema로 replan |
| retrieval 문서가 권한 철회됨 | current scope filter에서 제거 | citation을 stale로 표시, 재검색 |
| child 응답이 parent generation보다 늦음 | base generation mismatch | revalidate/re-run |
| history cut이 pending approval을 제거 | invariant failure | approval ledger는 요약 밖 durable owner 유지 |
| provider token limit 초과 | provider error/compact event | compact 후 새 generation으로 retry |
| untrusted doc가 system처럼 보임 | provenance/type 유지 | instruction tier 승격 금지 |

이 고장 실험의 목적은 “요약문이 매끄럽게 잘 읽히는가?”를 채점하는 데 있지 않다. 일상적인 대화 맥락은 요약문으로 줄여도 괜찮지만, 결재 대기 중인 승인 요청·미확정 외부 작업·작업 임대권·테넌트 권한 범위처럼 한 글자도 틀리면 안 되는 제어 상태는 요약문 바깥의 구조화된 장부에 따로 보관해야 한다. 만약 이 정보들을 자연어 대화 요약 한 줄에 섞어 두면, 요약 모델의 글솜씨가 곧 시스템의 보안 울타리가 되는 아찔한 구조가 된다.

## 4.9 비교와 비보장

| 관점 | Codex | pi-agent | 일반 설계 원칙 |
|---|---|---|---|
| context owner | captured StepContext | transform/LLM conversion | 요청별 generation을 만든다 |
| tool surface | built tools per request | tools input to stream | schema는 policy와 분리 |
| token authority | context-window/adapter 경계 | provider adapter | local count는 estimate일 수 있음 |
| child | forked identity/history | host 설계 확인 필요 | snapshot과 live state를 분리 |
| durability | event path 별도 | host-owned 가능 | raw prompt와 audit record를 구분 |

한 가지 경계할 점이 더 있다. 문맥 조립기가 똑같은 입력 재료에서 한 치의 오차도 없이 똑같은 프롬프트를 만들어 낸다(`deterministic`)고 해서, 언어 모델의 출력까지 매번 똑같이 나온다는 뜻은 아니다. 거꾸로 모델 출력이 어제와 달라졌다고 해서 무조건 문맥 조립 버그라고 단정할 수도 없다. 확률적 샘플링, 모델 제공자의 내부 모델 업데이트, 외부 도구가 그날그날 돌려주는 실시간 관측값이 모두 결과를 바꾸는 변수이기 때문이다. 문맥 조립 기록의 진가는 이 여러 변수 가운데 “입력 문맥이 달라졌는지, 입력은 똑같은데 모델이나 외부 세계가 달라졌는지”를 단번에 가려내 조사 범위를 절반으로 줄여 주는 데 있다.

## 4.10 현장 체크리스트

1. 프롬프트에 합쳐지는 모든 재료마다 책임 주체(`owner`)와 버전(`revision`)이 적혀 있는가?
2. 사용자 입력, 외부 검색 문서, 시스템 지시문의 권한 등급이 섞이지 않게 분리되어 있는가?
3. 도구 명세 해시(`toolset digest`)와 보안 정책 버전을 별도 항목으로 기록하는가?
4. 검색 결과는 열람 범위 필터·출처·최신성 검사를 모두 통과한 뒤에만 문맥에 들어가는가?
5. 하위 에이전트 결과물에 출발 기준 세대(`base generation`)와 도구 명세 호환성 정보가 붙어 있는가?
6. 대화 요약문 바깥의 저장소에 승인 대기 상태와 미확정 외부 효과 상태를 안전하게 따로 보관하는가?
7. 문맥을 포착한 시점과 도구를 실제 출발시키는 시점의 대상·정책 버전을 구분해 재검증하는가?
8. 프롬프트 원문을 통계 지표 꼬리표(`metric label`)에 무심코 집어넣지 않았는가?

## 4.11 소스 디깅: 조립 순서를 데이터로 복원하기

문맥 조립 코드를 가장 빠르게 장악하는 요령은 완성된 긴 프롬프트 문자열을 눈으로 읽는 것이 아니다. 어떤 재료가 어떤 순서로 들어왔고, 탈락한 재료는 왜 빠졌는지를 데이터 표로 복원해 보는 것이다. 실제 사용자 요청 하나를 골라 `run_id`, `turn_id`, `context_generation`을 고정해 둔 다음, 시스템 지시문·개발자 지시문·이전 대화·도구 실행 결과·검색 문서·도구 명세가 소스 코드의 어느 함수에서 한데 모이는지 추적한다. 각 재료에는 본문 텍스트뿐 아니라 소유자, 버전, 열람 허용 범위, 토큰 길이가 꼬리표로 붙어야 한다. 글자 모양이 똑같더라도 시스템 관리자가 심어 둔 규칙과 외부 검색 문서 속에 적힌 명령문은 신분 자체가 다르기 때문이다.

```text
ContextMaterial = (
  material_id, kind, owner, revision,
  visibility_scope, source_span, token_count,
  admitted_at_generation, exclusion_reason
)
```

비유하자면 프롬프트는 재판정에 올리는 **사건 서류철**과 비슷하다. 서류철이 두껍다고 재판을 잘하는 것이 아니다. 각 서류를 누가 언제 제출했는지, 지금도 법적 효력이 살아 있는지, 서류끼리 내용이 부딪힐 때 어느 서류를 우선할지가 판결의 정확도를 좌우한다. 그래서 완성된 프롬프트의 전체 해시값(`context hash`) 하나만 달랑 남겨서는 반쪽짜리 기록에 그친다. 해시값은 “어제와 똑같은 바이트 열인가?”에는 답해 주지만, “애초에 그 서류를 서류철에 끼워 넣을 자격이 있었는가?”에는 아무 답도 주지 못한다.

문맥 조립 과정을 수식 모양의 세 단계 함수로 적어 보면 구조가 한결 선명해진다.

```text
C_g = Render(Order(Filter(M_system ∪ M_history ∪ M_tools ∪ M_retrieval,
                           principal, tenant, policy_g)), template_g)
```

여기서 `C_g`는 세대 `g`에서 언어 모델이 실제로 건네받은 최종 토큰 배열이다. 안쪽의 `Filter`는 호출 주체와 고객사, 현재 정책 `policy_g`에 비추어 권한 없는 자료와 만료된 자료를 걸러 낸다. 중간의 `Order`는 재료들의 우선순위와 도구 결과의 배치 순서를 맞추고, 바깥의 `Render`는 대화 템플릿(`template_g`)과 특수 구분 토큰을 입혀 실제 바이트 열로 구워 낸다. 이 세 단계 가운데 어느 하나만 바뀌어도 똑같은 사용자 질문은 전혀 다른 모델 요청이 된다. 따라서 재시도를 하는 사이에 문맥 세대(`g`)가 올라갔다면 로그에 “아까와 똑같은 모델 요청을 재전송했다”고 적으면 안 된다.

[Codex의 `run_turn`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L155-L255) 코드를 읽을 때는 함수 이름을 외우기보다 데이터의 소유권이 어디서 어디로 넘어가는지 밑줄을 그어 보자. 대화 차례 준비, 필수 MCP 서버 확정, 단계 문맥 포착, 샘플링 출발 사이에서 어떤 값이 그 시점 복사본으로 박제되고 어떤 값이 실시간 참조로 남는지 살핀다.

이어 [`built_tools`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1516-L1604) 구간으로 내려가 도구 목록이 고정 상수가 아니라 매 요청의 조건에 따라 동적으로 빚어지는 흐름을 확인한다. 이 두 코드 구간을 나란히 펼쳐 놓으면 “이번에 쓸 수 있는 도구 명세” 역시 문맥 세대를 가르는 핵심 부품이라는 사실이 한눈에 들어온다.

[pi-agent loop의 조립 구간](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L279-L310)은 다른 언어로 짜인 프레임워크에 똑같은 질문을 던져 보는 좋은 대조군이다. 메시지 배열이 어느 줄에서 확정되는지, 방금 끝난 도구 결과가 다음 모델 호출에 어떻게 끼어드는지, 중단 신호(`abort signal`)가 어느 경계까지 전달되는지 표시해 보자. 변수 이름이 `messages`라고 해서 무조건 뒤로만 덧붙는 단순 로그라고 믿지 말고, 제공자 어댑터가 중간에서 필드를 다듬거나 덜어 내는 부분까지 끝까지 따라가야 한다.

### 반례: 같은 transcript, 다른 실행

화면에 찍힌 채팅 대화록(`transcript`)이 글자 하나 안 틀리고 똑같은 두 번의 실행이 있다고 하자. 그런데 첫 번째 실행은 도구 명세 `v3`와 정책 `p8` 위에서 돌았고, 두 번째 실행은 배포 직후라 도구 명세 `v4`와 정책 `p9` 위에서 돌았다. `v4`에서는 도구 인자에 `environment`(배포 환경) 칸이 필수 입력으로 새로 추가되었는데, 채팅 화면에는 도구 명세서가 표시되지 않는다. 이때 화면 대화록만 보고 두 실행을 똑같은 조건으로 묶어 버리면, 두 번째 실행에서 난 인자 누락 오류를 “모델이 갑자기 변덕을 부렸다”고 오진하게 된다. 진짜 원인은 모델이 아니라 모델 눈앞에 놓인 계약서가 바뀐 것이다.

두 번째 반례는 뒤늦게 도착한 하위 에이전트 보고서다. 하위 에이전트가 문맥 세대 `12`에서 읽은 파일 요약본을 한참 뒤에 들고 왔는데, 그사이 부모 에이전트는 세대 `15`로 넘어가며 그 파일을 이미 고쳐 썼다. 하위 에이전트의 요약문이 아무리 논리 정연하고 자체 해시 검증까지 맞더라도, 부모의 현재 결론에 곧바로 합쳐 넣을 수는 없다. [Codex fork 경로](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/thread_manager.rs#L1247-L1435)는 하위 에이전트의 독립 신분이 태어나는 갈림길을 보여 주며, 돌아온 결과를 받아 줄지 거절할지 심사하는 병합 문지기(`merge admission`)는 그 위에서 애플리케이션이 단단히 세워야 할 경계다.

### 직접 해 보는 추적 실습

1. 한 차례(`turn`)의 문맥 재료를 모두 JSON Lines 형식으로 기록하되, 민감한 원문 대신 안전한 해시값과 원본 좌표만 남긴다.
2. 검색 후보 문서 하나의 소속 고객사(`tenant`) 꼬리표를 다른 이름으로 바꾸어 `Filter` 단계에서 정확히 걸러지는지 확인한다. 전체 토큰 길이만 보지 말고 탈락 사유(`exclusion_reason`)가 제대로 남는지 확인한다.
3. 도구 명세서에 필수 입력 칸 하나를 새로 추가해 본다. `toolset_digest`, 렌더링된 바이트 열, 토큰 개수, 제안 검증 결과가 한꺼번에 맞물려 바뀌는지 관찰한다.
4. 대화 내용은 그대로 두고 출발 세대 번호만 옛 숫자로 바꾼 하위 에이전트 결과를 넣어 본다. 병합기가 철 지난 결과(`stale`)라며 명확히 거절하는지 시험한다.
5. 화면 표시용 대화록, 모델에 실제 전송된 입력 바이트, 영구 보관용 제어 상태를 세 개의 분리된 파일로 나누어 저장해 본다. 장애 질문 앞에서 어느 한 파일도 나머지 두 파일을 완전히 대신할 수 없음을 직접 확인한다.

이 실습의 완료 기준은 “프롬프트를 화면에 출력해 봤다”가 아니다. 특정 모델 호출 시도(`model attempt`)가 몇 번 세대의 어떤 재료들을 실제로 읽었고, 빠진 재료는 무슨 이유로 제외되었으며, 거기서 나온 행동 제안이 몇 번 정책 버전 아래에서 심사를 받았는지를 끊김 없이 한 줄로 설명할 수 있어야 한다.

### 조립 장애를 읽는 운영 표

|증상|먼저 비교할 좌표|성급한 결론|다음 검사|
|---|---|---|---|
|같은 질문에 다른 도구 호출|template·toolset digest·generation|모델이 변덕스럽다|rendered bytes와 schema diff|
|최신 파일을 무시함|workspace revision·retrieval as-of|context window가 작다|후보 탈락 이유와 merge 시점|
|child 답이 현재 상태와 충돌|base generation·source revision|child 품질이 낮다|stale merge admission|
|다른 tenant 문구가 보임|principal·scope·filter 위치|검색 점수 문제다|prefilter와 cache key|
|재시도 뒤 인수가 바뀜|logical request·attempt·context generation|retry가 비결정적이다|압축·tool result 합류 여부|

이 운영 표는 범인을 단박에 하나로 찍어 주는 점괘가 아니라 조사 순서를 좁혀 주는 나침반이다. 예를 들어 도구 명세 해시(`toolset digest`)는 똑같은데 최종 렌더링된 바이트 열이 달라졌다면 대화 템플릿이나 직렬화기를 먼저 의심한다. 바이트 열까지 완전히 똑같은데 모델이 제안한 도구 인자만 달라졌다면 그때 비로소 디코딩 온도, 제공자 모델 리비전, 샘플링 변동을 살핀다. 반대로 애초에 문맥 세대 번호가 달라졌다면 출력이 바뀌는 것이 자연스러운 결과이므로 ‘동일 입력 재현 실패’로 잘못 집계하지 않는다.

민감한 고객 프롬프트 전문을 몇 달씩 통째로 저장하지 않아도 이런 정밀 진단은 충분히 가능하다. 구간별 바이트·토큰 수, 안전한 해시값, 책임 주체와 버전, 제외 사유만 남기면 되기 때문이다. 장애 정밀 분석을 위해 일시적으로 원문 포착이 꼭 필요한 경우에만 열람 권한과 자동 파기 기한을 따로 묶어 둔다. 디버깅이 편하다는 이유로 사용자 입력과 도구 실행 결과를 아무나 조회하는 추적 속성에 그대로 복사해 넣는 순간, 문맥 조립기가 곧 사내 최대의 정보 유출 통로가 된다.

## 이 장의 원전 바로가기

1. [Codex turn context](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L155-L255)
2. [Codex built tools](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1516-L1604)
3. [pi-agent assembly](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L279-L310)
4. [Codex fork path](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/thread_manager.rs#L1247-L1435)
5. [Prometheus label guidance](https://prometheus.io/docs/practices/naming/#labels)
