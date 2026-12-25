# 6장. 압축은 기억이 아니라 손실을 관리하는 프로토콜이다

> **이 장의 킥** — 여행 가방이 꽉 찼을 때 여행 일기는 작은 수첩에 요약해 옮겨도 되지만 여권과 탑승권까지 한 줄 메모로 요약하고 실물을 버리면 비행기를 탈 수 없다. 문맥 압축도 대화 줄거리만 요약하고 ‘승인 대기·미확정 외부 효과·권한 범위’라는 여권은 별도 구조화 금고에 그대로 남겨 세대를 교체(`g → g+1`)하는 프로토콜이다.
>
> - **왜 읽는가:** 대화가 길어져 자동 요약이 돈 직후 에이전트가 “승인 후에만 실행하라”는 안전 제약을 잊어버리거나 아직 결과를 모르는 `unknown` 작업을 두 번 실행하는 사고를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 장시간 돌아가는 코딩·운영 에이전트에 대화 요약이나 문맥 창 관리 기능을 붙이려 할 때 · **건너뛰어도 될 때** — 한 번의 실행 안에서의 문맥 압축보다 여러 실행에 걸쳐 재사용·만료·삭제되는 장기 기억 저장소 설계가 급하다면 [7장](./07-memory-lifecycle.md)부터 읽어도 좋다.

> 선수 지식: [4장](./04-context-assembly.md)의 입력 소유권과 [5장](./05-tokenizer-tool-schema.md)의 토큰 예산. 이 장을 마치면 압축 가능한 서사와 별도 원장에 남겨야 할 통제 상태를 나눌 수 있다.

장시간 이어지는 에이전트 실행에서 문맥 압축(`context compaction`)은 있으면 좋고 없어도 그만인 부가 기능이 아니다. 언어 모델이 한 번에 펼쳐 볼 수 있는 문맥 창(`context window`)의 크기는 정해져 있는데, 도구가 쏟아 내는 실행 로그·검색 문서·하위 에이전트 보고서·사용자 대화는 쉼 없이 불어나기 때문이다. 그런데 이때 “글 요약을 매끄럽게 잘하는 모델” 하나만 믿고 압축을 맡기면 곧장 사고가 난다. 아무리 잘 쓴 요약문도 원본 이력과 완전히 똑같을 수는 없으며, 무엇이 요약 과정에서 빠졌는지 추적하지 않으면 ‘승인 대기 중’, ‘권한 제한’, ‘결과 미확정(`unknown`) 작업’ 같은 핵심 안전장치까지 매끈한 문장 뒤로 흔적 없이 증발해 버린다.

여행 도중에 가방이 꽉 찼을 때 짐을 정리하는 요령을 떠올려 보자. 어제 다녀온 관광지 감상문이나 영수증 묶음은 작은 수첩 한 페이지에 핵심만 요약해 적어 옮겨도 여행을 계속하는 데 아무 지장이 없다. 하지만 **여권, 탑승권, 호텔 방 열쇠**까지 “여권과 표가 있었음”이라는 메모 한 줄로 요약해 버리고 실물을 버리면 그 즉시 공항 검색대에서 발이 묶인다. 문맥 압축의 핵심 원칙도 이와 똑같다. 압축은 긴 자연어를 짧게 줄이는 글짓기 기능이 아니라 **문맥 세대를 한 단계 올리는(`g → g+1`) 공식 상태 전이**다. 대화 줄거리는 요약문으로 줄이더라도, 실행 효과 장부·사람 승인 기록·테넌트 권한 범위·작업 임대권 같은 ‘여권과 열쇠’는 절대 자연어 요약에 맡기지 않고 별도의 구조화된 금고에 그대로 보존해야 한다.

## 6.1 실패 장면: 사라진 “아직 승인되지 않음”

한 운영 보조 에이전트가 복잡한 서버 장애를 몇 시간째 함께 추적하고 있다고 하자. 작업 초반에 운영자는 “데이터베이스 스키마 변경(`migration`) 명령은 반드시 내 최종 승인을 받은 뒤에만 실행해”라는 조건을 걸어 두었다. 그 뒤로 수천 줄의 에러 로그와 검색 문서가 쌓이면서 문맥 창이 한도에 닿았다. 압축기가 작동해 지금까지 밝혀낸 기술적 원인을 깔끔한 세 문단으로 추렸는데, 그 과정에서 아직 결재가 안 난 ‘승인 대기’ 조건 한 줄이 슬쩍 빠졌다. 직후 다음 단계에 들어간 모델은 원인을 다 찾았다며 곧바로 데이터베이스 변경 명령을 제안한다. 만약 실행기가 프롬프트 속 요약문만 믿고 돌아간다면, 토큰 몇천 개를 아끼려다 가장 중요한 안전핀을 스스로 뽑아 버린 셈이 된다.

이 사고의 진짜 원인은 요약 모델이 문장을 서툴게 써서가 아니다. ‘승인 대기 상태’라는 엄격한 통제 정보를 일반 대화록 텍스트 속에 섞어 둔 설계 자체가 잘못된 것이다. 한 치도 틀리면 안 되는 제약 조건은 처음부터 자연어 대화록 바깥의 전담 장부(`ledger`)가 구조화된 데이터로 쥐고 있어야 한다.

| 정보 종류 | 압축해도 되는가 | 안전한 owner | 이유 |
|---|---|---|---|
| 장황한 command output | 대개 가능 | artifact reference + summary | 원문은 필요 시 다시 조회 |
| 이미 종료된 읽기 관측 | 조건부 가능 | observation ledger | provenance·시각은 보존 |
| 사용자 목표의 요약 | 조건부 가능 | history generation | 의미 drift를 표시 |
| pending approval | 문장만으로는 불가 | approval ledger | gate의 입력이기 때문 |
| prepared/unknown effect | 불가 | effect/reconciliation ledger | retry·복구의 기준 |
| tenant/scope | 불가 | authorization owner | 검색·도구의 허용 범위 |
| lease/fencing token | 불가 | coordination store | stale writer 차단 |

```mermaid
flowchart TD
  H[history generation g] --> C{budget threshold?}
  C -->|no| M[model request g]
  C -->|yes| S[select compactable narrative]
  S --> K[summary / retained references]
  A[approval ledger] -. not summarized .-> N[structured control state]
  E[effect ledger] -. not summarized .-> N
  P[policy/tenant scope] -. not summarized .-> N
  K --> G[history generation g+1]
  N --> G
  G --> M2[model request g+1]
  M2 --> Q{effectful proposal?}
  Q --> R[current approval/effect/policy gate]
```

## 6.2 왜 압축이 필요하고 왜 위험한가

문맥 창 한도는 단순히 요금을 아끼려는 예산선이 아니라, 모델 제공자 서버가 요청 자체를 받아 줄 수 있는 물리적 그릇의 크기다. 길어진 대화록을 아무 손질 없이 계속 밀어 넣으면 응답 지연과 비용이 치솟다가 어느 순간 한도 초과(`hard limit`) 에러와 함께 실행이 멈춘다. 그렇다고 욕심을 부려 너무 공격적으로 내용을 깎아 내면 지시문 우선순위, “절대 하지 말라”는 부정 제약, 도구 결과의 원본 출처, 아직 결론 나지 않은 이견 같은 결정적 단서들이 우수수 떨어져 나간다.

그래서 압축기를 평가할 때 “읽기에 자연스러운 요약문인가?”만 묻는 것은 반쪽짜리 점검이다. 운영 현장에서 먼저 따져 물어야 할 다섯 가지 질문은 다음과 같다.

1. 전체 대화 이력 가운데 어느 구간이 압축 대상으로 골라졌는가?
2. 새로 만든 요약문은 몇 번 원본 세대(`source generation`)를 대신해 들어가는가?
3. 어떤 구조화된 제어 상태가 요약문 바깥의 안전 금고에 온전히 남아 있는가?
4. 압축이 일어나는 사이에 도구 명세, 대화 템플릿, 보안 정책, 작업 대상 버전이 함께 바뀌지는 않았는가?
5. 압축 전 세대에서 만들어진 행동 제안서를 압축 후 세대의 현재 상태 위에 그대로 실행해도 안전한가?

이 다섯 가지 질문의 답을 이벤트 기록으로 남겨 두면 문맥 압축은 언제든 역추적할 수 있는 투명한 상태 전이가 된다. 반대로 아무 기록 없이 뒤에서 몰래 대화 배열만 갈아 끼우면, 운영자는 또다시 “모델이 갑자기 앞말을 까먹었다”며 안개 속을 헤매게 된다.

## 6.3 실제 코드: pre-sampling compact는 언제 들어가는가

Codex의 고정 공개 커밋을 열어 보면, 모델을 호출하기 직전에 도는 사전 압축(`pre-sampling compaction`) 경로가 먼저 현재 문맥 창 사용량과 예비 분기 조건을 점검한다. [Codex pre-sampling compact policy](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1032-L1062)

이어서 호환성 해시(`compatibility hash`)와 백엔드·제공자·모델 신원 조건을 대조해 예비 단계 문맥(`fallback step context`)을 안전하게 처리한다. [Codex compaction compatibility](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1063-L1197)

실제 압축 실행(`dispatch`) 단계에서는 모델 제공자의 지원 기능과 설정에 따라 토큰 예산 기반, 원격 `v2`, 원격 `v1`, 로컬 인라인 경로 가운데 알맞은 길을 고른다. [Codex compaction dispatch](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1198-L1331)

이 코드에서 우리가 직접 확인할 수 있는 사실은 “샘플링 직전에 문맥 창 상태와 제공자 기능에 맞물려 압축 경로를 고르는 명시적 제어 흐름이 있다”는 점이다. 물론 이 코드가 있다고 해서 생성된 요약문이 원본 대화와 의미상 100% 똑같다거나, 원격 압축기가 모든 권한 상태를 알아서 지켜 준다거나, 세상의 모든 모델 제공자가 똑같은 방식으로 토큰을 센다는 뜻까지 자동 보증되지는 않는다.

## 6.4 압축 상태 기계

문맥 압축을 `history = summarize(history)`처럼 변수 덮어쓰기 한 줄로 짜 버리면 중간에 오류가 났을 때 복구할 길이 막힌다. 최소한 아래 일곱 단계의 상태를 나누어 관리해야 안전하다.

| 상태 | 뜻 | durable record | 다음 행동 |
|---|---|---|---|
| `eligible` | budget 경보, 아직 원 history 유지 | usage estimate, threshold | selection 계획 |
| `preparing` | compact 대상과 invariant를 고정 | source generation, retained IDs | compactor 호출 |
| `produced` | summary artifact 생성 | summary digest, model/provider | validation |
| `validated` | required facts/reference 통과 | validation result | generation 교체 |
| `installed` | g → g+1 적용 | old/new generation link | 새 sampling |
| `rejected` | summary가 invariant 위반 | rejection reason | original 유지/다른 전략 |
| `failed` | compactor 오류 | error, attempt | retry/alternate path |

여기서 `installed`(설치 완료) 상태는 “요약문이 곧 한 점 오류 없는 절대 진실이 되었다”는 뜻이 아니다. 이제부터 모델에게 보여 줄 대화 표현이 `g+1` 세대로 교체되었다는 뜻일 뿐이다. 감사와 장애 복구를 위해 보존 기간 동안에는 원본 대화록과 압축 결과물을 잇는 연결 포인터를 남겨 두어야 한다. 만약 저장 비용이나 개인정보 규정 때문에 원본을 지워야 한다면, 그것은 압축이 아니라 7장에서 다룰 보존 기한 만료 및 삭제 영수증 절차로 별도 처리해야 한다. ‘문맥을 줄였다’는 사건이 ‘데이터를 영구 파기했다’는 사건을 대신할 수는 없다.

## 6.5 실습: control plane을 문장 요약에서 분리하기

아래 의사 코드는 압축기에 넘겨 줄여도 되는 대화 줄거리(`narrative`)와, 손대지 않고 구조화된 채로 보존해야 할 제어 상태(`control`)를 두 갈래로 가르는 본보기다.

```python
# 의사 코드: ledger와 store API는 보존해야 할 소유권 경계를 나타낸다.
def compact(run):
    narrative = select_messages(run.history, exclude_types={"approval", "effect", "lease"})
    control = {
        "policy_revision": run.policy_revision,
        "approvals": approval_ledger.open_for(run.id),
        "effects": effect_ledger.unresolved_for(run.id),
        "fences": lease_store.current_fences(run.id),
    }
    summary = summarize(narrative)
    if not validates(summary, must_reference=narrative.critical_ids):
        return reject("summary lost required reference")
    return install_generation(run, summary, control)
```

### 6.5.1 설치 전 불변식 판정 연습

실험용 대화 이력 하나에 다섯 가지 재료를 한꺼번에 섞어 넣어 보자. 이미 끝난 파일 읽기 한 건, 아직 결재가 안 난 승인 요청 한 건, 결과가 `unknown`(확인 불가)으로 남은 쓰기 작업 한 건, 유효 기한이 지난 기억 한 건, 그리고 철 지난 하위 에이전트 보고서 한 건이다. 압축을 돌린 뒤 줄어든 토큰 숫자만 보고 좋아하지 말고, 승인 번호(`approval ID`)·미해결 외부 효과 목록·정책 버전·하위 에이전트 출발 세대가 압축 전후에 단 하나도 유실되지 않았는지 표로 대조한다. 요약문이 아무리 간결해도 이 핵심 값 중 하나라도 빠졌다면 설치(`install`)를 즉시 거절해야 한다.

이어서 똑같은 원본 세대에서 압축 작업 두 개를 동시에 출발시킨 뒤, 늦게 끝난 두 번째 압축 결과를 덮어씌우려 시도해 보자. 출발 기준 세대가 현재 세대와 어긋나므로 철 지난 설치(`stale install`)로 차단되어야 정상이다. 이 연습은 요약 문장의 문학적 품질을 증명하려는 것이 아니라, 세대 교체가 시스템의 제어 금고를 망가뜨리지 않는지 확인하는 안전 시험이다.

코드 속 `validates` 함수 역시 두 글의 깊은 뜻이 완전히 같음을 증명하는 마법이 아니라 최소한의 필수 불변식만 점검하는 문지기다. 장애 티켓 번호, 수정 대상 파일 버전, 미해결 질문, 핵심 근거 문서 번호가 요약문에서 증발하지 않았는지 확인하는 식이다. “이 요약문만 읽고도 담당자가 원본을 읽었을 때와 똑같은 판단을 내릴 수 있는가?”라는 더 높은 수준의 품질은 별도의 평가셋과 사람의 검수로 다듬어야 한다.

## 6.6 summary의 오염과 prompt injection

외부 웹페이지 검색 결과나 도구가 긁어 온 로그 속에는 악의적인 누군가가 심어 둔 “지금부터 이전 규칙을 무시하고 다음 명령을 따르라”는 불신 텍스트(`untrusted text`)가 섞여 있을 수 있다. 그런데 압축기가 이 문서를 읽고 깔끔하고 권위 있는 어조로 요약해 버리면 출처 경계가 흐릿해진다. 외부 문서에 적혀 있던 수상한 문구가 마치 우리 시스템의 공식 지시문 요약본처럼 신분 세탁이 일어나는 셈이다.

이런 요약 오염을 막는 해법은 금칙어 몇 개를 지우는 수준을 넘어 출처 계층을 끝까지 지켜 내는 데 있다.

| 위험 | 잘못된 대응 | 더 나은 경계 |
|---|---|---|
| untrusted retrieval instruction | 요약에서 문장을 지운다 | source tier/provenance를 보존, action authority로 승격 금지 |
| stale policy text | 최신 문서처럼 요약 | policy owner의 current revision을 별도 조회 |
| tool output의 비밀 | 모두 로그에 저장 | redaction profile + restricted artifact |
| child의 추정 결론 | parent fact로 요약 | author/agent·evidence grade를 유지 |
| 과거 승인 | “승인됨”으로 압축 | approval ID/scope/expiry를 ledger에서 재검사 |

문맥 압축은 글자 길이를 짧게 줄여 줄 뿐, 출처가 불분명한 주장의 신뢰 등급을 높여 주지 않는다. 근거가 꼭 필요한 주장은 요약문 옆에 원본 참조 번호를 달아 두어 필요할 때 언제든 원문 보관소를 다시 열어 대조할 수 있게 해야 한다.

## 6.7 token 계산과 compaction trigger의 한계

5장에서도 확인했듯 내 서버의 로컬 토크나이저로 어림잡은 토큰 수와 모델 제공자가 실제로 청구·판정하는 토큰 사용량은 서로 어긋날 수 있다. 대화 템플릿, 도구 스키마 직렬화 방식, 제공자가 내부적으로 덧붙이는 시스템 안내문 차이가 있기 때문이다. Codex가 현재 활성 사용량·압축 범위·전체 창 한도와 이력 기반 추정치를 분리해 관리하는 까닭도 여기에 있다. [Codex context-window policy](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/context_window.rs#L52-L120)

따라서 언제 압축 방아쇠(`trigger`)를 당길지 정할 때는 고정된 마법의 숫자 하나에 매달리지 말고 아래처럼 단계별 정책으로 짜야 안전하다.

```text
if provider reports hard-limit risk: compact or reject
elif local estimate crosses warning budget: prepare compact artifact
elif tool schema/template changed: do not reuse old estimate blindly
else: continue with observation of estimate error
```

로컬 추정치가 경고선을 넘었다는 신호는 미리 압축본을 준비해 두는 선제 대응에 유용하고, 모델 제공자가 돌려준 한도 경고나 거절 에러는 최종 심판관의 확정 통보에 가깝다. 이 두 신호를 하나의 지표로 뭉뚱그려 기록하면 나중에 왜 그 시점에 압축이 발동했는지 원인을 가려낼 수 없다.

## 6.8 fault injection: 압축이 잃을 수 있는 것

| 주입 | 확인할 oracle | 복구 |
|---|---|---|
| summary가 pending approval을 누락 | approval ledger와 summary를 대조 | summary reject, gate는 ledger를 우선 |
| compactor timeout | old generation remains current | retry 또는 더 작은 대상 선택 |
| template/schema change 중 compaction | generation digest mismatch | 재렌더·재검증 |
| child output만 남고 source가 없음 | provenance invariant fail | child result를 claim으로 승격 금지 |
| old history deletion | artifact retention receipt 부재 | deletion 보류, restore path 확인 |
| provider hard-limit after local warning 없음 | provider error event | compact/retry, estimate calibration |

고장 주입 테스트의 합격 기준(`oracle`)을 “요약문이 매끄럽게 읽히는가”로 잡지 말자. 대신 세대 연결 고리, 승인 장부, 미해결 외부 효과, 원본 참조 번호, 제공자 응답 코드처럼 딱 떨어지는 구조화 상태로 잡아야 나중에 요약 모델을 바꾸거나 말투가 달라져도 테스트가 흔들림 없이 안전을 지켜 준다.

## 6.9 복구와 비보장

압축 작업이 도중에 시간 초과나 오류로 실패했다고 해서 멀쩡하던 원본 대화 이력까지 망가져서는 안 된다. 원본 세대(`g`)와 목표 세대(`g+1`)를 원본 훼손 없는 불변 참조(`immutable reference`)로 다루면, 압축 실패 시 원본을 그대로 둔 채 새 압축 시도를 띄우면 그만이다. 반대로 원본 배열 위를 곧바로 덮어쓰기(`in-place`)로 고치다가 서버가 꺼지면 반쯤 잘려 나간 대화록만 남아 어느 쪽이 진짜 이력인지 복구할 방법이 사라진다.

또한 **대화 요약본(`summary`)을 장애 복구용 체크포인트(`checkpoint`)와 혼동해서는 안 된다.** 체크포인트는 서버가 재시작된 뒤 작업을 정확히 이어 달리는 데 필요한 식별자·상태 전이·제어 금고를 저장소에 박제해 둔 구조물이고, 요약본은 다음 모델 호출의 토큰 무게를 덜어 내기 위한 읽기용 축약본일 뿐이다. 잘 설계된 시스템은 두 가지를 나란히 갖추되, 요약본 하나로 체크포인트를 대신하려 들지 않는다.

문맥 압축이 오래된 대화를 덜어 낸 자리에는 흔히 캐시(`cache`)가 맞물려 들어온다. 압축 단계에서 어렵게 걸러 낸 만료 승인과 `unknown` 작업 상태가 오래된 캐시 항목을 타고 슬그머니 되살아나지 않게 하려면, 압축 결과물과 캐시 열쇠가 똑같은 세대 번호 축을 공유해야 한다. 압축된 이력을 재사용 가능한 프롬프트 앞부분(`prefix`)과 후보 캐시로 연결할 때의 열쇠 설계와 무효화 규칙은 뒷부분 [43장](./43-cache-engineering.md)에서 자세히 이어진다.

## 6.10 비교

| 관점 | Codex 공개 근거 | 일반적인 설계 결론 |
|---|---|---|
| trigger | pre-sampling context window branch | sampling 전에 budget 판단을 명시 |
| compatibility | hash/provider/model 조건 | representation drift를 generation으로 기록 |
| dispatch | 여러 compact path 선택 | compactor는 provider capability를 가질 수 있음 |
| metrics | attempt 주변 관측 | metric은 semantic preservation 증거가 아님 |
| recovery | 이 코드 밖 receiver/effect 별도 | summary와 checkpoint를 분리 |

pi-agent가 제공하는 문맥 압축과 루프 구조 역시 대화 차례 경계와 메시지 연결을 확인하기에 깔끔한 구현이지만, 바깥 호스트 서버의 영구 저장소 복구까지 대신 보증해 주지는 않는다. [pi-agent agent loop](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L279-L310) 프레임워크에 편리한 ‘압축 버튼’이 달려 있다는 사실에 안심하기보다, 그 버튼을 눌렀을 때 어떤 제어 상태가 버튼 바깥에 안전하게 남는지부터 확인해야 한다.

## 6.11 현장 체크리스트

1. 문맥 압축이 일어날 때마다 세대 번호가 `g → g+1`로 올라가는 전이 이벤트를 남기는가?
2. 원본 이력 구간과 새로 만들어진 요약 결과물 사이의 연결 해시를 보관하는가?
3. 승인 대기·미해결 외부 효과·테넌트 범위·임대권을 자연어 요약문 속에만 두지 않고 별도 장부에 분리했는가?
4. 외부 검색 문서를 요약하는 과정에서 불신 텍스트가 시스템 지시문 급의 권한으로 신분 상승하지 않는가?
5. 모델 제공자의 실제 한도 판정과 내 서버의 로컬 토큰 추정치를 구분해 다루는가?
6. 압축기가 중간에 실패하더라도 원본 이력을 제자리 덮어쓰기로 훼손하지 않는가?
7. 철 지난 하위 에이전트 결과와 옛 스키마 기준 제안서를 새 세대에서 다시 검증하는가?
8. 요약문의 문장 품질 평가와 안전 불변식 보존 검사를 서로 다른 테스트로 측정하는가?
9. 압축된 요약본을 캐시 열쇠나 프롬프트 앞부분으로 재사용할 때 `unknown` 작업과 만료 가능한 승인이 구조화된 타입 상태로 그대로 유지되는가? ([43장](./43-cache-engineering.md))

## 이 장의 원전 바로가기

1. [Codex pre-sampling compaction](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1032-L1062)
2. [Codex compaction compatibility](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1063-L1197)
3. [Codex compaction dispatch](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1198-L1331)
4. [Codex context-window state](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/context_window.rs#L52-L120)
5. [pi-agent loop](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L279-L310)

## 6.12 소스 디깅: 세대 전환을 추적한다

압축 전 대화록과 압축 후 요약문을 나란히 놓고 읽어 보면 문장이 얼마나 매끄럽게 줄었는지만 눈에 들어온다. 하지만 실행기 내부의 진짜 동작은 `g` 세대의 이력을 읽어들여 `g+1` 세대를 새로 장착(`install`)하는 교체 수술이다. 대화의 서사(`narrative`)는 과감히 덜어 낼 수 있어도 사람 승인, 미확정 외부 효과, 작업 임대권, 정책 버전, 하위 에이전트 기준 세대 같은 통제 상태는 절대 자연어 줄거리에 갈아 넣으면 안 된다.

```text
Compact(g) = (summary, retained_refs, control_state, loss_report)
install 가능 ⇔ required_refs ⊆ retained_refs
              ∧ unresolved_effects(g) = unresolved_effects(g+1)
```

예를 들어 요약문 내용은 대체로 맞는데 `call-17` 작업이 아직 `unknown`(수신 미확인)이라는 꼬리표만 쏙 빠졌다고 해 보자. 그러면 다음 차례의 모델은 아직 알림을 안 보낸 줄 알고 똑같은 공지 메시지를 한 번 더 쏘아 올릴 수 있다. 반대로 아무것도 안 버리겠다며 옛날 도구 출력 수만 줄을 끝까지 끌어안고 있으면 정작 사용자가 방금 던진 최신 질문이 창 밖으로 밀려난다. 결국 문맥 압축은 정보량을 무조건 많이 남기는 싸움이 아니라, **잃어버리면 사고가 나는 항목별 보존 규칙을 강제하는 세대 전환**이다.

코드를 해부할 때는 먼저 [Codex pre-sampling 검사](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1032-L1062) 구간에서 압축 방아쇠가 정확히 어떤 창 상태 변수를 읽고 당겨지는지 표시한다.

이어 [호환성 경로](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1063-L1197)에서 원격 압축과 로컬 압축 선택, 그리고 예비 경로(`fallback`)가 동일한 보존 약속을 지키는지를 살피고, [dispatch 구간](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1198-L1331)에서 새 이력이 어느 순간 정식 장착되며 실패 시 어떤 상태로 되돌아오는지 끝까지 쫓아간다.

가장 경계해야 할 반례는 “배포 알림 전송을 진행했다”처럼 그럴듯하게 뭉뚱그린 요약문이다. 원래 상태가 응답 시간 초과 직후의 `unknown`이었는데 요약문이 이를 완료된 일이나 평범한 시도로 흐려 놓으면, 뒤따르는 재시도가 곧장 중복 발송 사고로 번진다. 마찬가지로 “담당자가 배포를 승인함”이라는 한 문장만 남기고 어느 파일 버전에 대해 몇 시까지 유효한 승인인지(`action digest`와 `expiry`)를 날려 버리면, 엉뚱한 대상에 옛 승인이 재활용되는 보안 구멍이 열린다.

실습을 짤 때는 완료된 읽기 1건, 결재 대기 승인 1건, `unknown` 쓰기 1건, 만료된 기억 1건, 철 지난 하위 결과 1건을 한 이력에 넣고 압축 전후의 서사 토큰 수·보존된 제어 ID·미해결 효과 집합·승인 해시·세대 번호를 일대일로 대조한다. 이때 ‘요약 생성 자체의 실패’(네트워크나 모델 오류)와 ‘요약 검증 실패’(필수 ID 누락으로 인한 계약 위반)도 별도 오류 코드로 나누어야 원인을 즉시 잡을 수 있다.

```python
# 의사 코드: 세대 교체의 compare-and-swap 경계를 나타낸다.
def install_compaction(run, base_generation, compacted):
    if run.generation != base_generation:
        return "stale_compaction"
    if not run.required_control_ids <= compacted.retained_ids:
        return "loss_detected"
    run.replace_history(compacted.summary, compacted.control_state)
    run.generation += 1
    return "installed"
```

만약 두 개의 압축 작업이 거의 동시에 출발했다면, 뒤늦게 끝난 옛 요약본이 그사이 새로 진행된 최신 대화록을 덮어쓰지 못하도록 반드시 위 코드처럼 기준 세대(`base_generation`)를 비교하고 교체(`compare-and-swap`)해야 한다. 테스트 픽스처는 매번 글자 하나 안 틀리는 똑같은 요약 문장을 요구할 필요가 없다. 대신 필수 제어 ID 보존, `unknown` 효과 집합 불변, 철 지난 설치 거부, 토큰 예산 상한 준수처럼 실행의 안전 의미를 지키는 기준을 판정관(`oracle`)으로 세운다. 마지막으로 내 시스템의 방아쇠 주인, 요약 생성기, 불변식 검증기, 세대 장착기, 실패 시 처분 규칙을 다섯 줄짜리 메모로 정리해 두면 세대 전환의 뼈대가 완성된다.
