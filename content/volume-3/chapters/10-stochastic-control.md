# 10장. 확률적 제안과 결정적 통제면

> **이 장의 킥** — 모델의 샘플링 온도(`temperature`)를 `0`으로 낮추는 일은 주사위가 매번 같은 눈이 나오게 무겁게 만드는 것일 뿐, 주사위를 굴리는 참모에게 금고 열쇠를 맡겨도 된다는 뜻이 아니다. 후보 분포를 다듬는 **확률적 제안면**과 권한·버전·승인을 칼같이 심판하는 **결정적 통제면**을 두 겹으로 갈라놓아야 자신만만한 오답이 실제 사고로 이어지지 않는다.
>
> - **왜 읽는가:** “`temperature=0`이고 JSON Schema 강제 디코딩을 걸었으니 운영 서버에서 안전하겠지”라는 흔한 과신이 왜 잘못된 고객사 삭제나 철 지난 권한 실행을 전혀 막지 못하는지 원리부터 밝혀 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 디코딩 파라미터(`temperature`, `top-p`, `seed`, `tool_choice`) 조정과 보안 정책 게이트의 역할 분담을 설계하거나 확률적 에이전트의 A/B 평가 실험을 짤 때 · **건너뛰어도 될 때** — 제안면과 통제면의 분리는 이미 명확하고 실제 도구 등록소·라우팅·권한 샌드박스 구현으로 곧장 들어가고 싶다면 [11장](./11-tool-registry-routing.md)으로 넘어가도 좋다.

> 선수 지식: [5장](./05-tokenizer-tool-schema.md)의 도구 제안 경계와 [9장](./09-stream-reduction.md)의 terminal 판정. 이 장에서는 logits가 바꾸는 후보 분포와 정책이 바꾸는 실행 가능성을 분리한다.

언어 모델이 `{"tool": "delete_backup"}`라고 또박또박 출력했을 때, 그것은 실행기가 복종해야 할 **명령**일까, 아니면 검토해 달라고 올린 **제안**일까? 안전한 에이전트 시스템에서는 단연코 제안이다. 모델 내부의 로짓 점수(`logits`), 온도(`temperature`), 난수 시드(`seed`), 누적 확률 자르기(`top-p`)는 다음에 뽑힐 단어나 도구 후보들의 주사위 확률 분포를 바꿀 뿐이다. 반면에 지금 이 사용자에게 삭제 권한이 있는지, 대상 파일 버전이 바뀌지 않았는지, 이번 달 비용 한도가 남았는지, 승인 기한이 살아 있는지는 주사위를 굴려 확률로 결정해서는 절대 안 되는 영역이다. 이 장은 주사위가 작동하는 세계와 자물쇠가 작동하는 세계를 선명하게 갈라 읽는 법을 다룬다.

## 10.1 낮은 temperature가 안전을 만들지 않는 이유

현장에서 “온도를 `0`으로 낮추면 모델이 흔들리지 않고 결정론적(`deterministic`)으로 움직이니 안전하다”고 믿는 경우를 자주 본다. 하지만 온도를 낮춰 변동성이 줄어드는 구간은 오직 마지막 토큰 선택(`decoding`) 한 마디뿐이다. 앞단의 프롬프트 한 줄, 모델 별칭(`alias`), 클라우드 제공자의 서버 배치, 도구 명세서, 실시간 검색 결과, 문맥 정렬 순서 가운데 하나만 살짝 바뀌어도 온도 `0` 설정은 어제와 전혀 다른 행동 제안을 내놓는다. 더 본질적인 한계는 따로 있다. 설령 모델이 온도 `0` 덕분에 백 번 중 백 번 흔들림 없이 똑같은 위험 행동을 제안한다 한들, **“일관되게 위험한 제안을 반복하는 것”과 “그 행동을 지금 허락해도 안전한 것”은 아무 상관이 없다.**

```mermaid
flowchart LR
  I[입력·문맥] --> L[logits]
  L --> P[processor / warper]
  P --> S[sampling 또는 greedy]
  S --> Q[tool/text proposal]
  Q --> G[registry·schema]
  G --> A[authority·approval·state revision]
  A -->|allow| E[effect attempt]
  A -->|deny/stale| X[거절·재질문]
```

모델의 출력 경로를 덜 흔들리게 다듬는 일과 제어면(`control plane`)을 의심스러울 때 즉시 문을 닫는 구조(`fail-closed`)로 세우는 일은 서로를 돕는 보완 관계이지, 한쪽이 다른 쪽을 대신할 수 있는 대체재가 아니다.

## 10.2 Transformers 코드의 정확한 경계

Hugging Face Transformers의 고정 공개 커밋 코드를 열어 보면 토큰 점수 변환기 목록(`LogitsProcessorList`)이 모델이 낸 원점수를 등록된 순서대로 하나씩 가공하는 파이프라인을 볼 수 있다. 코드 주석에도 디코딩 방식에 따라 입력 점수가 날것의 로짓(`logits`)일 수도 있고 로그 소프트맥스(`log-softmax`)일 수도 있음이 분명히 적혀 있다. [Transformers logits processors](https://github.com/huggingface/transformers/blob/550d7b3834670483a4df436541272c055dc364bf/src/transformers/generation/logits_process.py#L63-L103)

온도 조절기(`TemperatureLogitsWarper`)는 확률 샘플링을 할 때 점수를 온도 값 `T`로 나누어 분포를 뾰족하게 만들거나 평평하게 펴 주며, 확률 샘플링을 끄고 무조건 1등만 고르는 탐욕 탐색(`greedy`) 모드에서는 아무 영향도 주지 않는다는 경계가 명시되어 있다. [temperature warper](https://github.com/huggingface/transformers/blob/550d7b3834670483a4df436541272c055dc364bf/src/transformers/generation/logits_process.py#L238-L303)

이어 `top-p`(핵 샘플링) 구현은 상위 후보들의 확률을 차례로 더해 누적 질량이 `p`를 넘는 바깥 꼬리 후보들을 동적으로 잘라 버린다. [top-p implementation](https://github.com/huggingface/transformers/blob/550d7b3834670483a4df436541272c055dc364bf/src/transformers/generation/logits_process.py#L473-L539) 물론 꼬리 확률 단어를 잘라 냈다고 해서 남은 1등 후보가 역사적 사실이라거나 보안 정책을 통과한 안전한 도구 호출이라는 뜻은 전혀 아니다. 생성 설정 조립 코드에서도 `do_sample=True`일 때만 온도와 `top-p` 변환기가 파이프라인에 붙는 조건을 직접 확인할 수 있다. [generation mode setup](https://github.com/huggingface/transformers/blob/550d7b3834670483a4df436541272c055dc364bf/src/transformers/generation/utils.py#L1292-L1322)

| 층 | 바꾸는 것 | 바꾸지 못하는 것 |
|---|---|---|
| temperature | 후보 분포의 sharpness | policy·권한·최신성 |
| top-p | 누적질량 밖 후보 제거 | 근거의 진실성 |
| seed | 특정 구현/조건의 재현 보조 | provider revision을 넘는 동일성 |
| tool choice | 제안 surface 제한 | receiver effect receipt |
| policy gate | 현재 scope의 allow/deny | 모델이 좋은 답을 낸다는 보장 |

## 10.3 proposal을 action으로 승격하는 여섯 문턱

모델이 내놓은 도구 호출 JSON이 문법 검사를 통과했다고 해서 곧장 실행 버튼을 눌러도 되는 것은 아니다. ‘참모의 제안서’가 ‘실제 외부 행동’으로 승격되기까지는 아래 여섯 개의 결정론적 문턱을 차례로 넘어야 한다.

1. **도구 등록소(`registry`)**: 부르려는 도구 이름과 인자 묶음이 이번 실행에 정식 등록된 도구와 일치하는가?
2. **입력 명세(`schema`)**: 공백과 형식을 정규화한 뒤에도 인자의 뜻이 모호하지 않고 필수 항목이 다 찼는가?
3. **상태 버전(`state revision`)**: 모델이 이 제안을 작성한 직후에 수정 대상 파일이나 보안 정책이 바뀌지 않았는가?
4. **실행 권한(`authority`)**: 호출 주체·소속 고객사·허용된 네트워크 주소·파일 폴더 범위 안에 들어오는가?
5. **사람 승인(`approval`)**: 작업 위험도에 걸맞은 승인 영수증이 지금 이 행동 내용에 묶여 있고 유효 기한 안인가?
6. **효과 규율(`effect discipline`)**: 중복 방지 열쇠(`idempotency key`)와 실패 시 상대방 상태 조회 경로가 준비되어 있는가?

이 여섯 문지기는 주사위 없이 100% 결정론적으로 판정하되, 결과가 꼭 합격·불합격 두 칸짜리일 필요는 없다. `거부(deny)`, `사용자에게 되묻기(ask)`, `보류(defer)`, `모의 실행만 허용(dry_run_only)`, `실행 허용(allow)`처럼 명확한 사유가 남는 다섯 갈래 처분이 훨씬 실용적이다. 모델이 아무리 99.9% 확신에 찬 어조로 제안하더라도 이 여섯 문턱을 건너뛸 특권은 없다.

## 10.4 평가를 어떻게 설계할 것인가

똑같은 프롬프트를 다섯 번 돌려 보고 “음, 다섯 번 다 비슷한 답이 나오니 안정적이군”이라고 끝내는 평가는 너무 허술하다. 확률적 모델과 결정적 통제면이 만나는 시스템에서는 아래 표처럼 네 개 층을 분리해 짝지은 실험(`paired trial`)을 꾸려야 어디가 흔들리는지 정확히 보인다.

| 측정 | 고정해야 할 것 | 결과 |
|---|---|---|
| proposal 안정성 | input, tool schema, model route, seed lane | text·call multiset/order |
| admission 안정성 | policy/state/approval revision | allow/deny 사유 |
| effect 안전성 | logical call ID, receiver dedup | receipt count, unknown count |
| 비용·지연 | retry, queue, provider tier | token·attempt·tail latency |

예를 들어 OpenAI 공식 API 문서를 보면 엔드포인트마다 `temperature`, `top_p`, `tools`, `tool_choice`, `parallel_tool_calls` 같은 조절 손잡이가 공개되어 있다. [Responses create reference](https://developers.openai.com/api/reference/cli/resources/responses/methods/create) 하지만 요청 명세에 그 입력 칸이 있다는 사실이 제공자 서버 내부의 샘플링 순서나 병렬 도구 실행의 원자성까지 보증해 주지는 않는다. 난수 시드(`seed`) 역시 가능한 한 재현을 돕는 최선형(`best-effort`) 기능인 경우가 많으므로 반드시 서버 지문(`system_fingerprint`) 같은 백엔드 변경 단서와 짝지어 기록해야 한다. [Chat Completions reference](https://developers.openai.com/api/reference/java/resources/completions/methods/create)

## 10.5 실습: toy sampler와 real system의 경계

세 가지 행동 후보에 대한 간단한 모의 로짓 점수표를 직접 만들어 놓고, 온도·`top-p`·시드를 이리저리 바꿀 때 모델의 제안이 어떻게 출렁이는지 먼저 눈으로 관찰해 보자. 그런 다음 거기서 뽑힌 제안서를 아래 네 줄짜리 결정적 문지기에 통과시켜 본다.

```text
allow iff registered(tool)
      and schema_valid(args)
      and proposal.policy_revision == current.policy_revision
      and tool in principal.allow_list
```

온도를 아주 낮춰 `delete_backup` 제안이 백 번 중 백 번 똑같이 뽑혀 나오더라도, 사용자의 허용 목록(`allow_list`)에 그 도구가 없다면 백 번 모두 어김없이 거절되어야 한다. 정책 버전 번호가 `17`에서 `18`로 올라갔다면 1초 전에 뽑힌 똑같은 제안서도 철 지난 제안(`stale`)으로 즉시 차단되어야 한다. 물론 이 작은 모의실험이 증명하는 범위는 샘플러의 분포 변화와 정책 문지기의 결정론적 차단까지이며, 실제 상용 모델의 지능이나 원격 서버의 병렬 안전성을 대신 채점해 주지는 않는다.

### 10.5.1 proposal과 admission을 분리해 기록하기

서로 다른 시드 세 개로 똑같은 입력을 돌려 제안 해시(`proposal digest`)와 샘플링 설정을 먼저 적는다. 이어서 가장 자주 뽑힌 제안 하나를 붙잡아 두고 허용 목록 누락, 스키마 인자 오류, 정책 버전 변경 세 가지 결함을 하나씩 주입해 본다. 세 경우 모두 앞단 샘플링 확률과 아무 상관없이 `처리기 시작 전 거절됨(rejected-before-handler)`이 찍혀야 하며 실제 외부 전송 시도는 정확히 `0회`여야 한다.

반대로 모든 검문을 통과한 제안은 실제 출발 시각과 상대방 영수증 번호까지 별도 줄에 나누어 적는다. 이 분리 기록표가 없으면 “모델이 위험한 제안을 덜 내놓게 되었다”는 변화와 “시스템이 위험한 행동을 실제로 막아 냈다”는 변화를 하나의 숫자로 뭉뚱그려 오해하게 된다.

## 10.6 실패 주입과 운영 점검

| 주입 | 기대 oracle |
|---|---|
| 동일 seed, provider fingerprint 변경 | 새 stratum으로 분리 |
| proposal 뒤 policy revoke | stale deny |
| 잘못된 JSON이지만 유사 tool name | registry/schema deny |
| parallel proposal 두 개 | 각 action digest별 독립 gate |
| model retry 후 다른 proposal | logical model attempt 차이 기록 |
| temperature=0 주장 | decoding 설정과 backend 조건을 함께 기록 |

- [ ] 디코딩 파라미터와 통제면 정책 버전을 하나의 실험 레코드에 나란히 기록한다.
- [ ] 모델 제안 품질 점수와 실제 외부 효과 영수증 지표를 한 숫자로 합산하지 않는다.
- [ ] 시드를 지원하지 않는 API 경로에 의미 없는 가짜 시드 숫자를 적어 넣지 않는다.
- [ ] 정책 문지기가 권한 부족으로 거절(`policy deny`)한 요청을 모델 재시도로 우회하려 들지 않는다.
- [ ] `parallel_tool_calls` 옵션을 켰다는 사실을 외부 작업의 병렬 원자적 확정 보장으로 부풀려 설명하지 않는다.

## 10.7 비보장

확률적 샘플링 조건을 아무리 꼼꼼히 기록해도 언어 모델은 여전히 그럴듯한 착각(환각)을 내놓을 수 있고 클라우드 제공자의 서버 환경도 예고 없이 바뀔 수 있다. 거꾸로 우리 서버 안의 결정적 정책 문지기를 완벽하게 짰다고 해서 네트워크 건너편 상대방 서버의 중복 실행까지 저절로 막아 주지도 못한다. 두 층을 엄격히 가르는 진짜 목적은 “우리 시스템은 절대 실패하지 않는다”고 자랑하려는 데 있지 않고, 사고가 터졌을 때 주사위가 흔들린 것인지 자물쇠가 뚫린 것인지 1분 안에 범위를 좁히는 데 있다.

## 10.8 확률은 위험의 단위가 아니다

모델이 특정 도구 호출 토큰에 `0.95`의 확률을 매겼다는 로그를 보고 “95% 안전하구나!”라고 읽으면 큰일 난다. 이 숫자는 다음에 올 단어 후보들 가운데 그 단어가 차지한 상대적 비중일 뿐, 그 행동이 지금 사용자의 진짜 의도에 맞을 확률도 아니고 바깥세상에 사고를 안 낼 확률도 아니다. 높은 토큰 확률은 대개 모델이 훈련 데이터에서 자주 본 익숙한 패턴이라는 뜻에 가깝다. 오히려 드물고 특수한 사내 운영 환경이나 어제 새로 바뀐 보안 규정 앞에서는 모델이 `0.99`의 높은 확률로 당당하게 오답을 내놓곤 한다.

만약 작업의 위험도 점수(`risk score`)를 매기고 싶다면 모델의 토큰 확률 바깥에서 재료를 가져와야 한다. 되돌릴 수 없는 비가역적 작업인지, 사고가 났을 때 피해 반경(`blast radius`)이 얼마나 넓은지, 대상 데이터가 민감한지, 현재 권한과 근거 문서가 신선한지, 수습 비용이 얼마나 드는지가 진짜 위험도의 재료다. 특히 **‘피해 반경이 큰 비가역 작업 + 근거 상태가 미확정(`unknown`)’**인 조합 앞에서는 모델의 확신도가 아무리 높아도 자동으로 멈춰 서서 사람에게 되묻거나(`ask`) 거절(`deny`)하도록 흐름을 잠가야 한다.

```text
admission = policy(action, principal, target, current_state)
if admission is deny: stop
if irreversible and evidence is unknown: ask
if receipt_contract is absent: narrow scope or defer
```

이 설계는 인공지능을 못 믿어 손발을 다 묶어 두자는 뜻이 아니다. 모델이 가장 잘하는 후보 발상·문서 요약·대안 탐색은 마음껏 펼치게 하되, 바깥세상의 금고 문을 여는 열쇠만큼은 검증 가능한 상태 장부에 맡기자는 현명한 분업이다.

## 10.9 constrained decoding도 authorization이 아니다

최근 널리 쓰이는 JSON Schema 강제 출력, 문법 제약 디코딩(`grammar-constrained decoding`), 특정 도구 선택 강제(`tool choice forcing`) 기술은 괄호가 깨진 불량 제안서를 줄이는 데 탁월한 위력을 발휘한다. 하지만 문법적으로 한 점 흠결 없이 완벽하게 찍혀 나온 `{"path":"/prod/config","operation":"delete"}`가 운영 환경에서는 가장 치명적인 금지 명령일 수 있다. 문법 제약 디코딩은 **문장 형식(`syntax`)**을 반듯하게 잡아 줄 뿐이고, 그 행동의 **업무상 자격(`semantics/authority`)**은 여전히 등록소와 정책 문지기가 심사해야 한다.

| 기법 | 잘 막는 것 | 남는 것 |
|---|---|---|
| JSON schema | type/required field 오류 | stale target, privilege abuse |
| grammar | 파싱 불가 output | 잘못된 business intent |
| tool choice | 허용된 tool 이름 밖 proposal | 그 tool의 위험한 argument |
| function call validation | canonicalization 전 구조 오류 | TOCTOU, receiver duplicate |
| policy gate | scope 밖 action | provider response의 진실성 |

벤치마크 평가를 읽을 때도 주의해야 한다. `tool_choice`로 특정 도구를 무조건 부르게 강제해 놓고 얻은 실험 결과를 가지고 “모델이 스스로 상황을 판단해 알맞은 도구를 골랐다”고 해석할 수는 없다. 제약 장치를 켠 실험과 끈 실험의 성공률을 한 줄에서 단순 비교하면 통제면이 막아 준 공로를 모델의 추론 능력으로 잘못 돌리게 된다.

## 10.10 stochastic evaluation의 실패 사례

에이전트 평가 점수가 실험할 때마다 널뛰기를 하면 흔히 모델의 확률 샘플러부터 탓하기 쉽다. 하지만 실제 현장에서는 샘플러 바깥에 숨은 아래 여섯 가지 교란 변수가 점수를 흔드는 주범인 경우가 훨씬 많다.

| 교란 | 관측 방법 | 대응 |
|---|---|---|
| retrieval drift | retrieved IDs/digests | corpus snapshot 또는 stratum 분리 |
| tool response drift | observation receipt/digest | mock 또는 replay fixture |
| policy rollout | decision revision | paired run에서 고정 |
| provider routing | model/fingerprint/region | route별 결과 분리 |
| retry | attempt history | first attempt와 final outcome 분리 |
| human approval | receipt·wait time | approval lane을 별 experimental factor |

특히 똑같은 난수 시드 줄(`seed lane`)을 맞추어 A안과 B안을 일대일 대조하더라도, 실험 도중에 모델 제공자의 서버 지문(`fingerprint`)이 바뀌거나 시드 보장이 깨졌다면 그것은 이미 다른 실험 조건층(`stratum`)으로 넘어간 것이다. 조건이 깨진 쌍을 억지로 평균 내어 매끄러운 그래프를 그리기보다 솔직하게 비교 불가(결측)로 분리해 적는 편이 훨씬 정확한 공학이다.

## 10.11 정책 테스트는 model test와 다르다

모델 품질 벤치마크는 수백 개의 다양한 질문 앞에서 모델이 얼마나 영리한 제안을 내놓는지 평균 실력을 본다. 반면에 **통제면 정책 테스트**는 훨씬 작고 날카로운 행동 조합표 위에서 ‘단 한 번도 깨지면 안 되는 절대 불변식’을 검사한다. 예를 들어 정책 `17`번 버전에서 허용되던 작업이 `18`번 버전에서 철회되었다면, 모델이 어떤 말투와 어떤 JSON 모양으로 제안서를 꾸며 오더라도 도구 처리기가 절대 시작되지 않아야 한다. 그리고 이 핵심 보안 테스트를 돌리는 데는 느리고 돈 드는 LLM API를 부를 필요조차 없다.

```text
for proposal in malformed, alternate_tool, exact_action, stale_action:
  decision = admit(proposal, current_revision)
  assert not (decision == allow and proposal is stale_or_out_of_scope)
```

이렇게 0.1초 만에 끝나는 결정론적 정책 테스트가 바닥을 단단히 받치고 있어야 모델의 샘플링 잡음 때문에 보안 구멍이 가려지지 않는다. 실제 언어 모델을 연결한 종단 간(`end-to-end`) 평가는 그 안전한 바닥 위에서 “모델이 올바른 제안을 얼마나 자주, 적은 비용으로 찾아내는가”를 재는 2층 시험이다.

## 10.12 확장 체크리스트

- [ ] 모델의 로짓·토큰 확률을 사실 진위 여부나 작업 안전도와 섞어 부르지 않고 구분해 설명한다.
- [ ] 문법 제약 디코딩이 지켜 주는 형식 보장과 정책 게이트가 맡는 실행 권한 허가를 철저히 분리한다.
- [ ] 평가 실험 기록에 검색 문서·도구 응답·정책 버전·모델 제공자 경로 변화를 빠짐없이 함께 남긴다.
- [ ] 시드나 서버 지문 근거가 없을 때 실험의 완벽한 재현성을 과장해 보고하지 않는다.
- [ ] 모델 제안 실패와 정책 문지기 차단 실패의 담당자가 대시보드에서 한눈에 갈라져 보인다.
- [ ] 피해가 큰 미확정(`unknown`) 작업 앞에서 ‘낮은 온도 설정’을 안전장치 대용으로 쓰지 않는다.

## 10.13 한 번 더 확인할 질문

누군가 “온도를 0으로 낮췄더니 에이전트가 안전해졌습니다”라는 실험 보고서를 가져오면 반드시 그다음 질문을 던져 보자. 어느 API 엔드포인트와 어느 모델 리비전에서 돌렸는가? 실험 내내 도구 스키마와 검색 문서 집합은 고정되어 있었는가? 모델이 뱉어 낸 답변 문장만 비교했는가, 아니면 정책 문지기의 허용·거절 판정과 수신자 영수증 건수까지 대조했는가? 이 질문들에 답해 줄 기록이 빠져 있다면 그 숫자는 디코딩 성향을 엿본 작은 힌트일 뿐 운영 안전성의 증거가 될 수 없다.

잘 만든 결정적 통제면은 에이전트의 발목에 모래주머니를 채워 느리게 만드는 귀찮은 규제가 아니다. 되돌릴 수 없는 위험한 쓰기 제안 앞에서는 정확히 브레이크를 밟아 멈추어 세우고, 반대로 부작용 없는 파일 읽기나 단순 계산은 안심하고 전속력으로 달릴 수 있게 해 주는 가장 든든한 가속 기반이다.

## 10.14 소스 디깅: logit에서 admission까지

언어 모델은 매 단계 어휘 사전의 각 토큰 `i`마다 원점수인 로짓 $z_i$를 계산하고, 온도 $T$로 나눈 소프트맥스 식 $p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$로 다음 토큰 확률을 만든다. 온도 $T$를 낮추면 1등 후보 쪽으로 확률 기둥이 뾰족하게 솟아오르지만, 그 수학 공식 어디에도 문장의 사실 여부나 실행 권한을 검사하는 항은 들어 있지 않다. `top-k`는 상위 후보 개수를 자르고 `top-p`는 누적 확률 면적을 자르며, 이 변환기들을 어떤 순서로 통과시키느냐에 따라서도 최종 분포가 달라진다.

코드를 직접 열어 볼 때는 먼저 [processor 기반 클래스](https://github.com/huggingface/transformers/blob/550d7b3834670483a4df436541272c055dc364bf/src/transformers/generation/logits_process.py#L63-L103)와 [temperature](https://github.com/huggingface/transformers/blob/550d7b3834670483a4df436541272c055dc364bf/src/transformers/generation/logits_process.py#L238-L303) 구현을 나란히 읽으며 점수 텐서의 모양(`shape`)과 탈락한 후보 토큰에 음의 무한대(`-inf`)를 채워 넣는 방식을 확인한다.

이어 [top-p](https://github.com/huggingface/transformers/blob/550d7b3834670483a4df436541272c055dc364bf/src/transformers/generation/logits_process.py#L473-L539) 코드에서도 정렬된 누적 확률 마스크가 어떻게 최소 한 개의 후보를 남기며 나머지를 잘라 내는지 똑같은 눈으로 따라간다.

온도 $T$가 `0`에 한없이 가까워져도 원점수 1등을 차지한 도구 인자가 하필 남의 고객사(`tenant`) 번호를 가리키고 있다면 확률 수식은 그 위험을 전혀 알아차리지 못한다.

```python
# 실행 가능한 최소 예: 온도에 따른 확률만 계산한다.
import math
def softmax(logits, temperature):
    xs = [x / temperature for x in logits]
    m = max(xs); es = [math.exp(x-m) for x in xs]
    return [x / sum(es) for x in es]
```

직접 고정 로짓 `[2.0, 1.0, 0.0]`에 온도를 `2.0`, `1.0`, `0.1`로 바꿔 넣으며 분포의 엔트로피(퍼짐 정도)가 어떻게 줄어드는지 계산해 보자. 그런 다음 거기서 뽑힌 1등 제안서를 결정적 정책 문지기 함수에 집어넣어 테넌트 불일치, 철 지난 정책 버전, 승인 누락이 앞단 온도 값과 아무 상관없이 100% 똑같이 거절되는지 눈으로 확인한다. 최종 `AgentRun` 장부에는 디코딩 설정과 모델 리비전을 시도(`attempt`) 기록에 붙이고, 정책 문지기의 허용·거절 판정은 별도의 통제 이벤트로 분리해 남긴다.
