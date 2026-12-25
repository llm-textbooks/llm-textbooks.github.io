# 1장. 한 요청이 끝났다는 말의 무게

> **이 장의 킥** — 택배 주문 1건(`logical call`)과 배달 기사가 초인종을 두 번 누른 시도(`attempt`), 그리고 현관에 물건이 놓였다는 수령 확인증(`receipt`)은 모두 다른 사건이다. 에이전트 실행을 이 단위로 쪼개어 적기 시작하면 “장애 뒤에 다시 실행해도 안전한가?”라는 질문에 추측이 아닌 기록으로 답할 수 있다.
>
> - **왜 읽는가:** 네트워크가 끊겨 화면에는 “취소됨”이 떴는데 뒤에서는 배포 알림이 날아가는 유령 사고를 막고, 상태마다 명확한 책임자(`owner`)와 ‘확인 불가(`unknown`)’ 자리를 세우는 첫 뼈대를 잡는다.
> - **읽기 가이드:** **꼭 읽을 때** — 에이전트 루프의 식별자 체계를 처음 설계하거나 화면 완료와 실제 외부 효과 완료를 섞어 기록하던 습관을 고치고 싶을 때 · **건너뛰어도 될 때** — `Run`·`Turn`·`logical call`·`attempt`·`receipt` 구분이 이미 익숙하다면 상태 전이 함수를 직접 짜는 [2장](./02-react-state-machine.md)이나 외부 효과 멱등성을 다루는 [13장](./13-logical-call-effect.md)으로 바로 가도 좋다.

## 열여덟 사건으로 보는 한 번의 실행

내 컴퓨터에서 돌아가는 작은 에이전트 실행 한 건을 자료 검색부터 최종 수신 확인까지 한 순간도 빠짐없이 기록해 보았다. 하나의 실행 번호(`run_id`)와 추적 번호(`trace_id`) 아래에서 1번부터 18번까지 차례로 번호가 매겨진 사건들이 일어났다. 후보 문서 검색, 열람 권한 확인, 원본 파일의 줄 번호와 내용 지문(`hash`) 대조, 세 갈래 동시 계산, 취소 요청과 취소 확인, 실제 변경 적용, 그리고 상대방 수신기가 재시작된 뒤에도 완료 확인서가 그대로 남아 있는지 조회하는 단계까지 이어졌다.

|관측 단위|수|읽어야 할 의미|
|---|---:|---|
|검색 후보|3|답도, 실행 권한도 아닌 후보|
|초기 권한 허용|2|그 시점에 읽을 수 있었다는 판정|
|검증된 고유 근거|1|파일·행·세대·해시가 일치한 근거|
|실행 갈래|3|근거 세 개가 아니라 같은 근거를 쓴 계산 세 개|
|수신 확인서|1|승자 효과가 로컬 수신자에 적용된 근거|

```mermaid
flowchart LR
  U[Run] --> T[Turn]
  T --> M[Model attempt]
  M --> C[Logical call]
  C --> A1[Tool attempt 1]
  C --> A2[Tool attempt 2]
  A1 --> E[External effect]
  A2 -. reconcile .-> E
  E --> R[Durable receipt]
```

왜 굳이 `run`(전체 실행), `turn`(대화 차례), `attempt`(시도), `logical call`(논리 호출), `effect`(외부 효과)처럼 이름표를 여러 개로 나누어 붙일까? 각각의 수명과 책임이 전혀 다르기 때문이다. 택배 주문을 떠올려 보면 쉽다. 내가 쇼핑몰에서 책 한 권을 주문한 사건이 논리 호출(`logical call`) 1건이라면, 배달 기사가 우리 집 초인종을 처음 눌렀다가 응답이 없어 다시 누른 것은 실행 시도(`attempt`)가 2번 일어난 것이다. 초인종을 두 번 눌렀다고 해서 책 주문이 두 권으로 늘어나면 큰일 난다. 반대로 한 번의 대화 차례(`turn`) 안에서 ‘설정 파일 고치기’와 ‘공지 채널에 알림 보내기’를 함께 시켰다면, 이는 바깥세상에 남는 변화가 둘이므로 논리 호출도 두 개, 외부 효과도 두 개로 나누어야 한다. 이 구분이 똑바로 서 있어야 장애가 났을 때 “지금 다시 실행해도 괜찮을까?”라는 질문에 막연한 짐작이 아니라 수신자의 실제 기록으로 답할 수 있다.

토요일 밤, 운영 서버 배포 브랜치의 설정 파일을 고쳐 달라는 급한 요청이 들어왔다고 해 보자. 에이전트는 코드 저장소를 읽고, 수정안을 짜서 사용자에게 보여 주고 승인까지 받았다. 그런데 막 작업을 실행하던 찰나 네트워크가 잠깐 끊겼다. 사용자의 화면에는 “취소됨”이라는 빨간 글씨가 떴는데, 몇 초 뒤 사내 알림 채널에는 “배포 설정 변경 완료!”라는 메시지가 올라왔다. 운영자는 등골이 서늘해진다. 설정 파일은 실제로 바뀐 걸까, 안 바뀐 걸까? 알림 메시지는 딱 한 번만 나간 게 맞을까? 지금 다시 실행 버튼을 누르면 수습이 될까, 아니면 사고가 두 배로 커질까?

이 장은 바로 그 난감한 순간을 정면으로 다룬다. 에이전트를 “질문에 그럴듯한 문장으로 답하는 똑똑한 챗봇” 정도로만 이해해서는 이 사고에 아무 답도 내놓을 수 없기 때문이다. 현실의 소프트웨어에서 사용자의 요청 한 건은 짧은 대답 한 줄이 아니라 **여러 단계의 상태를 거치며 움직이는 실행**이다. 입력을 받아 문맥을 조립하고, 실시간으로 흘러들어오는 모델의 출력 조각을 모으고, 도구 호출 자격을 심사하고, 바깥세상에 흔적을 남기거나 미처 남기지 못한 채 멈춰 선다. 이 경계선 가운데 하나라도 흐릿해지면 우리가 일상적으로 쓰는 “성공”, “취소”, “재시도”라는 짧은 단어가 사람마다 전혀 다른 사건을 가리키게 된다.

이 책에서는 이 전체 흐름을 묶어 `AgentRun`이라고 부른다. 특정 라이브러리의 클래스 이름이 아니라, 사용자의 요청에서 출발해 최종 응답이나 중단 판정에 이르기까지 꼬리표를 달아 끝까지 추적할 수 있는 실행 단위라는 뜻이다. 1장의 목표는 단 하나다. 독자가 눈앞에서 꼬여 버린 장애 장면을 마주했을 때, 당황해서 재실행 버튼을 누르는 대신 어느 장부를 열어 누구의 책임과 기록을 먼저 확인해야 하는지 또렷하게 짚어 내도록 만드는 것이다.

## 1.1 실패 장면부터 시작한다

구체적인 상황 하나를 기준점 삼아 보자. 사용자가 에이전트에게 이렇게 지시했다. “`config/production.yaml` 파일의 제한 시간(`timeout`)을 30초로 고치고, 왜 바꿨는지 배포 알림 채널에 공지해 줘.” 이 일을 해내려면 파일을 읽는 도구와 밖을 바꾸는 쓰기 도구가 둘 다 필요하다. 언어 모델은 먼저 파일을 읽겠다고 제안하고, 이어서 수정 명령과 메시지 발송 명령을 차례로 제안한다. 주의할 점은 모델이 두 도구를 어디까지나 *제안*했을 뿐이라는 사실이다. 모델이 똑같은 형식의 JSON으로 출력했다고 해서 읽기와 쓰기가 같은 무게의 행동이 되지는 않는다.

파일 읽기는 대개 한 번 더 실행해도 세상이 달라지지 않는다. 하지만 파일 덮어쓰기나 메시지 전송은 바깥세상에 되돌리기 힘든 흔적을 남긴다. 이미 사내 메신저로 알림이 날아갔을 수도 있고, 상대 서버가 요청을 받아 처리를 끝냈는데 돌아오던 응답 패킷만 길에서 사라졌을 수도 있다. 요청을 보낸 쪽에서 시간 초과(`timeout`) 경고를 보았다는 사실은, 요청을 받는 쪽에서 아무 일도 일어나지 않았다는 증거가 절대 아니다.

이 장에서 계속 살펴볼 기준 시나리오에서는 한 번의 실행이 아래 여덟 단계를 거치며 흔들린다.

1. 사용자의 요청을 접수하고 이번 대화 차례(`turn`)를 시작한다.
2. 현재 지시문, 이전 대화, 작업 폴더 상태, 쓸 수 있는 도구 목록을 모아 모델에 넘길 입력 꾸러미를 조립한다.
3. 모델이 실시간 스트림으로 읽기 도구와 쓰기 도구 호출 제안을 내보낸다.
4. 읽기 도구가 가져온 파일 내용이 다음 단계 모델 입력에 합류한다.
5. 길어진 대화를 압축하거나 하위 에이전트(`child`)에게 일을 나누어 주는 사이에 부모 쪽 상태가 바뀐다.
6. 실제로 쓰기 도구를 실행하기 직전에 사람 승인이 여전히 유효한지 다시 확인한다.
7. 쓰기 도구가 막 실행되는 도중에 네트워크가 끊기거나 실행기 프로세스가 강제로 종료된다.
8. 시스템은 멋대로 성공이나 실패를 지어내지 않고, 살아남은 기록을 바탕으로 재개·상대방 상태 조회·판단 보류 가운데 안전한 길을 고른다.

이 복잡한 과정을 “모델 → 도구 → 답변”이라는 화살표 두 개로 납작하게 줄여 버리면 치명적인 착각 두 가지가 생긴다. 첫째, 사용자 화면에 뜬 완료 문구와 실제 외부 작업의 완료를 똑같은 사건으로 착각한다. 둘째, 문제가 생겼을 때 다시 시도하는 일을 언제나 안전한 복구라고 믿어 버린다. 튼튼한 에이전트 시스템은 이 둘을 처음부터 다른 장부에 나누어 적는다.

## 1.2 왜 실행을 상태 기계로 읽어야 하는가

언어 모델과 실행기는 역할이 분명히 나뉜다. 언어 모델은 “다음에 이런 행동을 해 보면 어떨까?” 하고 후보를 제안하는 참모이고, 그 제안을 받아 자격을 따진 뒤 실제 상태를 바꾸는 주체는 실행기다. 이렇게 분업을 그어 놓으면 사고가 났을 때 책임 소재가 선명해진다. 모델이 `send_message`라는 도구 이름을 출력했더라도 실제로 메시지를 쏘아 보낼 열쇠를 쥔 쪽은 모델이 아니라 도구 경계의 문지기다. 거꾸로 실행기가 도구 실행 결과를 받아 적었더라도, 그 결과를 다음 모델 입력에 그대로 보여 줄지 가릴지 결정하는 문지기는 또 따로 있을 수 있다.

가장 기본이 되는 실행 상태 장부(`ledger`)는 아래 여덟 칸으로 나누어 두는 편이 안전하다.

| 단위 | 질문 | 예 | 누가 소유해야 하는가 |
|---|---|---|---|
| Run | 무엇을 하나의 요청으로 묶는가 | `run-7f…` | session/thread 관리자 |
| Turn | 이번 사용자 입력에 대한 한 번의 진행은 무엇인가 | steer 또는 새 turn | turn admission |
| Step context | 모델이 이번 단계에 실제로 본 세계는 무엇인가 | 지시문·도구·작업 경로·문맥 세대 | context builder |
| Model attempt | 어느 요청을 어느 provider에 보냈는가 | retry 전후 두 attempt | request/retry owner |
| Logical tool call | 사용자가 의도한 한 행동은 무엇인가 | “배포 채널에 알림” | router/ledger |
| Tool attempt | 그 행동을 몇 번째로 실행했는가 | timeout 뒤 재전송 | executor |
| External effect | 바깥 세계에서 실제로 무엇이 달라졌는가 | 메시지 1건 | 수신자 또는 효과 원장 |
| Receipt | 효과를 확인할 근거가 있는가 | receiver의 effect ID | 수신자·durable store |

여기서 가장 눈여겨볼 구분이 바로 논리 호출(`logical tool call`)과 실행 시도(`tool attempt`)다. 같은 공지 메시지를 네트워크 오류 때문에 한 번 더 전송 시도했다고 해서 공지글이 두 개 올라가서는 안 된다. 반대로 내용이 바뀐 새 공지를 올려야 하는 상황인데 옛날 호출 번호표를 재활용해서 새 공지가 무시되어서도 안 된다. 이 두 번호표가 분리되어 있지 않으면 재시도 횟수, API 비용, 중복 발송 사고, 장애 복구 절차를 어느 하나도 정확히 계산할 수 없다.

아래 순서도는 한 요청이 흘러가는 **설계상의 사건 순서**를 보여 준다. 로그에 기록이 남지 않은 화살표까지 실제로 일어났다고 미리 믿으라는 그림이 아니라, 화살표마다 어떤 기록을 남기고 어떤 고장 질문을 던져야 하는지 자리를 잡아 주는 설계도다.

```mermaid
sequenceDiagram
  participant U as 사용자
  participant S as Session / Turn
  participant M as 모델 스트림
  participant R as Router / Policy
  participant T as Tool 실행기
  participant X as 외부 수신자
  participant L as 실행 원장

  U->>S: 요청 제출 (RunID, TurnID)
  S->>S: 문맥 세대 g0 고정
  S->>M: prompt + 도구 schema
  M-->>S: read 호출 제안
  S->>R: callID=read-1
  R->>T: 읽기 attempt 1
  T-->>S: 관측값
  S->>L: observation과 context generation 기록
  S->>M: 관측값을 포함한 다음 단계
  M-->>S: write 호출 제안
  S->>R: logical callID=notify-1
  R->>R: policy·approval·revision 검사
  R->>L: prepare / idempotency identity
  R->>T: write attempt 1
  T->>X: 전송
  Note over T,X: timeout·취소·프로세스 종료 가능
  X-->>T: receipt 또는 무응답
  T->>L: committed / unknown / failed
  L-->>S: 재개 판단의 근거
```

그림 아래쪽의 `unknown`(확인 불가)은 개발자가 처리를 덜 끝낸 부끄러운 구멍이 아니라 정식 상태값이다. 송금 버튼을 눌렀는데 은행 앱 연결이 끊긴 순간, “돈이 아직 안 빠져나갔다”와 “돈은 빠져나갔는데 완료 화면만 못 받았다”를 내 휴대전화만 보고 구별할 수 없다면 둘 중 하나를 동전 던지듯 찍으면 안 된다. 계좌 잔액 조회(상태 조회), 같은 주문 번호 중복 출금 차단(수신자 중복 제거), 담당자 확인, 사후 환불(보상 작업) 같은 절차가 꼭 필요한 까닭이 바로 여기에 있다.

## 1.3 상태는 누가 갖는가: 소유자가 없으면 복구도 없다

상태 정보는 여기저기 많이 복사해 둘수록 안전한 것이 아니다. 중요한 사실 하나마다 최종 결정권을 가진 주인(`owner`)을 딱 한 곳만 정해 두고, 나머지 계층이 들고 있는 값은 복사본·관찰 메모·임시 캐시라는 신분을 분명히 해 두어야 한다.

실제 오픈소스 코드에서 이 경계를 확인해 보자. Codex의 고정 공개 커밋에서 `run_turn` 함수는 이전 단계의 훅(`hook`) 잔여 결과를 비우고, 모델을 부르기 전에 문맥 압축이 필요한지 살피고, 꼭 연결되어야 할 MCP 서버를 확정한 다음, 이번 단계의 기준 환경인 첫 `StepContext`를 사진 찍듯 포착한다. 코드 안에서는 `capture_step_context_with_required_mcp_servers(...)` 호출이 바로 그 역할을 맡는다. 즉 언어 모델로 넘어가는 요청은 막연한 “현재 대화방”이 아니라, 그 시점에 정확히 박제된 단계 문맥에서 출발한다. [Codex `run_turn`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L155-L255)

하지만 이 코드를 보고 “모델이 보는 문맥은 언제나 최신 상태구나”라고 건너뛰면 곤란하다. 사진을 찍은 직후에도 디스크의 파일이나 권한 정책, 부모 작업의 상태는 얼마든지 바뀔 수 있다. 그렇기 때문에 바깥세상을 바꾸는 쓰기 도구는 **모델이 제안할 당시의 문맥 세대**만 믿고 통과시키지 말고, **실제로 도구를 실행하기 직전의 정책·권한·대상 파일 버전(`revision`)**을 한 번 더 대조해야 한다. 스냅샷은 모델이 무엇을 보고 판단했는지 복원하는 기준점이고, 지금 실행해도 안전한지 보증하는 최신성 검사는 별도의 문지기다.

각 사실의 주인을 실무에 맞게 배정하면 다음 표와 같다.

| 사실 | 권장 owner | 다른 계층이 가져도 되는 것 | 잘못된 지름길 |
|---|---|---|---|
| turn 시작·중단 | session/thread | UI의 진행 표시 | UI에서 완료로 보인다고 durable terminal이라 믿기 |
| 모델이 본 문맥 | step-context builder | debug snapshot | 이전 대화 전체가 자동으로 보존된다고 믿기 |
| 도구 허용 여부 | policy/approval gate | 모델에 보이는 schema | schema 노출을 실행 권한으로 읽기 |
| 호출 식별자 | router/ledger | trace attribute | trace ID를 idempotency key로 쓰기 |
| 외부 효과 완료 | receiver + receipt | executor의 성공 로그 | exit 0을 효과 commit으로 읽기 |
| 재개 판단 | durable ledger/reconciler | retry counter | timeout 뒤 blind replay |

또 다른 공개 구현인 Jikji의 원격 도구 호출 코드는 네트워크 요청 봉투에 고객사 식별자(`tenant_id`), 실행 번호(`run_id`), 호출 번호(`call_id`), 그리고 선택적인 중복 방지 열쇠(`idempotency_key`)를 함께 담아 보낸다. 덕분에 요청을 받는 원격 서버는 “아, 아까 그 논리 호출의 재시도구나” 하고 알아볼 재료를 건네받는다. 다만 봉투에 열쇠를 적어 보냈다고 해서 상대방 서버가 실제로 중복 실행을 걸러 내는지, 상대방 데이터베이스 기록과 실제 외부 작업을 하나의 원자적 묶음(`transaction`)으로 처리하는지까지 저절로 증명되지는 않는다. [Jikji `remoteExecuteRequest`](https://github.com/jikji-labs/jikji/blob/d0cb4997e1882f9f5fc28b0b601ddf97317baf43/jikji/pkg/toolnode/remote_runner.go#L91-L100)

현장에서는 이 차이가 사고의 유무를 가른다. “중복 방지 열쇠를 실어 보냈다”는 요청자의 준비 상태일 뿐이고, “같은 열쇠로 두 번 도착해도 딱 한 번만 처리했다”는 수신자 쪽 테스트와 영수증이 뒷받침되어야 비로소 성립하는 성질이다.

## 1.4 실제 코드 경로: 제안이 실행이 되기까지

모델 스트림에서 도구 호출 JSON 조각이 흘러나왔다고 해서 곧장 도구가 돌아가는 것은 아니다. Codex에서는 스트림에서 완성된 응답 항목이 진행 중인 도구 작업(`in-flight tool future`) 후보로 넘어가고, 이어 라우터(`router`)가 세션, 대화 차례, 단계 문맥, 취소 토큰, 호출 번호(`call_id`), 도구 이름, 입력 인자를 한 꾸러미로 묶은 `ToolInvocation` 객체를 조립한다. 코드에서 보이는 `ToolInvocation { … call_id, tool_name, payload }` 구조체가 바로 모델의 ‘말’이 시스템의 ‘실행 요청서’로 바뀌는 경계선이다. [Codex tool router](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/router.rs#L302-L387)

바통을 이어받은 도구 등록소(`registry`)는 등록되지 않은 도구 이름이나 형식이 어긋난 입력값을 거절하고, 실행 전 검문 훅(`pre-tool hook`)을 돌리며, 필요한 경우 입력값을 안전하게 손질한 새 실행 요청서로 갈아 끼운다. 즉 “모델이 문법에 맞는 JSON을 출력했다”는 사실과 “우리 시스템이 지금 이 행동을 허락한다”는 판정은 완전히 별개의 관문이라는 뜻이다. [Codex registry preflight](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/registry.rs#L493-L650)

도구가 실행된 직후에도 놓치기 쉬운 중요한 분리가 한 번 더 등장한다. Codex 소스 코드의 주석은 이 사실을 한 문장으로 못 박아 둔다. `A PostToolUse block rejects the result, not the already-completed tool execution.` 실행 후 검문(`post-tool hook`)에서 차단 판정이 내려지더라도, 그것은 도구가 돌려준 결과 문자열을 모델에게 보여 주지 않겠다는 뜻이지 이미 끝나 버린 도구의 외부 변화를 시간 여행하듯 없었던 일로 되돌린다는 뜻이 아니다. [Codex registry postflight](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/registry.rs#L651-L773)

사람 승인과 격리 실행장(`sandbox`)도 똑같은 눈으로 읽어야 한다. 오케스트레이터(`orchestrator`)는 승인 필요 여부와 샌드박스 실행 시도를 정해진 순서대로 엮어 낸다. 하지만 승인은 “이 행동을 시작해도 좋다”고 문을 열어 주는 절차이고, 샌드박스는 내 컴퓨터 안에서 파일 접근이나 네트워크 범위를 가두는 울타리일 뿐이다. 둘 중 어느 것도 원격 서버로 날아간 API 요청을 취소해 주는 환불 영수증이 아니다. [Codex tool orchestrator](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/orchestrator.rs#L56-L260)

이 네 단계의 검문소를 머릿속에 넣어 두면 장애가 났을 때 던지는 디버깅 질문도 훨씬 날카로워진다.

- 모델이 왜 하필 이 도구를 부르자고 했는가? — 프롬프트와 도구 명세, 검색 결과와 직전 관측값을 열어 본다.
- 위험한 도구가 왜 차단되지 않고 실행됐는가? — 라우터와 정책·승인 문지기의 판정 기록을 열어 본다.
- 도구는 돌았는데 왜 화면이나 다음 단계에 결과가 안 보였는가? — 실행 후 검문(`postflight`)과 관측값 합류 기록을 열어 본다.
- 그래서 바깥세상은 실제로 바뀌었는가? — 실행기 로그가 아니라 상대방이 발급한 영수증과 효과 장부를 열어 본다.

## 1.5 문맥 축약과 child 작업: 기억은 복사가 아니라 세대다

작업이 길어지면 지금까지 주고받은 모든 대화를 끝없이 모델에 밀어 넣을 수 없다. 모델이 한 번에 읽을 수 있는 창 크기(`context window`)에 한계가 있기 때문에 중간 요약, 문맥 압축(`compaction`), 하위 작업 분기를 쓰게 된다. 그런데 “앞 내용을 요약해 넣었으니 모델이 다 기억하고 있겠지”라는 생각은 매우 위험하다. 아직 결재가 안 난 승인 요청, 절대 건드리면 안 되는 금지 조건, 진행 중인 도구 호출 번호, 권한 버전 같은 정밀한 제어 정보는 자연어 요약문으로 줄이는 순간 슬쩍 빠지거나 뜻이 뭉개지기 쉽다.

Codex는 모델을 호출하기 전에 현재 문맥 창 사용량과 예비 조건을 살피고 필요하면 압축을 먼저 수행하며, 토큰 예산과 모델 제공자의 기능에 맞춰 전송 경로를 고른다. [pre-sampling compaction](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1032-L1331) 그렇기 때문에 안전한 실행기는 압축 전 세대(`g0`)의 문맥을 보고 나온 행동 제안을 압축 후 세대(`g1`)의 권한 상태 위에 덮어놓고 반영하지 않는다. 제안서에는 ‘어느 세대 문맥에서 태어났는지’를 적고, 최종 실행 문지기에는 ‘지금 현재 세대가 몇 번인지’를 적어 두어, 두 세대가 어긋나면 다시 검증하거나 폐기해야 한다.

하위 에이전트(`child agent`)에게 일을 나눠 줄 때도 원리는 같다. 부모 에이전트의 현재 상태를 사진 찍어 하위 에이전트를 출발시키는 일은, 도서관 책을 복사해 건네주는 것과 같아서 그 뒤로 부모가 원본 책에 새로 메모한 내용(`live state`)까지 실시간으로 공유된다는 뜻이 아니다. Codex의 분기(`fork`) 구현 역시 저장된 실행 이력을 읽어 새로운 하위 신분(`child identity`)을 따로 만든다. [Codex thread fork](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/thread_manager.rs#L1247-L1435) 하위 에이전트가 한참 뒤에 결과물을 들고 돌아왔을 때 부모가 먼저 따져야 할 질문은 “문장이 매끄럽고 그럴듯한가?”가 아니라 “몇 시 몇 분의 어느 세대 복사본을 보고 작성한 답안인가?”이다. 철 지난 옛 복사본(`stale`)에 바탕을 둔 결과를 현재 상태에 그대로 합치는 사고는 언어 모델의 지능 문제가 아니라 동시성 제어 문제다.

## 1.6 관측: trace는 지도이지 영수증이 아니다

관측 기록이 없으면 장애 복구는 눈을 감고 추리 소설을 쓰는 일이 된다. 하지만 반대로 분산 추적 기록(`trace`)이 예쁘게 찍혀 있다고 해서 모든 사실이 증명된 것도 아니다. 추적 번호(`Trace ID`)는 여러 컴포넌트를 스쳐 지나간 이벤트들을 한 줄로 엮어 주는 실오라기일 뿐이지, 누가 권한을 허락했는지나 상대 서버에 작업이 딱 한 번 반영되었는지를 보증하는 영수증이 아니다. [W3C Trace Context](https://www.w3.org/TR/2021/REC-trace-context-1-20211123/)

현장에서는 최소한 아래 표의 시각과 식별자들을 서로 섞지 않고 나누어 기록해야 한다.

| 기록 | 이유 | 혼동하면 생기는 일 |
|---|---|---|
| RunID / TurnID / parent-child ID | 실행 계보 복원 | child 결과의 원래 문맥을 잃음 |
| context generation / policy revision | stale 판정 | 오래된 승인으로 새 대상 실행 |
| logical call ID / attempt number | 재시도 상관 | 중복과 별개 요청을 구분 못 함 |
| approval decision·principal·scope | 누가 무엇을 허용했는가 | UI 승인만 남고 권한 근거가 사라짐 |
| dispatch·cancel·return·receipt 시각 | 실패 창 분석 | timeout을 미실행으로 오독 |
| effect disposition | prepared / committed / unknown / compensated | 실패를 자동 성공 또는 자동 rollback으로 바꿈 |

Codex의 관측 모듈은 모델 응답 이벤트에서 건진 토큰 사용량과 호출된 함수 이름을 응답 구간(`span`)에 기록하고, 샌드박스 실행 결과를 호출 번호와 함께 남긴다. 비용을 추적하고 어디서 실행이 막혔는지 살피기에 아주 유용한 정보다.

하지만 그 기록이 곧 바깥세상의 작업이 중복 없이 한 번만 확정되었다는 영수증은 아니다. [Codex response telemetry](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/otel/src/events/session_telemetry.rs#L517-L555) · [sandbox outcome](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/otel/src/events/session_telemetry.rs#L1104-L1133)

통계 지표(`metrics`)를 수집할 때는 특히 절제가 필요하다. Prometheus 지표의 꼬리표(`label`) 자리에 매번 값이 달라지는 `run_id`, 사용자 프롬프트 원문, 도구 인자, 이메일 주소 같은 무한·민감 데이터를 넣으면 시계열 데이터베이스가 폭발해 비용과 개인정보 보안이 동시에 무너진다. 지표 꼬리표에는 도구 종류나 결과 분류처럼 가짓수가 정해진(`bounded`) 값만 넣고, 개별 실행의 세밀한 추적은 이벤트 저장소와 로그에 맡겨야 한다. [Prometheus label practices](https://prometheus.io/docs/practices/naming/#labels)

## 1.7 고장 주입: 성공 경로보다 먼저 준비할 여섯 장면

고장 주입(`fault injection`)은 멀쩡한 서버를 심술궂게 괴롭히는 행사가 아니다. 우리가 습관처럼 말하는 “정상 작동 확인”이라는 문장이 정확히 어디까지 참이고 어디부터 거짓인지 경계선을 긋는 과학 실험이다. 아래 표에서 판정 기준(`oracle`)은 화면에 뜬 안내 문구가 아니라 저장소와 수신자 쪽에서 실제로 확인되는 상태다.

| 주입 지점 | 기대할 수 있는 oracle | 절대 결론 내리면 안 되는 것 |
|---|---|---|
| `response.completed` 전 스트림 종료 | retry budget 아래 새 model attempt 또는 명시적 stream error | 앞선 partial 응답이 외부 효과를 만들지 않았음 |
| handler 시작 전 취소 | dispatch admission이 거부되고 시작 이벤트가 없음 | 원격 실행기도 반드시 멈춤 |
| handler 완료 뒤 취소 | completed lifecycle과 cancellation을 구분 | 완료한 효과가 rollback됨 |
| sandbox deny | 선택 파일/명령이 정책대로 차단됨 | 모든 외부 도구가 같은 정책을 따름 |
| approval 대기 중 취소 | handler 전 output/effect 부재 | 이미 다른 branch가 실행되지 않음 |
| process kill·timeout | receipt가 없으면 `unknown`으로 보류 | “실패”이므로 안전하게 재실행 가능 |

Codex의 공개 테스트 코드는 취소 신호가 실행 허가(`dispatch admission`) 전에 도착했을 때와 도구 처리기(`handler`)가 이미 끝난 뒤에 도착했을 때를 엄격히 나누어 검증한다. 바로 이 구분이 살아 있기 때문에 ‘취소 여부’를 참/거짓 한 칸짜리 스위치로 뭉뚱그리지 않을 수 있다. [parallel cancellation tests](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/parallel.rs#L419-L675)

또한 고정된 통합 테스트 픽스처는 내 컴퓨터 안의 가짜 응답 스트림(`local mock Responses stream`)과 로컬 명령어를 이용해 함수 호출 제안부터 출력 합류, 후속 모델 요청, 최종 종료 상태까지의 한 주기를 깔끔하게 검증한다. 코드가 깨지지 않았는지 회귀 검사를 하기에 아주 좋은 범위다. 다만 이 테스트가 실행하는 명령은 원격 서버에 데이터를 쓰는 작업이 아니므로, 이 테스트가 통과했다고 해서 원격 영수증·중복 방지·외부 작업 되돌리기까지 증명되었다고 넓혀 읽어서는 안 된다. [unified exec lifecycle test](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/tests/suite/unified_exec.rs#L1033-L1120)

## 1.8 복구: 재시도는 결론이 아니라 질문이다

장애 직후 상태를 수습할 때는 외부 효과의 상태를 다음 네 칸으로 나누어 적으면 판단이 명확해진다.

| 상태 | 뜻 | 다음 행동 |
|---|---|---|
| `prepared` | 의도와 key는 durable하지만 수신 여부를 모름 | status query 또는 idempotent retry 준비 |
| `committed` | receiver receipt와 효과 identity가 연결됨 | 결과를 관측값으로 합류 |
| `unknown` | timeout·crash·partition으로 결과를 판정 못 함 | blind replay 금지, reconcile·escalate |
| `compensated` | 되돌리는 새 효과가 성공함 | 원래 효과와 별 권한·별 receipt 보존 |

여기서 보상 작업(`compensation`)은 취소(`cancellation`)도 아니고 시간을 되감는 롤백(`rollback`)도 아니다. 예를 들어 이미 사내 공지 채널에 잘못 올라간 메시지를 삭제하거나 정정 공지를 올리는 일은, 아까 누른 전송을 없었던 일로 지우는 마법이 아니라 새로운 권한과 새로운 영수증이 필요한 **또 하나의 외부 쓰기 행동**이다. 이를 ‘전송 취소됨’으로 덮어써 버리면 감사 기록(`audit trail`)까지 함께 증발해 버린다.

임대권(`lease`), 박동 신호(`heartbeat`), 회로 차단기(`circuit breaker`)도 저마다 푸는 문제가 다르다. 임대권은 한 작업자가 “향후 30초 동안은 내가 이 일을 맡겠다”고 번호표를 쥐는 장치이며, 상대방 수신자가 그 번호표 순서(`fencing token`)를 검사해 줄 때만 뒤늦게 깨어난 옛 작업자의 덮어쓰기를 막을 수 있다. 박동 신호는 작업 서버가 방금 전까지 살아 있었다는 길 안내 신호이고, 회로 차단기는 자꾸 실패하는 외부 서버로 요청이 폭주하지 않게 잠시 문을 닫아 두는 안전기다.

셋 중 어느 장치도 이미 네트워크 선을 타고 떠나 버린 요청의 결과를 저절로 취소하거나 확인해 주지 않는다. Jikji의 회로 차단기 회귀 테스트 역시 연속 실패 임계치와 대기 시간(`cooldown`) 뒤 다시 요청을 보낼 수 있는지를 검증할 뿐, 이미 진행 중이던 작업이 깔끔히 되돌려진다고 보장하지는 않는다. [Jikji breaker regression](https://github.com/jikji-labs/jikji/blob/d0cb4997e1882f9f5fc28b0b601ddf97317baf43/jikji/pkg/toolnode/catalog_breaker_test.go#L20-L70)

## 1.9 프레임워크를 비교할 때는 이름이 아니라 증거 범위를 비교한다

서로 다른 세 시스템이 모두 `agent`, `tool`, `session`이라는 친숙한 영단어를 쓴다고 해서 장애 복구나 취소의 깊이까지 같을 리는 없다. 도구를 비교할 때 가장 먼저 펼쳐야 할 기준은 홍보용 기능 목록표가 아니라 우리가 눈으로 확인할 수 있는 공개 근거의 종류다.

| 대상 | 공개 근거에서 직접 확인되는 경계 | 이 장에서 보류하는 것 |
|---|---|---|
| Codex | turn admission, captured step context, stream reduction, router/registry, approval·sandbox 시도, event path | remote effect exactly-once, 모든 provider의 취소·rollback |
| Jikji | loop, provider/tool dispatch, tenant·scope 경계, journal/recovery 구성, remote request identity | journal과 원격 효과의 원자적 일치, 모든 receiver dedup |
| pi-agent | active run, loop, tool validation, abort signal, 순차·병렬 실행, context compaction | 이 범위 밖의 durable persistence·recovery는 host 소유 |
| Claude Code 공개 저장소 | settings, hooks, plugins, skills, MCP, subagent 관련 공개 계약 | 공개되지 않은 내부 scheduler·memory·checkpoint 구현 |

예를 들어 pi-agent의 공개 코드와 테스트에는 여러 도구를 병렬로 실행하더라도 결과 메시지를 합칠 때는 완료된 순서가 아니라 원래 모델이 호출한 순서대로 정렬해 대화 기록을 만드는 경계가 뚜렷이 구현되어 있다. “실제 작업이 끝난 시간 순서”와 “모델이 읽는 대화록 순서”를 분리한 좋은 본보기다. 하지만 함수 안으로 중단 신호(`AbortSignal`)를 넘겨준다는 코드가 곧 원격 서버에 쓰인 데이터를 되돌려 준다는 증거는 아니다. [pi-agent parallel reducer](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L487-L552) · [tool execute abort boundary](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L668-L724)

한편 Claude Code는 공개 저장소의 훅·플러그인·MCP 문서를 통해 사용자가 확장할 수 있는 깔끔한 계약 표면을 보여 준다. 그러나 비공개로 운영되는 내부 스케줄러나 저장소 구조를 공개 설정 문서만 보고 거꾸로 넘겨짚어 단정해서는 안 된다. 문서로 약속된 계약과 소스 코드로 검증된 실행 경계의 증거 등급을 섞지 않는 절제가 프레임워크 독해의 첫걸음이다. [Claude Code public repository revision `f275fa…`](https://github.com/anthropics/claude-code/tree/f275fa282e76c5e5456912268f2c367a7f4f4797)

## 1.10 현장 체크리스트: 장애 화면 앞에서 묻는 순서

사고가 터졌을 때는 아래 열 가지 질문을 1번부터 차례대로 짚어 내려간다. “언어 모델이 왜 그런 엉뚱한 판단을 했을까?”를 맨 처음 묻지 않는 까닭은 분명하다. 불이 났을 때 가장 먼저 파악해야 할 대상은 모델의 속마음이 아니라 바깥세상에 어떤 변화가 어디까지 번졌는지이기 때문이다.

1. 이번 요청의 `RunID`·`TurnID`와 부모-자식 실행 계보는 무엇인가?
2. 모델이 그 순간 실제로 읽은 문맥 세대, 도구 명세, 정책 버전은 무엇인가?
3. 문제가 된 행동은 하나의 논리 호출(`logical call`)인가, 별개의 호출들인가? 각각의 실행 시도(`attempt`)는 몇 번째인가?
4. 모델 제안·사람 승인·실행 출발(`dispatch`)·처리기 반환·수신자 영수증 도착 시각이 각각 기록되어 있는가?
5. 효과 식별자와 중복 방지 열쇠(`idempotency key`)가 상대방 수신자까지 실제로 전달되었는가?
6. 시간 초과 직후의 상태를 성급히 `failed`로 적지 않고 `unknown`으로 남겨야 할 상황은 아닌가?
7. 하위 에이전트의 결과물은 부모의 어느 시점 스냅샷에서 출발했으며, 합치기 직전에 현재 버전과 다시 대조했는가?
8. 관측 기록(`trace`·`metric`)에 비밀키, 프롬프트 원문, 가짓수가 무한한 식별자가 새어 들어가지 않았는가?
9. 다시 실행하기 전에 수신자 상태 조회, 중복 제거 확인, 보상 작업, 사람 재승인 가운데 무엇이 먼저 필요한가?
10. 지금 내린 결론을 뒷받침하는 근거는 소스 코드인가, 로컬 테스트인가, 아니면 실제 운영 수신자의 영수증인가?

마지막 10번 질문이 빠지면 운영팀은 금세 과신에 빠진다. 단위 테스트가 초록불로 통과했다는 사실, 추적 스팬이 에러 없이 닫혔다는 사실, 화면에 완료 배지가 떴다는 사실은 저마다 쓸모 있는 단서다. 하지만 그 셋을 다 합쳐도 “바깥세상이 우리가 의도한 대로 정확히 한 번만 바뀌었다”는 사실을 자동으로 증명해 주지는 못한다.

### 1.10.1 10분 사건 판독 연습

과거에 겪었던 크고 작은 장애 기록 하나를 골라, 사용자 화면 캡처 대신 이벤트 장부(`event ledger`)부터 펼쳐 놓고 빈칸을 채워 보자. `RunID`, 논리 호출 번호, 시도 횟수, 실행 출발 시각, 마지막 네트워크 전송 결과, 그리고 상대방 영수증 위치를 한 줄씩 적어 넣는다. 그중 단 한 칸이라도 비어 있다면 성급하게 `failed`(실패 확정)로 결론 내리지 말고 `unknown`(확인 불가)으로 적어 둔다. 이어서 같은 호출을 다시 시도하기 전에 상대방 조회·중복 방지 열쇠 확인·담당자 승인 가운데 무엇을 먼저 밟아야 하는지 옆에 메모한다.

이 10분 연습의 합격 기준은 사고 원인을 유창한 글로 요약하는 데 있지 않다. 서로 다른 동료 두 사람이 똑같은 장부 기록만 읽고도 **즉시 재시도 가능**, **수신자 조회 먼저 필요**, **별도 보상 작업 필요** 가운데 똑같은 다음 행동을 고르면 합격이다. 만약 화면의 완료 문구나 추적 로그 종료 여부만 보고 두 사람의 판단이 갈린다면, 우리 시스템의 장부에 꼭 있어야 할 핵심 기록이 아직 빠져 있다는 뜻이다.

## 이 장의 원전 바로가기

원전을 읽는 순서는 의도적으로 코드 바깥의 표준에서 시작해 실행기 내부 코드로 들어갔다가, 다시 분산 운영 경계로 빠져나오도록 잡았다.

1. [W3C Trace Context Recommendation](https://www.w3.org/TR/2021/REC-trace-context-1-20211123/) — 관측용 연결 번호(`correlation ID`)가 왜 실행 권한이나 완료 영수증을 대신할 수 없는지 먼저 기준을 세운다.
2. [Prometheus labels practices](https://prometheus.io/docs/practices/naming/#labels) · [OpenTelemetry GenAI agent spans](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/) — 무엇을 관측 신호로 남기고 무엇을 지표 꼬리표에 절대 넣지 말아야 하는지 확인한다.
3. [Codex `run_turn`](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L155-L255) · [pre-sampling compaction](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/session/turn.rs#L1032-L1331) — 모델이 마주하는 단계 문맥이 어디서 포착되고 압축되는지 코드로 따라간다.
4. [Codex router](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/router.rs#L302-L387) · [registry preflight](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/registry.rs#L493-L650) · [postflight](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/registry.rs#L651-L773) — 모델의 제안, 실행 허가, 도구 실행, 결과 노출 가림막이 각각 다른 함수 경계임을 확인한다.
5. [Codex cancellation tests](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/src/tools/parallel.rs#L419-L675) · [unified execution test](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/core/tests/suite/unified_exec.rs#L1033-L1120) — 자동화 테스트가 실제로 증명하는 고장 경계와 증명하지 못하는 바깥 범위를 대조한다.
6. [Jikji remote tool request](https://github.com/jikji-labs/jikji/blob/d0cb4997e1882f9f5fc28b0b601ddf97317baf43/jikji/pkg/toolnode/remote_runner.go#L91-L100) · [Jikji breaker test](https://github.com/jikji-labs/jikji/blob/d0cb4997e1882f9f5fc28b0b601ddf97317baf43/jikji/pkg/toolnode/catalog_breaker_test.go#L20-L70) — 원격 도구 요청의 식별자 전달과 회로 차단기의 복구 한계를 살핀다.
7. [pi-agent parallel reducer](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L487-L552) · [Claude Code public repository fixed revision](https://github.com/anthropics/claude-code/tree/f275fa282e76c5e5456912268f2c367a7f4f4797) — 공개 구현 코드와 공개 설정 문서를 서로 다른 증거 등급으로 다루는 비교 감각을 익힌다.
