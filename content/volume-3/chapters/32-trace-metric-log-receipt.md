# 32장. trace, metric, log, receipt: 보이는 것과 일어난 것은 다르다

> **이 장의 킥** — 대시보드의 추적(`trace`), 지표(`metric`), 로그(`log`)는 건물을 비추는 CCTV 영상일 뿐 금고 속 현금 보관증(`receipt`)이 아니다. CCTV가 잠깐 꺼졌다고 금고 돈이 사라진 게 아니고 화면이 초록불이라고 외부 커밋이 끝난 것도 아니므로, 관측 그림자와 실물 영수증의 자격을 코드에서 철저히 갈라놓아야 한다.
>
> - **왜 읽는가:** 표본 추출(`sampling`)과 대기열 유실 때문에 왜곡된 오류율을 서비스 전체 품질로 착각하거나, 추적 기록이 안 보인다는 이유만으로 이미 실행된 작업을 안 돌았다고 오판해 재실행하는 장애를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — OpenTelemetry 추적·프로메테우스 지표·모델 내부 활성값 감시(`livectl`) 기록을 실제 실행 원장 및 영수증과 어떻게 엮고 민감 정보를 가릴지 설계할 때 정독한다 · **건너뛰어도 될 때** — 관측 파이프라인과 영수증 대조 경계가 이미 분리되어 있고 에이전트의 품질·안전성을 정량 평가하는 벤치마크 설계가 궁금하다면 [33장](./33-evaluation.md)으로 바로 가도 좋다.

## “로그가 없다”를 효과 부재로 읽지 않는 실험

건물 복도를 비추는 CCTV 녹화기와 금고 안에 실제로 들어 있는 현금 보관증을 떠올려 보자. CCTV 녹화기가 과열로 1분 동안 꺼졌다고 해서 그사이에 금고에 입금된 현금이 증발하는 것은 아니다. 반대로 복도 CCTV에 직원이 금고 쪽으로 걸어가는 장면이 찍혔다고 해서 입금이 무사히 끝났다는 증거가 되지도 않는다. 에이전트 시스템의 관측 기록(`telemetry`)과 실제 완료 영수증(`receipt`)의 관계가 정확히 이와 같다.

실제 검증 실행 하나를 살펴보자. 수신자 서버는 외부 효과와 완료 영수증을 디스크에 단단히 확정(`commit`)했고 호출자 역시 그 영수증을 잘 넘겨받았다. 하지만 관측 수집기(`exporter`)가 모니터링 서버로 보내려던 이벤트 두 건 가운데 대기열 제한 때문에 실제로 저장된 것은 딱 한 건뿐이었다. 그나마 저장된 한 건도 보안 허용 목록(`allowlist`) 규칙에 따라 추적 번호(`trace_id`)와 사건 이름만 남기고 본문과 토큰 표식은 모두 지운 상태였다. 이 상황에서 운영자는 아래 세 문장을 **동시에 참인 사실**로 정확히 읽어 내야 한다.

1. 수신자 영수증이 엄연히 존재하므로, 이 로컬 수신자에서 실제 업무 효과는 틀림없이 반영되었다.
2. 이벤트 두 건 중 한 건이 유실되었으므로, 대시보드에 보이는 관측 기록(`telemetry`)은 불완전하다.
3. 민감 정보 표식이 남지 않았으므로 가림(`redaction`) 보안 검사는 통과했지만, 그것이 기록이 빠짐없이 다 남았다는 완전성(`completeness`)까지 증명해 주지는 않는다.

```text
run_id → trace_id → attempt_id → idempotency_key_digest
                                      ↓
                         receiver receipt / restart lookup
```

따라서 분산 추적 화면(`trace backend`)을 검색했는데 아무 기록이 안 나온다면, “아, 실행 자체가 없었구나”라고 덮을 것이 아니라 관측 누락(`telemetry_disposition=missing`)으로 적은 뒤 수신자 영수증 대조(`reconciliation`)에 나서야 한다. [OpenTelemetry trace API의 고정 revision](https://github.com/open-telemetry/opentelemetry-specification/blob/29ae8c7710d2ea52e21a5ff81fb1cd657bcd3306/specification/trace/api.md#L830-L832) 표준 문서 역시 표본 추출(`sampling`) 결정과 실제 업무 커밋은 전혀 별개의 사건임을 전제로 설계되어 있다.

장애가 터져 마음이 급해지면 운영자는 눈앞의 화려한 대시보드 그래프만 보고 “아무 문제 없었는데요”라고 말하기 쉽다. 추적 그래프가 안 보이면 요청이 안 들어왔다고 믿고, 로그 전송기가 성공하면 도구 실행도 성공했다고 믿으며, 평균 응답 시간 그래프가 잔잔하면 소수의 느린 사용자(`tail user`)도 평화로웠다고 넘겨짚는다. 세 가지 모두 치명적인 착각일 수 있다. 추적(`trace`), 지표(`metric`), 로그(`log`)는 하나의 실행이 벽면에 드리운 서로 다른 그림자일 뿐이며, 수신자 영수증과 영구 실행 원장(`durable execution ledger`)은 그림자가 아니라 실물 쪽의 사실이다. 이 장은 모니터링 도구의 가치를 깎아내리려는 글이 아니다. **관측 도구가 답할 수 있는 질문과 절대 답할 수 없는 질문을 코드와 상태로 명확히 가르는 것**이 목표다.

```mermaid
flowchart LR
  E[durable execution ledger] --> H[head-sampled traces]
  E --> T[tail-promoted traces]
  E --> L[structured log queue]
  E --> M[metrics + selected exemplars]
  H --> Q[bounded exporter queue]
  T --> Q
  Q --> C[collector / backend]
  C --> D[dashboard]
  E --> R[receiver receipt / reconciliation]
  D -. observation only .-> R
```

## 32.1 네 기록은 네 가지 질문에 답한다

|기록|가장 잘 답하는 질문|부족한 질문|권위의 원천|
|---|---|---|---|
|trace|한 request에서 어떤 span과 causal context가 보였는가|모든 실행이 보였는가, effect가 commit됐는가|sampling/export 성공 범위|
|log|무슨 구조화된 진단 사건이 남았는가|손실 없이 모든 사건을 보았는가|logger/queue 보존 범위|
|metric|어떤 집계 분포·카운터가 관측되었는가|어느 개별 run이 원인인가|instrumentation와 label 정의|
|exemplar|특정 metric observation이 가리키는 선택적 trace는 무엇인가|complete trace-log join|sampled association|
|receipt|receiver가 특정 idempotency key를 적용했는가|사용자 의도가 옳았는가|receiver durable state|
|execution ledger|시스템이 알고 있는 run/attempt state는 무엇인가|외부 시스템이 실제로 apply했는가|ledger durability/model|

이 여섯 줄 가운데 특히 밑줄을 그어 구별해야 할 행은 다섯 번째 **영수증(`receipt`)**이다. 추적 구간(`trace span`)에 찍힌 `status=OK`는 우리 쪽 통신 라이브러리가 함수 호출을 에러 없이 마쳤다는 뜻일 수는 있어도, 원격 수신자 서버가 업무 변화를 디스크에 영구 확정했다는 증명서는 아니다. 거꾸로 수신자 쪽에 영수증이 버젓이 발급되었어도 관측 수집망이 혼잡해 그 소식을 대시보드까지 실어 나르지 못할 수도 있다. 이 비대칭 때문에 복구 대조기(`reconciler`)는 절대 대시보드 그래프를 읽지 않고 수신자와 실행 원장의 신분증을 직접 조회한다.

## 32.2 sampling은 분모를 바꾼다

모든 요청의 세세한 추적 기록을 100% 다 저장하면 관측 비용이 실제 서비스 서버 비용을 추월하곤 한다. 그래서 일부만 뽑아 기록하는 **표본 추출(`sampling`)**을 쓴다. [OpenTelemetry trace specification](https://github.com/open-telemetry/opentelemetry-specification/blob/29ae8c7710d2ea52e21a5ff81fb1cd657bcd3306/specification/trace/api.md#L830-L832)을 보면 요청이 막 시작되는 입구에서 뽑을지 말지를 정하는 **입구 추출(`head sampling`)**은 오직 시작 시점에 아는 정보만으로 주사위를 굴린다고 명시되어 있다. 그러니 시작할 때는 멀쩡해 보이다가 마지막 단계에서 오류가 터지는 작업은 입구 추출에서 통째로 빠질 수 있다. 반대로 끝날 때까지 지켜보다가 오류가 난 요청을 골라내 기록으로 남기는 **출구 승격 정책(`tail policy`)**을 쓰면, 표본 바구니 안에 오류 사례만 잔뜩 모여 전체 불량률이 엄청나게 높은 것처럼 보이는 착시가 생긴다.

작은 숫자 예시로 직접 확인해 보자. 영구 실행 원장에 총 4건의 실행이 있고 그중 2건에서 오류가 났다고 하자(진짜 오류율은 `2/4`, 즉 50%). 입구 추출이 4건 중 2건만 무작위로 뽑았는데 하필 정상 실행 2건만 뽑혔다면 추적 화면에는 오류가 `0/2`(0%)로 보인다. 반대로 출구 승격 정책이 오류 2건을 꼭 챙겨 총 3건을 남겼다면 추적 화면에는 오류가 `2/3`(66.7%)으로 보인다. `0/2`도, `2/3`도 진짜 전체 오류율인 `2/4`를 대신하지 못한다!

|투영|보이는 분자/분모|왜 전체 reliability rate가 아닌가|
|---|---:|---|
|durable ledger|2 errors / 4 runs|fixture가 가진 실행 분모|
|head sample|0 / 2|생성 시점 정보가 error를 모름|
|tail promoted sample|2 / 3|error를 의도적으로 보존|
|exported trace|queue/drop/retry 뒤의 수|delivery policy가 분모를 더 변경|

따라서 대시보드 그래프 제목에 덜컥 “서비스 전체 오류율”이라고 적으면 거짓말이 된다. 정확한 이름은 “입구 추출된 추적 표본 내 오류 비율” 또는 “출구 승격된 추적 표본의 오류 구성비”다. 진짜 서비스 전체 오류율을 말하려면 흔들리지 않는 전체 실행 분모(`durable request denominator`)와 추출 확률·전송 유실 가중치를 따로 정의해 계산해야 한다. 입구 비율과 출구 비율을 대충 더해서 반으로 나누는 평균 계산도 해법이 될 수 없다. 추출 확률과 승격 조건, 버려진 요청 개수가 서로 완전히 다르기 때문이다.

## 32.3 exporter 성공은 tool receipt가 아니다

[OpenTelemetry library guideline](https://github.com/open-telemetry/opentelemetry-specification/blob/29ae8c7710d2ea52e21a5ff81fb1cd657bcd3306/specification/library-guidelines.md#L76-L88)은 전송기(`exporter`)와 내부 대기열, 재시도 설정이 어디까지나 ‘관측 데이터 배달’을 위한 장치임을 분명히 설명한다. 관측 전송기가 첫 전송에 실패했다가 두 번째 재시도 끝에 모니터링 서버로 추적 기록을 무사히 배달했다고 해서, 그 기록 안에 적힌 도구 호출까지 외부 수신자 서버에서 성공적으로 반영되었다는 뜻은 절대 아니다. 둘은 완전히 다른 우편배달 경로다.

```mermaid
sequenceDiagram
  participant W as agent worker
  participant X as effect receiver
  participant O as telemetry exporter
  participant B as observability backend
  W->>X: apply(key K)
  X-->>W: response lost
  W->>O: span(status=timeout)
  O->>B: retry succeeds
  Note over B: trace is visible
  Note over X: only receipt lookup can decide apply
```

이 장의 실험 코드에서는 크기가 제한된 전송 대기열이 꽉 차면서 `tr-02` 추적 기록을 넘침(`overflow`)으로 버리고, `tr-04` 추적 기록은 일시적 전송 오류 뒤 재시도 끝에 모니터링 서버에 도착한다. 모니터링 화면에서 `tr-04`가 또렷이 검색된다는 사실과 정작 외부 효과 영수증이 아직 `null`(미확인)인 상태는 아무 모순 없이 나란히 공존한다. 이때 운영 코드가 해야 할 올바른 다음 행동은 추적 기록이 보인다고 `Committed` 딱지를 붙이는 것이 아니라, `logicalCallId`와 중복 방지 열쇠를 들고 수신자 서버에 대조 질의(`reconcile query`)를 보내는 일이다.

[OpenTelemetry SDK environment specification](https://github.com/open-telemetry/opentelemetry-specification/blob/29ae8c7710d2ea52e21a5ff81fb1cd657bcd3306/specification/configuration/sdk-environment-variables.md#L154-L170)에 정의된 배치 처리기(`BSP/BLRP`)의 대기열 크기, 묶음 크기, 시간 초과 환경 변수들은 대기열의 겉모양을 정하는 설정값일 뿐이다. 파이썬·러스트·고(`Go`) 등 각 언어 SDK와 수집기(`collector`), 백엔드 저장소가 대기열이 넘칠 때 똑같은 순서로 데이터를 버린다는 보장은 없다. 그래서 실제 운영 환경에서는 전송 대기열 깊이, 버려진 스팬·로그 개수, 재시도 횟수, 백엔드 거절 횟수, 표본 추출 판정을 별도의 자체 건강 지표로 계측해야 한다.

## 32.4 trace–log–metric join은 부분 함수다

로그 한 줄이나 지표의 대표 표본(`exemplar`) 꼬리표에 `trace_id`를 심어 두면 장애 원인을 파고드는 속도가 몰라보게 빨라진다. [Prometheus exemplar JSON regression](https://github.com/prometheus/prometheus/blob/d7598b7141418fa35be2b5ec5d0fefb634199610/web/api/v1/json_codec_test.go#L165-L179) 테스트 코드를 보면 숫자 지표 옆에 대표 예시로 `trace_id`를 매달아 두는 표준 형식을 확인할 수 있다. 하지만 이것은 “운 좋게 둘 다 남아 있을 때 이어 볼 수 있는 징검다리”일 뿐, 모든 지표 점마다 대표 예시가 매달려 있다는 약속도 아니고 모든 추적 기록마다 로그가 온전히 살아남는다는 보장도 아니다. 수학으로 치면 빈칸이 군데군데 뚫려 있는 **부분 함수(`partial function`)**다.

실험에 넣은 두 가지 실패 사례는 의도적으로 서로 다른 구멍을 보여 준다. `run-fail-1`은 입구 추출에서 탈락해 추적 그래프(`trace`)는 없지만 텍스트 로그는 남았다. 반대로 `run-fail-2`는 출구 승격 덕분에 추적 그래프는 남았지만 로그 대기열이 넘쳐 로그가 버려졌고 대표 예시(`exemplar`) 연결도 없다. 두 경우 모두 “연결해서 조회했더니 빈칸이 나온다”는 사실이 “아무 장애도 없었다”는 증거가 될 수 없다. 따라서 장애 조사 화면(UI)은 추적 누락(`missing_trace`), 로그 누락(`missing_log`), 예시 누락(`missing_exemplar`), 전송 실패(`export_failed`), 민감 정보 가림(`redacted`) 다섯 가지를 뭉뚱그려 똑같은 빈칸(`null`) 하나로 표시하지 말아야 한다.

|조인 결과|가능한 의미|금지된 결론|
|---|---|---|
|trace 있음, receipt 없음|request/timeout 관측|effect가 실패했다|
|receipt 있음, trace 없음|sampling/drop 또는 instrumentation gap|요청이 없었다|
|metric 있음, exemplar 없음|집계만 보존|이 run에는 문제가 없었다|
|log 없음, trace 있음|log drop/redaction/path divergence|코드가 그 분기를 안 탔다|
|모두 없음, ledger 있음|telemetry pipeline loss 또는 disabled instrumentation|실행 자체가 없었다|

## 32.5 redaction은 보안과 진단의 교환이다

사용자가 입력한 프롬프트 원문, 인증 토큰(`bearer token`), 이메일 주소, 호출 대상 URL을 추적 속성이나 프로메테우스 라벨에 날것 그대로 집어넣으면 디버깅할 때는 편하겠지만 심각한 정보 유출 사고로 이어진다. 반대로 겁을 먹고 모든 문자열을 무조건 `[REDACTED]`(가려짐) 한 단어로 덮어 버리면, 특정 고객사(`tenant`)나 특정 대상 서버에서만 반복해서 터지는 고장을 가려낼 눈을 잃게 된다. 어느 쪽을 택하든 대가가 따른다. 좋은 관측 설계는 이 보안과 진단 사이의 맞교환(`trade-off`) 비용을 숨기지 않고 정면으로 설계한다.

|필드|일반 telemetry에 허용되는 형태|고위험 형태|진단 대안|
|---|---|---|---|
|사용자 식별자|rotation 가능한 pseudonym|email, account number|권한 분리된 mapping store|
|prompt|길이, bounded category, digest|원문, secret 포함 context|짧은 보존의 access-controlled capture|
|tool target|resource class, stable opaque ID|URL query, file path, tenant secret|audit-authorized drill-down|
|credential|존재 여부조차 최소화|bearer token, API key|절대 기록하지 않음|

해시 지문(`digest`)으로 바꾸어 적는 것도 만능 열쇠는 아니다. 고객 번호처럼 후보 종류가 몇 개 안 되는 짧은 값(`low-entropy identifier`)은 사전 대입 공격(`dictionary attack`)으로 금방 원래 값을 역추적당할 수 있고, 변하지 않는 고정 해시값은 그 자체로 사용자를 끝까지 뒤쫓는 장기 추적자 역할을 할 수 있다. 따라서 가림 규칙을 테스트할 때는 두 방향의 대조군 시험을 동시에 돌려야 한다. 첫째는 비밀값이 절대 밖으로 새어 나오지 않는지 확인하는 유출 방지 시험이고, 둘째는 정당한 감사 권한을 가진 당직 운영자가 서로 다른 고장 원인을 여전히 구별해 낼 수 있는지 확인하는 진단 식별력 시험이다.

## 32.6 실습: receipt가 없는 trace를 복구 대상으로 만든다

1. 네 개의 논리 실행 가운데 두 개만 입구 추출(`head sample`)한다. 대시보드에 찍히는 표본 오류율과 실행 원장의 실제 오류율을 나란히 출력해 차이를 눈으로 확인한다.
2. 오류가 난 실행을 건져 올리는 출구 승격(`tail promotion`)을 켠다. 오류가 농축된 표본 비율을 서비스 전체 오류율로 게시하려는 코드가 검증기에서 거절되는지 확인한다.
3. 크기가 제한된 전송 대기열을 일부러 넘치게 만든다. 유실 카운터(`drop counter`)만 올라가고 영구 실행 원장의 상태는 조금도 흔들리지 않는지 본다.
4. 외부 효과 요청을 보낸 뒤 응답 패킷만 잃어버린다. 추적 기록 전송이 성공하더라도 실행 상태는 성급한 성공이나 실패가 아닌 `Unknown`으로 남는지 확인한다.
5. 수신자 영수증 조회가 성공해 영수증을 손에 쥐었을 때만 비로소 `Committed`로 상태가 수렴하는지 확인한다.
6. 가림 시험 데이터에 비밀키, 이메일, 요청 주소를 섞어 넣는다. 일반 추적 화면과 라벨에서는 깨끗이 지워지되, 심층 진단 채널 역시 보관 기한과 접근 권한 정책이 준비되어 있지 않다면 아예 열리지 않는지 확인한다.

## 32.7 비보장과 체크리스트

이 장의 유실 실험 모델은 실제 외부 OpenTelemetry 수집기, 프로메테우스 서버, 사내 네트워크, 상용 클라우드 API에 대규모 부하를 걸어 잰 성능 보고서가 아니다. 실험 결과에 찍힌 로컬 소요 시간(`actual_elapsed_ns`) 역시 파이썬 프로세스 내부 비용일 뿐이므로 추적 지연, 외부 효과 지연, 서비스 수준 목표(`SLO`) 계산에 섞어 쓰지 않는다. 수집기 서버 다운, 디스크 기반 대기열의 내구성, 서버 간 시계 오차, 백엔드 장기 보관, 법적 증거 제출(`legal discovery`) 요구 사항은 실제 배포할 운영 환경에서 따로 검증해야 한다.

* 코드의 타입 수준에서 ‘추적(`trace`)은 관측 구간의 수명주기’이고 ‘영수증(`receipt`)은 외부 효과의 수명주기’라는 구분이 강제되어 있는가?
* 표본 추출·대기열 유실·재시도·민감 정보 가림 사유와 함께 흔들리지 않는 전체 실행 분모를 나란히 기록하는가?
* 표본 추출에서 빠져 `trace_id`가 없을 때도 실행 신분증(`run identity`)만으로 영구 원장을 끝까지 추적할 수 있는가?
* 지표 라벨의 종류 폭발(`cardinality` 폭증)을 막으면서도 장애 원인을 이어 줄 최소한의 연결 고리를 남겨 두었는가?
* 수신자 조회가 불가능할 때 대시보드의 초록불만 보고 성공으로 처리하지 않고 `Unknown` 상태와 담당자 알림을 남기는가?

관측 체계는 시스템의 눈이다. 하지만 사람이 잠시 눈을 감았다고 해서 바깥 세상이 멈추는 것은 아니다. 이 당연한 이치를 코드로 지킬 때 추적, 지표, 로그는 보기 좋은 장식 그림을 벗어나 복구 가능한 시스템의 든든한 증거 사슬이 된다.

## 32.8 event schema: 조인 키를 먼저 설계한다

코드를 다 짜 놓은 뒤에 관측 도구를 뒤늦게 덧붙이면 `trace_id` 하나에 모든 데이터를 억지로 매달려는 유혹에 빠진다. 올바른 순서는 정반대다. 실행과 외부 효과의 데이터 구조에서 흔들리지 않는 **고유 신분증 체계**를 먼저 세워야 한다. `runId`는 사용자 요청 한 건의 전체 울타리, `logicalCallId`는 몇 번을 재시도해도 변치 않는 하나의 행동 의도, `attemptId`는 개별 실행 시도의 수명주기, `effectId`와 `idempotencyKey`는 수신자 검문소 열쇠, 그리고 `receiptId`는 최종 확정 증거다. 추적·로그·지표는 이 신분증 가운데 꼭 필요한 최소한을 **빌려다 참조**할 수는 있어도, 관측 도구가 신분증의 주인이 되어 새로 만들어 내서는 안 된다.

|event|필수 identity|시간 의미|권위 있는가|
|---|---|---|---|
|execution transition|run, logical call, attempt|ledger 기록 시점|그 ledger 범위에서 예|
|effect prepare|effect, action digest, fence|proposal 시점|아니오|
|receiver receipt|effect, idempotency key, receipt|receiver commit 시점|receiver 범위에서 예|
|trace span|run/attempt correlation|instrumentation clock|관측 범위에서만 예|
|metric point|service/class/window|aggregation window|개별 run에는 아니오|
|redaction event|field class, policy revision|projection 시점|원문 존재를 뜻하지 않음|
|activation monitor|run/attempt, profile digest, step|판정한 단계와 적용된 단계|아니오. 모델 안 신호의 관측일 뿐|

프로메테우스 같은 시계열 지표에 개별 `runId` 전체를 라벨로 박아 넣어 완벽한 조인을 꿈꾸면 시계열 개수가 수백만 개로 폭발(`cardinality explosion`)하고 개인정보 유출 위험까지 터진다. 반대로 연결 고리를 아예 다 끊어 버리면 장애가 났을 때 원인을 찾는 데 몇 시간이 걸린다. 현명한 해법은 개수 상한을 둔 대표 예시(`bounded exemplar`), 표본 추출된 추적, 내용을 알 수 없는 불투명 연결 번호(`opaque correlation ID`), 그리고 접근 권한이 통제된 원장 직접 조회를 조합하는 것이다. 어느 채널이 며칠 동안 누구에게 열려 있는지를 명확히 적어 두어야, 민감 정보가 가려져 빈칸이 나왔을 때 이를 버그가 아닌 정상 보안 작동으로 정확히 읽을 수 있다.

‘시각(`timestamp`)’ 역시 하나가 아니다. 사용자 화면에서 클릭한 시각, 우리 서버가 패킷을 받은 시각, 작업자가 일을 집어 든 시각, 외부 수신자가 반영한 시각, 영수증이 저장된 시각, 추적 기록이 모니터링 서버로 전송된 시각은 모두 서로 다른 시계와 서로 다른 경계선에서 찍힌 값이다. 따라서 스팬 지속 시간 하나만 보고 대기열 대기 시간을 역산하거나, 로그 전송 시각을 외부 효과 완료 시각으로 착각해서는 안 된다. 서버 간 시계 오차가 의심될 때는 한 프로세스 안의 단조 증가 시계(`monotonic clock`)로만 소요 시간을 재고, 서로 다른 서버 사이의 선후 관계는 영수증과 원장 일련번호 같은 인과 증거로 판단한다.

### 모델 안 감시 사건에는 점수보다 시각과 부재를 남긴다

1권의 [「읽은 값이 다음 토큰을 바꾸기까지」](/books/volume-1/chapters/81-closed-loop-rules-and-streaming-moderation/)에서 살펴보았듯, 추론 서버가 언어 모델 내부 신경망의 활성값(`activation`)을 실시간으로 읽어들여 위험 신호가 감지되면 생성을 멈추거나 답변 방향을 부드럽게 꺾는 경우가 있다. 운영 관점에서 보면 이 내부 감시 판정 역시 하나의 중요한 관측 사건이다. 나중에 사고가 났을 때 정확히 복기하려면 무엇을 기록으로 남겨야 할까?

```text
ActivationMonitorEvent {
  runId, attemptId, engineRequestId,            # 조인 키. 이 사건이 새로 만들지 않는다
  profileName, profileDigest, checkpointRevision, templateDigest, calibrationId,
  monitor, decisionSites, step, phase,          # phase: prefill | decode
  z, comparator, threshold,                     # 판정에 실제로 쓴 값
  timing, action,                               # same | next | block | external / flag | add | remove | block | stop
  decidedStep, appliedStep, lastVisibleTokenIndex,
  readoutLagMs, disposition                     # fired | quiet | not_observed | refused
}
```

감시 점수 $z = 0.62$라는 숫자 하나만 달랑 남겨서는 나중에 아무것도 재현할 수 없다. 똑같은 0.62라도 어떤 방향 벡터 파일을 썼는지, 영점 보정값(`calibrationId`)이 무엇이었는지, 모델의 몇 번째 층들을 읽었는지에 따라 뜻이 완전히 달라지기 때문이다. 그래서 감시 프로필 내용의 해시 지문(`profileDigest`), 모델 가중치 버전(`checkpointRevision`), 대화 템플릿 지문을 한 묶음으로 남긴다. 판정 지점(`decisionSites`)을 따로 적는 이유도 있다. 기록용으로 낸 전체 층 평균 점수와 실제 개입 스위치 판정에 쓴 앞쪽 층 점수가 다를 수 있기 때문이다. 앞쪽 몇 개 층만 재빨리 읽고 이번 토큰을 즉시 교정하는 규칙에서는 전체 평균이 기준치 아래인데도 규칙이 정상 발동하는 일이 흔히 일어난다.

개입 시점도 반드시 세 개의 눈금으로 쪼개어 적어야 한다. **위험하다고 판정을 내린 단계(`decidedStep`), 실제 제어 행동이 처음 먹혀든 단계(`appliedStep`), 그리고 브레이크가 걸리기 직전까지 이미 사용자 화면으로 흘러나가 버린 마지막 글자 번호(`lastVisibleTokenIndex`)**다. 비동기 파이프라인으로 앞서 달리던 추론 엔진에서는 판정과 실제 제동 사이에 한두 토큰의 시차가 생길 수 있다. 이 세 눈금을 하나의 타임스탬프로 뭉뚱그려 적으면, 서버 로그의 “위험 출력을 차단했다”는 기록과 사용자의 “화면에 이상한 글자가 보였다”는 항의가 서로 거짓말을 하는 모순처럼 보인다. 세 눈금을 나누어 적어야 두 사실이 동시에 참이었음을 명쾌하게 설명할 수 있다.

|기록된 모습|말할 수 있는 것|금지된 결론|
|---|---|---|
|`fired`, `appliedStep` 있음|그 단계부터 행동이 먹혔다|앞서 나간 글자가 없다|
|`quiet`|이 감시기의 문턱을 넘지 않았다|내용이 안전하다, 권한이 있다|
|`not_observed`|감시가 돌지 않았다|조용했다|
|`fired`인데 effect receipt도 있음|신호와 효과가 함께 있었다|중단이 효과를 되돌렸다|

표의 세 번째 줄(`not_observed`)은 앞서 32.4절에서 본 빈칸(`null`) 함정과 똑같다. 연산 속도를 높이려고 CUDA 그래프처럼 녹화된 계산을 그대로 재생하는 추론 서버에서는 파이썬 감시 훅이 에러 한 줄 내지 않고 통째로 건너뛰어질 수 있다. 공개 도구인 `livectl`은 꼭 불려야 할 감시 지점이 불리지 않았거나 녹화된 연산이 돌지 않았을 때 조용히 넘어가지 않고 `livectl_hook_not_fired` 오류를 내어 요청을 안전하게 실패시킨다([누락 처리](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L1094-L1099)). 이런 강제 차단 장치가 없는 서버를 운영한다면 최소한 ‘감시기가 돌았는데 조용했음(`quiet`)’과 ‘감시기 자체가 돌지 않았음(`not_observed`)’을 전혀 다른 상태 값으로 내보내야 한다.

추론 엔진 도구가 기본으로 챙겨 주는 값과 상위 에이전트 런타임이 덧붙여야 할 값도 명확히 구분해야 한다. `livectl`의 단계별 기록에는 토큰 단계 번호, 프롬프트 읽기(`prefill`)/생성(`decode`) 구분, 감시기별 점수 $z$, 발동한 규칙, 조향 벡터 계수가 들어 있고([단계 기록](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/http.py#L40-L46)), 요청 요약본에는 프로필 지문, 차단된 단계와 이유, 실패 사유가 담겨 있다([요청 요약](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L208-L226)). 하지만 당시 문턱값, 모델 가중치 버전, 사용자 화면에 노출된 마지막 토큰 번호, 상위 에이전트의 `runId`는 추론 엔진 혼자서는 알 수 없으므로 요청을 보낸 호출자 쪽이 짝지어 기록해야 한다. 게다가 끝난 요청의 상세 기록은 추적 꼬리표(`lc_id`)를 붙인 요청에 한해 서버 메모리 고리 버퍼에 최대 512개까지만 잠시 머물다 밀려 사라진다([보관 처리](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/core/livectl_core/core.py#L668-L676)). 영구 감사 저장소로 제때 퍼 나르지 않으면 사고 조사를 시작할 때 이미 흔적이 지워진 뒤다.

이때 모델 내부의 원시 활성값 벡터(`raw activation vector`) 자체는 일반 이벤트 로그에 절대 넣지 않는다. 층마다 수천 개의 실수로 이루어진 활성값 벡터는 사용자의 입력 문장에서 직접 계산해 낸 내부 표현이므로 원본 프롬프트와 똑같은 민감 정보 등급으로 보호해야 하고, 용량 또한 로그 저장소가 감당할 수 없을 만큼 거대하다. 매 토큰마다 오르내리는 $z$ 시계열 역시 대화의 흐름을 비추는 그림자이므로 일반 지표에는 최댓값, 처음 문턱을 넘은 단계, 문턱 초과 횟수 정도로 요약해 남기고 상세 기록의 보관 기간은 짧게 잡는다. 프로메테우스 같은 시계열 지표 라벨에는 감시기 이름과 조치 종류처럼 개수가 정해진 닫힌 값만 쓰고, 개별 요청 번호나 실수값 $z$를 라벨에 넣지 않는다.

마지막으로 감시기가 발동한 사건(`fired`)만 골라서 내보내면 32.2절의 출구 승격과 똑같은 분모 착시가 생긴다. 오늘 경보가 열 번 울렸을 때 그것이 요청 10,000건 중 열 번인지, 20건 중 열 번인지 알 길이 없어진다. 정상 통과를 포함한 전체 감시 요청 수, 감시한 총 토큰 수, 감시 미작동(`not_observed`) 횟수를 별도 누적 카운터로 함께 세어 두어야 오경보율과 누락률의 정확한 분모가 살아남는다.

## 32.9 네 기록 사이에는 전사 함수가 없다

추적 스팬 집합($S$)에서 영수증 집합($R$)으로 가는 대응 $f:S\rightharpoonup R$을 생각해 보면, 이 함수는 빈구멍이 있는 부분 함수이며 빈틈없이 일대일로 들어맞는 전사 함수가 아니다. 계측 코드가 빠졌거나 표본 추출에서 탈락하면 스팬 자체가 없고, 스팬이 있더라도 수신자의 커밋 신분증이 비어 있을 수 있다. 거꾸로 영수증에서 스팬을 찾는 반대 방향 $g:R\rightharpoonup S$ 역시 전송 대기열 유실 때문에 구멍이 뚫려 있다. 따라서 아래 네 가지 화살표 명제는 **모두 거짓**이다.

$$
SpanOK\Rightarrow Committed,\quad
\neg Span\Rightarrow \neg Committed,\quad
MetricCount=\sum Receipts,\quad
LogError\Rightarrow EffectFailed.
$$

“스팬이 정상이라고 커밋된 것 아니고, 스팬이 없다고 커밋 안 된 것 아니며, 지표 카운터 숫자가 영수증 합계와 같지도 않고, 에러 로그가 찍혔다고 외부 효과가 실패한 것도 아니다.” OpenTelemetry의 스팬 상태는 계측 라이브러리가 자기 자리에서 본 작업 결과를 적을 뿐, 상대방 수신자의 업무 커밋이나 중복 방지 원장을 정의하지 않는다. 심지어 OpenTelemetry 의미 규약(`semantic conventions`) 저장소에 보이는 `invoke_agent`나 `execute_tool` 스팬 정의조차 이미 [deprecated 파일](https://github.com/open-telemetry/semantic-conventions/blob/e9d0607d95d879d4c565b5a25a565fe0c995ec61/model/gen-ai/deprecated/spans-deprecated.yaml#L531-L635)로 옮겨진 상태이므로, 이를 변치 않는 확정 표준이나 외부 효과 보증서처럼 인용해서는 안 된다. 스팬 이름이 `execute_tool`이라 적혀 있어도 그것은 관측 구간의 이름표일 뿐이다.

고장 검증 실습에서는 네 갈래의 통신선을 하나씩 독립적으로 끊어 본다. 수집기(`collector`)를 멈춰 스팬과 로그 전송을 모두 날려 버린 상태에서도 수신자 영수증이 무사히 남는지, 지표 수집(`scrape`)을 건너뛰어도 실행 원장이 멀쩡히 유지되는지, 수신자 응답 패킷만 버려 스팬을 오류 상태로 끝내 놓아도 사후 조회로 실제 커밋 사실이 밝혀지는지, 로그 가림 규칙으로 효과 번호가 지워져도 권한 있는 원장 조회로 추적이 가능한지를 시험한다. 각 실험은 `(runId, logicalCallId, attemptId, effectId, receiptId)` 다섯 열쇠 중 어디까지 연결이 성립하고 왜 끊겼는지를 명확히 출력한다. 이때 비어 있는 조인 키(`null`)를 빈 문자열(`""`)로 대충 채워 넣으면 서로 아무 상관 없는 ‘관측 불가 건들’이 빈 문자열이라는 똑같은 열쇠로 한데 엉겨 붙는 참사가 나므로, 열쇠가 없을 때는 반드시 조인 불가(`unjoinable`)를 명시적으로 반환해야 한다.

이 네 채널의 엄격한 분리 원칙을 에이전트 아키텍처의 각 층위로 펼쳐 놓으면 그대로 뒷장들의 핵심 지표가 된다. [42장](./42-loop-engineering.md)의 루프 진단 지표, [43장](./43-cache-engineering.md)의 캐시 신선도·무효화 지표, [44장](./44-subagents-goals.md)의 하위 에이전트 목표 증명 지표, [45장](./45-ontology-agent-control-plane.md)의 온톨로지 세대 어긋남(`generation skew`) 지표가 모두 이 뿌리에서 자라난다. 층위가 바뀌어도 대원칙은 단 하나다. **어느 층위의 관측 숫자도 실제 완료 영수증을 대신할 수 없다.**

## 32.10 한 수직 실행에서 관측을 연결하되, 전달 보증은 만들지 않는다

권한 엔진(OpenFGA) 판정 → MCP 도구 호출 → 로컬 수신자 영수증 발급으로 이어지는 세로 관통 경로를 실제 로컬 루프백(`loopback`)으로 통과시켜 보았다. 허용(`allow`) 경로에서는 `security.openfga.check`, `mcp.tools.call`, `receiver.receipt`, 구조화 로그, 최상위 스팬이 모두 똑같은 `trace_id` 아래 한 줄기로 엮여 남았고, 거절(`deny`) 경로에서는 도구 실행 시도와 영수증이 정확히 0건으로 막혔다. 이는 권한 엔진의 판정이 이 실험에서 발송 검문소 역할을 제대로 해냈으며, 추적 번호로 실행 단계들 사이의 **인과관계**를 한눈에 살필 수 있음을 보여 준다.

하지만 이 실험에서 쓴 추적 전송기는 네트워크 너머가 아니라 [끝난 `SpanData`를 메모리에서 읽는 구현](https://github.com/open-telemetry/opentelemetry-rust/blob/285dc925f98403ff426acc70968f104dc820d4f2/opentelemetry-sdk/src/trace/in_memory_exporter.rs#L117-L138)이었다는 점을 놓치면 안 된다. [SimpleSpanProcessor가 exporter를 연결하는 코드](https://github.com/open-telemetry/opentelemetry-rust/blob/285dc925f98403ff426acc70968f104dc820d4f2/opentelemetry-sdk/src/trace/provider.rs#L306-L321)는 메모리 안에서 논리 흐름을 검사하기에는 아주 깔끔하지만, 실제 운영 환경의 OTLP 수집기 수신 확인, 디스크 버퍼 내구성, 백엔드 장기 보관까지 증명해 주지는 않는다. 지표 역시 실제 프로메테우스 서버가 주기적으로 긁어 간 시계열이 아니라 프로세스 안에 텍스트 형식으로 들고 있던 카운터였다.

|질문|이 실행이 답한 것|별도 검증이 필요한 것|
|---|---|---|
|권한 deny가 tool을 막았는가|deny arm에서 tool/receipt 없음|policy update와 dispatch 사이의 원자성|
|같은 실행을 trace로 잇는가|allow/deny arm의 span이 arm trace ID로 join|모든 service와 모든 retry의 complete trace|
|receipt는 남았는가|allow arm의 local receipt|원격 receiver durability와 multi-writer correctness|
|metric은 수집됐는가|retained counter가 증가|Prometheus scrape, remote-write, alert delivery|

### collector와 Prometheus를 붙일 때의 최소 oracle

실제 운영망에 별도 수집기(`collector`) 서버를 세우면 “스팬이 수집기까지 도착했다”는 사실과 “외부 효과가 확정되었다”는 사실이 또 한 번 갈라진다. 프로메테우스를 붙이면 “프로세스가 카운터를 노출했다”, “프로메테우스 서버가 긁어 갔다(`scrape`)”, “경보 규칙이 평가되었다”, “당직자 휴대전화로 알림이 울렸다”가 모두 각기 다른 단계의 사건이 된다. 따라서 운영 검증은 채널마다 확인해야 할 사후 조건을 아래처럼 분리해 선언한다.

```text
trace: collector accepted batch / backend queryable trace (telemetry only)
metric: Prometheus scraped timestamp / rule result (aggregate only)
effect: receiver receipt by idempotency key (business effect only)
```

공개된 [기록 검증 bundle](/labs/volume-3/runtime-cancellation-observability/README.txt)에서는 허용·거절 경로의 인과 순서와 안전 차단(`fail-closed`) 판정 기준만 결정론적으로 재검사한다.

```bash
python3 labs/volume-3/runtime-cancellation-observability/verify_recorded_wave78.py \
  --case openfga-mcp-otel-receipt --verify-recorded
```

이 검증 스크립트는 외부 수집기나 프로메테우스 서버를 띄우지 않으며, 보관된 정제 장부의 SHA-256 해시 일치 역시 실시간 클러스터 가동 증명이 아니다. 오히려 이 검증의 한계를 또렷이 밝혀 두어야만, “모니터링 대시보드에 초록불이 들어와 있으니 영수증 확인은 생략해도 되겠지”라는 위험한 지름길을 설계 단계에서부터 차단할 수 있다.
