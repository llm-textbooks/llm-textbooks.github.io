# 36장. 에이전트 서비스 운영: 증상 대신 최초 계약 위반을 찾는다

> **이 장의 킥** — 장애 경보가 울렸을 때 에이전트가 마지막에 뱉은 이상한 문장만 읽고 프롬프트를 고치려 들면 엉뚱한 부품을 건드리게 된다. 대화 원문 대신 일곱 개의 신분 좌표(`RunID`–`ReceiptID`)부터 고정해 영구 원장과 수신자 영수증을 거꾸로 짚어 올라가야, 겉보기 증상이 아니라 **최초로 깨진 계약**을 정확히 찾아낼 수 있다.
>
> - **왜 읽는가:** 새벽 당직 중에 응답 지연이나 중복 실행, 네트워크 단절이 터졌을 때 당황해 전체 서버 재시작(`restart all`)을 눌렀다가 현장 증거를 날리고 재시도 폭풍과 이중 결제를 부르는 2차 대형 사고를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 에이전트 서비스의 당직 대응 지침서(`runbook`), 10분 초동 조치(`triage`), 네트워크 단절 및 미확정(`Unknown`) 효과 수습 절차, 교대 근무 인수인계 양식을 세울 때 정독한다 · **건너뛰어도 될 때** — 운영 플레이북 체계가 이미 갖춰져 있고 지금까지 배운 모든 상태·권한·복구 계약을 직접 손으로 돌려 보는 골든 실습이 급하다면 [37장](./37-minimal-agentrun-golden-lab.md)으로 바로 넘어가도 좋다.

현장의 장애 신고는 언제나 소박한 증상 문장으로 시작한다. “오늘따라 에이전트 대답이 너무 느려요”, “배포 알림 도구가 똑같은 글을 두 번 올렸어요”, “권한도 없는 문서 내용을 에이전트가 말했어요.” 하지만 하나의 에이전트 실행(`AgentRun`)은 모델 호출, 메모리 읽기, 문서 검색, 사람 승인, 도구 실행 시도, 수신자 영수증 확인, 재시도, 관측 전송이 긴 사슬처럼 엮인 프로그램이다. 화면에 찍힌 마지막 텍스트만 쳐다보며 원인을 찾으려 들면 가장 눈에 잘 띄는 프롬프트나 모델 온도 설정부터 뜯어고치는 헛수고를 하게 된다. 이 장의 운영 플레이북(`playbook`)은 겉으로 드러난 연기(증상)에 속지 않고 **가장 먼저 불이 붙은 최초의 계약 위반 지점**까지 질서 있게 거슬러 올라가는 실전 절차다.

## 36.1 먼저 문장을 멈추고 identity를 모은다

장애 티켓이 접수되었을 때 당직자가 가장 먼저 할 일은 사용자의 프롬프트 전문이나 길다란 모델 출력 로그를 메신저에 복사해 붙이는 것이 아니다. 그렇게 하면 민감 정보가 사방으로 퍼질 뿐 아니라, 정작 재시도와 병렬 분기(`fan-out`), 작업자 교대를 한 줄로 꿰어 주는 핵심 연결 열쇠를 놓치기 쉽다. 대화 문장을 읽기 전에 최소한 아래 일곱 개의 신분 좌표를 접근 통제된 감사 저장소에서 먼저 뽑아 고정한다.

|필드|역할|없는 경우 생기는 착시|
|---|---|---|
|RunID|사용자 실행 계보|같은 대화의 다른 attempt 혼합|
|AttemptID|특정 worker/model/tool 시도|retry를 duplicate로 오인|
|LogicalCallID|사용자 의도의 논리 작업|timeout 뒤 새 side effect 생성|
|IdempotencyKey|receiver dedup key|apply 횟수 판정 불가|
|State/Policy revision|결정 당시 세계의 version|stale 승인과 현재 정책 혼동|
|TraceID|관측 join 보조키|유실된 trace를 absence로 오판|
|ReceiptID|권위 있는 효과 증거|HTTP 200을 commit으로 오인|

```mermaid
flowchart TD
 S[Symptom] --> I[Fix identity tuple]
 I --> L[Read durable ledger]
 L --> Q{effect or authority involved?}
 Q -->|yes| R[Receiver lookup by idempotency key]
 Q -->|no| P[Read state and policy revision]
 R --> U{receipt exists?}
 U -->|yes| C[reconcile local record]
 U -->|no| X[inspect attempt boundary]
 P --> F[find first rejected or invalid transition]
 C --> F
 X --> F
 F --> A[bounded mitigation plus evidence]
```

이 조사 순서는 모니터링 대시보드의 추적 그래프(`trace`)가 통째로 날아간 악조건 속에서도 흔들림 없이 작동한다. 32장에서 보았듯 관측 데이터는 표본 추출, 대기열 넘침, 가림 규칙, 전송 재시도 과정에서 일부가 빠질 수 있다. 반면 영수증 원장과 정책 판정 기록은 안전 계약을 지탱하기 위해 별도로 영구 저장(`durable`)되어 있어야 한다. 만약 최악의 재해로 영수증과 원장 두 곳 모두 기록을 잃었다면, 시스템과 운영자는 어림짐작으로 성공이나 실패 딱지를 지어내지 말고 정직하게 미확정(`Unknown`)으로 올려 사람의 수동 대조 절차로 넘겨야 한다.

## 36.2 증상별 첫 질문

|증상|가장 먼저 묻는 질문|그 다음 oracle|성급한 처방|
|---|---|---|---|
|p99 증가|queue wait인가, model/tool service time인가|stage별 histogram|worker 수만 증가|
|중복 효과|같은 logical call/key의 receiver apply count는|durable receipt·dedup row|새 retry key 발급|
|권한 없는 답|후보가 들어왔나, admission이 잘못됐나|candidate/admission ledger|retriever score 조정|
|낡은 실행|승인·state·tool schema revision은|commit 직전 recheck|cache TTL만 축소|
|trace 단절|sampling/export failure인가, 실행 중단인가|ledger와 exporter health|trace 없음=실패|
|queue 폭주|tenant별 arrival/service/cancel은|admission reason·queue age|전역 concurrency 상향|

이 표는 미리 특정 부품을 범인으로 지목하는 표가 아니라 **헛다리 처방을 막는 질문표**다. 예를 들어 `p99` 지연이 치솟았을 때 모델 자체의 응답 속도는 평소처럼 멀쩡한데도, 취소 신호를 무시한 패배 분기(`fan-out loser`)들이 검증기 대기열을 꽉 막고 서 있을 수 있다. 반대로 외부 모델 공급자의 `429` 속도 제한 오류가 급증했더라도 진짜 발화점은 마감 시한도 없이 무한 재시도를 쏘아 대고 있는 우리 쪽 로컬 스케줄러 버그일 수 있다. ‘속도 제한에 걸렸다’는 메시지는 눈앞에 나타난 결과일 뿐 고장이 시작된 위치가 아니다.

## 36.3 SLI는 결과와 경계를 함께 측정한다

“오늘 에이전트 작업 성공률 97%”라는 숫자 하나로는 운영 상태를 전혀 가늠할 수 없다. 최종 답변 텍스트가 그럴듯하게 나갔더라도 뒤편에서 허용 범위를 벗어난 문서를 읽었거나 미확정 외부 효과 대조가 산더미처럼 밀려 있을 수 있기 때문이다. 최소한 아래 일곱 갈래의 서비스 수준 지표(`SLI`)를 쪼개어 계측한다.

|지표|분자/분모|왜 필요한가|주의|
|---|---|---|---|
|admission rejection|reason별 rejected / submitted|과부하와 정책 거절 구분|거절이 항상 나쁜 것은 아님|
|queue wait|admitted→claimed 시간|noisy neighbor·backpressure|평균 대신 p95/p99|
|useful completion|supported terminal / admitted|단순 text completion과 구분|support predicate를 명시|
|unknown effect|unreconciled effect / effect attempts|위험한 단정 감시|0을 위해 Unknown을 숨기지 말 것|
|receiver dedup hit|dedup receipt / receiver calls|retry 폭발 탐지|정상 재전송도 있음|
|unique evidence yield|admissible dedup evidence / branch|fan-out 낭비|candidate 수로 대체 금지|
|telemetry loss|dropped/export-failed / created spans|관측 공백의 크기|effect 발생률 아님|

프로메테우스 공식 문서는 라벨 종류들의 조합이 곱셈으로 시계열 개수를 폭증시킨다고 거듭 경고한다. 따라서 개별 `RunID`, 사용자 번호, 도구 호출 인자 원문을 시계열 지표 라벨에 절대 넣지 않는다. 그런 세밀한 값들은 권한이 통제된 추적·로그나 감사 원장의 구조화 필드로 보내고, 시계열 지표 라벨에는 사유 코드 열거형(`enum`)이나 고객사 등급처럼 개수가 엄격히 닫힌 값만 쓴다. **모니터링을 촘촘히 하려다 모니터링 서버 자체를 뻗게 만들어 장애의 주범으로 만들지 않는 것**이 운영의 제1원칙이다.

## 36.4 실습: incident packet을 만든다

장애 조사를 시작할 때 당직자가 증거를 한 묶음으로 떠내는 과정(`incident packet` 수집)을 따라가 보자. 아래 명령은 관리용 제어 평면이 `/admin/runs/{run}`과 수신자 영수증 조회 주소를 제공한다고 가정한 예시다. 실제 운영 환경에서는 사내 제어 평면의 주소와 관리자 인증 절차를 따른다.

```bash
export RUN_ID='lab-run-20260901-001'
curl -fsS "http://127.0.0.1:8080/admin/runs/${RUN_ID}" > run.json
jq '{runId, stateRevision, policyRevision, attempts, logicalCalls}' run.json
jq '.logicalCalls[] | {logicalCallId,idempotencyKey,disposition,receiptId}' run.json
```

이 단계의 **판정 기준(`oracle`)**은 단순히 화면에 JSON 파일이 출력되었다는 사실이 아니라 다음 네 가지 불변식이 지켜졌는지다.
첫째, 하나의 논리 호출(`logicalCallId`)에 속한 모든 재시도가 변하지 않는 단 하나의 중복 방지 열쇠(`idempotencyKey`)로 이어져 있어야 한다.
둘째, 최종 상태가 `Committed`인 건에는 반드시 수신자가 발급한 `receiptId`가 매달려 있어야 한다.
셋째, 작업자 비정상 종료나 네트워크 시간 초과가 난 건에 영수증이 없다면 실패가 아닌 `Unknown` 또는 `PendingReconciliation`(대조 대기) 상태로 남아 있어야 한다.
넷째, 답변 근거 기록에는 테넌트와 정책 버전, 원본 문서 버전은 들어 있되 비밀번호 원문은 절대 들어 있지 않아야 한다.

이어서 외부 수신자 쪽의 권위 있는 원본 상태를 별도로 직접 조회해 대조한다.

```bash
export IDEMPOTENCY_KEY='lab-key-001'
curl -fsS "http://127.0.0.1:8081/receipts/${IDEMPOTENCY_KEY}" | jq .
```

수신자가 `apply_count: 1`과 영구 저장된 `receipt_id`를 돌려준다면, 설령 우리 쪽 작업자 파드가 응답을 받기 전에 죽었더라도 외부 효과 자체는 이미 성공적으로 확정된 것이다. 반대로 우리 쪽에는 HTTP 시간 초과만 찍혀 있고 수신자 조회 결과도 “처음 보는 열쇠(`unknown key`)”라고 나온다면, 재시도 가능 여부는 수신자 계약에 따라 결정한다. 이때도 성급히 새 열쇠를 발급해 별도 작업으로 쏘기 전에 원래 논리 호출의 대상과 업무 불변식을 다시 한번 대조한다.

### fault injection 1: exporter가 trace를 잃는다

시험 환경에서 관측 수집기를 잠시 내리거나 전송 대기열 한도를 아주 작게 줄여 본다. 외부 부수 효과가 없는 안전한 읽기 전용 실행을 보낸 뒤, 추적 대시보드에는 스팬이 하나도 안 보이더라도 감사 원장과 수신자 상태는 흔들림 없이 정상 기록되는지 확인한다.

```bash
kubectl -n agent-lab scale deploy/otel-collector --replicas=0
# read-only run을 생성하고 queue/admission/audit record를 확인한다.
kubectl -n agent-lab scale deploy/otel-collector --replicas=1
```

이 훈련의 합격 기준은 수집기를 다시 켰을 때 “아까 빠졌던 스팬이 마법처럼 되살아났다”가 아니다. 수집기가 꺼져 있던 동안 관측 유실 카운터와 `trace_missing=true` 같은 정직한 누락 표식이 남고, 실행의 진짜 진실값은 영구 원장에서 아무 지장 없이 독립 조회할 수 있어야 합격이다.

### fault injection 2: stale approval

사람이 승인을 누른 직후 실제 반영 직전에 시험 환경의 상태 버전(`state revision`)을 1 올려 본다. 도구 작업자는 아까 받아 둔 옛 승인을 그대로 재사용하지 않고 `stale_approval`(시효 지난 승인)로 거절하거나 재승인을 요청해야 한다. 이때 언어 모델을 다시 불러 비슷한 허락 문장을 얻어 냈다는 것은 아무런 합격 근거가 되지 못한다. 작업 지문, 최종 대상, 현재 상태 버전 세 가지가 모두 결정론적으로 재확인되었는지가 유일한 기준이다.

### fault injection 3: queue가 deadline을 넘긴다

테넌트 A의 작업 부류에 아주 느린 모의 도구를 물려 두고, 테넌트 B에는 짧은 읽기 전용 작업을 보낸다. B가 겪은 마감 시한 초과를 단순히 작업자 CPU 사용률 그래프 하나로 얼버무리지 말고, 진입 시각 → 대기열 등록 → 작업자 배정 → 취소 → 최종 종료 사유를 시간순으로 읽어 낸다. 도중에 시간 초과로 취소된 작업이 이미 수신자에 닿았을 가능성 역시 별도의 영수증 조회 없이는 지울 수 없다.

### cleanup

훈련이 끝나면 고장 주입 환경 변수를 원래대로 걷어 내고, 시험용 실행 기록과 일회용 영수증을 지우기 전에 사후 검증용 감사 내보내기 본을 먼저 챙겨 보관한다. 뒷정리(`cleanup`)는 실험의 진실을 인멸하는 작업이 아니라, 다음번 실험이 이전 실험의 찌꺼기에 오염되지 않게 시험관을 씻어 두는 절차다.

```bash
kubectl -n agent-lab set env deploy/agent-api LAB_FAULT_MODE-
kubectl -n agent-lab rollout status deploy/agent-api --timeout=180s
rm -f run.json
```

## 36.5 incident의 종료 기준

모니터링 대시보드 불빛이 다시 초록색으로 돌아왔다는 이유만으로 장애 티켓을 닫아 버리면, 똑같은 결함이 다음번 배포 날 어김없이 재발한다. 장애 종료 보고서(`closure packet`)에는 최소한 아래 여섯 항목이 채워져 있어야 문을 닫을 수 있다.

- **사건 범위**: 영향을 받은 테넌트 목록, `RunID` 구간, 시작·종료 시각, 관여된 외부 효과의 종류
- **최초 위반**: 정확히 어느 상태 전이가 어떤 안전 불변식을 처음으로 깨뜨렸는가
- **권위 있는 판정**: 수신자 영수증, 정책 판정 기록, 상태 버전 가운데 무엇을 근거로 최종 진실을 확정했는가
- **완화 조치**: 진입 상한 축소, 회로 차단기, 배포 롤백, 수동 영수증 대조 중 무엇을 몇 시 몇 분에 적용했는가
- **재현 검증**: 똑같은 고장을 시험(`staging`) 환경에 주입했을 때 어떤 판정 기준이 통과해 방어를 증명했는가
- **남은 비보장**: 관측 공백 구간, 외부 수신자의 조회 불가 범위, 마이그레이션 도중 남은 고아 작업 등 아직 남은 한계

## 36.6 운영 체크리스트

- [ ] `RunID`·`AttemptID`·`LogicalCallID`·`idempotency key` 네 식별자를 대충 하나의 값으로 줄여 쓰지 않는가?
- [ ] 로컬 시간 초과·취소·추적 유실과 원격 수신자의 실제 중단·커밋을 엄격히 구별하는가?
- [ ] 외부 효과의 최종 완료 판정이 언제나 수신자 영수증 또는 명시적인 수신자 상태 조회에서 나오는가?
- [ ] 서비스 수준 지표(`SLI`)가 대기열·외부 공급자·보안 정책·검색·외부 효과 사유를 분리해 집계하는가?
- [ ] 종류가 무한히 늘어나는 식별자나 비밀키를 시계열 지표 라벨로 내보내지 않는가?
- [ ] 버전을 롤백하기 전에 지금 실행 중인 작업들의 상태와 영수증 대조 계획을 먼저 기록해 두는가?
- [ ] 미확정(`Unknown`) 건수를 에러율을 낮춰 보이려고 숨기지 않고 별도의 핵심 운영 지표로 관리하는가?

## 36.7 이 playbook이 보장하지 않는 것

아무리 이 플레이북을 빈틈없이 따라가도 언어 모델이 말한 일반 상식의 사실 여부, 수신자 계약 바깥으로 번진 부수 효과, 해킹당해 변조된 감사 저장소, 물리 시계 오차 없는 완벽한 전 지구적 사건 순서까지 보장해 주지는 못한다. 추적 표본 추출 비율을 100%로 올린다고 해서 모든 논리적 사고가 눈에 보이는 것도 아니다. 에이전트 운영의 진짜 목적은 세상의 모든 불확실성을 0으로 없애는 데 있지 않다. **아직 모르는 불확실한 상태를 거짓 성공이나 성급한 실패로 화장하지 않고, 책임지고 수습할 수 있는 정확한 주인에게 넘겨주는 데** 있다.

### 교대 근무자를 위한 10분 triage

긴 사후 분석 회의를 열기 전, 새벽에 호출을 받은 당직자가 첫 10분 동안 밟아야 할 응급 분류(`triage`) 순서를 외워 두자.
- **첫 2분**: 영향을 받은 테넌트와 `RunID` 범위를 고정한다.
- **다음 3분**: 대기열·진입 거절 사유 분포와 방금 배포된 롤아웃 버전 변경이 있었는지 확인한다.
- **이어지는 확인**: 외부 부수 효과가 걸린 작업이면 수신자 영수증 조회부터 먼저 돌리고, 읽기 작업이면 정책·상태 버전과 검색 후보 통과 기록을 읽는다.
- **마지막 5분**: 성급히 완화 버튼을 누르기 전에 `Unknown` 건수가 불어나고 있는지, 자동 재시도가 실수로 새 열쇠를 찍어 내고 있지는 않은지, 관측 수집기 다운으로 인한 단순 화면 공백은 아닌지 점검한다.

이 10분 절차는 근본 원인을 끝까지 다 밝혀내는 절차가 아니라, **되돌릴 수 없는 이중 결제와 무분별한 롤백이라는 2차 참사를 막는 응급 지혈대**다.

근무 교대 인수인계서에는 **“일부러 아무 조치도 하지 않음”** 역시 당당한 중요 결정으로 기록해야 한다. 예를 들어 외부 결제 서버가 점검 중이라 응답하지 않아 `Unknown` 상태를 그대로 보존하기로 결정했다면, 다음 교대 근무자가 답답한 마음에 새 열쇠로 재전송 버튼을 누르지 않도록 남은 재시도 예산, 다음 조회 예정 시각, 담당 책임자를 또렷이 적어 넘긴다. 위기 상황에서 무언가를 하지 않고 멈춰 선 이유는 나태함이 아니라 권한과 사실의 경계를 지킨 핵심 증거다.

장애 기록지는 누군가를 문책하기 위한 반성문이 아니다. 똑같은 입력과 고장 조건이 주어졌을 때 다음 근무자도 똑같은 판정 기준을 다시 검증할 수 있게 해 주는 **재현 패키지**다. 그래서 장황한 대화 원문보다 신분 좌표 묶음, 버전 번호, 영수증, 거절 사유, 설정 변경 시각을 맨 앞줄에 적는다.

### cancel 경보의 네 줄 packet

대시보드에서 취소율이 갑자기 치솟았다고 해서 덮어놓고 작업자 파드들을 재시작해서는 안 된다. 취소 관측에는 서로 독립된 네 개의 채널이 있으므로 장애 패킷에도 아래 네 줄을 반드시 분리해 채운다.

|줄|필수 필드|판정|
|---|---|---|
|control|request ID, accepted time, protocol task state|요청이 수락됐는가|
|handler|attempt ID, cancellation observed phase, deadline|협조적 실행이 실제 멈췄는가|
|telemetry|trace disposition, exporter/collector/scrape health|무엇이 보이지 않는가|
|effect|logical key, receiver lookup, receipt ID|외부 변화가 있었는가|

MCP 시간 초과 취소 알림, A2A 작업 저장소의 `CANCELED` 상태, OpenTelemetry 스팬 에러, 프로메테우스 수집 실패는 이 네 줄 가운데 각기 다른 칸에 적히는 별개의 사실이다. 한 줄이 비어 있다고 해서 다른 줄의 값을 상상력으로 채워 넣지 않는다. 특히 제어 줄에는 `CANCELED`가 찍혔는데 효과 줄에는 `receipt_present`(영수증 있음)가 나란히 보인다면, 롤백 성공이 아니라 **취소 전 이미 확정됨(`committed_before_cancel`)** 사건으로 분류하고 보상이 필요할 경우 새로운 논리 호출을 기안해 별도 승인과 영수증을 남긴다.

## 36.8 partition·unknown effect 통합 incident playbook

이 절의 통합 복구 절차에서 다루는 재현 실험 사후 조건은 [37장](37-minimal-agentrun-golden-lab.md)에서, 다중 에이전트 조율 계층의 조건부 갱신(`CAS`)과 울타리 검문은 [38장](38-multiagent-coordination-lab.md)에서, 검색부터 외부 효과까지의 관문 통과는 [39장](39-retrieval-permission-effect-lab.md)에서, 그리고 직접 돌려 보는 추락 복구 회귀 테스트는 [40장](40-crash-recovery-deployment-lab.md) 골든 실습에서 코드로 하나씩 이어진다.

### 0–5분: 쓰기를 더 만들지 않는다

불이 났을 때 가장 먼저 가스 밸브부터 잠그듯, 장애 첫 5분은 새로운 불확실한 쓰기가 더 쌓이지 않게 지혈하는 시간이다.

1. 영향권에 든 테넌트와 위험 외부 효과 부류의 신규 진입(`admission`)을 좁히거나 일시 보류한다.
2. 자동 재시도와 병렬 추측 분기(`speculative fan-out`)를 최소 안전 모드로 낮춘다.
3. 현재 네트워크 연결 구조, 복제 노드 생존 상태, 읽기 일관성 모드, 기대 정책 세대 번호를 스냅샷으로 떠 둔다.
4. 관측 대시보드가 텅 비어 있어도 절대 “실행된 작업이 없었다”고 속단하지 않는다.

### 5–15분: 증거원을 세 갈래로 읽는다

| 증거원 | 답하는 질문 | 답하지 못하는 질문 |
|---|---|---|
| durable event/checkpoint | 로컬 결정이 commit됐나 | receiver가 적용했나 |
| receiver postcondition/receipt | 외부 효과가 존재하나 | caller가 응답을 받았나 |
| trace/metric/log | 경로와 시간은 어땠나 | effect의 최종 진실 |

네트워크 단절(`partition`)이 의심될 때는 단순 `ping` 신호만 날려 보지 말고, 각 복제 노드에 **일관성 옵션을 명시한 동일한 읽기 질의**를 보내 응답 차이를 비교한다. Qdrant의 [read result 해소 코드](https://github.com/qdrant/qdrant/blob/74f3e85b9473c62560006c043e13737ce6b48412/lib/collection/src/shards/replica_set/execute_read_operation.rs#L83-L108)에서 볼 수 있듯 요청한 일관성 수준에 따라 성공으로 인정하는 복제본 응답 개수가 다르므로, 단순히 HTTP 상태 코드가 200인지 500인지만 비교해서는 안 된다.

### 15분 이후: typed recovery

지혈과 증거 수집이 끝난 15분 이후부터는 아래 결정 흐름도를 따라 정해진 유형별 복구(`typed recovery`)를 집행한다.

```mermaid
flowchart TD
  X[unknown request] --> L{local commit?}
  L -->|yes| P[receipt hash와 postcondition 대조]
  L -->|no| R{receiver effect exists?}
  R -->|yes| C[commit 복원, 재실행 금지]
  R -->|no| F{current fence token?}
  F -->|yes| Y[idempotency key로 재시도]
  F -->|no| N[new owner에게 인계]
  P --> Z[완료/불일치 분류]
```

### 복구 종료 조건

아래 여섯 문장에 모두 체크 표시를 할 수 있어야 비로소 상황 종료를 선언한다.

- 모든 복제 노드가 보여 주는 데이터 ID 집합과 정책 세대 번호가 기대 스냅샷 하나로 모였다(`수렴`).
- 옛 울타리 토큰을 단 지연 쓰기가 수신자에서 실제로 거절됨을 확인했다.
- 미확정(`unknown`) 외부 효과가 수신자 조회를 통해 0건으로 해소되었거나 담당자가 지정된 수습 대기열에 안전히 격리되었다.
- 관측 전송기가 정상 회복되었으며, 장애 도중 비어 있던 관측 공백 구간 자체가 공식 장애 기록물로 보존되었다.
- 대기열 깊이와 재시도 비율이 평시 안정 예산 아래로 내려왔다.
- 실제 발생한 데이터 손실량(`RPO`)과 안전 대조까지 마친 복구 시간(`RTO`)을 정직한 숫자로 결산 보고했다.

### 되풀이를 막는 재현 패키지

사후 재현을 위해 당시 실행 바이너리 커밋 해시, 포트와 네트워크 지형도, 샤드·복제 설정, 고장 시작 및 해제 시각, 복제 노드별 원시 응답, 효과 열쇠, 영수증, 세대 번호, 뒷정리 결과를 한 상자에 묶어 보관한다. 프로세스가 죽은 장애를 패킷 단절이라고 부르거나 양방향 통신 격리를 한쪽 유실이라고 부정확하게 적지 않는다. 고장의 종류를 정확한 이름으로 불러야 다음번 회귀 실험과의 비교가 성립한다.

## 36.9 partition incident를 결정 트리로 다룬다

복제 저장소에서 단절 경보가 울리면 가장 먼저 제어 평면(`control plane`)과 데이터 평면(`data plane`)을 분리해 읽는다. 클러스터 멤버십 관리 API가 먹통이어도 기존 복제 노드의 로컬 읽기는 멀쩡히 성공할 수 있고, 거꾸로 상태 확인(`/healthz`) 주소가 초록불이어도 강한 쓰기를 처리할 리더 노드에는 길이 끊겨 있을 수 있다. 따라서 당직자가 던져야 할 질문은 “클러스터가 살아 있는가?”라는 뭉뚱그린 물음이 아니라, **“어떤 일관성·순서·세대 조건을 건 어떤 연산이 어느 노드에서 어떤 사후 상태를 냈는가?”**여야 한다.

```mermaid
flowchart TD
  A[동일 query의 peer별 차이] --> N{network 경로 확인}
  N -->|process down| P[process outage 절차]
  N -->|양방향 단절| B[partition 절차]
  N -->|방향/손실 불명| U[unknown, claim 제한]
  B --> W{write 필요?}
  W -->|아니오| R[명시 consistency read + stale 표기]
  W -->|예| L{leader/majority 도달?}
  L -->|아니오| F[fail closed·queue 제한]
  L -->|예| G[generation fence + stable key]
  G --> C[복구 후 peer별 수렴 확인]
```

앞서 인용한 Qdrant v1.19.0의 [read result 해소 경로](https://github.com/qdrant/qdrant/blob/74f3e85b9473c62560006c043e13737ce6b48412/lib/collection/src/shards/replica_set/execute_read_operation.rs#L83-L108) 코드를 보면 읽기 일관성 옵션에 따라 요구하는 성공 응답 수와 병합 조건이 달라진다. 실제 세 노드 격리 실험에서 1개 응답만 보는 읽기(`factor-1`)는 200 성공을 내고 전원 확인 읽기(`all`)는 500 실패를 낸 까닭이 바로 이 코드에 있다. 운영자가 클라이언트 SDK의 기본 일관성 옵션이 무엇인지 모르고 있으면 똑같은 주소에서 왜 어떤 호출은 성공하고 어떤 호출은 실패하는지 영영 설명할 수 없다.

### 첫 10분에 캡처할 packet

| 범주 | 필드 | 이유 |
|---|---|---|
| topology | peer ID, address, shard role, leader | 잘못된 fault 명명 방지 |
| request | method, ordering, consistency, timeout | API 의미 복원 |
| data | collection/source/policy generation | stale와 divergence 분리 |
| effect | logical key, attempt, fence, receipt | duplicate 방지 |
| capacity | queue depth, retry, fan-out residue | recovery storm 방지 |
| telemetry | created/exported/dropped counts | 관측 공백 정량화 |

원시 본문에 비밀키가 섞여 있다면 허용 목록 방식으로 가려내되 본문 해시 지문과 바이트 길이, 가림 사유를 함께 남긴다. 보안 가림으로 비워진 칸(`redacted null`)을 원래부터 데이터가 없었던 것으로 오독하지 않도록 표시하기 위해서다.

### 명령보다 postcondition을 먼저 쓴다

당직 지침서에는 터미널 명령어 줄보다 각 단계가 달성해야 할 **사후 상태(`postcondition`)**를 먼저 적는다.

```text
freeze: 새 irreversible effect admission 중단
observe: peer별 동일 read와 membership 캡처
fence: current tenant/policy/lease generation 고정
reconcile: unknown effect를 receiver key로 조회
heal: fault 제거, membership 안정 대기
verify: visible IDs·generation·receipt·queue residue 비교
resume: 작은 cohort부터 admission 재개
```

다급한 마음에 모든 파드를 한꺼번에 내렸다 올리는 `restart all`은 이 일곱 단계를 절대 대신할 수 없다. 무작정 전체 재시작을 누르면 리더 노드 배치가 뒤바뀌고 메모리에 있던 단서가 날아가 현장 증거가 인멸될 뿐 아니라, 밀려 있던 요청들이 한꺼번에 깨어나 재시도 폭풍을 일으킨다. 재시작이 꼭 필요하다면 한 대씩 차례대로 돌리되, 재시작 전후의 상태 명세서와 `unknown` 효과 건수 변화를 일일이 기록하며 나아간다.

### RPO/RTO 결산표

| 시점 | 측정 | 종료 조건 |
|---|---|---|
| detect | 최초 이상→경보 | false positive 분류 포함 |
| contain | 경보→위험 admission 중단 | 새 unknown 증가 0 |
| service restore | safe read/write 재개 | cohort SLO 충족 |
| data converge | peer generation/IDs 일치 | stale replica 0 |
| effect reconcile | unknown receipt 판정 | repair queue 소유자 확정 |

손실량(`RPO`)은 유실된 내부 이벤트, 확인 못 한 영수증, 뒤처진 정책 세대 세 갈래에서 각각 정확한 건수로 결산한다. 관측 로그 공백은 실제 효과 손실과 섞지 않는다. 복구 시간(`RTO`) 역시 단순히 서버 포트가 열린 시각 하나가 아니라 위 표의 다섯 이정표 시각으로 나누어 보고한다.

### 재발 방지 검토

- 클라이언트가 일관성 옵션을 본문(`body`)의 엉뚱한 칸이 아니라 정확한 쿼리 파라미터로 전달했는가?
- 리더 노드가 고립된 경우와 팔로워 노드가 고립된 경우를 각각 나누어 시험했는가?
- 단순 프로세스 다운 지침서와 네트워크 패킷 단절 지침서가 명확히 분리되어 있는가?
- 저장소의 원천 테넌트 필터에 기대 정책 세대 번호가 함께 들어가 있는가?
- 사후 필터 앞단에서 열람 금지 본문이 메모리로 새어 나오지 않는가?
- 재시도 제어기가 고정된 효과 열쇠와 수신자 사전 조회를 반드시 거치는가?
- 관측 전송기가 죽어 있는 동안에도 영구 원장만으로 장애 판정을 내릴 수 있는가?
- 복구 수렴을 확인한 뒤 시험용 차단 규칙과 자식 프로세스가 남김없이 제거되었는가?

훌륭한 운영 지침서(`runbook`)는 복사해 붙여 넣을 셸 명령어 모음집이 아니라 **당직자의 추론 순서를 흔들리지 않게 붙잡아 주는 나침반**이다. 새벽 3시에 누가 깨어나 앉더라도 똑같은 증거를 보고 똑같은 `Committed`, `Rejected`, `Unknown` 판정을 내리게 만드는 것이 목표다.

### 교대 시 handoff packet

교대 근무자에게 “아직 원인 조사 중입니다”라는 막연한 한마디만 넘겨주어서는 안 된다. 현재 고정된 정책 세대 번호, 격리된 복제 노드 목록, 잠시 막아 둔 진입 부류, 남아 있는 `unknown` 효과 열쇠 개수, 그리고 **다음에 실행해도 안전한 명령어와 절대 치면 안 되는 금지 명령어**를 한 장의 패킷으로 넘겨야 한다. 모든 판단 옆에는 시각뿐 아니라 근거 파일 위치와 결정 책임자를 붙인다. 수신자 영수증 조회가 다 끝나지 않았다면 대시보드의 성공률 그래프가 평소 수준으로 회복되었더라도 절대 장애 상황을 종료하지 않는다.

장애 수습 도중 급히 걸어 둔 임시 완화 조치에는 반드시 **자동 만료 시한(`expiry`)**을 달아 둔다. 일관성 기준을 낮춘 임시 읽기, 병렬 분기 상한 축소, 특정 고객사의 읽기 전용 전환, 관측 추출 비율 변경이 장애가 끝난 뒤에도 아무도 모르게 영구 설정으로 굳어 버리지 않도록 담당자와 만료 시각을 못 박는다. 만료 시각이 돌아왔을 때 아직 시스템이 완전히 안전하지 않다면 조용히 자동 연장하지 말고 정식으로 상황을 재검토해 다시 승인받는다.

사후 회고 회의 역시 “일시적인 네트워크 불안정 때문이었습니다”라는 한 줄로 끝내지 않는다. 애초에 왜 세대 번호 없는 검색 질의가 통과되었는지, 왜 영수증 조회보다 재시도가 먼저 발사되었는지, 왜 대시보드 공백을 아무 일도 없었다는 뜻으로 읽었는지를 구체적인 통제 구멍(`control gap`)으로 바꾸어 자동 회귀 테스트 스위트에 새 시험 문제로 추가한다.

대형 장애 현장에서는 전체 상황을 지휘하는 장애 사령관(`incident commander`)과 개별 업무 효과의 책임자(`effect owner`)를 분리하는 것도 좋은 원칙이다. 사령관은 피해 확산 차단과 대내외 소통을 총괄하지만, 고객 결제나 운영 배포 같은 고위험 외부 효과를 임의로 재실행할 권한까지 자동으로 갖지는 않는다. 재실행 승인에는 언제나 최신 정책 버전, 작업 지문, 수신자 사후 상태 확인이 다시 필요하다. 고객 공지용 상태 페이지(`status page`)에 올리는 문구 역시 `처리 지연`, `안전 거절`, `최종 결과 확인 중`을 정직하게 구분해 적어, 아직 확인 중인 미확정 작업을 섣불리 실패나 성공으로 단정해 혼란을 키우지 않는다.

## 원전 바로가기

- [OpenTelemetry SDK sampling 결정 시점](https://github.com/open-telemetry/opentelemetry-specification/blob/29ae8c7710d2ea52e21a5ff81fb1cd657bcd3306/specification/trace/sdk.md#L288-L346)
- [OpenTelemetry span limits](https://github.com/open-telemetry/opentelemetry-specification/blob/29ae8c7710d2ea52e21a5ff81fb1cd657bcd3306/specification/trace/sdk.md#L117-L171)
- [Prometheus label cardinality 지침](https://github.com/prometheus/docs/blob/6ee5b68a4660d0b4e7999c9ae8ddb025ca400aef/docs/practices/instrumentation.md#L175-L200)
- [Pi telemetry memory exporter](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/telemetry/src/memory.ts#L120-L184)
- [Codex session telemetry event 구조](https://github.com/openai/codex/blob/0344625ccf4ae0ab6472c6c1e7b4ace6af14661e/codex-rs/otel/src/events/session_telemetry.rs#L517-L555)
