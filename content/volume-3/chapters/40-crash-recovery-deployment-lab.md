# 40장. crash recovery 배포 실습: 죽은 worker가 남긴 효과를 어떻게 판정할까

> **이 장의 킥** — 새 버전을 무중단 배포(`rolling update`)하거나 추락한 작업자를 되살리는 일은 단순한 컨테이너 교체가 아니라 외부 효과 프로토콜의 연장선이다. 옛 작업자가 쓰러지며 남긴 미확정(`Unknown`) 기록을 새 버전 작업자가 막힘없이 읽고(`reader-first` 호환성) 똑같은 열쇠로 수신자 영수증을 조회해 매듭지을 수 있어야, 배포와 롤백이 중복 실행 사고를 낳지 않는다.
>
> - **왜 읽는가:** 새 버전을 배포하다 옛 파드가 종료 시한(`drain deadline`)에 걸려 내려간 뒤 새로 뜬 파드가 옛 스키마를 읽지 못해 미결 작업이 영구 미아가 되거나, `kubectl rollout undo` 롤백 한 번이면 이미 나간 외부 효과까지 되돌아갈 것이라 착각하는 배포 장애를 해결해 준다.
> - **읽기 가이드:** **꼭 읽을 때** — Volume 3의 통합 골든 실습(`run_volume3_labs.py`)을 직접 돌려 사후 불변식을 검증하고, 무중단 배포·스키마 역호환성·복구 대기열 운영 계약을 완성하고 싶을 때 정독한다 · **건너뛰어도 될 때** — 배포와 추락 복구 회귀 테스트를 이미 모두 통과했고 새로 쏟아져 나오는 외부 에이전트 프레임워크를 짧은 시간 안에 해부·검증하는 실전 감식법이 궁금하다면 [41장](./41-new-framework-autopsy.md)으로 넘어가도 좋다.

24시간 불이 꺼지지 않는 병원 응급실의 교대 시간을 떠올려 보자. 앞선 당직자가 응급 처치를 마친 직후 차트에 서명을 채 적지 못하고 쓰러졌다면, 새로 출근한 교대 근무자는 두 가지를 할 줄 알아야 한다. 첫째, 앞선 근무자가 쓰던 옛 차트 양식을 읽을 줄 알아야 하고, 둘째, 무작정 똑같은 약을 한 번 더 주사하는 대신 약국 조제 완료 대장(수신자 영수증)부터 먼저 확인해야 한다. 에이전트 서비스의 추락 복구와 무중단 배포 교대가 정확히 이 원리로 돌아간다.

> **실습 상태 — 두 증거를 분리한다.** 아래 파이썬 실행 래퍼는 현재 저장소에 구현된 영구 수신자 실험 모음을 실제로 기동해 검증한다. 함께 다루는 `labs/volume-3/kubernetes`의 Kustomize 매니페스트는 로컬 YAML 계약 검증기로 정적 검증을 마쳤다. 본 환경에서는 실제 쿠버네티스 클러스터나 네트워크 플러그인(CNI), 파드, 외부 수신자를 띄우지 않았으므로 롤링 배포와 방화벽 차단 동작은 정적 계약 검증과 구분해 읽는다.

## 먼저 재현할 세 경계

저장소 루트 디렉터리에서 아래 명령 한 줄을 실행하면 지금까지 37–40장에 걸쳐 배운 핵심 회귀 테스트 모음이 실제로 돌아간다. 외부 인터넷이나 상용 서비스에 전혀 연결하지 않고 로컬 루프백 위에서 검색·권한·근거 해시 검문소·SQLite 영구 수신자와 고장 주입 행렬을 일괄 검증한다.

```bash
python3 research/agents/fixtures/run_volume3_labs.py
```

이 명령은 실제 저장소 경로와 옵션을 확인해 바로 실행할 수 있도록 맞춰져 있다.

화면에 종료 코드 `0`(`exit 0`)이 떴다고 그냥 넘어가지 말고 아래 여섯 가지 질문의 답을 결과에서 하나씩 읽어 내자.

- 검색 후보 문서와 최종 근거가 똑같은 세대 번호(`generation`)로 묶여 있는가?
- 실제 외부 효과를 발사하기 직전에 보안 정책을 다시 한번 조회해 확인했는가?
- 취소 요청과 취소 확인 응답이 각각 따로 기록되었는가? 패배 분기(`loser`)의 잔여 작업은 얼마였는가?
- 연결 끊김(`connection lost`) 직후 수신자 테이블 행이 `prepared` 상태였는가, 이미 반영된 `applied` 상태였는가?
- 재시작 후 사후 조회(`lookup`)에서 기존 영수증과 `apply_count = 1`이 흔들림 없이 유지되는가?
- 관측 로그 전송이 빠져도 수신자 영수증을 독립적으로 찾아 판정할 수 있는가?

이 회귀 묶음이 확인하는 대표 숫자를 보자. 정상 실행에서는 이벤트 18개, 검색 후보 3개, 권한 통과 2개, 해시 검증 통과 근거 1개, 병렬 실행 갈래 3개 끝에 영구 영수증 딱 1장이 남는다. 커밋 전 추락 실험은 재시작 직후 반영 횟수가 `0`이었다가 같은 열쇠로 복구한 뒤 `1`이 된다. 커밋 직후 응답 전 추락 실험은 처음부터 반영 횟수가 `1`이었고 중복 재전송 뒤에도 굳건히 `1`을 지켰다. 그리고 원본 해시 한 칸이 빠진 쌍둥이 실행은 정책 엔진이 허용(`allow`)을 주었음에도 수신자 프로세스조차 기동하지 않고 안전 차단되었다.

물론 이 깔끔한 숫자들은 단일 컴퓨터 실험의 사후 조건일 뿐이다. 다중 복제 노드 합의, 외부 상용 SaaS의 트랜잭션 원자성, 전 지구적 정확히 한 번 실행, 운영 클러스터 스케줄러의 강제 종료까지 이 스크립트 하나로 다 증명되었다고 부풀려 읽지 않는다.

분산 에이전트 현장에서 가장 값비싼 질문은 단연 **“방금 그 도구 호출, 실제로 실행된 거야 안 된 거야?”**다. 작업자가 멀쩡히 살아 있을 때는 로컬 로그만 읽어도 답이 보이는 듯하다. 하지만 수신자가 외부 상태를 막 바꾼 직후 작업자, 서버 노드, 네트워크, 관측 전송기 중 어느 하나라도 죽어 버리면 우리 쪽 로컬 로그는 더 이상 마지막 진실이 아니다. 이 장은 버전 배포·종료 배수(`drain`)·재시작·영수증 대조를 하나의 실습으로 묶어, **복구 절차가 실수로 또 다른 중복 효과를 저지르지 않게 잠그는 법**을 다룬다.

## 40.1 네 종류의 종료를 구별한다

|사건|local worker가 아는 것|receiver가 아는 것|안전한 terminal|
|---|---|---|---|
|apply 전 kill|attempt 시작|아무 key 없음|receiver contract에 따라 retry 가능|
|apply 후 kill|prepared만 있음|receipt 있음|Unknown → reconcile → Committed|
|receipt 후 journal 전 kill|response는 받음|receipt 있음|Unknown 또는 pending persist → reconcile|
|drain deadline|context cancel|미지|Unknown; cancel은 abort가 아님|

```mermaid
sequenceDiagram
 participant W as worker
 participant L as local ledger
 participant R as receiver
 participant N as new worker
 W->>L: Prepared(L,K)
 W->>R: apply(K,effect)
 R->>R: durable apply and receipt
 alt worker dies here
   N->>L: find Prepared without receipt
   N->>R: lookup(K)
   R-->>N: receipt
   N->>L: reconcile Committed(receipt)
 else response persisted
   R-->>W: receipt
   W->>L: Committed(receipt)
 end
```

기억할 대원칙은 **우리 쪽 로컬 원장은 언제나 외부 수신자 원장보다 권위가 한 단계 낮다**는 점이다. 로컬에 적힌 `Prepared`(준비됨)는 외부 효과가 일어났을 가능성이 있다는 뜻이고, 로컬의 `Failed`는 작업자가 더 이상 진행하지 못했다는 뜻일 뿐 수신자가 아무 일도 안 했다는 보증이 아니다. 만약 연동하려는 외부 도구가 처리 여부 조회(`lookup`) 수단을 전혀 제공하지 않는다면, 그 한계 앞에서 자동화가 어디까지 할 수 있고 어디부터는 사람이 나서야 하는지 운영 문서에 숨김없이 못 박아야 한다.

## 40.2 deploy 과정은 effect protocol의 일부다

무중단 롤링 업데이트(`rolling update`)는 얼핏 새 파드에 초록불(`ready`)이 들어오면 옛 파드를 차례로 내리는 단순 인프라 교체처럼 보이지만, 에이전트 런타임 안에는 지금 한창 날아가고 있는 논리 호출(`in-flight logical call`)들이 살아 숨 쉬고 있다. 준비 완료 검사가 그저 “웹 서버 포트가 열렸다”만 확인하고 트래픽을 받아들이면, 새 버전 코드가 옛 버전이 남긴 상태 스키마나 수신자 계약을 읽지 못해 복구가 먹통이 될 수 있다. 반대로 옛 버전 파드를 너무 오랫동안 살려 두면 이미 철회된 옛 정책과 옛 도구 스키마가 계속 바깥 세상에 효과를 찍어 내는 위험이 생긴다.

|단계|controller의 의무|worker의 의무|receiver의 의무|
|---|---|---|---|
|preflight|schema·policy·credential compatibility|새 work claim 금지 전 준비|versioned request 수용성 확인|
|ready|새 revision을 traffic에 포함|current contract로 claim|idempotency schema 유지|
|drain|old intake 닫기|claim 금지·inflight record|기존 key lookup 유지|
|deadline|orphan 목록 생성|cancel signal 기록|cancel과 abort 구분|
|reconcile|new owner가 unknown sweep|same logical identity 사용|receipt 또는 no-apply 답변|

쿠버네티스 컨트롤러의 내부 작업 대기열 역시 종료 시점에 유입구를 먼저 닫고 작업자가 하던 일을 마칠 때까지 기다린다. 하지만 플랫폼이 제공하는 우아한 종료(`graceful shutdown`) 설정 하나만으로 외부 효과의 무결성이 저절로 얻어지지는 않는다. 종료 예고 신호조차 받지 못하고 즉사하는 강제 종료(`SIGKILL`), 물리 서버 다운, 네트워크 단절을 반드시 별도 고장으로 다루어야 한다.

### Kubernetes manifest가 확인하는 범위와 확인하지 못하는 범위

35장에서도 살펴본 이 책의 최소 쿠버네티스 매니페스트는 디플로이먼트의 무중단 교체(`maxUnavailable: 0`, `maxSurge: 1`), 최소 준비 대기 시간, 30초의 종료 유예 시간(`terminationGracePeriodSeconds: 30`), TCP 프로브, 종료 전(`preStop`) 훅, 2개의 복제본과 최소 1개 유지(`minAvailable: 1`) `PDB`를 선언한다. 이 설정들은 새 파드가 준비된 뒤에야 옛 파드를 줄이는 쿠버네티스 객체 수준의 배포 약속을 정확히 표현한다. 하지만 실험용으로 묶인 가벼운 HTTP 컨테이너의 `preStop` 스크립트는 훅이 걸리는 자리만 보여 줄 뿐, 실제 에이전트의 신규 수락 차단이나 미결 `Prepared` 기록 플러시까지 대신 구현해 놓은 것은 아니다.

```bash
npm run verify:kubernetes-lab
```

위 정적 검증 명령은 클러스터를 띄우지 않고 셀렉터 일치, `PDB`, 서비스, 네트워크 정책, 최소 권한 RBAC, 할당량, 프로브, 롤링 업데이트 조건과 의도적 불량 오버레이 거절 여부를 로컬에서 깐깐하게 점검한다. 실제 일회용 `kind`나 시험 클러스터 배포는 35장의 안전 경계 안에서만 수행하며, 그때도 `rollout status` 통과 문구를 영수증 대조 성공 증거로 삼지 않는다.

## 40.3 실습 환경을 고정한다

이 절부터 등장하는 `recovery-lab` 명령줄 예시 역시 실제 배포 파이프라인에 옮겨 심을 계약을 보여 주는 **설명용 명령**이며, 추락 창문과 영수증 사후 조건의 실제 코드 검증은 맨 앞에서 돌린 파이썬 통합 회귀 테스트가 담당한다. 여기서는 일회용 수신자와 구버전(버전 A) 및 신버전(버전 B) 작업자가 교대하는 장면을 설계한다. A와 B는 똑같은 논리 호출·중복 방지 스키마를 공유하며, 신버전 B는 구버전 A가 쓰러지며 남긴 `Prepared` 기록을 이어받아 완벽히 대조 복구할 수 있어야 한다. 시작 전에 컨테이너 이미지 해시, 정책 버전, 수신자 스키마 버전을 먼저 기록해 고정한다.

```bash
export LAB_DIR="$(mktemp -d ./recovery-lab.XXXXXX)"
recovery-lab init --dir "$LAB_DIR" --worker-version A --receiver-version 1
recovery-lab doctor --dir "$LAB_DIR" --json | jq .
recovery-lab deploy --dir "$LAB_DIR" --version A
```

이 단계의 판정 기준은 점검 명령(`doctor`)이 초록불을 띄웠다는 한 줄이 아니다. 구버전 작업자 A가 수신자 버전 1, 정책 버전, 현재 상태 스키마를 명시적으로 보고해야 하며, 무엇보다 **수신자의 중복 방지 테이블이 프로세스 재시작과 서버 재부팅 뒤에도 디스크에 그대로 살아남아야 한다.** 메모리 딕셔너리(`memory-only map`)로 대충 만든 중복 제거기는 파드가 재시작되는 순간 기억을 잃고 두 번째 중복 실행을 허락해 버리므로 이 실습의 수신자 자격이 없다.

## 40.4 fault injection A: apply 뒤 강제 종료

고정된 중복 방지 열쇠(`key-1`)를 단 외부 효과를 발사하고, 수신자 반영 직후 실험용 작업자 프로세스만 정밀 타격해 강제 종료한다(실제 운영 서비스나 남의 작업자를 건드리지 않는다).

```bash
recovery-lab start --dir "$LAB_DIR" --run-id recover-1 --logical-call-id call-1 \
  --idempotency-key key-1 --failpoint after-receiver-apply || true
recovery-lab inspect --dir "$LAB_DIR" --run-id recover-1 --json | jq .
recovery-lab receipt --dir "$LAB_DIR" --key key-1 --json | jq .
```

합격 기준은 로컬 실행 상태가 `Unknown`으로 남고, 수신자 쪽은 `apply_count = 1`과 영구 영수증을 보유한 상태다. 운영체제 종료 코드 `exit 137`(`SIGKILL`)이나 파드 재시작 횟수 증가는 고장이 났다는 경보 신호일 뿐 최종 결과가 아니다. 만약 이 상태에서 자동 재시도기가 눈치 없이 새로운 열쇠(`key-2`)를 만들어 다시 쏘면 테스트는 즉시 불합격 처리되어야 한다.

## 40.5 fault injection B: version A에서 B로 drain

이제 미결 기록이 남은 상태에서 구버전 A를 내리고 신버전 B로 무중단 교대(`drain`)를 실행해 본다.

```bash
recovery-lab deploy --dir "$LAB_DIR" --version B --strategy rolling
recovery-lab drain --dir "$LAB_DIR" --version A --deadline-seconds 5
recovery-lab reconcile --dir "$LAB_DIR" --worker-version B
recovery-lab audit --dir "$LAB_DIR" --json | jq .
```

통과해야 할 다섯 가지 판정 기준은 다음과 같다.

1. 신버전 B가 계약 검사를 마치고 완전히 준비(`ready`)되기 전에는 구버전 A의 유입구를 성급히 닫지 않는다.
2. 배수(`drain`)가 시작된 직후부터 구버전 A가 새로 집어 든 작업 건수는 정확히 `0`이다.
3. A가 남기고 떠난 `Unknown` 기록을 신버전 B가 이어받아 기존과 **똑같은 열쇠**로 수신자에 조회한다.
4. B는 수신자에서 기존 영수증을 확인하자마자 로컬 원장 기록만 `Committed`로 보정하고, 수신자에 새 반영을 절대 보내지 않는다.
5. 만약 사전 점검에서 B가 A의 미결 스키마를 읽지 못하는 호환성 불일치가 발견되면, “일단 띄워 보자”며 밀어붙이지 않고 사전 검사(`preflight`) 단계에서 배포를 즉시 멈춘다.

### fault injection C: receiver lookup도 실패한다

설상가상으로 수신자의 영수증 조회 주소마저 일시 장애로 끊긴 상태에서 대조 복구를 돌려 본다. 이때 내려야 할 유일하게 올바른 판정은 `Failed`로의 포기가 아니라 **`Unknown` 상태의 끈질긴 유지**다. 운영자는 재조회 간격(`backoff`), 마감 시한, 담당자 호출 대기열을 조정할 수는 있어도, 확인되지 않은 외부 효과를 “안 일어났다”고 선언할 권한은 없다. 이때 재조회 스케줄러 역시 대기열을 무한정 부풀리지 않도록 시도 횟수 상한과 무작위 흔들림(`jitter`)을 갖추어야 한다.

|상태|자동 조치|금지 조치|escalation 조건|
|---|---|---|---|
|Prepared|lookup 시작|새 key apply|deadline 경과|
|Unknown + receipt|commit reconcile|duplicate execute|없음|
|Unknown + no reply|backoff lookup|abort 단정|retry budget 소진|
|Unknown + no-apply proof|same-key retry 가능|다른 effect 생성|business invariant 불명|

## 40.6 cleanup과 운영 packet

실습을 닫기 전에 최종 영수증, 배포 버전 이력, 고아 작업 목록, 대조 시도 내역을 파일로 내보내 보관한다. 실전에서는 이 묶음이 롤백 여부를 결정하는 핵심 근거 자료가 된다. 내보내기가 확인된 뒤에야 일회용 실험 폴더를 삭제한다.

```bash
recovery-lab export --dir "$LAB_DIR" --out "$LAB_DIR/recovery-evidence.json"
jq '{deployments,orphans,receipts}' "$LAB_DIR/recovery-evidence.json"
rm -rf "$LAB_DIR"
```

당직 운영 패킷에는 영향받은 논리 호출 목록, 확인된 영수증, 아직 남은 `Unknown` 건수, 수신자 조회 API 생존 여부, 배포 버전, 정책 변경 여부가 빠짐없이 담겨야 한다. 일반 텍스트 로그에 찍힌 `"success"` 단어 하나를 보고서 결론으로 올리지 않는다.

## 40.7 체크리스트와 비보장

- [ ] 작업자 프로세스 종료, 취소 요청, 시간 초과, 수신자 명시적 중단을 서로 다른 이벤트로 구분해 적는가?
- [ ] 수신자의 중복 방지 상태가 작업자 수명과 무관하게 디스크에 영구 보존되는가?
- [ ] 대조 복구기가 고정된 옛 열쇠를 그대로 조회하며 중복 반영을 일으키지 않는가?
- [ ] 구버전·신버전 스키마 호환성이 파드 트래픽 유입(`readiness`) 전에 먼저 검사되는가?
- [ ] 배수(`drain`) 시작 뒤 신규 수락이 0으로 막히고 미결 고아 작업이 명시적으로 기록되는가?
- [ ] 수신자 조회마저 실패했을 때 `Unknown`을 멋대로 성공이나 취소로 둔갑시키지 않는가?

이 실습은 수신자가 정직하게 영수증을 지키고 디스크에 영구 저장한다는 전제 위에서 추락 창문을 다룬다. 다중 저장소 분산 트랜잭션, 원자적 롤백, 여러 외부 서비스에 걸친 사가(`saga`) 보상, 리전 전체 재해 복구, 서로 다른 주문 번호로 같은 청구서를 결제하는 업무 수준의 중복 탐지는 별도 설계로 풀어야 한다. 어디서든 “정확히 한 번(`exactly once`)”이라는 무거운 말을 쓰려면, **어느 수신자의 어떤 열쇠 이름공간 안에서 어떤 저장소 파괴 장애를 제외하고 성립하는 말인지** 적용 범위를 반드시 함께 한정해야 한다.

## 40.8 recovery queue를 운영하는 법

`Unknown`은 대시보드에서 보기에 찜찜한 상태라 개발자들이 유혹에 못 이겨 일정 시간이 지나면 자동으로 `Failed`로 쓸어 버리곤 한다. 하지만 복구 대기열(`recovery queue`)이야말로 시스템이 **모르는 것을 아는 체하지 않도록 지켜 주는 최후의 안전벨트**다. 대기열의 각 항목에는 다음 조회 예정 시각(`next_lookup_at`), 누적 조회 횟수, `logical_call_id`, `idempotency_key`, 수신자 주소 버전, 최종 시한, 그리고 수습 책임자가 적혀 있어야 한다. 이 대기열은 단순한 주기 실행(`cron`) 잡이 아니라 수신자의 권위 있는 대답을 끝까지 받아 내기 위한 정식 업무 원장이다.

|조건|다음 행동|기록할 증거|금지|
|---|---|---|---|
|receipt 확인|local commit reconcile|receipt ID와 lookup time|새 apply|
|명시적 no-apply|same-key retry 검토|receiver signed/authoritative reply|blind retry|
|lookup timeout|bounded backoff|network/provider disposition|abort 단정|
|budget 소진|human escalation|run·policy·effect context|Unknown 삭제|

복구 작업자가 동시에 쏘는 조회 동시성 역시 테넌트별·수신자별로 상한을 걸어야 한다. 대형 네트워크 장애가 막 복구된 직후 쌓여 있던 수천 건의 `Unknown` 항목이 일제히 수신자 조회 API로 몰려들면, 복구기가 겨우 살아난 수신자 서버를 다시 눕혀 버리는 2차 장애를 일으킨다. 또한 재조회 추적 스팬이 쏟아져 모니터링 서버가 먼저 터지지 않도록, 시계열 지표 라벨에는 개별 열쇠 대신 대기열 체류 시간 분포와 사유별 건수만 집계해 올린다.

## 40.9 schema migration의 역호환성

롤링 배포 도중 가장 위험한 지뢰는 새로 컴파일한 코드 바이너리가 아니라 **디스크에 이미 적혀 있는 옛 기록의 데이터 형식(`schema`)**이다. 새로 뜬 버전 B 작업자가 구버전 A가 남긴 `Prepared` 이벤트를 읽지 못해 구문 오류를 뱉으면 추락 직후의 복구 사슬 자체가 끊어진다. 따라서 스키마 변경 계획에는 읽기 코드가 옛 형식을 함께 이해하는 과도기 기간, 쓰기 코드가 새 필수 필드를 찍기 시작하는 시점, 수신자가 구형·신형 지문을 비교하는 규칙이 명확히 적혀 있어야 한다.

```mermaid
flowchart LR
 A[writer version A: schema 1] --> S[durable run ledger]
 B[reader version B: schema 1 plus 2] --> S
 B --> R[receiver accepts stable key format]
 S --> Q[reconcile unknown records]
 Q --> E[receipt or escalation]
```

가장 안전하고 검증된 배포 순서는 언제나 **`읽기 먼저 확장(reader-first) → 쓰기 전환(writer-second) → 옛 코드 정리(cleanup-last)`**의 3단계다.
1. 먼저 옛 스키마 1과 새 스키마 2를 둘 다 읽을 줄 아는 버전 B를 배포한다.
2. 클러스터의 모든 파드가 B로 올라간 뒤에야 스키마 2로 기록하는 새 쓰기 스위치를 켠다.
3. 마지막으로 스키마 1 시절의 미결 기록들이 보존·복구 기한을 완전히 다 넘긴 뒤에야 스키마 1 읽기 코드를 걷어 낸다.

이 3단계 원칙은 데이터베이스 컬럼 추가에만 쓰이는 것이 아니다. 도구 인자 해시 방식, 정책 버전 필드, 추적 연결 필드 역시 복구기가 읽어야 하는 똑같은 영구 계약이다.

### migration fault injection

실험용 원장에 구형 스키마 1 형식의 `Prepared` 기록을 하나 심어 둔 다음 신버전 B 배포를 시도해 본다. 만약 B가 이 옛 기록을 해독하지 못한다면 배포 판정 기준은 단순 에러 로그가 아니라 `recovery_compatibility_failed`(복구 호환성 실패)에 의한 **즉각적인 배포 중단**이어야 한다. 호환성이 깨진 줄도 모르고 구버전 A 파드들을 다 죽여 버리면 남은 `Unknown` 작업들은 아무도 읽을 수 없는 영구 미아가 되기 때문이다.

```bash
recovery-lab seed-old-record --dir "$LAB_DIR" --schema 1 --key legacy-key
recovery-lab deploy --dir "$LAB_DIR" --version B --require-recovery-compatibility || true
recovery-lab audit --dir "$LAB_DIR" --json | jq '.compatibility'
```

## 40.10 rollback도 reconciliation을 필요로 한다

새 버전에 문제가 생겨 구버전으로 되돌리는 **롤백(`rollback`)은 실행 코드를 어제 버전으로 무르는 일이지, 바깥 세상의 시간을 어제로 되감는 타임머신이 아니다.** 신버전 B가 잠깐 떠 있는 몇 분 동안 만들어 놓은 새 상태 버전이나 수신자 영수증을 되돌아간 구버전 A가 읽지 못할 수도 있다. 따라서 배포 계획서 안의 롤백 절차에는 A가 B의 기록을 읽을 수 있는지, 못 읽는다면 복구 전용 작업자만이라도 B로 남겨 둘 것인지, 진행 중이던 작업들을 어느 버전에서 배수(`drain`)시킬 것인지가 미리 적혀 있어야 한다. 터미널에 `kubectl rollout undo` 한 줄을 쳤다고 해서 이미 바깥으로 날아간 외부 효과의 의미까지 얌전히 되돌아갔다고 믿어서는 안 된다.

## 40.11 실행 가능한 회귀 명령을 사후조건까지 읽는다

다시 한 번 저장소 루트에서 통합 검증 명령을 돌려 그 안의 단언문(`assertion`)들을 세밀하게 해부해 보자.

```bash
python3 research/agents/fixtures/run_volume3_labs.py
```

이 실행 래퍼는 영구 수신자 추락·재시작, 외부 효과 관문, 다중 에이전트 조정 예산, 배포 운영 계약을 고정된 테스트 목록으로 한 번에 검증한다. 화면에 찍힌 `20 passed`라는 초록 글씨는 출발점일 뿐이다. 각 테스트 계열이 현장의 어느 사고를 막아 세우고 있는지 아래 표로 짝지어 읽어야 내 것이 된다.

| assertion 계열 | 주입 | 확인하는 durable postcondition |
|---|---|---|
| crash before commit | child 종료 | restart 직후 apply count 0 |
| crash after commit | response 전 종료 | receipt와 apply count 1 |
| duplicate retry | 같은 key 재전송 | count가 계속 1 |
| policy revoke | effect 직전 revision 변경 | receiver 시작 전 거절 |
| telemetry loss | exporter event drop | receipt와 verdict 유지 |
| correlated agents | 같은 evidence 공유 | 독립 evidence로 중복 계산 금지 |

테스트 도중 라이브러리 지원 중단 경고(`deprecation warning`)가 찍히더라도 단순 경고와 실제 단언문 실패를 명확히 가려 읽고, 러너 종료 코드·실패 개수·경고 종류·소요 시간을 검증 기록지에 함께 남긴다.

### 직접 구현할 때의 최소 receiver

사내 시스템에 직접 영구 수신자 테이블을 빚을 때 참고할 가장 단단한 최소 SQL 뼈대는 다음과 같다.

```sql
CREATE TABLE effects (
  tenant TEXT NOT NULL,
  effect_key TEXT NOT NULL,
  action_digest TEXT NOT NULL,
  highest_fence INTEGER NOT NULL,
  apply_count INTEGER NOT NULL CHECK (apply_count = 1),
  receipt_id TEXT NOT NULL,
  committed_at TEXT NOT NULL,
  PRIMARY KEY (tenant, effect_key)
);
```

복합 기본 키가 `(tenant, effect_key)`로 묶여 있고 `apply_count = 1` 제약이 걸려 있는 점을 눈여겨보자. `INSERT ... ON CONFLICT` 구문으로 요청을 받을 때, 이미 같은 열쇠가 들어 있는데 저장된 `action_digest`와 지금 들어온 지문이 다르면 옛 영수증을 내주지 않고 **열쇠 충돌(`KeyCollision`)** 오류로 즉시 거절한다. 열쇠와 지문이 둘 다 일치할 때만 기존 영수증을 그대로 돌려준다. 만약 이 트랜잭션 안에서 실제 업무 데이터 변경과 영수증 기록을 한 덩어리로 커밋할 수 없는 외부 구조라면, 어디까지가 원자성 경계인지 반드시 문서에 밝혀 적는다.

```python
def reconcile(prepared):
    receipt = receiver.lookup(prepared.tenant, prepared.effect_key)
    if receipt and receipt.action_digest == prepared.action_digest:
        ledger.commit(prepared.logical_call_id, receipt)
        return "Committed"
    if receipt:
        return "KeyCollision"
    if receiver.proves_not_applied(prepared.effect_key):
        return "RetryableSameKey"
    return "Unknown"
```

조회 결과 `404 Not Found`가 돌아왔을 때 그것이 “확실히 한 번도 반영된 적 없음(`proves_not_applied`)”을 뜻하는지, 아니면 “보관 기간이 지나 영수증이 지워졌음”을 뜻하는지 계약으로 정해 두지 않았다면 안전하게 맨 마지막 줄인 `Unknown`으로 빠지게 두어야 한다.

### rolling deploy에서 schema compatibility 검사

```mermaid
sequenceDiagram
  participant C as Controller
  participant B as New worker B
  participant S as State store
  participant A as Old worker A
  C->>B: start in preflight mode
  B->>S: read oldest supported Prepared record
  alt decode and reconcile supported
    B-->>C: compatibility ready
    C->>A: close intake and drain
  else incompatible
    B-->>C: recovery_compatibility_failed
    C-->>A: keep recovery owner, stop rollout
  end
```

파드의 준비 완료 프로브(`readiness probe`)가 텅 빈 새 테이블만 한 번 읽어 보고 통과를 외쳐서는 안 된다. 배포 교체 도중 실제로 마주칠 수 있는 가장 오래된 버전의 미결 레코드, 구형 중복 방지 해시 버전, 옛 정책 필드를 고정 표본(`fixture`)으로 넣어 실제로 해독이 되는지 확인한 뒤에야 트래픽 문을 연다. 쓰기 형식 전환은 모든 읽기 파드가 새 필드를 이해한 뒤에 켜고, 옛 필수 필드 삭제는 구형 쓰기 파드가 완전히 사라지고 보관 기한까지 다 지난 맨 마지막에 수행한다.

### 실제 장애 명령의 안전 경계

고장 주입 스크립트에서 프로세스 강제 종료를 자동화할 때는 대상 `PID`가 진짜 우리가 띄운 실험용 자식 프로세스가 맞는지 부모 `PID`와 실행 파일 경로까지 이중으로 검증한 뒤 종료 신호를 보낸다. 임시 디렉터리 역시 생성 직후 정규 경로가 저장소 폴더 안쪽인지 확인한다. 네트워크 차단 규칙을 걸 때도 적용 전 규칙 목록을 먼저 저장해 두고 실험이 만든 바로 그 규칙만 정확히 걷어 낸다. 뒷정리가 끝난 뒤에는 포트 바인딩 재시도와 프로세스 수거 대기를 통해 살아남은 잔존 프로세스가 `0`임을 끝까지 확인한다.

쿠버네티스 매니페스트의 의도적 불량 오버레이(`intentional-defect`) 역시 똑같은 안전 철학을 따른다. 셀렉터와 파드 라벨 불일치는 오직 로컬 정적 검증기로만 잡아내며 실제 클러스터에 배포하지 않는다. 이 음성 대조군 통과는 배포 API 계약의 한 조항을 확인한 것일 뿐 CNI 네트워크 격리나 이미지 다운로드, 파드 스케줄링, 우아한 종료, 수신자 조회를 대신 증명하지 않는다.

### lab 판정 체크리스트

- [ ] 고장 주입 명령의 비정상 종료 코드와 실제 수신자 사후 상태를 혼동하지 않고 분리해 읽었는가?
- [ ] 모든 추락 창문마다 로컬 원장 상태와 수신자 `apply_count`를 한 쌍으로 함께 대조하는가?
- [ ] 재시작한 복구기가 기존과 똑같은 효과 열쇠와 테넌트 좌표를 끝까지 유지하는가?
- [ ] 신버전 B가 구버전 A의 가장 오래된 미결 스키마를 오류 없이 읽어 내는가?
- [ ] 구버전 A로 긴급 롤백한 뒤에도 신버전 B가 찍어 둔 영수증을 조회할 길이 열려 있는가?
- [ ] 관측 전송기를 끊어 놓은 실험에서도 수신자의 최종 진실값이 흔들림 없이 유지되는가?
- [ ] 청소 전 증거 내보내기(`export`)와 청소 후 잔존 프로세스 `0`을 둘 다 확인했는가?

이 골든 실습이 남기는 최종 보물은 “테스트 통과” 로그 한 줄이 아니라 `(준비 기록, 수신자 영수증, 대조 판정, 뒷정리 증명)` 네 조각의 증거 묶음이다. 이 네 조각만 손에 쥐고 있으면 어떤 새로운 에이전트 런타임으로 이사를 가더라도 똑같은 추락 경계를 흔들림 없이 비교하고 검증할 수 있다.

### 실패를 읽는 예

만약 실험 결과에서 `apply_count = 2`라는 중복 사고가 터졌다면 성급히 테스트의 재시도 횟수 옵션부터 건드리지 말고 두 행의 효과 열쇠와 작업 지문을 나란히 펼쳐 비교하자. 두 행의 열쇠 자체가 서로 다르다면 상위 논리 신분증 전파가 끊어진 버그이고, 열쇠는 똑같은데 두 번 반영되었다면 수신자의 트랜잭션 원자성이 깨진 버그다. 반대로 수신자 영수증은 딱 한 장인데 우리 쪽 로컬 원장에 `Committed`가 두 번 찍혔다면 상태 합산기(`reducer`)의 중복 이벤트 제거 버그다. 겉으로 보기엔 다 같은 ‘중복’이지만 고쳐야 할 부품 주인이 완전히 다르다.

`Unknown`이 해소되지 않고 계속 쌓일 때는 수신자 조회 주소 장애, 보관 기한 만료로 지워진 영수증, 테넌트 범위 불일치, 스키마 해독 실패 네 가지를 순서대로 발라낸다. 조회가 성공하기 전까지는 절대 눈감고 재시도하지 않는다. 결국 사람이 직접 결단을 내려야 하는 수습 대기열로 넘어갈 때는 작업 대상, 최대 예상 손실액, 보상 취소 가능 여부, 최종 승인권자를 한 묶음으로 채워 올린다.

지속적 통합(`CI`) 파이프라인에서는 매 커밋마다 수초 만에 끝나는 결정론적 논리 시계 테스트를 돌리고, 실제 자식 프로세스 강제 종료와 재시작을 동반하는 무거운 시험은 매일 밤 야간 배치로 돌리는 이원화 전략이 실용적이다. 두 시험의 합격 불변식은 똑같아야 하지만 증거의 물리적 등급은 다르므로, 가벼운 시뮬레이션 통과를 실제 프로세스 추락 검증 완료로 부풀려 표기하지 않는다.

|rollback 질문|필요한 답|
|---|---|
|A가 B record를 읽는가?|reader compatibility test|
|B가 만든 receipt를 A가 resolve하는가?|stable receipt schema|
|drain deadline 뒤에는 누가 sweep하는가?|named recovery worker revision|
|policy가 되돌아갔는가?|separate policy revision audit|
|tool receiver가 되돌아갔는가?|receiver contract check|

위 다섯 질문은 긴급 롤백의 발목을 잡아 늦추려는 서류 절차가 아니다. 이미 바깥 세상으로 날아가 버린 외부 효과 가운데 코드 롤백으로 되돌릴 수 있는 것과 절대 되돌릴 수 없는 것을 1분 안에 갈라내어, 당황하지 않고 가장 빠르고 안전한 수습책을 고르게 해 주는 실전 나침반이다.

## 원전 바로가기

- [Temporal worker graceful shutdown](https://github.com/temporalio/sdk-go/blob/213f751d5117fd5621ef6dd55a21b78d605c9696/internal/internal_worker_base.go#L899-L929)
- [Kubernetes rollout reconciliation](https://github.com/kubernetes/kubernetes/blob/98e9da3000734733127c8ac3bdb77b42ad61c31b/pkg/controller/deployment/deployment_controller.go#L572-L659)
- [Pi agent loop의 event-to-state path](https://github.com/badlogic/pi-mono/blob/853a80d26c90a14c1886f0ebb8ffaae133ca2185/packages/agent/src/agent-loop.ts#L156-L273)
