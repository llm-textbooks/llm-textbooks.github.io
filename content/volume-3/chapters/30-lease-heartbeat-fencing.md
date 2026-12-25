# 30장. 살아 있다는 신호와 쓸 권한은 다르다: lease, heartbeat, fencing

> **이 장의 킥** — 작업자가 보내는 생존 맥박(`heartbeat`)은 참고용 힌트일 뿐 쓰기 자격증이 아니다. 임대권(`lease`)이 넘어갈 때마다 1씩 커지는 울타리 번호표(`fencing token`)를 최종 수신자가 문전에서 대조해야만, 잠깐 멈췄다 되살아난 옛 작업자의 뒤늦은 덮어쓰기를 완벽히 차단할 수 있다.
>
> - **왜 읽는가:** 가비지 컬렉션 정지(`GC pause`)나 일시적 네트워크 지연 뒤에 옛 작업자와 새 복구 작업자가 동시에 같은 외부 자원을 고쳐 쓰며 데이터를 망가뜨리는 유령 작업자(`zombie worker`) 사고를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 장기 실행 에이전트나 백그라운드 하위 에이전트의 작업 소유권 교대, 임대 유효 시간(`TTL`) 산정, 수신자 쪽 번호표 검문 로직을 구현할 때 정독한다 · **건너뛰어도 될 때** — 임대권과 울타리 토큰 검문을 이미 갖추었고 시스템 전반에 고장을 일부러 주입해 복구 불변식을 시험하는 방법이 궁금하다면 [31장](./31-fault-injection-recovery.md)으로 넘어가도 좋다.

여러 대의 서버에서 나뉘어 돌아가는 에이전트 시스템에서 가장 위험한 착각은 “작업자가 아직 살아 있으니 계속 데이터를 쓰게 두자”는 생각이다. 작업자가 살아 움직인다는 것은 우리의 **관측**일 뿐이고, 실제로 데이터를 고쳐 쓸 자격이 있다는 것은 시스템 전체가 합의한 **현재의 권한**이다. 작업자가 1초 전에 생존 맥박(`heartbeat`)을 보냈다고 해서 지금 이 순간에도 네트워크가 온전하다는 뜻은 아니며, 예전에 한 번 임대권(`lease`)을 따냈다고 해서 임대 시간이 끝난 뒤에 도착한 그 작업자의 쓰기 요청까지 수신자(`receiver`)가 받아 주어야 한다는 뜻도 아니다.

유료 주차장 차단기에 비유하면 단번에 이해할 수 있다. 운전자가 차 안에서 “저 아직 여기 있어요”라고 비상등을 깜빡이는 신호가 **맥박(`heartbeat`)**이고, 오후 3시까지 그 주차 칸을 빌려 쓰기로 한 시간 약속이 **임대권(`lease`)**이며, 새 운전자에게 자리를 넘겨줄 때마다 1세대, 2세대, 3세대로 숫자를 하나씩 키워 찍어 주는 출입 번호표가 **울타리 토큰(`fencing token`)**이다. 앞선 1세대 운전자가 지하 터널에서 통신이 끊겨 임대 시간이 끝난 뒤, 뒤늦게 차단기 앞에 나타나 문을 열려 해도 차단기(수신자)가 “지금은 2세대 번호표 차례인데 당신 표는 1세대라 무효입니다”라고 거절하기 때문에 충돌 사고가 원천 차단된다. 한 문장으로 압축하면 이렇다. **맥박(`heartbeat`)은 참고용 힌트이고, 울타리 토큰(`fencing token`)은 수신자가 문전에서 대조하는 세대 번호다.**

에이전트 런타임에서는 계획기(`planner`), 도구 실행 작업자(`tool worker`), 장애 복구 작업자(`recovery worker`)가 하나의 논리 작업을 바통 터치하듯 이어받을 수 있다. 따라서 작업자 번호(`workerId`), 시도 번호(`attemptId`), 논리 호출 번호(`logicalCallId`), 효과 번호(`effectId`), 임대 토큰(`leaseToken`)을 대충 하나의 식별자로 합쳐 써서는 안 된다. 같은 사용자의 재시도라도 매번 새로운 시도(`attempt`)이고, 한 번의 시도가 여러 외부 효과를 낳을 수도 있으며, 오직 가장 최근에 임대권을 발급받은 소유자만이 현재 유효한 세대 토큰을 쥔다.

|값|답하는 질문|재시도에서의 취급|receiver가 믿어도 되는가|
|---|---|---|---|
|`logicalCallId`|사용자가 의도한 논리 작업은 무엇인가|유지|중복 탐지의 후보|
|`attemptId`|이번 실행 시도는 어느 것인가|새로 생성|아니오; 실패와 효과를 묶는 관측값|
|`holderId`|누가 lease를 들고 있다고 주장하는가|바뀔 수 있음|아니오; 이름은 권한이 아니다|
|`leaseExpiry`|원장이 계산한 만료 시점은 언제인가|renew 때 이동|단독으로는 부족|
|`fencingToken`|현재 소유권 세대는 몇 번째인가|새 acquire마다 증가|예; 비교 가능한 receiver 계약이 있을 때|
|`receiptId`|receiver가 어떤 효과를 durable하게 인정했는가|효과마다 고유|예; receipt의 신뢰 경계 안에서|

```mermaid
sequenceDiagram
  participant A as worker-A, token 1
  participant L as durable lease ledger
  participant B as worker-B, token 2
  participant X as effect receiver
  A->>L: acquire(logicalCallId)
  L-->>A: token=1, expiry=5
  Note over A: process is SIGKILLed
  Note over L: logical tick moves to 6
  B->>L: acquire(logicalCallId)
  L-->>B: token=2, expiry=11
  B->>X: write(effect, token=2)
  X-->>B: durable receipt
  A->>X: delayed write(effect, token=1)
  X-->>A: reject stale fence
```

## 30.1 왜 heartbeat만으로는 충분하지 않은가

맥박(`heartbeat`)은 대개 “가장 마지막으로 목격된 진행 신호”를 실어 나른다. [Temporal Go SDK의 worker 코드](https://github.com/temporalio/sdk-go/blob/213f751d5117fd5621ef6dd55a21b78d605c9696/internal/worker.go#L442-L450)를 보면 작업자가 맥박 패킷에 자원 상태 정보를 담아 보내는 구조를 확인할 수 있다. 하지만 이 코드 어디에도 맥박이 곧 외부 효과의 완료 영수증(`commit receipt`)이라는 뜻은 없다. 맥박 패킷이 무사히 도착한 바로 다음 0.01초 뒤에 수신자로 향하던 실제 작업 패킷이 유실될 수도 있고, 반대로 맥박이 잠시 끊겼더라도 작업자가 죽은 게 아니라 메모리 가비지 컬렉션 정지(`GC pause`)나 운영체제 스케줄러 지연, 일시적 네트워크 정체로 잠깐 숨을 멈춘 것일 수도 있다.

여기서 두 주체의 시선을 명확히 갈라놓아야 한다.

* 중앙 조정자(`coordinator`)는 마지막 목격 시각(`lastSeen`)을 보고 “이제 새 작업자에게 소유권을 넘겨줄지”를 결정한다.
* 외부 효과 수신자(`effect receiver`)는 날아온 쓰기 요청을 보고 “이 요청이 지금 유효한 최신 소유자 세대의 것인지”를 판별한다.

첫 번째 결정만 있고 두 번째 문지기 검사가 빠져 있으면, 잠깐 얼어붙어 있던 옛 작업자가 깨어난 뒤 뒤늦게 보낸 쓰기 패킷이 새 작업자의 결과를 그대로 덮어쓰는 참사가 벌어진다. 임대 시간 만료는 어디까지나 호출자 동네의 약속일 뿐, 이미 인터넷 회선을 타고 날아가 버린 네트워크 요청을 타임머신으로 따라가 취소시키지 못하기 때문이다. 요청 헤더에 울타리 토큰을 담아 보내더라도 수신자 서버가 자신의 영구 저장소에 적힌 최신 번호와 실제로 크기를 비교하지 않는다면 그 토큰은 아무 힘 없는 장식품에 불과하다.

```text
if request.token < receiver.currentToken(logicalCallId):
    reject(STALE_FENCE)
elif request.idempotencyKey already has durable receipt:
    return receipt
else:
    apply_once(); persist(receipt, token); return receipt
```

위 다섯 줄의 의사코드 역시 일련번호 하나만 붙이면 무조건 정확히 한 번 실행이 완성된다는 요술 지팡이가 아니다. 수신자가 실제 업무 반영(`apply_once`)과 영수증 및 토큰 저장(`persist`)을 어떻게 쪼개지지 않는 한 덩어리로 묶어 내느냐가 별도의 핵심 계약이다. 로컬 데이터베이스 트랜잭션, 발신함(`outbox`), 외부 서비스의 중복 방지 API처럼 수신자가 실제로 보장하는 원자성의 범위를 문서에 정확히 적어 두어야 한다. 그렇지 않으면 “울타리 토큰을 도입했다”는 말은 수많은 쓰기 경주 가운데 딱 한 종류만 막았다는 뜻에 그친다.

## 30.2 실제 SIGKILL 반례: 멈춤은 실패 판정이 아니다

이 책의 검증 실험(`fixture`)은 한 컴퓨터 안에서 서로 다른 자식 프로세스들이 하나의 SQLite WAL 임대 원장을 함께 열도록 구성되어 있다. 먼저 작업자 A(`worker-A`)가 1세대 토큰(`token 1`)을 원장에서 정식으로 발급받은 직후 실제 운영체제의 강제 종료 신호(`SIGKILL`)를 맞고 즉사한다. 이어서 실험의 논리 시계 눈금(`logical clock`)을 만료 시점 너머인 `6`으로 전진시키면, 대기하던 작업자 B(`worker-B`)가 새로운 2세대 토큰(`token 2`)을 발급받아 수신자에 쓰기를 성공시킨다. 마지막으로 네트워크 어딘가에 떠돌던 옛 1세대 토큰의 지연 쓰기 요청이 뒤늦게 수신자에 도착하지만, 수신자는 현재 세대(`2`)보다 낮다는 이유로 단호히 문전박대한다. 이 실험은 프로세스 사망, 영구 원장, 세대 토큰 증가, 철 지난 쓰기 거절이 맞물리는 인과 순서를 실제로 측정해 증명한다.

여기서 실험 결과를 읽을 때 절대 헷갈리면 안 되는 점이 있다. 이 실험의 `0 → 6 → 12` 눈금은 초시계로 잰 실제 시간(`wall clock`)이 아니므로 “6밀리초 만에 장애 복구(`failover`)가 끝났다”고 읽으면 완전히 틀린다. 이 숫자는 보드게임에서 차례를 한 턴씩 넘기듯 테스트 코드가 인위적으로 전진시킨 **논리 눈금(`logical tick`)**이다. 테스트 서버의 CPU 부하, 인터넷 시간 동기화(`NTP`) 흔들림, 커널 스케줄러 지연이 만료 순서 검증을 어지럽히지 못하도록 시간을 통제한 설계다. 따라서 표에 적힌 `tick` 숫자를 실제 응답 지연 시간이나 `p99`, 쿠버네티스 Lease 유지 시간으로 치환해 읽지 않는다.

|사건|로컬 worker가 아는 것|원장이 아는 것|허용되는 다음 행동|
|---|---|---|---|
|acquire 직후 SIGKILL|없음|token 1, receipt 없음|`unknown`으로 남기고 reconcile|
|expiry 뒤 B acquire|A는 죽었음|token 2가 current|B만 새 write를 제안|
|A의 지연 write|A는 예전 권한을 믿음|current token=2|receiver가 거절|
|B receipt 뒤 B 종료|로컬 cache는 사라질 수 있음|receipt 존재|retry는 receipt를 반환|
|receipt 관측 전 재시도|성공/실패 불명|조회 필요|새 key가 아니라 같은 logical call 조회|

표의 첫 줄에 나오는 `unknown`(미확정)은 대충 얼버무린 오류 메시지가 아니다. 수신자가 요청을 반영하기 직전에 작업자가 죽은 경우와, 반영은 다 끝났는데 영수증을 돌려받기 직전에 작업자가 죽은 경우가 바깥에서는 똑같은 침묵으로 보이기 때문에 생기는 **정직한 정보 부족 상태**다. 이 상태를 성급히 `failed`(실패)로 깎아내리면 중복 실행을 부르고, `succeeded`(성공)로 부풀리면 실제 누락된 작업을 감추게 된다. 복구기는 반드시 원장의 공식 신분증을 들고 수신자를 직접 조회한 뒤에야 이 상태를 바꾼다.

## 30.3 lease와 cancellation을 섞지 말 것

임대권(`lease`)이 만료되었다는 것은 “앞으로 옛 세대 번호표를 들고 오는 쓰기 요청은 거절하겠다”고 세대가 교체되었다는 뜻이다. 반면 취소(`cancellation`)는 호출자가 더 이상 결과를 기다리지 않거나 상대방에게 작업 중단을 요청했다는 뜻이다. 두 개념은 완전히 독립된 축이다. [Temporal의 worker stop 경로](https://github.com/temporalio/sdk-go/blob/213f751d5117fd5621ef6dd55a21b78d605c9696/internal/internal_worker_base.go#L899-L929) 코드처럼 새 작업 유입구를 닫고 내부 실행 문맥을 취소하는 깔끔한 종료 절차를 갖추었더라도, 네트워크 너머의 원격 서비스가 이미 시작해 버린 일을 멈췄다는 확인 영수증은 별도로 받아 내야 한다.

아래 상태 전이도를 운영 지침서(`runbook`)에 걸어 두면, 당직 담당자가 시간 초과(`timeout`) 알람을 보자마자 성공이나 실패 중 하나로 성급히 단정 짓는 실수를 크게 줄일 수 있다.

```mermaid
stateDiagram-v2
  [*] --> Held: acquire(token n)
  Held --> Renewed: heartbeat + durable renew
  Held --> Suspect: heartbeat missing
  Suspect --> Replaced: expiry + acquire(token n+1)
  Held --> Unknown: crash / response lost
  Renewed --> Unknown: crash / response lost
  Replaced --> Rejected: old token writes
  Unknown --> Committed: authoritative receipt found
  Unknown --> Retryable: receipt absent and receiver contract permits replay
  Retryable --> Held: acquire newer token
```

맥박이 잠시 끊긴 의심 상태(`Suspect`) 역시 최종 종료 상태가 아니다. 맥박이 조금 늦었다고 해서 덜컥 두 명의 소유자를 동시에 인정해 버리는 사고를 막으려면, 새 임대권을 따내는 `acquire` 연산 자체가 단 하나의 권위 있는 원장에서 줄 세워 처리(`serializable`)되어야 한다. 만약 원장 자체가 네트워크 단절로 쪼개질 수 있는 다중 리더 분산 데이터베이스라면 단일 파일 SQLite 실험의 결론을 그대로 옮겨 쓸 수 없다. 그때는 정족수 합의(`quorum`), 리더 선출, 시계 오차, 읽기·쓰기 정족수, 저장소 복제 지연을 별도로 시험해야 한다.

## 30.4 코드 설계: lease를 모델 호출 바깥에 둔다

거대언어모델(LLM)에게 “내가 아직 이 작업의 적법한 소유자인가?”를 스스로 판단하게 맡겨서는 절대 안 된다. 모델 추론은 수초씩 걸릴 만큼 느리고 확률적이며, 모델이 읽고 있는 문맥 자체가 이미 몇 초 전의 낡은 정보일 수 있기 때문이다. 임대권 획득(`acquire`), 갱신(`renew`), 울타리 번호 비교(`fence compare`)는 100% 결정론적으로 움직이는 제어 평면(`control plane`) 코드 바깥에 둔다. 모델은 계획(`Plan`)만 제안하고, 정책 엔진이 작업 지문(`ActionDigest`)을 확정하며, 실행기가 현재 유효한 울타리 토큰을 찍어 수신자로 보낸다.

```text
Plan -> policy(actionDigest, revision)
     -> lease ledger(acquire / renew)
     -> executor(effect, idempotencyKey, fence)
     -> receiver(compare fence, persist receipt)
     -> reconciler(receipt query, disposition update)
```

이렇게 역할을 갈라놓으면 모델이 실수로 똑같은 도구 호출을 두 번 뱉어 내는 문제와 작업자 간 소유권 다툼을 한꺼번에 깔끔하게 제어할 수 있다. 같은 논리 작업(`logicalCallId`) 안에서도 실행 인자가 바뀌면 새로운 작업 지문과 새 승인이 필요하다. 반대로 똑같은 작업인데 재시도 번호(`attempt`)가 바뀌었다는 이유로 중복 방지 열쇠(`idempotencyKey`)까지 새로 발급해 버리면 중복 방지막이 무력화된다. 거꾸로 서로 다른 여러 도구 호출에 똑같은 열쇠 하나를 돌려 쓰면 두 번째 정당한 작업까지 중복으로 오인되어 무시된다. 열쇠 하나의 유효 범위는 언제나 **“논리적 외부 효과 딱 하나”**여야 한다.

## 30.5 실습: 세 가지 실패를 주입하라

실습의 진짜 목표는 우리가 짠 임대권 코드를 덮어놓고 믿는 것이 아니라, 정확히 어디까지 막아 주고 어디부터는 못 막아 주는지 보장 경계를 눈으로 확인하는 데 있다.

1. 임대권 획득(`acquire`) 직후 작업자를 강제 종료한다. 원장이 발급된 토큰 번호를 잃지 않고 보존하는지, 결과를 미확정(`unknown`)으로 정직하게 남기는지 확인한다.
2. 논리 시계 눈금을 만료 시점 뒤로 옮기고 새 작업자에게 임대권을 내준다. 세대 토큰 번호가 1 증가하고 옛 소유자의 뒤늦은 연장(`renew`) 요청이 거절되는지 확인한다.
3. 옛 토큰 번호를 달고 온 쓰기 요청을 수신자에 밀어 넣는다. 호출자 쪽 로그가 아니라 **수신자의 영구 저장소 비교 로직**이 이를 문전에서 거절하는지 확인한다.
4. 수신자가 실제 반영을 마친 직후 영수증이 돌아오기 전에 프로세스를 죽인다. 뒤이은 재시도가 새 쓰기를 저지르지 않고 같은 열쇠로 영수증 조회를 먼저 수행하는지 확인한다.
5. 새 소유자의 임대 연장까지 마친 뒤 다시 복구를 돌린다. 3세대 토큰의 재시도와 영수증 대조가 예전 1세대 시절의 `unknown` 기록을 오직 `committed`로만 안전하게 수렴시키는지 확인한다.

실습 결과 보고서에 실제 소요 나노초(`actual_elapsed_ns`) 같은 측정값이 찍혀 있더라도, 그것은 로컬 파이썬 테스트 프로세스가 도는 데 걸린 부수적인 시간일 뿐이다. 이 숫자를 실제 운영 환경의 임대 유효 시간(`TTL`), 외부 서버 지연 시간, 서비스 수준 목표(`SLO`), 장애 복구 시간의 근거로 삼아서는 안 된다. 실제 운영 벤치마크를 재려면 물리 시계, 호스트 부하, 네트워크 고장 모델, 다중 저장소 복제본, 수신자 지표, 버린 표본 개수까지 별도로 갖추어 측정해야 한다.

## 30.6 운영 체크리스트와 비보장

|질문|통과 기준|실패하면 생기는 일|
|---|---|---|
|receiver가 token을 비교하는가|현재 token보다 작은 write 거절|stale owner가 늦게 overwrite|
|renew는 durable한가|restart 뒤 expiry와 token 재구성 가능|메모리 owner가 재등장|
|receipt는 effect와 원자적으로 연결되는가|same key query가 stable receipt 반환|timeout 뒤 이중 실행 또는 누락|
|clock의 owner가 명확한가|test tick과 production clock을 구분|TTL 수치를 성능 주장으로 오독|
|reconcile는 authoritative state를 읽는가|trace만으로 success를 만들지 않음|관측 누락이 effect 누락으로 둔갑|

이 장의 실험이 보장하지 못하는 범위(`비보장`)도 투명하게 밝혀 둔다. 한 대의 컴퓨터 안에서 돌린 SQLite와 리눅스 `SIGKILL` 실험은 여러 대륙에 걸친 네트워크 단절(`multi-region partition`), 두 리더가 서로 자기가 진짜라고 우기는 뇌 분리 현상(`split brain`), 쿠버네티스 Lease API의 세부 동작, Temporal 서버 내부의 태스크 소유권, 외부 SaaS의 취소 처리, 복제 데이터베이스의 리더 교체까지 검증해 주지 않는다.

[Kubernetes Deployment controller의 reconciliation 경로](https://github.com/kubernetes/kubernetes/blob/98e9da3000734733127c8ac3bdb77b42ad61c31b/pkg/controller/deployment/deployment_controller.go#L479-L519) 코드는 복구 루프가 어떻게 권위 있는 원본 상태를 매번 다시 읽어들이는지 보여 주는 좋은 참고 사례지만, 이 장에서 다룬 수신자 울타리 검문(`receiver fence`)의 직접적인 구현 증거는 아니다. 이 경계를 엄격히 그어 두어야 “작업자가 중간에 죽어도 절대 중복 실행하지 않는다”는 강력한 문장이 공허한 구호가 아니라 실제로 검증 가능한 공학적 약속이 된다.

## 30.7 heartbeat 운영 규칙: 건강 신호를 권한으로 승격하지 않는다

맥박(`heartbeat`) 수신기는 소유권을 심판하는 법정이 아니라 “방금 신호가 보였다”는 관측 사실만 적는 기록계여야 한다. `last_seen_at`(마지막 목격 시각)이 갱신되었다는 이유만으로 임대 기한을 자동 연장해 주거나 쓰기를 통과시키면, 제어 평면의 단순 건강 신호가 수신자의 엄격한 권한 검문을 우회하는 뒷문이 된다. 반대로 맥박이 딱 한 번 늦게 왔다고 해서 성급하게 기존 소유자의 자격을 박탈해 버리면, 잠깐의 메모리 정리(`GC pause`)나 네트워크 딸꾹질 때마다 두 명의 소유자가 동시에 생겨난다. 안전한 교대 순서는 언제나 **`의심(suspect) 기록 → 영구 임대 원장 만료 확인 → 새로운 세대 번호(generation) 발급 → 수신자가 옛 번호표 거절`**의 네 계단을 밟아야 한다. 이 가운데 어느 한 계단도 “프로세스가 아직 살아 있는 것 같다”는 어림짐작으로 건너뛸 수 없다.

## 30.8 replica partition에서 lease 직관이 깨지는 지점

데이터를 여러 벌 복제해 나누어 가지는 분산 저장소에서는 우리의 소박한 직관이 쉽게 깨진다. 실제로 세 개의 프로세스로 구성된 복제형 벡터 저장소에서 한 노드(`peer`)를 나머지 두 노드와 양방향 통신 단절(`partition`)시켜 보았다. 고립된 소수파 노드에 느슨한 일관성(`low consistency`)으로 읽기를 요청하자 성공 응답이 돌아왔지만, 전원 확인 읽기(`all read`)와 강한 일관성 쓰기(`strong write`)는 즉시 실패했다. 반면 서로 연결된 다수파 두 노드에서는 강한 쓰기가 정상 성공했고, 단절된 통신을 복구하자 세 노드가 보여 주는 데이터 집합이 다시 하나로 모였다(`수렴`). 물론 이 한 번의 실험을 “어떤 네트워크 단절에서도 다수결 정족수(`quorum`)만 있으면 무조건 안전하다”로 과장해서는 안 된다. 다만 **내 눈에 맥박이 살아 보이는 노드라고 해서 적법한 쓰기 권한까지 쥐고 있는 것은 아님**을 선명하게 보여 준다.

실제로 Qdrant v1.19.0의 [strong ordering 경로](https://github.com/qdrant/qdrant/blob/74f3e85b9473c62560006c043e13737ce6b48412/lib/collection/src/shards/replica_set/update.rs#L210-L228) 소스를 열어 보면 강한 순서 보장을 위해 리더 노드를 거치는 갱신 경로를 택한다. 따라서 운영자는 단순히 HTTP 응답 코드가 200인지 500인지만 적을 것이 아니라, 요청에 지정한 순서 보장 옵션(`ordering`), 일관성 수준(`consistency`), 응답한 노드, 세대 번호, 그리고 장애 복구 뒤 최종 사후 상태(`postcondition`)를 함께 남겨야 한다.

$$
\operatorname{MayWrite}(w)=
(now < leaseUntil_w)\land(token_w=token_{current})\land(gen_w=gen_{current})
$$

작업자 $w$가 쓰기를 허락받을 조건($\operatorname{MayWrite}$)은 임대 기한 안쪽이면서, 동시에 토큰과 세대 번호가 모두 수신자가 아는 현재 최신 값과 일치하는 것이다. 수신자가 뒤의 두 조건을 확인하지 않으면, 멈췄다가 뒤늦게 깨어난 옛 작업자가 새 소유자의 작업 결과를 덮어쓸 수 있다. 눈여겨볼 점은 이 판정식 어디에도 ‘맥박이 얼마나 최근에 왔는가(`heartbeat freshness`)’라는 항은 들어가지 않는다는 사실이다.

```mermaid
stateDiagram-v2
  [*] --> Active: lease + token g7
  Active --> Suspect: heartbeat 지연
  Suspect --> Fenced: generation g8 발급
  Fenced --> Rejected: old g7 write
  Fenced --> Reconcile: receiver postcondition 조회
  Reconcile --> [*]: ownership 확정
```

### 장애 주입 판정표

| 주입 | 성공 판정 | 실패 판정 |
|---|---|---|
| worker SIGKILL | lease 만료 뒤 새 owner만 write | old token write 수용 |
| heartbeat loss | 불필요한 duplicate ownership 없음 | heartbeat만으로 즉시 takeover |
| network partition | minority의 stale write가 fence됨 | 복구 뒤 old generation overwrite |
| lease renewal 지연 | 실행 취소와 effect 상태를 별도 판정 | cancellation을 rollback으로 간주 |

그렇다고 맥박 신호가 쓸모없다는 뜻은 결코 아니다. 오래 걸리는 도구의 진행률 파악, 먹통이 된 작업자 조기 탐지, 전체 처리 용량 추산, 버려진 고아 작업 청소 후보를 찾는 데 맥박은 아주 요긴하다. 다만 맥박 이벤트에는 **맥박으로 확실히 알게 된 사실과 맥박만으로는 추측하지 않은 사실**을 구분해 적는다. 예를 들어 마지막 맥박 시각(`lastHeartbeatAt`), 진행 요약 지문, 작업자가 들고 있던 토큰 번호, 소프트웨어 버전, 자원 등급은 당당히 기록할 수 있다. 하지만 수신자 영수증을 직접 확인하지도 않은 채 맥박 패킷 안에 `effectCommitted=true`(외부 반영 완료)라는 필드를 만들어 넣어서는 안 된다.

|heartbeat 상태|control plane의 행동|receiver의 행동|운영자에게 보일 문장|
|---|---|---|---|
|정상 수신|renew를 시도할 수 있음|현재 fence만 accept|최근 신호가 관측됨|
|지연|suspect로 분류, 새 acquire 준비|기존 token을 자동 폐기하지 않음|지연 원인은 미상|
|만료|새 holder에게 다음 token 발급 가능|더 낮은 token 거절|소유권 세대가 바뀜|
|worker 종료|ledger/receipt reconcile|이미 도착한 packet은 token으로 판정|process 종료가 effect 결과는 아님|

임대 연장 요청(`renew request`) 자체도 경주 현상을 겪는다. 옛 소유자가 만료 0.1초 전에 보낸 연장 패킷이 네트워크를 빙글빙글 돌다가 새 소유자가 이미 임명된 뒤에 도착할 수 있다. 임대 원장은 만료 시각뿐 아니라 현재 세대 토큰 번호를 함께 대조해, 이미 다음 세대가 열린 뒤에 도착한 옛 연장 요청을 단호히 거절해야 한다. 단순히 ‘누가 보낸 맥박 타임스탬프 숫자가 더 큰가’만 비교해서는 세대 역전을 막을 수 없다. 타임스탬프는 서로 조금씩 어긋난 각 서버의 로컬 시계에서 찍힌 값일 수 있고, 패킷 도착 순서가 곧 소유권 순서를 뜻하지도 않기 때문이다.

또한 임대권(`lease`)은 **일이 앞으로 나아간다는 진행 보장(`liveness`)**이 아니다. 최신 토큰을 쥔 정당한 작업자가 외부 모델 서버의 응답을 기다리며 하염없이 멈춰 서(`hang`) 있을 수도 있고, 수신자 서버 자체가 다운되어 있을 수도 있다. 임대권과 울타리 토큰은 오직 ‘철 지난 옛 작업자의 덮어쓰기를 막는 안전장치(`safety`)’일 뿐이다. 작업이 멈추지 않고 끝까지 완수되게 하려면 시간 초과, 재시도 예산, 배압 제어, 사람 호출, 다중 노드 생존 증명을 따로 설계해야 한다. 안전성(`safety`)과 진행성(`liveness`) 두 마리 토끼를 임대 시간(`TTL`) 숫자 하나만 조절해서 잡으려 들면 둘 다 놓치게 된다.

## 30.9 lease를 시간표가 아니라 순서 대수로 읽는다

임대 기록 하나를 네 칸짜리 묶음 $L=(r,o,e,f)$로 적어 보자. $r$은 보호할 대상 자원, $o$는 현재 소유자 이름, $e$는 만료 시각, 그리고 $f$는 1씩 단조 증가하는 울타리 토큰이다. 새 임대 획득(`acquire`)이 성공하려면 원장이 보고 있는 현재 기록 $L_c$가 이미 만료되었거나(`expired(Lc)`) 요청자가 기존 소유자와 동일(`same_owner(Lc)`)해야 하며, 새로 발급되는 토큰 $f'$은 언제나 기존 토큰보다 커야($f'>f_c$) 한다. 여기서 핵심은 시계 바늘보다 **토큰 숫자의 대소 순서**다. 작업자들의 시계가 제각각 조금씩 틀어져 있어도 수신자는 오직 정수 크기 하나만 비교해 철 지난 쓰기를 정확히 걸러 낼 수 있다.

$$
Accept(write)=authenticated(owner)\land f_{request}\ge f_{receiver}\land revision_{expected}=revision_{current}
$$

수신자가 쓰기를 받아들이는 식에서 등호가 포함된 크거나 같음($\ge$)을 쓰는 이유가 있다. 현재 정당한 소유자가 응답 유실 때문에 **같은 세대 토큰을 들고 안전하게 재시도(`idempotent retry`)**할 수 있게 열어 주기 위해서다. 단, 수신자가 효과 열쇠(`effect key`) 기반 중복 제거를 함께 수행하지 않으면 같은 토큰을 단 서로 다른 쓰기들이 중복 반영될 수 있으므로 주의해야 한다. 반대로 무조건 큰 토큰($>$)만 받도록 짜 버리면 응답 패킷 하나만 유실되어도 정당한 재전송까지 거절당한다. 울타리 토큰(`fencing`)과 중복 방지(`idempotency`)는 이처럼 서로 다른 두 축을 맡아 맞물려 돌아간다.

```text
transaction acquire(resource, owner):
    current = SELECT ... FOR UPDATE
    if current.not_expired and current.owner != owner:
        return BUSY(current.expiry)
    next = current.fence + 1
    UPDATE lease SET owner=owner, fence=next, expiry=now+ttl
    return Lease(owner, next, expiry)

receiver apply(effect_key, fence, expected_revision, payload):
    BEGIN
    row = lock_receiver_target()
    reject if fence < row.highest_fence
    reject if expected_revision != row.revision
    return old receipt if effect_key already exists
    apply payload; persist receipt; advance highest_fence
    COMMIT
```

위 두 트랜잭션이 서로 다른 데이터베이스에서 돌아간다면 둘 사이는 쪼개질 수 있는 별개의 작업이다. 원장에서 임대권을 따낸 직후 수신자를 부르기 전에 작업자가 죽을 수도 있고, 수신자에 반영은 끝났는데 원장에 완료 표시를 적기 전에 죽을 수도 있다. 좋은 설계는 이 틈새가 없다고 눈을 감는 대신 영수증 조회 절차로 빈틈을 안전하게 꿰맨다.

### 갱신 경쟁의 여섯 경우

| 경우 | ledger 판정 | receiver 판정 | 운영 해석 |
|---|---|---|---|
| 만료 전 같은 owner 갱신 | expiry 연장 | token 유지 가능 | 정상 진행 |
| 만료 뒤 old owner 갱신 도착 | 거절 | old token 거절 | packet 지연 |
| 새 owner acquire 뒤 old write | 이미 새 token | stale fence | 안전한 차단 |
| 새 owner가 apply 전 죽음 | lease만 존재 | effect 없음 | 만료 뒤 재할당 |
| old owner apply 후 응답 유실 | local unknown | receipt 존재 | 조회 후 commit 복원 |
| ledger partition | 둘이 owner라고 믿을 수 있음 | 높은 token만 수용 | receiver fence가 최후 방어선 |

표의 맨 마지막 줄을 보자. 설령 임대 원장 쪽에 장애가 나 두 작업자가 각자 자기가 주인이라고 착각하더라도, 수신자가 ‘가장 높게 본 울타리 번호(`highest_fence`)’보다 낮은 요청을 쳐내면 최후의 데이터 무결성은 지켜진다. 앞서 살펴본 Qdrant v1.19.0의 강한 순서 갱신 역시 리더 경로를 통해 순서를 줄 세운다([고정 소스](https://github.com/qdrant/qdrant/blob/74f3e85b9473c62560006c043e13737ce6b48412/lib/collection/src/shards/replica_set/update.rs#L210-L228)). 세 노드 격리 실험에서 소수파의 강한 쓰기가 거절되고 다수파의 강한 쓰기만 통과된 것은 위 순서 대수의 보편적 수학 증명이라기보다, 리더 도달 가능성과 API 사후 상태를 확인한 구체적 관측 사례다. 따라서 애플리케이션 층의 임대 토큰과 벡터 DB 내부의 정렬 옵션을 똑같은 것이라고 혼동해서는 안 된다.

### TTL을 정하는 식과 함정

임대 유효 시간(`TTL`)은 대략 다음 부등식을 만족하도록 잡는다.

$$
T_{lease}>T_{renew,p99}+T_{pause,p99}+T_{network,p99}+margin
$$

연장 요청 지연, 프로세스 일시 정지(`GC pause`), 네트워크 왕복 지연의 상위 99% 꼬리값(`p99`)을 모두 더한 것보다 여유분(`margin`)만큼 더 길어야 한다. 유효 시간을 너무 짧게 잡으면 멀쩡히 일하던 작업자가 억울하게 쫓겨나는 일이 반복되고, 너무 길게 잡으면 진짜로 죽은 작업자의 자리를 회수하기까지 복구 시간(`RTO`)이 한없이 늘어진다. 이때 절대 평소 평균 지연 시간을 대입하지 말고 가비지 컬렉션 멈춤, 이벤트 루프 정체, 디스크 쓰기 꼬리 지연, 시계 오차까지 반영한 백분위수(`percentile`)를 넣어야 한다. 또한 수백 대의 작업자가 정확히 임대 시간 절반이 되는 똑같은 초에 우르르 연장 요청을 보내는 갱신 폭풍(`renewal storm`)을 막으려면 약간의 무작위 시간 흔들림(`jitter`)을 섞어 주어야 한다.

```mermaid
flowchart TD
  H[heartbeat 지연] --> O{ledger owner와 token 조회}
  O -->|현재 token, 만료 전| W[기다리며 관측 강화]
  O -->|만료| A[CAS acquire 새 token]
  A --> R{receiver highest fence}
  R -->|새 token 수용| N[new owner 진행]
  R -->|더 높은 token 존재| X[split ownership incident]
  O -->|ledger 조회 불가| U[unknown: takeover 금지 또는 제한 모드]
```

### 구현 리뷰 질문

설계 검토 회의에서 아래 일곱 가지 질문을 하나씩 던져 보자.

- 임대 획득(`acquire`)과 연장(`renew`)이 똑같은 조건부 원자 연산(`compare-and-swap`)을 거치는가?
- 울타리 토큰이 스케줄러 로그에만 찍히고 끝나는 것이 아니라, 데이터를 바꾸는 모든 최종 수신자(`mutation receiver`)까지 실제로 전달되어 비교되는가?
- 수신자가 지금까지 본 가장 높은 토큰 번호와 효과 영수증을 영구 저장소에 함께 보관하는가?
- 취소 신호가 나간 뒤 뒤늦게 실행되는 콜백 함수도 예외 없이 토큰 검문을 거치는가?
- 가벼운 읽기 전용 조사 작업과 되돌릴 수 없는 외부 쓰기 작업에 똑같은 임대 시간과 회수 정책을 일괄 적용하고 있지 않은가?
- 토큰 숫자 넘침(`overflow`), 옛날 백업 스냅샷으로의 복원, 데이터베이스 장애 조치(`failover`) 뒤에도 토큰이 거꾸로 줄어들지 않는지(단조 증가성) 시험했는가?
- 임대권을 잃은 사건을 작업 실패(`Failed`)로 뭉개지 않고 소유권 상실(`ownership loss`)로 따로 적은 뒤 실제 외부 효과 상태를 별도로 대조하는가?

이 질문들 가운데 하나라도 대답이 비어 있다면 “맥박 검사가 돌고 있으니 안전하다”고 말할 수 없다. 맥박은 조사할 의심 후보를 알려 주고, 임대권은 현재 주인을 정하며, 울타리 토큰은 수신자 문전에서 옛 쓰기를 막고, 영수증은 이미 일어난 외부 변화를 증명한다.

운영 대시보드의 지표 역시 이 네 가지 책임을 섞지 않고 나란히 보여 주어야 한다. `heartbeat_age_seconds`는 작업자 생존 관측을, `lease_expiry_seconds`와 `fence_rejection_total`은 소유권 교대와 방어를, `receipt_lookup_outcome`은 외부 효과 대조 결과를 나타낸다. 경보 규칙도 맥박 지연 하나만 보고 즉시 소유권을 빼앗지 말고, 원장 확인 → 토큰 증가 → 수신자의 옛 토큰 거절 확인을 차례로 요구해야 한다. 정기 복구 훈련에서는 일부러 옛 작업자를 늦게 깨워 새 세대 토큰 이후에 날아간 옛 쓰기가 수신자에서 실제로 거절되는지까지 눈으로 확인한다. 이 마지막 반례 시험이 빠져 있으면 원장 테이블에서 숫자만 올라갈 뿐 수신자 문은 여전히 활짝 열려 있을 수 있다. 뒤편에서 조용히 도는 하위 에이전트(`subagent`) 역시 똑같은 규칙의 지배를 받는다. 부모 세션이 닫힌 뒤에도 혼자 살아남아 돌아가는 자식 에이전트는 임대권과 맥박 계약이 없으면 클라우드 요금만 태우는 미아가 된다. 그 고아 작업 마감 시한과 비용 정산 계약은 [44장](./44-subagents-goals.md)에서 자세히 이어받는다.
