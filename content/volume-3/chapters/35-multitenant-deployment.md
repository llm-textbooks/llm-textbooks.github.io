# 35장. 여러 tenant를 한 클러스터에 올릴 때 지켜야 할 경계

> **이 장의 킥** — 쿠버네티스 파드(`Pod`)를 나누거나 요청에 `tenant_id` 문자열을 붙였다고 고객사 격리가 완성되지는 않는다. 인증·연산·데이터·네트워크·외부 효과 다섯 층위의 모든 열쇠에 테넌트 좌표와 정책 세대 번호(`policy generation`)를 끝까지 새겨 넣어야, 옆집의 병렬 폭주나 철 지난 캐시가 우리 집 데이터를 침범하지 못한다.
>
> - **왜 읽는가:** 한 고객사의 추측 분기가 공유 검증기를 독점해 다른 고객사 요청을 굶기거나(`noisy neighbor`), 공유 벡터 색인과 프리픽스 캐시에서 철회된 옛 권한의 문서가 새어 나오는 멀티테넌트 보안·성능 사고를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — 하나의 클러스터에 여러 고객사나 사업부를 수용할 때 쿠버네티스 격리 계약, 세대 번호 기반 검색 필터, 배포 교체(`drain`) 시 미확정 효과 처리, 테넌트별 조향 프로필(`livectl`) 격리가 필요할 때 정독한다 · **건너뛰어도 될 때** — 멀티테넌트 배포 경계가 이미 서 있고 실제 장애 현장에서 최초 계약 위반을 역추적하는 당직 운영 절차가 급하다면 [36장](./36-operations-playbook.md)으로 넘어가도 좋다.

멀티 에이전트 서비스를 여러 고객사(`tenant`)에게 함께 제공할 때 가장 위험한 착각은 “컨테이너 파드(`Pod`)나 네임스페이스를 나누었으니 고객사 격리도 끝났다”고 믿는 일이다. 한 아파트 건물에 여러 세대가 모여 살 때 현관문 도어락(`API key`)만 달아 두었다고 완벽히 분리되지 않는 것과 같다. 한 세대가 수돗물을 끝까지 틀어 옆집 물이 안 나오는 배관 독점, 공용 우편함에서 남의 편지가 섞이는 혼선, 이사 나간 옛 세입자의 열쇠가 아직 맞는 사고는 각각 다른 자물쇠와 밸브로 막아야 한다. 쿠버네티스 네임스페이스, API 키, 벡터 검색 필터, 작업 대기열, 분산 추적은 모두 서로 다른 층위의 경계이며 어느 하나가 나머지를 자동으로 대신해 주지 않는다. 이 장의 목표는 복잡한 배포 설정 파일을 통째로 외우는 데 있지 않다. 요청이 클러스터 입구(`ingress`)로 들어와 최종 수신자 영수증(`receiver receipt`)에 닿기까지, **누가 무엇을 읽고 얼마만큼의 자원을 쓰며 어디에 외부 효과를 남길 수 있는지** 단계마다 독립적으로 검문하는 법을 익히는 데 있다.

> **실습 상태 — 정적 검증 완료, cluster 미실행.** 저장소의 `labs/volume-3/kubernetes`에는 로컬 `kind`나 격리된 시험용 네임스페이스에 적용할 수 있는 Kustomize 매니페스트 묶음이 들어 있다. `ServiceAccount`/RBAC, `ResourceQuota`, 기본 차단(`default-deny`) `NetworkPolicy`, `Service`, 무중단 롤링 업데이트 `Deployment`, 준비 상태(`readiness`) 및 종료 전(`preStop`) 훅, `PodDisruptionBudget`(`PDB`)을 모두 포함한다. 다만 본 검증 환경에서는 실제 쿠버네티스 클러스터나 네트워크 플러그인(CNI), 외부 수신자를 띄우지 않았으므로 실시간 패킷 차단이나 파드 퇴거(`drain`), 런타임 복구 보장은 주장하지 않는다.

## 35.1 tenant는 문자열이 아니라 권한 있는 실행 좌표다

요청 데이터 안에 `tenant_id="acme"`라는 문자열 한 줄이 들어 있다고 해서 저절로 격리가 생기지 않는다. 그 문자열이 언어 모델 프롬프트, 작업자 대기열, 검색 필터, 도구 인증서, 감사 장부를 거치면서 부품마다 제멋대로 해석되거나 슬그머니 빠질 수 있기 때문이다. 안전한 멀티테넌트 설계는 요청이 입구를 통과하는 첫 순간에 아래 여섯 가지 신분 좌표를 한 묶음으로 단단히 고정하고, 뒤따르는 어떤 내부 부품도 이를 임의로 고쳐 해석하지 못하게 잠근다.

|좌표|질문|바뀌어도 되는가|주된 실패|
|---|---|---|---|
|principal|누구의 자격으로 요청했는가|재인증 때만|사용자와 service account 혼동|
|tenant|어느 데이터·예산·정책 영역인가|실행 중 불가|헤더 신뢰, cross-tenant cache|
|run id|어느 논리 실행인가|불가|재시도마다 새 실행으로 분열|
|policy revision|어느 규칙으로 허용됐는가|재승인 때만|과거 allow 재사용|
|budget lease|얼마나 예약했는가|명시적 갱신만|동시 예약 초과|
|effect scope|어느 receiver·대상·인수인가|digest 변경 시 새 승인|넓은 위임|

```mermaid
flowchart LR
  I[Ingress: authenticated principal] --> A[Admission: tenant / quota / policy]
  A --> Q[Per-tenant fair queue]
  Q --> R[AgentRun worker]
  R --> X[Scoped retrieval]
  R --> T[Capability-limited tool]
  T --> D[Receiver + idempotency ledger]
  A --> O[Audit authority ledger]
  R --> M[Metrics / traces]
  M -. observation only .-> O
```

위 도식에서 감사 권한 원장(`Audit authority ledger`)과 일반 관측 지표(`Metrics / traces`)를 일부러 갈라놓은 이유를 눈여겨보자. 추적 로그에 `tenant=acme`라는 꼬리표가 찍혔다고 해서 최종 수신자가 진짜 `acme` 전용 권한으로 실행했다는 보장은 안 된다. 반대로 수신자 쪽에 정식 영수증이 발급되어 남아 있다면 추적 전송기가 과부하로 스팬을 흘렸더라도 권위 있는 완료 증거는 흔들림 없이 살아남는다. 관측은 상황 설명을 거들고, 영수증과 감사 원장은 실제 상태 변경을 심판한다.

쿠버네티스의 `Deployment` 컨트롤러 코드 역시 파드를 자기 소유로 채택하기 전에 로컬 캐시의 이름표만 믿지 않고 원본 객체와 고유 식별자(`UID`)를 다시 대조한다. 삭제 후 같은 이름으로 재생성된 파드나 낡은 캐시 때문에 엉뚱한 파드를 건드리지 않기 위해서다. 에이전트 서비스도 마찬가지다. 대기열에서 잠시 잠자던 `tenant_id` 작업을 꺼내 실행하기 직전에는 호출 주체, 테넌트, 최신 정책 버전, 작업 지문을 반드시 다시 대조해야 한다.

## 35.2 격리는 다섯 개의 서로 다른 문제다

|층|보호하려는 것|필수 계약|흔한 오판|
|---|---|---|---|
|인증·인가|호출 주체와 resource|짧은 수명의 audience-bound credential|API key만 tenant 경계라고 생각|
|계산|CPU/GPU·동시성·queue slot|tenant별 admission·fairness·deadline|평균 QPS가 같으면 공정하다고 판단|
|데이터|prompt, memory, vector, artifact|query universe를 먼저 scope|global top-k 후 filter|
|네트워크|tool egress·metadata·control plane|allow-list와 workload identity|namespace가 egress도 막는다고 가정|
|효과|결제·배포·메일·DB write|capability, approval, idempotency, receipt|tool success text를 commit으로 간주|

그중에서도 연산(계산) 격리는 단순 단일 추론 서빙과 양상이 사뭇 다르다. 긴 호흡의 `AgentRun`은 단발 질문과 달리 수차례의 모델 호출, 문서 검색, 사람 승인 대기, 외부 도구 실행을 오간다. 단순히 모델 토큰 수만 세어 할당량을 매기면, 느린 외부 도구의 응답을 기다리는 수십 초 동안 작업자 슬롯을 꽉 붙들고 놓아주지 않는 점유 시간을 놓치게 된다. 따라서 진입 허가(`admission`) 단계에는 예상 모델 토큰 수, 최대 도구 호출 횟수, 마감 시한, 동시성 등급, 테넌트 잔여 크레딧이 함께 들어가야 한다. 사전 예상치는 언제든 빗나갈 수 있으므로 이 예약(`reservation`)은 최종 확정 요금서가 아니라 도중 폭주를 끊어 내는 상한선과 안전 브레이크 역할을 맡는다.

테넌트 간 공정성은 평온한 평균 지연 시간이 아니라 상위 꼬리 지연(`tail`)과 거절 사유에서 민낯이 드러난다. 고객사 A가 띄운 스무 갈래의 병렬 추측 분기가 공용 검증기 슬롯을 꽉 채우는 바람에 고객사 B의 짧은 읽기 요청이 줄에 갇혀 버렸다면, 설령 B의 에러율이 0%라도 격리는 이미 실패한 것이다. 대기열 대기 시간을 테넌트·우선순위·단계별로 쪼개어 감시하고, 외부 공급자의 `429` 한도 초과와 우리 관문의 공정 배분 거절을 똑같은 오류 칸에 섞지 않는다.

### tenant마다 모델의 성향이 다르면

자체 GPU 서버에서 모델을 직접 서빙하면서 고객사마다 맞춤형 **조향 프로필**(요청마다 모델 내부 층의 출구값에 특정 방향 벡터를 더해 말투나 안전 규칙 성향을 조절하는 설정)을 운영하는 경우를 보자. 이때는 위 표의 인증·데이터·효과 세 층위에 꼭 챙겨야 할 새로운 격리 과제가 생긴다. 조향 프로필은 모델 답변의 행동을 바꾸는 **권한**이자, 동시에 추론 서버의 프리픽스 KV 캐시에 물리적 흔적을 남기는 **데이터**이기 때문이다.

- **프로필을 고르는 권한.** 지금 들어온 요청에 어느 프로필을 입힐지는 반드시 앞단 게이트웨이가 검증된 테넌트 신분증을 보고 결정해야 한다. 공개 도구 `livectl`은 요청 본문의 `lc_profile` 필드로 프로필을 지정하게 되어 있다([README L217-L219](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/README.md#L217-L219)). 만약 앞단 게이트웨이가 외부 사용자가 적어 보낸 이 필드를 깨끗이 지우거나 인증된 테넌트 값으로 덮어쓰지 않으면, 고객사 A가 요청 본문에 슬쩍 고객사 B의 전용 프로필 이름을 적어 보내 남의 성향 설정을 훔쳐 쓸 수 있다.
- **프로필을 바꾸는 권한.** 프로필을 새로 등록·교체·삭제하거나 지금 생성 중인 요청에 실시간으로 개입하는 `/livectl/*` 제어 주소에는 자체 인증 장치가 없다([README L442](https://github.com/ziozzang/livectl/blob/e695b735c178cfb699b22fac8f5daeb0923b6641/README.md#L442)). 게다가 일반 추론 요청(`/v1/...`)과 똑같은 네트워크 포트에 함께 열리므로 쿠버네티스의 포트 단위 `NetworkPolicy`만으로는 일반 요청과 관리자 제어 명령을 가려 막을 수 없다. 반드시 앞단 리버스 프록시에서 URL 경로별로 `/livectl/*`을 원천 차단하고, 관리자 인증을 통과한 내부 제어 호출만 들여보내며, 누가 어떤 해시 지문의 프로필로 교체했는지 감사 원장에 남겨야 한다.
- **캐시에서 섞이지 않을 데이터.** 프로필마다 KV 캐시 이름공간(`namespace`)을 갈라 두면 조향 벡터로 바뀐 내부 상태가 다른 프로필을 쓰는 요청으로 번지는 계산 오류는 막을 수 있다. 하지만 이것은 **계산 정확성의 경계이지 고객사 보안 격리의 경계가 아니다!** 만약 고객사 A와 고객사 B가 똑같은 기본 프로필을 함께 쓰고 있다면 두 고객사는 여전히 프리픽스 캐시를 공유하게 되고, 응답이 비정상적으로 빨리 돌아오는 캐시 적중 시간 차이(`timing side-channel`)만으로 옆 고객사가 어떤 프롬프트를 넣었는지 떠볼 수 있다. 고객사 간 캐시 공유를 원천 봉쇄하려면 게이트웨이가 캐시 이름공간 열쇠에 테넌트별 고유 소금값(`salt`)을 함께 섞어 넣어야 한다.

조향 프로필을 교체하는 일은 단순 설정 변경이 아니라 새 코드 배포와 똑같은 무게를 가진다. 과거에 실행된 작업이 정확히 어떤 조향 상태에서 답을 냈는지 나중에라도 판별할 수 있도록, 프로필 이름 문자열이 아니라 프로필 파일의 내용 해시 요약을 정책 버전과 나란히 기록한다. 캐시 이름공간 해시의 구체적인 수식 유도와 재사용 검증법은 [1권의 prefix sharing 장](/books/volume-1/chapters/35-prefix-sharing-hash-partial-block/) 마지막 절에서 자세히 확인할 수 있다.

## 35.3 배포 전 계약: identity, budget, cancellation

새 버전의 컨테이너 이미지를 클러스터에 롤링 업데이트로 올리기 전에 반드시 다음 세 질문에 ‘예’라고 답할 수 있어야 한다.

1. 종료 절차(`draining`)에 들어간 옛 파드가 더 이상 대기열에서 새 작업을 집어 들지 않는가?
2. 이미 집어 들어 실행 중이던 작업이 강제 종료 시한까지 끝나지 못하면 누가 이를 고아(`orphan`) 상태로 원장에 기록하는가?
3. 외부 도구 요청이 이미 수신자 서버에 반영된 직후 옛 파드가 내려가면, 새로 뜬 파드는 무엇을 근거로 결과를 이어받아 복구하는가?

쿠버네티스가 파드를 내릴 때 보내는 `SIGTERM` 종료 신호는 원격 API 작업을 되돌려 주는 취소 마법이 아니다. 그저 파드 입구를 닫고 로컬 프로세스에 정리 신호를 보냈다는 로컬 사건일 뿐이다. 수신자 서버에 영구 중복 방지 기록과 영수증이 남아 있는지 직접 물어보기 전까지는 이 작업을 `Committed`(완료)라고도, `Aborted`(중단됨)라고도 단정할 수 없다. 이 교대 경계는 배포 설정의 자잘한 옵션이 아니라 외부 효과 안전성의 심장부다.

```mermaid
sequenceDiagram
  participant C as Controller
  participant W1 as old worker
  participant W2 as new worker
  participant R as durable receiver
  C->>W2: start + ready after contract checks
  C->>W1: mark draining, close intake
  W1->>R: existing effect(key K)
  C->>W1: termination deadline
  alt receipt persisted
    R-->>W2: lookup(K) = committed receipt
  else apply/receipt window interrupted
    W1-->>W2: run is Unknown, not failed
    W2->>R: lookup(K), then reconcile
  end
```

## 35.4 실습: 두 tenant가 서로의 작업을 굶기지 않는지 확인한다

아래 매니페스트 실습은 로컬 `kind` 클러스터나 완전히 분리된 시험용 네임스페이스에 띄워 볼 수 있는 최소 배포 묶음이다. 여기에 들어 있는 가벼운 `busybox` HTTP 컨테이너는 실제 에이전트 런타임이나 영구 수신자가 아니므로, 준비 상태 검사(`readinessProbe`)가 통과했다는 것은 단지 TCP 포트가 열렸다는 뜻이지 스키마·정책·수신자 호환성이 증명되었다는 뜻이 아니다. 실제 고객 비밀키가 들어 있는 운영 클러스터나 공용 네임스페이스에는 절대 그대로 적용하지 않는다.

가장 먼저 클러스터를 하나도 띄우지 않고 저장소 안에서 즉시 돌릴 수 있는 정적 계약 검증기를 실행한다. 이 스크립트는 `ServiceAccount`/RBAC 최소 권한, 자원 할당량, 기본 차단 네트워크 정책, 서비스 셀렉터 일치, `PDB`, 무중단 롤링 업데이트 설정, 프로브와 종료 전 훅, 그리고 일부러 심어 둔 셀렉터 불일치 결함 검출 여부를 한 번에 검사한다.

```bash
npm run verify:kubernetes-lab
```

이 정적 검사를 통과한 뒤에만, 실제로 `NetworkPolicy` 패킷 차단을 지원하는 네트워크 플러그인(CNI)이 깔린 일회용 클러스터에 기본 오버레이를 적용해 본다. 이때 `rollout status`가 성공 문자열을 출력했다고 해서 에이전트의 외부 효과 안전성까지 검증된 것은 아님을 기억하자.

```bash
kubectl apply -k labs/volume-3/kubernetes/overlays/kind
kubectl -n agent-lab rollout status deploy/agent-api --timeout=180s
kubectl -n agent-lab get deploy,pods,pdb,networkpolicy,resourcequota -o wide
```

**기대하는 판정 기준(`oracle`)**은 배포 명령어의 성공 문구가 아니라 아래 세 가지 관측 증거를 함께 확인하는 것이다.

```bash
kubectl -n agent-lab get endpoints agent-api -o yaml
kubectl -n agent-lab logs deploy/agent-api --since=5m | rg 'admission|draining|receipt'
kubectl -n agent-lab port-forward svc/agent-api 8080:8080
curl -fsS http://127.0.0.1:8080/
```

- 위 `curl /` 호출은 모의 컨테이너의 포트가 열려 있는지만 확인할 뿐이다. 실제 운영 에이전트 파드의 준비 완료(`readiness`) 신호는 데이터베이스 스키마, 정책 엔진, 수신자 연결성 같은 **사전 계약 검사**가 모두 통과된 뒤에야 참(`true`)을 반환해야 한다.
- 테넌트 A와 테넌트 B로 똑같은 모양의 요청을 보냈을 때 감사 원장에 적히는 테넌트, 호출 주체, 대기열 등급이 섞이지 않고 각각 정확히 유지되어야 한다.
- A의 요청이 할당량 초과로 거절되더라도 B의 요청이 A의 메모리 열쇠나 캐시된 검색 결과, 도구 인증서를 엿보지 못해야 한다.
- 파드가 종료 배수(`draining`)에 들어간 뒤에는 신규 작업 수락이 0건이어야 하고, 이미 돌고 있던 작업들은 `completed`, `cancelled`, `unknown` 셋 중 하나의 명확한 최종 상태를 남겨야 한다.

시험용 트래픽은 외부 피해를 전혀 일으키지 않는 메아리(`echo`) 도구와 언제든 버려도 되는 가짜 문서 모음을 사용한다.

```bash
curl -fsS -X POST http://127.0.0.1:8080/runs \
  -H 'content-type: application/json' \
  -H 'x-lab-principal: analyst-a' -H 'x-lab-tenant: tenant-a' \
  --data '{"input":"find lab policy","mode":"read-only"}'
curl -fsS -X POST http://127.0.0.1:8080/runs \
  -H 'content-type: application/json' \
  -H 'x-lab-principal: analyst-b' -H 'x-lab-tenant: tenant-b' \
  --data '{"input":"find lab policy","mode":"read-only"}'
```

주의할 점은 실험 환경이 아닌 이상 일반 HTTP 헤더(`x-lab-tenant`)를 신분증으로 믿어서는 절대 안 된다는 사실이다. 실제 운영망에서는 반드시 앞단 인증 게이트웨이가 암호학적으로 서명된 토큰의 클레임(`claim`)에서 테넌트를 추출해 확정하고, 클라이언트가 직접 적어 보낸 헤더는 믿을 수 없는 단순 참고 입력으로 취급해야 한다.

### fault injection: noisy neighbor와 drain

이제 시끄러운 이웃(`noisy neighbor`) 고장을 주입해 보자. 실험 전용 플래그를 켜서 테넌트 A의 요청 하나가 병렬 분기 20개를 한꺼번에 열도록 만든 뒤, 옆에서 테넌트 B의 짧은 읽기 전용 요청을 계속 보내 본다. 여기서 볼 판정 기준은 A가 얼마나 많이 처리했느냐가 아니라, **B의 대기열 대기 시간 `p95`, 진입 허가 결과, 마감 시한 초과율이 평시 기준선에서 얼마나 흔들렸는가**다.

```bash
kubectl -n agent-lab set env deploy/agent-api LAB_FANOUT_TENANT_A=20
kubectl -n agent-lab rollout status deploy/agent-api --timeout=180s
kubectl -n agent-lab rollout restart deploy/agent-api
kubectl -n agent-lab rollout status deploy/agent-api --timeout=180s
```

단순히 `rollout restart`를 친다고 해서 ‘수신자 반영 직후 응답 전 추락(`crash-after-apply`)’이라는 가장 아슬아슬한 사고가 저절로 재현되지는 않는다. 평온한 재시작은 대개 아무 외부 호출도 시작하기 전에 얌전히 끝나기 때문이다. 진짜 외부 효과 경계를 시험하려면 수신자가 반영을 마친 직후 영수증 응답만 일부러 붙잡아 두는 모의 수신자(`stub`)를 두거나, 고정된 논리 호출 번호가 막 발사된 순간 프로세스를 정밀 타격해 종료시켜야 한다. 재시작 직후 확인할 정답 역시 “새 파드가 잘 떴다”가 아니라, 수신자 조회에서 반영 횟수가 정확히 `1`인지와 로컬 원장이 `Unknown`을 거쳐 같은 열쇠로 깔끔히 대조(`reconciliation`)를 마쳤는지다.

### 의도적 manifest 결함: selector는 template label을 선택해야 한다

저장소의 `overlays/intentional-defect` 폴더는 디플로이먼트의 셀렉터(`selector`)를 `agent-api-defective-selector`로 틀어 놓아 실제 파드 템플릿의 라벨(`agent-api`)과 일부러 어긋나게 만든 **불량 대조군**이다. 이 오버레이는 클러스터에 배포하려고 만든 파일이 아니라, 우리의 정적 검증 스크립트가 이런 라벨 불일치 실수를 배포 전에 칼같이 잡아내 거절하는지 확인하기 위한 음성 시험지(`negative input`)다. 쿠버네티스에서는 셀렉터와 파드 템플릿 라벨이 맞지 않으면 새 파드를 관리할 수 없는 깨진 배포 계약이 되기 때문이다.

```bash
npm run verify:kubernetes-lab
# expected: intentional-defect overlay rejected by the local selector oracle
```

따라서 `kubectl apply -k labs/volume-3/kubernetes/overlays/intentional-defect` 명령은 실행하지 않는다. 또한 이 정적 결함 검출기가 통과했다고 해서 정상 오버레이가 실제 클러스터 CNI에서 외부 통신을 완벽히 막았거나 `preStop` 훅이 유입구를 닫았거나 수신자가 영수증을 대조했다는 런타임 증거가 되는 것도 아니다.

### cleanup

실습을 마친 뒤에는 일회용 시험 네임스페이스와 포트 포워딩을 깨끗이 치운다. 실제 운영 네임스페이스나 공용 커스텀 리소스(`CRD`), 고객 비밀키를 삭제하는 명령은 결코 이 실습의 범위에 들어가지 않는다.

```bash
kubectl delete -k labs/volume-3/kubernetes/overlays/kind --wait=true
```

## 35.5 배포 검토 체크리스트

- [ ] 입구(`ingress`)가 암호학적으로 검증된 인증 클레임으로 테넌트를 확정하며, 요청 본문이나 헤더가 이를 덮어쓰지 못하는가?
- [ ] 검색 색인, 대화 메모리, 캐시, 결과물 저장소, 도구 인증서의 모든 열쇠가 테넌트 좌표를 품고 있는가?
- [ ] 전체 문서에서 상위 $k$개를 먼저 뽑은 뒤 권한 필터를 거는 방식의 재현율 손실과 노출 위험을 막고, 질의 시점부터 테넌트 범위를 먼저 잠그는가?
- [ ] 테넌트 할당량·대기열 만원·외부 공급자 한도·GPU 동시성 거절을 각각 다른 사유 코드로 남기는가?
- [ ] 파드 준비 완료(`readiness`) 검사가 단순 HTTP 200 응답뿐 아니라 스키마·정책·수신자 계약을 함께 확인하는가?
- [ ] 종료 배수(`drain`) 도중 새 작업 수락을 닫고 진행 중이던 작업의 최종 증거를 남기는가?
- [ ] 취소 신호 전송을 외부 효과 중단이나 롤백 완료 증거로 오용하지 않는가?
- [ ] 시계열 지표나 추적 라벨에 프롬프트 원문, 비밀키, 종류가 무한히 늘어나는 `runId`를 넣지 않는가?
- [ ] `PodDisruptionBudget`의 최소 가용 파드 수(`minAvailable`) 설정을 진행 중 작업의 안전한 배수 완료 보장으로 오해하지 않는가?
- [ ] `NetworkPolicy`가 실제 클러스터 CNI에서 작동해 허용된 입구·DNS·수신자 외의 패킷이 실제로 막히는지 패킷 수준에서 확인했는가?

## 35.6 이 장이 보장하지 않는 것

이 장의 명령어와 도식이 쿠버네티스 위에서 메모리·GPU·네트워크 타이밍 부채널(`side channel`)까지 100% 사라진다고 증명하는 것은 아니다. 네임스페이스 분리와 네트워크 방화벽은 최종 수신자 애플리케이션의 자체 권한 검사를 대신할 수 없다. 공정 대기열의 로컬 모의실험 역시 여러 대륙과 복수의 API 공급자, 공유 GPU 클러스터 위에서의 완벽한 공정성을 실측한 결과가 아니다. 나아가 영수증이 찍힌 도구 호출 한 번이 언제나 ‘업무적 의미에서의 중복 없음’까지 보장하지는 못한다. 예를 들어 사용자가 실수로 두 번 요청해 서로 다른 두 개의 논리 호출 번호가 똑같은 청구서 하나를 결제하려 드는 업무 수준의 중복은 하위 수신자의 호출 키 중복 제거만으로는 걸러지지 않을 수 있다.

멀티테넌트 배포 설계를 마무리할 때 마지막으로 저울질할 항목은 **격리의 비용**이다. 고객사마다 전용 대기열, 전용 벡터 색인, 전용 캐시, 전용 인증서를 완전히 물리적으로 쪼개 줄수록 격리는 단단해지지만 메모리와 관리 비용이 가파르게 늘어난다. 반대로 모든 자원을 한 바구니에 공유하면 평소 평균 가동률은 높아 보여도 한 고객사의 병렬 폭주나 재시도, 캐시 뒤집힘이 옆 고객사의 꼬리 지연을 망가뜨린다. 따라서 어느 경계를 물리적으로 쪼개고 어느 경계를 논리 검문소로 지킬지, 그리고 경계 침범 시도를 어떤 감사 이벤트로 즉시 포착할지를 배포 설계서에 명시해야 한다. “우리 서비스는 멀티테넌트를 지원합니다”라는 말은 홍보 문구일 뿐이고, **“어느 열쇠·대기열·인증서·영수증 이름공간에서 서로 다른 두 테넌트가 절대 만날 수 없는가”**를 적어야 비로소 엔지니어링 계약이 된다.

## 35.7 tenant 경계에는 generation을 포함한다

요청과 데이터에 `tenant_id=A`가 똑같이 적혀 있는지만 확인해서는 그 데이터가 **어느 시대의 보안 정책** 아래에서 만들어진 것인지 알 수 없다. 실제 복제 노드 단절 실험을 보자. 네트워크로 고립된 한 복제 노드에는 예전 1세대 정책(`g1`) 시절의 ‘열람 허용’ 문서가 그대로 남아 있었고, 정상 연결된 다수파 노드들은 권한이 철회된 최신 2세대 정책(`g2`)으로 이미 넘어간 상태였다. 이때 세대 번호 조건 없이 단순히 `tenant=A` 필터만 걸어 검색하자 고립된 노드가 이미 철회된 옛 문서를 버젓이 돌려주었다! 반면 검색 조건에 **`tenant=A AND policy_generation=g2`라고 세대 울타리(`generation fence`)를 함께 걸자**, 아직 `g2`를 모르는 고립 노드는 빈 결과를 돌려주며 안전하게 문을 닫았다(`fail-closed`). 만약 데이터베이스에서 문서를 일단 다 꺼내 온 뒤 클라이언트 파이썬 코드에서 걸러내는 사후 필터(`client post-filter`)를 썼다면, 걸러내더라도 기밀 본문이 이미 데이터베이스 밖 네트워크와 프로세스 메모리까지 흘러나온 뒤이므로 노출 경계를 넘은 셈이 된다.

$$
Admit(x,u)=tenant(x)=tenant(u)\land policyGen(x)=expectedGen(u)\land valid(x,t)
$$

데이터 $x$를 사용자 $u$에게 내어 줄 조건($Admit$)은 테넌트 일치, 정책 세대 일치, 시간 유효성 세 가지가 동시에 맞아떨어지는 것이다. 복제본 응답 정족수를 정하는 일관성 모드(`consistency mode`)와 세대 울타리(`generation fence`)는 서로를 대신하지 못한다. 앞의 것은 몇 대의 복제 노드에게 대답을 들을지 정하는 규칙이고, 뒤의 것은 어느 시점의 정책 스냅샷만 인정할지 정하는 자물쇠다.

```mermaid
flowchart TD
  R[retrieval request] --> I{identity bound?}
  I -->|no| D[deny]
  I -->|yes| G{generation matches?}
  G -->|no| U[stale / resync / unknown]
  G -->|yes| P{native policy filter}
  P -->|deny| D
  P -->|allow| S[source completeness]
  S -->|pass| A[admit]
```

### tenant별 queue와 fan-out

클러스터 전체를 통틀어 동시 실행 잠금(`global semaphore`) 하나만 달랑 걸어 두면 시끄러운 고객사 하나가 슬롯을 싹쓸이한다. 최소한 `(테넌트 대기열 한도, 동시 실행 한도, 추측 분기 한도, 토큰·도구 예산)` 네 가지를 고객사별로 나누어 걸고, 그 바깥에 클러스터 전체를 보호하는 비상 총량 한도를 겹쳐 씌운다. 한산한 시간대에 노는 슬롯을 바쁜 고객사에게 잠시 빌려주는 가중 공정 스케줄링을 쓰더라도, 조용하던 원래 주인 고객사가 요청을 보내는 즉시 어떻게 슬롯을 회수할지 규칙을 못 박아 두어야 한다.

### 배포·복구 postcondition

- [ ] 새로 올린 정책 세대 번호가 서빙에 참여하는 모든 복제 노드에서 정상 조회되는가?
- [ ] 철 지난 세대 번호를 들고 온 질의가 조용히 옛 데이터를 주지 않고 거절 또는 세대 어긋남(`typed stale`)으로 끝나는가?
- [ ] 열람 금지된 문서 본문이 클라이언트 사후 필터(`post-filter`) 메모리까지 흘러나오지 않고 저장소 안에서 원천 차단되는가?
- [ ] 테넌트별 대기열 길이와 `p99` 대기 시간이 약속된 할당량 안에 머무는가?
- [ ] 파드 교체(`drain`) 도중 신규 유입이 닫히고 진행 중이던 외부 효과는 영수증으로 대조되는가?
- [ ] 장애 복구 완료를 선언하기 전에 모든 복제 노드가 보고 있는 세대 번호와 데이터 ID 집합을 교차 비교했는가?

## 35.8 tenant 좌표를 모든 key에 전파한다

테넌트 격리는 API 입구에서 `tenant_id` 한 번 확인했다고 끝나는 일회성 검문이 아니다. 캐시, 작업 대기열, 체크포인트, 중복 방지 열쇠, 벡터 페이로드, 추적 조회, 파일 저장소 경로(`object-store prefix`)에 이르기까지 데이터가 흘러가는 모든 파생 열쇠에 똑같은 테넌트 좌표가 따라붙어야 한다. 안전한 복합 열쇠($K$)는 대개 아래 여섯 항목을 묶어 해시한 값이다.

$$
K=H(tenant,principal,resource,policyGen,schemaRev,logicalCall)
$$

모든 저장소가 여섯 칸을 다 풀어서 들고 있을 필요는 없지만, 어느 한 칸을 열쇠에서 뺐을 때 어떤 충돌이나 잘못된 재사용이 생길 수 있는지는 반드시 설계 문서에 적어야 한다. 예컨대 중복 방지 열쇠에서 테넌트를 빼고 전역(`global`)으로 쓰면, 우연히 주문 번호가 둘 다 `ORD-100`인 고객사 A와 고객사 B의 요청이 하나로 합쳐져 두 번째 고객의 주문이 씹히는 황당한 사고가 난다. 캐시 열쇠에서 테넌트를 빼면 옆 회사 기밀 검색 결과가 그대로 노출된다.

```text
admission(request):
    identity = verify_credential(request.credential)
    reject if request.tenant_hint != identity.tenant
    snapshot = policy_store.current(identity.tenant)
    budget = quota.reserve(identity.tenant, request.cost_upper_bound)
    enqueue(key=(identity.tenant, request.priority),
            expected_policy_generation=snapshot.generation)

before_effect(work):
    current = policy_store.current(work.tenant)
    reject STALE if current.generation != work.expected_generation
    receiver.apply(key=tenant_scoped_effect_key(work), fence=work.fence)
```

### generation rollout은 dual-read보다 명확한 상태 기계가 필요하다

보안 정책이나 임베딩 모델을 새 세대로 교체할 때는 옛 세대와 새 세대가 잠시 공존하는 과도기가 생긴다. 이때 생각 없이 양쪽을 다 읽어서 결과를 합쳐 버리면(`dual-read union`), 방금 권한이 취소된 옛 문서가 옛 색인에서 기어 나와 새 결과에 버젓이 섞여 들어간다. 대신 세대 교체 절차를 `구축 중(Building) → 그림자 비교(Shadow) → 필수 강제(Required) → 은퇴 폐기(Retired)` 네 단계 상태 기계로 굴리며 단계마다 읽기·쓰기 자격을 명확히 통제한다.

| 상태 | write | read/admit | rollback |
|---|---|---|---|
| Building | new 생성, old 유지 | old만 권위 | new 폐기 가능 |
| Shadow | 양쪽 비교 | old만 effect 허용 | divergence 기록 |
| Required | new generation fence | new만 허용 | policy 승인된 downgrade만 |
| Retired | old tombstone | old 즉시 stale | 재생성 절차 필요 |

앞서 본 고립 복제 노드 실험에서도 세대 조건이 없는 필터는 철 지난 허용 문서를 뱉어 냈지만, 세대 번호를 조건식에 박아 넣자 빈 결과로 안전하게 닫혔다. 이때 돌아온 ‘빈 결과’가 최신 정책에 따른 정당한 거절 때문인지, 아니면 해당 복제 노드가 아직 새 세대를 동기화받지 못해 뒤처진 것인지는 사유 코드로 또렷이 구별해 기록한다.

### 보안 경계 시험

```mermaid
flowchart LR
  C[credential claim] --> A[admission]
  A --> Q[tenant queue]
  Q --> R[retrieval prefilter]
  R --> V[source/generation verify]
  V --> E[effect-time policy]
  E --> D[tenant-scoped receiver]
  X[untrusted header] -. 비교만 .-> A
```

격리 보안 시험은 평화로운 정상 요청 두 개를 보내 보는 것보다 **일부러 이름이 겹치는 충돌 표본(`collision fixture`)**을 밀어 넣는 것이 핵심이다. 똑같은 문서 번호, 똑같은 캐시 해시, 똑같은 논리 호출 뒷번호를 테넌트 A와 테넌트 B 양쪽에 똑같이 집어넣고 저장소의 복합 고유 키(`composite unique key`)가 두 집 살림을 한 치의 섞임 없이 갈라놓는지 확인한다. 또한 테넌트 A의 신분증으로 테넌트 B의 추적 번호나 감사 주소를 찔러 보았을 때, 거절 응답 모양(404/403)의 미세한 차이로 “그 번호의 작업이 B에 실제로 존재한다”는 사실조차 새어 나가지 않는지 살핀다. 시계열 지표 라벨에는 고객사 원문 이름을 넣지 말고 요금제 등급 같은 묶음 단위를 쓰며, 개별 고객사 조인은 권한이 통제된 감사 원장에서만 수행한다.

### noisy neighbor의 네 자원

시끄러운 이웃을 막으려면 CPU와 GPU 시간만 쪼개어서는 반쪽밖에 막지 못한다. **모델 토큰, 외부 도구 동시 슬롯, 저장소·임베딩 쓰기 대역폭, 그리고 영수증 대조 조회율** 네 가지 자원에 각각 테넌트별 할당량을 걸어야 한다. 앞서 보았듯 A가 병렬 추측 분기를 잔뜩 열어 검증기나 대조기를 꽉 채워 버리면, B는 자기 모델 토큰 할당량이 넉넉히 남아 있는데도 검증기 줄 앞에서 발이 묶인다. 계층형 스케줄러는 클러스터 전체 상한 아래에 테넌트별 상한을 두고, 그 아래에 우선순위·작업 등급별 상한을 포개어 놓는다.

$$
admit_t \iff active_t<c_t\land queued_t<q_t\land credits_t\ge estimate(request)
$$

테넌트 $t$의 요청이 관문을 통과하려면 현재 돌고 있는 작업 수($active_t$), 대기열에 서 있는 작업 수($queued_t$), 남은 예산 크레딧($credits_t$) 세 조건을 모두 만족해야 한다. 막상 실행해 보니 사전 예상치보다 비용을 더 쓰게 되면 실행 도중 예산 소진으로 깔끔히 멈추고 새로운 외부 효과를 시작하지 않는다. 반대로 예상보다 적게 쓰고 끝났다면 남긴 예약분을 즉시 잔고로 돌려준다. 이때 예산 예약 부족으로 거절된 건을 외부 API 서버 장애나 보안 위반 거절과 같은 에러 칸에 합치지 않는다.

### incident 때 확인할 순서

멀티테넌트 침범이나 간섭 의심 사고가 나면 다음 일곱 계단을 차례대로 밟아 확인한다.

1. 암호화 인증서에서 뽑아낸 진짜 테넌트와 애플리케이션 헤더에 적힌 힌트가 일치하는가.
2. 대기열·캐시·검색 필터·외부 효과 열쇠 모두에 테넌트 좌표가 끝까지 빠지지 않고 살아 있는가.
3. 요청이 기대한 정책 세대 번호와 실제 조회된 세대 번호가 일치하는가.
4. 저장소 원천 필터(`native filter`) 바깥의 어느 프로세스 메모리까지 금지된 문서 본문이 도달했는가.
5. 각 복제 노드가 보고 있는 세대 번호와 읽기 일관성 모드가 무엇이었는가.
6. 종료 중이던 옛 파드의 낮은 울타리 토큰 쓰기가 수신자에서 확실히 거절되었는가.
7. 사후 청소 스크립트가 시험용 가상 테넌트 범위를 넘어 실제 고객 레코드를 건드리지는 않았는가.

결국 멀티테넌트 안전성은 네임스페이스를 몇 개 만들었느냐로 매겨지지 않는다. **요청자의 신분 좌표가 모든 파생 데이터와 외부 효과 끝까지 끊기지 않고 흘러가며, 철 지난 세대와 옛 소유자가 최후의 수신자 문전에서 어김없이 거절되는지**로 판가름 난다.

### backup·restore도 tenant 경계 시험이다

평소 서빙 경로를 아무리 철통같이 막아 두어도 백업과 복구(`backup/restore`) 경로에서 격리가 한 방에 무너지곤 한다. 통백업 파일 하나에는 여러 고객사의 레코드가 한데 섞여 담기기 쉽고, 옛날 백업본을 통째로 덮어써 복원하는 순간 이미 폐기했던 옛 정책 세대 번호와 낮은 울타리 토큰 카운터까지 좀비처럼 되살아나 철회된 권한이 부활할 수 있다. 따라서 복구 절차는 테넌트 단위 복원 범위, 테넌트별 암호화 키, 최소 허용 세대 바닥선(`generation floor`), 현재 최신 울타리 번호를 반드시 다시 확인해야 한다. 운영자가 “고객사 A의 데이터만 어제 상태로 복구해 주세요”라고 했는데 공용 캐시나 벡터 색인, 영수증 테이블 전체가 어제로 되감기면 명백한 격리 실패다.

고객사 해지 및 퇴거(`offboarding`) 역시 삭제 API 한 번 호출했다고 끝나지 않는다. 원본 테이블 행, 파생 임베딩 벡터, 캐시, 체크포인트, 법적 보관 의무가 있는 감사 장부, 백업본 내 처분 계획을 수명주기 표로 관리해야 한다. 법적으로 5년간 보관해야 하는 감사 기록과 즉시 파기해야 하는 서빙용 문서를 똑같은 삭제 정책으로 묶을 수는 없다. 삭제 완료 영수증에는 파기된 범위와 법적 의무로 유예된 보존 항목을 투명하게 명시하고, 실제 검색 결과와 수신자 조회에서 해당 테넌트가 완전히 사라졌는지 사후 조건(`postcondition`)까지 확인해야 퇴거가 완결된다.

## 원전 바로가기

- [Kubernetes Deployment controller: ownership 재검증](https://github.com/kubernetes/kubernetes/blob/98e9da3000734733127c8ac3bdb77b42ad61c31b/pkg/controller/deployment/deployment_controller.go#L521-L545)
- [Kubernetes NetworkPolicy API](https://github.com/kubernetes/kubernetes/blob/98e9da3000734733127c8ac3bdb77b42ad61c31b/staging/src/k8s.io/api/networking/v1/types.go#L30-L156)
- [Kubernetes rolling update와 availability bounds](https://github.com/kubernetes/kubernetes/blob/98e9da3000734733127c8ac3bdb77b42ad61c31b/staging/src/k8s.io/api/apps/v1/types.go#L416-L520)
- [Temporal worker shutdown의 intake·drain 경계](https://github.com/temporalio/sdk-go/blob/213f751d5117fd5621ef6dd55a21b78d605c9696/internal/internal_worker_base.go#L899-L929)
- [Kubernetes HPA의 queue deduplication](https://github.com/kubernetes/kubernetes/blob/98e9da3000734733127c8ac3bdb77b42ad61c31b/pkg/controller/podautoscaler/horizontal.go#L276-L306)
