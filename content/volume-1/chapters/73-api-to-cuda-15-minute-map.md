# 73장. API에서 CUDA까지 15분에 지도를 만드는 법

> **이 장의 킥** — 수십만 줄짜리 낯선 서빙 엔진 저장소 앞에서 첫 파일부터 읽다가는 15분이 입구 구경으로 끝나 버린다. 요청 하나가 들고 가는 신분증과 실제로 값이 바뀌는 여섯 개의 소유권 인계 지점만 3분씩 찍어 나가면, 단 15분 만에 웹 API 입구부터 실제 GPU 커널 호출 경계까지 이어지는 최소 실행 지도를 손에 쥐고 다음 두 시간의 디버깅 범위를 한 줄기 코드로 좁힐 수 있다.
>
> - **왜 읽는가:** 새 버전 배포 직후 지연 시간이 튀었을 때 시작 로그의 백엔드 이름이나 README 그림만 믿고 엉뚱한 커널 코드를 몇 시간씩 뒤지거나, 서로 다른 프로세스와 버전의 로그를 잘못 이어 붙여 가짜 원인을 쫓는 시간 낭비를 막아 준다.
> - **읽기 가이드:** **꼭 읽을 때** — vLLM·SGLang·llama.cpp·Transformers 같은 대형 추론 코드베이스에서 실제 장애 요청이 어느 프로세스·큐·배치·선택기·커널을 탔는지 빠르게 길을 잡아야 할 때 읽는다 · **건너뛰어도 될 때** — 요청의 여섯 경계 지도는 이미 손에 잡혀 있고 특정 CLI 옵션이 내부에서 왜 다른 값으로 덮어써졌는지 끝까지 추적하는 법이 궁금하다면 74장으로 바로 넘어가도 좋다.

이 장은 하나의 장애 사건 앞에서 `웹 API 입구 → 스케줄러 → 워커 실행기 → 네이티브·CUDA 커널`로 이어지는 **최소 실행 지도**를 15분 안에 그리는 법을 다룬다. 이어지는 74장은 이 지도 위에서 옵션 하나를 골라 사용자가 적어 넣은 요청값이 실제 소비자 코드의 내부 상태를 어떻게 바꾸는지 두 시간 동안 깊게 추적하고, 77장은 사건이 바뀌어도 책임 코드 좌표를 다시 찾아가게 해 주는 검색용 소스 지도책(atlas)을 다룬다. 세 장은 똑같은 함수 이름을 만날 수 있지만 손에 남기는 산출물이 서로 다르다.

새 버전을 배포한 직후 긴 문맥(long-context) 요청의 첫 토큰 지연 시간(`TTFT`)이 갑자기 나빠졌다고 해 보자. 로그 창에는 달랑 `attention backend` 이름 한 줄만 찍혀 있다. 처음 열어 보는 거대한 코드 저장소 앞에서 모든 파일을 처음부터 끝까지 이해하려 들면 15분은 입구 파일 하나 읽는 데 다 날아간다.

손님이 북적이는 대형 식당에서 갑자기 요리 하나가 늦게 나온 상황을 떠올려 보자. 주방에 들어가 두꺼운 조리법 백과사전을 1쪽부터 읽을 시간이 없다. 지금 당장 해야 할 일은 문제의 주문서 한 장을 집어 들고 ① 카운터 접수대(`API 입구`)에서 주문 번호가 어떻게 매겨졌는지, ② 주방 주문 레일(`대기열과 스케줄러`)에서 언제 조리 순서로 뽑혔는지, ③ 재료 손질 도마(`배치·텐서 준비`)에서 몇 인분 단위로 묶였는지, ④ 주방장의 화구 배정판(`유효 백엔드·그래프 선택기`)이 어느 조리대를 골랐는지, ⑤ 실제 가스 화구(`네이티브·CUDA 실행`)에 언제 불이 붙었고, ⑥ 배식 쟁반(`완료 확인과 응답 반환`)으로 언제 넘어왔는지 여섯 지점에만 압정을 꽂는 것이다.

이 장의 `MAP73` 절차가 노리는 목표도 단번에 범인을 맞히는 요행이 아니다. 요청 하나의 소유자, 대기열 전이, 배치 생성자, 실제 작동한 선택기(effective selector), 네이티브 실행 경계, 완료 관측자를 또렷이 표시해 **다음 두 시간 동안 파고들 질문을 안전하고 좁게 압축하는 것**이다.

## 73.1 프로세스 ID·컨테이너·리비전·유효 백엔드 사건을 15분 안에 닫는다

대표 사건은 서비스 이름은 똑같은데 복제본 서버 하나만 엉뚱한 백엔드를 골라 느려진 배포 사고다. 시계를 켜자마자 **0분**에 문제 요청과 응답 한 쌍을 고정하고, 실제 실행 중인 프로세스 ID(`PID`) · 컨테이너 해시 요약 · 소스 코드 리비전 · 메모리에 올라간 바이너리 · 실제로 선택된 유효 백엔드를 한 줄로 엮는다. 그 뒤 `라우트 입구 → 엔진 제출 → 스케줄러 → 모델 실행기 → 네이티브 대기열 등록 → 완료 및 반환` 여섯 구간을 15분짜리 시간 상자 안에 배치한다. 장 뒷부분에 실린 프레임워크별 고정 소스 산책(pinned walk)은 이 사건에서 빈 좌표를 채울 때 펼쳐 보는 참고표일 뿐 본문의 뼈대를 대신하지 않는다.

### 73.1.1 코드 저장소 유람을 멈추게 하는 첫 질문

저장소를 열자마자 던져야 할 첫 질문은 "어텐션 파일이 어느 폴더에 있지?"가 아니다. **"이 긴 문맥 요청이 어떤 신분증을 달고 들어와 어느 내부 상태를 바꾸며, 누가 그 바통을 다음 소비자 코드에 넘기는가?"**다. 문서에 그려진 깔끔한 아키텍처 블록도는 대략적인 동네 경계는 알려 줄지 몰라도, 지금 서버에서 돌고 있는 고정 버전의 실제 함수 호출 그래프 증거는 될 수 없다.

### 73.1.2 지도에 찍어야 할 여섯 개의 좌표

```mermaid
flowchart LR
  I[요청 신분 / API 입구] --> A[보정·입장 허가 책임자]
  A --> Q[대기열 / 스케줄러 전이]
  Q --> B[배치 / 모델 입력 생성자]
  B --> S[유효 백엔드 / 그래프 선택기]
  S --> K[네이티브 / CUDA 실행 등록]
  K --> R[완료 확인 / 응답 반환]
```

각 화살표 옆에는 함수·심벌 이름, `파일:줄 번호`, 입력과 출력 자료형, 실제로 값이 바뀌는 상태(mutated state), 동기 호출인지 비동기 인계인지, 다음 소비자 코드, 그리고 아직 확인하지 못한 증거 빈틈(evidence gap)을 적는다. 파일 맨 위에 `import` 문이 적혀 있다는 사실은 실제로 그 함수를 호출했다는 뜻이 아니며, 클래스 선언 이름은 런타임에 살아 움직이는 실제 인스턴스와 같지 않다.

### 73.1.3 MAP73의 조사 범위

출발 입력은 72장에서 넘어온 '긴 문맥 `TTFT` 회귀 증상', 고정된 소스 리비전, 그리고 최초 분기 후보 지점이다. 지금 당장 서버에서 돌고 있는 CUDA 실행 경로만 좁게 추적하고, CPU·XPU·구버전 유산(legacy)·테스트 전용 구현은 곁가지로만 표시해 제쳐 둔다. 15분이 끝났을 때 손에 쥐어야 할 결과물은 성급한 원인 단정이 아니라, **"긴 프리필 모양이 어떤 정규화 선택 키를 만들고 어느 백엔드와 그래프 모드를 고르며, 대기열 시각과 프리필 실행 시각이 정확히 어느 줄에서 갈라지는가?"**라는 뾰족한 두 시간짜리 질문 하나다.

## 73.2 0–3분 — 웹 라우트 입구에서 엔진 제출까지

### 73.2.1 입구 책임자와 요청 신분증 분리

외부에 열린 웹 경로(route)나 원격 호출(RPC) 핸들러에서 출발해 통신 규약 입력 검증, 토크나이저·대화 템플릿 적용, 정규화된 엔진 요청 객체 생성, 그리고 엔진 제출 함수를 한 줄로 잇는다. 이때 요청 ID 문자열 하나가 앞단 게이트웨이 재시도, 엔진 내부 요청, 프리필·디코드 전송, 출력 스트림에서 모두 똑같은 대상을 가리키는지 반드시 확인하고, 서버가 발급한 환생 번호(incarnation)와 재시도 회차(attempt)를 구분해 적는다.

### 73.2.2 나쁜 지도를 30초 만에 고쳐 그린다

가장 흔한 나쁜 지도는 `HTTP 서버 → 언어 모델`처럼 화살표 하나로 퉁치는 그림이다. 이 그림 속에는 입력 검증도, 토큰화도, 엔진 입장 허가 책임자도 모두 숨어 버린다. 올바르게 고친 지도는 `라우트 핸들러 → 정규화된 요청 객체와 환생 번호 → 엔진 등록·제출 함수 → 요청 취소 콜백`으로 이어진다. 30초 반증법은 간단하다. 핸들러 함수가 정말로 엔진 제출 심벌을 직접 부르는지 코드 정의와 참조 검색으로 즉시 확인하는 것이다.

### 73.2.3 첫 3분 작업 기록지(worksheet) 채우기

```yaml
ingress:
  symbol: null
  file_line: null
  protocol_input: null
  normalized_type: null
  identity: null
  submit_consumer: null
  cancellation: null
```

확인하지 못한 칸은 절대 추측으로 메우지 않고 `null`로 비워 둔다. 토크나이저가 별도 프로세스로 떨어져 있다면 마치 같은 스레드의 일반 함수 호출인 것처럼 실선을 긋지 않고 프로세스 간 큐나 소켓 인계 경계를 또렷이 표시한다.

초시계가 출발하면 `MAP73` 조사자는 느려진 긴 문맥 요청 한 건의 입력 규약 자료형과 경로 문자열을 먼저 고정한다. 코드 검색 결과가 수백 줄 쏟아져 나와도 ① 핸들러 정의, ② 핸들러가 조립하는 정규화 요청 객체, ③ 엔진 제출 호출의 딱 세 심벌만 남긴다. 중간을 스쳐 지나가는 미들웨어나 데코레이터는 요청 내용을 실제로 고치거나 거절할 때만 지도에 올린다.

신분 대조표에는 클라이언트 요청 ID, 서버 환생 번호, 재시도 회차, 엔진 내부 ID를 분리한다. 긴 요청이 느려서 앞단 게이트웨이가 재전송을 걸면 똑같은 클라이언트 ID 하나가 엔진 내부 요청 두 개를 만들어 낼 수 있다. 로그 문자열만 대충 이어 붙이면 대기열 시간을 두 번 중복해서 더하거나 첫 시도의 지연에 두 번째 시도의 백엔드 선택 기록을 잘못 갖다 붙이게 된다. 취소 콜백이 어느 신분증을 들고 엔진으로 들어가는지도 이 3분 안에 함께 짚어 둔다.

**3분 정지 규칙**: 엔진 제출 함수가 받는 구체적인 인자 자료형과 취소 연결선을 찾았으면 즉시 다음 구간으로 넘어간다. 토크나이저 내부 알고리즘이나 수많은 API 부가 옵션을 구경하느라 이 두 가지를 놓치면 첫 단추부터 지도가 실패한다. 토크나이저가 별도 프로세스인데 반대편 수신 함수를 아직 못 찾았다면 `인계 수신자 미확인(handoff unknown)`과 정규화된 요청 자료형만 적어 두고 다음 3분으로 넘긴다.

## 73.3 3–6분 — 대기열 변수 이름보다 상태를 바꾸는 코드 줄을 찾는다

### 73.3.1 대기(waiting)에서 실행(running)으로 옮겨 가는 순간

`waiting`, `running`, `deferred`, `preempted`, `finished` 같은 대기열 그릇(container) 변수를 찾았다면, 거기서 멈추지 말고 실제로 요청을 넣고(`add/append`) 뽑아내며(`pop/select`) 상태 필드를 고쳐 쓰고 스케줄러 출력 객체를 조립하는 코드 줄을 잇는다. 그릇 변수가 선언된 줄은 상태 전이의 책임자가 아니다.

### 73.3.2 스케줄러 루프 한 바퀴와 요청 한 건의 전체 수명은 다르다

연속 배칭(continuous batching) 스케줄러가 도는 루프 한 바퀴는 요청 한 건의 일생 전체가 아니다. 하나의 긴 요청은 여러 번의 반복 단계에 걸쳐 쪼개져 배치에 실릴 수 있다. `MAP73`의 긴 프리필 요청이 조각나거나 뒤로 미뤄지는지(deferred), 이미 글자를 생성 중인 디코드 요청들과 같은 대기열 책임자를 공유하는지 지도에 표시한다.

### 73.3.3 60초 반증으로 가짜 화살표를 걷어 낸다

`대기열 → GPU`라는 나쁜 지도는 메모리 블록 할당, 토큰 예산 배분, 배치 출력 생성자를 통째로 날려 버린다. 상태를 실제로 바꾸는 호출자와 그 함수가 반환하는 스케줄러 출력 자료형을 60초 안에 찾아낸다. 만약 그릇 사이로 요청 객체만 옮겨 다니고 정작 요청 내부의 `status` 필드는 갱신되지 않는 구조라면, `status` 필드를 상태 판정의 절대 원장으로 믿어서는 안 된다.

엔진에 들어온 긴 요청이 겪는 첫 상태 변경 줄을 찍어 보자. `waiting.append(req)` 한 줄만 덜렁 인용하지 말고, 그 함수를 부른 쪽이 동시 입장 한도와 중복 신분을 검사하는지, 대기열 진입 시각을 어느 줄에서 기록하는지 함께 본다. 대기열 시각을 찍는 바로 그 줄이 `TTFT` 분해의 출발점이 되므로 대시보드 지표 이름보다 상태 변경 줄이 훨씬 중요하다.

두 번째 나쁜 지도는 `Scheduler.schedule → 모델 실행기`다. 바로잡은 지도는 `대기열 소유자 → 토큰 예산·블록 조건식 → 선택된 요청 집합 → 스케줄러 출력 객체 → 뒤로 밀리거나 선점된 나머지 요청`이다. 이 지도가 손에 있어야 긴 프리필 요청이 아예 선택조차 못 받고 줄만 서 있었는지, 선택은 빨리 됐는데 한 번에 잘라 준 조각이 너무 작았는지 가려낼 시각 좌표가 생긴다. 30–90초 반증법은 스케줄러 출력 자료형의 참조 위치를 검색해 실제 소비자 클래스를 확인하는 것이다. 이름이 똑같은 구버전 스케줄러가 함께 검색되면 현재 CUDA 실행 경로의 생성자 호출을 확인해 걸러 내고, 테스트 코드에서만 쓰이는 모의 클래스는 실행 지도에 올리지 않는다.

## 73.4 6–9분 — 스케줄러 출력이 실제 GPU 텐서로 탈바꿈하는 자리

### 73.4.1 배치와 메타데이터 생성자

스케줄러 출력 객체에서 출발해 실제 토큰 수(`num_tokens`), 시퀀스 길이 배열, 위치 번호(`positions`), 슬롯·페이지 테이블, 어댑터·문법 메타데이터 텐서를 빚어내는 생성자 코드를 찾는다. 이때 논리적 토큰 수와 그래프 버킷에 맞추려 빈칸을 덧댄 패딩(padded)·갈무리 토큰 수를 반드시 구분한다. 긴 프리필 모양이 정확히 어느 줄에서 조각이나 버킷 크기로 보정·정규화되는지가 `MAP73`의 핵심 승부처다.

### 73.4.2 모델 실행기(model runner) 소비자

모델 실행기가 넘겨받는 구체적인 배치·입력 객체와 GPU 장치 버퍼 갱신 코드를 잇는다. 호스트 CPU 쪽에서 실행 계획을 짜는 단계와 비동기 호스트→장치 복사(`H2D`) 및 장치 버퍼 갱신 단계를 분리하고, CUDA 그래프 재생 경로라면 고정된 정적 버퍼 주소와 매 반복마다 그 주소 안의 내용물을 새로 채워 넣는 생산자를 나란히 적는다.

### 73.4.3 텐서 모양 변환 원장(shape ledger)

```mermaid
flowchart LR
  SO[스케줄러 출력 num_tokens] --> FB[순전파 배치 객체]
  FB --> POS[위치 번호 positions]
  FB --> PT[슬롯 / 페이지 테이블]
  FB --> META[어텐션 메타데이터]
  POS --> MR[모델 실행기]
  PT --> MR
  META --> MR
```

모양 변환 원장에는 `원래 요청 총토큰 → 이번 단계 배정 토큰 → 버킷 패딩 토큰 → 커널 논리 차원`을 한 줄로 나란히 적고, 숫자의 단위가 바뀌는 화살표마다 그 변환을 수행한 코드 주인을 표시한다.

6분 시점에 스케줄러가 내놓은 결과물은 아직 GPU 텐서가 아닌 파이썬 숫자 목록일 수 있다. 중간 어댑터 코드가 요청 ID와 배정 토큰 수를 읽어 위치 텐서, 슬롯 매핑, 페이지 테이블을 조립한다. 이 변환 주인을 놓치면 커널 격자(grid)가 보는 `num_tokens`와 스케줄러 예산이 말하는 `num_tokens`를 똑같은 숫자로 착각하게 된다.

`MAP73`의 구체적 예시를 보자. 총 `32,769` 토큰짜리 긴 프롬프트가 스케줄러에서 `8,192` 토큰 조각으로 잘려 선택됐고, CUDA 그래프 버킷 규격에 맞추느라 `8,256` 행으로 패딩됐다고 하자. 뒤따르는 커널 선택기가 들여다보는 숫자가 원래 요청 길이 `32,769`인지, 배정 조각 `8,192`인지, 패딩된 `8,256`인지 확인해야 한다. 이 세 숫자를 뭉뚱그려 모두 `긴 프리필 길이`라고 부르면 선택기 분기 원인을 엉뚱하게 오진한다.

페이지 크기가 `16` 토큰이라면 `32,769` 토큰 전체를 담는 단순 올림 계산은 `2,049` 페이지(마지막 페이지는 `1` 토큰)지만, 이번 `8,192` 조각이 기존 접두사 캐시 뒤쪽의 어느 물리 페이지 범위를 쓰는지는 런타임 캐시 상태에 달려 있다. 머릿속 산수 계산으로 런타임 페이지 테이블 생성자 확인을 대신하지 않는다. 또한 그래프 재생 경로라면 고정된 `positions` 버퍼 주소만 보지 말고 매 단계 누가 `8,192`개의 새 위치 값을 써 넣는지, 복사 스트림과 그래프 재생 스트림이 다를 때 어떤 완료 이벤트가 순서를 지켜 주는지까지 좌표에 적는다.

## 73.5 9–12분 — 지원 목록(registry)이 아니라 실제로 고르는 유효 선택기를 찾는다

### 73.5.1 선택기에 들어가는 입력 조건들

백엔드 등록부(registry)에 적힌 지원 클래스 목록은 서버가 런타임에 실제로 내린 선택이 아니다. 하드웨어 지원 조건식(capability predicate), 모델·캐시·양자화 자료형, 어텐션 헤드 차원, GPU 세대, 그래프 모드, 그리고 현재 요청 모양이 합쳐져 선택 키(selector key)를 만드는 바로 그 코드 지점을 찾는다.

### 73.5.2 폴백(fallback)과 그래프 모드의 갈림길

아예 지원 불가 거부, 명시적 안전 폴백, 실행 중 컴파일·갈무리(`JIT/compile/capture`), 미리 빌드된 네이티브 경로를 서로 다른 결과로 적는다. 설정 기본값이 최신 백엔드라도 긴 프리필 모양 하나만 조건식에 걸려 느린 기준선 경로로 미끄러질 수 있다. 어떤 경로가 선택됐는지 남기는 로그가 없다면 '최소 계측 추가 후보 빈틈'으로 기록해 둔다.

### 73.5.3 나쁜 선택기 지도를 고친다

`--attention-backend=flashinfer → FlashInfer 커널 실행`이라는 지도는 옵션 문자열 선언과 실제 유효 객체 사이의 검증·폴백 구간을 통째로 지워 버린 나쁜 지도다. 고친 지도는 `옵션·설정 필드 → 정규화된 선택기 입력 → 지원 조건식 → 유효 백엔드 인스턴스 → 그래프 모드·특화 분기`다. 90초 반증법은 선택된 객체를 실제로 생성하는 호출 지점과 조건식이 거짓일 때 빠지는 폴백 분기를 코드에서 직접 여는 것이다.

9분부터는 등록부 선언 파일에서 클래스 이름 구경하는 일을 멈추고 모델 실행기가 정규화된 메타데이터와 설정을 넘겨 유효 객체를 받아 오는 호출 한 곳으로 좁힌다. `MAP73`에서 맞붙는 두 경쟁 가설은 '선택기 경로 변경'과 '앞단 대기열 변경'이다. 새 버전에서 유독 긴 프리필만 기준선 백엔드로 폴백했다면 선택 경로 이벤트와 느려진 요청 집단이 정확히 포개져야 한다. 백엔드는 그대로인데 그래프 모드가 전체 갈무리(`FULL`)에서 즉시 실행(`NONE`)으로 떨어졌다면 갈무리 자격 조건식을 본다. 둘 다 그대로인데 스케줄러 조각 크기만 줄었다면 선택기 가설은 우선순위에서 내려간다.

```mermaid
flowchart TD
  C[설정 요청값] --> N[정규화된 선택기 입력]
  N --> P{지원 조건식 통과?}
  P -->|지원됨| E[유효 백엔드 객체]
  P -->|미지원| F[폴백 + 사유 코드]
  E --> G{그래프 갈무리 가능?}
  G -->|예| K[그래프 키 / 특화 경로]
  G -->|아니오| X[즉시 실행 경로]
```

위 그림의 마름모마다 실제 코드의 조건식 위치가 적혀 있지 않다면 그냥 예쁜 개념도일 뿐이다. 선택된 클래스 이름만 보이고 내부 특화 키가 안 보이면 최소 계측 후보로 빈틈 칸에 적되, 개별 요청 ID를 모니터링 지표 라벨로 박아 넣어 시계열 데이터베이스를 터뜨리는 방식은 절대 쓰지 않는다.

## 73.6 12–15분 — 네이티브 실행 등록 뒤 응답이 돌아오는 길

### 73.6.1 파이썬·C++ 바인딩에서 커널 실행 등록까지

파이썬·C++ 바인딩, 작업 공간과 실행 계획(`workspace/plan`), 네이티브 분기 선택기, 그리고 실제 CUDA 커널이나 집합 통신을 스트림에 올리는 마지막 구체 경계를 찾는다. 15분 안에 커널 내부의 스레드 격자와 블록 수식을 한 줄씩 다 해독하려 들지 말고, 논리 차원, 포인터·보폭·작업 공간 소유자, 실행 스트림만 또렷이 기록한다.

### 73.6.2 스트림에 올린 것(enqueue)은 계산이 끝난 것(completion)이 아니다

커널 실행 함수(`launch`)가 파이썬이나 C++로 즉시 반환됐다고 해서 GPU 계산이 끝났다고 적지 않는다. 실제 연산 완료와 비동기 오류가 어느 동기화 지점, 이벤트 대기, 혹은 뒤따르는 의존 연산에서 관측되는지 표시하고, 출력 텐서가 로짓 처리·샘플링·역토크나이저를 거쳐 스트리밍 응답으로 나가는 귀환 소비자 사슬을 한 줄로 잇는다.

### 73.6.3 완성된 15분 조사 시간표

```mermaid
gantt
  title MAP73 조사 시간 예산
  dateFormat X
  axisFormat %M
  section map
  ingress/identity :0, 3
  queue/transition :3, 3
  batch/runner :6, 3
  selector/effective path :9, 3
  native/completion/return :12, 3
```

엄격한 3분씩의 시간 제한은 대충 얕게 보고 넘어가려는 꾀가 아니다. 아직 확인하지 못한 가지를 정직하게 빈틈(`gap`)으로 남겨 두고, 이어질 두 시간짜리 정밀 조사의 탐색 공간을 한 줌으로 묶어 두기 위한 정지 규칙(stop rule)이다.

12분 구간에서는 파이썬 래퍼 함수 이름을 곧바로 GPU 커널 이름인 양 부르는 습관을 멈춘다. 래퍼가 실행 계획과 작업 공간을 만든 뒤 커스텀 연산자나 C++ 바인딩을 부르고, 그 아래 네이티브 분기기가 다시 세부 특화 커널을 고르는 다단계 구조가 흔하기 때문이다. 지도는 내 눈으로 직접 확인한 마지막 구체 심벌까지만 실선으로 긋고 그 아래는 점선 빈틈으로 남긴다. 격자 크기 `(128, 32, 1)` 같은 숫자를 보았더라도 `x`축이 토큰 타일인지 배치 차원인지 런처 매핑 코드를 확인하기 전에는 지레짐작해 적지 않으며, 귀환 경로에서는 `TTFT` 시각 도장이 커널 완료 직후, 토큰 샘플링 직후, 네트워크 소켓 쓰기 직후 가운데 정확히 어디서 찍히는지 표시한다. 15분 종료 시점에 실제 CUDA 커널 함수 이름까지 못 내려갔더라도 `래퍼 → 바인딩 확인 완료; 네이티브 분기 미확인; 다음 검색 범위 = 커스텀 연산 등록부와 CUDA 런처; 영향 = 유효 커널 귀속`이라고 적으면 어설프게 추측한 커널 이름보다 백배 더 유익하다.

## 73.7 현장에서 가장 흔한 지도 작성 실패 열 가지를 90초 안에 반증하기

### 73.7.1 실패 1–5: 입구와 선택기에서 길을 잃는 경우

README에 실린 아키텍처 그림을 실제 함수 호출 그래프로 믿으면 고정된 라우트 핸들러 참조 검색으로 30초 안에 반증한다. 프로그램 시작점인 `main` 함수부터 깊숙이 읽어 내려가다 길을 잃으면 공개 웹 경로의 엔진 제출 참조로 되돌아온다. 구버전 유산 코드나 CPU·테스트 코드가 섞이면 런타임 경로 조건식과 실제 호출 지점을 확인하고, 설정 변수 선언부에서 멈췄다면 그 필드를 읽고 상태를 고치는 소비자를 찾는다. 지원 등록부(registry)의 목록을 실제 런타임 선택으로 읽었다면 객체가 생성되는 분기문을 찾는다.

첫 번째 실패의 대표적인 나쁜 지도는 `API → 스케줄러 → GPU`라고 적힌 README 화살표다. 이 뭉뚱그린 그림 한 장으로는 토크나이저 프로세스와 엔진 제출 큐가 같은 스레드의 동기 호출인지 프로세스 간 비동기 전달인지조차 알 수 없다. 30초 동안 라우트 핸들러가 실제로 부르는 구체적인 클라이언트·엔진 메서드를 열어 본다. 직접 파이썬 함수를 부르는 것이 아니라 프로세스 간 소켓 송신(`IPC send`)이라면 바로잡은 연결선에 직렬화되는 메시지 자료형과 반대편 수신 측 빈틈을 적어 넣는다.

두 번째 실패는 명령줄 진입점 `main`에서 객체가 조립되는 과정을 위에서 아래로 끝없이 따라가다 정작 문제의 요청 한 건을 놓쳐 버리는 경우다. 45초 반증법은 이미 알고 있는 웹 경로 문자열이나 입력 규약 자료형의 참조 검색을 통해 곧장 요청 핸들러로 점프하는 것이다. `main` 함수는 서버가 어느 런타임 경로를 켜고 떴는지 확인하는 증거로만 남겨 두고, 요청의 상태 변경은 반드시 핸들러 이후 구간에서 찾는다.

세 번째 실패는 클래스 이름만 똑같은 구버전 유산 스케줄러와 현재 CUDA V1 스케줄러의 코드를 한 사슬에 섞어 버리는 일이다. 바로잡은 지도에는 실제 프로세스·클래스 생성 지점과 고정된 설정 조건식을 함께 붙인다. 만약 60초 안에 유효 스케줄러 인스턴스를 만드는 호출 지점을 못 찾았다면 두 갈래를 나란히 병렬 후보로 남겨 둘지언정 서로 다른 클래스의 메서드를 하나의 호출 사슬에 이어 붙이지 않는다.

네 번째 실패는 `--attention-backend` 인자를 읽어들이는 명령줄 해석기(parser) 줄을 가리켜 '선택기'라고 부르는 일이다. 해석기는 바깥 문자열을 설정 객체의 필드에 담아 둘 뿐 런타임에 실제로 돌아갈 객체를 고르지 않을 때가 많다. 그 설정 필드를 참조하는 곳들을 따라가 유효성 검증·보정, 선택기 조건식, 실제 객체 생성 줄을 찾는다. 15분 안에 다음 소비자가 보이지 않으면 옵션의 세부 의미는 74장의 두 시간 추적 질문으로 깨끗이 넘긴다.

다섯 번째 실패는 백엔드 등록부에 `FlashInfer` 이름이 등록되어 있으니 `MAP73` 요청도 당연히 `FlashInfer`로 돌았을 것이라 적어 넣는 일이다. 90초 동안 모델 실행기의 선택기 호출과 지원 조건식이 거짓일 때 빠지는 폴백 분기를 열어 본다. 실제 그 경로가 선택됐다는 런타임 증거가 없다면 '지원 가능한 후보(`supported candidate`)'와 '실제 선택 미확인(`effective unknown`)'을 엄격히 구분해 적는다.

### 73.7.2 실패 6–10: 대기열·단위·네이티브 완료에서 착각하는 경우

대기열 그릇 변수만 찾고 멈췄다면 실제로 요청을 넣고 빼는 호출자를 찾는다. 스케줄러 토큰 수와 커널 격자 단위를 같은 숫자로 보았다면 중간 단위 변환 생성자를 찾는다. 파이썬 래퍼를 곧바로 GPU 커널이라 불렀다면 네이티브 바인딩과 모듈 심벌까지 한 계단 더 내려가고, 스트림 등록(`enqueue`)을 연산 완료(`completion`)라 불렀다면 이벤트·동기화·오류 관측자를 찾는다. 빈칸을 어림짐작으로 메웠다면 즉시 `미확인 + 범위가 좁혀진 다음 검색 + 영향`으로 되돌려 놓는다.

여섯 번째 실패의 나쁜 지도는 `waiting deque` 같은 그릇 변수를 스케줄러 책임자로 적는 것이다. 그릇 자체는 스스로 상태를 바꾸지 못한다. 요청을 추가·제거·선택하는 호출자 함수, 요청 상태 필드 변경, 시각 도장 기록 줄을 한 묶음으로 이어야 한다. 45초 안에 큐에서 꺼내거나(`pop`) 선택 집합을 조립하는 참조를 찾아 다음 소비자 자료형을 적는다.

일곱 번째 실패는 스케줄러가 배정한 `num_tokens=8192`를 GPU 커널 격자의 토큰 차원에 그대로 베껴 적는 것이다. 중간 배치 생성자가 그래프 버킷에 맞추려 `8,256`으로 패딩하거나 타일 개수 `65`개로 단위를 바꿀 수 있다. 60초 반증법은 변수 선언부가 아니라 스케줄러 출력을 읽는 소비자와 단위 변환 코드 줄을 직접 찾는 것이며, 단위를 아직 확인하지 못했으면 화살표 위에 `논리 단위 → 미확인`이라고 솔직하게 적는다.

여덟 번째 실패는 `FlashInferWrapper.run`이나 PyTorch 연산자 이름을 곧바로 CUDA 커널 심벌이라 적는 것이다. 래퍼 안쪽에서 부르는 커스텀 연산자나 C++ 모듈 호출을 찾아 연산자 등록부와 네이티브 소스 쪽으로 한 단계 내려간다. 90초 안에 끝까지 못 내려갔다면 바인딩 좌표까지만 실선으로 긋고 네이티브 분기는 점선 빈틈으로 남긴다.

아홉 번째 실패는 커널 실행 API가 호스트로 반환된 시각을 GPU 연산 완료 시각으로 쓰는 것이다. CUDA 스트림에 작업을 올린 뒤 출력 소비자가 같은 스트림에서 순서대로 읽는지, 별도 이벤트 대기나 명시적 동기화가 끼어 있는지 확인한다. 비동기 오류를 포착하는 관측 코드가 다른 함수 호출에 떨어져 있다면 실행 등록과 완료 관측을 별도 좌표로 분리해 적는다.

열 번째 실패는 지도 완성도를 높여 보이려고 모르는 칸을 그럴듯한 추측으로 메우는 일이다. 올바르게 고친 빈틈 칸은 반드시 **구체적 질문, 범위가 제한된 검색 심벌, 판정에 미치는 영향** 세 요소를 갖춘다. 막연히 `커널 미확인`이라 적는 것보다 `선택된 백엔드 순전파의 커스텀 연산 등록부 → CUDA 런처 추적; 영향 = TTFT 지연 구간 귀속`이라고 적어야 다음 두 시간 조사가 헤매지 않고 즉시 출발한다.

```mermaid
flowchart TD
  B[의심스러운 지도 주장] --> Q{30–90초 반증 검색}
  Q -->|실제 참조·호출 확인| C[바로잡은 책임 연결선]
  Q -->|단순 import·이름만 존재| G[명시적 증거 빈틈]
  G --> N[범위가 좁혀진 다음 질문]
```

## 73.8 MAP73 완성 작업 기록지와 두 시간 인계 질문

이 절에 실린 YAML 기록지는 첫 화면에서 모든 칸을 빈틈없이 다 채워 넣으라는 압박용 양식이 아니다. 앞에서 따라온 긴 문맥 `TTFT` 회귀 사건의 다음 질문을 두 시간 정밀 조사로 매끄럽게 넘겨주는 **인계서**다. 15분 안에는 요청 `map73-i4`가 입구에서 스케줄러로 넘어갔고, 배정된 조각이 `8,192` 토큰이며 실행기에서 패딩된 행 수가 `8,256`이라는 경로까지만 확실히 닫혀 있다. 실제로 선택된 유효 백엔드·그래프 모드와 네이티브 완료 관측자는 아직 모른다.

읽을 때는 먼저 `coordinates.ingress`, `coordinates.admission_scheduler`, `coordinates.batch_runner` 세 칸을 따라가며 현재 소스 코드로 확정된 소유권 사슬을 확인한다. 그다음 `selector`와 `native_launch`에 적힌 `unknown`(미확인)을 본다. 여기서 `unknown`은 지도 작성 실패가 아니라, 15분 정적 추적만으로는 확정할 수 없어 다음 조사 질문으로 안전하게 가두어 둔 경계다.

완성된 상류 경로를 한 문장으로 먼저 읽어 보자. 요청 `map73-i4`는 고정된 웹 라우트에서 엔진 제출 함수로 넘어갔고, 스케줄러가 대기·실행 큐 소유자로서 `8,192` 토큰 조각을 계획했으며, 모델 실행기는 `8,256`개의 패딩된 행과 페이지 테이블 메타데이터를 소비한다. 즉 15분 지도의 확인된 종착점은 "어떤 네이티브 커널이 돌았다"는 추측이 아니라 `model_runner`다. 그 아래의 선택기와 완료 관측자는 `gaps`의 두 질문이 이어받는다.

### 73.8.1 바로잡은 최소 실행 지도

```yaml
scope: {symptom: long-context TTFT, source_revision: fixed, runtime_lane: CUDA, exclusions: [legacy, CPU, tests]}
coordinates:
  ingress: {symbol: pinned_route, identity: request_incarnation, next: engine_submit}
  admission_scheduler: {owner: scheduler, queues: [waiting, running], transitions: [admit, schedule, finish]}
  batch_runner: {producer: scheduler_output_adapter, metadata: [num_tokens, positions, page_table], consumer: model_runner}
  selector: {inputs: [long_prefill_shape, dtype, heads, device, graph_mode], effective_choice: unknown, fallback: unknown}
  native_launch: {binding: unknown, op_or_kernel: unknown, stream: unknown, completion: unknown}
  return_path: {sampling: sampled_token, output_owner: engine_stream, cancellation: abort_callback}
gaps:
  - {question: effective selector for long prefill, bounded_search: selector call references, impact: latency path}
  - {question: enqueue completion owner, bounded_search: stream/event consumer, impact: attribution}
next_two_hour_question: long-prefill normalized key→effective backend/graph mode→queue/prefill timestamp divergence
```

이제 이 지도를 실제 사고 증거와 대조한다. 긴 문맥 요청의 입구 신분은 `map73-i4`, 스케줄러 대기열 진입 시각은 `q_enter`, 배정된 조각은 `8,192`, 실행기 패딩 행 수는 `8,256`이다. 시작 로그에 찍힌 백엔드 문자열은 요청된 설정값일 뿐이므로 유효 선택 칸에 복사해 넣지 않는다.

`TTFT` 악화가 대기열 이전인지 이후인지 가르려면 `q_enter → 배정 완료`, `배정 완료 → 실행기 출발`, `실행기 출발 → 첫 토큰 출력` 각 시각 도장을 찍는 코드 주인을 지도에 붙인다. 서로 다른 프로세스 시계라면 67장에서 다룬 시계 불확실성을 그대로 유지한다. 15분 지도는 지연 시간 숫자를 직접 계산하는 대신 각 시간 구간의 책임 주인을 찾아 놓는다.

맞붙는 첫 번째 경쟁 가설은 새 버전에서 긴 프리필 조각 예산이 줄었다는 가설로, 배정 토큰 수와 반복 횟수 변화를 예측한다. 두 번째는 백엔드·그래프 폴백 가설로, 유효 선택기 이벤트와 실행기·네이티브 구간 소요 시간 증가를 예측한다. 세 번째는 스트림 등록 이후 완료 확인·반환 지연 가설로, 대기열과 실행기 로컬 시간은 정상인데 출력 소비자 연결선만 늘어질 것이라 예측한다.

지도 한 장만으로 어느 가설도 성급히 확정하지 않는 대신 두 시간 질문을 딱 세 개의 하위 질문으로 묶어 둔다. ① 스케줄러 출력 생성자에서 긴 프리필 조각이 구버전과 신버전 사이에 어떻게 달라졌는가? ② 선택기가 그 모양을 받아 어떤 백엔드·그래프 키를 만들었는가? ③ 선택된 네이티브 연산 완료부터 `TTFT` 시각 도장까지 어느 연결선이 길어졌는가? 완성된 지도에는 직접 호출·상태 변경(강한 기준점), 클래스·임포트(후보), 런타임 선택 로그(실행 증거), README(설계 배경)의 등급을 매겨 서로 다른 등급을 똑같은 실선으로 그리지 않는다.

### 73.8.2 지도 합격선과 시간대별 사건 해부

`MAP73`을 구체적인 사건 기록으로 끝까지 닫아 보자. 배포 직후 긴 프롬프트 집단의 `TTFT p95`가 `1.8초`에서 `4.9초`로 치솟았고 짧은 프롬프트와 토큰 간 지연(`ITL`)은 거의 변하지 않았다고 하자. 운영 로그에는 기동 시점 메시지인 `attention_backend=flashinfer` 한 줄만 보인다. 이 메시지는 요청됐거나 생성된 백엔드 단서일 뿐 요청별 실제 실행 증거가 아니다. 조사자는 전체 평균을 뒤지는 대신 `map73-i4` 한 건을 골라 구버전·신버전의 동등 요청과 맞비교한다.

**0–3분 산출물**: 공개 입력은 채팅 규약 객체이고 렌더러·토크나이저를 지나 정규화 엔진 요청이 된다. 클라이언트 요청 ID는 재시도 시 재사용될 수 있으므로 서버 환생 번호 `map73-i4/a1`을 결합 키로 삼는다. vLLM 경로라면 `AsyncLLM.add_request`가 정규화 요청을 엔진 코어와 출력 수집기에 연결하고, SGLang 경로라면 토크나이저 관리자의 소켓 송신과 스케줄러 수신이 프로세스 경계다. 실제 사건에서는 현재 배포된 단 하나의 스택만 고정하며 네 프레임워크 산책을 한 호출 그래프로 섞지 않는다.

이 시점의 나쁜 지도는 `POST /chat → FlashInfer`이고, 바로잡은 지도는 `규약 요청 → 렌더링·토큰화 → 정규화 엔진 신분 → 코어 입장`이며 아직 백엔드 화살표는 긋지 않는다. 첫 빈틈은 "코어 입장 수신자가 이 환생 요청을 언제 대기 상태에 넣는가?"이고 검색 범위는 정규화 요청 자료형의 소비자 참조와 대기열 상태 변경 줄이며 영향은 네트워크·토크나이저 지연과 순수 스케줄러 대기의 경계를 가르는 것이다.

**3–6분 산출물**: 입장과 스케줄링을 분리해 구버전(`old`)과 신버전(`new`) 원장을 나란히 적는다.

| 상태 좌표 | 구버전(old) | 신버전(new) | 해석 전 주의 사항 |
|---|---:|---:|---|
| 정규화 요청 제출 | 0 ms | 0 ms | 동일 프로세스 시계 기준 |
| 대기열 등록 이벤트 | 4 ms | 5 ms | 입장 지연 차이는 1 ms로 미미함 |
| 첫 스케줄링 선택 | 21 ms | 24 ms | 대기열 체류 증가는 3 ms뿐임 |
| 배정된 프리필 조각 | 8,192 tokens | 8,192 tokens | 전체 요청 길이와 엄격히 구분 |
| 프리필 반복 횟수 | 5 | 5 | 스케줄러 예산 축소 가설 약화 |

이 표를 보면 `4.9초` 지연을 스케줄러 대기열 탓으로 돌릴 수 없다. 대기열 증가는 `3 ms`뿐이고 조각 크기와 반복 횟수도 똑같다. 물론 이벤트 생산자가 같은 의미와 시계를 쓰는지는 코드에서 확인해야 하며, 구버전·신버전 요청의 접두사 캐시 적중률과 KV 할당 결과까지 동등한지 확인한 뒤 스케줄러 예산 축소 가설을 완전히 기각한다.

**6–9분 모양 변환 원장**: 여기서 결정적인 차이가 드러난다. 구버전의 스케줄러 출력은 논리 토큰 `8,192`개이고 실행기가 준비한 행 수도 `8,192`였는데, 신버전은 논리 토큰은 `8,192`로 똑같은 채 그래프 입력 버킷만 `8,256` 행으로 바뀌었다고 하자. 전체 프롬프트 `32,769`, 이번 조각 `8,192`, 패딩된 `8,256`을 별도 필드로 적되 `+64` 행만 보고 성급히 범인으로 단정하지는 않는다. 패딩은 그래프 재사용을 열어 주어 오히려 속도를 높일 수도 있고 반대로 어떤 지원 조건식 한도를 넘겨 폴백을 부를 수도 있기 때문이다. `8,192 → 8,256` 변환 코드 줄과 버킷 반올림 조건식을 강한 기준점으로 찍고, 정적 버퍼 주소 재사용 시 유효 토큰 마스크와 복사 스트림·재생 스트림 사이의 완료 이벤트 순서도 빈틈 칸에 남겨 둔다.

**9–12분 선택기 원장**: 요청됨·자격 있음·선택됨·실제 실행됨을 네 칸으로 가른다.

| 선택 단계 | 확보한 증거 | MAP73 기록 등급 |
|---|---|---|
| 요청된 설정(requested) | 시작 로그 `flashinfer` | 설정 요청 확인(`config_requested`) |
| 지원 자격(eligible) | 자료형·헤드 차원·장치는 지원 범위 안 | 부분 자격 확인(`capability_partial`) |
| 선택된 그래프 모드 | 구버전 `FULL`, 신버전 `NONE` 폴백 후보 | 소스 조건식 대조 필요 |
| 실제 실행된 연산자 | 요청별 실행 이벤트 로그 없음 | 미확인(`unknown`) |

새로 패딩된 `8,256` 모양이 갈무리된 그래프 키에 없어 즉시 실행으로 폴백했다는 가설은 매우 유력하지만 아직 결론은 아니다. 분기기의 선택 모드와 폴백 사유를 소스 조건식에서 확인하고 최소 계측안을 설계하되, 개별 요청 ID를 시계열 지표 라벨로 넣지 않고 표본 추출 원장에 `(환생 번호, 정규화 모양, 선택 그래프 모드, 유효 백엔드 클래스, 사유 코드)`를 남기며 전체 지표에는 사유별 카운터와 히스토그램만 둔다.

**12–15분 네이티브 및 귀환 원장**: 선택된 백엔드 순전파에서 바인딩까지만 확인하고 네이티브 특화 커널과 완료 관측자는 아직 못 찾았다면 억지로 `FlashInfer 프리필 커널`이라 채워 넣지 않고 `바인딩 = 커스텀 연산`, `네이티브 분기 = 미확인`, `완료 = 의존 출력 소비자`, `검색 범위 = 커스텀 연산 등록부 → CUDA 런처 → 스트림·이벤트 관측자`로 적는다. 귀환 경로에서 신버전의 `실행기 출발 → 모델 순전파 반환`이 `2.7초` 늘고 그 뒤의 로짓 처리와 첫 스트림 콜백은 구버전과 비슷했다면 출력 직렬화 가설은 약해지지만, 순전파 반환이 암묵적 CUDA 동기화를 유발했는지는 다음 조사 질문으로 남긴다.

```mermaid
sequenceDiagram
  participant A as API / 보정기
  participant Q as 스케줄러
  participant R as 모델 실행기
  participant D as 그래프 분기기
  participant N as 네이티브 / 백엔드
  participant O as 출력 수집기
  A->>Q: map73-i4/a1, 정규화된 요청
  Q->>R: 8192 논리 토큰 배정
  R->>D: 8256행 패딩 버킷 입력
  D-->>R: 유효 그래프 모드 미확인(gap)
  R->>N: 바인딩 확인, 런처 미확인(gap)
  N-->>O: 완료 관측 경계 미확인(gap)
  O-->>A: 샘플링 토큰 / 첫 응답 반환
```

위 순서도에서 실선은 코드 호출과 상태 변경으로 검증된 연결이고 점선은 관측이 부족한 빈틈이다. 그림을 예쁘게 보이려고 점선을 실선으로 바꾸지 않는다. 지금 첫 미완료 경계는 분기기의 유효 선택 결과이므로, 어떤 경로가 선택됐는지도 모른 채 네이티브 커널 소스 수천 줄부터 읽는 헛수고를 피할 수 있다.

이어지는 두 시간 질문은 세 단계로 쪼갠다. **첫 30분**에는 `8,256`을 만든 생성자와 그래프 분기 키 소비자를 찾아 구버전·신버전 차이를 비교한다(변환 로직이 동일하면 패딩 가설 즉시 중단). **다음 45분**에는 유효 백엔드·그래프 객체 순전파에서 커스텀 연산 등록부까지 내려간다(선택 모드가 동일하면 폴백 가설 중단). **마지막 45분**에는 네이티브 런처의 논리 차원·스트림과 출력 소비자의 완료 관측을 잇는다.

완성되어 제출되는 사건 기록철 산출물은 빈칸의 품질까지 다음과 같이 담는다.

```yaml
scope:
  symptom: long-context TTFT p95 1.8s -> 4.9s
  source_revision: pinned old/new pair
  runtime_lane: deployed stack + CUDA
  request: map73-i4/a1
  exclusions: [CPU, tests, legacy, nondeployed stacks]
coordinates:
  ingress:
    owner: public handler -> renderer/tokenizer -> normalized engine request
    identity: server incarnation map73-i4/a1
    mutation: output collector와 core request 등록
  admission_scheduler:
    owner: concrete scheduler
    mutation: waiting admission -> selected request -> SchedulerOutput
    observed: queue interval +3ms; scheduled chunk unchanged at 8192
  batch_runner:
    producer: scheduler-output adapter/input preparation
    mutation: logical 8192 -> prepared bucket 8256
    consumer: CUDA model runner
  selector:
    inputs: [8256 rows, dtype, head_dim, device, graph config]
    requested_backend: flashinfer
    effective_choice: unknown
    fallback: reason event absent
  native_launch:
    binding: selected backend forward/custom-op boundary
    op_or_kernel: unknown
    stream: unknown
    completion: output dependency candidate
  return_path:
    owner: model output -> logits/sampler -> stream collector
    observation: post-forward portion unchanged
anchors:
  - {grade: strong, meaning: ingress identity normalization}
  - {grade: strong, meaning: scheduler token selection mutation}
  - {grade: strong, meaning: runner input state update}
  - {grade: candidate, meaning: requested backend startup log}
gaps:
  - question: 8256 shape가 만든 effective graph mode와 fallback reason은 무엇인가
    bounded_search: dispatcher key producer와 selected result consumer
    impact: 2.7s runner regression의 path attribution
  - question: binding 이후 launcher와 completion observer는 무엇인가
    bounded_search: custom op registration -> CUDA source -> stream consumer
    impact: dispatch, kernel, wait 구간 분리
next_two_hour_question: 8192->8256 normalization이 effective graph/backend path와 completion interval을 어떻게 바꾸었는가
```

이 산출물은 아직 최종 범인을 찍지 않았지만 훌륭한 합격품이다. `backend=flashinfer`라는 약한 시작 로그에서 출발해 대기열 가설을 걸러 내고, 최초 분기 상태를 `8,256` 행 보정으로 좁혔으며, 유효 선택기와 완료 관측자라는 두 미완 연결선을 정확히 남겼기 때문이다. 반대로 `API`, `스케줄러`, `GPU` 같은 뭉뚱그린 명사만 늘어놓거나 구버전 비교 없이 현재 파일만 나열하고 요청 설정을 유효 백엔드로 베껴 적으며 `cudaGraphLaunch` 심벌만 보고 그래프 실행을 단정하는 지도는 화살표가 아무리 많아도 불합격이다.

동료 검토에서는 다섯 질문—① 재시도·스트리밍 신분 구분, ② 대기열 상태 변경 주인, ③ 논리·패딩·커널 차원 분리, ④ 요청·자격·선택·실행 분리, ⑤ 등록 이후 완료·반환 주인—을 점검해 하나라도 "아마도"라는 답이 나오면 점선 빈틈으로 되돌린다. 15분의 목적은 **정확한 불완전성**이다. 마지막으로 나쁜 지도와 바로잡은 지도 대조표 세 줄을 기록지 하단에 붙인다.

| 나쁜 지도(bad map) | 빠져 버린 핵심 의미 | 바로잡은 지도(corrected map) |
|---|---|---|
| HTTP → 모델 | 요청 신분·입장 통제·취소 연결 | 핸들러 → 정규화 요청 → 엔진 제출 |
| 대기열 → GPU | 상태 전이·토큰 예산·배치 생성자 | 큐 소유자 → 선택 조건식 → 스케줄러 출력 → 실행기 어댑터 |
| 백엔드 옵션 → 커널 | 자격 검증·실제 유효 선택·네이티브 분기 | 설정 → 선택기 조건식 → 유효 객체 → 바인딩 → 런처 |

합격 지도는 증상과 무관한 토크나이저 알고리즘이나 모든 모델 아키텍처, CPU 백엔드 폴더를 과감히 제외하며, 다른 동료가 90초 안에 첫 소스 기준점과 다음 빈틈 검색을 그대로 재현할 수 있는지 확인한다.

## 73.9 PID → 컨테이너 → 리비전 → 유효 백엔드 실전 고정 원장

새벽 2시 10분, 쿠버네티스 클러스터의 `/v1/chat/completions` 상위 1% 지연 시간(`p99`)이 직전 배포보다 `38%` 늘어났다. 대시보드에는 서비스 이름 `llm-prod`, 파드 6개, 그리고 `"FlashInfer enabled"`라는 기동 문자열만 있다. 로컬 저장소 체크아웃은 최신 `main`이고 운영 이미지가 어느 커밋에서 만들어졌는지 모른다. 이 절의 목표는 15분 안에 원인을 맞히는 것이 아니라, 느려진 요청 한 건이 실제로 들어간 `PID`, 컨테이너와 불변 이미지 해시, 실행 `argv`·환경·설정, 유효 백엔드·그래프 모드·네이티브 경계를 하나의 증거 묶음으로 고정해 다음 조사자가 1–72장 중 정확한 장으로 곧바로 이동하게 하는 것이다.

### 73.9.1 0–4분: 서비스에서 PID와 불변 리비전까지 고정한다

먼저 증상 요청의 서버 측 신분증과 응답 헤더 또는 추적에서 해당 파드를 찾는다. 직접 연결이 없다면 같은 시각·경로·모델·지연 시간 로그로 좁히되 `'이 파드일 가능성'`으로 표시하며, 6개 파드 중 하나를 임의로 골라 놓고 전체 운영을 대표한다고 쓰지 않는다. 대상이 정해지면 네임스페이스, 파드 UID, 노드, 컨테이너 이름, 재시작 횟수와 기동 시각을 고정한다.

```bash
kubectl -n llm-prod get pod decode-7 -o json > pod.decode-7.json
kubectl -n llm-prod get pod decode-7 -o jsonpath='{.metadata.uid}{"\n"}{.spec.nodeName}{"\n"}{.status.containerStatuses[0].containerID}{"\n"}{.status.containerStatuses[0].imageID}{"\n"}'
kubectl -n llm-prod exec decode-7 -c server -- sh -c 'printf "pid=%s\n" 1; tr "\0" " " </proc/1/cmdline; printf "\n"; sed -n "1,40p" /proc/1/status'
```

컨테이너 안의 `PID 1`이 실제 추론 엔진 프로세스가 아닐 수 있다. 셸이나 초기화 감독 프로세스라면 `/proc/1/task/1/children`과 `ps -eo pid,ppid,lstart,args`로 자식 계보를 확인해 실제 서버 `PID`를 고른다. `pgrep -f vllm` 하나는 보조 프로세스와 워커를 한꺼번에 잡으므로 절대 원장으로 쓰지 않는다. 파드가 재시작되면 파드 이름은 같아도 프로세스 환생 번호가 달라진다.

이미지 태그는 리비전이 아니다. `imageID`의 해시 요약값을 기록하고 배포 파이프라인이 심어 둔 OCI 리비전 라벨이나 이미지 내부 빌드 명세 파일을 읽는다.

```bash
kubectl -n llm-prod exec decode-7 -c server -- sh -c 'test -r /etc/llm-build.json && sed -n "1,120p" /etc/llm-build.json'
crictl inspecti sha256:IMAGE_DIGEST > image.inspect.json
```

`crictl`은 노드 권한과 런타임 접근이 허락될 때만 쓰며 권한이 없다면 불변 `imageID`와 배포 명세를 빈틈과 함께 남긴다. 컨테이너 안에 `.git`이 없다고 바이너리 버전 문자열로 커밋을 추정하지 않으며, 커밋을 끝내 증명하지 못하면 `source_revision=unknown`, `bounded_by=image digest`라고 정직하게 적는다.

4분 시점 점검표는 다음 여섯 칸이다.

```yaml
target:
  request_incarnation: req-73-a2
  pod_uid: null
  node: null
  container_id: null
  image_digest: null
  pid_start: null
source_revision:
  value: null
  evidence: null
  confidence: unknown
```

### 73.9.2 4–8분: 선언된 희망 설정과 살아 있는 프로세스 상태를 갈라 놓는다

`Deployment` YAML은 희망 상태이고 `/proc/<pid>`는 살아 있는 프로세스의 실제 관측이므로 양쪽을 모두 보존한다. 롤아웃 도중 구버전·신버전 파드가 섞여 있으면 Git 저장소의 설정 파일만 읽어서는 문제 파드의 실제 `argv`를 알 수 없다.

```bash
kubectl -n llm-prod get deploy llm-decode -o yaml > deploy.llm-decode.yaml
kubectl -n llm-prod get pod decode-7 -o yaml > pod.decode-7.yaml
kubectl -n llm-prod exec decode-7 -c server -- sh -c 'tr "\0" "\n" </proc/ACTUAL_PID/environ' > process.environ.txt
kubectl -n llm-prod exec decode-7 -c server -- sh -c 'tr "\0" " " </proc/ACTUAL_PID/cmdline' > process.cmdline.txt
```

환경 변수에는 인증 토큰과 비밀키가 들어갈 수 있으므로 원본은 접근 통제된 장애 저장소에 두고 공유 산출물에는 `CUDA_VISIBLE_DEVICES`, 엔진 플래그, 모델 경로, 양자화, 어텐션 백엔드, 그래프 모드, 스케줄러·캐시·분산 설정 같은 허용 목록 키만 남기며 비밀값은 삭제한다. 값이 비어 있는 것도 기본값 적용 신호이므로 해당 버전 해석기와 이어야 한다. `ConfigMap` 역시 이름만 적지 않고 리소스 버전, 마운트 파일 체크섬, 프로세스 재적재 여부를 구분하며, 기동 시 정규화 덤프나 유효 설정 조회 경로가 있으면 비밀값을 가린 뒤 가장 강한 런타임 근거로 쓴다.

GPU 역시 문제 `PID`가 실제로 어느 물리 장치를 점유하는지 고정한다.

```bash
kubectl -n llm-prod exec decode-7 -c server -- nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name,used_memory --format=csv,noheader
kubectl -n llm-prod exec decode-7 -c server -- nvidia-smi -L
```

컨테이너 `PID` 이름공간과 호스트 `PID`가 다를 수 있으므로 이름공간 대응 여부를 적고, 텐서 병렬 워커가 여러 프로세스면 랭크별 `PID`, `GPU UUID`, `argv`를 표로 만들어 앞단 웹 서버 `PID`만 잡고 정작 커널 소유자를 놓치는 실수를 막는다.

8분 점검표는 선언과 실측을 나란히 대조한다.

| 확인 좌표 | 배포 선언(desired) | 실행 중 관측(running observation) | 판정 기준 |
|---|---|---|---|
| 컨테이너 이미지 | 태그 `prod` | 해시 요약 `sha256:…` | 해시 요약 기준 채택 |
| 엔진 실행 옵션 | Helm 설정값 | 프로세스 `argv` | 실제 `argv` 우선 |
| 환경 변수 | 파드 명세서 | `/proc/PID/environ` | 비밀값 가림 후 차이 대조 |
| 마운트 설정 파일 | `ConfigMap` 이름 | 마운트 파일 체크섬 | 프로세스 재적재 여부 빈틈 확인 |
| CUDA 물리 장치 | 리소스 제한 숫자 | 랭크 → `GPU UUID` | 런타임 실제 매핑 채택 |

### 73.9.3 8–12분: 유효 백엔드와 그래프·네이티브 경계를 증명한다

기동 로그의 `"FlashInfer available"`은 설치 가능성만 말할 뿐 느린 요청이 그 백엔드를 탔다는 증거가 아니다. 그렇다고 로그를 더 찍겠다고 운영 파드를 무작정 재시작하지 않고 현재 로그 수준에서 확인 가능한 정규화 설정, 프로파일러 주석, 추적 스팬과 고정 소스 좌표를 먼저 모은다.

```bash
kubectl -n llm-prod logs decode-7 -c server --since=20m > decode-7.20m.log
rg -n 'backend|fallback|cuda.?graph|capture|replay|kernel|request_id' decode-7.20m.log
```

검색 결과는 확정 증거가 아니라 후보다. 임포트 오류 뒤 `flash_attn` 폴백이 일어났을 수 있고 갈무리 완료 로그는 다른 버킷일 수 있으므로 시각, `PID`/랭크, 요청·버킷 신분과 결합 가능한지 본다. 런타임 추적으로 유효 백엔드가 끝내 드러나지 않으면 실제 이미지 커밋 체크아웃(`SOURCE_ROOT`)에서 옵션 문자열 → 정규화 필드 → 선택기 심벌 → 폴백 사유 순서로 최소 검색을 돌린다(최신 `main` 검색 결과는 `다른 리비전 후보`로 격리한다).

```bash
rg -n 'attention_backend|attention-backend' SOURCE_ROOT
rg -n 'fallback|supports.*head|device_capability|graph' CANDIDATE_SELECTOR_FILES
rg -n 'register.*op|torch\.ops|launch|run\(' EFFECTIVE_BACKEND_FILES
```

그래프는 단순 `켬/끔`이 아니라 문제 요청의 실제 모드(`FULL / PIECEWISE / NONE`), 원래 토큰 수와 버킷 크기, 실행 객체 세대와 폴백 사유로 적는다. 커널 증거 강도는 **강함**(요청·랭크 추적과 런처 심벌 직접 연결), **중간**(유효 백엔드와 모양 특화까지 확인, 네이티브 심벌만 빈틈), **약함**(설치 라이브러리나 기동 로그만 확인) 세 단계로 표시해 약한 증거를 강한 단정 문장으로 부풀리지 않는다.

```yaml
effective_path:
  request: req-73-a2
  rank: 0
  requested_backend: flashinfer
  selected_backend: flashinfer
  fallback_reason: none
  graph: {mode: piecewise, raw: 8192, bucket: 8256, generation: unknown}
  wrapper: file.py:Symbol
  native_boundary: custom_op_name
  kernel_symbol: unknown
  confidence: medium
```

### 73.9.4 12–15분: 한 장의 사건 산출물과 다음 장 분기로 닫는다

마지막 3분에는 추가 검색을 멈추고 확보한 사실들을 `MAP73-incident.yaml`로 묶어 원본 파일·수집 시각과 연결한다.

```yaml
incident: MAP73-20260823-0210
symptom: long-context TTFT p99 +38 percent
request: {client_id: redacted, incarnation: req-73-a2, pod_uid: UID}
runtime:
  container_id: runtime://ID
  image_digest: sha256:DIGEST
  source_revision: {value: COMMIT_OR_UNKNOWN, confidence: strong_or_bounded}
  process: {pid: 417, start: TIME, argv_artifact: process.cmdline.txt}
  ranks: [{rank: 0, pid: 417, gpu_uuid: GPU-UUID}]
config:
  desired: deploy.llm-decode.yaml
  observed: {argv: process.cmdline.txt, env: process.environ.redacted.txt}
request_path:
  ingress: SYMBOL
  scheduler_transition: SYMBOL
  batch_producer: SYMBOL
  effective_backend: VALUE
  graph_mode_bucket: VALUE
  native_boundary: SYMBOL_OR_GAP
  completion_owner: SYMBOL_OR_GAP
next_question: null
```

확인된 최초 불일치가 '긴 프리필 조각이 `16,384`에서 `8,192`로 줄었고 백엔드와 그래프 버킷은 동일'이라면 다음 질문은 스케줄러 예산 생성자이므로 26–32장과 68장의 대기열 시간선으로 이동한다. '스케줄러 모양은 같은데 `FlashInfer`에서 기준선으로 폴백'이면 45·53·70장으로, '페이지 테이블 내용물 세대 불일치'면 34–39장과 70장으로, '등록 뒤 완료만 늘어짐'이면 43·47·56·59·71장으로 곧장 간다. 소스 리비전을 끝내 증명하지 못했다면 커널 추측 대신 이미지 빌드 계보 담당자에게 `해시 → 빌드 → 커밋` 연결을 먼저 요청한다.

**실제 채워진 완주 결과**: 14분 31초 만에 `MAP73-a2`는 파드 UID `u7`, 이미지 해시 `d91`, 서버 `PID 417`, 워커 0번 랭크 `PID 502`, 동일 커밋 `r73`을 고정했고, 실측 `argv`와 추적에서 스케줄러 `8,192` 토큰 → 실행기 `8,256` 버킷 → 유효 백엔드 `FlashInfer`, 그래프 모드 `PIECEWISE`, 커스텀 연산 등록부까지 중간 확신도로 확인했다. 직전 정상 파드 `u3`(`r72`)의 산출물과 비교해 보니 백엔드와 버킷은 똑같고 오직 스케줄러 프리필 예산만 `16,384`에서 `8,192`로 달랐다! 그 덕분에 잘못된 커널 조사를 즉시 보류하고 예산 보정 생성자와 대기열 구간 조사로 직행할 수 있었다.

이때 **서로 다른 실행 세대의 증거를 짜깁기하는 실수**(옛 파드 `u3`의 기동 로그 + 새 파드 `u7`의 `/proc` + 미배포 `r74` 소스, 혹은 0번 랭크 로그와 3번 랭크 프로파일러 심벌의 무분별한 결합, 15분 도중 재시작된 파드의 이전 로그와 현재 `/proc` 결합)와 **명령 실패 시 운영 컨테이너에 즉석 도구를 깔거나 재시작해 변수를 추가하는 실수**를 철저히 막는다. 15분 종료 판정은 **초록불**(단일 시간축 완결 및 다음 질문 1개), **황색불**(`PID`·리비전 고정 및 범위가 좁혀진 빈틈과 최소 계측 위치 특정), **빨간불**(`PID`/리비전 미고정 또는 세대 혼합 — 그럴듯한 그림으로 포장 금지)로 나누며, 파일별 `SHA-256`·수집 명령·`UTC` 시각·가림 여부를 담은 산출물 명세서를 남겨 파드가 교체된 뒤에도 새 수집 세대와 안전하게 비교할 수 있게 한다.

## 73.10 근거 등급과 사건 인계 규율

### 73.10.1 고정된 소스 리비전과 네 프레임워크의 번역표

이 장은 vLLM `770a0d5eab903ce8c34f7fd24334cb190dabae94`, SGLang `48602b700b00aab999a28a1925c8012bec4c604a`, llama.cpp `bb4caa7540188872173c44d161602d9271386413`, 그리고 Transformers 고정 커밋 `550d7b3834670483a4df436541272c055dc364bf`를 사용한다. 각 작업 기록지의 심벌마다 40자리 커밋과 정확한 `#Lx-Ly` 줄 범위를 붙이며, SGLang의 추상 부모 실행기를 실제 그래프 재생 구현으로 과장하거나 Transformers 래퍼를 CUDA 커널로 부풀리지 않는다.

네 프레임워크 산책을 나란히 읽을 때는 공통 명사를 공통 구현으로 착각하지 말아야 한다. vLLM의 스케줄러는 요청별 계산 완료 토큰 카운터와 전역 토큰 예산을 조율하는 연속 배칭 책임자다. SGLang의 스케줄러와 `ScheduleBatch`는 프로세스 간 소켓 인계와 단계별 실행기를 품은 별도 수명 모델을 가진다. llama.cpp의 백엔드 스케줄러는 이미 만들어진 `ggml` 연산 그래프를 장치별로 쪼개고 계산하는 실행 주체이지 HTTP 입장 대기열 스케줄러가 아니다. Transformers 핵심 생성 경로에는 서비스 수준의 연속 배칭 스케줄러가 없으며 생성 루프 상태가 매 반복 단계를 직접 소유한다. 이 네 가지 구조 차이를 지워 버리면 비교표는 단순해져도 실전 디버깅에는 전혀 쓸 수 없게 된다.

| 비교 좌표 | vLLM V1 | SGLang | llama.cpp | Transformers |
|---|---|---|---|---|
| 입구 신분증 | 정규화된 엔진 요청 객체 | 토크나이저·라우터 `rid`와 프로세스 간 인계 | 서버 태스크·슬롯에서 마이크로배치(`ubatch`) 결합 | 로컬 함수 입력과 `model_kwargs` |
| 반복 단계 소유자 | 토큰 예산 스케줄러 스텝 | 요청 수명 상태와 `ScheduleBatch` | 그래프 조립 및 백엔드 연산 호출 | 생성 루프(`generate`)의 스텝 |
| 모델 입력 상태 변경 | 상주 실행기 배치 상태 갱신 | `ForwardBatch`와 단계별 그래프 버퍼 | `ubatch` → 그래프 매개변수와 노드 | 입력 슬라이스와 `cache_position` 갱신 |
| 선택기 경계 | 그래프 분기기와 어텐션 선택기 분리 | 구체 단계 실행기와 백엔드 인스턴스 | 노드별 백엔드 배정과 CUDA 연산 분기 | 어텐션 인터페이스 조회와 프레임워크 연산 |
| 비동기 완료 경계 | 백엔드 등록 → 출력 의존성 대기 | 그래프·백엔드 이벤트 → 출력 전달 | 비동기 그래프 연산·런치 → 동기화 | 프레임워크 연산자 → 로짓 소비자 |

이 표는 어느 스택이 더 우수하다는 순위표가 아니라 똑같은 증상에서 첫 검색 심벌이 왜 달라지는지 알려 주는 번역표다. vLLM에서 `SchedulerOutput`을 찾던 버릇 그대로 llama.cpp의 스케줄러를 뒤지면 입장 대기열을 찾느라 아까운 시간을 날리고, llama.cpp의 `ggml_cgraph` 관점으로 Transformers를 읽으면 생성 캐시 위치 갱신과 선택된 어텐션 호출 함수를 놓치게 된다.

근거 등급은 네 단계로 못 박는다. **A등급**은 고정 리비전의 직접 호출·분기 조건식·상태 변경 코드 줄이고, **B등급**은 구체 자료형 생성과 다음 소비자 참조, **C등급**은 임포트·등록부·클래스 선언 같은 실행 후보, **D등급**은 README·아키텍처 문서·기동 설정 같은 설계 의도나 요청 상태다. 런타임 추적이 있으면 정적 등급과 별도 축으로 `실측됨(observed)`을 붙인다. 줄 범위 링크 역시 수백 줄짜리 함수 전체를 통째로 걸지 않고 조건식과 상태 변경이 실제로 일어나는 의미 단위 구간만 정확히 짚는다.

인계자는 ① 6좌표 작업 기록지, ② 확인된 연결선과 빈틈을 구분한 한 장의 순서도, ③ 구버전·신버전(또는 정상·장애) 요청의 관측 대조 원장 세 가지만 넘긴다. 인수자는 90초 재현 검사를 통해 고정 커밋과 링크 일치 여부, 첫 기준점에서 다음 소비자 참조로의 한 단계 이동, 상태 변경 문장 일치, 첫 미완료 경계의 진위 여부를 확인한다. 15분 사건 종료 조건은 "범인을 잡았다"가 아니라 ① 증상 집단·환생 번호 고정, ② 6좌표별 소유자 또는 범위 제한 빈틈 명시, ③ 최초 분기 상태 최소 1개 포착, ④ 경쟁 가설별 예측과 기각 조건 명시, ⑤ 다음 두 시간 질문의 단일 소비자 사슬 한정 다섯 가지다. 운영 서버에 즉석 계측 변경을 바로 배포하지 않으며, 버전이 바뀌면 줄 번호만 옮기지 않고 75장 절차로 의미 동등성을 다시 판정한다.

### 73.10.2 최종 회고: 여섯 명사가 아니라 화살표의 문법을 기억한다

15분 지도는 저장소 파일을 많이 열어 본 독서 기록이 아니다. 요청 하나가 API에서 신분증을 얻고, 대기열 상태가 바뀌며, 배치 메타데이터가 만들어지고, 선택기가 유효 백엔드를 고른 뒤, 네이티브 작업이 스트림에 올라가고 출력이 돌아오는 여섯 좌표다. 좋은 지도에는 빈칸이 있지만 그 빈칸에는 범위가 제한된 검색 시작점과 영향이 적혀 있다. 독자가 기억할 핵심은 명사 여섯 개가 아니라 화살표의 문법—**입력 상태를 누가 소비하고, 어떤 상태를 바꾸며, 그 변화를 누가 관측하고, 다음 소비자가 누구인가**—이다.

현장에서 마지막으로 따질 것은 반증의 비용이다. 인계한 두 시간 질문이 다시 저장소 전체를 뒤지게 만든다면 15분 지도가 탐색 공간을 줄이지 못한 것이다. 각 단계의 실패가 다음 검색 대상을 즉시 지워 주는 구조라야 실제 장애 대응 도구가 되며, 스케줄러·백엔드·네이티브 담당자가 같은 환생 번호와 같은 고정 커밋 위에서 각자 맡은 빈칸만 추측 없이 메울 때 병렬 조사가 중복 독해가 아닌 단단한 증거 사슬이 된다. 다음 74장에서 옵션 하나를 추적할 때도 이 지도를 거꾸로 타고 올라가 증상에 가장 가까운 최초 분기 상태에서 소비자를 찾은 뒤 설정 필드까지 역추적하게 된다.

## 73.11 참고: vLLM 고정 소스 산책 (pinned stack walk)

### 73.11.1 TTFT 증상에서 소스 사슬을 여는 역색인

고정 심벌을 위에서 아래로 읽기 전에 `TTFT` 관측을 거꾸로 늘어놓는다. 첫 출력 토큰 전달 시각에서 출발해 출력 수집기, 실행기 완료, `GPUModelRunner.execute_model`이 받은 모양, `Scheduler.schedule`의 토큰 배분, `Scheduler.add_request`와 `AsyncLLM.add_request`의 입장으로 거슬러 올라가며, 최초로 길어진 시간 구간의 주인만 아래 소스 사슬에서 펼친다. 대기열 구간이 먼저 늘었다면 스케줄러 예산·KV 할당 분기를, 실행기 구간이 먼저 늘었다면 준비된 모양과 그래프·백엔드를, 마지막 전달만 늦었다면 커널 이름 대신 출력 처리와 스트림 쓰기를 먼저 본다.

### 73.11.2 입구 → 스케줄러 → 모델 실행기

vLLM `v0.36.0` 커밋 `770a0d5eab903ce8c34f7fd24334cb190dabae94`에서 V1 CUDA 경로를 고정하며 `V0`·유산 경로가 검색돼도 섞지 않는다.

### 73.11.3 선택기 → 그래프 분기기 → 네이티브 연산

`vllm/v1/worker/gpu/cudagraph_utils.py`의 `77–161`(`BatchExecutionDescriptor` 및 `CudaGraphManager` 모드·열쇠 계약), `285–427`(`_init_candidates` 후보 초기화), `557–602`(`dispatch` 런타임 분기) 줄 구간에서 그래프 모드·키와 런타임 분기를 찾고 어텐션 선택기·백엔드 순전파와 이어 유효 선택을 기록한다. 분기기 임포트만으로 실제 그래프 실행을 단정하지 않는다.

### 73.11.4 vLLM 작업 기록지와 고정 소스 해독

```yaml
stack: vllm-v1-cuda
ingress: {symbol: AsyncLLM.add_request, next: engine_core}
scheduler: {owner: Scheduler, transition: waiting_to_scheduled, output: SchedulerOutput}
batch_runner: {producer: scheduler_output, consumer: GPUModelRunner}
selector: {inputs: [shape, dtype, device, graph_mode], effective_choice: unknown}
native_launch: {binding: unknown, kernel: unknown, completion: unknown}
gaps: [exact attention selector and native launch for MAP73]
```

이제 이 빈 기록지를 고정 소스에서 실제로 채워 보자. [`AsyncLLM.add_request`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/async_llm.py#L442-L543)는 `request_id`, 프롬프트 입력, 샘플링·풀링 매개변수, 도착 시각, 추적 헤더를 받는다. 첫 상태 변경은 단순한 큐 삽입이 아니다. 엔진 생존 여부를 거르고, KV 공유 빠른 프리필과 프롬프트 로그 확률의 양립 불가 조건을 검사하며, 스트리밍 입력이면 별도 경로로 갈라지고, 이미 만들어진 `EngineCoreRequest`가 들어왔을 때 바깥 인자 ID와 객체 내부 ID가 다르면 객체 내부 ID를 진실로 삼는다. 이어 렌더러가 만든 요청을 결과 스트림을 소유하는 **출력 처리기**와 연산 수명을 소유하는 **엔진 코어** 양쪽에 연결하므로, 이 둘을 `engine.add()` 한 칸으로 합치면 취소 신호가 어느 쪽에서 먼저 관측되는지 설명할 수 없다.

스케줄러의 실제 의미 역시 단계 이름표보다 카운터 차이식에서 드러난다. [`Scheduler.schedule`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L802-L944)은 매 단계 `current_step`을 올리고 `num_tokens_with_spec - num_computed_tokens`를 따라잡도록 `token_budget`을 배분한다. 코드 주석이 명시하듯 이 스케줄러 내부에는 고정된 "프리필 단계"와 "디코드 단계" 큐가 따로 없다. 조각 프리필, 접두사 재사용, 추측 디코딩 토큰을 모두 똑같은 차이식으로 다루므로 지도에 `프리필 큐 → 디코드 큐`를 사실처럼 그려서는 안 된다. `token_budget`은 일시 정지나 프리필 조절 조건에 따라 줄어들고 실행 중인 요청을 먼저 순회하며, 다음 디코드 가능 스텝·미뤄진 프리필·인코더 예산·KV 블록 할당 조건이 선택을 건너뛰게 만들 수 있다. 긴 요청이 `8,192` 토큰으로 잘린 이유를 알려면 CLI 옵션보다 이 루프 안의 예산 차감 분기와 필수 정지 위치를 먼저 본다.

입장 상태 변경은 [`Scheduler.add_request`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L3447-L3469)에 있다. 같은 ID가 이미 있으면 스트리밍 갱신을 붙이고, 새 요청이면 대기 큐 삽입 뒤 `requests` 사전에 넣으며 커넥터 훅과 `QUEUED` 이벤트는 그다음에 찍힌다. 따라서 `QUEUED` 이벤트 부재만으로 입장 실패를 단정할 수 없으며 컨테이너 스냅샷 하나가 아니라 상태 변경 순서와 함께 읽어야 한다.

모델 실행기 소비자는 [`GPUModelRunner.execute_model`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1918-L2020)이다. `SchedulerOutput`을 받아 KV 전송 선점을 먼저 처리한 뒤 `total_num_scheduled_tokens`를 읽고 `synchronize_input_prep()` 문맥 안에서 [`add_requests`와 `update_requests`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1363-L1459)로 상주 `InputBatch` 상태를 갱신한다. 즉 `SchedulerOutput`은 GPU 텐서가 아니라 장치 실행 계획의 입력이며, 할 일이 0토큰인 분기조차 분산 외부 런처에서는 보조 조율을 수행할 수 있다. 그다음 [`CudaGraphManager.dispatch`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L285-L602)가 실행 모드와 크기 조건으로 그래프 분기 결정을 내리되 이는 어텐션 백엔드 선택과 별개 칸으로 둔다.

완성된 vLLM 기록지는 다음과 같이 읽힌다.

```yaml
stack: vllm-v1-cuda
ingress:
  consumer: AsyncLLM.add_request
  input_state: request_id + prompt/EngineCoreRequest + params
  mutation: normalized EngineCoreRequest와 output collector 등록
  branch: streaming_input_or_regular
scheduler:
  consumer: Scheduler.add_request / Scheduler.schedule
  mutation: waiting admission; current_step과 num_scheduled_tokens 갱신
  observation: QUEUED event + scheduled_timestamp + SchedulerOutput
batch_runner:
  consumer: GPUModelRunner.execute_model
  mutation: add_requests/update_requests가 persistent InputBatch를 갱신
  shape: total_num_scheduled_tokens -> prepared device inputs
selector:
  consumer: CudaGraphManager.dispatch
  mutation: BatchExecutionDescriptor mode/key 선택
  effective_attention: bounded_gap
native_launch:
  confirmed_boundary: selected backend forward/custom-op까지 추가 추적
  completion: dependent stream/event observer를 추가 추적
symptom_link: long-prefill queue interval과 runner interval을 분리
```

이 산출물이 주는 첫 반증은 명쾌하다. 버전 전후 `num_scheduled_tokens`와 조각 반복 횟수가 같고 `add_requests`/`update_requests` 뒤 준비된 모양도 같으면 스케줄러 예산 가설은 약해진다. 그래프 분기 모드만 다르면 그래프 자격 가설이 강해지고, 둘 다 같으면 유효 어텐션 커스텀 연산과 완료→출력 연결선으로 내려간다. API 서버가 별도 프로세스이고 IPC 클라이언트를 거친다면 직접 호출 실선으로 그리지 않으며, vLLM의 60초 반증 3종(`AsyncLLM` 인자 소비자 확인, `SchedulerOutput` 실행기 어댑터 확인, 백엔드 객체 생성 분기 확인)으로 가짜 화살표를 걸러 낸다.

**왜 15분 지도가 깊은 원인 분석보다 먼저 필요한가?** 요청이 느리다는 증상만으로 스케줄러·커널·네트워크를 동시에 프로파일링하면 서로 다른 요청 세대의 관측이 뒤섞이고 무거운 추적 비용만 남는다. `라우트 → 요청 객체 → 대기열 → 배치 → 실행기 → 분기기 → 커널`의 소유자를 먼저 고정해야 어느 경계의 시계를 잴지 정할 수 있으며, 릴리스마다 래퍼 함수 이름이 바뀌어도 소유권 전이는 남기 때문이다. 첫 커널 이름만 찾고 멈추면 안 되는 까닭도 그 런치를 빚어낸 배치 모양과 스케줄러 결정을 잃어버리면 왜 그 특화 커널이 선택됐는지 설명할 수 없기 때문이다.

## 73.12 참고: SGLang 고정 소스 산책

### 73.12.1 토크나이저·라우터 → 스케줄러 프로세스 인계

SGLang `v1.0.1` 커밋 `48602b700b00aab999a28a1925c8012bec4c604a`에서는 안정 서버·토크나이저 관리자 요청이 스케줄러 프로세스로 넘어가는 직렬화 객체와 신분(`rid`)을 찾는다. 실험적 라우터와 안정 경로를 합치지 않으며 분리 서빙 모드면 초기 연결·전송·반입 책임자를 별도 경로로 표시한다.

### 73.12.2 배치 → 그래프·백엔드 실행기

`python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py:136-219`은 가장 작은 버킷을 찾는 추상 부모 규약일 뿐 실제 재생 구현이 아니므로 프리필·디코드 구체 하위 클래스와 백엔드 호출 지점까지 내려간다.

### 73.12.3 SGLang 작업 기록지와 고정 소스 해독

```yaml
stack: sglang-cuda
ingress: {owner: tokenizer_manager, handoff: inter_process}
scheduler: {request: unknown, batch: unknown, role: prefill_or_decode}
batch_runner: {consumer: model_runner, metadata: [positions, cache_loc, attention_meta]}
selector: {effective_backend: unknown, graph_bucket: unknown}
native_launch: {kind: triton_or_cuda_or_jit, completion: unknown}
gaps: [stable ingress symbol, effective backend predicate, native symbol]
```

SGLang에서는 프로세스 간 인계 자체를 핵심 상태 전이로 다룬다. [`GenerateReqInput`](https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/srt/managers/io_struct.py#L232-L385)은 공개 입력을 나르는 구조체이고, [`TokenizerManager`](https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/srt/managers/tokenizer_manager.py#L772-L877)는 토큰화와 하류 소켓 송신의 주인이다. `rid`가 발급·보존되는 줄, 토큰 ID 배열이 담기는 객체, 스케줄러 소켓 수신자를 세 칸으로 나누며 `ZMQ` 송신 성공을 스케줄러 입장 완료와 동일시하지 않는다.

스케줄러가 관리하는 요청 전체 수명([`Req`, `req.py:315-515`](https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/srt/managers/req.py#L315-L515))은 [`ScheduleBatch`](https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/srt/managers/schedule_batch.py#L516-L619)의 1회 반복 배치와 다르다. 요청은 대기열에서 한 번 입장하지만 조각 프리필이 끝나지 않으면 같은 `rid`가 여러 `ScheduleBatch`에 거듭 등장하며 디코드 단계로 넘어갈 때 메타데이터 모양이 바뀌므로 `rid`와 `batch_id`를 별도 열에 둔다.

그래프 실행기는 추상 부모에서 멈추지 않고 구체 소유자까지 내려간다. [`DecodeCudaGraphRunner`](https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py#L259-L357)는 정적 입력 버퍼, 갈무리 배치 목록, 어텐션 백엔드, 교체 가능한 그래프 백엔드를 소유하며 `disable_cuda_graph_padding`, 텐서 병렬 수집, 데이터 병렬 어텐션, 2배치 겹침, 추측 알고리즘을 인스턴스 상태로 읽어 재생 자격과 버퍼 규약을 바꾼다. 특히 이 리비전의 `dsa_dual_graph` 이중 그래프 설명은 하드웨어 경로 혼합의 위험을 선명하게 보여 준다. 구체 실행기는 `HIP` 장비에서 검증된 밀집·희소 이중 그래프만 조건부로 켜고 `CUDA`에서는 기존 단일 동작을 유지하므로, 이름 검색으로 `dsa_dual_graph=True` 분기만 찾아 CUDA 지도에 갖다 붙이면 거짓 지도가 된다. "기능이 코드에 존재한다"와 "현재 실행 경로에서 선택된다"는 전혀 다른 증거다.

긴 문맥 `TTFT` 사건의 주 무대인 프리필 쪽은 [`PrefillCudaGraphRunner`](https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py#L480-L620)를 따로 표시해 허용 모양·패딩 정책·정적 버퍼 내용물 기록 주인을 확인하며, 어텐션 백엔드 인스턴스 역시 로그 문자열(`triton`, `flashinfer`, `fa3`)만 보고 확정하지 않고 순전파가 실제로 부른 메서드와 Triton·커스텀 CUDA·JIT 런치까지 잇는다.

```yaml
stack: sglang-cuda
ingress:
  producer: TokenizerManager
  transport: serialized request over process boundary
  identity: rid + request incarnation
  observation: send와 scheduler receive를 별 사건으로 기록
scheduler:
  lifetime: request state
  iteration: ScheduleBatch
  mutation: waiting selection -> prefill/decode batch metadata
batch_runner:
  producer: ScheduleBatch/ForwardBatch preparation
  consumer: ModelRunner와 phase별 CUDA graph runner
selector:
  inputs: model/device/dtype/attention backend/phase/padding
  effective_graph_owner: PrefillCudaGraphRunner or DecodeCudaGraphRunner
  cuda_exclusion: HIP-only DSA dual graph
native_launch:
  boundary: effective attention backend forward -> Triton/custom CUDA/JIT
  completion: graph backend event 또는 dependent consumer를 추가 추적
symptom_link: tokenizer-to-receive, waiting-to-batch, batch-to-first-output 분할
```

동일 `rid`의 토크나이저 송신과 스케줄러 수신 간격이 먼저 늘었다면 백엔드보다 프로세스 간 통신·입장을 먼저 보고, 수신은 정상인데 배치 모양·패딩 버킷만 바뀌었다면 프리필 그래프 자격을, 백엔드 인스턴스가 다르면 선택기 조건식을, 순전파까지 같다면 네이티브 특화와 완료 관측자를 다음 두 시간 질문으로 남긴다. SGLang의 90초 반증은 추상 부모 실행기 메서드의 참조를 열어 구체 하위 클래스 오버라이드와 호출 지점을 확인하는 것이다.

## 73.13 참고: llama.cpp 고정 소스 산책

### 73.13.1 연산 그래프 조립 → 백엔드 스케줄링

llama.cpp 커밋 `bb4caa7540188872173c44d161602d9271386413`에서는 웹 서버 래퍼보다 `ggml` 그래프 조립, 백엔드 스케줄러 분할·계산, CUDA 연산자 분기를 중심에 두며 그래프 노드와 CUDA 커널이 일대일이라는 가정을 금지한다.

### 73.13.2 그래프 실행 객체 갱신 → 스트림 런치

`ggml/src/ggml-cuda/ggml-cuda.cu:2610-2652` 구간의 그래프 실행 객체 갱신과 재생성 경계를 표시하되 갱신 호출은 런치가 아니고 런치 등록도 완료가 아님을 명시한다.

### 73.13.3 llama.cpp 작업 기록지와 고정 소스 해독

```yaml
stack: llama.cpp-cuda
ingress: {scope: server_to_decode_context, gap: exact handler}
scheduler: {owner: slot_or_batch, transition: task_to_graph}
batch_runner: {producer: ggml_graph_builder, consumer: backend_scheduler}
selector: {inputs: [op, tensor_type, device], effective_choice: cuda_op}
native_launch: {graph_update: ggml-cuda.cu:2610-2652, completion: unknown}
gaps: [task identity to graph node, exact op launcher, output return]
```

llama.cpp의 완성 지도는 "HTTP에서 CUDA까지 하나의 요청 객체가 그대로 흐른다"는 기대를 버리는 데서 출발한다. 서버 계층의 태스크와 슬롯은 사용자 대면 수명을 소유하지만 디코드 컨텍스트로 들어간 뒤 핵심 단위는 `llama_ubatch`, `ggml_cgraph`, 백엔드 분할로 바뀌므로 태스크·슬롯에서 `ubatch`로 바뀌는 줄을 결합 기준점으로 찍고 시퀀스 ID·토큰 범위·출력 인덱스로 작업을 귀속한다.

고정 소스의 [`llama_context` 그래프 예약 경로](https://github.com/ggml-org/llama.cpp/blob/bb4caa7540188872173c44d161602d9271386413/src/llama-context.cpp#L2420-L2448)에서는 `ubatch_reserve`와 출력 준비 뒤 `graph_params`(아키텍처·초매개변수뿐 아니라 `ubatch`, 그래프 종류, 백엔드 스케줄러, LoRA, 메모리 컨텍스트, 샘플러, 출력 개수 포함)를 만들어 `model.build_graph`를 호출한다. 반환된 `ggml_cgraph`는 아직 실행 결과가 아니므로 `build_graph` 반환 시각을 GPU 시작 시각으로 쓰면 버퍼 예약·분할 시간을 커널 시간에 잘못 섞게 된다.

실행 인계는 [`llama_context::graph_compute`](https://github.com/ggml-org/llama.cpp/blob/bb4caa7540188872173c44d161602d9271386413/src/llama-context.cpp#L2475-L2502)가 담당해 스레드 수를 맞춘 뒤 비동기 함수인 `ggml_backend_sched_graph_compute_async`를 부른다(반환 상태는 등록 성공 여부이지 GPU 완료 증명이 아니다). 백엔드 스케줄러 안에서는 [`ggml_backend_sched_split_graph`](https://github.com/ggml-org/llama.cpp/blob/bb4caa7540188872173c44d161602d9271386413/ggml/src/ggml-backend.cpp#L1055-L1135)가 텐서 장치 배정과 복사 경계 노드를 구성하고 [`ggml_backend_sched_graph_compute_async`](https://github.com/ggml-org/llama.cpp/blob/bb4caa7540188872173c44d161602d9271386413/ggml/src/ggml-backend.cpp#L1961-L2015)가 분할 조각별 계산으로 넘기므로 복사 노드 삽입과 분할 묶음 때문에 노드와 CUDA 런치는 일대일이 아니다. 선택적 CUDA 그래프 경로 또한 기존 실행 객체 갱신 가능 여부를 따지는 [`cudaGraphExecUpdate`](https://github.com/ggml-org/llama.cpp/blob/bb4caa7540188872173c44d161602d9271386413/ggml/src/ggml-cuda/ggml-cuda.cu#L2610-L2652)와 실제로 스트림에 올리는 [`cudaGraphLaunch`](https://github.com/ggml-org/llama.cpp/blob/bb4caa7540188872173c44d161602d9271386413/ggml/src/ggml-cuda/ggml-cuda.cu#L4190-L4225) 두 사건으로 갈라야 새 모양 갱신·재생성 비용과 순수 장치 실행 시간을 분리할 수 있으며, 주소 재사용이 곧 텐서 내용물 재사용을 뜻하지도 않으므로 매 반복 내용물을 채우는 주인을 함께 확인한다.

```yaml
stack: llama.cpp-cuda
ingress:
  identity: server task/slot
  join: task batch -> llama_ubatch sequence/token ranges
batch_runner:
  producer: model.build_graph(graph_params)
  mutation: ggml_cgraph 생성과 backend reserve/split
selector:
  consumer: ggml backend scheduler
  mutation: node backend assignment + copy/split graph
native_launch:
  cuda_graph_update: cudaGraphExecUpdate 결과와 reinstantiate branch
  enqueue: cudaGraphLaunch(instance, stream)
  completion: downstream synchronization/output read를 추가 추적
return_path:
  join: graph output indices -> sampler -> slot response
symptom_link: ubatch/split/update/launch-to-output 네 interval
```

## 73.14 참고: Transformers 고정 소스 산책

### 73.14.1 생성 루프 → 모델 순전파

Transformers 고정 리비전(`550d7b3834670483a4df436541272c055dc364bf`)에서는 생성 API, 입력 준비와 캐시 갱신, 모델 순전파, 어텐션 구현 선택기를 잇되 Transformers가 CUDA 커널까지 직접 소유한다고 쓰지 않고 PyTorch 연산자·컴파일러·외부 백엔드 위임 경계를 명시한다.

### 73.14.2 선택기 → 프레임워크 연산자

거대한 `generate` 메서드 이름에서 멈추지 않고 생성 루프가 준비된 입력과 `cache_position`을 순전파에 넘기는 심벌과, 모델별 어텐션 객체가 `SDPA`·`FlashAttention`·즉시 실행 함수를 부르는 경계를 표시한다.

### 73.14.3 Transformers 작업 기록지와 고정 소스 해독

```yaml
stack: transformers-pytorch-cuda
ingress: {symbol: GenerationMixin.generate, identity: framework_local}
scheduler: {kind: classic_generation_loop, continuous_queue: none_in_core_path}
batch_runner: {producer: prepare_inputs_for_generation, consumer: model_forward}
selector: {input: attention_implementation, effective_choice: model_attention_class}
native_launch: {owner: pytorch_or_external_backend, symbol: unknown}
gaps: [model-specific selector, PyTorch dispatch, actual CUDA kernel]
```

Transformers의 완성 지도는 없는 서빙 스케줄러 좌표를 억지로 꾸며 내지 않는 데서 시작한다. [`GenerationMixin.generate`](https://github.com/huggingface/transformers/blob/550d7b3834670483a4df436541272c055dc364bf/src/transformers/generation/utils.py#L2261-L2400)는 생성 설정과 `model_kwargs`를 준비해 생성 모드 루프로 넘긴다. 이 라이브러리 내부 실행에는 vLLM 같은 대기·실행 연속 배칭 큐가 없으며 여러 HTTP 요청을 묶는 주체가 있다면 이 경로 바깥의 서빙 매니저다. 생성 루프 안에서 추적할 핵심 상태는 토큰 시퀀스와 `model_kwargs`로, [`GenerationMixin._sample`](https://github.com/huggingface/transformers/blob/550d7b3834670483a4df436541272c055dc364bf/src/transformers/generation/utils.py#L2783-L2915)이 미완료 시퀀스 마스크를 유지하며 매 단계 [`prepare_inputs_for_generation`](https://github.com/huggingface/transformers/blob/550d7b3834670483a4df436541272c055dc364bf/src/transformers/generation/utils.py#L519-L610)으로 아직 처리하지 않은 입력 슬라이스·`cache_position`·마스크 모양을 구성해 순전파를 호출하고 뽑힌 토큰을 이어 붙인다(따라서 긴 프롬프트의 첫 순전파와 단일 토큰 디코드 순전파의 입력 상태를 별도 값으로 기록한다).

어텐션 구현 선택 역시 [`PreTrainedConfig._attn_implementation`](https://github.com/huggingface/transformers/blob/550d7b3834670483a4df436541272c055dc364bf/src/transformers/configuration_utils.py#L416-L437) 세터에서 끝나지 않는다(복합 멀티모달 모델이면 텍스트 타워와 다른 하위 설정이 서로 다른 구현을 가질 수도 있다). 실제 모델 층의 어텐션 순전파가 [`ALL_ATTENTION_FUNCTIONS.get_interface`](https://github.com/huggingface/transformers/blob/550d7b3834670483a4df436541272c055dc364bf/src/transformers/modeling_utils.py#L5090-L5135)를 조회해 호출 가능한 어텐션 함수를 얻는 지점이 진짜 소비자이며, 선택된 함수가 PyTorch `scaled_dot_product_attention`을 부르는 순간 소유권은 `ATen` 분기기로 넘어간다("Transformers가 커널을 실행한다" 대신 "모델 어텐션 순전파가 선택된 함수를 호출하고 프레임워크·커스텀 연산자에 위임한다"라고 적어야 정확하다). 귀환 경로 또한 마지막 토큰 로짓이 처리기와 샘플링을 거쳐 스트리머 콜백으로 전달되기까지의 장치→호스트 의존성과 콜백 스케줄링 간격을 순전파 시간과 분리해 적는다.

```yaml
stack: transformers-pytorch-cuda
ingress:
  consumer: GenerationMixin.generate
  state: inputs + GenerationConfig + model_kwargs
scheduler:
  owner: not_present_in_scoped_core_path
  iteration: generation loop의 unfinished sequence와 step state
batch_runner:
  producer: prepare_inputs_for_generation
  mutation: input slice/cache_position/mask/model_kwargs
  consumer: model forward
selector:
  input: subconfig._attn_implementation
  effective_consumer: model-specific attention forward/interface lookup
native_launch:
  ownership: PyTorch dispatcher or selected external custom op
  exact_kernel: framework revision까지 내려갈 다음 gap
return_path:
  logits: processor -> sampling/argmax -> input append/streamer
symptom_link: input preparation, forward, sampling, callback interval 분리
```

이로써 Transformers `MAP73`의 첫 미완료 경계는 모델 어텐션 순전파에서 프레임워크·커스텀 연산자로 넘어가는 위임 지점으로 깔끔하게 좁혀지며, 90초 반증으로 설정 필드 선언이 아닌 모델 클래스 내부의 실제 어텐션 함수 조회 참조를 확인한 뒤 74장의 두 시간 추적 질문으로 넘긴다.
