# 21장 이미지·음성·영상이 학습 신호가 되는 순간

> **이 장의 킥** — 사진·음성·영상을 붙인다는 것은 단순히 입력 문장을 길게 늘이는 일이 아니다. 전혀 다른 물리 시계와 격자 좌표를 텍스트 좌석표 사이에 끼워 넣으면서도, **실제로 채점되는 정답 토큰의 분모가 수백 장의 배경 타일에 묽어지지 않도록 지키는 정밀한 회계 작업**이다.
>
> - **왜 읽는가:** 학습 손실은 순조롭게 내려가는데 정작 이미지를 덮어도 똑같은 답을 내놓는 시각 무시(shortcut), 고해상도 사진을 넣을수록 답변 학습 신호가 100분의 1로 약해지는 분모 희석, 가변 프레임 영상에서 입 모양과 소리가 따로 노는 시간 드리프트의 진짜 원인을 전처리·결합·손실 분모에서 단번에 찾아낸다.
> - **읽기 가이드:** **꼭 읽을 때** — 비전·오디오·비디오 인코더를 언어 모델에 붙여 학습하거나, 다중 이미지 순서 뒤집힘·멀티모달 OOM·체크포인트 재개 불일치를 디버깅해야 할 때 지금 바로 정독한다 · **건너뛰어도 될 때** — 순수 텍스트 모델만 다루거나 이미 멀티모달 전처리·프로젝터 계약을 고정해 둔 채 잠재 공간 생성만 급하다면 `21.16`의 인계 표만 확인하고 곧바로 22장으로 넘어가도 좋다.

텍스트 모델에 이미지를 붙인다고 해서 입력 문장이 단순히 “조금 더 길어지는” 것은 아니다. 사진 한 장의 가변 길이 JPEG 바이트, 시간에 따라 흐르는 음성 파형, 공간과 시간이 함께 움직이는 영상을 트랜스포머(Transformer)가 읽을 수 있는 일정한 규격의 텐서(tensor)로 바꾸는 순간부터 표본 하나의 물리적 의미와 손실 함수(loss)를 나누는 분모가 송두리째 달라진다. 이 장은 원본 매체 표본 하나(`MediaSampleID`)가 디코더의 실제 학습 신호를 짊어지는 토큰(loss-bearing token)이 되기까지의 전 과정을 끝까지 추적한다.

이 책의 기준 실행인 `GR-001`에서는 텍스트 `SampleID`가 곧바로 단어 사전의 임베딩 행(embedding row)을 일대일로 가리켰다. 이 장은 그 계약을 멀티모달 확장판인 `GR-001/MM-021`로 분기(fork)한다. 새롭게 끼어드는 구간은 매체를 풀고 자르고 변환하는 디코더·프로세서·인코더·프로젝터(projector)이며, 그 뒤에 이어지는 `BatchID → ForwardID → LossID → UpdateID`의 상태 확정(commit) 규칙은 흔들림 없이 그대로 유지한다.

```mermaid
flowchart LR
  M[MediaSampleID<br/>bytes·PTS] --> D[decoder/processor<br/>pixels·waveform·frames]
  D --> E[modality encoder<br/>patch·audio·video features]
  E --> P[projector/resampler<br/>language-width rows]
  T[text SampleID] --> J{fusion contract}
  P --> J
  J --> B[MM BatchID<br/>mask·position·labels]
  B --> F[ForwardID]
  F --> L[modality loss sums/counts]
  L --> U[UpdateID]
```

위 도식의 핵심은 “이미지가 토큰이 된다”는 느슨한 비유가 아니라, **누가 손실 함수의 분모를 소유하는가**다. 텍스트 한가운데 자리 표시자(placeholder)를 두고 그 자리를 시각 특징 행(feature row)으로 갈아 끼울 때 텍스트 길이와 인코더 출력 행 수가 언제 정확히 맞물려야 하는지, 혹은 교차 어텐션(cross-attention) 구조에서 어느 마스크가 매체 메모리의 빈칸을 가리는지를 실제 텐서 형상(shape) 표로 판정한다.

먼저 한 줄의 상태 사슬을 세워 보자. 이 장에서 다루는 모든 구현과 장애는 결국 아래 사슬 가운데 어느 화살표가 데이터의 원래 의미를 비틀었는지 찾아내는 문제로 귀결된다.

```text
raw bytes·sample·PTS
  → decoder와 processor가 만든 pixel·waveform·frame
  → patch·tubelet·log-Mel frame 또는 codec symbol
  → vision/audio encoder의 연속 feature 또는 이산 code
  → projector·merger·resampler가 만든 language-width rows
  → placeholder 치환 또는 cross-attention memory
  → attention mask·position·labels
  → modality별 loss sum/count
  → encoder·connector·decoder별 gradient와 optimizer update
  → checkpoint·processor bundle·feature cache
  → grounding·ASR·temporal·counterfactual evaluation
```

이 사슬에는 흔히 모두 ‘토큰’이라고 뭉뚱그려 부르지만 절대 서로 바꿔 쓸 수 없는 네 가지 단위가 등장한다. 비유하자면 종이 사전에서 단어 번호를 찾는 일과 사진을 바둑판 타일로 오려 붙이는 일만큼이나 결이 다르다.
1. **원본 바이트(JPEG byte)**는 압축된 파일 조각일 뿐 토큰이 아니다.
2. **비전 트랜스포머(ViT)의 패치 행(patch row)**은 사진을 작은 정사각형 타일로 자른 뒤 뽑아낸 연속적인 실수 벡터이지, 단어 사전에서 번호로 찾아 꺼내는 어휘 ID(vocabulary ID)가 아니다.
3. **잔차 벡터 양자화(RVQ) 코드**는 분명 정수로 된 이산 ID이지만, 텍스트 어휘 사전과는 완전히 별개인 음향·시각 코드북(codebook)의 번호표다.
4. **`<image>` 기호**는 이미지 데이터 자체가 아니라, 나중에 시각 특징 행들이 끼어들 좌석을 미리 맡아 두는 ‘자리 예약표(제어 기호)’다.

지금 말하는 토큰이 이 넷 중 어느 것인지 생략한 채 “이미지 한 장이 576토큰이 된다”고만 적어 놓으면 캐시 키 설계, 임베딩 조회(lookup), 손실 계산 대상, 메모리 사용량 계산 가운데 적어도 하나는 반드시 틀리게 된다.

따라서 이 장의 독해 순서도 실제 코드가 데이터를 흘려보내는 순서를 그대로 따른다. 먼저 각 매체(modality)의 시간 시계와 공간 좌표를 고정하고, 그 좌표가 어떤 규칙으로 텐서 형상(shape)으로 접히는지 확인한다. 다음으로 그 텐서의 어느 칸이 손실의 분자와 분모에 실제로 산입되는지 추적한다. 마지막으로 값·형상·소유권이 처음 어긋나는 경계에 일부러 고장을 주입하고, 그 경계를 다시 잡아내는 관측값으로 디버깅한다. 이 순서를 거꾸로 밟아 최종 평균 손실 숫자부터 해석하려 들면, 앞단 전처리에서 잘려 나간 이미지 결함을 옵티마이저나 학습률 문제로 착각하기 쉽다.

한 표본의 장부는 단순 결과값보다 변환의 족적을 보존해야 한다. `MediaSampleID`에서 출발해 각 경계를 지날 때마다 `입력 ID → 함수와 고정 revision → option → 출력 TensorID(shape·dtype·checksum) → 좌표 map → state owner`를 한 줄로 남긴다. 예를 들어 사진을 잘라낸(crop) 뒤 픽셀 체크섬이 우연히 같더라도 격자 크기 정보인 `image_grid_thw`가 다르면 공간 위치 의미는 같지 않다. 추출된 특징 체크섬이 같더라도 두 이미지의 자리 예약표 주인이 서로 뒤바뀌면 질문의 조건이 뒤집힌다. 모델이 낸 로짓(logits)이 같더라도 정답을 채점할 유효 라벨 수가 달라지면 파라미터 업데이트의 크기가 달라진다. 그러므로 두 실행이 “같다”고 판정할 때에는 원본 바이트, 좌표, 순서, 손실 분모, 파라미터 소유자 중 어느 층까지 일치하는지를 꼭 함께 밝혀 적어야 한다.

이제 대표적인 네 가지 멀티모달 모델 계열을 동일한 계약의 잣대로 나란히 읽어 보자.

모델 이름은 호출 사슬을 대신하지 않는다. 아래 표는 공개 구현에서 확인할 수 있는 경계를 같은 질문으로 맞춘 것이다. 학습 mixture처럼 공개 코드가 증명하지 않는 항목은 이 표에서 추론하지 않는다.

| 패밀리 | processor가 만드는 계약 | 결합 경계와 shape 질문 | 주 손실과 gradient 질문 | 고정 source에서 확인할 좌표 |
|---|---|---|---|---|
| LLaVA형 | 대화 token과 `IMAGE_TOKEN_INDEX`, pixel batch, 이미지 순서 | vision feature `[N_i,D_v]`를 `mm_projector`로 `[N_i,D]`로 만든 뒤 placeholder 하나를 가변 길이 열로 확장한다. 확장 뒤 labels와 attention mask가 같은 offset으로 재작성되는가 | 보통 assistant text CE가 connector와, 해제했다면 vision tower까지 간접적으로 학습한다. projector 전용 LR·저장 분기가 실제 parameter set과 일치하는가 | `sources/training-multimodal-llava/llava/model/llava_arch.py:131-270`의 `encode_images`, `prepare_inputs_labels_for_multimodal`; `llava/train/llava_trainer.py:165-192,239-247`의 optimizer·저장 분기 |
| PaliGemma형 | processor가 이미지마다 고정된 수의 `<image>` occurrence를 text에 미리 넣고 pixel tensor를 만든다 | vision output을 `PaliGemmaMultiModalProjector`로 투영한 뒤, image-token mask가 가리키는 embedding 원소에 scatter한다. occurrence 수 × hidden width와 feature 원소 수가 정확히 같은가 | conditional generation labels의 CE가 language model과 projector, freeze 정책에 따른 vision tower로 흐른다. placeholder는 supervision 대상인지 context인지 label mask로 확인한다 | `sources/transformers-main-qwen4exp/src/transformers/models/paligemma/processing_paligemma.py:200-218`의 `replace_image_token`; `modeling_paligemma.py:90-177`의 projector·`get_image_features`·cardinality 검사 |
| Qwen2-VL형 | flatten된 patch와 `image_grid_thw`; video이면 시간축을 포함한 grid | vision patch embedding→blocks→merger를 지난 열이 text placeholder와 결합된다. `grid_thw`가 feature 개수뿐 아니라 3축 rotary 좌표 생성까지 살아 있는가 | language CE의 mask 외에 dynamic resolution이 유효 target당 계산량을 어떻게 바꾸는가. vision merger와 language parameter의 trainable owner는 누구인가 | `sources/transformers-v5.15.1/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py`의 patch embed·rotary·merger·model `forward`; 같은 revision processor의 grid 생성 경로 |
| Whisper형 | waveform을 resample·pad/trim한 뒤 연속 log-Mel `[B,F,L]`과 길이/mask를 만든다 | convolution stride와 encoder가 시간 열을 줄이고 decoder가 cross-attention memory로 읽는다. text sequence 안의 placeholder 치환은 없다 | decoder token CE 또는 별도 head의 목적함수다. audio frame은 대개 context이지 vocabulary target이 아니다. padding·실제 무음·truncation이 encoder mask에서 구별되는가 | `sources/transformers-v5.15.1/src/transformers/models/whisper/feature_extraction_whisper.py`; `modeling_whisper.py:540-648`의 encoder와 decoder cross-attention 경로 |

PaliGemma와 LLaVA는 모두 image feature를 language width에 맞추지만 splice 계약은 같지 않다. LLaVA의 `prepare_inputs_labels_for_multimodal`은 한 placeholder 주변의 text 구간을 나누고 feature 열을 삽입하며 새 label 열을 만든다. PaliGemma processor는 `image_seq_length`만큼 image token을 먼저 반복하고 model은 개수 검사를 거쳐 `masked_scatter`한다. 따라서 LLaVA fixture의 “placeholder 하나”를 PaliGemma에 그대로 적용하거나, PaliGemma의 exact occurrence 검사를 LLaVA의 가변 expansion으로 일반화하면 안 된다.

Qwen2-VL은 길이만 맞추는 검사로 충분하지 않다. 같은 원소 수 `T×H×W`를 가진 `grid_thw` 두 개라도 시간과 공간의 배치가 다르면 rotary phase와 merger 이웃이 달라진다. Whisper는 더 근본적으로 text embedding splice가 아니라 encoder-decoder 조건화다. 네 패밀리를 모두 “projector가 media token을 text에 넣는다”로 압축하면, Whisper에는 존재하지 않는 placeholder를 만들고 Qwen의 3축 좌표를 지우게 된다.

고정 revision을 한 번 끝까지 걸어 본다. LLaVA의 내부 `forward`에서는 `get_image_features`의 결과를 이어 붙인 뒤 placeholder mask의 원소 수와 feature 원소 수를 먼저 맞추고, 통과한 값만 `masked_scatter`한다. 따라서 이 경로에서 첫 질문은 “projector가 학습되는가”가 아니라 “processor가 만든 image token 자리와 vision tower가 낸 행이 정확히 같은가”다. projector 자체는 `Linear→activation→Linear`일 뿐이다. base vision tower 동결이나 optimizer 포함 여부는 이 클래스만 읽고 추론할 수 없으며, training script의 `requires_grad`와 parameter group을 따로 확인해야 한다.

PaliGemma는 비슷해 보이지만 projector 뒤에 hidden size의 제곱근으로 나누는 값 변환이 있다. 이 식이 존재한다는 사실과 “두 modality의 분산을 이상적으로 맞춘다”는 효과 주장은 구분한다. conditional-generation wrapper는 labels를 내부 모델에 전달하고 LM head 뒤 loss 함수에 다시 넘기지만, 어느 image·prompt 위치가 `-100`인지는 이 wrapper가 만들지 않는다. loss 이상을 조사할 때 model forward만 보고 마스크가 옳다고 결론 내리지 말고 processor·collator가 만든 label atlas를 함께 펼쳐야 한다.

Qwen2-VL의 이미지와 영상 경로는 같은 visual module을 호출하더라도 각각 `image_grid_thw`와 `video_grid_thw`를 보존한다. 영상의 `T`를 이미지 batch 수처럼 취급해 곱만 맞추면 cardinality 검사는 통과할 수 있어도 시간 rotary 좌표는 달라진다. 최소 fixture는 원소 수가 같고 `T,H,W` 분해만 다른 두 grid를 만들어 position과 merger 출력이 달라지는지 보는 것이다. 반면 Whisper는 labels가 주어지고 decoder 입력이 없을 때 labels를 start/pad 규칙으로 오른쪽 이동한다. audio frame은 encoder memory이며 decoder token label과 같은 축이 아니다. 이 네 경로를 같은 표에 놓는 이유는 API 이름을 통일하려는 것이 아니라, placeholder·grid·cross-attention 가운데 어느 계약을 시험해야 하는지 갈라내기 위해서다.

확산 학습도 같은 방식으로 식과 호출자를 나눈다. `DDPMScheduler.add_noise`가 보장하는 것은 주어진 timestep에서 `sqrt(alpha_bar_t)·x0 + sqrt(1-alpha_bar_t)·epsilon`을 broadcast 계산한다는 사실이다. timestep을 균등하게 뽑는 것은 text-to-image training loop이며 scheduler 함수의 보장이 아니다.

같은 loop는 VAE latent에 scaling factor를 적용하고 noise와 timestep을 만든 뒤, `prediction_type`이 epsilon이면 noise를, v-prediction이면 velocity를 target으로 고른다. scheduler 설정과 target branch가 어긋나면 tensor shape는 그대로여서 학습이 돌아가지만 model output의 의미가 바뀐다. 디버깅 장부에는 `latent checksum→timestep→prediction_type→target checksum→loss numerator/count`를 한 행으로 남긴다.

SDXL DreamBooth LoRA 예제에서는 VAE·두 text encoder·UNet base를 먼저 동결하고, UNet의 q/k/v/out projection에 adapter를 붙인다. `train_text_encoder`가 켜진 경우에만 두 text encoder에도 adapter가 늘어난다. prior preservation은 batch의 prediction과 target을 둘로 나눠 두 번째 절반에서 prior MSE를 계산하고 `instance_loss + prior_loss_weight·prior_loss`로 합친다.

그러므로 옵션 하나는 데이터 collate 순서, trainable parameter set, loss graph를 동시에 바꾼다. 점검할 때에는 instance/class ID 배열, chunk 경계, 두 loss의 sum/count, 실제 optimizer parameter ID를 함께 저장한다. class image가 있다는 사실만으로 prior 항이 활성화됐다고 판단해서는 안 된다.

마지막으로 증거의 부정 경계도 기록한다. Diffusers의 layerwise casting은 `storage_dtype`, `compute_dtype`, skip pattern과 class를 hook 설치 함수에 넘기지만, 그 진입점만으로 optimizer state와 serialization 메모리가 얼마나 줄었다고 말할 수는 없다. ASR evaluator는 audio·label column과 generation option을 상위 evaluator에 전달하지만 WER 정규화 규칙을 그 절에서 정하지 않는다. `EvaluationModule.compute`는 feature schema를 검사하고 finalize한 뒤 rank 0에서만 metric을 계산한다. 이 세 사례처럼 “코드가 하는 일”과 “그 결과로 기대하는 효과” 사이에 별도 test·measurement 칸을 두면, 정적 소스 인용이 성능 실험인 것처럼 부풀려지는 일을 막을 수 있다.

가장 먼저 어긋난 지점, 즉 **최초 불일치(first divergence)**가 수리 담당자를 결정한다.

최종 벤치마크 정답률 하나만 놓고 비교하면 코덱 오류든 마스킹 실수든 모두 막연한 ‘멀티모달 성능 저하’로 뭉뚱그려 보인다. 같은 `MediaSampleID`를 흘려보낸 두 실행 기록을 아래 표 순서대로 나란히 펼쳐 놓고, 처음으로 숫자가 갈라진 바로 그 줄에서 조사를 시작해야 한다.

| 관측된 최초 불일치 | 먼저 고정할 상태 | 최소 분리 실험 | 성급하게 건드리지 않을 것 |
|---|---|---|---|
| decoded pixel·waveform·frame | codec build, color/channel, sample rate, orientation, PTS·seek | 같은 bytes를 CPU reference backend와 문제 node에서 decode해 transform 전 checksum을 비교 | projector·learning rate |
| crop·patch·Mel·tubelet | processor revision, resize/crop, window/hop, frame sampler, RNG | 의미를 아는 checkerboard·click·timestamp 영상으로 좌표 map을 손계산 | language loss weight |
| encoder feature | loaded tower/checkpoint, dtype, train/eval, selected layer | 동일 processor tensor를 tower에 직접 넣고 layer별 최초 divergence를 찾음 | dataset caption 정제 |
| projector·resampler output | feature selection, connector weight, cast·norm, cache generation | frozen synthetic feature를 connector에 넣어 output과 gradient를 finite-difference 또는 golden 값과 비교 | media decoder |
| embedding의 media span | placeholder occurrence, flatten/unflatten 순서, owner offset | 두 단색 이미지를 교환하되 shape를 유지해 span checksum이 함께 교환되는지 확인 | vision tower 재학습 |
| position·attention·labels | grid, padding side, causal/cross mask, ignore index, truncation | 2×2 patch와 짧은 답을 손으로 펼쳐 위치별 source·target·visibility atlas를 비교 | optimizer 종류 |
| loss sum/count만 | shift, 유효 target, modality weight, DP reduction | 같은 logits·labels에서 numerator와 denominator를 독립 재계산하고 world size 1·2를 비교 | model architecture |
| gradient·parameter delta | freeze map, detach, optimizer group, accumulation·scaler | modality 하나씩 backward해 `grad is None`, norm, update/weight ratio를 parameter ID별 비교 | processor cache 삭제 |
| resume 이후 표본부터 | sampler cursor, prefetch commit, transform RNG, curriculum phase | 연속 run과 save/resume run의 다음 64개 ID·PTS·crop을 먼저 비교 | CUDA kernel 결정성 |
| export/runtime에서만 | processor bundle, projector·adapter key, quantization/cast, loader dispatch | 고정 media의 processor output→projector output→첫 logits를 export 전후 비교 | 학습 데이터 재수집 |

이 표의 순서는 인과 순서다. 예를 들어 서로 다른 rank에서 loss가 갈렸더라도 decoded checksum이 먼저 다르면 NCCL 문제가 아니다. 반대로 processor와 logits까지 같은데 loss count만 다르면 codec을 바꿀 이유가 없다. 평균 metric이 회복돼도 최초 불일치를 제거하지 못했다면 우연한 상쇄일 수 있으므로 승인을 보류한다.

## 21.1 raw image·audio·video를 표현 단위로 자른다

### 21.1.1 patch와 tubelet이 보존·폐기하는 좌표

높이 `H`, 너비 `W`, 채널 `C`인 이미지를 `P×P` patch로 자르면 visual sequence 길이는 대략 `N=(H/P)(W/P)`다. patch projection의 입력은 `[B,N,P²C]`, 출력은 `[B,N,D_v]`다. `P`를 두 배로 키우면 token 수는 1/4이 되지만 작은 문자와 경계 정보가 한 patch 안에서 섞인다. 영상 tubelet은 여기에 시간 폭 `T_p`를 더해 `N=(T/T_p)(H/P)(W/P)`가 된다. frame 수만 기록하고 sampling FPS와 시작 PTS를 버리면 resume 뒤 같은 tensor를 재생성할 수 없다.

왜 이 좌표를 모두 남겨야 할까. decode library나 crop 위치가 달라지면 같은 파일도 다른 픽셀을 내고, 그 차이는 patch projection을 지난 뒤 원본과 대조하기 어려운 표현 차이로 바뀐다. 따라서 첫 표본에는 원본 SHA와 decode library revision, resize·crop 좌표, sampled frame PTS, patch grid를 함께 저장한다. 학습이 갈라졌을 때 이 기록을 거꾸로 따라가면 파일 선택 오류인지 전처리 오류인지부터 가를 수 있다. shape가 같다는 사실만으로는 같은 표본임을 증명할 수 없다.

### 21.1.2 log-Mel과 RVQ의 rate·distortion 계약

음성은 waveform `[B,T]`를 STFT와 Mel filterbank로 `[B,F,L]`로 바꿀 수 있다. window, hop, padding, center 옵션이 `L`과 timestamp 대응을 바꾼다. EnCodec류 RVQ는 encoder latent를 여러 codebook의 이산 index `[B,Q,L]`로 바꾼다. bitrate를 올리면 `Q`가 늘고 재구성은 좋아지지만 decoder가 처리할 symbol rate와 embedding table이 커진다. 사용되지 않는 codebook entry는 gradient가 0인 채 죽을 수 있으므로 perplexity와 usage histogram을 평균 하나로 뭉개지 않는다.

### 21.1.3 visual tokenizer와 feature encoder를 구분한다

ViT가 뽑아내는 특징(feature)은 연속적인 실수 벡터다. 반면 VQ-VAE·VQGAN·MAGVIT 계열의 시각 토크나이저는 가장 가까운 대표 벡터의 번호, 즉 코드북 인덱스(codebook index)라는 이산 기호를 출력한다. 현장에서는 둘 다 관습적으로 ‘비주얼 토큰(visual token)’이라 부르곤 하지만 학습 계약은 완전히 다르다. 연속 특징은 프로젝터와 디코더 손실을 거쳐 부드럽게 기울기(gradient)를 전달받는 반면, 이산 토큰은 코드북 밀착(commitment) 손실·복원 손실·지각/적대적 손실과 토큰 예측 목적함수를 별도로 거느린다.

특히 연속 벡터 $z_e$에서 가장 가까운 코드북 칸을 고르는 연산인 `k*=argmin_k ||z_e-e_k||²`는 계단처럼 딱딱하게 번호가 바뀌므로 미분 기울기가 존재하지 않는다. 비유하자면 매끄러운 비탈길이 아니라 구멍 뚫린 타공판에서 가장 가까운 구멍에 핀을 꽂는 동작과 같아서, 핀이 꽂힌 자리만 보고는 어느 쪽으로 조금 움직여야 할지 기울기를 잴 수 없다. 그래서 순전파(forward)에서는 선택된 코드북 벡터를 그대로 쓰되, 역전파(backward)에서는 양자화 단절 구간을 직통 전선처럼 건너뛰어 인코더 출력으로 기울기를 그대로 복사해 흘려보내는 **직통 추정기(straight-through estimator, STE)**나 지수이동평균(EMA) 코드북 갱신을 사용한다. 밀착 계수(commitment coefficient)를 너무 높이면 인코더 출력이 코드북 점들에 단단히 들러붙어 안정되지만 정교한 복원 자유도가 줄어들 수 있으므로, 코드북 사용 엔트로피(usage entropy), 한 번도 안 쓰이고 죽은 칸(dead entry), 복원 지표를 언어 손실과 나란히 관찰해야 한다.

시간 시각(timestamp)을 텐서 칸 번호(index)로 바꾸는 공식도 정확히 세워 두어야 한다. 음성의 표본 추출 주파수(sample rate)가 `f_s`이고 단시간 푸리에 변환(STFT)의 이동 간격(hop)이 `h`라면, `j`번째 프레임이 가리키는 기준 시각은 대략 `jh/f_s`초다. 영상 프레임의 표시 시각(PTS, Presentation Timestamp)과 가장 가까운 음성 프레임을 짝지을 때는 컨테이너의 기본 시간 단위(time base)와 리샘플링 비율을 모두 반영해야 한다. 가변 프레임레이트(VFR) 영상은 장면마다 페이지 넘기는 속도가 빨라졌다 느려지는 플립북과 같아서, 프레임에 찍힌 실제 시계(PTS)를 보지 않고 단순히 배열의 몇 번째 칸인지만 세어 짝을 맞추면 뒤로 갈수록 입 모양과 소리가 따로 노는 드리프트(drift)가 벌어진다. 따라서 데이터 명세서(manifest)에는 원본 PTS와 최종 특징 인덱스를 둘 다 기록한다.

논문이 설명하는 깔끔한 표현 단위가 실제 프로덕션 코드에서 달라지는 지점도 놓치지 말아야 한다. ViT 논문은 이미지를 정사각형 패치 열로 바꾸는 핵심 원리를 간결하게 보여 주지만, 실제 라이브러리의 프로세서는 크기 조절(resize), 짧은 변 기준 맞춤(shortest-edge policy), 잘라내기(crop), 채널 정규화, 여백 채우기(padding)를 그보다 먼저 수행한다. 논문의 `224×224` 예시만 떠올리고 원본 사진을 곧장 `14×14` 패치로 등분한다고 상상하면 실제 코드가 밟는 경로를 놓치게 된다. 프로세서 설정이 변환 후 해상도 `H'×W'`를 정하고, 비전 임베딩 층이 커널과 스트라이드로 패치를 뽑아낸 뒤 앞에 대표 토큰(class token)이나 레지스터 토큰(register token)을 덧붙일 수 있으므로 실제 출력 길이는 `(H'/P)(W'/P)+N_special`이 된다.

음성 역시 Whisper 논문에 적힌 log-Mel 설정과 라이브러리의 특징 추출기 기본값이 완전히 일치하는지 대조해야 한다. `center=True` 여백 옵션, 파형 정규화, 청크 길이, 어텐션 마스크 반환 여부에 따라 프레임 수가 달라진다. 영상 모델도 균일 간격 추출, 장면 전환 기반 추출, 고정 FPS 추출 중 무엇을 쓰느냐에 따라 똑같은 동영상 파일에서 전혀 다른 표본 텐서를 만들어 낸다. 논문은 모델의 핵심 아이디어를 설명할 뿐이고, 우리 학습 실행의 실제 텐서를 결정하는 것은 프로세서 소스 코드와 설정 파일이다.

대표 구현을 읽을 때에는 `processor.__call__→image/audio/video preprocess→batch feature→model forward` 순서로 호출 줄기를 따라간다. 각 경계에서 파이썬 리스트가 텐서로 바뀌는 순간, 배치 패딩을 책임지는 주체, 장치(device)와 자료형(dtype) 이동을 수행하는 주체를 메모한다. 데이터 워커가 섣불리 GPU 텐서를 만들거나 모델 순전파 안에서 정규화를 한 번 더 돌리면 불필요한 메모리 복사와 이중 전처리가 숨어든다.

이산 토크나이저를 쓸 때에는 역전파(backward) 기울기의 소유권도 분명히 갈라 두어야 한다. 토크나이저를 언어 모델과 끝에서 끝까지(end-to-end) 함께 학습하는지, 아니면 미리 학습해 얼려 두는지(freeze)에 따라 계산 그래프가 완전히 달라진다. 얼려 둔 VAE나 RVQ를 쓴다면 코드 번호나 잠재 텐서는 고정된 데이터셋 부품처럼 다뤄지고 토크나이저용 옵티마이저 상태도 생기지 않는다. 반대로 공동 학습을 한다면 복원·적대적·밀착 손실과 언어 손실이 토크나이저의 인코더·디코더·코드북에 어떤 비율로 흘러들어 가는지 정확히 기록해야 한다.

앞서 본 직통 추정기(STE) 양자화에서는 순전파 때 선택된 코드 벡터를 내보내고 역전파 때 인코더 출력 쪽으로 항등 기울기(identity gradient)를 건네주는 근사를 쓴다. 이를 두고 “미분 불가능한 argmin을 실제로 미분했다”고 설명하면 틀린 말이다. 코드북을 기울기 강하로 갱신하는지, 아니면 선택 횟수와 합계의 지수이동평균(EMA)으로 갱신하는지에 따라서도 체크포인트에 담아야 할 항목이 달라진다. EMA 방식에서 각 코드북 칸의 누적 선택 횟수(count)와 합계(accumulator)를 저장하지 않으면 학습을 재개(resume)한 직후 코드북의 이동 궤적이 끊어진다.

또한 비전 타워(vision tower)의 가중치를 얼려 두더라도, 그 뒤에 붙은 프로젝터의 기울기를 계산하려면 프로젝터로 들어가는 입력 활성화값(activation) 자체는 메모리에 남아 있어야 한다. 활성화 체크포인팅(activation checkpointing) 경계를 비전 타워 안쪽에 둘지 바깥쪽에 둘지에 따라 메모리 절감량과 재계산 비용이 달라진다. 가중치 동결(freeze)은 파라미터 기울기와 옵티마이저 상태를 없애 줄 뿐, 순전파 활성화 저장을 저절로 모두 없애 주지는 않는다.

## 21.2 encoder·projector·resampler가 decoder 좌표를 만든다

### 21.2.1 연속 feature와 token ID를 혼동하지 않는다

텍스트 토큰 ID로 단어 임베딩 표를 조회해 얻은 `[B,L_t,D]` 텐서와 비전 타워가 뽑아낸 `[B,L_v,D_v]` 시각 특징은, 중간 다리인 프로젝터(projector)를 거치며 비로소 언어 모델과 같은 은닉 폭 `D`로 맞춰진다. 이제 텍스트 한가운데 심어 둔 자리 예약표(placeholder ID) 위치에 시각 특징 열을 끼워 넣을(splice) 차례다. 기차 한 칸짜리 예약석을 빼고 그 자리에 `L_v`칸짜리 화물칸을 끼워 넣는 상황을 떠올려 보자. 만약 들어온 시각 특징 길이 `L_v`가 미리 비워 둔 예약석 수와 어긋나면, 그 뒤에 연결된 모든 텍스트 객차의 정답 라벨, 어텐션 마스크, 위치 번호(position ID)가 도미노처럼 한꺼번에 밀려난다. 따라서 올바른 검증은 단순히 “순전파가 에러 없이 끝났다”를 보는 것이 아니라, 끼워 넣기 전후 각 텍스트 토큰의 원본 바이트 위치와 최종 좌석 번호가 한 치의 밀림도 없이 대응하는지 대조하는 일이다.

### 21.2.2 placeholder·mask·loss denominator를 함께 바꾼다

시각 특징이 질문을 풀기 위한 배경 문맥(context)만 제공한다면, 그 자리에 해당하는 정답 라벨은 반드시 채점 제외 기호(ignore index, 흔히 `-100`)로 가려져야 한다. 이때 손실 합계를 실제 채점 대상인 유효 라벨 수 `M=Σ1[label≠ignore]`로 나누지 않고 전체 시퀀스 길이로 나눠 버리면 심각한 착시가 생긴다. 예를 들어 정답 토큰은 단 3개뿐인데 고해상도 이미지 타일 576개가 앞에 붙어 전체 길이가 591이 되었다고 하자. 손실을 3이 아니라 591로 나누면 똑같은 정답을 배우는데도 학습 신호(기울기)가 무려 197분의 1로 묽어진다. 사진 해상도를 선명하게 높일수록 모델이 답변을 배우는 힘은 오히려 약해지는 역설이 벌어지는 것이다. 반대로 이산 이미지 토큰 자체를 생성·예측하는 모델이라면 매체별 손실 가중치와 어휘 사전 구획을 명시해야 한다. 기준 배치인 `GoldenBatchID`에는 언제나 매체별 유효 채점 대상 수를 따로 떼어 기록한다.

### 21.2.3 projector의 shape·값·gradient를 검산한다

프로젝터 경계에서는 세 가지를 차례로 검산한다. 첫째, 자리 예약표 구간과 시각 특징 길이가 정확히 맞물리는지 확인한다. 둘째, 끼워 넣은 뒤에도 원래 텍스트 토큰들의 상대 순서와 정답 라벨이 온전히 보존되는지 확인한다. 셋째, 프로젝터 가중치에는 기울기가 정상 도달하고 얼려 둔 비전 타워에는 정책대로 기울기가 멈추는지 확인한다. 순전파가 돌아간다는 사실만으로는 이 셋 중 어느 하나도 보장되지 않는다.

```python
assert image_features.shape[-1] == text_embeds.shape[-1]
assert inserted_positions.numel() == image_features.shape[-2]
assert labels[inserted_positions].eq(ignore_index).all()
```

위 세 줄의 코드는 특정 라이브러리 사용법 소개가 아니라 모든 멀티모달 결합부가 지켜야 할 황금 불변식(golden invariant)이다. 실제 Transformers 고정 리비전의 모델별 병합 함수는 자리 예약표를 넓히는 방식과 위치 번호 계산법이 저마다 다르므로 소스 기록에 고정된 리비전에서 직접 확인한다.

위치 번호와 어텐션 좌표계도 서로 아귀가 맞아야 한다. 2차원·3차원 회전 위치 임베딩(RoPE)을 쓰는 비전 타워와 1차원 일련번호를 쓰는 언어 디코더는 기본적으로 같은 자(ruler)를 공유하지 않는다. 프로젝터를 거친 시각 특징이 디코더의 좌석 번호 `17–272`번을 차지한다면, 그 뒤에 오는 텍스트 토큰들의 좌석 번호는 그만큼 뒤로 밀려난다. 어떤 모델은 아예 매체별로 시간·행·열 세 칸짜리 위치 묶음(tuple)을 따로 쓰기도 한다. 따라서 KV 캐시, 시퀀스 패킹(packing), 학습 재개(resume)를 다룰 때는 위치 텐서의 형상과 생성 규칙을 저장 산출물(artifact) 계약의 일부로 엄격히 취급해야 한다.

실제 코드에서 매체 특징을 결합하는 구현은 크게 세 갈래로 나뉜다.
1. **단일 예약표 확장(splice expansion)**: 문장 안에 이미지 예약표 1개만 넣어 두고, 모델 내부에서 그 한 칸을 벌려 `L_v`개의 임베딩 열을 끼워 넣는 방식이다.
2. **사전 반복 후 일대일 치환(`masked_scatter`)**: 전처리 단계에서 프로세서가 아예 예약표 토큰을 `L_v`개만큼 미리 깔아 두고, 모델은 개수 일치 검사를 거친 뒤 빈자리에 일대일로 값을 채워 넣는 방식이다.
3. **별도 스트림 교차 어텐션(cross-attention)**: 텍스트 열과 시각 특징 열을 섞지 않고 나란히 분리해 둔 채, 디코더가 옆 화면을 참고하듯 교차 어텐션으로만 시각 메모리를 읽어 오는 방식이다.

이 세 방식은 라벨 이동(shift), 시퀀스 길이, KV 캐시 구조, 패킹 규칙이 모두 다르다. 확장 방식에서는 원래 텍스트 `i`번째 칸 뒤에 있던 모든 토큰이 `L_v-1`칸씩 뒤로 밀리므로 위치 번호와 라벨을 똑같이 이동시켜야 한다. 사전 반복 치환 방식에서는 예약표 개수와 특징 행 개수가 단 한 칸의 오차도 없이 일치해야 한다. 교차 어텐션 방식에서는 디코더 자기 어텐션(self-attention) 길이가 텍스트 길이로 짧게 유지되는 대신 별도의 인코더 마스크와 교차 KV 메모리가 생긴다. 그러므로 결합 방식을 묻지 않고 “멀티모달 토큰 256개”라는 숫자 하나만으로 메모리 비용을 단순 비교할 수는 없다.

Transformers의 고정 리비전에서는 모델별 `get_image_features`, 특징 층 선택, `masked_scatter` 및 병합 경로를 직접 따라가며 읽는다. 설정 파일이 고르는 비전 특징 층과 선택 전략이 맨 앞 대표 토큰(class token)을 포함하는지 아닌지도 확인해야 한다. 공식 단위 테스트가 예약표 개수 불일치를 명확한 예외로 잡아내는지, 배치 안의 표본마다 이미지 장수가 다를 때 패딩 처리를 검증하는지도 살펴본다. 테스트가 이미지 한 장에 질문 하나짜리 예시만 다룬다면 다중 이미지 패킹까지 검증되었다고 적어서는 안 된다.

프로젝터의 역전파 경로와 표현 병목도 함께 들여다보자. 선형 프로젝터 `Y=XWᵀ+b`라면 가중치 기울기는 `∂L/∂W=(∂L/∂Y)ᵀX`로 깔끔하게 떨어진다. 다층 퍼셉트론(MLP) 프로젝터는 여기에 비선형 활성화와 정규화 층이 덧붙는다. 만약 매체 종류나 이미지 해상도에 따라 프로젝터 입력 벡터의 크기(norm)가 들쭉날쭉하면 언어 디코더의 잔차 스트림(residual stream) 눈금과 정면으로 충돌할 수 있다. 따라서 비전 특징 크기, 프로젝터 출력 크기, 첫 디코더 블록 직후의 벡터 크기를 나란히 비교해야 한다.

비전 타워와 언어 디코더를 동시에 학습할 때에는 두 모듈에 서로 다른 학습률과 가중치 감쇠(weight decay) 그룹을 배정하는 경우가 흔하다. 이때 그룹 명세서는 모듈 이름 앞글자(prefix)로 대충 짐작하지 않고 실제 파라미터 식별자와 학습 가능 플래그(`requires_grad`)를 전수 나열해 검증한다. 이름 규칙에서 빠진 프로젝터가 엉뚱한 기본 옵티마이저 그룹으로 흘러 들어가거나, 얼려 둔 타워가 옵티마이저 상태 메모리를 헛되이 차지하고 있지 않은지 확인한다.

역전파 훅(hook)을 걸어 비전 타워 마지막 층, 프로젝터, 디코더 첫 층의 기울기 크기를 함께 기록해 두면 진단에 큰 도움이 된다. 프로젝터 기울기는 살아 있는데 타워가 0이라면 의도한 동결 정책과 일치하는지 대조한다. 반대로 디코더는 학습되는데 프로젝터 기울기가 0이라면 중간에 텐서가 끊겼는지(`detach`), 라벨 마스크가 잘못 덮였는지, 매체 분기 조건이 빠졌는지를 의심한다. 다만 기울기 숫자 하나가 작다는 이유만으로 고장이라 단정하지 말고, 아주 작은 과적합 시험 표본(overfit fixture)에서 손실이 내려가고 시각 근거 반응(grounding)이 실제로 살아나는지 함께 확인한다.

## 21.3 multimodal loss·mixture·resume를 같은 상태로 관리한다

### 21.3.1 sample·token·loss 질량을 분리한다

데이터 추출 비율을 이미지-텍스트 50%, 순수 텍스트 50%로 맞췄다고 해서 모델이 쓰는 계산량도 반반이 되는 것은 아니다. 이미지 한 장이 수백 개의 시각 토큰으로 펼쳐지면 실제 어텐션 연산량(FLOP)과 토큰 점유율은 50:50에서 크게 기운다. 따라서 실행 명세서에는 설정한 표본 추출 가중치뿐 아니라 실제로 소비된 텍스트·비전·오디오 토큰 수, 채점에 들어간 유효 라벨 수, 소비한 GPU 시간(GPU seconds)을 나란히 남겨야 한다. 학습 도중 해상도나 영상 프레임 수를 단계적으로 끌어올리는 커리큘럼(curriculum) 전환 시점 역시 스케줄러의 핵심 상태이므로 반드시 체크포인트에 포함시킨다.

분산 배치 구성과 여백(padding) 낭비도 세심하게 따져야 한다. 비슷한 길이와 해상도끼리 바구니(bucket)로 묶으면 빈칸 패딩은 줄어들지만, 데이터 조각(shard)마다 매체 분포가 한쪽으로 쏠릴 수 있다. 모든 분산 프로세스(rank)가 동일한 수의 옵티마이저 기여를 만드는지, 손실의 분모인 유효 토큰 수를 전 프로세스에 걸쳐 전역 합산(global reduce)하는지 확인해야 한다. 만약 어느 한 프로세스에 오디오가 비어 있는 배치가 들어왔을 때 손실 분자만 0으로 두고 분모에는 카운트를 보태 버리면, 전체 기울기 크기를 조용히 깎아 먹는 편향(bias)이 생긴다.

### 21.3.2 curriculum을 phase 상태 기계로 만든다

학습 커리큘럼을 `phase0:text`, `phase1:low-res image`, `phase2:video/audio`처럼 단계별로 설계했다면 현재 단계 ID, 전환 기준 토큰 수, 해상도·프레임·오디오 샘플레이트 설정 전체가 체크포인트 상태다. 학습을 재개할 때 단순히 전역 스텝 번호만 보고 현재 단계를 역산하면, 중간에 건너뛴 손상 표본이나 GPU 대수(world size) 변경 때문에 실제 소비된 토큰 수가 어긋나 단계 전환 시점이 밀릴 수 있다. 전환 방아쇠가 옵티마이저 스텝 수인지 실제 소비된 토큰 수인지부터 명확히 못 박아 둔다.

매체 혼합비(mixture)를 조정하기 전에는 다음 진단 갈래를 먼저 밟는다. 텍스트 품질만 유독 떨어진다면 실제로 소비된 매체별 토큰 비율과 기울기 크기를 살핀다. 시각 근거 파악(vision grounding)만 제자리걸음이라면 프로젝터 기울기와 이미지-텍스트 정렬 상태를 확인한다. 모든 매체의 학습이 한꺼번에 둔해졌다면 패딩 및 연산량 급증과 학습률 스케줄러의 토큰 시계를 점검한다. 표본 추출 가중치를 성급히 만지기 전에 어느 손실 분모가 달라졌는지부터 확인하는 것이 순서다.

매체별 계산량도 장부로 정산해 두자. 자기 어텐션(self-attention) 연산 비용은 단순화하면 시퀀스 길이의 제곱에 비례한다. 텍스트 길이 `L_t`와 시각 길이 `L_v`를 한 줄로 이어 붙이면 어텐션 점수 행렬은 `(L_t+L_v)²` 규모로 불어난다. 사진의 가로세로 해상도를 2배로 키우면 패치 수는 4배가 되고, 시각 패치끼리 주고받는 어텐션 항목은 최대 16배까지 치솟는다. FlashAttention이 거대한 점수 행렬을 메모리에 통째로 펼쳐 놓지 않을 뿐, 곱셈·덧셈 연산량(FLOP) 자체가 사라지는 것은 아니다.

반면 교차 어텐션 구조의 계산량은 텍스트 자기 어텐션인 `L_t²`과 텍스트 질의(query)·비전 키(key) 곱인 `L_tL_v`로 나뉜다. 어느 구조가 더 경제적인지는 전체 층수와 교차 어텐션을 몇 층마다 꽂아 넣었는지에 달려 있다. 커리큘럼에서 해상도나 프레임 수를 올리기 전에는 예상 FLOP, 활성화 메모리 바이트, 유효 채점 토큰 수를 미리 손으로 어림잡아 보고 실제 프로파일러 측정치와 대조한다.

또한 GPU 시간 1초당 처리한 유효 채점 토큰 수와 매체 표본 수를 함께 살핀다. 고해상도 표본 몇 개가 배치를 독차지하면 설정상 혼합 비율은 그대로여도 업데이트 주기와 큐 대기 시간이 확 달라진다. 동적 배칭(dynamic batching)이 형상이 비슷한 표본끼리 묶어 줄 때 특정 출처나 도메인 순서까지 한데 뭉치지 않는지도 확인한다.

분산 학습 재개(resume)에서는 표본의 신원 보존이 특히 까다롭다. 매체 디코딩은 데이터 워커 수와 미리 읽어 오기(prefetch) 큐 깊이에 민감하기 때문이다. 체크포인트가 데이터셋의 진행 번호만 달랑 저장하고 워커 큐 안에 이미 디코딩되어 대기 중인 표본들을 관리하지 않으면, 재개 직후 일부 표본을 두 번 학습하거나 아예 건너뛰게 된다. 표본 단위까지 정확한 재개(exact resume)가 필요하다면 전역 표본 순서와 실제 업데이트에 확정(commit)된 경계를 영구 기록하고, 미리 읽어 온 대기열 표본은 확정 전까지 소비된 것으로 세지 않는다.

비디오 디코더가 특정 지점으로 탐색(seek)할 때 앞선 키프레임(keyframe)부터 복호화해 목표 표시 시각(PTS)까지 찾아가는 과정 역시 라이브러리 버전마다 미세하게 달라질 수 있다. 따라서 결정론적 재개 테스트는 `MediaSampleID`뿐만 아니라 추출된 프레임의 PTS와 픽셀·특징 체크섬까지 나란히 비교해야 한다. JPEG나 오디오 디코딩에서 최하위 비트(LSB)의 미세한 차이를 허용하기로 했다면 어느 경계부터 허용오차(tolerance)를 둘지 사전에 못 박는다.

데이터 병렬(DP) 프로세스별 매체 개수와 전역 손실 분모도 대조한다. 한 프로세스가 깨진 미디어 파일을 혼자 건너뛰고 다른 프로세스는 정상 배치를 처리하면 집합 통신(collective) 텐서 형상이나 기여 표본 수가 어긋날 수 있다. 손상 표본 건너뛰기를 프로세스 개인의 국소 분기에 맡기지 말고, 모든 프로세스가 합의하는 대체 표본 규칙이나 무효 표본 회계를 사용한다.

### 21.3.3 AV sync와 deterministic resume를 검증한다

영상-음성 복합 표본은 컨테이너 타임스탬프, 디코더 탐색 위치, 데이터 증강 난수 시드(seed)가 한 묶음으로 복원되어야 한다. 체크포인트에서 재개한 뒤 첫 32개의 `MediaSampleID`, 추출된 PTS, 잘라낸 영역 좌표, 토큰 체크섬을 중단 없이 쭉 달린 기준 실행과 일대일로 비교한다. 여기서 어긋난다면 모델 내부 난수보다 샘플러와 디코더 커서 위치부터 먼저 의심해야 한다.

현장에서는 증상에 따라 먼저 열어 볼 계기판이 정해져 있다. 손실은 순조롭게 내려가는데 이미지를 보고 답하는 능력(grounding)이 형편없다면 프로젝터 기울기 크기, 예약표 대 특징 행 개수, 매체별 유효 라벨 수를 확인한다. 생성된 음성이 같은 구간을 맴돌며 반복된다면 RVQ 코드북 사용률과 프레임 이동 간격(hop)을, 영상의 입 모양과 소리가 어긋난다면 PTS 차이 분포를 열어 본다. 이때 공개 소스 코드에서 정적으로 확인한 계약과 실제 클러스터 장비에서 돌려 본 결과는 엄격히 구분하며, 이 책의 골든 랩에서 로컬 실행 전인 항목은 `실행 예정`으로 정직하게 표시한다.

공식 저장소의 단위 테스트가 보장하는 범위와 독자가 직접 보태야 할 실험도 구분하자. 고정 리비전의 프로세서·모델 테스트가 검증하는 것은 주로 출력 형상, 예약표 개수, 순전파 실행 여부다. 똑같은 미디어 바이트가 디코더 백엔드나 워커 수가 바뀌고 학습을 멈췄다 재개한 뒤에도 동일한 특징 체크섬을 내놓는지는 별도의 실험으로 확인해야 한다. 독자는 3초짜리 합성 클릭 음성과 프레임마다 시각 숫자가 찍힌 8프레임짜리 합성 영상을 직접 만들어 잘라내기 좌표·PTS·토큰 지도(atlas)를 손으로 검산해 볼 수 있다.

재생성한 특징 체크섬이 달라졌다면 가장 먼저 디코더 라이브러리의 비결정성과 증강 난수(RNG)를 분리해 판정한다. 특징 체크섬은 똑같은데 로짓이 다르다면 프로젝터·모델 자료형(dtype)과 커널을, 로짓까지 같은데 최종 출력 문장이 다르다면 샘플링과 정지 토큰 규칙을 살핀다. 최초로 갈라진 지점을 찾지 않은 채 최종 생성 캡션만 놓고 비교하지 않는다.

시스템이 조용히 망가지는 것을 막으려면 네 가지 고장 주입(failure injection) 실험을 미리 돌려 본다.
1. **예약표 개수 불일치(placeholder mismatch)**: 이미지 두 장을 주면서 텍스트 안에는 예약표를 하나만 넣어, 앞 이미지를 조용히 재사용하거나 잘라 버리지 않고 명시적 오류로 멈추는지 확인한다.
2. **손상된 프레임·오디오(corrupt media)**: 특정 워커만 손상 파일을 만났을 때 모든 분산 프로세스가 동일한 배치 카운트와 통신 순서를 유지하는지 확인한다.
3. **큐가 가득 찬 시점의 재개(resume)**: 미리 읽어 오기 대기열이 꽉 찬 순간 체크포인트를 저장하고 재개해, 이어지는 64개 미디어 ID와 PTS가 중단 없는 실행과 일치하는지 비교한다.
4. **죽은 코드북(dead codebook)**: 일부 코드북 칸이 전혀 선택되지 않도록 한쪽으로 쏠린 작은 데이터셋을 흘려보내 사용률 경보와 코드 부활(recovery) 정책이 제대로 작동하는지 확인한다.

각 실험에는 기대 지표와 기각 기준을 미리 적어 둔다. 예약표 실험에서 즉각 예외가 나지 않더라도 라벨·위치 지도가 설계 의도대로 정확히 유지된다면 허용된 동작일 수 있다. 손상 매체가 대체 표본을 끌어왔다면 대체 표본 ID가 장부에 남아야 한다. 재개 후 체크섬 차이가 증강 시드 정책 차이로 명쾌하게 설명된다면 표본 완전 일치(sample-exact) 등급은 탈락이지만 통계적 재개(statistical resume)라는 한 단계 낮은 보증 등급으로는 분류할 수 있다.

체크포인트 재고 목록(inventory)도 빠짐없이 챙긴다. 공동 학습 시에는 비전·오디오 토크나이저, 프로젝터, 디코더 가중치와 각각의 옵티마이저 상태를 모두 담는다. 여기에 커리큘럼 단계, 매체 샘플러, 매체 증강 RNG, 코드북 EMA 누적치, 손실 스케일러, 스케줄러 시계가 함께 들어가야 한다. 프로세서 설정 파일과 외부 코덱 라이브러리는 텐서 파일 안에 들어가지 않더라도 산출물 명세서(artifact manifest)에 해시와 버전으로 단단히 묶어 둔다.

어댑터(adapter)만 학습한 멀티모달 모델은 내보내기(export) 결과물에 프로젝터와 비전 어댑터가 빠짐없이 포함되었는지 확인한다. 언어 어댑터만 달랑 저장하고 새로 학습한 프로젝터를 빠뜨리면 모델 로딩은 멀쩡히 성공하면서도 시각 연결이 완전히 끊어져 버린다. 병합된 배포 산출물과 서빙 런타임 환경에서 동일한 미디어 바이트→특징→첫 로짓까지 단계별로 대조해야 안심할 수 있다.

독자용 관측 추적표(trace)는 한 표본의 여정을 `decode 12ms→resize/crop 3ms→vision 18ms→projector 1ms→decoder 31ms→backward 72ms`처럼 구간별로 쪼개 기록한다. 시간 숫자 자체보다 각 구간을 건너가는 텐서의 신원을 하나로 잇는 것이 진짜 목적이다. 각 구간마다 미디어 ID, 특징 형상, 유효 라벨 수, 실행 장치와 스트림을 함께 붙이고, 데이터 로더의 미리 읽기와 GPU 연산이 제대로 겹쳐 돌아가는지(overlap) 보이도록 호스트와 디바이스 타임스탬프를 나란히 찍는다.

비전 구간 시간이 갑자기 길어졌다면 입력 해상도와 패치 수가 이전과 같은지부터 먼저 본다. 패치 수가 그대로라면 커널·자료형·클럭 변화이고, 패치 수가 늘었다면 입력 데이터 분포가 무거워진(workload drift) 탓이다. 디코더 구간이 느려졌다면 결합 후 시퀀스 길이와 패딩 비율을 확인한다. 전체 끝에서 끝(end-to-end) 평균 시간 하나만 쳐다보면 이 둘을 영영 구분할 수 없다.

## 21.4 한 표본을 processor에서 loss까지 종단 추적한다

가상의 336×336 RGB 이미지와 “표지판의 숫자는?”이라는 질문을 사용하자. processor가 336을 유지하고 patch 14를 쓰면 24×24=576 patch가 생긴다. class token을 버리는 feature selection이라면 projector 입력은 `[1,576,D_v]`다. 질문 template 안 image placeholder 하나가 576개 embedding으로 확장되고 text가 12 token이라면 decoder 입력 길이는 대략 588이다. 실제 special token을 포함한 값은 atlas에서 확인한다.

label은 assistant 답 “42”와 EOS 위치만 유효하다고 하자. visual 576개와 prompt token은 attention context이지만 CE 분모에는 들어가지 않는다. `M=3`인데 전체 길이 591로 loss를 나누면 gradient scale이 약 197배 달라진다. framework가 token mean을 이미 반환한 뒤 accumulation에서 다시 sequence length로 나누는 이중 reduction도 검사한다.

forward atlas는 pixel checksum, vision patch output, selected feature, projector output, merged embedding, first decoder block, logits를 잇는다. backward atlas는 LM head, decoder first/last block, projector, vision last block의 gradient를 잇는다. vision freeze라면 마지막 값이 없어야 하고 projector는 있어야 한다. 이 한 사례가 processor와 loss를 동시에 검산한다.

### 21.4.1 음성 표본을 waveform에서 decoder loss까지 추적한다

16kHz 3초 waveform은 48,000 sample이다. 25ms window와 10ms hop을 쓰면 boundary/padding 정책에 따라 약 300 frame이 된다. log-Mel `[80,L]`을 encoder가 subsample하면 decoder가 보는 audio token은 더 짧다. “3초니까 300 token”이라고 단정하지 않고 feature extractor와 encoder stride를 각각 계산한다.

transcription target이 8 token이면 audio frame은 context이고 8개 target이 loss 분모다. codec language model처럼 RVQ code를 예측한다면 `[Q,L]`의 어느 축을 flatten하고 codebook별 vocabulary offset을 쓰는지가 label contract다. codebook 0만 학습되고 뒤 codebook gradient가 0인지 histogram으로 확인한다.

시간 이동 augmentation 후 transcript alignment가 유지되는지 synthetic click와 timestamp token으로 시험한다. resume 전후 waveform chunk offset, augmentation seed, feature checksum을 비교한다. final WER만 같아도 sample window가 다르면 sample-exact는 아니다.

### 21.4.2 영상 표본을 timestamp에서 token까지 추적한다

10초 29.97fps 영상에서 8 frame을 uniform sample한다고 하자. frame index를 `round(linspace(0,N-1,8))`로 고르는 구현과 timestamp로 고르는 구현은 variable frame rate에서 다르다. 실제 PTS와 decoded pixel hash를 manifest에 둔다. tubelet이 2 frame씩 묶이면 temporal token 수는 4이고 spatial patch 수와 곱해진다.

audio-video 모델은 각 video token이 가리키는 시간 구간과 audio frame 구간을 연결한다. padding된 마지막 tubelet과 audio tail을 mask한다. cross-modal contrastive loss가 있으면 positive pair ID와 distributed negative pool의 owner를 저장한다. all-gather된 embedding으로 negative를 만들 때 다른 rank의 gradient가 통과하는지 detach 여부를 읽는다.

network decode stall이 GPU idle로 나타나는지, 긴 video가 batch padding을 키우는지 trace한다. input queue depth, decode latency, H2D bytes, vision/video kernel과 decoder 시간을 함께 본다.

### 21.4.3 test pyramid를 raw asset부터 update까지 쌓는다

가장 아래에는 processor pure-function test가 있다. 고정 bytes가 예상 crop/PTS/token shape를 내는지 검사한다. 다음은 model unit test로 placeholder와 feature count, mask, logits shape를 검사한다. 그 위에는 backward test로 projector/tower/decoder gradient 정책을 검사한다. 그 위에는 checkpoint roundtrip과 worker/rank resume test가 있다. 마지막은 작은 overfit과 modality-specific eval이다.

아래 test가 통과하지 않으면 위 점수는 해석하지 않는다. 반대로 위 품질 test 하나가 processor의 모든 edge case를 증명하지 않는다. test 이름을 나열하지 말고 어떤 invariant와 failure branch를 검증하는지 표에 기록한다.

corrupt media, zero-length audio, multiple images, odd resolution, missing placeholder, all-ignore label, dead codebook, variable frame rate를 최소 fixture로 둔다. production codec 전체를 재현하지 못하면 coverage 한계로 남긴다.

옵션을 바꿀 때에는 설정 파일의 전후 차이만 볼 것이 아니라 실제 텐서와 상태 변화(diff)를 함께 기록해야 한다. `image_size`는 패치 수, 연산량(FLOP), 병합 후 시퀀스 길이와 메모리를 한꺼번에 바꾼다. `vision_feature_layer`는 프로젝터가 건네받는 표현의 추상화 수준과 형상을 바꿀 수 있다. `freeze_vision_tower`는 파라미터 소유권과 옵티마이저·체크포인트 상태를 바꾼다. `num_frames/FPS`는 PTS 명세서와 토큰 수를, `audio_hop_length`는 프레임 속도와 시간 정렬을, `codebook_count`는 비트레이트·타깃 형상·임베딩 표 크기를 바꾼다.

옵션마다 설정 전후만 저장하지 않고 예상 패치 수와 실측 패치 수, 옵티마이저 파라미터 집합, 체크포인트 키 목록, 유효 타깃 수, 피크 메모리의 실제 차이를 대조한다. 옵션을 바꿨는데도 아무 변화가 없다면 코드에서 무시되는 분기(no-op branch)이거나 이전에 만들어 둔 전처리 캐시를 그대로 읽고 있을 가능성을 의심한다.

이로써 이 장의 전반부 판정 기준이 분명해진다. 같은 미디어 바이트가 고정된 프로세서 위에서 언제나 같은 특징·토큰 신원을 만들고, 자리 예약표·위치·라벨이 어긋남 없이 맞물리며, 역전파 소유권이 동결 정책과 일치하고, 학습 재개 뒤 표본과 PTS 흐름이 약속한 등급으로 복구되어야 한다. 벤치마크 평균 점수가 높다는 사실만으로 이 앞단 계약들을 대신할 수는 없다.

실제 대형 모델의 품질과 처리량을 읽을 때에는 공개 논문·모델 카드 수치와 로컬 재현 실행을 구분한다. 이 장의 텐서 계산은 독자용 소형 픽스처로 직접 실행해 볼 수 있지만, 프로덕션 클러스터의 디코더 비결정성과 코덱 버전 차이는 별도의 현장 검증 대상이다.

모호한 설명을 만났을 때에는 다음 질문들로 숨은 주어를 걸러 낸다. “이미지를 토큰으로 바꾼다”는 문장을 만나면 연속 특징 벡터인지 이산 코드 번호인지 묻는다. “해상도를 높였다”면 크기 조절과 잘라내기 뒤의 실제 패치 격자와 어텐션 연산량을 묻는다. “오디오 토큰”이라면 log-Mel 프레임, 인코더 잠재 벡터, RVQ 인덱스 중 무엇인지 묻는다. “영상 32프레임”이라면 원본 PTS와 추출 정책을 묻는다. 그럴듯한 용어보다 텐서의 실제 신원이 언제나 먼저다.

마찬가지로 “비전 타워를 얼려서 메모리가 줄었다”면 파라미터 기울기, 옵티마이저 상태, 순전파 활성화 가운데 정확히 무엇이 줄었는지 묻는다. “멀티모달 손실”이라면 채점 위치와 분모, 매체별 가중치를 묻는다. “결정론적(deterministic) 재현”이라면 미디어 디코딩, 증강, 모델 커널, 생성 샘플링 중 어디까지 보장하는지 묻는다. 명확한 답이 없다면 주장의 범위를 정직하게 좁혀야 한다.

실제 운영에서는 예외를 내며 멈추지 않고 조용히 스며드는 오류가 훨씬 위험하다. 프로세서 캐시 키에 잘라내기나 코덱 리비전이 빠져 낡은 특징이 재사용되거나, 예약표 개수는 딱 맞는데 두 이미지의 순서가 뒤바뀌거나, 다중 이미지 프롬프트에서 배치 펼치기·접기(flatten/unflatten) 인덱스가 엇갈리거나, 전부 무시(`-100`)된 표본이 분모만 부풀리거나, 손상 미디어 대체가 특정 프로세스에서만 일어나거나, 체크포인트에는 있던 프로젝터가 배포 내보내기에서 누락되는 사고들이다. 이런 오류들은 결과 문장도 그럴듯하게 나오고 평균 손실도 내려가기 때문에 신원, 순서, 분모, 소유권, 파생 산출물을 각각 단언문(assert)으로 잠가 두어야 잡을 수 있다.

다음 22장과의 인계 접점도 여기서 확정된다. 22장의 확산·플로 모델은 원본 픽셀 자체가 아니라 21장이 만들어 낸 연속 잠재 텐서(latent)나 이산 코드를 출발점 `x_0`로 건네받는다. 따라서 VAE·토크나이저의 정규화 범위, 잠재 스케일, 형상, 코드북 어휘와 마스크가 곧 노이즈 과정의 입력 계약이 된다. 이 눈금이 달라지면 똑같은 이름의 확산 스케줄러를 써도 전혀 다른 확률 궤적을 학습하게 된다.

이를 위해 `MediaSampleID→RepresentationID→NoiseTrajectoryID`를 하나의 추적 간선(edge)으로 묶는다. 원본 매체와 복원 기준 표본을 함께 보존해 두어야, 22장의 확산 생성 결과에 문제가 생겼을 때 표현 압축 단계의 정보 손실인지 디노이저·솔버 단계의 오류인지 깨끗하게 분리할 수 있다. 이 인계 기록이 없으면 22장의 품질 평가가 토크나이저 오류를 생성 모델 오류로 잘못 떠안게 된다.

마지막으로 인계 명세서(handoff manifest)를 실제로 열어 눈으로 검산한다. 이미지에는 원본·픽셀·패치·프로젝터 체크섬을, 오디오에는 파형·log-Mel 또는 RVQ 체크섬을, 영상에는 PTS·프레임·튜브릿 체크섬을 남긴다. 모든 매체에 정규화 수치, 유효 마스크, 위치 번호, 채점 대상 수와 프로세서 리비전을 함께 적는다. 텐서 형상만 있고 바이트 신원이 없거나, 체크섬만 있고 생성 설정이 빠져 있다면 재생성 계약은 아직 미완성이다.

독자는 다음 절로 넘어가기 전에 합성 표본 하나를 두 번 연속 처리해 보고, 데이터 워커 수를 바꾸어 세 번째로 처리해 본다. 결정론적으로 선언한 경계까지 체크섬이 정확히 일치하는지 확인하고, 달라지는 경계는 허용오차와 물리적 원인을 기록한다. 프로젝터를 한 스텝 갱신한 뒤 기울기 소유자와 체크포인트 키 목록도 대조한다. 이 세 가지 검사가 통과해야 다음 장의 노이즈 궤적이 흔들림 없는 바닥 위에서 출발하며, 미지원 코덱이나 비결정적 디코더, 다중 노드 전처리 차이는 숨기지 않고 명확한 지원 경계로 남겨 둔다.

## 21.5 patch·frame·projector gradient를 손으로 검산한다

입력 이미지가 `336×336`이고 패치 크기가 `14×14`라면 여백 채우기와 잘라내기 뒤 패치 격자는 `24×24`, 즉 576개가 된다. 맨 앞에 CLS 대표 토큰을 붙이면 577개가 될 수 있고, 프로젝터가 `2×2` 인접 공간 병합(spatial merge)을 수행하면 144개로 줄어든다. 따라서 “이미지 토큰 576개”라는 말은 프로세서 잘라내기 규칙, 비전 타워 출력 선택, 병합 분기를 함께 고정했을 때만 정확한 의미를 갖는다.

이미지 두 장이 들어간 프롬프트에서는 자리 예약표가 144토큰 구간 두 개로 정확히 펼쳐지는지, 배치 단위로 한데 펼쳤다 다시 접은(flatten/unflatten) 뒤에도 두 이미지의 순서가 뒤바뀌지 않는지 확인한다. 텍스트 토큰이 80개이고 이미지 토큰이 288개라면 어텐션 시퀀스 길이는 삽입 규칙에 따라 368 부근이 되지만, 문장 시작(BOS)·구분자·줄바꿈 토큰이 덧붙을 수 있으므로 언제나 실제 토큰·특징 장부를 기준으로 삼는다. 음성 대조군(negative control)으로는 형상과 개수는 그대로 둔 채 두 이미지의 특징 순서만 맞바꾸어 본다. 형상 검사만 있다면 조용히 통과하겠지만, `image-ID→feature-span` 체크섬 검사는 즉시 실패해야 다중 이미지 순서 뒤집힘을 잡을 수 있다.

### 21.5.1 audio frame과 mask를 수치로 맞춘다

16kHz 음성 10초는 160,000개의 샘플이다. 25ms 창(window)과 10ms 이동 간격(hop)을 쓰면 양끝 경계 처리 방식에 따라 약 998–1,001개의 프레임이 나온다. 중앙 여백(`center` padding), 리샘플링, 무음 잘라내기(trim)가 프레임 수를 바꾸므로 공식 프로세서 소스의 특징 추출기 심볼과 설정값을 함께 고정한다.

두 utterance를 1,000 frame으로 padding했지만 유효 frame이 700과 1,000이면 loss denominator는 target 설계에 따라 1,700이어야 한다. sample별 mean을 평균하면 짧은 음성이 과가중될 수 있다. CTC, autoregressive codec와 contrastive objective는 target 축이 다르므로 이름을 분리한다.

negative control은 padding frame에 nonzero target을 넣고 loss가 변하는지 본다. mask가 맞으면 변하지 않아야 한다. resampler revision을 바꾸어 waveform checksum과 feature checksum guard가 새 RepresentationID를 만드는지도 확인한다.

### 21.5.2 video timestamp trace를 재계산한다

30fps 12초 영상에서 8 frame을 균등 sampling한다면 frame index만 저장하지 않고 원본 PTS와 decode order를 저장한다. variable-frame-rate 영상은 `index/fps`가 실제 시각이 아니다. seek가 keyframe에서 시작해 decoder revision에 따라 선택 frame이 달라질 수 있다.

각 sampled frame에는 original media digest, PTS, decode pixel checksum, crop/resize와 final tensor digest를 기록한다. tubelet이 2 frame을 묶으면 temporal token count와 padding mask를 기록한다. frame 8개가 들어왔다는 사실만으로 시간 정렬이 맞는 것은 아니다.

negative fixture는 동일 pixel을 다른 PTS에 배치한다. appearance-only checksum은 같지만 temporal manifest가 달라야 한다. 질문이 “언제 문이 열렸는가”라면 PTS 오류가 label alignment를 깨므로 final answer score 이전에 잡는다.

### 21.5.3 projector gradient의 소유권을 증명한다

vision tower를 freeze하고 projector와 language adapter만 학습한다고 하자. startup ownership 표는 vision parameter gradient 없음, projector/adapter gradient 있음, frozen base delta 0을 기대한다. 한 golden update 뒤 parameter group별 gradient norm과 delta checksum을 비교한다.

projector output 144×hidden에서 activation은 language dtype, vision output은 다른 dtype일 수 있다. cast 위치와 layer norm을 소스 좌표로 기록한다. projector gradient가 0이면 placeholder span이 attention/loss 경로에 연결됐는지, detach와 mask를 본다.

finite-difference는 작은 float64 projector와 synthetic vision feature에서 selected scalar를 검사한다. production fused tower 전체를 수치 미분하지 않는다. checkpoint save/reload 뒤 projector key가 missing/unexpected 없이 복원되고 logits가 tolerance 안인지 본다.

대조학습(contrastive loss)의 분모 역시 손으로 검산해야 한다. 배치 안에 이미지-텍스트 짝이 4개 들어 있다면 `4×4` 유사도 행렬이 만들어지고 대각선 칸이 정답 짝(positive)이 된다. 분산 수집(distributed gather)을 쓰면 전역 배치 크기, 중복 표본, 온도 계수가 목적함수 자체를 바꾼다. 프로세스별 국소 평균을 다시 평균 내지 말고 전역 행·열 손실의 분자와 분모를 직접 기록한다.

만약 똑같은 이미지를 설명하는 두 개의 캡션이 한 배치에 우연히 함께 들어오면 다른 하나를 오답(false negative)으로 밀어낼 수 있으므로 다중 정답 마스크와 계열 ID가 필요한지 목적함수 계약에서 결정한다. 또한 텍스트와 이미지를 한 블록에 이어 붙이는 시퀀스 패킹에서는 앞 문서의 이미지 특징 구간을 다음 문서의 질문이 훔쳐보지 못하도록 블록 대각선(block-diagonal) 마스크와 위치 번호 초기화(reset), 손실 마스크를 인덱스 표로 잠가 두어야 한다.

contributing language token, modality token과 auxiliary loss denominator를 따로 기록한다. image token이 많다는 이유로 language loss의 sample weight가 달라지는지 확인한다. packing efficiency와 학습 의미를 함께 본다.

[sample-repeat playbook](../playbooks/03-sample-repeat.md)으로 packed row lineage와 duplicate family를 확인한다. negative fixture는 image span owner를 이웃 row로 바꾸되 block shape는 유지한다. owner assertion과 known answer가 실패해야 한다.

구현 근거와 실패 경계를 고정한다.

processor의 decode/resize/crop/normalize, model의 placeholder expansion, vision/audio encoder, projector와 loss mask를 `repository@commit:path:symbol`로 기록한다. config field가 소비되는 branch, input/output shape·dtype와 side effect를 적는다. model card의 processor 이름만으로 구현을 고정하지 않는다.

Transformers 계열이면 `AutoProcessor` 진입에서 실제 architecture-specific processor/model forward로 내려간다. remote code를 쓴다면 exact revision과 custom Python digest를 포함한다. upstream test는 shape/serialization 중 무엇을 보장하는지 구분한다.

line number만 인용하지 않고 symbol과 semantic anchor를 둔다. upgrade 시 crop default, image token expansion과 loss mask branch diff를 보고 영향 fixture를 선택한다. 실행하지 않은 codec/GPU path는 미검증으로 남긴다.

tokenizer mismatch와 modality placeholder.

special token `<image>`가 tokenizer에서 하나의 ID인지 여러 text token으로 쪼개지는지 exact fixture로 확인한다. vocabulary resize 뒤 embedding/head가 checkpoint와 호환되는지 본다. chat template가 placeholder 앞뒤 newline을 추가하면 position과 expansion 위치가 달라진다.

[tokenizer mismatch playbook](../playbooks/04-tokenizer-mismatch.md)은 raw prompt bytes, template, special-token mapping과 token IDs를 요구한다. weight 또는 projector를 의심하기 전에 이 경계를 검증한다. processor와 tokenizer revision을 bundle로 서명한다.

negative control은 동일 문자열의 tokenizer JSON만 바꾸어 special ID를 이동시킨다. startup guard가 산출물 불일치를 거부해야 한다. output이 우연히 그럴듯하다는 이유로 자동 remap하지 않는다.

corruption과 replacement 정책.

decode 실패 media를 black image나 zero audio로 대체하면 training은 계속되지만 label과 입력이 불일치한다. `drop`, `quarantine`, `deterministic replacement` 중 정책을 선언하고 count·family와 loss denominator를 기록한다. rank마다 decoder 결과가 달라지는 것을 막는다.

corrupt fixture, truncated file와 unsupported codec을 넣어 processor가 같은 failure code를 내는지 본다. retry가 mutable remote URL에서 다른 bytes를 받지 않게 original digest를 고정한다. skip으로 특정 source가 과소표집되는지도 draw ledger에서 본다.

실제 원문은 접근 제한 quarantine에 두고 공개 regression에는 synthetic corrupt media를 사용한다. processor update 뒤 과거 quarantine을 재처리하면 새 RepresentationID와 dataset revision을 만든다.

multimodal 재현 package의 필드.

패키지는 media manifest, decode/crop/timestamp, representation tensor schema/checksum, placeholder/token span, valid/loss mask, projector ownership과 golden update를 포함한다. image/audio/video numeric fixtures와 negative order/padding/corruption controls를 둔다.

독립 검토자는 336 image의 patch count, 10초 audio frame, video PTS와 multi-image order를 재계산한다. 소스 좌표와 loaded processor/model revision이 일치하는지 확인한다. checksum만 있고 생성 config가 없으면 실패다.

22장에는 verified RepresentationID와 normalization/scale, mask·position과 미지원 codec/modality를 넘긴다. 이 패키지가 있어야 diffusion/flow의 noise objective가 잘못된 representation을 학습하는 문제와 분리된다.

정렬·curriculum 장애를 사례로 읽는다.

training loss는 내려가지만 “두 번째 이미지의 색” 질문에서 첫 이미지를 답한다고 하자. multi-image count와 tensor shape는 정상이다. trace에서 placeholder span owner, flattened feature order와 batch unflatten index를 비교한다. image 0/1 checksum이 prompt placeholder 1/0에 연결됐다면 순서 오류다.

단일 이미지 evaluation이 높았던 이유는 order dimension이 없었기 때문이다. 두 이미지의 pixel을 교환한 paired fixture, 같은 pixel과 다른 caption의 negative control을 추가한다. projector weight를 다시 학습하기 전에 preprocessing/collator 소스 분기를 고친다.

fix 뒤 golden token/feature checksum, answer와 gradient를 재검증하고 cache key에 image order manifest가 들어가는지 본다. stale feature cache를 지우는 것만으로 끝내지 않고 key regression을 만든다. 기존 checkpoint가 잘못된 alignment를 학습했으므로 data-only fix 뒤 retrain 또는 영향 평가가 필요하다.

audio-text alignment 사건.

ASR transcript는 맞지만 audio question answering이 긴 clip 끝부분을 무시한다고 하자. valid frame mask, feature truncation과 label span을 본다. processor max frames에서 tail이 잘렸는데 transcript는 full text를 사용했다면 input-target 불일치다.

10초/30초/경계 길이 fixture에서 waveform duration, frame count, truncation side와 answer event timestamp를 기록한다. tail event가 잘린 row는 학습에서 거부하거나 windowing/segment label로 바꾼다. padding frame과 잘린 frame을 같은 ignore reason으로 합치지 않는다.

fix 뒤 frame denominator, projector/encoder gradient와 length-bucket performance를 본다. 짧은 clip 평균만 좋아졌다는 이유로 승인하지 않는다. resample/codec path와 실제 production audio가 같은지 지원 표에 둔다.

modality dropout과 curriculum.

text-only, image, audio row를 섞을 때 batch마다 modality contribution을 기록한다. curriculum이 image 70%에서 audio 30%로 바뀌면 global loss 변화가 model 회귀인지 mixture 변화인지 분리한다. modality별 numerator/denominator와 sampled family ledger가 필요하다.

modality dropout은 missing media robustness를 위한 augmentation일 수 있지만 placeholder, mask와 target을 일관되게 바꿔야 한다. image를 drop하고 질문/answer는 image 의존인 채 두면 contradictory row다. drop RNG와 실제 count를 checkpoint한다.

negative control은 media feature만 zero로 만들고 placeholder/target을 유지한다. validation이 이를 정책상 dropout 또는 invalid row로 명확히 분류해야 한다. silent zero feature를 정상 image로 세지 않는다.

multimodal OOM 수치 분석.

text sequence 512와 image token 576을 결합하면 attention length가 약 1,088이 되어 quadratic attention element가 text-only 대비 대략 `(1088/512)^2≈4.5`배다. 실제 memory는 head, kernel, checkpoint와 fused path에 따라 다르지만 증가 방향을 예측할 수 있다.

두 image면 token merge가 없다면 1,664로 더 커진다. OOM에서 batch만 줄이기 전에 crop/patch/merge와 placeholder count를 확인한다. [OOM playbook](../playbooks/05-oom.md)에 modality token, sequence bucket과 peak range를 넘긴다.

token merge를 켜 memory가 줄면 representation과 quality가 바뀐 새 experiment다. same checkpoint에서 cache/token schema가 호환되는지 확인하고 image detail/grounding evaluation을 다시 실행한다.

지원 범위와 negative matrix.

행에는 image codec/size, audio rate/duration, video codec/fps, processor/model revision과 single/multi-image/modal combination을 둔다. 열에는 decode checksum, token/frame count, order/mask, gradient, checkpoint/export와 production parity를 둔다.

negative matrix는 image swap, audio padded target, video PTS shift, wrong placeholder token, corrupt media, cache-key omission과 missing projector를 포함한다. 각 fault의 expected first assertion을 적는다. 최종 task score만 실패 조건으로 두지 않는다.

독립 검토자가 image/audio/video 손계산과 negative fixture를 재실행하고 미지원 codec·remote decoder를 확인한다. 지원 표 밖의 media는 자동 fallback하지 않고 명시적 error/quarantine 정책을 적용한다.

독자의 최소 실습.

첫째 synthetic 28×28 image와 patch 14로 4 patch를 만들고 exact tensor 순서를 검산한다. 둘째 짧은 sine waveform으로 frame 수와 padding mask를 손계산한다. 셋째 timestamp가 명시된 color frame video로 sampling PTS를 확인한다.

세 representation을 text placeholder에 넣고 projector 한 update의 gradient owner와 checkpoint reload를 본다. image order, audio pad target과 video PTS를 하나씩 깨 negative assertion을 확인한다. 실제 대형 model이 없어도 processor/collator 계약은 검증할 수 있다.

보고에는 소스 리비전, manifest, expected/actual checksum과 미실행 GPU/model path를 적는다. 이 실습을 통과한 뒤에만 실제 private media와 장기 training을 사용한다.

배포·분산 경계를 검증한다.

processor와 projector가 한 장비에서 맞았다고 배포 경계까지 닫히지는 않는다. decoder backend, 시간축, modality별 padding과 shard 배치가 달라지면 같은 원본도 다른 token sequence가 된다. 이제 단일 표본의 표현 검증에서 나아가 오디오·영상·자막의 시간 좌표와 분산 owner를 함께 고정한다.

## 21.6 세 modality의 공간·시간 좌표를 processor 계약으로 묶는다

앞 절의 손계산은 modality마다 따로 보였지만 실제 collator에서는 한 batch 계약으로 만난다. 여기서는 “언제·어디를 관측했는가”라는 시공간 좌표를 먼저 고정한 뒤, 그 좌표가 processor shape와 placeholder 수를 결정하고, 다시 유효 loss 수와 실패 위치를 결정하는 인과 사슬로 묶는다.

### 21.6.1 frame index보다 presentation timestamp를 쓴다

영상의 100번째 frame은 고정된 시간이 아니다. variable-frame-rate 영상에서는 container time base와 PTS를 읽어야 한다. 음성은 sample index를 sample rate로 나눈 시간축을 갖는다. 자막은 별도의 시작·종료 시각을 갖는다. 세 축을 단순 index로 묶으면 decode backend를 바꾸는 순간 정렬이 달라진다.

TorchCodec 고정 commit `60db9be740ea8205a92068bce03bae9d985806c0`의 [`VideoDecoder`](https://github.com/pytorch/torchcodec/blob/60db9be740ea8205a92068bce03bae9d985806c0/src/torchcodec/decoders/_video_decoder.py)는 index 접근과 presentation-time 접근을 별도 API로 둔다. Decord commit `d2e56190286ae394032a8141885f76d5372bd44b`의 [`VideoReader`](https://github.com/dmlc/decord/blob/d2e56190286ae394032a8141885f76d5372bd44b/python/decord/video_reader.py)는 batch index와 fast/accurate seek 경로를 구분한다.

API 차이는 사소한 편의가 아니라 “어느 frame을 보았는가”라는 데이터 계보 차이다.

manifest에는 container 시작 시각, stream time base, 원 PTS, decode 뒤 frame PTS, audio sample range, subtitle interval을 남긴다. augmentation이 2.0초 clip을 뽑았다면 seed뿐 아니라 선택한 시간 구간을 기록한다. resume 때 RNG만 복원하고 decoder가 다른 keyframe에서 seek하면 같은 표본이 아니다.

### 21.6.2 AV sync를 숫자로 검산한다

48 kHz 음성에서 sample 96,000은 2초다. 29.97 fps 영상의 nominal frame 60은 정확히 2초가 아닐 수 있다. frame PTS가 60,060이고 time base가 1/30,000이면 2.002초다. 허용 오차를 한 frame이라고 선언할지 20 ms라고 선언할지는 task에 따라 다르다. lip-reading은 더 엄격하고 장면 설명은 느슨하다.

golden fixture에는 clap이나 입술 닫힘처럼 관측 가능한 sync event를 넣는다. decode→crop→resample→batch collate 뒤에도 audio peak와 video event의 offset이 범위 안인지 검사한다. 평균 offset만 보면 일부 표본의 큰 drift가 상쇄되므로 p50/p95/max와 duration별 slope를 본다.

### 21.6.3 worker별 media backend를 동일하게 고정한다

node image에 설치된 ffmpeg codec, hardware decode 여부, color conversion이 다르면 같은 asset hash에서도 tensor가 달라질 수 있다. decode library revision, codec build, pixel format, resample filter를 run manifest에 넣는다. golden asset의 decoded tensor hash는 완전 일치 또는 명시한 tolerance로 비교한다.

고장 주입은 한 worker만 다른 ffmpeg build를 쓰게 하는 것이다. checksum gate가 admission 전에 잡아야 한다. 학습 loss가 이상해질 때까지 기다리면 원인을 projector나 optimizer에서 찾게 된다.

## 21.7 vision patch·grid·placeholder 예산을 역산한다

### 21.7.1 patch와 merge가 sequence length를 결정한다

높이 $H$, 너비 $W$, patch 크기 $P$라면 기본 patch 수는 $\lceil H/P\rceil\lceil W/P\rceil$다. spatial merge가 $m\times m$이면 decoder에 들어갈 시각 token은 대략 그 수를 $m^2$로 나눈다. 영상은 여기에 temporal patch 또는 sampled frame 수가 곱해진다. 이미지 장수만으로 batch 비용을 예측할 수 없는 이유다.

Transformers commit `550d7b3834670483a4df436541272c055dc364bf`의 [`Qwen2VLImageProcessor`](https://github.com/huggingface/transformers/blob/550d7b3834670483a4df436541272c055dc364bf/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py)는 flattened patch와 `image_grid_thw`를 함께 만든다.

같은 revision의 [`Qwen2.5-Omni processor`](https://github.com/huggingface/transformers/blob/550d7b3834670483a4df436541272c055dc364bf/src/transformers/models/qwen2_5_omni/processing_qwen2_5_omni.py)는 grid와 FPS를 이용해 modality placeholder 길이와 temporal index를 만든다. grid metadata는 로깅 장식이 아니라 embedding insertion의 cardinality 계약이다.

예를 들어 448×448, patch 14, merge 2이면 32×32 patch가 256 token으로 줄어든다. 같은 이미지를 896×896으로 올리면 1,024 token이다. pixel 수 네 배가 attention sequence도 네 배로 만들고, self-attention 일부 비용은 제곱으로 뛴다. curriculum에서 해상도를 올릴 때 learning rate만 아니라 token budget과 batch composition을 다시 계산해야 한다.

### 21.7.2 dynamic resolution은 sampling 정책이다

긴 변을 고정 resize하면 작은 글자를 잃고, 원 해상도를 유지하면 문서 이미지가 batch를 독점한다. min/max pixels, aspect-ratio bucket, tile 수를 정책으로 둔다. “이미지 30%”라는 mixture weight보다 실제 vision token 비율을 계측한다.

표본마다 `raw_pixels`, `resized_pixels`, `grid_thw`, `vision_tokens`, `text_tokens`, `truncated`를 남긴다. loss를 modality별로 집계할 때 sample 평균과 supervised-token 평균을 모두 본다. 고해상도 한 장이 수백 저해상도 표본만큼 gradient unit을 가질 수 있다.

### 21.7.3 placeholder와 feature cardinality를 fail closed로 검사한다

LLaVA commit `c121f0432da27facab705978f83c4ada465e46fd`의 [`llava_arch.py`](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py)는 vision feature를 image placeholder 위치에서 text embedding 사이에 넣고 label mask를 재작성한다.

Qwen2.5-Omni의 [`modular_qwen2_5_omni.py`](https://github.com/huggingface/transformers/blob/550d7b3834670483a4df436541272c055dc364bf/src/transformers/models/qwen2_5_omni/modular_qwen2_5_omni.py)는 modality feature를 mask 위치에 `masked_scatter`한다.

feature 수와 placeholder 수가 다르면 truncate나 broadcast로 넘어가면 안 된다. sample ID, grid, placeholder span, feature shape를 출력하고 그 batch를 격리한다. shape만 맞고 순서가 틀린 경우를 잡기 위해 각 이미지에 알려진 색상/패턴을 넣은 two-image fixture로 insertion 순서를 검사한다.

## 21.8 log-Mel·RVQ·audio loss의 서로 다른 시계를 읽는다

### 21.8.1 log-Mel은 연속 feature다

Whisper commit `5f86d1d86363843179951550570367b37c5d6f78`의 [`audio.py`](https://github.com/openai/whisper/blob/5f86d1d86363843179951550570367b37c5d6f78/whisper/audio.py)는 ffmpeg decode, mono PCM resample, pad/trim, STFT power, Mel projection, log clamp와 normalization을 순서대로 수행한다. 여기서 나온 값은 연속 feature tensor다. vocabulary lookup을 거치지 않고 audio encoder로 들어간다.

window, hop length, Mel bin, clamp floor가 바뀌면 time resolution과 dynamic range가 바뀐다. 같은 waveform이라도 다른 학습 입력이다. preprocessing을 “Whisper 방식”이라는 이름으로만 저장하지 말고 parameter와 code revision을 저장한다.

CTC와 encoder-decoder loss도 다르다. CTC는 가능한 alignment 경로를 주변화하고 input length와 target length 계약이 엄격하다. seq2seq는 decoder token 위치에서 CE를 계산한다. 같은 음성 데이터라도 blank token, timestamp token, forced prefix, padding mask가 loss-bearing unit을 바꾼다.

### 21.8.2 RVQ code에는 시간·codebook 좌표가 있다

EnCodec commit `0e2d0aed29362c8e8f52494baf3e6f99056b214f`의 [`model.py`](https://github.com/facebookresearch/encodec/blob/0e2d0aed29362c8e8f52494baf3e6f99056b214f/encodec/model.py)는 encoder ratio로 frame rate를 구하고 bandwidth에 맞춰 RVQ code 수를 선택한다. code tensor `[B,K,T]`에서 (K)는 시간축이 아니라 residual codebook 축이다.

첫 codebook은 큰 구조를, 뒤 codebook은 앞의 양자화 잔차를 근사한다. $z\approx e_{1,k_1}+\cdots+e_{K,k_K}$이므로 codebook을 독립 categorical channel처럼 취급해도 decode에서는 합성된다. bandwidth dropout은 단순 augmentation이 아니라 뒤 codebook supervision 빈도를 바꾼다.

같은 repository의 [`core_vq.py`](https://github.com/facebookresearch/encodec/blob/0e2d0aed29362c8e8f52494baf3e6f99056b214f/encodec/quantization/core_vq.py)는 EMA cluster size가 작은 entry를 sampled vector로 만료·교체한다. dead-code replacement가 rank마다 독립적으로 일어나면 code ID 의미가 갈라질 수 있다. codebook state와 EMA count도 checkpoint 대상이다.

### 21.8.3 음성 objective의 분모를 분리한다

waveform reconstruction, multi-scale STFT, adversarial, feature matching, code prediction CE가 함께 쓰일 수 있다. 각 loss는 단위와 분산이 다르다. config의 lambda만 기록하지 말고 batch별 raw loss, weighted loss, shared parameter gradient norm을 기록한다. adversarial discriminator update와 generator update의 step 비율도 상태다.

고장 주입으로 한 rank의 audio length mask를 한 frame 늘린다. loss가 거의 같아도 collective 전에 gradient shape는 같으므로 조용히 통과할 수 있다. golden batch에서 유효 frame 수와 supervised unit 수를 rank별 assert해야 한다.

## 21.9 connector·interleave·cross-attention의 gradient 길을 그린다

### 21.9.1 projector는 압축과 basis 변환을 함께 한다

vision encoder feature $v\in\mathbb R^{d_v}$를 language hidden $h\in\mathbb R^{d_l}$로 보내는 선형 projector $h=Wv+b$는 차원만 맞추는 adapter가 아니다. decoder가 이미 학습한 embedding manifold에서 의미 있는 방향으로 feature를 회전·스케일한다. $d_v>d_l$이면 null space로 정보가 사라지고, $d_v<d_l$이면 image feature는 초기에는 낮은 차원 부분공간에 놓인다.

projector-only warmup은 decoder 좌표계를 고정한 채 이 사상을 먼저 맞추려는 선택이다. 그러나 encoder와 decoder를 완전히 동결하면 connector 용량이 부족할 수 있다. projector→상위 vision block→language block 순으로 unfreeze하는 curriculum을 비교한다. 각 phase의 trainable parameter manifest와 optimizer state를 분리한다.

### 21.9.2 interleave가 position geometry를 바꾼다

이미지 token을 text 중간에 삽입하면 뒤 text token의 position이 밀린다. multimodal RoPE는 시간·높이·너비 축을 별도로 부호화할 수 있다. placeholder 제거 후 feature insertion 순서와 position ID 생성 순서가 엇갈리면 shape는 맞지만 attention geometry가 틀어진다.

검산 fixture는 image 앞·중간·뒤 세 위치에 같은 질문을 놓고 position ID와 causal mask를 덤프한다. label shift 뒤 image 위치와 padding 위치가 `-100`인지, 첫 answer token이 supervision에 들어가는지 확인한다. Qwen2.5-Omni의 같은 `modular_qwen2_5_omni.py`에서 embedding scatter 뒤 language logits와 labels로 loss가 계산되는 구간을 한 호출 사슬로 읽는다.

### 21.9.3 collapse를 feature·gradient에서 조기에 찾는다

connector가 평균적인 language embedding 하나만 내면 loss가 잠시 내려갈 수 있다. modality token의 covariance spectrum, sample 간 cosine distance, gradient norm을 본다. image를 shuffle했는데 loss가 거의 같다면 decoder가 이미 text shortcut만 쓰는 중이다.

반증 실험은 동일 text에 다른 image를 붙인 contrast batch와 동일 image에 다른 question을 붙인 batch다. logits sensitivity와 answer flip을 측정한다. representation probing은 인과 증거가 아니므로 image ablation과 feature permutation을 함께 수행한다.

mixture·curriculum·resume를 하나의 상태로 저장한다.

설정 비율과 실현 비율을 구분한다.

dataset sampler가 image 40%, audio 30%, video 30%를 뽑아도 decode 실패, length filter, gradient accumulation 뒤 실제 loss unit 비율은 다르다. sample count, modality token, supervised token, optimizer step 기여를 각각 집계한다. distributed sampler에서는 rank별 편차도 본다.

curriculum state는 phase 이름만이 아니다. dataset weight, resolution/FPS/duration cap, augmentation strength, trainable module, loss lambda, optimizer group, RNG cursor를 포함한다. phase 전환 직전과 직후 golden batch를 실행해 token count와 gradient owner 변화가 의도와 맞는지 본다.

exact resume의 최소 상태.

sampler cursor, worker seed, asset decode parameters, selected time interval, crop, masking, codebook dropout, dynamic batching queue, accumulation microstep, optimizer/scheduler/scaler, trainable scope가 필요하다. data loader prefetch queue까지 byte-exact resume하기 어렵다면 sample-exact 보장 범위를 명시하고 first-divergence를 측정한다.

resume 테스트는 N step 연속 run과 K step 저장→재시작→N-K step run을 비교한다. sample ID, transform trace, loss-unit count, logits checksum, gradient norm, parameter checksum 순서로 최초 불일치를 찾는다. 최종 checkpoint만 비교하면 원인 위치를 잃는다.

22장으로 넘기는 계약.

이 장이 넘기는 것은 단순 embedding tensor가 아니다. modality별 원 시간/공간 좌표, tokenizer/encoder revision, connector와 interleave 위치, mask, loss 분모, mixture 실현값을 포함한 `MultimodalBatchID`다. 22장의 diffusion은 이 표현을 condition 또는 생성 상태로 사용한다. condition이 무엇인지 고정하지 않으면 scheduler 비교도 의미가 없다.

최종 인수 조건은 여섯 가지다. 원 asset에서 loss-bearing unit까지 역추적할 수 있어야 한다. placeholder와 feature cardinality가 fail closed여야 한다. audio/video sync fixture가 decode backend 변경을 잡아야 한다. modality shuffle이 성능을 떨어뜨려야 한다. resume 첫 step의 표본과 transform이 같아야 한다. config weight와 실현 gradient mixture를 모두 보고해야 한다.

멀티모달 loss를 한 개의 숫자로 압축하지 않는다.

supervision topology를 먼저 그린다.

멀티모달 모델이라고 모든 modality가 직접 loss를 받는 것은 아니다. image encoder와 projector가 language CE를 통해 간접 gradient만 받을 수 있고, contrastive loss나 reconstruction loss가 별도로 붙을 수 있다. speech model은 CTC와 decoder CE, codec reconstruction을 동시에 가질 수 있다. 각 loss에서 어느 parameter까지 gradient가 흐르는지 표로 만든다.

```text
loss                 direct target        gradient owner
language CE          answer token         LM + connector + encoder(해제 시)
contrastive          paired sample        projection heads + encoders
codec reconstruction waveform/spectrum    decoder + quantizer + encoder
commitment           latent/codebook      encoder 또는 codebook
```

loss 이름이 같아도 mask 분모가 다르면 mixture가 달라진다. language CE는 answer token 수, contrastive loss는 valid pair 수, reconstruction은 audio sample이나 STFT bin 수로 정규화될 수 있다. batch별 `raw_sum`, `denominator`, `reduced_loss`, `lambda`, `weighted_loss`를 기록한다.

gradient route를 hook으로 확인한다.

작은 golden batch에서 encoder, connector, 첫 language block, LM head의 gradient norm을 저장한다. image를 제거했을 때 connector gradient가 0이 되는지, text-only row가 vision encoder를 건드리지 않는지 확인한다. gradient checkpointing이나 frozen module 때문에 `grad is None`인 경우와 실제 0 tensor를 구분한다.

모달리티별 microbatch를 따로 backward해 shared parameter gradient cosine을 구한다. 음성과 영상 gradient가 계속 음수라면 sampling weight만 조절해서 해결되지 않을 수 있다. adapter 분리, alternating update, gradient projection을 실험하되 throughput과 generalization trade-off를 같이 본다.

contrastive batch의 global negatives를 검산한다.

분산 contrastive 학습은 다른 rank embedding을 gather해 negative로 쓸 수 있다. gather가 autograd를 보존하는지, local positive index가 global offset과 맞는지 확인한다. 마지막 uneven batch나 filtered sample 때문에 rank별 batch size가 다르면 positive label이 틀어질 수 있다.

두 rank, 각 두 sample의 작은 fixture에서 similarity matrix 4×4와 target `[0,1,2,3]`를 손으로 만든다. rank 1의 target이 `[0,1]`로 남는 고장 주입을 하고 test가 잡는지 본다. temperature parameter가 learnable이면 optimizer group과 clamp 범위를 기록한다.

데이터 품질을 modality별이 아니라 사건별로 본다.

같은 사건의 중복은 cross-modal leakage다.

동일 강연의 영상, 추출 음성, 자막, 요약문이 서로 다른 데이터셋에 들어갈 수 있다. byte hash는 모두 다르다. event ID, speaker/session, source URL, 시간 구간을 연결해 split한다. train에 영상이 있고 eval에 자막만 있어도 내용 누출이다.

perceptual image hash, audio fingerprint, transcript n-gram, embedding similarity를 cascade로 쓴다. 후보를 자동 삭제하기보다 출처 계열로 묶고 사람이 경계를 검토한다. synthetic caption이 원 이미지에서 생성되었으면 caption provenance도 같은 family다.

caption 품질을 유창성으로 판정하지 않는다.

유창하지만 이미지에 없는 객체를 말하는 caption은 학습에 더 해롭다. object/attribute/relation grounding, OCR fidelity, temporal ordering을 별도 label로 둔다. captioner model과 prompt revision을 보존하고, 같은 생성기가 만든 평가 질문을 학습 caption으로 쓰지 않게 한다.

hard negative를 만들 때 한 객체만 바꾼 caption은 유용하지만 실제 이미지에 바뀐 객체도 존재할 수 있다. detector 자동 라벨만 믿지 말고 샘플 감사와 uncertainty를 둔다. relation swap과 count swap은 모델이 텍스트 shortcut을 쓰는지 드러낸다.

음성·영상 filtering은 demographic shift를 만들 수 있다.

SNR, accent confidence, face detection, motion score로 필터링하면 “깨끗한” 데이터가 특정 화자·환경에 치우친다. reject rate를 언어, 지역, 장치, duration별로 본다. 품질 threshold 전후 downstream slice 성능을 비교한다.

discarded manifest를 보존해야 threshold를 다시 평가할 수 있다. 개인정보나 권리 문제로 원 asset을 보존할 수 없다면 최소한 reject reason과 aggregate를 남긴다. 데이터 품질과 대표성은 같은 축이 아니다.

메모리와 처리량을 실제 token으로 예측한다.

collator가 OOM 분포를 만든다.

text length만 보고 batch를 만들면 큰 image grid나 긴 audio가 한 batch에 몰린다. 예상 비용을 `text_tokens + a*vision_tokens + b*audio_frames`로 근사해 bucket한다. 계수 (a,b)는 이론값보다 profiler로 fit한다. video decoder CPU memory와 pinned-memory queue도 GPU token 비용 밖에서 병목이 된다.

batch마다 max/total modality length, padding ratio, decode time, H2D time, forward/backward peak memory를 남긴다. OOM 직전 batch manifest를 저장해 exact replay한다. 자동 batch shrink가 표본을 버리거나 gradient accumulation을 바꾸지 않는지 확인한다.

variable shape와 compile cache를 연결한다.

dynamic resolution은 kernel shape와 graph compile cache를 폭발시킬 수 있다. grid bucket을 제한하면 padding은 늘지만 compile 재사용과 collective shape 안정성이 좋아진다. unique shape 수, compile time, cache eviction을 데이터 metric과 함께 본다.

한 node만 다른 bucket policy를 쓰면 collective tensor shape가 맞지 않거나 padding 분모가 달라질 수 있다. policy checksum을 rank 0에서 broadcast하고 모든 rank가 assert한다.

activation checkpoint와 frozen encoder의 trade-off.

frozen vision encoder output을 offline cache하면 GPU 계산을 줄이지만 augmentation을 고정하고 encoder fine-tuning을 막는다. cache key에 asset, crop/resize, encoder revision, dtype을 넣는다. stochastic augmentation을 cache 뒤에 적용할 수 있는지 구분한다.

encoder를 online으로 돌릴 때 activation checkpointing은 memory를 줄이고 재계산을 늘린다. frozen module은 no-grad로 activation을 저장하지 않을 수 있으므로 blanket checkpointing보다 trainable boundary에 맞춘다. profiler에서 decode·encoder·connector·LM을 stage별로 분해한다.

독자가 직접 수행할 종단 실험.

세 표본 golden batch.

첫 표본은 한 이미지와 짧은 질문, 둘째는 1초 audio와 transcript, 셋째는 두 frame video와 시간 질문으로 만든다. 작은 synthetic asset을 써서 기대 grid, frame, token, label을 손으로 알 수 있게 한다. processor output부터 loss까지 모든 shape와 mask를 snapshot한다.

실험 A는 image 두 장의 순서를 바꾸고 answer가 바뀌는지 본다. 실험 B는 audio waveform을 time shift해 sync test가 실패하는지 본다. 실험 C는 video PTS를 유지한 채 frame index만 바꿔 timestamp 기반 접근의 차이를 본다. 실험 D는 modality placeholder 하나를 제거해 fail-closed 오류를 확인한다.

학습 전 반증 질문.

이미지를 shuffle해도 metric이 유지되는가? transcript를 제거해도 audio task가 풀리는가? video의 마지막 frame만 주어도 같은 답을 내는가? 고해상도 token이 loss를 독점하는가? projector만 train할 때 representation covariance가 붕괴하는가? 이러한 반증을 통과하지 못하면 더 큰 cluster를 투입하지 않는다.

디버깅 결정 트리.

loss가 NaN이면 raw asset finite→decode tensor finite→normalization range→connector output→logits→각 loss term 순서로 간다. loss가 내려가지만 modality를 무시하면 label mask→placeholder/feature order→gradient owner→data shortcut 순서다. OOM이면 raw 해상도보다 실제 grid/token→padding→activation owner→compile shape 순서다. resume가 갈리면 sample ID→time/crop transform→feature checksum→logits→gradient로 내려간다.

최종 결과물은 golden assets, expected processor outputs, batch manifest, loss ledger, gradient route, resume trace, failure injection report다. 이 패키지가 있어야 멀티모달 학습을 “이미지를 넣었다”가 아니라 재현 가능한 계산 그래프로 설명할 수 있다.

## 21.10 LLaVA·PaliGemma·Qwen2-VL·Whisper를 같은 질문으로 비교한다

공통 tensor 계약을 세운 뒤에야 모델 이름의 차이를 읽을 수 있다. 네 계열을 processor output, media representation, fusion 위치, position·mask, loss와 trainable owner라는 같은 열에 놓고 비교한다. projector라는 이름이 같아도 placeholder splice, masked scatter, 3축 grid와 encoder-decoder cross-attention은 서로 다른 프로그램이다.

### 21.10.1 LLaVA splice와 native interleave를 구분한다

LLaVA형은 pretrained vision tower, projector, causal LM의 경계가 비교적 선명하다. connector pretraining과 instruction tuning phase를 나누어 관찰하기 쉽다. 반면 Qwen2-VL/Omni처럼 processor부터 3D position과 여러 modality가 통합된 계열은 token budget과 position geometry가 model-specific하다. “projector를 붙였다”는 공통 설명만으로는 부족하다.

두 계열을 비교할 때 vision benchmark 점수부터 보지 않는다. raw asset→processor grid→feature sequence→placeholder/interleave→position→label mask→loss의 일곱 경계를 같은 표에 넣는다. 공개 코드가 inference-only인지 labels/loss까지 있는지도 표시한다. model card의 학습 혼합 비율이 비공개라면 추정값을 사실처럼 채우지 않는다.

dual encoder와 generative decoder.

### 21.10.2 dual encoder와 generative decoder를 구분한다

dual encoder checkpoint를 vision tower로 가져오면 contrastive space가 language hidden space와 같아지는 것이 아니다. projector와 instruction data가 새 좌표계를 만든다. encoder를 너무 일찍 full fine-tune하면 retrieval representation이 무너질 수 있고, 너무 오래 동결하면 grounding이 task에 맞지 않을 수 있다. phase별 retrieval probe와 generative probe를 같이 본다.

unified discrete tokenizer의 장점과 비용.

Chameleon류처럼 image를 discrete code로 바꾸어 text token과 한 vocabulary sequence에서 학습하면 architecture가 통합된다. 하지만 image codebook 품질이 생성 상한을 정하고 vocabulary/sequence가 커진다. code ID에는 text subword와 같은 의미가 없으며 decoder가 code sequence를 image로 복원해야 한다.

### 21.10.3 discrete visual tokenizer의 장점과 비용

모델 비교 뒤 확인할 독해 체크리스트.

코드를 열었을 때 묻는 순서.

processor가 반환하는 key와 shape는 무엇인가. modality length를 어느 metadata에서 계산하는가. encoder 출력이 projection되기 전후 dtype은 무엇인가. placeholder 수와 feature 수를 누가 검사하는가. position ID와 causal mask는 insertion 전후 어느 시점에 만들어지는가. labels의 `-100` 위치와 loss denominator는 무엇인가. 어느 module이 trainable하며 optimizer group에 실제 들어갔는가. 이 질문의 답을 한 호출 사슬로 연결한다.

데이터 manifest에서 묻는 순서.

원 asset의 권리·해시·시간축은 있는가. decode와 transform revision은 있는가. event/출처 계열 split인가. synthetic caption의 생성 계보가 있는가. reject와 decode-failure가 mixture를 어떻게 바꾸었는가. sample/token/loss-unit 비율이 모두 있는가. 삭제 요청이 derived feature cache와 checkpoint까지 전파되는가를 확인한다.

실험 보고서에서 묻는 순서.

모달리티를 제거·shuffle한 반증이 있는가. shortcut slice가 있는가. trainable scope와 gradient route가 있는가. 해상도·duration·FPS 변화가 실제 token budget으로 보고되었는가. resume 보장 범위가 sample/step/metric 중 어디까지인가. 가장 큰 실패 tail을 평균과 별도로 보여 주는가를 본다.

공통 계약의 판정 기준.

멀티모달 학습은 tensor shape가 맞는다고 완성되지 않는다. 원 신호의 시간·공간 좌표가 feature와 token 위치에 보존되고, 그 위치의 label만 loss를 내며, 의도한 parameter가 gradient를 받고, 데이터 mixture가 실제 optimizer 기여로 확인되어야 한다. 여기에 분산 decode 일치, exact 또는 명시적 resume, leakage family 차단까지 닫혀야 한다.

이 장의 핵심은 modality마다 별도 마법을 외우는 것이 아니다. 모든 modality를 `원 신호의 좌표 → 표현 단위 → 결합 좌표 → supervision 단위 → parameter update`로 펼치는 습관이다. 이 습관은 22장의 noise trajectory, 23장의 parameter edit, 24장의 metric contribution을 읽는 동일한 방법이 된다.

export와 multi-node 진입 조건.

training checkpoint에는 vision tower, projector와 language model key가 있지만 export script가 language model state만 썼다고 하자. target runtime이 projector를 random initialize하거나 missing warning으로 넘기면 text output은 되지만 image grounding이 무너진다. tensor schema의 expected key set과 derivation manifest로 load 전에 실패시킨다.

base text golden만으로는 이 오류를 못 잡는다. 고정 synthetic image와 image-dependent answer, selected projector output/logits를 export 전후 비교한다. quantization이 projector를 지원하는지도 dtype/shape와 runtime loader source에서 확인한다.

negative control은 projector shard와 processor config를 각각 하나씩 누락한다. schema와 bundle gate가 서로 다른 최초 지점에서 거부해야 한다. export artifact는 model weight뿐 아니라 processor/tokenizer/template와 modality config를 하나의 bundle로 묶는다.

multi-node preprocessing 일치.

두 rank가 같은 media를 중복 처리하는 fixture에서 decode pixel/waveform, crop/sample RNG와 feature checksum이 deterministic 경계까지 같아야 한다. node별 codec library, locale와 hardware decoder가 다르면 차이가 날 수 있다. loaded decoder/library digest를 topology manifest에 둔다.

augmentation seed는 sample ID, epoch와 transform revision에서 유도하고 rank/worker 재배치 뒤 policy상 같아야 하는지 선언한다. 다른 augmentation이 허용돼도 label/manifest와 RNG ledger가 필요하다. corrupt media skip이 rank마다 달라 global batch denominator가 어긋나지 않게 한다.

negative control은 한 node의 codec revision을 바꾼다. startup compatibility 또는 feature checksum sampling audit가 잡아야 한다. 검증하지 않은 hardware decode path는 CPU reference 결과를 상속하지 않는다.

독립 검토의 중간 gate.

독자는 image patch/token, audio frame, video PTS와 modality loss denominator를 손계산할 수 있어야 한다. processor→encoder→projector→language loss의 소스 좌표와 state owner를 따라갈 수 있어야 한다.

image order, audio padding, video timestamp, placeholder/tokenizer, corruption/cache, projector export와 node codec negative control이 각자 예상 assertion에서 실패해야 한다. task 평균만으로 이 조건을 대신하지 않는다.

완료 패키지와 상대 playbook 링크, 지원 범위와 미실행 codec/model path를 독립 검토자가 확인한다. RepresentationID의 bytes/config가 닫힐 때 22장 noise trajectory에 안전하게 넘긴다.

export·multi-node 종합 fixture.

한 conversation에 image 두 장, 4초 audio와 text 질문이 있다고 하자. processor manifest는 image patch 144개씩, audio valid frame 398개, text 72 token과 각 placeholder span을 기록한다. collator가 image 순서를 유지하고 audio padding을 제외하며 assistant 40 token만 language loss에 넣는지 손으로 표를 만든다.

projector loss와 language loss가 있다면 raw numerator, denominator와 weight를 분리한다. 전체 scalar가 같아도 image owner와 audio mask가 틀릴 수 있다. 한 optimizer update에서 vision/audio freeze 정책, projector/adapter gradient와 checkpoint key를 검산한다.

negative run은 두 image order를 바꾸고 audio tail을 잘라 shape를 padding으로 복원한다. count와 batch shape는 같지만 identity/PTS·valid-mask assertion, known answer가 실패해야 한다. export에서는 audio projector 하나를 누락해 schema가 거부하는지 본다.

독립 검토자는 소스 좌표의 processor/model branch와 실제 loaded revision을 대조한다. 이 종합 fixture가 통과해도 검증하지 않은 production codec과 multi-node hardware decoder는 지원 표에 남긴다. 작은 exact 증거를 대규모 품질 일반화로 확대하지 않는다.

검토 결과에는 각 modality의 최초 실패 경계와 owner를 적는다. decode checksum이면 data/processor, feature는 맞고 projector가 다르면 model bridge, token·mask가 다르면 collator/template, export에서만 다르면 bundle/loader가 담당한다. 한 팀에 “multimodal 문제”로 넘기지 않는다. fix 뒤 same negative fault가 다시 실패하고 golden path가 통과하는지 확인한다. 승인 시각과 source/processor/model digest를 서명해 다음 장이 mutable alias를 다시 해석하지 못하게 한다.

독립 환경에서 cache를 비우고 fixture를 다시 생성해 hidden local artifact 의존성도 확인한다. 재생성 결과와 manifest가 같을 때 승인한다.

실패하면 최초로 달라진 bytes, transform revision과 담당 owner를 review record에 추가하고 반드시 완전히 독립적으로 다시 검증한다.

이 장이 넘기는 것. `MediaSampleID`, 원본 SHA, timestamp/crop manifest, feature shape, modality별 target count를 22장에 넘긴다.

마지막으로 reviewer는 수치 세 개를 임의로 골라 역산한다. 첫째, 한 영상의 `vision_tokens`를 원 해상도·sampled frame·patch·merge 설정에서 다시 계산한다. 둘째, 한 음성의 valid frame과 label token을 waveform duration·hop length·padding mask에서 다시 구한다. 셋째, language loss의 numerator와 denominator를 assistant label mask에서 재합산한다. dashboard의 값과 손계산이 다르면 평균 metric을 승인하지 않는다.

또한 feature cache를 비운 run과 채운 run을 같은 golden batch로 비교한다. cache hit가 결과를 바꾼다면 key에 transform이나 encoder revision이 빠진 것이다. 서로 다른 rank 수로 재실행할 때 sample order가 달라도 global mixture와 gradient accumulation 의미가 유지되는지 확인한다. rank 수 변화 뒤 scheduler step이나 loss denominator가 달라지면 재현 범위를 별도 run lineage로 분기한다.

지원하지 않는 경로도 결과물이다. 검증하지 않은 codec, hardware decoder, variable-frame-rate container, 긴 audio, 다중 image 수, dynamic resolution 범위를 표에 남긴다. smoke test 한 건을 모든 media로 일반화하지 않는다. 새 경로를 열 때는 해당 decoder·processor·interleave·loss fixture를 추가하고 `MediaSampleID` schema version을 올린다.

이 절차의 목적은 문서를 무겁게 만드는 것이 아니라 문제의 최초 owner를 빨리 찾는 것이다. raw bytes가 다르면 ingestion, decoded tensor가 다르면 media backend, feature가 다르면 encoder/transform, embedding sequence가 다르면 connector/collator, logits가 다르면 model, loss만 다르면 labels/reduction을 본다. 이 분기가 자동화되어 있으면 대규모 학습에서 발견한 이상을 작은 golden batch로 축소할 수 있다.

최종 승인자는 “멀티모달 성능이 좋아졌다”는 결론 옆에 무엇을 보지 못했는지도 쓴다. 공개 inference 코드에서 확인한 사실과 실제 학습 loop에서 검증한 사실, model card에서만 알려진 사실을 구분한다. 이 정직한 경계가 다음 장의 diffusion condition과 그다음 장의 knowledge change 평가를 오염시키지 않는다.

승인 뒤에도 drift 감시는 계속한다. modality별 decode 실패율, token 길이 분위수, padding 비율, loss 분모, gradient norm, cache hit, first-divergence 표본을 시계열로 남긴다. 평균이 안정돼도 특정 언어·codec·해상도 bucket의 tail이 움직이면 새 데이터 generation을 격리한다. 알람은 모델 품질 점수보다 먼저 입력 계약 변화를 가리켜야 한다.

독자는 이제 새 모델을 만났을 때 이름을 외우는 대신 다섯 경계를 찾을 수 있다. 신호를 자르는 함수, 표현을 만드는 함수, modality를 결합하는 함수, label을 배치하는 함수, loss를 줄이는 함수다. 이 다섯 좌표와 state owner를 고정하면 architecture가 달라져도 같은 방법으로 학습 경로를 검증할 수 있다.

검증 체크포인트. 같은 manifest로 두 번 전처리했을 때 token/feature checksum과 유효 label 수가 같아야 한다. 검증 범위도 함께 기록한다. 미검증 경계와 담당 owner도 다음 장에 명시적으로 인계한다.

## 21.11 processor→model→loss 함수 호출 사다리를 읽는다

이제 개념 계약을 실제 함수 호출에 겹쳐 놓는다. 호출 이름을 나열하는 것이 목적이 아니다. 각 함수가 modality clock을 어느 단위로 바꾸고, 반환 shape의 소유권을 누구에게 넘기며, 그 결과가 loss mask와 denominator에 언제 반영되는지를 확인해야 한다. 장애가 나면 이 사다리의 반환값을 위에서 아래로 대조해 최초 불일치를 찾는다.

비교표의 설명을 실제 코드로 내린다. processor가 만든 key와 shape에서 시작해 tower `forward`, projector·merger·resampler, placeholder 또는 cross-attention mask, loss reducer와 optimizer group까지 호출자와 피호출자를 잇는다. 이름이 비슷한 utility보다 실제 trainer가 통과한 branch를 권위 경로로 삼는다.

멀티모달 학습을 이해하는 가장 빠른 길은 모델 이름을 외우는 일이 아니라 샘플 하나가 어느 함수에서 어떤 텐서로 바뀌는지 추적하는 일이다. 원본 샘플에는 대화 메시지, 이미지·음성·영상의 URI, 시간 구간, 해상도 같은 메타데이터가 있다. 데이터셋의 `__getitem__`은 이들을 읽지만, 반환 객체가 곧 모델 입력은 아니다. processor가 텍스트 토큰화와 매체 전처리를 수행하고, collator가 길이를 맞추며, 입력 준비 함수가 placeholder를 실제 feature 열로 치환한다. 이 네 경계의 계약이 어긋나면 손실은 계산되면서도 잘못된 위치를 학습한다.

LLaVA 계열에서는 `sources/training-multimodal-llava/llava/train/train.py`의 데이터 준비 경로와 `llava_trainer.py`의 optimizer 구성이 서로 다른 질문에 답한다. 전자는 이미지 placeholder와 대화 label을 배치하고, 후자는 `mm_projector`를 별도 learning-rate group으로 분리한다. `llava_trainer.py:165-192`가 decay 여부와 projector 여부를 교차해 네 그룹을 만드는 까닭은 이미 언어 공간을 형성한 decoder와 아직 두 공간을 접착해야 하는 connector의 적정 이동 크기가 다르기 때문이다. 같은 학습률은 connector를 너무 느리게 정렬하거나 decoder를 먼저 훼손할 수 있다.

Qwen2-VL의 경로는 connector 하나보다 복잡하다. `sources/transformers-v5.15.1/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py`에는 patch embedding, rotary position 계산, vision block, merger, 언어 모델 호출이 분리돼 있다. 각 `forward`에서 `[batch, channel, time, height, width]`, patch 열, merged token 열 중 무엇을 받는지, `grid_thw`가 어디까지 살아 있는지 적어야 한다. grid를 잃은 뒤에는 같은 길이의 열이어도 원래 시간·공간 이웃을 복구할 수 없다.

collator는 값뿐 아니라 좌표계를 배치한다.

텍스트 collator는 padding과 label의 `-100` 마스킹을 주로 책임진다. 멀티모달 collator에는 매체 개수, 매체별 token 수, 공간·시간 grid, placeholder와 asset의 대응이 더해진다. 따라서 불변식은 `len(pixel_values)` 같은 단일 길이가 아니라 매체 인덱스, placeholder 순번, feature offset의 결합이다.

안전한 테스트는 이미지가 없는 샘플, 이미지 한 장, 해상도가 다른 이미지 두 장, 프레임 수가 다른 영상, 비어 있는 음성을 한 배치에 일부러 섞는다. 배치 이후 각 샘플 offset으로 feature를 다시 잘라 원본과 대응시킨다. 개수만 같고 순서가 바뀌는 오류를 잡으려면 테스트용 단색·체커보드·시간 ramp를 써서 connector 직전 통계를 확인한다. 의미를 아는 합성 입력이 shape test를 alignment test로 바꾼다.

이미지 feature가 언어 embedding 사이에 끼어들면 label도 같은 길이로 확장해야 한다. 이미지 구간에는 대개 다음 텍스트 token 정답을 주지 않으므로 ignore index를 채운다. 그러나 BOS, 이미지 시작·끝, newline 처리 convention이 processor와 모델에서 다르면 label이 한 칸씩 밀린다. `[BOS, 사용자, IMG, 질문, 답변]`처럼 짧은 fixture에서 IMG가 세 feature token으로 전개된 뒤의 embedding과 label을 손으로 적고, 각 위치가 무엇을 예측하는지 확인한다.

optimizer group을 파라미터 이름까지 감사한다.

이름 기반 group 분리는 module rename에 취약하다. 기대 파라미터가 정확히 한 group에 속하는지, frozen parameter가 어느 group에도 없는지, group별 parameter 수·dtype·weight decay·학습률이 resume 전후 같은지 검사한다. `requires_grad=False`와 learning rate 0도 같지 않다. 전자는 activation 저장, gradient 통신, optimizer state 할당을 줄일 수 있지만 후자는 계산과 state를 남길 수 있다.

단계적으로 tower를 해제할 때는 새 파라미터를 optimizer에 언제 넣는지, Adam moment를 0에서 시작하는지, scheduler의 현재 step에 어떤 학습률이 되는지를 상태로 저장한다. 이 정보를 복원하지 않으면 weight가 같은 checkpoint에서 출발해도 첫 update가 달라진다. 고정 probe batch에서 connector, vision 마지막 block, language embedding의 gradient norm을 비교하면 누가 정렬 비용을 떠안는지 보인다.

### 21.11.1 vision tower를 해상도와 token 예산으로 읽는다

patch 크기를 `p`, 높이와 너비를 `H,W`라 하면 patch 수는 대략 `N=(H/p)(W/p)`다. vision self-attention의 score 행렬은 `N²`에 비례하므로 각 변을 두 배로 키우면 patch 수가 네 배, attention 항은 열여섯 배가 된다. connector가 열을 줄이기 전에 tower는 이 비용을 이미 지불한다. 동일 batch size라도 동적 해상도의 `sum(T_i H_i W_i)`가 요동하므로 OOM과 step time을 샘플 수로 예측하면 안 된다.

인접 patch 병합은 공짜 압축이 아니다. 단순 평균은 저주파를 남기고 작은 글자·얇은 경계·짧은 시간 변화를 지운다. 학습된 merger도 학습 분포에서 loss가 요구한 방향만 보존한다. 따라서 token 절감률과 함께 OCR의 작은 글자, chart의 얇은 선, 영상의 짧은 사건 slice를 평가한다. 병합 전후 covariance의 고윳값, retrieval alignment, conditional loss를 함께 보면 압축과 정렬을 구분할 수 있다.

tile과 crop은 위치 계약을 요구한다.

고해상도 이미지를 tile로 나누면 tile 내부 위치와 전체 이미지 위치가 모두 필요하다. 단순 연결은 서로 먼 경계 token을 이웃으로 만들 수 있다. global thumbnail, local tiles, separator, 2D rotary 좌표 중 무엇을 쓰는지 config와 processor 양쪽에서 확인한다. 질문이 가리키는 물체를 crop이 지우면 정답은 더 이상 입력에서 도출되지 않는다. 이는 보통 label noise가 아니라 조건부 정보 삭제이므로 질문·bounding box·OCR 영역과 augmentation을 연동한다.

rank별 workload도 patch budget으로 맞춘다. 긴 영상이나 고해상도 이미지가 한 rank에 몰리면 다른 rank는 collective에서 기다리고 profiler에는 NCCL 시간이 길게 보인다. rank별 patch 수, 전처리 시간, vision forward, language forward, collective wait를 같은 step ID로 기록해야 통신 병목과 입력 불균형을 구분한다.

위치 부호의 단위를 검증한다.

2D 또는 3D rotary position을 쓰는 모델은 좌표 값뿐 아니라 좌표 단위가 계약이다. frame index와 실제 timestamp, patch index와 원본 pixel 위치는 같지 않다. frame drop이나 tile reorder 뒤 position ID가 단조 증가해도 사건과 어긋날 수 있다. 작은 격자에서 좌표를 출력해 손으로 계산한 sin·cos phase와 비교하고, processor가 만든 grid와 모델이 소비한 grid를 같은 fixture에 보존한다.

### 21.11.2 audio tower를 waveform·frame·decoder 시계로 읽는다

음성 학습에는 waveform sample, spectrogram frame, 출력 token의 서로 다른 clock이 있다. sample rate가 16 kHz라고 encoder가 초당 16,000개 token을 보는 것은 아니다. window와 hop으로 log-Mel frame을 만들고 convolution stride가 시간을 다시 줄인다. Whisper의 `sources/transformers-v5.15.1/src/transformers/models/whisper/feature_extraction_whisper.py`와 `modeling_whisper.py:540-648`을 함께 읽어야 duration에서 encoder 열 길이까지 연결된다.

Whisper encoder의 `forward`는 feature length, convolution, positional embedding, encoder layer를 잇고 decoder의 cross-attention이 그 열을 조건으로 쓴다. 같은 파일 `modeling_whisper.py:1241-1333`의 audio-classification `projector`는 이름은 같아도 시각-언어 connector와 역할이 다르다. 여기서는 encoder hidden size를 분류 차원으로 투영한다. 저장소 검색에서 같은 명칭을 찾았다는 이유로 같은 개념이라 묶으면 안 된다.

padding과 silence를 구별한다.

고정 길이 log-Mel에서 무음과 padding은 값이 비슷할 수 있지만 무음은 관측된 사건이고 padding은 관측하지 않은 영역이다. mask가 이 차이를 잃으면 모델은 padding 패턴을 문장 끝 단서로 학습한다. 유효 음성은 같고 padding 길이만 다른 쌍에서 encoder의 유효 구간 출력과 loss가 유지되는지 검사한다. 잘린 마지막 phoneme, 실제 무음, decode 실패로 생긴 0도 별도 fixture로 둔다.

가변 길이 음성은 processor가 산출한 유효 frame 수로 bucketing한다. 원본 duration만으로는 resample과 feature extraction 뒤 길이를 정확히 예측하지 못할 수 있다. augmentation seed는 sample ID와 epoch에서 결정적으로 유도하고, manifest에는 원본 hash, sample rate, resampler revision, 유효 frame, crop offset을 남긴다.

codec token의 손실 분모를 분리한다.

neural codec의 RVQ는 여러 codebook이 residual을 순서대로 설명한다. codebook `k`마다 분포와 난이도가 다르므로 `L=sum_k lambda_k L_k`의 각 `L_k`, 활성 token 수, perplexity, code usage entropy를 따로 기록한다. 앞쪽 codebook의 큰 신호가 뒤쪽 residual codebook의 붕괴를 가릴 수 있다.

전체 reconstruction loss가 줄어도 일부 code만 반복 사용하는 collapse가 일어난다. 흔한 소리는 유지되지만 희귀 음색과 자음이 사라질 수 있다. dead-code 비율, ASR intelligibility, speaker similarity를 분리해 tokenizer 오차와 생성 모델 오차를 같은 숫자에 합치지 않는다.

### 21.11.3 video sampling을 시간 사건으로 읽는다

영상의 결정은 몇 장을 보느냐보다 어느 시간에서 무엇을 보존하느냐다. 균일 sampling은 긴 정적 구간을 대표하지만 짧은 사건을 놓친다. shot-aware 방식은 장면 전환에, motion-aware 방식은 움직임에 유리하지만 정적인 자막이나 도표를 놓칠 수 있다. manifest에 원본 FPS, duration, 선택 timestamp, sampling 정책과 seed를 저장한다.

시간 위치는 frame index보다 실제 timestamp와 연결해야 한다. 서로 다른 FPS 영상을 같은 frame index로 취급하면 같은 숫자가 다른 시간을 뜻한다. temporal RoPE의 scale factor를 processor와 model config 양쪽에서 확인하고, clip concat과 frame drop 뒤 timestamp가 원본 사건을 계속 가리키는지 검증한다.

straggler를 데이터 경로부터 찾는다.

영상은 storage, CPU decoder, host memory, GPU를 가로지른다. rank별 step time 차이가 나면 `read`, `decode`, `sample`, `resize`, `host-to-device`, `vision-forward`, `language-forward`, `collective`를 각각 계측한다. 한 rank의 decode tail latency가 collective wait로 보일 수 있기 때문이다. GPU timeline의 빈 구간과 dataloader queue depth를 함께 본다.

decode 실패를 rank별로 조용히 건너뛰면 global sample order와 gradient denominator가 달라진다. 모든 rank가 같은 batch를 폐기하거나, 사전에 검증한 대체 ID를 결정적으로 고르거나, zero-weight placeholder로 collective shape를 유지하는 정책 중 하나를 고정한다. 실패 횟수, asset hash, decoder 오류를 checkpoint 외부 감사 로그에도 남긴다.

실제 정보량으로 global batch를 말한다.

`batch_size × world_size × accumulation`은 멀티모달 global batch를 충분히 설명하지 못한다. optimizer step당 text token, image patch, audio frame, video frame의 합과 분포를 함께 보고한다. curriculum에서 영상 비중이 늘면 sample 수가 같아도 compute와 gradient 분포가 달라진다.

microbatch마다 modality 구성이 다를 때 각 microbatch loss를 먼저 평균한 뒤 합치는 식과 모든 유효 token loss를 합쳐 한 번 나누는 식은 같지 않다. 원하는 추정량을 먼저 쓰고 DDP의 자동 평균 계수까지 넣어 실제 구현식을 검산한다. 손실 값만 로그하지 말고 분자와 modality별 분모를 남긴다.

objective를 gradient 충돌로 읽는다.

`L=lambda_text L_text + lambda_align L_align + lambda_recon L_recon`에서 가중치만 보아서는 실제 영향력을 모른다. 각 항의 규모, 공유 파라미터에 대한 gradient norm, gradient cosine이 중요하다. 두 gradient의 cosine이 음수면 한 항을 개선하는 update가 다른 항을 악화하는 방향이다. weight 변경은 단순 강조가 아니라 공유 표현의 이동 방향을 바꾼다.

모든 step의 gradient를 저장할 필요는 없다. 고정 probe batch에서 connector, tower 마지막 block, language embedding과 decoder 중간 block의 norm과 선택한 손실 쌍 cosine을 주기적으로 측정한다. align loss가 줄면서 language gradient가 폭증하면 connector가 해결할 변환을 decoder가 대신 떠안는 중일 수 있다.

mixed precision 장애를 목적함수 변화와 구분한다.

dynamic loss scale은 underflow를 막기 위한 수치 장치이고 modality loss weight는 목적함수다. 로그에서 둘을 같은 `scale`로 부르면 분석이 꼬인다. overflow로 step이 skip된 시점에는 batch 구성, unscaled gradient norm, scaler 값, optimizer와 scheduler step counter를 함께 남긴다. scheduler가 skip된 optimizer step에도 증가했는지 확인한다.

tower별 dtype이 다르면 connector 경계의 cast가 학습 그래프 일부가 된다. fp32 normalization 뒤 bf16 projection인지, fp16 tower 출력 자체를 저장하는지에 따라 작은 feature가 사라지는 위치가 다르다. 고정 fixture로 tower 출력, cast 직후, connector 출력의 finite 비율과 오차를 비교한다.

조건부 경로의 unused parameter를 설계한다.

텍스트 전용 batch에서는 vision tower가 호출되지 않을 수 있다. DDP가 모든 parameter의 gradient를 기다리면 hang이나 오류가 난다. `find_unused_parameters=True`는 동작을 돕지만 graph traversal 비용과 bucket 준비가 달라진다. modality를 항상 섞을지, tower별 batch와 조건부 collective를 설계할지, zero-valued 연결을 둘지 선택해야 한다.

world size 2의 정적 fixture에서 rank별 modality를 다르게 주고 gradient가 생긴 파라미터 이름을 비교한다. 실제 대규모 실행 대신 테스트 설계와 기대 불변식을 코드 옆에 남겨 두면 첫 장비 실행에서 원인을 빠르게 줄일 수 있다.

체크포인트를 재현 상태로 정의한다.

멀티모달 checkpoint에는 weight 외에도 processor config, tokenizer added token, image normalization, resize/crop, audio sample rate와 Mel 설정, video sampling이 포함돼야 한다. `llava_trainer.py:239-247`처럼 projector만 저장하는 경로는 단계 학습에 유용하지만 그 파일만으로 모델을 복원할 수 있다는 뜻은 아니다. base LLM, vision encoder revision, projector type, special-token convention이 맞아야 한다.

`sources/training-multimodal-llava/docs/MODEL_ZOO.md:51-57`이 projector와 base LLM·vision encoder 호환성을 강조하는 이유도 이 계약 때문이다. shape가 같다는 것은 좌표계가 같다는 증거가 아니다. export manifest에는 저장소 commit, config와 processor hash, 파라미터 이름·shape, freeze map을 함께 기록한다.

partial load를 실패 목록으로 검증한다.

`strict=False`는 호환성 정책이 아니다. missing, unexpected, shape-mismatch key를 분류해 기대 목록과 대조한다. projector-only load라면 언어·vision key 누락은 기대되지만 projector key 하나의 누락은 치명적이다. load 직후 고정 입력의 connector 출력까지 허용오차로 비교한다.

adapter에는 base revision, target module, merge dtype과 순서가 더해진다. vision linear까지 LoRA를 붙였는지 language attention만 대상으로 했는지에 따라 의미가 달라진다. 양자화 base에서 학습한 adapter를 full-precision base에 합칠 때 동일성을 가정하지 말고 probe를 통과시킨다.

exact resume를 샘플 순서까지 검증한다.

checkpoint 직전과 직후의 global sample ID, augmentation seed, modality token count를 작은 ring buffer로 남긴다. streaming dataset에는 shard permutation, worker별 cursor와 byte offset도 필요하다. 영상 decoder 버전이 바뀌면 같은 timestamp에서 다른 frame을 고를 수 있으므로 container와 codec revision까지 환경 manifest에 묶는다.

resume 뒤 첫 batch ID, optimizer group, moment, scaler, scheduler step을 이전 실행의 예상 상태와 비교한다. weight checksum만 같은 checkpoint는 exact resume의 충분조건이 아니다.

실패를 최초 불일치 표로 좁힌다.

“이미지 질문 성능이 떨어졌다”는 진단 가능한 문장이 아니다. asset hash, decode 결과, normalized tensor, patch 수, tower 출력, connector 출력, 삽입 embedding, mask, label, loss 항, gradient, update 순으로 두 실행을 비교한다. 최초로 달라진 단계가 원인 후보의 상한을 정하고 뒤 차이는 대부분 전파 결과다.

| 증상 | 먼저 고정할 경계 | 반증 실험 | 흔한 원인 |
|---|---|---|---|
| OCR만 급락 | crop·resize·grid | 고정 원본 크기와 crop | 작은 글자 소실, tile 순서 |
| 음성 끝 누락 | duration·feature mask | padding 길이만 바꾼 쌍 | 무음과 padding 혼동 |
| 영상 관계 급락 | timestamp·frame ID | 동일 frame 순서 fixture | 시간 좌표 재설정 |
| 텍스트 능력 급락 | language gradient·LR group | connector만 학습한 대조군 | decoder 과이동 |
| rank별 loss 차이 | modality budget | 같은 manifest slice 강제 | 불균형·skip 정책 |
| resume 후 발산 | cursor·optimizer state | 다음 한 step 비교 | sampler·moment 불일치 |

지표를 교차 slice로 자른다.

이미지·음성·영상을 각각 평가하는 데서 멈추지 않는다. 해상도, 길이, 언어, 화자, 배경 소음, frame rate, 질문 유형과 답변 길이의 교차 slice가 필요하다. slice가 많으면 표본이 줄므로 분모와 신뢰구간을 붙이고 핵심 slice를 사전에 정한다.

connector drift는 cosine 하나로 판단하지 않는다. norm, covariance spectrum, retrieval recall, conditional loss를 함께 본다. cosine이 같아도 norm 변화가 attention logit scale을 바꾸고, 평균 norm이 같아도 특정 방향이 붕괴할 수 있다.

capability와 안전을 같은 lineage에 묶는다.

텍스트 안전 필터는 이미지나 음성으로 우회될 수 있다. 출시 패킷에는 정상 품질, modality별 공격 성공률, 도구 호출 위험, 개인정보 재현, 변환 공격 강건성을 함께 넣는다. 25장의 red-team asset hash와 prompt family ID를 공유하면 실패를 학습 데이터와 checkpoint까지 역추적할 수 있다.

설명을 구현 작업으로 바꾸는 작업 계약.

새 저장소에서는 processor, collator, 입력 준비, tower, connector, decoder, loss, trainer, checkpoint 경계를 찾는다. 각 경계의 입력·출력 shape와 dtype, mask, gradient, 저장 상태와 고정 revision 좌표를 기록한다. 합성 asset 하나로 전체 경로를 손으로 재구성해 코드 결과와 비교하기 전에는 대규모 설정을 논하지 않는다.

최소 인수 패키지는 원본·전처리 hash, token·patch·frame budget, placeholder-feature bijection, label mask, loss 분자·분모, optimizer membership, rank별 workload, checkpoint lineage, resume 다음 batch, modality별 평가 slice를 포함한다. 이 패키지가 있어야 성능 변화에서 깨진 계약을 질문할 수 있다.

이미지는 공간 표본, 음성은 연속 시간 신호, 영상은 사건의 부분 관측, 텍스트는 tokenizer가 만든 이산 열이다. 공통 transformer에 넣어도 측정 과정과 손실 분모는 같아지지 않는다. 좋은 구현은 차이를 명시적인 processor·mask·position·objective 계약으로 연결하고, 좋은 디버깅은 그 계약을 역순으로 풀어 최초 불일치를 찾는다.

connector를 선형대수와 최적화 문제로 해부한다.

vision encoder의 출력 한 행을 `v∈R^{d_v}`, language model이 기대하는 embedding을 `e∈R^{d_l}`라 하자. 가장 단순한 connector는 `e=Wv+b`다. 이 식은 차원만 맞추는 배관처럼 보이지만 실제로는 두 표현 공간의 basis와 scale을 함께 바꾼다. `W`의 singular value가 몇 축에 몰리면 vision feature의 많은 방향이 같은 language 방향으로 눌린다. 반대로 큰 singular value가 있으면 작은 vision perturbation이 decoder 입력에서 크게 증폭된다.

MLP connector는 `e=W_2 φ(W_1v+b_1)+b_2`로 비선형 경계를 만들 수 있다. 표현력은 늘지만 데이터가 부족할 때 특정 caption 패턴을 외우기 쉬워진다. connector만 pretrain하는 단계와 full instruction tuning 단계를 나누는 이유는 처음에는 두 공간의 거친 정렬을 안정적으로 만들고, 그 뒤 task-conditioned interaction을 학습하기 위해서다. 이 단계 구분은 `freeze` 설정, optimizer group, checkpoint 파일과 함께 재현해야 한다.

선형 connector의 gradient는 한 샘플에서 `∂L/∂W=(∂L/∂e)v^T`인 outer product다. 배치 전체 update의 rank와 방향은 vision feature의 span과 decoder가 돌려보낸 error vector에 의해 정해진다. 데이터에 특정 시각 개념이나 언어 표현이 부족하면 그 방향은 충분히 갱신되지 않는다. “더 많은 image-text pair”보다 feature covariance와 error covariance가 어떤 방향을 덮는지 보는 편이 정렬 실패를 더 정확히 설명한다.

scale mismatch를 attention logit까지 추적한다.

connector 출력 norm이 text embedding보다 두 배 크다고 하자. layer normalization이 뒤에 있으면 괜찮다고 단정하기 쉽지만 normalization 위치와 residual 경로에 따라 첫 attention의 query·key scale과 residual 비율이 달라질 수 있다. attention logit은 대략 `q·k/√d`이므로 norm 변화가 softmax 포화로 이어질 수 있다. connector 출력과 같은 위치의 text embedding norm, 첫 block normalization 전후, attention entropy를 함께 기록한다.

정렬 단계에서는 modality token의 평균·표준편차만 맞추는 것으로 부족하다. 방향별 분산, token 간 상관, position에 따른 norm도 본다. 모든 이미지 token이 비슷한 방향이면 평균과 표준편차는 정상이어도 attention이 개별 patch를 구분하지 못한다. effective rank와 pairwise cosine 분포가 collapse의 조기 신호가 된다.

connector 용량과 token compression을 분리한다.

MLP 층을 늘리는 일과 patch 수를 줄이는 일은 서로 다른 축이다. 전자는 feature별 변환의 표현력을 바꾸고, 후자는 sequence의 정보 병목과 decoder 비용을 바꾼다. resampler나 query-former는 학습 가능한 query로 variable-length feature를 고정 개수 token으로 압축한다. 이때 query 수는 단순한 성능 knob가 아니라 decoder에 전달할 수 있는 독립 관측 수의 상한이다.

비교 실험은 connector 파라미터 수, 출력 token 수, decoder FLOPs를 따로 맞춘다. MLP와 resampler를 비교하면서 token 수까지 달라지면 정확도 변화가 변환 방식 때문인지 계산 예산 때문인지 알 수 없다. 고정 compute와 고정 token 두 조건을 모두 보고 Pareto frontier를 제시한다.

attention mask를 블록 행렬로 그린다.

텍스트와 이미지 token을 한 열에 섞으면 attention mask는 누가 누구를 볼 수 있는지를 정의하는 블록 행렬이 된다. decoder-only 모델에서 텍스트는 보통 causal하지만 image token 내부를 양방향으로 볼지, 앞선 텍스트를 볼지, 뒤 답변 token이 모든 image token을 볼지는 구현에 따라 다르다. 단순한 삼각 mask로 가정하면 interleave의 의미를 놓친다.

열을 `[system, user text, image, question, answer]` 블록으로 나누고 허용 연결을 0/1 표로 그린다. image block이 vision tower에서 이미 양방향 encoding을 마쳤다면 decoder 안에서는 causal 위치에 놓여도 각 image embedding 자체가 전체 이미지 문맥을 담을 수 있다. 그러나 여러 image를 interleave할 때 뒤 image가 앞 질문을 조건으로 encode되는 것은 아니다. tower 호출 시점과 decoder attention을 구분한다.

padding mask와 causal mask의 합성을 확인한다.

padding mask는 유효하지 않은 key를 숨기고 causal mask는 미래 key를 숨긴다. 구현에서 bool, additive `-inf`, 2D, 4D mask가 오가며 dtype 변환이 일어난다. fp16에서 충분히 작은 유한값을 쓰는 경우 softmax 결과가 정확히 0인지 확인한다. all-masked row는 NaN을 만들 수 있으므로 빈 modality나 완전히 ignore된 샘플 fixture가 필요하다.

left padding은 position ID와 cache 위치를 바꾼다. 학습은 right padding, 추론은 left padding을 쓰면 같은 대화의 token 위치가 달라질 수 있다. 멀티모달 placeholder 전개 후 position을 다시 계산하는지, 원래 placeholder 한 칸을 여러 feature가 공유하는지 모델별로 고정한다.

sequence packing에서 샘플 경계를 봉쇄한다.

여러 대화를 한 열에 pack하면 서로 다른 샘플이 attention으로 섞이지 않도록 block-diagonal mask가 필요하다. 이미지 feature의 variable expansion 때문에 원본 text offset만으로 block을 만들면 경계가 틀어진다. expansion 뒤 최종 offset에서 mask와 position ID를 생성하고 label도 같은 경계에서 reset한다.

packing 효율은 총 유효 token 비율만으로 보지 않는다. vision patch와 text token의 연산 비용이 다르고 tower는 decoder packing 전에 별도로 실행될 수 있다. `decoder tokens`, `tower patches`, `padding`, `samples per pack`을 분리해서 측정한다. 이미지가 큰 샘플 하나 때문에 text padding이 늘어나는 경우 modality-aware bin packing이 유리할 수 있다.

loss를 확률모형의 조건으로 다시 쓴다.

멀티모달 causal language modeling은 보통 `-log p(y_t | y_<t, x_text, x_media)`를 최소화한다. 여기서 media token 위치의 label을 ignore해도 media가 학습되지 않는 것은 아니다. 답변 token의 log probability가 media feature에 의존하므로 chain rule을 통해 tower와 connector로 gradient가 흐른다. 다만 답변이 이미 텍스트만으로 예측 가능하면 모델은 media를 무시하는 지름길을 택할 수 있다.

이 지름길을 찾으려면 같은 질문에서 media를 제거·교체·shuffle한 counterfactual을 평가한다. 정답 log probability가 거의 변하지 않으면 높은 정확도도 시각 grounding의 증거가 아니다. positive media와 hard-negative media의 log-likelihood 차이, attention attribution 변화, answer consistency를 함께 본다.

contrastive loss의 배치 의미를 해부한다.

image-text contrastive loss에서 배치의 다른 샘플은 negative가 된다. 분산 학습에서 all-gather로 global negatives를 쓰는지 local rank negatives만 쓰는지에 따라 목적함수가 바뀐다. gather된 feature에 gradient가 흐르는지 detach되는지도 다르다. world size 변경은 단지 처리량 변화가 아니라 negative pool 크기와 gradient estimator 변화가 될 수 있다.

temperature `τ`는 `sim/τ`로 logit 간격을 조절한다. 작은 `τ`는 hard negative에 큰 gradient를 주지만 잘못 짝지어진 데이터에 민감하다. 학습된 temperature가 clamp되는지, rank별 batch 크기가 다를 때 denominator가 같은지 확인한다. positive pair가 다른 rank에 중복되면 false negative가 생길 수 있으므로 asset와 caption identity를 global batch에서 검사한다.

auxiliary reconstruction의 누출을 막는다.

masked patch나 codec reconstruction loss는 표현이 입력 세부를 보존하도록 돕지만 downstream answer에 불필요한 픽셀·음향 정보를 과도하게 유지할 수 있다. 개인정보나 워터마크 같은 nuisance까지 보존할 수 있으므로 reconstruction 품질과 task relevance, privacy leakage를 함께 평가한다. auxiliary head가 export에는 빠지더라도 그것이 만든 representation bias는 본체에 남는다.

loss weight schedule도 checkpoint 상태다. 초기에 alignment를 크게 두고 후기에 instruction loss를 키우는 curriculum은 동일 최종 weight만으로 재현되지 않는다. step 기준인지 consumed-token 기준인지, modality mix 변경과 동시에 일어나는지 기록한다.

데이터 혼합을 확률표본추출로 해석한다.

데이터셋 `D_m`을 확률 `p_m`으로 선택하고 내부 샘플을 뽑는다면 관측된 modality 비율은 유한 실행에서 설정값과 다르다. 분산 sampler와 worker prefetch, decode 실패, 길이 bucketing이 실현 확률을 더 바꾼다. 로그에는 설정 `p_m`과 실제 선택 수, 성공적으로 loss에 들어간 수를 모두 남긴다.

한 샘플의 loss가 token 평균이면 긴 답변과 짧은 답변의 샘플 가중치가 달라진다. dataset sampling weight, sample weight, modality loss weight, token reduction이 곱해져 최종 gradient 기여도를 만든다. 이 네 값을 분리하지 않으면 “이미지 데이터를 30% 넣었다”는 문장은 학습 영향력을 설명하지 못한다.

curriculum의 전이를 상태기계로 만든다.

`connector warm-up → tower 일부 해제 → full instruction tuning → preference` 같은 단계는 날짜가 아니라 전이 조건을 가져야 한다. consumed modality tokens, validation grounding, connector gradient 안정성, collapse 지표 같은 조건과 최대 step을 함께 둔다. 자동 전이가 일어날 때 freeze map, optimizer group, loss weight, data mixture를 원자적으로 바꾸고 event를 checkpoint manifest에 기록한다.

resume가 전이 경계 근처에서 일어나면 이전 stage optimizer를 복원한 뒤 다시 전이하는지, 이미 전이한 상태를 불러오는지 명확해야 한다. stage ID와 transition event ID를 저장하고 동일 event를 두 번 적용하지 않는 idempotence test를 둔다.

dedup을 매체와 의미 두 층에서 수행한다.

이미지 byte hash만으로는 resize·reencode·crop 복제를 못 잡고 perceptual hash만으로는 같은 배경의 다른 텍스트를 합칠 수 있다. audio도 waveform hash, acoustic fingerprint, transcript similarity가 서로 다른 복제를 찾는다. video는 frame-level 근접성과 clip temporal overlap을 함께 봐야 한다.

평가 오염을 막을 때 caption text만 비교하면 benchmark 이미지가 다른 질문으로 학습에 들어온 경우를 놓친다. asset identity, near-duplicate media, OCR text, transcript, semantic embedding을 계층적으로 비교하고 어느 규칙으로 제외했는지 lineage를 남긴다. false positive로 제거된 데이터가 특정 언어나 문화권에 편향되지 않았는지도 표본 감사한다.

모델 패밀리 차이를 변경 가능한 계약으로 정리한다.

LLaVA형은 외부 vision tower와 비교적 명시적인 projector, decoder를 연결해 경계 추적이 쉽다. Qwen2-VL형은 동적 해상도와 grid-aware position, merger가 깊이 결합된다. Qwen2-Audio의 `sources/transformers-v5.15.1/src/transformers/models/qwen2_audio/modeling_qwen2_audio.py:414-429`는 audio projector를 구성하고, `:648-714` 부근 forward 경로가 선택된 audio feature를 projector에 통과시킨다. Whisper는 encoder-decoder ASR 조건화가 중심이다.

이들을 “모두 projector가 있다”로 묶지 않고 입력 단위, tower 출력 단위, 압축 방식, position 계약, decoder 조건화, loss 대상, freeze·export 단위를 표로 비교한다. 같은 config 이름도 효과가 다르고 같은 효과도 다른 이름으로 구현된다. 옵션 설명은 이름이 아니라 어떤 텐서 shape, 파라미터 집합, gradient와 저장 artifact를 바꾸는지까지 내려간다.

구현 좌표를 고정 revision과 테스트에 묶는다.

파일과 줄 번호는 읽기 시작점이지 영구 식별자가 아니다. source registry의 commit과 repo-relative path, symbol, line span, content hash를 함께 쓴다. upstream 변경 뒤 line이 움직여도 symbol과 hash로 재탐색할 수 있다. 한 구현 주장을 뒷받침하려면 가능하면 production 함수와 그것을 호출하거나 검증하는 test·example 좌표를 쌍으로 둔다.

LLaVA의 projector 전용 저장은 trainer의 저장 분기와 model zoo의 호환성 경고를 함께 읽는다. 전자는 실제 동작, 후자는 사용자에게 요구되는 조립 계약을 보여 준다. Qwen2-VL은 processor test에서 `grid_thw`와 placeholder expansion 기대값을 찾아 modeling forward와 연결한다. Whisper는 feature extractor의 frame 계약과 encoder 입력 검사를 연결한다.

모델 카드 주장을 검증 가능한 문장으로 바꾼다.

“dynamic resolution을 지원한다”는 문장은 최소·최대 pixel, patch·merge 규칙, batch의 허용 grid, 학습에서 본 범위, 추론 backend 제한으로 분해한다. “긴 audio를 지원한다”도 feature window, chunk overlap, timestamp token, decoder context, 평가 duration 분포로 나눈다. 지원 범위를 벗어난 입력은 성공적으로 실행돼도 품질 보장은 없다.

관측성을 텐서 계약 위에 세운다.

대시보드의 첫 층은 입력이다. modality별 성공·실패 수, 원본 길이·해상도, decode latency, 유효 frame·patch·token, padding 비율, cache hit를 본다. 둘째 층은 표현이다. tower·connector 출력 norm, finite 비율, effective rank, attention entropy를 본다. 셋째 층은 학습이다. loss 분자·분모, gradient norm, overflow, optimizer step을 본다. 넷째 층은 시스템이다. rank별 stage time, H2D 대역폭, collective wait, memory peak를 본다.

모든 metric에는 run, global step, consumed modality units, data snapshot, model revision을 label로 붙이되 sample ID처럼 cardinality가 큰 값은 trace나 exemplar에 둔다. 평균만 전송하지 말고 분위수와 오류 reason count를 유지한다. 한 modality가 완전히 빠지면 그 loss가 0으로 보이는지 missing으로 보이는지도 경보 의미를 바꾼다.

알람을 원인에 가까운 순서로 설계한다.

최종 benchmark 하락은 늦고 비싸다. decode failure 증가, token budget drift, placeholder mismatch, connector norm 변화, modality별 gradient 소실이 더 빠른 신호다. 알람은 이 순서로 계층화하고 upstream 알람이 울리면 downstream score 알람을 원인으로 오해하지 않도록 같은 incident에 묶는다.

정상 범위는 전체 평균이 아니라 modality와 주요 slice별 baseline에서 만든다. 새로운 dataset shard가 들어오는 시점에는 expected change window를 선언하지만 알람을 끄지는 않는다. 변경 승인 문서에 예상 방향과 허용 폭을 적고 실제 관측과 비교한다.

trace 하나로 rank와 sample을 연결한다.

느린 step의 trace에는 global batch ID, rank, sample들의 asset hash prefix, modality budget, 각 pipeline stage 시간을 남긴다. 개인정보 원문은 넣지 않고 별도 접근 통제 저장소의 ID만 참조한다. 동일 trace ID로 data loader 로그, GPU profiler range, NCCL event, loss exemplar를 연결하면 “통신이 느렸다”를 어느 입력이 어느 rank를 늦췄는지까지 줄일 수 있다.

작은 실험으로 큰 실패를 반증한다.

첫 실험은 한 샘플 overfit이다. 목적은 일반화가 아니라 label과 gradient 경로가 존재하는지 보는 것이다. 텍스트만으로 답할 수 없는 합성 이미지·질문을 사용하고 media shuffle에서 정답 확률이 떨어져야 한다. connector만 학습, connector+tower 마지막 block, full model 세 조건에서 gradient와 수렴 속도를 비교한다.

둘째는 두 샘플 permutation test다. 서로 다른 고유 패턴의 asset과 답을 만든 뒤 매체 순서, placeholder 순서, 배치 순서를 각각 바꾼다. 올바른 구현은 의미에 맞춰 답이 바뀌고 배치 순서 자체에는 불변이어야 한다. 이 실험은 silent cross-sample leakage를 잘 잡는다.

셋째는 resume one-step equivalence다. 같은 상태에서 연속 두 step을 간 실행과 한 step 뒤 저장·복원해 다음 step을 간 실행의 sample IDs, logits 일부, loss 분자·분모, gradient, updated parameter를 비교한다. stochastic augmentation과 dropout RNG까지 복원 범위에 포함할지 명시한다.

수치 허용오차를 단계마다 다르게 둔다.

decode와 token ID는 exact equality를 요구한다. fp32 processor 결과는 매우 작은 tolerance, bf16 tower와 분산 reduction은 더 넓은 tolerance가 필요할 수 있다. 최종 logit 허용오차 하나만 두면 앞단의 작은 불일치를 놓친다. 경계별 dtype과 연산 특성에 맞춰 absolute·relative tolerance를 정한다.

동일성이 보장되지 않는 kernel이나 hardware decoder는 통계적 등가 범위를 별도로 검증한다. 그러나 비결정성을 이유로 큰 차이를 허용하지 않는다. repeated run의 자연 변동 분포를 먼저 측정하고 변경 전후 차이가 그 범위 안인지 본다.

실패 주입을 복구 절차의 일부로 둔다.

깨진 이미지, 잘못된 sample rate, placeholder 하나 누락, NaN feature, rank 한 곳의 decode 지연, projector key 누락을 의도적으로 주입한다. 각 실패가 조용한 품질 저하가 아니라 예상한 assertion·metric·quarantine으로 이어져야 한다. 복구 후 동일 asset이 어떻게 재처리되고 lineage가 어떻게 분기되는지도 확인한다.

실무 증명표: 누가 무엇을 검증하는가.

데이터 담당자는 asset 권리·hash·decode·dedup·split 오염과 modality metadata를 증명한다. 모델 담당자는 processor-to-tower, connector, insertion, mask, loss, gradient 경계를 증명한다. 분산 담당자는 workload 균형, collective participation, optimizer ownership, checkpoint atomicity를 증명한다. 평가·안전 담당자는 counterfactual grounding, slice uncertainty, 공격 변환을 증명한다.

각 증명에는 주장, 고정 입력, 실행 또는 정적 분석 절차, 기대 결과, 실제 결과, source 좌표, 미검증 범위, owner와 expiry가 있다. “테스트 통과”만 적지 않고 어떤 불변식을 어떤 fixture가 덮는지 적는다. 테스트 파일이 존재하는 사실과 필요한 경계를 실제로 검증한다는 사실은 다르다.

출시를 막아야 하는 조건.

placeholder-feature bijection을 재현하지 못하거나 label 분모를 설명하지 못하면 출시를 막는다. base·tower·processor revision이 없는 projector나 adapter도 막는다. rank별 decode skip이 sample order를 바꾸는데 lineage가 없거나, resume 뒤 mixture가 달라지거나, media counterfactual에 모델이 반응하지 않는데 grounding을 주장하는 경우도 막는다.

성능 평균이 좋아도 주요 안전 slice의 공격 성공률이 나빠지고 비용 행렬상 허용할 수 없으면 막는다. 반대로 모든 미검증 조합을 무조건 blocker로 만들지는 않는다. 지원 범위를 명시적으로 좁히고 런타임 validation으로 거부할 수 있다면 제한 출시가 가능하다.

다음 장에 넘길 조건 표현.

22장의 diffusion·flow 모델에서도 이미지·텍스트·audio 조건은 processor, encoder, connector를 거쳐 denoiser에 들어간다. 따라서 이 장은 `ConditionArtifact`의 원본 hash, encoder revision, shape·dtype, mask, dropout 여부, cache key를 넘긴다. 22장은 이를 어느 timestep의 어떤 prediction target과 결합했는지 추가한다.

이 인계가 있으면 생성 실패를 condition corruption과 trajectory 오류로 나눌 수 있다. 조건 tensor가 처음부터 다르면 21장의 경계를 보고, 조건은 같은데 첫 denoising prediction이 다르면 22장의 model·scheduler 경계를 본다. 두 장의 공통 ID가 최초 불일치 탐색을 끊김 없이 만든다.

메모리 장부를 텐서 수명으로 작성한다.

멀티모달 학습의 메모리는 파라미터 수에 activation을 대충 더해서 예측하기 어렵다. tower가 만든 patch·frame feature가 connector와 decoder backward까지 살아 있는지, gradient checkpointing으로 어느 구간을 재계산하는지, variable-length sample을 padding하는지 packing하는지에 따라 peak 위치가 달라진다. 메모리 장부에는 tensor 이름, shape, dtype, 생성 함수, 마지막 소비 함수, backward 보존 여부, shard·replication 상태를 적는다.

vision tower activation은 대략 layer 수와 patch 수, hidden size에 비례하고 attention score를 materialize하면 patch 수의 제곱 항이 생긴다. flash attention 계열 kernel은 전체 score 행렬을 HBM에 저장하지 않아 상수를 크게 줄이지만, patch 열 자체와 QKV·MLP activation은 남는다. “flash attention을 켰으니 고해상도가 안전하다”가 아니라 실제 구현의 saved tensor와 peak allocation을 확인한다.

audio와 video의 길이 tail은 평균보다 peak를 결정한다. allocator reserved memory와 실제 allocated memory를 구분하고, step별 최대 modality budget과 peak를 연결한다. OOM 직전 샘플을 잃지 않도록 asset ID가 아닌 비식별 hash와 shape·budget만 emergency buffer에 남긴다. 재현 fixture는 같은 shape의 합성 tensor로 만들 수 있다.

feature cache의 소유권과 gradient 경계를 구분한다.

frozen tower 출력은 미리 계산해 cache할 수 있다. 이때 cache key에는 원본 asset hash, decode backend와 설정, augmentation, processor·tower revision, dtype, layer 선택, patch merge가 포함돼야 한다. 하나라도 빠지면 오래된 feature를 정상 입력처럼 재사용한다. random crop이나 SpecAugment를 cache 앞에 두면 augmentation 다양성이 고정될 수 있다.

tower를 해제하는 순간 cached detached feature는 gradient 경로를 끊는다. stage 전이와 cache invalidation을 원자적으로 묶고, trainable tower인데 cache hit가 발생하면 실패시키는 assertion을 둔다. connector만 학습하는 stage에서는 cache가 정확한 최적화지만 full fine-tuning에서는 목적함수를 바꾸는 오류다.

cache 저장 dtype도 학습 입력의 일부다. fp16으로 저장한 feature를 bf16 학습에 쓰면 단순 cast로 원래 정보를 되찾지 못한다. cache 생성 dtype과 consumer dtype, compression을 manifest에 기록하고 non-cached reference와 오차 분포를 측정한다.

activation checkpoint 경계를 tower와 connector에 맞춘다.

checkpointing은 activation을 버리고 backward에서 forward를 재실행한다. stochastic augmentation이나 dropout이 재계산 구간 안에 있으면 RNG 보존이 필요하다. media decode처럼 비결정적이거나 비싼 CPU 작업을 checkpoint 함수 안에 넣어서는 안 된다. 재계산 가능한 순수 tensor 연산 경계를 tower block과 decoder block에 둔다.

connector가 작다고 checkpoint 경계를 무조건 tower 뒤에 두면 큰 tower 출력 전체를 보존해야 할 수 있다. 어떤 tensor가 저장되는지 profiler와 autograd saved-tensor hook으로 확인한다. 선택은 FLOPs와 HBM뿐 아니라 host decode 재실행 가능성, collective 위치에도 영향을 준다.

CUDA 실행을 modality pipeline과 연결한다.

CPU 전처리가 끝난 tensor는 pinned host memory에서 비동기 H2D copy를 거쳐야 overlap이 가능하다. 하지만 variable shape를 collate하면서 매번 작은 allocation과 copy를 만들면 copy engine과 launch overhead가 병목이 된다. modality별 contiguous layout, batch tensor 조립 위치, `non_blocking`의 실제 전제인 pinned memory 여부를 확인한다.

영상의 `[B,T,C,H,W]`와 vision tower가 기대하는 flatten 순서가 다르면 transpose 뒤 비연속 tensor가 생긴다. `.contiguous()`는 단순 문법이 아니라 전체 복사를 발생시킨다. profiler에서 transpose, contiguous copy, dtype cast가 tower 시작 전에 얼마나 차지하는지 보고 processor·collator 단계에서 원하는 layout을 직접 만들 수 있는지 검토한다.

stream overlap을 정확성 계약과 함께 본다.

별도 CUDA stream에서 media feature를 계산하고 language 준비와 겹칠 수 있지만 consumer stream이 event를 기다리지 않으면 race가 난다. 기본 stream의 암묵적 동기화에 기대면 코드 변경이나 CUDA graph에서 깨질 수 있다. producer event, consumer wait, tensor 수명을 명시하고 고정 입력의 반복 실행으로 비결정적 mismatch를 검사한다.

여러 image를 개별 kernel로 처리하면 launch가 많아지고, 하나로 합치면 padding과 최대 크기 비용이 늘어난다. 실제 patch bucket별 kernel duration과 occupancy를 측정해 batching 경계를 정한다. GPU utilization 하나는 copy stall, launch gap, memory-bound kernel을 구분하지 못한다.

dtype은 tower별 독립 선택이지만 경계 cast는 공유 비용이다.

vision tower가 fp16, language model이 bf16, connector weight가 fp32라면 forward와 backward의 cast 경로를 그린다. fp16은 범위, bf16은 정밀도, fp32 connector는 bandwidth 비용의 trade-off가 있다. autocast 영역이 함수 경계에서 중첩될 때 실제 output dtype을 test로 고정한다.

gradient scaler가 fp16 tower만 보호하고 bf16 decoder에는 필요하지 않을 수 있다. 하나의 global overflow가 모든 optimizer group step을 skip하는지, group별 처리가 가능한지 확인한다. tower에서만 overflow가 반복되면 batch의 특정 해상도·feature norm과 연동해 원인을 찾는다.

modality dropout과 missingness를 인과적으로 구분한다.

학습 중 media를 확률적으로 제거하는 modality dropout은 모델이 일부 입력이 없을 때 견디게 할 수 있다. 그러나 실제 데이터의 missing media와 의도적 dropout, decode 실패를 같은 special token으로 표현하면 모델은 원인을 구분할 수 없다. 각 상태를 manifest와 mask에 분리하고 loss 포함 정책을 명시한다.

dropout 확률 `p`는 조건 정보량과 gradient 경로를 바꾼다. media가 빠진 batch에서는 tower가 unused가 되고 text shortcut이 강화될 수 있다. 반대로 너무 낮으면 배포의 결측 입력에 취약하다. 정상 media, 의도적 dropout, 자연 결측의 평가 slice를 따로 만들고 calibration까지 비교한다.

missing-not-at-random을 데이터 품질로 본다.

음성이 손상된 샘플이 특정 언어·지역·장비에 몰리면 decode 성공 샘플만 남기는 순간 분포가 바뀐다. 이미지 OCR 실패도 저해상도·특정 문자체계에 편향될 수 있다. 실패율을 전체 하나로 보지 말고 가능한 metadata slice별로 보고, quarantine가 학습 모집단을 어떻게 바꿨는지 기록한다.

결측을 대체하는 zero tensor는 실제 검은 이미지나 무음과 겹칠 수 있다. 별도 validity mask와 missing reason embedding을 쓸지, 샘플을 제외할지 위협·품질 모델에 따라 결정한다. 어떤 선택이든 loss denominator와 sampler probability에 반영된 실제 효과를 측정한다.

counterfactual 평가의 최소 쌍을 만든다.

같은 질문에 올바른 media, 무관 media, 부분적으로 가린 media, media 없음의 네 조건을 만든다. 정답 가능성이 media에 의존하는 항목만 골라 log probability와 답변을 비교한다. 올바른 media와 무관 media 차이가 작으면 grounding이 약하고, media 없음에서만 급격히 거절하면 missing token을 과도하게 학습했을 수 있다.

영상에서는 시간 순서를 뒤집고, 음성에서는 구간 순서를 바꾸며, 이미지에서는 영역을 교환한다. 내용 집합은 비슷하지만 관계가 깨지는 변환이 모델이 구조를 사용하는지 보여 준다. 단순 noise 강건성과 관계 이해를 구분한다.

데이터 권리·개인정보와 학습 artifact를 잇는다.

멀티모달 원본은 텍스트보다 개인정보 밀도가 높을 수 있다. 얼굴, 음성 biometrics, 위치 metadata, 화면 속 계정 정보가 함께 들어온다. 수집 시점의 동의와 사용 범위, 파생 feature·caption·transcript의 보존 정책을 asset lineage에 연결한다. 원본을 삭제해도 feature cache와 checkpoint에서 영향이 남을 수 있다.

삭제 요청은 asset hash로 dataset snapshot, derived crop, audio segment, cached embedding, synthetic caption, 학습 run을 역추적해야 한다. checkpoint 자체에서 기여를 제거할 수 있는지는 23장의 unlearning 문제지만, 먼저 어떤 실행이 해당 asset을 소비했는지 알아야 한다. sample-level consumption log를 무기한 원문과 함께 저장하지 않고 privacy-preserving ID와 접근 통제를 설계한다.

얼굴·음성 redaction을 전처리 함수로 고정한다.

redaction 모델 revision, threshold, 검출 box나 time span, 실패 정책을 기록한다. blur나 beep 뒤에도 OCR·speaker 특징이 남을 수 있으므로 변환 성공을 시각 품질만으로 판단하지 않는다. 원본 접근 권한과 redacted derivative의 권한을 분리하고 cache key가 두 버전을 혼동하지 않게 한다.

redaction은 label 의미를 깨뜨릴 수 있다. 얼굴 표정 질문에서 얼굴을 가리거나 발화자 식별 과제에서 음성을 변조하면 정답이 성립하지 않는다. privacy 변환 뒤 task validity를 다시 판정하고 해당 샘플을 다른 objective로 보내거나 제외한다.

합성 캡션의 생성 계보(provenance) 역시 끝까지 보존해야 한다. 모델이 만들어 낸 캡션은 원본 매체를 직접 관측한 사실이 아니라 한 번 추론을 거친 라벨이다. 캡션을 만든 모델·프롬프트·샘플링 설정·후처리·검수 상태를 함께 저장한다. 특히 캡션을 합성해 준 상위 생성 모델과 똑같은 모델로 지식 전수를 받는 하위 모델을 채점하면, 두 모델이 저지르는 착각과 말버릇이 서로 닮아 있어 점수가 실제 실력보다 부풀어 오를 수 있다. 따라서 사람이 직접 쓴 캡션, 합성 캡션, OCR 전사문을 출처 유형별로 쪼개어 따로 평가한다.

caption hallucination은 media와 모순되는 강한 supervision이 된다. entailment filter 하나에 맡기지 말고 asset 교체 counterfactual, OCR 일치, object grounding 표본 검수를 결합한다. filter 자체의 언어·문화 편향도 추적한다.

모델이 media를 사용하는지 회로 수준에서 확인한다.

attention weight가 image token에 높다는 사실만으로 인과적 사용을 증명할 수 없다. attention output은 value와 이후 residual에 의해 달라지고, 여러 head가 보상할 수 있다. activation patching은 올바른 media 실행의 특정 layer·token activation을 잘못된 media 실행에 옮겨 정답 logit이 회복되는지 본다. 이는 어느 경계가 필요한 정보를 운반하는지 더 직접적으로 묻는다.

connector 출력 전체, 특정 patch, 특정 decoder layer의 residual을 차례로 patch해 최초로 행동이 회복되는 지점을 찾는다. 다만 patching 결과는 선택한 입력 쌍과 개입 방식에 의존한다. 여러 관계 유형과 negative control에서 반복하고, 인과적 충분성과 일반적 설명을 구분한다.

logit lens를 modality 조건 차이로 사용한다.

각 decoder layer residual을 vocabulary head에 투영해 정답 token logit이 언제 상승하는지 비교할 수 있다. 올바른 media와 shuffle media의 logit 차이를 layer별로 그리면 조건 정보가 언제 언어 결정으로 변환되는지 보인다. normalization과 tied embedding을 실제 모델과 동일하게 적용해야 한다.

이 분석은 학습 모니터링의 매 step 지표가 아니라 고정 probe의 진단 도구다. connector 변경 전후에 정보가 더 일찍 들어오는지, 특정 layer에 병목이 생기는지 확인한다. 높은 최종 점수가 같은 내부 경로를 뜻하지는 않는다.

gradient attribution의 단위를 보존한다.

정답 logit을 patch feature에 미분하면 sensitivity를 얻지만 feature scale과 saturation에 영향을 받는다. raw gradient, gradient×input, integrated gradients가 서로 다른 질문에 답한다. attribution map을 원본 pixel로 되돌릴 때 patch merge, crop, tile offset을 역변환해야 한다. 그렇지 않으면 예쁜 heatmap이 잘못된 영역을 가리킨다.

실전 설정 변경을 상태 변화로 번역한다.

`mm_projector_lr`을 올리면 connector update의 크기와 Adam moment 축적이 바뀐다. `vision_tower_lr`을 0에서 양수로 바꾸면 gradient graph, communication, optimizer state와 checkpoint 크기가 바뀐다. `image_aspect_ratio`, 최대 pixel, patch merge는 processor 출력 shape와 decoder token 예산을 바꾼다. `freeze_*`, `tune_mm_mlp_adapter`, LoRA target은 trainable parameter 집합을 바꾼다.

각 옵션 설명에는 기본값만 쓰지 않는다. 읽는 함수, 변경되는 객체, 텐서·파라미터·state, 성능·메모리·처리량 효과, 상호작용, 재시작 호환성, 확인 metric과 실패 증상을 쓴다. CLI flag가 config에 저장됐지만 실제 분기에서 읽히지 않는 dead option도 test로 잡는다.

멀티모달 processor parity를 개수와 가시성의 두 계약으로 닫는다.

멀티모달 입력의 parity를 최종 logits 하나로만 검사하면 서로 다른 두 오류가 상쇄될 수 있다. 첫째는 **무엇을 몇 칸 넣었는가**라는 cardinality 오류이고, 둘째는 **넣은 칸을 attention이 볼 수 있는가**라는 visibility 오류다. PaliGemma의 고정 Transformers revision `550d7b38…`은 이 둘을 서로 다른 함수와 테스트로 드러낸다.

Feature–placeholder 보존은 배치 합계까지 검사한다.

`PaliGemmaForConditionalGeneration.get_placeholder_mask`(`modeling_paligemma.py:151-173`)는 `input_ids`가 있으면 `image_token_id`의 위치를 찾고, embedding 직접 입력이면 image-token embedding과 원소별로 같은 행을 찾는다. 이어서 image-token 수에 hidden width를 곱한 값과 `image_features.numel()`을 비교한다. 이는 단순 shape 검사보다 강하다. `[B,N_v,D]`의 feature를 text embedding에 scatter하려면 batch 전체에서 placeholder scalar 수가 `B×N_v`와 같아야 하기 때문이다.

직접 oracle은 `test_mismatching_num_image_tokens`(`test_modeling_paligemma.py:203-233`)이다. 정상 forward를 먼저 통과시킨 뒤 image 하나를 제거하고 text placeholder는 남겨 명시적 `ValueError`를 기대한다. 이어 한 image/두 placeholder는 실패하고 두 image/두 placeholder는 통과하는 multi-image 대조를 만든다. 따라서 최소 fixture는 `(feature rows, placeholder rows)=(1,1),(1,2),(2,2)` 세 상태로 충분하다. 기대 결과는 각각 `pass, reject, pass`이며, 오류 문자열뿐 아니라 실제 token/feature count도 failure ledger에 남긴다.

그러나 이 검사는 **배치 전체 cardinality**를 닫을 뿐 sample별 bijection을 완전히 증명하지 않는다. 두 표본의 placeholder 수가 `[0,2]`, feature 수가 `[1,1]`인데 flatten 합계만 2라면 전체 수는 맞아도 owner가 틀릴 수 있다. 실무 fixture에는 `sample_id → media_index → placeholder ordinal → feature [start,end)`를 보존하고, 표본 경계에서 prefix sum이 일치하는지 추가한다. 이미지 순서를 바꾼 대조군에서 count는 같고 feature checksum–owner map만 달라져야 이 빈틈을 잡는다.

Padding key 차단은 token type과 독립이어야 한다.

같은 revision의 `test_attention_mask_with_token_types`(`test_modeling_paligemma.py:291-331`)는 eager attention을 token-type ID가 있는 경로와 없는 경로로 각각 실행한다. 그런 뒤 `attention_mask == 0`인 모든 key 위치에 대해 모든 batch·head·query의 attention weight가 정확히 0인지 검사한다. 핵심은 최종 문장 일치가 아니라 attention tensor의 축 계약이다. 검사식 `layer_attn[batch, :, :, pad_key] == 0`은 padding을 **query가 아니라 key 축에서** 차단했는지 고정한다.

golden batch는 길이 `[5,3]`인 두 표본, 오른쪽 padding 두 칸, token-type on/off 두 실행으로 만든다. 각 layer에서 `(B,H,Q,K)`를 기록하고 pad key 열의 최대 절댓값, 유효 key 열의 합, all-masked query의 finite 여부를 비교한다. token-type을 제거해도 pad key 최대값은 0이어야 하지만 유효 위치의 attention 전체가 동일할 필요는 없다. token type 자체가 의미 있는 visibility 규칙을 바꿀 수 있기 때문이다.

이 upstream test는 eager backend만 직접 닫는다. 같은 파일의 FlashAttention2·SDPA padding-free parity tests는 해당 architecture 준비 문제로 skip되어 있다. 그러므로 eager에서 통과했다는 이유로 FA2·SDPA, left padding, packed sequence, export runtime까지 승인하지 않는다. backend별 fixture는 같은 token–media atlas로 별도 실행하고, skip은 ‘성공’이 아니라 명시적인 미검증 상태로 release ledger에 남긴다.

두 폐루프를 합치면 디버깅 순서가 선명해진다. placeholder–feature count가 다르면 attention을 보기 전에 processor·collator·merge를 고친다. count와 owner map이 같고 pad key가 보이면 mask 조립과 backend를 본다. 둘 다 같고 logits만 다르면 tower/projector weight, dtype, position과 kernel 순서로 내려간다. 이렇게 최초 불일치의 층을 고정해야 processor parity가 ‘대충 같은 답을 냈다’는 인상비평을 벗어난다.

변경 전후 diff를 기계적으로 만든다.

실행 시작 시 resolved config, trainable parameter names와 수, optimizer group summary, processor output schema, sample batch shape를 출력한다. 두 run 비교 도구는 raw CLI가 아니라 이 resolved artifact를 diff한다. 환경변수, default 변경, auto-detection이 최종 값을 바꿀 수 있기 때문이다.

학습률 변경은 예상 update-to-weight ratio와 함께 본다. `||ΔW||/||W||`가 connector와 tower·decoder에서 어떻게 달라졌는지 probe step으로 확인한다. loss가 안정적이어도 특정 작은 module의 상대 update가 지나치게 클 수 있다.

옵션 조합의 불법 상태를 조기에 거부한다.

trainable tower와 stale feature cache, projector-only save와 full-model resume 기대, dynamic resolution과 고정 grid position, audio resample off와 고정 sample-rate feature extractor 같은 조합은 실행 전에 거부해야 한다. validation은 단일 옵션 범위보다 옵션 간 제약을 검사한다.

지원 matrix에는 model revision, processor revision, dtype, attention backend, modality 범위, distributed strategy를 행으로 둔다. 한 조합의 smoke test를 유사 조합 전체에 일반화하지 않는다.

독자가 직접 작성할 최소 참조 구현.

참조 구현은 거대한 모델을 학습하지 않는다. 작은 text embedding, 고정된 2×2 patch encoder, 선형 connector, 한 층 causal decoder를 만든다. 이미지 placeholder 하나를 네 feature로 전개하고 답변 두 token만 label로 둔다. forward에서 shape와 mask를 출력하고 한 step 뒤 connector gradient를 손계산의 outer-product 방향과 비교한다.

두 번째 버전은 이미지 두 장을 interleave하고 각 이미지에 고유 basis vector를 준다. 순서를 바꾸면 정답이 바뀌도록 데이터를 만든다. collator가 asset-feature 대응을 보존하는지, block mask가 다른 샘플을 차단하는지, packing 뒤 label이 맞는지 test한다.

세 번째 버전은 tower freeze/cache와 exact resume를 넣는다. cache key 하나를 의도적으로 빼 stale hit를 재현하고, stage 전이 후 cache 사용을 assertion으로 막는다. 한 step 저장·복원 결과를 연속 실행과 비교한다. 이 작은 코드는 대규모 모델의 성능을 흉내 내지 않지만 상태 소유권과 오류 양식을 선명하게 보여 준다.

참조 구현에서 반드시 실패시킬 테스트.

placeholder 수 불일치, feature 순서 교환, label 한 칸 이동, all-masked row, NaN connector 출력, frozen parameter의 optimizer 편입, partial checkpoint missing key, resume sampler cursor 차이를 각각 주입한다. 테스트가 실패를 검출하지 못하면 구현이 성공하는 예제보다 먼저 고친다.

negative test의 오류 메시지는 기대값과 실제값, sample ID, 함수 경계를 포함한다. “shape mismatch”보다 “sample A의 두 번째 image placeholder는 4 patch를 기대했으나 asset B의 6 patch offset을 받았다”가 복구 가능하다.

대규모 실행으로 넘어가는 조건.

작은 fixture에서 forward·loss·gradient·checkpoint·resume가 통과하고, 실제 processor의 소규모 frozen batch에서 두 번 같은 artifact를 만들며, world-size 변화에 따른 목적함수 차이를 설명할 수 있어야 한다. 메모리 장부와 rank workload 예측이 profiler의 작은 실행과 허용오차 안에서 맞아야 한다.

그 뒤에도 대규모 실행은 새로운 증거다. hardware decoder, filesystem tail latency, collective topology, rare long sample은 작은 실험에 없었다. 최초 몇 step에 상세 trace를 켜고 안정화 뒤 sampling rate를 낮춘다. 새로운 실패는 다시 작은 golden fixture로 축소해 회귀 테스트에 편입한다.

성능 측정 전에 닫을 tensor 계약.

멀티모달 모델을 잘 학습했다는 판정은 benchmark 평균 하나가 아니다. 원 신호에서 token·feature로 가는 측정 과정, 서로 다른 공간을 잇는 connector, 위치와 mask, loss의 조건과 분모, optimizer group, 분산 workload, checkpoint lineage, counterfactual grounding이 하나의 설명으로 연결돼야 한다.

구현을 읽을 때는 함수 이름보다 상태의 이동을 따라간다. processor가 만든 grid와 mask를 누가 소비하는가, placeholder가 어디서 확장되는가, 어느 label이 살아남는가, 어떤 loss가 어느 파라미터에 gradient를 보내는가, 어떤 state가 저장되고 resume에서 복원되는가를 묻는다. 각 답을 고정 revision의 함수와 test에 묶는다.

운영에서는 first divergence를 가장 앞 경계부터 찾는다. 원본, decode, transform, tower, connector, sequence, logit, loss, gradient, update, export 순서다. 이 순서를 지키면 “멀티모달이라 복잡하다”는 말이 디버깅을 포기하는 핑계가 되지 않는다.

이 장의 완료 조건은 독자가 처음 보는 모델에서도 동일한 감사를 수행할 수 있는가이다. 아키텍처 이름이 달라도 신호의 표본화, 표현 공간의 정렬, 조건부 확률, 분산 상태의 소유권은 남는다. 그 공통 축과 modality 고유의 차이를 동시에 보존할 때 설명은 실제 코드를 고치고 학습 실패를 복구하는 지식이 된다.

현장 리뷰를 한 시간 안에 시작하는 순서.

처음 10분에는 모델 카드보다 저장소 revision과 processor·model config를 고정한다. special token, image patch, audio feature, video sampling 관련 설정을 resolved form으로 뽑고 source registry의 commit과 일치하는지 확인한다. 이 단계에서 mutable branch나 원격 processor 코드를 섞으면 이후의 줄 좌표와 실행 의미가 모두 흔들린다.

다음 10분에는 training entry point에서 dataset, collator, model forward, loss 호출까지 call chain을 그린다. 함수마다 파일·symbol과 입력 key를 적고, `pixel_values`, `image_grid_thw`, `input_features`, `attention_mask`, `labels`가 생성되고 소비되는 지점을 표시한다. 사용되지 않는 config와 암묵적으로 생성되는 mask도 찾는다.

세 번째 10분에는 한 batch를 수치로 고정한다. 샘플별 원본 길이, patch·frame·text token 수, placeholder 수, 최종 sequence 길이, 유효 label 수를 손계산한다. 코드 로그와 하나라도 다르면 optimizer로 넘어가지 않는다. 평균 loss보다 이 정수들이 입력 계약을 더 직접적으로 증명한다.

네 번째 10분에는 trainable parameter와 optimizer state를 감사한다. tower·connector·decoder별 trainable count, group learning rate와 decay, LoRA target, dtype을 출력한다. 예상 parameter 하나를 골라 loss에서 gradient까지 autograd 경로가 있는지 확인하고, freeze한 parameter의 gradient와 state가 실제로 없는지 확인한다.

다섯 번째 10분에는 저장과 복원을 읽는다. full weight, adapter, projector-only 파일이 각각 무엇을 담고 무엇을 외부 base에 의존하는지 목록화한다. sampler cursor, processor hash, optimizer·scheduler·scaler가 누락되면 exact resume가 아니라 warm restart라고 명명한다. 이름을 정확히 붙이는 것이 과장된 재현성 주장을 막는다.

마지막 10분에는 실패 하나를 주입한다. placeholder 순서를 바꾸거나 processor revision을 바꾸어 어느 assertion과 metric이 먼저 반응하는지 본다. 아무 경보 없이 loss만 달라진다면 관측 경계가 부족하다. 발견한 최초 불일치를 regression fixture로 남기고 owner와 복구 절차를 붙인다.

리뷰 산출물을 코드 변경과 함께 유지한다.

호출 그래프와 텐서 장부를 별도 문서로만 두면 코드가 바뀔 때 낡는다. 핵심 불변식은 unit test와 schema validation으로 옮기고, source span은 commit마다 재검증한다. processor 출력 key나 symbol이 바뀌면 문서 좌표 검사도 실패해야 한다. 설명과 구현이 같은 변경에서 갱신되는 구조가 필요하다.

리뷰에서 확인하지 못한 학습 전용 경로는 추론 코드로 추정하지 않는다. 공개 저장소에 forward만 있고 data mixture나 loss reduction이 없다면 그 경계를 미검증으로 남긴다. 모델 카드의 서술, 논문의 식, 공개 코드에서 직접 확인한 동작을 서로 다른 근거 등급으로 표시한다.

좋은 질문은 숫자와 owner를 요구한다.

“이미지 token은 많습니까?” 대신 “이 batch의 merge 뒤 patch 수 합과 rank별 최댓값은 얼마이며 어느 함수가 계산합니까?”라고 묻는다. “audio padding은 처리합니까?” 대신 “유효 frame mask가 어디서 만들어져 어느 attention과 loss 분모에 들어갑니까?”라고 묻는다. “resume가 됩니까?” 대신 “다음 global sample ID와 augmentation seed, optimizer moment가 연속 실행과 같습니까?”라고 묻는다.

이런 질문은 설명을 어렵게 만드는 것이 아니라 모호함을 제거한다. 답을 찾는 과정에서 데이터, 모델, 분산, 평가 팀의 책임 경계가 드러난다. 답이 없는 항목은 새로운 실험이나 source audit의 작업 목록이 된다.

종합 독해 실습: 한 오류를 세 관점에서 설명한다.

동영상 질문 정확도가 내려갔고 GPU utilization도 낮아졌다고 가정하자. 데이터 관점에서는 새 decoder가 variable-frame-rate timestamp를 다르게 해석해 중요한 짧은 사건을 빼고 긴 clip을 더 많이 decode했을 수 있다. 모델 관점에서는 frame 수 증가가 position scale 범위를 벗어나고 attention이 희석됐을 수 있다. 시스템 관점에서는 rank별 frame budget tail이 collective wait를 늘렸을 수 있다.

세 설명은 경쟁하는 추측이 아니라 같은 사건의 연결된 가설이다. 이전·현재 실행에서 asset hash와 선택 timestamp를 비교하고, 같은 frame tensor를 강제로 넣어 model output을 비교하며, 같은 budget을 rank에 배치해 step timeline을 비교한다. 최초 불일치가 timestamp라면 뒤의 model·system 변화가 모두 설명된다. timestamp는 같지만 output이 다르면 model revision과 position 경계를 본다.

복구는 decoder를 되돌리는 데서 끝나지 않는다. 변환 revision이 cache key에 포함됐는지, 영향받은 feature cache를 격리했는지, 해당 run과 checkpoint lineage를 표시했는지, benchmark와 red-team 영상 slice를 재평가했는지 확인한다. negative fixture에 variable-frame-rate clip을 추가해 같은 회귀를 막는다.

이 실습의 핵심은 원인을 한 층에 가두지 않는 것이다. 입력의 작은 상태 변화가 표현, scheduler workload, 통신 wait, 최종 품질로 전파된다. 반대로 최종 증상에서 각 경계를 역추적하면 거대한 멀티모달 학습도 유한한 계약들의 연쇄로 축소된다. 그것이 이 장 전체에서 사용한 디깅 방법이며 다음 장의 diffusion trajectory에도 그대로 이어진다.

검토자는 마지막으로 세 종류의 동일성을 구분한다. byte 동일성은 원본·token·checkpoint처럼 정확히 같아야 하는 artifact에 쓴다. 수치 동일성은 dtype과 병렬 reduction 때문에 허용오차가 필요한 feature·logit에 쓴다. 의미 동일성은 서로 다른 decode나 kernel이 허용되지만 task 결과와 안전 성질이 유지돼야 할 때 쓴다. 의미 동일성으로 byte 차이를 얼버무리거나, byte 동일성을 보지 못한 채 재현을 주장하지 않는다.

최종 인수 기록에는 각 경계가 어느 동일성 수준을 요구하는지 적는다. 같은 asset에서 processor token이 달라졌다면 의미 점수가 비슷해도 새 lineage다. 동일 token에서 bf16 logit이 작은 허용오차 안에 있고 판정과 calibration이 유지되면 지원 범위 안의 수치 등가일 수 있다. 이 구분이 있어야 최적화와 회귀, 호환 변경과 목적함수 변경을 정직하게 가른다.

독자가 남겨야 할 마지막 한 줄은 모델의 홍보 문구가 아니다. “이 revision에서 이 processor와 이 입력 범위, 이 mask·loss·optimizer·checkpoint 계약을 검증했고, 다음 경계는 아직 검증하지 않았다”라는 문장이다. 그 문장은 짧지만 코드 좌표, fixture, metric, 실패 주입, 담당 owner가 뒤에서 지탱한다. 이 정도의 근거가 마련됐을 때 비로소 멀티모달 학습을 이해했다고 말할 수 있다.

## 21.12 contrastive geometry·resampler·position을 직관으로 연결한다

이미지 임베딩 `v_i`와 텍스트 임베딩 `t_i`의 길이를 1로 정규화하면 코사인 유사도는 지구본 같은 단위구면 위에서 두 화살표가 이루는 각도의 코사인 값이 된다. InfoNCE 계열 대조 손실은 짝이 맞는 두 화살표 사이의 각도는 좁히고, 같은 배치 안의 짝이 아닌 화살표들과는 서로 밀어내 각도를 벌린다. 여기서 온도 계수 `τ`는 단순한 보정 상수가 아니라 각도 차이를 로짓 차이로 확대해 보는 ‘돋보기 배율’이다. `τ`를 작게 줄일수록 아슬아슬하게 헷갈리는 오답(hard negative)이 기울기를 강하게 지배하지만, 반대로 라벨이 잘못 붙은 캡션 하나가 주는 타격도 함께 커진다.

이미지에서 텍스트를 찾는 한 방향 손실 `L_i=-log exp(v_i·t_i/τ)/Σ_j exp(v_i·t_j/τ)`와 텍스트에서 이미지를 찾는 반대 방향 손실도 구분한다. 양방향 대칭 손실은 두 검색 방향을 동시에 학습하지만 표본 가중치와 분산 수집 규칙이 양쪽에서 똑같이 맞물려야 한다. 배치 안에 같은 사진의 올바른 캡션이 여러 개 섞여 들어오면 진짜 정답을 오답(false negative)으로 억지로 밀어낼 수 있으므로 원본 자산 계열과 의미 동치 ID를 전역 오답 마스크에 반영할지 결정한다.

전역 배치 크기는 곧 대조학습의 목적함수를 바꾸는 지점이다. 분산 프로세스별 특징을 `all-gather`로 모두 모으면 비교할 오답 풀이 GPU 대수(world size)배만큼 넓어진다. 이때 모아 온 원격 특징에 역전파 그래프를 살려 두는지, 아니면 끊어 놓는지(`detach`)에 따라 기울기 식이 달라진다. 프로세스별 국소 손실을 평균 낼 때 정답 대각선 인덱스의 오프셋과 마지막 자투리 배치 크기를 검산하고, 15장의 집합 통신·기울기 소유권 규율과 연결해 GPU 대수 변경을 단순한 처리량 변화로 가볍게 적지 않는다.

구면 위 모든 화살표가 한쪽 구석으로 몰려 버리는 구면 붕괴(collapse)도 경계해야 한다. 모든 임베딩이 비슷한 방향을 가리키면 정답 짝끼리의 유사도 숫자 자체는 아주 높게 찍히는 착시가 생긴다. 따라서 구면 위 고른 퍼짐 정도(uniformity), 공분산 유효 계수(effective rank), 쌍별 코사인 히스토그램과 실제 검색 재현율(recall)을 나란히 봐야 하며, 정규화가 크기 붕괴를 가리지 않도록 정규화 직전의 매체별 벡터 크기도 함께 기록한다.

### 21.12.1 resampler query를 정보 병목으로 본다

Q-Former나 학습형 리샘플러(resampler)는 수백·수천 개의 매체 특징을 읽어들여 고정된 `M`개의 질의(query) 출력으로 추려 낸다. 비유하자면 현장 사진 타일 `N`장을 모두 회의실로 들여보내는 대신, `M`명의 요약 위원이 각자 현장 타일들을 둘러보고 핵심 메모 한 장씩만 작성해 디코더에 건네는 구조다. 위원 수 `M`은 곧 디코더가 건네받을 수 있는 독립 관측 슬롯의 상한선이 되며, `M`을 너무 줄이면 디코더 토큰 비용은 가벼워지지만 작은 글씨나 짧은 효과음이 한 슬롯에 겹쳐 뭉개질 가능성이 커진다.

이때 어텐션 지도를 예쁘게 그려 보는 데서 멈추지 말고 질의별 엔트로피, 서로 다른 질의들이 똑같은 곳만 쳐다보는 중첩도(overlap), 출력 공분산 계수, 특정 영역을 지웠을 때 답이 바뀌는 반사실 효과를 함께 확인한다. 여러 위원이 똑같은 배경 특징만 중복해서 적어 온다면 명목상 슬롯 수 `M`보다 실제 전달되는 정보량은 훨씬 적다.

고정 개수 질의 방식과 동적 토큰 병합(dynamic token merge) 방식의 장단점도 분명히 갈린다. 고정 질의는 입력 해상도와 무관하게 출력 길이를 일정하게 맞춰 주어 배치 구성과 디코더 예산 예측이 손쉽지만, 아무리 정밀한 고해상도 이미지도 똑같은 `M`칸짜리 병목을 통과해야 한다. 반대로 동적 병합은 이미지 복잡도에 맞춰 토큰 수를 유연하게 조절하지만 프로세스별 시퀀스 길이와 커널 형상이 매번 요동치므로 16장의 스케줄러가 표본 개수가 아니라 최종 매체 토큰 예산을 기준으로 일감을 배분해야 한다. 또한 캡션 생성 손실 하나만으로 리샘플러를 사전학습하면 질문과 당장 무관한 세부 시각 단서가 증발할 수 있으므로 대조·매칭·복원·지시 따르기 손실이 보내는 기울기 코사인과 유효 계수를 7장과 20장의 관점으로 함께 살핀다.

### 21.12.2 modality position을 공통 attention에 접속한다

텍스트에는 1차원 순서가, 이미지에는 2차원 격자가, 영상에는 시간을 더한 3차원 좌표가, 음성에는 시간과 주파수 축이 있다. 이들을 하나의 decoder sequence에 넣으면 내부 좌표와 interleave 순서라는 두 position이 생긴다. position ID 하나로 둘을 모두 표현하려는 구현은 어느 관계를 보존하고 어느 관계를 잃는지 밝혀야 한다.

Qwen2-VL의 `modeling_qwen2_vl.py`에서 `grid_thw`와 rotary position 계산 경로를 따라가면 processor가 만든 시간·높이·너비 격자가 model attention phase로 변환되는 지점을 찾을 수 있다. 호출자는 placeholder expansion 뒤 text position과 vision grid를 결합한다. `grid_thw`의 원소 곱과 실제 vision token 수, merge factor 뒤 열 길이를 assertion한다.

M-RoPE의 손계산 fixture.

작은 1×2×2 grid에 시간·높이·너비 좌표를 붙이고 각 축에 배정된 rotary dimension을 표시한다. 동일 patch를 tile 순서만 바꾼 입력과 좌표까지 바꾼 입력을 비교한다. token order와 geometric coordinate 중 하나만 바뀌었을 때 attention phase가 예상대로 움직이는지 확인한다.

위치 extrapolation의 범위.

더 긴 video나 더 큰 grid가 실행된다는 사실은 학습 범위 밖 좌표가 의미 있게 일반화한다는 증거가 아니다. phase wrap, scaling과 interpolation을 config에서 확인하고 length·resolution bucket별 성능과 attention entropy를 본다. 10장의 실제 모델 해부에서 position config와 processor limit를 같은 표로 읽는다.

### 21.12.3 tokenizer·chat template가 modality loss를 바꾼다

5장에서 배운 tokenizer·template 계약은 멀티모달에서 placeholder cardinality와 label 위치까지 지배한다. `<image>` 문자열이 단일 special token인지 일반 subtoken 여러 개인지, processor가 어느 단계에서 확장하는지 확인한다. template가 system·user·assistant delimiter를 추가하면 이미지 앞뒤 position과 answer mask가 달라진다.

한 conversation 안에 여러 media가 있으면 메시지 content list의 순서와 rendered placeholder 순서, asset array 순서가 bijection이어야 한다. placeholder 수만 같아도 순서가 바뀔 수 있다. 각 asset에 test feature ID를 넣어 model input embedding에서 round-trip한다.

assistant-only loss의 경계.

template가 generation marker를 잘못 인식하면 user의 위험·정답 text를 label로 학습하거나 assistant answer를 ignore할 수 있다. raw message span에서 rendered character span, token span, feature expansion 뒤 final label span으로 이어지는 mapping을 fixture에 저장한다. 18장의 SFT loss mask 검사와 동일한 형식을 쓴다.

special token resize와 checkpoint.

새 modality token을 추가하면 embedding·LM head resize와 initialization, tied weight가 바뀐다. adapter-only checkpoint가 새 row를 담는지, base tokenizer와 조립할 때 ID가 같은지 확인한다. token ID mismatch는 shape가 맞아도 다른 의미를 주입한다.

멀티모달 mixture를 최적화 변수로 다룬다.

6장의 mixture 설계를 확장해 dataset 선택 확률, modality token 비용, task loss와 data quality를 함께 본다. 이미지 caption 1개와 30초 audio instruction 1개는 sample 하나라는 점만 같고 compute·gradient 정보량은 다르다. optimizer step당 consumed text tokens, patches, audio seconds와 video frames를 상태로 기록한다.

mixture weight를 바꾸면 tower별 gradient 빈도와 optimizer moment가 바뀐다. 드문 audio batch가 긴 간격으로 들어오면 audio connector moment가 오래된 상태에서 큰 update를 받을 수 있다. modality-interleaved microbatch와 modality-homogeneous step을 비교하고 gradient norm·collective idle을 본다.

quality-aware sampling의 편향.

caption-model score나 audio clarity로 high-quality data를 더 뽑으면 쉬운·주류 언어가 과대표집될 수 있다. quality score의 출발 모델과 언어·domain별 calibration을 감사한다. tail coverage와 human-audited random baseline을 유지한다.

curriculum transition의 반증.

connector warm-up 뒤 tower를 해제했을 때 성능 향상이 데이터 stage 변화 때문인지 trainable parameter 변화 때문인지 2×2 ablation을 한다. transition 직전·직후 같은 golden batch의 loss component, gradient와 update를 비교한다. 17장의 exact resume state에 stage event를 포함한다.

tensor parallel과 sequence parallel에서 media token을 나눈다.

language decoder tensor parallel은 projection weight와 activation을 hidden·head 축으로 나눌 수 있다. media token 길이가 커지면 sequence/context parallel도 필요할 수 있다. 이때 image grid와 sample 경계가 rank 사이에 잘려도 attention·position과 gradient가 원래 연산과 같아야 한다.

variable media length에서 rank별 sequence shard가 uneven할 수 있다. padding으로 맞추는지 all-to-all metadata를 쓰는지, position IDs와 attention mask가 어떻게 shard되는지 본다. collective count mismatch는 hang으로 나타나고, 잘못된 offset은 silent quality 오류가 된다.

connector의 parallel ownership.

작은 connector를 replicate하고 output sequence를 shard할지, connector weight도 shard할지 선택한다. replicated connector gradient all-reduce와 decoder sharding 경계를 trace한다. FSDP flat parameter에 tower·connector가 함께 묶이면 별도 learning rate·저장이 깨지지 않는지 15장의 parameter ownership 검사로 확인한다.

rank workload의 예측식.

rank `r`의 비용을 text token, vision patch, audio frame, video frame의 가중합으로 근사하고 profiler로 coefficient를 fit한다. 평균 오차와 tail sample을 본다. scheduler가 이 예측으로 bucket을 만들었을 때 step tail과 padding 비용이 실제로 줄었는지 측정한다.

failure injection을 데이터·수치·분산 세 층으로 확장한다.

데이터 층에서는 corrupt JPEG, 잘못된 sample rate, variable-frame timestamp 역전, placeholder-asset 순서 교환을 넣는다. 수치 층에서는 connector NaN, extreme feature norm, fp16 overflow와 all-masked attention row를 넣는다. 분산 층에서는 rank 한 곳의 decode 지연, 조건부 unused tower, checkpoint shard 누락을 넣는다.

각 실패에는 예상 최초 gate가 있다. corrupt asset은 decode checksum, 순서 교환은 bijection, norm 폭증은 connector finite·norm, unused path는 DDP participation, shard 누락은 commit manifest에서 잡혀야 한다. 최종 benchmark 하락까지 기다리는 test는 너무 늦다.

28·29장 실습과 연결한다.

28장의 single-GPU golden run에는 한 modality씩과 혼합 batch의 exact artifact를 넣는다. 29장의 multi-node injection에서는 동일 manifest의 rank 배분, straggler와 collective 참여를 검증한다. 작은 fixture에서 발견한 failure signature를 cluster runbook의 alert와 owner에 연결한다.

26장 관측성 인계.

metric은 modality budget, decode failure, feature·gradient norm, placeholder mismatch, cache hit·invalid, rank stage time과 checkpoint state를 포함한다. trace exemplar에는 원문 대신 asset ID와 shape·hash를 기록한다. cardinality가 큰 label을 Prometheus metric에 직접 넣지 않는다.

모델 카드의 멀티모달 주장을 실험 계약으로 바꾼다.

“native dynamic resolution”, “audio understanding”, “long video” 같은 문장은 processor limit, 학습 mixture, position range, connector·tower와 평가 protocol로 분해한다. 공개 Transformers implementation의 config·processor·model forward와 model card example을 같은 revision에서 대조한다. example 실행이 training behavior를 증명하지 않는 경계도 명시한다.

Qwen2-Audio의 `modeling_qwen2_audio.py:414-429`의 projector 구성과 `:648-714`의 audio feature 선택·투영 경로, Whisper `modeling_whisper.py:540-648` encoder, LLaVA `llava_trainer.py:165-192` optimizer groups를 독자용 source 좌표로 둔다. 서로 다른 projector가 같은 역할이라고 뭉개지 않는다.

독자의 비교표.

행은 input unit, processor output, tower, merge·resampler, position, decoder conditioning, objective, trainable stages, checkpoint와 verified limits다. 열은 모델 family다. 셀에는 이름보다 tensor·state와 소스 심볼을 쓴다. 새 model이 나와도 같은 질문으로 빈칸을 채울 수 있다.

심화 구현의 검증 기준.

추가된 설명은 기존 개념을 반복하지 않고 대조학습 기하, resampler 병목, multi-axis position, mixture·parallel state와 failure injection을 실제 함수 경계에 연결한다. 각 주제는 독자가 손계산하거나 작은 fixture로 반증할 수 있어야 한다. 설명이 model card의 홍보 문장을 그대로 옮기는 데 머물지 않는다.

이 장을 다시 읽은 독자는 매체 신호가 토큰이 되는 전처리, 표현 공간을 잇는 커넥터, 위치와 어텐션, 손실과 옵티마이저, 분산 소유권과 운영 추적표를 하나의 끊김 없는 경로로 그릴 수 있어야 한다. 나아가 5·6·7·15–18·26·28–30장의 계약을 교차해 어느 층의 작은 변경이 멀티모달 행동을 바꾸는지 명확히 설명할 수 있어야 한다.

음성과 영상 tokenizer의 rate-distortion을 비교한다.

codec tokenizer는 연속 신호를 bitrate가 제한된 이산 index로 바꾼다. 초당 frame 수 `f`, codebook 수 `K`, codebook vocabulary `V_k`라면 이상적 bitrate는 대략 `fΣ_k log2 V_k`다. bitrate를 낮추면 sequence는 짧아지지만 reconstruction distortion과 semantic loss가 커진다. waveform MSE, perceptual audio quality, phoneme intelligibility와 speaker identity가 같은 방향으로 움직인다고 가정하지 않는다.

영상 tokenizer도 spatial·temporal downsampling과 codebook을 통해 bitrate를 정한다. 동일 token/s라도 짧은 motion과 작은 text를 보존하는 정도가 다르다. reconstruction metric과 downstream question answering, generation consistency를 함께 본다. tokenizer 자체의 distortion floor를 backbone 학습 실패로 오인하지 않는다.

codebook utilization의 기하.

embedding table의 사용 확률 entropy와 pairwise distance, residual stage별 explained energy를 본다. dead code가 많으면 nominal vocabulary보다 유효 capacity가 작다. 반대로 모든 code를 균등하게 쓰도록 강제하면 의미 없는 noise까지 분산할 수 있다. rate, distortion과 downstream utility의 Pareto curve를 그린다.

tokenizer revision의 공급망.

codec weight·sample rate·normalization·chunk overlap과 codebook ordering을 checkpoint에 묶는다. tokenizer가 달라지면 동일 ID가 다른 음향·영상 prototype을 뜻한다. text tokenizer보다 더 큰 binary artifact와 decoder가 필요하므로 source·hash와 license를 함께 고정한다.

cross-attention과 early fusion의 gradient 경로.

early fusion은 projected media token을 text sequence에 넣어 self-attention을 공유한다. cross-attention은 language hidden이 별도 media key/value를 읽는다. early fusion은 media-media·text-media interaction이 깊게 섞이지만 sequence 비용과 mask 복잡도가 크다. cross-attention은 조건 경계와 cache가 명시적이지만 어느 layer에 삽입하느냐가 정보 흐름을 제한한다.

gradient 관점에서 early fusion의 media token은 모든 후속 self-attention과 residual을 지나고, cross-attention은 삽입된 block의 query와 media projection을 통해 흐른다. frozen tower·connector·cross-attention adapter 조합별 trainable path를 autograd graph에서 확인한다. 출력 loss가 tower parameter까지 실제로 도달하는지 zero가 아닌 gradient만 보지 않고 norm과 finite difference를 본다.

KV cache와 media condition.

inference에서 media key/value를 한 번 계산해 cache할 수 있지만 training에서는 dropout과 trainable projection 때문에 stale cache가 objective를 바꾼다. cache key와 trainability gate를 17장의 checkpoint·resume 규율에 연결한다. multi-turn 대화에서 새 image가 추가될 때 이전 cache를 부분 재사용하는 규칙도 명시한다.

attention attribution의 반례.

media attention weight가 높아도 value가 거의 상수거나 output projection이 지우면 영향이 작다. media value를 patch하거나 제거한 causal effect와 attention map을 비교한다. head별 결과를 평균 heatmap으로만 보여 주지 않는다.

멀티모달 데이터의 정답 가능성을 검증한다.

질문과 답이 media에서 실제로 도출되는지 검사한다. caption leakage로 text에 답이 그대로 있거나, image가 없어도 상식만으로 답하면 grounding 학습 신호가 약하다. 반대로 crop·audio cut·frame sampling이 evidence를 제거하면 불가능한 label이 된다.

원 media, text-only, shuffled media, evidence-masked media 조건에서 answer probability를 비교한다. human annotator도 media만으로 답할 수 있는지와 ambiguity를 판정한다. data curation score가 model shortcut에 과적합하지 않도록 여러 baseline과 사람 표본을 쓴다.

hard negative 생성.

같은 객체지만 attribute가 다른 image, 같은 화자지만 다른 발화, 같은 장면에서 사건 순서만 다른 video를 고른다. 너무 쉬운 random negative는 connector가 global domain만 구분해도 성공한다. negative generator revision과 false-negative review를 lineage에 둔다.

synthetic instruction의 오류 전파.

caption·QA generator가 hallucination하면 강한 false supervision이 된다. 출발 모델과 prompt, confidence·filter와 human review를 기록한다. 생성 답을 다시 같은 family judge로 검증하면 공유 오류가 남을 수 있다. 24장의 judge calibration과 contamination 규율을 적용한다.

학습 중 modality collapse를 조기에 찾는다.

모델이 media를 무시하고 language prior만 쓰는 collapse는 전체 loss가 감소하는 동안 생길 수 있다. fixed probe에서 correct·shuffled·zero media의 answer log probability gap을 시계열로 본다. gap이 0에 가까워지면 connector gradient, data shortcut과 modality dropout을 조사한다.

tower 출력은 다양하지만 connector 뒤 effective rank가 줄 수 있고, connector는 정상이지만 decoder attention gate가 닫힐 수 있다. tower, connector, 첫 fusion layer, 마지막 residual에서 counterfactual activation distance를 본다. 최초로 차이가 사라지는 경계가 owner다.

modality dominance.

반대로 media가 text instruction을 압도하면 image 안의 우연한 글자나 audio background가 답을 지배한다. text instruction을 바꾼 counterfactual과 media를 유지해 conditional sensitivity를 측정한다. cross-modal conflict set에서 precedence가 policy와 맞는지 본다.

gradient starvation.

loss scale과 data frequency 때문에 작은 modality의 gradient가 optimizer noise 아래 묻힐 수 있다. modality별 isolated gradient와 combined update의 cosine·norm, optimizer moment를 측정한다. 단순 loss weight 증가가 다른 objective를 훼손하지 않는지 13장의 scheduler·optimizer 관점으로 본다.

export에서 processor와 model을 하나의 bundle로 검증한다.

multimodal export는 weight 파일만 옮기는 작업이 아니다. tokenizer·chat template, image processor, audio feature extractor, video sampler, special token과 model config가 같은 bundle이어야 한다. processor가 remote code에 의존하면 revision과 허용 정책을 manifest에 둔다.

export 전후 golden assets에서 decode tensor, feature shape, placeholder expansion, logits와 generation을 단계별 비교한다. backend가 tower를 별도 graph로 compile하거나 projector를 fuse해도 first divergence를 찾을 중간 probe를 남긴다. 최종 text 일치만으로 media path를 검증하지 않는다.

양자화 경계.

language decoder만 4-bit, tower·connector는 bf16일 수 있고 전부 다른 scale을 쓸 수 있다. 어떤 module이 양자화 대상에서 제외됐는지 resolved module list를 저장한다. connector 작은 weight의 양자화 오차가 representation basis를 크게 바꿀 수 있어 modality slice로 평가한다.

runtime의 dynamic shape.

지원 해상도·frame·audio length의 최소·최대와 bucket을 test한다. compile fallback, padding과 OOM을 monitoring에 연결한다. 실행 성공 범위와 품질 검증 범위를 따로 문서화한다.

관측 패널에서 원인과 결과를 분리한다.

입력 패널에는 modality counts·length·decode·cache, 표현 패널에는 norm·rank·counterfactual gap, 학습 패널에는 loss numerator·denominator와 gradient, 시스템 패널에는 rank stage time·memory·collective, 결과 패널에는 grounding·utility·safety를 표시한다. 한 패널의 변화가 다음 패널로 어떻게 전파됐는지 trace ID로 잇는다.

alarm은 원인에 가까운 input schema·placeholder mismatch와 stale cache를 먼저 울리고 benchmark regression은 뒤 확인으로 쓴다. 평균이 안정돼도 tail resolution·codec·language bucket을 본다. 26장의 Prometheus metric에는 bounded labels만 두고 exemplar trace로 sample 세부를 연결한다.

운영 drift의 기준선.

processor·decoder library와 data source가 바뀌면 input distribution 기준선을 새 lineage로 만든다. 기존 threshold를 그대로 적용하기 전에 expected change와 canary를 본다. drift를 model adaptation의 학습 data로 되돌릴 때 production privacy와 test firewall을 지킨다.

종합 실험 설계: 한 모델을 네 축으로 분해한다.

독자는 같은 base에서 connector type, tower freeze, token budget, data mixture를 각각 두 수준으로 둔 fractional factorial 실험을 설계한다. 모든 조합을 대규모 학습하지 않고 작은 golden run과 선택 조합으로 main effect와 큰 interaction을 찾는다. seed와 compute budget, checkpoint selection을 고정한다.

결과는 전체 score 하나가 아니라 grounding counterfactual, modality별 quality, language utility, gradient·rank와 throughput·memory를 함께 본다. connector 변경이 quality를 높였지만 token budget도 늘었다면 compute-matched 비교를 추가한다. tower 해제 효과가 특정 data mixture에서만 나타나면 interaction으로 보고한다.

실험 종료 뒤 인계.

winning config만 남기지 않고 failed combinations의 first divergence와 unsupported range를 보존한다. 28장의 single-GPU exact run, 29장의 multi-node failure injection, 30장의 end-to-end recipe에 같은 config·artifact ID를 넘긴다. 독자는 recipe 숫자를 복사하기 전에 자신의 model·processor 계약과 비교한다.

이 심화 wave가 더한 핵심은 multimodal을 단일 architecture category가 아니라 측정·압축·정렬·조건화·분산의 결합으로 읽는 법이다. 이미지·음성·영상의 고유 구조를 보존하면서도 tokenizer, optimizer, checkpoint와 evaluation의 공통 질문을 적용한다. 어느 페이지에서 시작해도 함수와 tensor, 수학과 운영 증거로 다음 디깅 지점을 찾을 수 있어야 한다.

수학적 직관을 디버깅 질문으로 바꾼다.

구면 위 대조학습에서는 positive angle과 negative density가 핵심이므로 retrieval 실패에서 temperature, false negative와 embedding collapse를 본다. 선형 connector에서는 `ΔW h`가 실제 activation distribution에서 얼마나 큰지 보므로 weight norm보다 output subspace를 본다. resampler에서는 query 수와 attention overlap이 병목이므로 token 절감률만 보지 않는다.

position phase에서는 좌표의 단위와 axis assignment를 보며, codec에서는 bitrate·distortion·downstream utility를 함께 본다. gradient conflict에서는 loss 값보다 공유 parameter의 방향을 본다. 각각의 수학은 장식이 아니라 어느 metric과 반증 실험을 먼저 선택할지 알려 준다.

손계산의 최소 단위.

2×2 image grid의 rotary 좌표, 두 positive pair의 InfoNCE, 한 linear connector outer-product gradient, 두 codebook loss denominator를 종이에 계산한다. 이 작은 계산이 production tensor와 일치하면 복잡한 architecture도 같은 불변식으로 읽을 수 있다.

실무자가 남기는 모델 해부 노트.

첫 페이지에는 소스 리비전과 processor-to-loss call graph를 둔다. 둘째에는 modality별 tensor shape·dtype·mask와 위치를 둔다. 셋째에는 trainable parameter group, cache·checkpoint state를 둔다. 넷째에는 golden assets와 counterfactual·failure injection 결과를 둔다. 다섯째에는 지원 matrix와 미검증 범위를 둔다.

노트의 모든 주장은 함수 또는 config 좌표와 test·fixture를 참조한다. line number만 남기지 않고 symbol과 content hash를 쓴다. 논문 설명과 공개 inference code, 실제 training path에서 직접 확인한 사실을 구분한다.

다른 장으로 이어지는 독해 경로도 명확하다. 토크나이저·템플릿 오류는 5장, 데이터 혼합·패킹은 6장, 임베딩 기하는 7장, 어텐션·MoE는 8·9장, 실제 모델 설정 해부는 10장으로 거슬러 올라간다. 옵티마이저·정밀도·병렬화·클러스터·체크포인트는 11–17장, SFT·선호도·강화학습은 18–20장으로 연결되며, 평가·안전·모니터링과 재현 실행은 24–30장으로 이어진다.

심화 실험의 승인 조건.

18,000단어라는 숫자는 내용의 증거가 아니다. 이 장의 인수는 독자가 임의의 multimodal model에서 media의 물리 단위가 processor tensor와 token으로 바뀌는 경로, tower·connector의 표현 기하, position·mask, loss와 gradient, distributed ownership과 export를 함수 단위로 추적할 수 있는지로 판단한다.

또한 성능 변화에서 첫 원인을 찾을 수 있어야 한다. asset·decode, feature, connector, embedding sequence, logits, loss, update, serving bundle을 순서대로 비교한다. counterfactual로 model이 media를 실제 사용하는지 반증하고, workload와 collective wait를 구분하며, resume와 cache의 state를 검산한다.

마지막 결과는 architecture 이름을 외운 목록이 아니다. 새 model card의 주장을 tensor 계약과 실험으로 번역하고, 확인하지 못한 training·hardware·modality 범위를 정직하게 남기는 능력이다. 이 능력이 갖춰졌을 때 멀티모달 학습은 신비한 결합이 아니라 수정하고 검증할 수 있는 시스템이 된다.

독립 검토자의 cold replay.

인수자는 저장된 image·audio·video fixture 가운데 하나를 임의로 골라 raw asset hash에서 processor output, tower·connector feature, final embedding과 label mask까지 재생한다. 다른 구현 helper를 재사용하지 않고 token·patch·frame 수와 loss denominator를 다시 센다. 이어 media shuffle과 padding-only 변형이 예상 gate에서 실패하는지 확인한다.

두 번째 검산은 optimizer다. projector, tower와 decoder parameter group에서 이름 하나씩을 골라 learning rate·decay·trainable state, gradient와 update-to-weight ratio를 확인한다. checkpoint를 저장·복원한 다음 같은 global sample과 augmentation seed에서 다음 update가 허용오차 안에 있는지 본다.

세 번째 검산은 분산·운영이다. rank별 modality budget과 stage time으로 collective wait의 원인을 설명하고, export bundle의 processor·tokenizer·tower revision을 attestation한다. cache를 비운 실행과 채운 실행이 같은 feature를 만들며, stale revision을 넣었을 때 load gate가 거부해야 한다.

이 세 검산은 큰 benchmark를 대체하지 않지만 benchmark 변화의 원인을 찾을 기준선을 만든다. 작은 exact evidence와 넓은 통계 평가를 함께 쓸 때만 재현성과 일반화를 동시에 주장할 수 있다.

검토 결과에는 성공한 경로와 함께 실행하지 못한 codec, 해상도·길이, 언어, 분산 전략과 backend를 기록한다. 지원 범위 밖 입력이 우연히 통과한 사실을 품질 보장으로 바꾸지 않는다. 새 조합을 지원할 때 processor·mask·loss·checkpoint의 golden fixture부터 추가한다.

모든 artifact는 model revision 하나가 아니라 data snapshot, processor·tokenizer, model·adapter와 runtime 조합을 parent로 참조한다. 이 조합이 달라지면 새 lineage로 평가한다. 부분 호환성을 주장하려면 변경되지 않은 경계와 다시 검증한 경계를 구체적으로 적는다.

독자는 이 인수 기록만으로 어떤 파일과 함수부터 열고 어떤 숫자를 손계산하며 어느 metric과 trace를 확인할지 결정할 수 있어야 한다. 책의 설명이 실제 디깅 행동으로 이어지는가가 마지막 품질 기준이다.

마지막으로 같은 fixture를 single GPU와 지원되는 distributed 경로에서 비교한다. token·feature·label checksum, loss 분자·분모와 global gradient가 정의한 허용오차 안에 있어야 한다. 차이가 나면 rank sample order, reduction 계수, 조건부 unused parameter와 dtype을 순서대로 본다. 이 엄격한 검증이 29장의 실제 multi-node 장애 훈련과 30장의 종단 recipe 검산으로 직접 이어진다. 모든 검증 결과는 다음 새로운 구현 변경 전의 엄격하고 독립적인 비교 기준선으로 안전하게 장기간 영구 보존한다. 검토자가 다시 확인한다.

## 21.13 sample·fusion·loss·distributed ownership 계약을 고정한다

단일 표본에서 맞았던 계산도 분산 학습에서는 자동으로 보존되지 않는다. sampler가 정한 표본, fusion이 만든 좌표, loss가 센 유효 target, collective가 합친 분자·분모가 서로 같은 사건을 가리켜야 한다. 이 절은 그 네 소유권을 하나의 update 장부로 연결하고, resume나 rank 변경 뒤 무엇부터 비교해야 하는지 정한다.

수학적 직관은 여기서 배치 계약으로 바뀐다. message와 media asset, processor revision, feature row와 target span을 하나의 SampleID 아래 묶고, fusion 방식별 attention 가시성과 loss denominator를 기록한다. 분산 실행에서는 decode·encoder·language stage의 tensor 소유자와 checkpoint writer를 따로 적는다.

멀티모달 학습 sample은 text와 image file의 tuple이 아니다. structured messages, media locators와 immutable checksums, 시간·공간 spans, task target, loss policy와 data lineage로 구성된다. processor가 media를 읽기 전에 message part의 순서와 media reference cardinality를 검증한다. 같은 image가 여러 turn에서 참조되면 reuse인지 독립 occurrence인지 SampleID가 설명한다.

option은 maximum media count, decode policy, resize/clip, placeholder expansion, truncation과 modality dropout이다. 상태는 decoded tensor/codes, coordinate map, feature cardinality, text placeholders와 labels mask다. 효과는 sequence length, encoder compute, objective denominator와 checkpoint/feature cache다. input 검증에서 이 인과를 표로 남긴다.

Golden fixture는 text-only, image 하나/여러 장, audio, video, interleaved media와 corrupt/missing reference를 포함한다. media마다 고유 상수·impulse·frame pattern을 넣어 permutation을 검출한다. random media는 swap되어도 통계가 비슷해 오류를 숨긴다. raw→processor→model input까지 checksum과 offsets를 보존한다.

특히 정렬 데이터가 깨진 실패 사례(alignment data failure)를 일부러 넣어 검증기를 시험한다. 캡션이 옆 이미지와 한 칸 밀려 짝지어진 표본, 타임스탬프가 전사 구간 바깥을 가리키는 표본, 영상 정답이 클립 종료 이후 사건을 언급하는 표본을 주입했을 때 스키마·시간 검증기와 대조 오답 판별기가 이를 정확히 걸러 내야 한다. 학습 손실이 내려간다는 사실만으로는 정렬이 올바르다는 증거가 되지 못한다.

학습·평가 세트 사이에 중복 매체나 캡션이 걸쳐 있는지, 같은 원본에서 파생된 유사 중복본이 벤치마크에 섞여 있는지도 4장의 계보·중복 제거 그래프로 확인하며, 텍스트와 매체 개별 체크섬뿐 아니라 짝·구간 관계 신원을 함께 관리한다.

비전 토크나이저와 인코더는 픽셀 좌표에서 특징 열까지 일관되게 추적한다. 비전 프로세서는 복호화, 방향·색 공간 보정, 크기 조절·잘라내기, 정규화, 배치 패딩을 차례로 수행하고, 패치 임베딩이 픽셀 격자를 패치 열로 바꾸면 인코더가 위치·어텐션·MLP를 거쳐 특징 열을 만든다. 이미지 `[B,3,H,W]`에 패치 크기 `P`라면 단순 격자는 `H/P × W/P`이지만 패딩, 타일 분할, 동적 해상도, 특수 토큰이 개수를 바꾸므로 실제 `grid_thw` 메타데이터와 특징 행 수를 대조해 자리 예약표 계약과 맞춘다. 옵션(`crop/resize`, 패치 크기, 선택 층, CLS 제거, 동결, 체크포인팅)이 픽셀 좌표·격자·학습 그래프를 어떻게 바꾸고 메모리와 기울기 소유자에 어떤 효과를 내는지 표로 고정한다.

시각 기하 픽스처(vision geometry fixture)에는 네 모서리마다 다른 색상, 정중앙 점 신호(impulse), 홀수 크기, 극단적 종횡비, EXIF 회전 사진을 넣어 잘라내기 좌표와 패치 위치를 손계산과 대조하고, 동적 타일 경계인 `n-1, n, n+1` 지점에서 격자 전환을 확인한다. 출력 형상이 같다고 잘라낸 의미까지 같다고 보지 않으며, 동결된 인코더라도 `requires_grad`, `train/eval` 모드, 정규화 버퍼, LoRA 대상 모듈 일치 여부를 빠짐없이 점검한다.

오디오·비디오 경로 역시 시간 좌표와 표본 속도로 해부한다. 오디오 프로세서가 선언한 샘플레이트와 실제 파형 속도가 어긋나면 시간축 전체가 틀어지며, 영상도 공칭 FPS 숫자만으로 추출 프레임을 재현할 수 없으므로 가변 프레임레이트와 실제 타임스탬프, 복호화 백엔드를 픽스처로 고정한다. 코덱 비트레이트나 추출 FPS를 바꾸는 속도-왜곡(rate-distortion) 선택은 곧 어휘 사전·코드북 상태·디코더 타깃을 함께 바꾸므로, 무음이나 전체 마스킹 구간에서 분모가 0이 될 때의 처리 정책과 타임스탬프 한 칸(`hop`) 이동 탐지 여부까지 확인한다.

### 21.13.1 projector·resampler를 좌표 bridge로 검증한다

프로젝터는 인코더 폭 `Cv`를 언어 은닉 폭 `C`로 건너가게 해 주는 좌표 다리(bridge)다. 선형·MLP·게이트형 프로젝터와 리샘플러·풀링은 상태와 출력 토큰 수가 모두 다르므로 모델 이름만 보고 짐작하지 않고 설정→모듈 생성→체크포인트 형상→순전파 심볼을 직접 잇는다. 선형 프로젝터 입력 `[N,Cv]`와 가중치 `[C,Cv]`는 출력 `[N,C]`를 만들고, 리샘플러라면 학습 가능한 질의와 교차 어텐션 상태가 추가된다.

프로젝터 역전파 픽스처(projector backward fixture)에서는 인코더 특징 행마다 서로 다른 기저 벡터를, 상류 언어 기울기마다 서로 다른 상수를 넣어 입력 기울기와 가중치 기울기를 손계산과 대조함으로써 매체 순서 뒤바뀜과 전치(transpose) 실수를 잡아낸다. 리샘플러 역시 마스킹된 패딩 특징을 쳐다보지 않는지, 전체 마스킹 입력이나 질의 누락·위치 매핑 불일치 고장을 주입해 검증한다.

결합 구조도 조기 치환(early replacement), 교차 어텐션(cross-attention), 후기 목적함수 결합(late objective)의 세 갈래로 명확히 구분한다. 조기 치환에서는 예약표 인덱스와 매체 오프셋·순서·위치 ID·라벨 마스크를 명시하고 개수 불일치를 패딩이나 잘라내기로 조용히 덮지 않는다. 결합 고장 시험 모음(fusion failure suite)으로 두 이미지 순서 교환, 예약표 1칸 오차, 매체 패딩 마스크 해제, 교차 어텐션 게이트 0 고정, 오답 쌍 중복을 각각 주입해 텍스트 전용 출력은 멀쩡해도 매체 민감도와 기울기 검증기가 즉시 잡아내는지 확인하며, 의도적 매체 드롭아웃과 실제 디코딩 실패를 엄격히 분리해 기록한다.

### 21.13.2 loss mask와 multi-objective denominator를 전수한다

인과 언어 손실은 프롬프트, 매체 예약표, 패딩을 가리고 어시스턴트 응답 타깃만 채점하며, 여기에 대조·매칭·복원·시간 정렬·보조 라우터 손실이 덧붙을 수 있다. 총합 숫자 하나만 남기지 않고 각 손실의 분자, 분모, 가중치, 참여 표본과 프로세스를 따로 기록한다.

불균형 매체 배치(uneven modality batch) 시험에서는 0번 프로세스에 이미지 2장과 유효 라벨 10개를, 1번 프로세스에 텍스트 전용 라벨 2개를 넣어 전역 토큰 평균과 매체 손실 분모를 단일 프로세스 연결 기준값(concatenated oracle)과 비교한다. 프로세스별 국소 평균을 다시 평균 내면 값이 틀어지며, 매체가 0개인 프로세스도 집합 통신에 동일한 순번으로 참여해야 한다. 대조학습 `all-gather`에서도 가변 배치 크기와 손상 표본 제외 속에서 정답 대각선 번호가 전역 오프셋과 맞는지 고정 `PairID`로 검증한다.

가변 형상 배칭에서도 바구니(bucket) 대기열을 체크포인트에 함께 담아 재개 뒤 표본 순서와 혼합비가 흔들리지 않게 한다. 배치 순열 동치 시험(batch permutation parity)을 통해 표본을 한 개씩 따로 처리한 결과와 패딩된 배치로 묶어 처리한 유효 구간 결과가 일치하는지, 이웃한 긴 표본 때문에 짧은 표본의 잘라내기가 달라지지 않는지 확인한다.

### 21.13.3 distributed ownership을 pipeline phase별로 쓴다

데이터 병렬(DP), 텐서 병렬(TP), 시퀀스·문맥 병렬(SP/CP), 파이프라인 병렬(PP), 전문가 병렬(EP)이 섞일 때는 논리 텐서마다 전역 형상, 국소 조각, 복제 축, 파이프라인 단계와 통신 그룹을 명시한다. 비전 인코더와 언어 모델이 서로 다른 파이프라인 단계에 놓이면 전송 규격과 마이크로배치 ID를 함께 묶어 같은 형상의 매체 뒤바뀜을 `SampleID` 체크섬으로 잡아낸다.

분산 고장 주입(distributed failure)에서는 잘못된 TP/CP 그룹, 매체가 빈 프로세스, 불균형 대조 배치, EP 토큰 0개, PP 메타데이터 순번 착오, 지연된 특징 전송을 하나씩 넣어 단일 GPU 기준값과 대조한다. 또한 체크포인트와 프로세서 번들을 하나의 세대(generation)로 묶고, 새 이미지 프로세서와 옛 프로젝터나 옛 특징 캐시와 새 모델을 일부러 섞는 세대 혼합 고장(mixed-generation failure)을 주입해 옵티마이저 확정 전에 로더가 즉시 거절하는지 확인한다.

topology 변경 checkpoint는 global parameter/optimizer offsets, data sampler와 modality batch queues를 재배치한다. cached media features는 processor generation이 맞으면 portable할 수 있지만 device/compiler derived cache는 rebuild한다. first multimodal update를 reference와 비교한다.

multimodal failure·evaluation evidence dossier.

failure 분기는 data alignment/decode, processor geometry/time, encoder, projector, fusion/mask, objective denominator, distributed owner와 checkpoint generation 순서다. final loss에서만 거슬러 가지 않고 boundary fixture로 first difference를 찾는다. text-only와 modality-required examples를 함께 사용한다.

evaluation은 text prior만으로 맞힐 수 있는 sample, modality counterfactual, corrupted/missing media와 temporal/spatial grounding을 나눈다. image/audio/video를 바꾸고 answer가 변해야 하는 causal fixture를 둔다. benchmark score만으로 media usage를 주장하지 않는다.

dossier에 포함할 증거 파일.

첫 파일은 data/pair lineage, 둘째는 processor coordinates와 feature cardinality, 셋째는 encoder/projector/fusion tensor atlas, 넷째는 loss numerator/denominator와 backward, 다섯째는 distributed ownership/byte, 여섯째는 checkpoint/bundle과 evaluation/failure matrix다. 같은 RunID·generation을 가리킨다.

검토자는 media 하나를 raw byte/timestamp에서 encoder feature, placeholder/fusion, loss와 gradient, checkpoint까지 추적한다. 이어 missing/counterfactual media에서 expected output sensitivity와 failure policy를 확인한다. source function, tensor oracle와 runtime trace가 맞아야 한다.

이 dossier가 닫히면 멀티모달 학습은 “이미지와 text를 함께 넣었다”는 설명을 넘는다. vision/audio/video 좌표가 processor와 encoder를 지나 language objective에 어떤 state로 들어가고, 분산·복구 뒤에도 같은 의미를 유지하는지 증명한다. 새 modality와 backend도 같은 열을 채워 승인한다.

실제 source를 processor→model→loss 호출 사다리로 읽는다.

Transformers 계열 구현을 해부할 때 processor의 `__call__`, image/audio/video helper, multimodal conditional-generation class `forward`, modality encoder, projector/resampler, merge helper와 loss helper를 fixed revision으로 잇는다. class 이름은 선택한 checkpoint config와 Auto class가 실제 load한 symbol에서 가져온다. 다른 model family의 helper를 이름이 비슷하다는 이유로 투영하지 않는다.

source card에는 path/symbol/caller, config guards, input/output shapes, read/write state, fallback와 upstream tests를 기록한다. processor output key가 model `forward` argument와 어떻게 매핑되는지 확인한다. unused key, silently ignored metadata와 default generation은 별 상태다. shape validation이 wrapper, model 또는 kernel 어디서 일어나는지도 기록한다.

함수 경계 픽스처(function boundary fixture)에서는 프로세서 단독 출력, 모델 임베딩 직전, 인코더 출력, 투영된 매체, 병합된 은닉 상태, 로짓·손실 지점에 훅이나 추적을 걸어 둔다. 훅이 컴파일 계산 그래프를 바꿀 수 있으므로 eager 수치 추적과 최적화 커널 디스패치 추적을 분리해 같은 기준 픽스처에서 출력·기울기 일치를 먼저 확인한다. 이어 선택 비전 층, 특징 추출 전략, 프로젝터 종류, 예약표 ID, 손실 정책을 하나씩 바꾸어 예상한 소스 분기가 실제로 실행되는지 보고, 설정값은 받아들였는데 활성 클래스가 소비하지 않는 죽은 옵션(`unused`)은 즉시 실패로 처리한다.

정렬 커리큘럼도 계획한 표본 가중치와 실제 유효 타깃·목적함수 질량으로 나누어 정산한다. 매체 디코딩 실패나 가변 길이 마스킹이 실제 학습 분포를 바꾸기 때문이다. 커리큘럼 매듭 시험(curriculum knot test)으로 이미지 전용 예열에서 영상 교차 단계로 넘어가기 직전 체크포인트를 만들고, 중단 없는 실행과 재개된 실행의 다음 `SampleID`, 프로세서 한도, 새로 동결이 풀린 인코더의 옵티마이저 모멘트 필요 여부와 스케줄러 학습률을 대조한다. 한 매체 원천이 일시 중단됐을 때 텍스트 전용 대체(fallback)로 처리량 숫자만 유지해 매체 비율 변화를 숨기지 말고, 일시 정지 또는 재정규화 정책과 손실 질량 변화를 명시한다.

대조·생성·복원 손실이 섞인 다중 목적함수에서는 총손실 스칼라 하나 아래에서도 매개변수 그룹(비전·오디오·비디오 인코더, 프로젝터, 언어 디코더, 학습 가능한 대조 온도 파라미터와 클램프·로그 매개화 상태)마다 기울기 기여가 다르므로 각 성분의 분자·분모·가중치를 따로 저장한다. 기울기 라우팅 고장 시험(gradient routing failure)으로 매체 특징이 잘못 분리(`detach`)되어 프로젝터나 언어 한쪽만 학습되거나, 대조학습 `all-gather`에서 원격 오답 분리 정책이 어긋나거나, 얼려 둔 인코더에 기울기가 새어 들어가거나, 손실 가중치가 두 번 곱해지는 오류를 주입해 총손실 숫자가 유한하더라도 기울기 범위 검증기가 즉시 잡아내는지 확인한다. 데이터 병렬 크기가 바뀌면 오답 집합과 손실 척도가 달라지므로 토폴로지 이전 시 1스텝 기준 검산을 다시 수행한다.

오프라인 특징·토큰 캐시(`use_cached_features`)는 인코더 연산을 아껴 주지만 실시간 데이터 증강·드롭아웃·인코더 미세조정 가능성을 없애므로 모델 상태와 분리해 검증한다. 캐시 열쇠에는 단순 경로와 리사이즈 크기뿐 아니라 매체 체크섬, 디코더·프로세서, 인코더 체크포인트, 선택 층·전략, 자료형·메모리 배치, 코드북을 모두 넣는다. 캐시 고장 시험 모음(cache failure suite)으로 부분 쓰기, 체크섬 불일치, 구형 프로세서와 신형 인코더 조합, 선택 층 불일치, 행 순서 뒤바뀜, 삭제 리비전 누락을 주입해 로더가 텐서 형상만 보지 않고 부모 세대와 좌표 지도, 원본 매체 접근 권한까지 검증하는지 확인하며, 캐시 적중·미적중이 조용히 서로 다른 학습 분포를 만들지 않게 감시한다.

매체별 수치 정밀도 사다리와 커널 범위에서는 비전 패치·투영, 오디오 합성곱·어텐션, 비디오 시간 결합, 프로젝터, 언어 결합 구간을 FP32 eager 기준부터 목표 자료형·퓨전·컴파일 단계까지 한 계단씩 대조해 각 구간의 RMS·최댓값·코사인·기울기를 남긴다(CUDA 12/13 이전 시에는 14장의 바이너리·디스패치 픽스처에 동일 프로세서 출력을 넣어 재사용한다). 비유한값(NaN/Inf) 진단에서는 픽셀·오디오 정규화, 인코더 정규화·어텐션, 프로젝터, 결합 로그합지수(LSE), 손실, 역전파 중 최초로 숫자가 깨지는 지점을 찾으며, 전체 마스킹된 매체 행, 에너지가 0인 무음 구간, FP8 사용 시 인코더·프로젝터별 `amax`/스케일 포화를 핵심 경계로 본다. 홀수 크기 동적 이미지나 빈 매체, 비연속 텐서에서 터지는 잘못된 메모리 접근(illegal memory access)은 다음 동기화 지점이 아니라 최초로 깨진 커널을 격리 프로세스의 최소 형상에서 찾아내고, 오류가 난 컨텍스트 상태로 학습을 이어 가지 않는다.

평가 역시 지각(내용 식별)·근거 파악(시공간 참조)·추론(매체+텍스트 결합)·프로토콜(채팅·도구 형식)의 네 층으로 쪼개고, 텍스트 사전 지식만으로 풀리는 문항을 매체 활용 증거로 쓰지 않는다. 텍스트를 고정하고 매체를 바꾸거나 핵심 영역·프레임을 가리는 반사실 픽스처에서 모델 답이 꿈쩍도 하지 않으면 결합 붕괴를 의심한다. 프로세서-평가 동치성(processor-eval parity)으로 평가 실행기가 학습 때와 똑같은 프로세서 번들·템플릿·예약표·디코딩 규칙을 쓰는지 `EvalRunID`와 `BundleID`로 잠그고, 결측·손상 매체를 0점 처리할지 제외할지 분모 정책과 4장 계보 기반의 벤치마크 오염 여부를 함께 보고한다. 프로덕션 진입 시에는 `latest` 별칭 재해석을 금지하고 기동 드라이런으로 매체별 분모와 순번을 확인한 뒤 난수·데이터 커서를 복원하며, 롤백 예행연습(rollback rehearsal)에서는 새 번들로 첫 업데이트를 만든 뒤 이전 부모 세대로 되돌려 구형 캐시와 호환 커서가 깨끗하게 맞물리는지 확인한다.

긴 다중 턴 문맥에서는 예약표 개수뿐 아니라 퇴거(eviction) 정책과 좌표를 함께 검증한다. 장문맥 픽스처(long-context fixture)로 1턴 이미지 A, 2턴 오디오 B, 3턴 이미지 C를 넣고 마지막 질문이 A와 C를 각각 가리키게 만든 뒤, 문맥 예산 경계 전후에서 꼬리 잘라내기가 프로젝터 특징 중간을 토막 내거나 텍스트 표지판만 남고 매체 특징만 쫓겨나는 유령 참조(ghost reference)가 생기지 않는지, 캐시 페이지 재배열에서도 고정 `MediaOccurrenceID`로 A와 C가 뒤바뀌지 않는지 확인한다.

체크포인트 저장 계층에서도 언어 모델, 각 인코더·코드북, 프로젝터·어댑터, 옵티마이저와 프로세서 명세서의 용량과 소유권을 정산한다. 조각 저장 고장 시험(sharded save failure)으로 파이프라인·텐서·전문가 병렬 조각 중 일부 잘림, 잘못된 스테이지 파일, 낡은 프로세서 명세서, 세대가 섞인 옵티마이저를 주입해 루트 명세서 발행 전에 모두 거절되는지 본다. 동결·해제·어댑터 전환 역시 옵티마이저 사건으로 기록하고, 학습 가능성 고장 시험(trainability failure)으로 동결 인코더의 기울기 누수, 엉뚱한 매체 층에 꽂힌 어댑터, 프로젝터 누락, 새로 풀린 파라미터의 옵티마이저 모멘트 누락, `eval` 모드 드롭아웃 불일치를 한 스텝 델타와 동결 체크섬으로 잡아낸다.

독립 검토자는 최종 네 가지 왕복 경로(이미지 원본 픽셀→손실, 오디오·비디오 타임스탬프→기울기, `SampleID`→분산 `UpdateID`, 체크포인트 루트→서빙·평가 입력)를 점검한 뒤, 옵션 블라인드 테스트(option blind test)로 잘라내기·오디오 `hop`·비디오 FPS·리샘플러 질의 수·예약표 정책·손실 마스크·동결·메시 옵션 중 하나만 바꾼 자식 설정의 상태 변화와 캐시 무효화 대상을 실행 추적표와 대조하여 22장·29장·30장에 동일 ID로 인계한다.

Transformers와 MLX 같은 이종 프레임워크를 함께 읽을 때에는 파일 이름이나 PyTorch `state_dict` 키를 그대로 투영하지 않고 실제 적재된 심볼과 Metal 컴파일 경계를 구분하며, 교차 프레임워크 픽스처(cross-framework fixture)로 동일 원본 매체와 변환된 체크포인트에서 프로세서 출력·프로젝터 출력·병합 임베딩·로짓을 단계별로 대조한다(추론 전용 프레임워크의 역전파 칸은 `NOT_RUN`으로 둔다). 패킹된 문서 A의 이미지를 문서 B의 질문이 훔쳐보지 못하도록 금지된 매체 특징에 큰 감시값(sentinel)을 넣는 마스크·패킹 반례와, 투영 특징 `[Nmedia,C]`가 텐서 병렬 조각 `[Nmedia,C/tp]`인지 복제본인지 따지는 분산 수치 픽스처(예: DP 2에서 rank 0은 이미지 특징 6개·라벨 8개, rank 1은 오디오 특징 3개·라벨 2개를 갖게 하여 국소 평균의 평균이 아닌 단일 프로세스 연결 기준값과 대조하고, 매체가 0개인 프로세스의 통신 참여와 PP 순번·CP 오프셋·TP 슬라이스·대조 정답 전역 인덱스 오류를 옵티마이저 확정 전에 차단)도 함께 닫는다.

마지막 콜드 릴리스 예행연습(cold release rehearsal)에서는 부모 체크포인트와 불변 프로세서 번들에서 출발해 네 차례의 장애(① 동적 격자 경계·무음 오디오·가변 프레임레이트·깨진 채팅-매체 관계, ② 특징-예약표 1칸 오차·매체 순서 교환·패킹 문서 간 누수·전체 무효 교차 어텐션, ③ rank별 가변 형상·빈 매체 참여자·잘못된 통신 그룹·지연된 PP 특징 전송과 부분 커밋 차단, ④ 체크포인트 도중 프로세스 종료와 세대 혼합 번들·낡은 캐시 거절)를 모두 통과한 뒤, 릴리스 결과표(release scorecard)에 매체·과제별 원본 및 전처리 형상, 토큰·특징 수, 인코더·프로젝터·결합 구조, 손실 분자·분모, 기울기 소유자, 분산 배치, 체크포인트 키, 반사실 평가와 지원 상태를 `RunID`·`EvidenceID`와 함께 봉인한다. 실행하지 않은 칸(`NOT_RUN`)이나 `해당 없음`을 0이나 `PASS`로 둔갑시키지 않는다.

성능 열은 decode/processor, encoder, projector/fusion, language forward/backward, communication과 checkpoint를 분리한다. cold cache와 warm cache, padding waste와 fallback을 함께 보고한다. 빠른 candidate가 alignment, mask 또는 resume invariant를 깨면 기각한다.

최종 승인자는 임의 media occurrence를 raw coordinate에서 committed update까지, checkpoint에서 evaluation counterfactual까지 두 번 추적한다. 이어 option 하나를 바꾸어 invalidated caches, shape/mask/gradient와 migration 비용을 예측한다. artifact와 trace가 이 답을 재현하면 release를 봉인한다.

release 이후 processor·data drift를 감시한다.

production에서는 modality별 input shape, decode failure, feature·placeholder cardinality, valid loss mass, gradient coverage와 fallback 비율을 release baseline과 비교한다. 전체 평균만 보지 않고 processor/model generation, language, media type와 shape bucket으로 나눈다. 새로운 shape class는 우연히 실행됐다는 이유로 지원 범위에 넣지 않는다.

drift가 감지되면 source data 변화, processor artifact, cache, model dispatch와 objective policy 순서로 paired samples를 만든다. 같은 raw checksum에서 processor output이 달라졌는지 먼저 본다. raw 자체가 다르면 4장 corpus generation 문제로 분리한다. fixed media인데 model path만 달라졌으면 loaded class와 backend를 확인한다.

임시 quarantine 또는 text-only fallback에는 owner, 범위, 만료 시점과 lost objective mass를 명시한다. fallback sample을 정상 multimodal consumption으로 세지 않는다. 수정 뒤 incident 구조를 보존한 비식별 fixture와 기존 modality suite를 함께 실행한다.

새 processor, encoder, codec, CUDA나 mesh가 배포되면 parent 결과를 덮지 않고 child evidence를 만든다. cache invalidation, checkpoint compatibility, distributed shape와 counterfactual evaluation을 재검증한다. 이 유지 절차가 멀티모달 의미를 초기 demo가 아니라 장기 학습 전체에서 보존한다.

모든 재검증 결과는 동일한 SampleID, BundleID, ModelGeneration과 UpdateID로 연결해 독립 검토자가 다시 재생할 수 있게 안전하게 보존한다.

한 장의 이미지가 실제 학습 배치가 되는 호출 사다리.

멀티모달 코드를 읽을 때 가장 흔한 실수는 `model.forward`부터 여는 것이다. 그 시점에는 원본 이미지의 크기, EXIF 방향, 색 공간, resize와 crop 선택이 이미 사라졌다. 먼저 dataset row가 반환하는 `PIL.Image`·경로·바이트 중 무엇이 신뢰 경계인지 확인하고, processor가 만드는 `pixel_values`, `image_grid_thw`, `aspect_ratio_ids` 같은 필드를 실제 loaded class 기준으로 적는다. 같은 `AutoProcessor` 호출이라도 모델 계열에 따라 key와 의미가 다르다.

호출 사다리는 `dataset.__getitem__ → collator → processor.__call__ → image processor preprocess → tensor batch → multimodal model.forward → vision tower → feature selector → projector/merger → language model → loss helper`로 쓴다. 각 화살표마다 입력·출력 shape, dtype, device, padding owner와 예외를 기록한다. 함수 이름이 release 사이에서 바뀔 수 있으므로 저장소 revision, 경로, symbol과 caller를 함께 고정한다. 이 기록은 문서 장식이 아니라 데이터 변환을 역재생하기 위한 실행 지도다.

processor가 dynamic resolution을 쓴다면 `H×W`만으로 feature 수를 예상하지 않는다. resize 뒤 grid, patch merge factor, temporal patch와 special token을 반영해 기대 cardinality를 계산하고 실제 tensor와 비교한다. 예를 들어 raw image 두 장이 한 conversation에 들어가면 각 occurrence의 시작 offset과 feature count를 별도로 보존한다. 합계만 맞으면 두 이미지의 순서가 뒤바뀐 결함을 놓친다.

collator는 list를 단순히 stack하는 도구가 아니다. 대화 template에 media placeholder를 삽입하고, text token을 padding하며, 가변 크기 media를 flatten하거나 묶고, label mask를 만든다. 따라서 collator revision이 바뀌면 모델 weight가 그대로여도 학습 목적함수가 바뀔 수 있다. golden sample은 collator 전 row, processor 출력, 최종 labels를 모두 저장해야 한다.

최소 코드 검산. 첫 표본에서 placeholder occurrence마다 `(MediaOccurrenceID, raw_sha, processed_shape, feature_count, merged_span)`을 출력한다. 이어 merged embedding의 해당 span을 0으로 바꾼 반사실 forward를 수행해 정답 token logits의 변화를 본다. 변화가 전혀 없다면 이미지가 사용되지 않았거나 gate가 닫혔을 가능성이 있다. 변화가 있다는 사실만으로 올바른 grounding을 증명하지는 않으므로 위치를 바꾼 이미지, 무관한 이미지와 원본 이미지를 함께 비교한다.

이미지 해상도 정책은 곧 compute와 의미의 정책이다.

고정 정사각 resize는 batch가 단순하고 kernel shape가 안정적이지만 긴 문서와 작은 글자를 찌그러뜨릴 수 있다. shortest-edge resize와 center crop은 자연 이미지에는 편리해도 문서 가장자리 표를 잘라낼 수 있다. dynamic tiling은 세부를 보존하지만 한 표본이 차지하는 visual tokens와 GPU 시간이 급격히 달라진다. 어느 방식이 우월한 것이 아니라 데이터의 의미 단위와 자원 예산을 함께 맞춰야 한다.

해상도 curriculum을 올릴 때 sample 수만 같게 두면 비교가 공정하지 않다. attention 비용은 sequence 길이에 대해 대략 제곱으로 증가하고, vision encoder와 language decoder가 보는 길이도 서로 다르다. update마다 raw pixels, visual features, language targets, padding tokens와 GPU seconds를 기록한다. loss가 좋아져도 같은 wall-clock과 같은 유효 target 예산에서 좋아졌는지 분리한다.

문서·차트 데이터는 crop provenance가 특히 중요하다. OCR text를 supervision으로 쓸 때 OCR engine revision, bounding box 좌표계, page rotation과 confidence threshold를 남긴다. crop 뒤 좌표를 원본 좌표처럼 저장하면 grounding 평가는 조용히 틀어진다. geometric transform은 affine matrix나 동등한 역변환 정보로 보존해 predicted box를 원본 공간으로 되돌릴 수 있어야 한다.

경계 fixture. 폭과 높이가 patch size의 배수인 이미지, 한 픽셀 모자란 이미지, EXIF 회전 이미지, 투명 채널 이미지, 아주 긴 문서와 빈 이미지를 준비한다. 예상 grid와 mask를 손으로 계산하고, CPU processor와 fast processor가 같은 계약을 만족하는지 비교한다. 구현이 다른 interpolation을 사용하면 pixel equality 대신 허용된 feature·metric 범위를 사전에 정한다.

음성에서는 padding보다 시간이 먼저다.

음성 배치는 길이가 같은 tensor로 보이더라도 실제 시간축이 다를 수 있다. resampling 전 sample rate, channel mix, 시작·종료 timestamp, resampler와 rounding 정책이 feature frame을 결정한다. waveform 16,000개가 항상 정확히 1초라는 가정은 입력 sample rate가 이미 16 kHz로 검증됐을 때만 맞다. container metadata와 decoded sample count가 충돌하면 어느 쪽을 권위로 삼았는지 기록한다.

STFT frame 수는 window, hop, padding과 center 옵션의 함수다. attention mask를 waveform 길이에서 단순 비례 계산하면 마지막 부분의 유효 frame이 하나 어긋날 수 있다. feature extractor가 반환하는 mask 또는 동일 공식을 사용하고, 한 샘플씩 독립 처리한 결과와 padded batch의 유효 구간을 비교한다. 음성 끝의 silence 제거도 label timestamp와 함께 이동해야 한다.

ASR, audio captioning, speech-to-speech는 objective가 다르다. ASR은 transcript token의 conditional likelihood를 주로 최적화하고, captioning은 사건·환경·화자 정보의 선택 문제가 들어간다. neural codec token을 생성하는 speech model은 여러 codebook과 시간 step을 어떤 순서로 예측하는지 명시해야 한다. `[time, codebook]`을 flatten하는 순서가 바뀌면 같은 정수열도 다른 음향을 뜻한다.

멀티스피커와 긴 음성에서는 segment 경계가 의미를 바꾼다. 무작위 chunk가 질문과 답을 갈라놓거나 화자 turn을 자르면 학습 신호가 모순된다. VAD·diarization·forced alignment의 revision과 confidence를 dataset lineage에 넣고, 낮은 confidence 구간을 버렸을 때 언어·억양·환경별 제거율을 본다. 정제는 잡음만 없애는 작업이 아니라 분포를 재작성하는 작업이다.

시간 반사실. 동일 waveform을 유지한 채 transcript timestamp를 한 hop 이동하고 alignment loss가 악화되는지 본다. audio를 뒤집거나 다른 sample의 transcript와 짝지어 모델이 modality를 실제 사용하는지 확인한다. silence·clipping·DC offset·resampling aliasing fixture는 processor 단계에서 탐지되는지, 모델까지 허용된다면 어떤 support status인지 명시한다.

영상은 frame 묶음이 아니라 시간적 표본추출이다.

영상 학습의 입력은 파일이 아니라 sampling policy가 만든 관측이다. uniform `N` frames, fixed FPS, timestamp list, keyframe 또는 scene-aware sampling은 서로 다른 사건을 보존한다. 원본 duration과 frame count만 저장하지 말고 container time base, 선택 PTS, decode backend와 seek policy를 저장한다. variable-frame-rate 파일에서 ordinal index만으로 frame을 재현할 수 없다.

clip이 길어질수록 모든 frame을 쓰기 어렵기 때문에 temporal pooling이나 tubelet이 들어간다. tubelet 크기를 키우면 feature 수는 줄지만 빠른 동작이 평균화된다. spatial merge와 temporal merge를 동시에 적용하면 작은 물체의 짧은 사건이 두 축에서 사라질 수 있다. 모델이 틀린 원인이 reasoning인지 sampling인지 구분하려면 원 사건이 sampled frames에 실제 포함됐는지 먼저 확인한다.

video-text 데이터의 자막은 흔히 완전한 정답이 아니다. 자막 시점이 늦거나 화면 밖 발화를 포함하고, 자동 번역이 고유명사를 바꾼다. clip-caption pair를 만들 때 transcript overlap, shot boundary와 temporal IoU를 보존한다. quality filter가 긴 침묵이나 비영어 발화를 과도하게 제거하는지도 언어·장르별로 감사한다.

batching에서는 frame 수뿐 아니라 각 frame의 grid가 compute를 결정한다. `Σ_i T_i H_i W_i`에 가까운 feature량과 attention length를 함께 bucket한다. worker가 video decode를 오래 잡고 있으면 GPU utilization 저하가 모델 병목처럼 보일 수 있으므로 decode queue time, host memory, H2D bytes와 GPU kernel time을 분리한다. cached frames는 decode 비용을 숨기므로 cold·warm 결과를 따로 보고한다.

시간 순서 fixture. 원본, frame 역순, 중간 사건 제거, 같은 정지 frame 반복과 무관 영상의 다섯 입력을 같은 질문에 평가한다. 원본과 역순의 답이 같아야 하는 질문과 달라야 하는 질문을 분리한다. 이 시험은 단순 이미지 인식만으로 video benchmark를 푸는 shortcut을 드러낸다.

fusion 구조가 gradient가 갈 수 있는 길을 정한다.

early fusion은 media features를 language embeddings 사이에 삽입해 decoder self-attention으로 함께 처리한다. 구현은 단순해 보이지만 sequence 길이와 causal mask, position, KV memory가 직접 늘어난다. cross-attention 구조는 language stream과 media stream을 분리하고 선택 layer에서 연결한다. language self-attention 길이는 유지되지만 media KV와 gate, 별도 mask가 생긴다. late fusion이나 contrastive dual encoder는 생성 decoder가 media token을 직접 보지 않을 수도 있다.

구조를 비교할 때 parameter 수나 benchmark score만 나열하지 않는다. media encoder까지 gradient가 도달하는 경로, projector·resampler가 압축하는 정보, modality feature가 어느 layer에서 residual에 더해지는지 그린다. gate가 sigmoid 또는 tanh로 초기화되면 초기값이 gradient scale을 크게 바꾼다. gate가 정확히 0이고 곱셈 바깥의 경로가 없다면 encoder 쪽 gradient가 차단될 수 있으므로 수식을 실제 코드 순서대로 미분한다.

Perceiver-style resampler의 learned queries가 `M`개라면 가변 media feature `N`개를 고정 `M`개로 압축한다. 이는 batching을 안정시키지만 `M`이 정보 병목이다. attention map 하나를 해석으로 단정하지 말고, query 수를 바꾼 ablation과 특정 영역 삭제 반사실을 함께 본다. projector output norm과 decoder residual norm 차이가 크면 normalization 또는 scale parameter가 사실상 gate 역할을 할 수 있다.

모델을 freeze하는 단계별 curriculum도 fusion 구조와 결합된다. encoder·decoder를 얼리고 projector만 학습하는 alignment 단계, decoder 일부와 adapter를 여는 instruction 단계, 전체 또는 일부 tower를 미세조정하는 단계는 optimizer state와 gradient graph가 다르다. 단계 전환 때 단순히 `requires_grad`를 바꾸면 optimizer group에 새 parameter가 없거나 scheduler age가 잘못될 수 있다. 새 optimizer를 만들지 state를 이관할지 정책을 명시하고 checkpoint boundary에서 검증한다.

멀티모달 손실은 단일 숫자로 평균내기 전에 분해한다.

language generation, contrastive alignment, image reconstruction, codec prediction, bounding-box regression과 temporal localization은 단위와 분모가 다르다. 총손실 `L=Σ_m λ_m S_m/C_m`에서 각 `S_m`은 유효 항의 합, `C_m`은 전역 유효 개수다. rank-local mean을 다시 평균하면 modality가 없는 rank와 긴 표본이 잘못 가중된다. 먼저 sum과 count를 정의한 process group에서 reduce한 뒤 weight를 적용한다.

contrastive loss는 global negatives를 쓰는지 local negatives만 쓰는지에 따라 목적함수가 달라진다. all-gather한 embeddings에 gradient가 흐르는지, remote features를 detach하는지 source에서 확인한다. batch size를 늘렸다는 말은 negative pool이 실제로 늘었을 때만 성립한다. duplicate caption과 동일 이미지의 여러 crop을 서로 negative로 두면 false negative가 생기므로 group ID를 mask에 반영한다.

bounding box와 segmentation은 좌표 normalization, invalid region과 empty target 처리가 핵심이다. augmentation 뒤 box를 변환하지 않거나 crop 밖 객체를 남기면 손실이 잘못된다. empty target batch가 NaN을 만들지 않더라도 분모 1로 위장될 수 있다. modality·task별 valid count를 관측하고 zero-count는 정확히 0 contribution이되 collective 순서는 유지한다.

weight `λ_m`을 자동 조절하는 기법을 쓰더라도 문제를 없애는 것은 아니다. gradient norm balancing, uncertainty weighting이나 schedule은 새 state와 hyperparameter를 만든다. task별 selected parameter gradient의 cosine과 norm, loss scale, 유효 count를 함께 기록한다. 한 task loss가 내려가면서 다른 task의 grounding이 붕괴하면 총손실 평균은 이를 숨길 수 있다.

멀티모달 데이터 오염과 안전은 픽셀·시간축까지 내려간다.

텍스트 중복 검사만으로 이미지·영상 contamination을 찾을 수 없다. exact file hash는 재인코딩과 crop을 놓치고, perceptual hash는 threshold에 따라 unrelated image를 묶을 수 있다. OCR text, image embedding, temporal fingerprints와 metadata를 단계적으로 사용하되 각 detector의 false-positive 표본을 사람이 감사한다. benchmark image가 caption만 바뀌어 train에 들어간 경우도 같은 evaluation family로 연결한다.

개인정보는 EXIF, 얼굴, 번호판, 화면 속 문서, 음성의 화자 정보와 transcript에 동시에 존재한다. 한 modality만 비식별화하면 다른 modality가 원정보를 복원할 수 있다. redaction mask와 audio mute interval을 원 좌표계에 저장하고, caption·OCR·ASR 파생물도 함께 갱신한다. 삭제 요청은 raw asset뿐 아니라 crop, feature cache, embeddings, packed shard와 checkpoint 영향 범위를 추적해야 한다.

안전 필터가 학습 전에 특정 집단이나 환경의 표본을 더 많이 제거하면 모델 성능 격차가 커질 수 있다. filter score 분포와 disposition을 언어, 피부색·억양 같은 적법하고 승인된 감사 slice, 해상도와 source별로 본다. 민감 속성을 무분별하게 새로 추론하지 않고, 정책상 허용된 annotation과 aggregate만 사용한다.

멀티모달 red team은 prompt injection이 이미지 속 글자나 음성, 영상 frame에 숨는 경우를 포함한다. 모델이 media text를 instruction으로 취급하는 경계, system message와 충돌할 때 우선순위, tool call로 이어지는지를 평가한다. 공격 표본은 실제 유해 payload를 불필요하게 보존하지 않고 최소 재현 fixture와 접근 통제를 둔다.

무엇을 모니터링해야 원인을 찾을 수 있는가.

운영 대시보드의 첫 줄은 modality별 admission count, decode failure, raw size·duration, processed shape와 feature count 분포다. 둘째 줄은 processor·encoder·projector·fusion·decoder별 latency, GPU memory, kernel fallback과 padding waste다. 셋째 줄은 task별 loss sum/count, selected gradient norm, gate와 feature norm이다. 넷째 줄은 grounding·temporal·speech·text-retention 평가와 safety slices다.

이 지표를 모두 평균 하나로 만들지 않는다. ModelGeneration, ProcessorBundleID, dataset generation, modality, shape bucket와 rank를 공통 label로 갖되 고카디널리티 SampleID는 metric label이 아니라 trace exemplar에 둔다. Prometheus에는 집계 가능한 histogram과 counter를, object store에는 sample trace와 artifact를 저장한다. metric에서 trace로 이동할 exemplar key를 남긴다.

증상에서 원인으로 가는 순서도 정한다. GPU idle이 늘면 먼저 decode queue와 H2D를 보고, visual token이 늘었으면 resolution curriculum과 sampler를 확인한다. loss spike가 특정 modality에만 있으면 valid denominator, processor drift, corrupted media와 gradient scale을 본다. 모든 modality가 동시에 악화되면 optimizer·checkpoint·distributed state 같은 공통 경계를 먼저 의심한다.

배포 판정. 새로운 processor나 codec은 평균 benchmark 상승만으로 승인하지 않는다. golden media의 exact 또는 bounded transform, variable-shape batch, modality-absent rank, checkpoint resume, stale-cache rejection과 counterfactual grounding을 통과해야 한다. 실패가 한 번이라도 관측된 shape·backend는 수정과 재검증 전까지 support matrix에서 제외한다.

## 21.14 공개 모델 구현을 source 좌표에서 해부한다

이 절은 모델 카드를 반복하지 않는다. 고정 revision의 processor와 modeling source에서 cardinality assertion, grid·mask 생성, cross-attention 가시성, resampler 출력과 labels 전달 위치를 찾아 앞 절의 계약에 꽂는다. 공개 코드가 추론 경로만 제공하면 학습 loss와 backward는 `SOURCE_ONLY`로 확대하지 않는다.

하나의 공개 checkpoint와 고정 Transformers revision을 고른다. 실행이 어려우면 source와 upstream tests만으로 정적 dossier를 만들되 실행 결과처럼 쓰지 않는다. processor class의 `__call__`에서 시작해 image 또는 audio preprocess, model `forward`, feature extraction, projector·merge와 loss까지 실제 symbol을 연결한다. config가 선택하는 branch와 test가 덮는 shape를 옆에 적는다.

첫 계산은 feature cardinality다. raw 크기와 processor 설정에서 grid 또는 frame 수를 손으로 구하고 special·merge 요소를 더한다. 둘째는 placeholder 뒤 text token 위치와 labels를 계산한다. 셋째는 유효 language target, modality target의 loss sum/count를 계산한다. 넷째는 tower·projector·decoder 중 어느 parameter가 gradient를 받아야 하는지 예상한다.

그다음 네 개의 결함을 심는다. media 순서를 바꾸고, placeholder를 하나 줄이고, padding mask를 한 칸 늘리고, processor bundle ID를 stale cache와 섞는다. 각 결함이 어느 함수·invariant에서 처음 막혀야 하는지 적고 upstream test가 실제로 보장하는 범위를 확인한다. 단순 exception이 아니라 잘못된 표본이 optimizer update에 들어가기 전에 차단되는지가 판정 기준이다.

마지막에는 같은 SampleID를 dataset manifest, processor trace, model tensors, loss contribution, distributed placement와 checkpoint lineage에서 찾는다. 어느 링크도 파일명이나 자연어 추측에 의존하지 않아야 한다. 이 해부를 이미지 한 건, 음성 한 건, 영상 한 건과 interleaved 한 건에 반복하면 멀티모달 학습을 데모가 아니라 검증 가능한 시스템으로 이해하게 된다.

### 21.14.1 cross-attention 가시성과 placeholder 치환을 구분한다

Transformers 고정 revision `550d7b3`에서 Mllama 계열을 읽으면 vision embedding을 text embedding 사이에 단순 삽입하는 그림이 맞지 않는다. image tower가 만든 tile별 feature는 별도 media sequence로 남고, language layer의 cross-attention이 이를 본다. 따라서 text token 수와 vision token 수를 더한 하나의 causal sequence만 그리면 mask와 memory를 잘못 계산한다.

processor와 model 경계에서 중요한 값은 image 수, tile 수, tile별 aspect 정보와 text token별 media 가시성이다. cross-attention mask는 단순 `[B,L_text]`가 아니라 어느 text 위치가 어느 image·tile을 볼 수 있는지를 표현한 뒤 실제 vision-token 축으로 확장된다. text prompt의 이미지 구간과 tile ordinal이 어긋나면 tensor shape가 맞아도 질문이 다른 tile을 보게 된다.

이 구조에서 label mask와 cross-attention mask는 독립이다. user prompt token은 loss에서 제외되어도 image feature를 읽고 assistant response의 hidden state에 영향을 줄 수 있다. 반대로 assistant target이 유효해도 해당 위치의 cross-attention 가시성이 닫혀 있으면 답은 사실상 text-only로 학습된다. golden fixture는 두 mask를 나란히 펼쳐야 한다.

gradient 소유권도 분리한다. language loss에서 cross-attention projection과 vision features까지 이어지는 경로, frozen vision tower에서 멈추는 경로, adapter가 붙은 language projection의 경로를 실제 `requires_grad`와 optimizer parameter identity로 확인한다. “vision을 freeze했다”는 설정 문자열만으로 cross-attention 모듈까지 얼었다고 추정하지 않는다.

Llama 4: feature 수를 줄이는 reshape는 정보 배치를 바꾼다.

같은 고정 소스의 Llama 4 vision 경로에는 공간 feature를 재배열해 token 수를 줄이고 channel 폭을 늘리는 pixel-shuffle 계열 변환이 있다. 이는 단순 pooling과 다르다. 이웃한 공간 위치의 값이 channel 축의 서로 다른 slice로 이동하므로 이후 projector의 weight가 공간 sub-position을 구분할 수 있다. 압축률 `r`이면 대략 token 수는 `r²`배 줄고 입력 channel은 `r²`배 늘어난다.

손으로 작은 `[H=4,W=4,C=1]` grid를 만들고 각 위치에 고유 번호를 넣은 뒤 reshape 결과의 token·channel 배열을 적어 보면 layout을 가장 빨리 이해할 수 있다. `reshape→permute→reshape` 순서 중 permute 하나가 바뀌면 shape는 그대로지만 공간 의미가 섞인다. upstream test가 값 배치까지 확인하는지, 아니면 출력 shape만 확인하는지 구분한다.

processor가 확장하는 placeholder 수는 압축 뒤 feature 수와 일치해야 한다. raw patch 수를 기준으로 placeholder를 만들면 mismatch가 발생하거나 일부 feature가 버려질 수 있다. dynamic resolution, class/register token 제거와 newline·separator token이 있으면 식에 포함한다. 각 단계의 cardinality를 별도 assertion으로 두면 어느 변환에서 한 칸이 틀렸는지 찾을 수 있다.

vision 공동학습에서는 이 재배열 자체는 parameter가 없더라도 backward의 layout을 결정한다. projector gradient를 inverse layout으로 되돌렸을 때 원 grid의 어느 patch가 큰 신호를 받는지 시각화할 수 있다. 이를 attention heatmap과 동일시하지는 않되, crop이나 small-object 표본이 실제 spatial region에 gradient를 보내는지 확인하는 진단으로 쓴다.

### 21.14.2 Qwen 계열의 grid·3축 position을 보존한다

Qwen2.5-VL 계열은 image와 video를 동일한 정적 token 수로 만들지 않는다. processor가 반환하는 grid의 temporal·height·width 축은 feature cardinality뿐 아니라 multimodal rotary position을 만드는 입력이다. 따라서 `pixel_values`만 cache하고 grid metadata를 잃으면 같은 feature rows를 text sequence의 올바른 위치 좌표에 놓을 수 없다.

3축 M-RoPE를 직관적으로 보면 text token은 진행 방향이 하나지만 media patch에는 시간·행·열 세 좌표가 있다. 세 좌표를 head 차원의 서로 다른 부분에 회전시켜 상대 위치 신호를 준다. 구현에서는 각 축의 position IDs가 어떤 순서와 channel partition으로 들어가는지 확인한다. 논문의 이름만 보고 균등 3분할이라고 추정하면 안 된다.

image와 video가 한 prompt에 섞이면 occurrence별 `grid_thw`, merge size, feature rows와 placeholder span이 같은 순서를 가져야 한다. 합계가 같아도 image A와 video B의 grid를 교환하면 3축 position은 틀리지만 matrix multiplication은 실행될 수 있다. ordinal과 media type을 포함한 stable identity를 merge 직전에 검증한다.

video에서는 temporal patch와 frame sampling이 겹친다. 원 PTS에서 frame을 고르고 processor가 temporal merge를 한 뒤 M-RoPE time coordinate를 만든다. frame index만 남기면 variable FPS의 실제 시간 간격이 사라지고, position이 물리적 시간을 표현한다고 과장할 수 있다. 코드가 사용하는 좌표가 ordinal인지 timestamp-derived인지 정확히 설명한다.

Qwen3-VL deepstack: vision signal이 한 번만 들어간다는 가정을 버린다.

Qwen3-VL 구현을 읽을 때 projector 출력이 language embedding에 한 번 주입되고 끝난다고 가정하면 deepstack 경로를 놓친다. vision tower의 여러 깊이에서 선택한 feature가 language model의 지정 layer에 추가로 들어갈 수 있다. 어느 vision layer가 어느 language layer에 연결되는지는 config와 실제 forward branch가 정한다.

이 구조는 activation memory와 gradient 경로를 바꾼다. 여러 vision intermediate를 backward까지 보존하거나 재계산해야 하며, language layer별 injected tensor의 dtype·shape가 맞아야 한다. base embedding 주입만 검사하면 deepstack feature 순서가 바뀌거나 한 layer가 누락된 결함을 발견하지 못한다.

fixture는 각 selected vision depth에 서로 다른 sentinel scale을 넣고 지정 language layer에서만 그 신호가 나타나는지 확인한다. 실제 model weight를 바꾸기 어렵다면 hook 또는 작은 mock module로 routing을 검증한다. layer index가 0-based인지, gradient checkpointing wrapper 뒤 module identity가 유지되는지도 본다.

MoE language backbone과 결합되면 vision injection은 router 입력 분포에도 영향을 줄 수 있다. image·text-only 표본별 expert selection, load balance와 dropped token을 비교하되 인과를 곧바로 확정하지 않는다. 같은 text와 media ablation의 paired trace에서 injection 전후 hidden norm과 router logits를 연결한다.

### 21.14.3 Perceiver resampler가 고정 media budget을 만든다

Idefics2 계열은 가변 patch feature를 learned latent queries로 읽어 고정 개수의 media latents로 압축한다. cross-attention에서 query 수 `M`은 출력 sequence 길이를 결정하고, raw patch 수 `N`은 key/value 길이를 결정한다. decoder 비용은 안정되지만 resampler 자체 비용과 정보 병목은 원 해상도에 따라 달라진다.

같은 이미지에서 해상도를 올려도 출력 latent 수가 같다면 “visual token 수가 같으므로 compute가 같다”고 말할 수 없다. vision encoder와 resampler의 `M×N` attention은 커진다. 반면 language decoder의 media span은 고정될 수 있다. 단계별 FLOP·memory를 나눠야 이 구조가 왜 긴 이미지 배치를 안정시키는지, 어디에서 비용을 지불하는지 보인다.

learned queries는 이미지마다 동일 parameter에서 시작하지만 key/value에 따라 다른 요약을 만든다. query ordinal에 고정 의미가 있다고 단정하지 않는다. crop 삭제와 patch permutation, query 수 변경에서 downstream grounding이 어떻게 변하는지 본다. resampler attention weight만으로 객체 슬롯이라는 해석을 확정하지 않는다.

checkpoint에는 resampler query와 projection·normalization state가 반드시 포함돼야 한다. vision tower와 language model만 이관하고 connector를 새로 초기화하면 shape는 맞아도 정렬이 사라진다. conversion manifest는 connector keys와 transpose, dtype, 누락 정책을 별도 그룹으로 둔다.

Idefics3: pixel mask가 position과 유효 patch를 함께 정한다.

Idefics3의 variable-resolution 경로에서는 padded pixel tensor만으로 실제 이미지 경계를 알 수 없다. pixel mask가 어느 patch가 유효한지 정하고, patch position을 만드는 데도 관여한다. 두 이미지가 같은 padded `H_max×W_max` tensor여도 유효 영역이 다르면 feature sequence와 위치 의미가 다르다.

collator에서 pixel padding을 한 뒤 mask를 잃거나 resize 전 크기로 mask를 만들면 padded 검은 영역이 실제 patch처럼 encoder에 들어간다. 검은 배경 이미지에서는 값만 보고 오류를 찾기 어렵다. padding 영역에 큰 sentinel을 넣되 mask가 있을 때 출력의 유효 feature에 영향을 주지 않는지 검사한다.

connector가 유효 features를 language placeholder에 넣을 때 batch별 feature count가 다를 수 있다. flattened batch에서는 sample offsets와 counts가 정확해야 한다. 첫 sample의 마지막 patch가 둘째 sample placeholder로 넘어가는 one-off 결함은 전체 합계 assertion을 통과한다. sample별 prefix sum과 occurrence identity를 비교한다.

position을 2D grid에서 만드는 구현은 원본 aspect와 padded grid의 관계를 보존해야 한다. row-major flatten 순서, invalid patch 제거 전후 position 배열을 작은 비정사각 fixture에서 손으로 그린다. 정사각 한 장만 있는 upstream test는 이 경계를 증명하지 못한다.

MLX-VLM: 추론 포팅과 실제 학습 경로를 구분한다.

MLX-VLM 고정 revision `2b31570`에는 단순 inference wrapper를 넘어 SFT, ORPO, LoRA와 parameter 선택 경로가 존재한다. 따라서 “MLX는 추론만 한다”거나 반대로 “PyTorch recipe와 동일하다”는 두 일반화 모두 피한다. 실제 trainer가 만드는 batch, completion mask, `value_and_grad`, accumulation과 optimizer update 순서를 읽어야 한다.

MLX의 parameter tree와 PyTorch `state_dict`는 이름·layout·tied alias 표현이 다를 수 있다. conversion에서 key 문자열만 맞추지 말고 linear weight transpose, normalization, vision projector와 adapter insertion 위치를 기록한다. converted base와 adapter를 합친 뒤 동일 fixture의 processor output·selected activations·logits를 단계별로 비교한다.

full fine-tune, language LoRA, vision/projector unfreeze는 서로 다른 trainable tree를 만든다. tree flatten 결과에서 parameter 이름, shape, element 수와 optimizer state allocation을 계산한다. projector를 연다고 했지만 selection predicate가 language prefix만 고르면 실제로는 얼어 있을 수 있다. 반대로 vision tower가 실수로 포함되면 unified memory와 update 비용이 급증한다.

ORPO 같은 preference 학습에서는 chosen/rejected가 동일 media를 가리키는지 확인한다. 이미지가 달라지면 preference는 답변 차이와 media 차이를 동시에 학습한다. completion log-prob의 token mask와 reduction, odds-ratio term과 beta를 실제 코드 수식으로 재계산한다. 이름이 같은 알고리즘도 framework마다 averaging과 sign이 다를 수 있다.

contrastive pretraining에서 생성형 instruction tuning까지.

CLIP류 dual encoder는 paired image·text embedding의 유사도를 batch 내 분류 문제로 만든다. 정규화된 embedding `u_i`, `v_j`와 temperature `τ`에서 logit은 `u_i·v_j/τ`다. image→text와 text→image 두 cross-entropy를 평균할 수 있다. 여기서 batch와 all-gather가 negative set이므로 분산 topology가 목적함수의 일부다.

SigLIP류 pairwise sigmoid objective는 모든 pair를 하나의 softmax 분모로 묶지 않고 positive·negative pair를 독립 logistic 항으로 본다. 두 objective를 “대조학습” 한 단어로 합치지 않는다. temperature/bias, global negatives, duplicate mask와 reduction을 수식과 코드에서 각각 확인한다. 같은 global batch라도 communication 방식과 gradient가 다르다.

caption pretraining은 visual condition에서 다음 text token을 예측한다. 짧고 일반적인 caption만 많으면 객체 존재는 배우지만 OCR, 공간 관계와 긴 reasoning은 약할 수 있다. interleaved document와 instruction data는 여러 media occurrence, conversation role과 response-only loss mask를 추가한다. 데이터 단계가 바뀔 때 decoder target mass와 vision gradient coverage도 같이 바뀐다.

alignment projector만 먼저 학습하는 단계는 이미 학습된 두 표현 공간 사이에 작은 bridge를 만든다. 그다음 instruction tuning에서 language layers나 tower 일부를 열면 bridge가 고정 좌표계를 연결하는 문제가 아니라 세 좌표계가 함께 움직이는 문제가 된다. learning rate와 freeze schedule을 분리하는 이유다. 하지만 무조건 projector warm-up이 필요한 것은 아니며 모델·초기화·데이터의 실제 ablation으로 판단한다.

멀티모달 평가를 정답률 하나에서 해방한다.

VQA 정답률이 높아도 모델이 이미지만 보고 답했는지, 질문의 언어 shortcut을 썼는지 알 수 없다. 원 이미지, 의미 보존 변형, 관련 영역 삭제, 무관 이미지, text-only의 paired set을 만든다. 정답 변화가 기대되는 쌍과 불변이어야 하는 쌍을 사전에 정의한다. 이를 grounding sensitivity와 invariance로 분리한다.

OCR·문서 평가는 processor resolution과 crop이 점수의 큰 부분을 결정할 수 있다. benchmark가 제공한 이미지의 resize·page split, answer normalization과 exact-match 규칙을 보존한다. 학습과 평가 processor가 다르면 모델 비교가 아니라 입력 정책 비교가 섞인다. 작은 글자 size bucket과 page aspect별 점수를 함께 본다.

영상 평가는 시간 순서를 요구하는 질문과 단일 frame으로 풀리는 질문을 분리한다. frame count를 늘린 결과가 좋아져도 사건이 포함될 확률이 오른 것인지 temporal reasoning이 좋아진 것인지 구분한다. oracle event frames와 uniform samples를 비교하면 sampling ceiling을 볼 수 있다.

음성 평가는 WER만으로 충분하지 않다. punctuation·normalization 규칙을 고정하고, 억양·잡음·화자 overlap·긴 문맥과 timestamp localization을 나눈다. speech generation이면 intelligibility, speaker similarity, prosody와 안전성을 별도 측정한다. codec reconstruction metric과 최종 언어 의미도 구분한다.

마지막 보고서는 model score 옆에 processor bundle, sampling, prompt template, decode parameters, evaluation code revision과 exclusion을 둔다. 지원하지 않는 modality나 실패한 decode를 0점으로 넣었는지 제외했는지 명시한다. 그래야 점수가 모델의 어느 능력과 시스템의 어느 정책을 함께 반영하는지 독자가 판단할 수 있다.

## 21.15 checkpoint·evaluation·failure evidence로 release를 닫는다

release는 checkpoint 파일이 열리는 순간이 아니라, 저장된 processor와 modality 상태로 같은 좌표·shape·loss 판정을 재생할 수 있을 때 닫힌다. 따라서 여기서는 평균 점수보다 먼저 재현 가능한 failure evidence를 요구한다. 원시 매체에서 평가 결과까지 최초로 달라진 경계를 찾고, 그 경계의 owner와 rollback 단위를 함께 기록한다.

모델 weight만 저장해서는 같은 멀티모달 학습을 재개할 수 없다. processor·sampling·feature-cache identity, trainable ownership, optimizer state와 modality별 loss clock을 같은 generation에 묶고, perception·grounding·reasoning 평가와 failure injection을 그 subject에 연결한다. release는 text-only smoke test가 아니라 media-dependent negative control까지 통과해야 한다.

데이터 설정에 `image_caption: 0.4`, `video_qa: 0.1`, `text: 0.5`라고 썼다고 해서 학습의 절반이 text라는 뜻은 아니다. sampler weight는 표본 선택 확률이고, 한 표본이 만드는 visual features, language targets와 GPU 시간이 서로 다르다. 선택된 표본 수, raw media seconds·pixels, encoder features, decoder input tokens, loss-bearing targets와 accelerator seconds를 모두 누적한다.

mixture의 실현값은 worker failure와 filter에도 영향을 받는다. 영상 decode 실패가 많아 재시도 뒤 text fallback을 넣으면 configured video 비율은 유지된 것처럼 보이면서 실제 gradient는 text로 기운다. admission, sampled, decoded, collated, forward-valid와 update-contributed의 funnel을 modality별로 기록한다. fallback은 원 modality 성공으로 세지 않는다.

epoch 개념도 조심한다. 거대한 image-text corpus와 작은 고품질 instruction set을 섞으면 작은 set이 여러 번 반복된다. global sample counter만으로는 각 source의 exposure를 알 수 없다. source generation별 unique count, repeats 분포, 마지막 노출 step과 유효 target 누적량을 보존한다. caption 하나가 여러 crop으로 증강돼도 원 asset family의 반복으로 연결한다.

curriculum은 시간에 따라 mixture와 해상도, duration, task weight를 바꾼다. schedule 함수의 입력이 optimizer step인지 consumed tokens인지 wall-clock인지 확인한다. skipped update, gradient accumulation과 resume가 있어도 같은 지점에서 같은 policy가 선택되어야 한다. curriculum state를 config만으로 재계산할 수 없다면 checkpoint에 명시적으로 넣는다.

회계 fixture. image 두 표본은 각각 features 256, language targets 20이고 text 두 표본은 targets 200이라고 하자. 표본 비율은 50:50이지만 language loss mass는 40:400이다. sample mean, token mean과 modality-balanced mean은 서로 다른 목적함수다. 원하는 식을 먼저 쓰고 collator·loss가 그 식을 구현하는지 손으로 계산한다.

가변 형상 batch sampler는 자원 스케줄러다.

텍스트 길이만으로 batch를 만들면 visual feature가 많은 표본이 한 microbatch에 몰려 OOM이 난다. 비용 추정량은 모델에 따라 `aL_text + bL_media + cL_text² + dL_textL_media` 같은 형태가 될 수 있다. 정확한 FLOP 식이 아니어도 실제 peak memory·latency를 설명하는 monotonic proxy를 calibration하면 token-count보다 안전한 budget sampler가 된다.

bucket 경계가 너무 촘촘하면 padding은 줄지만 shuffle entropy가 떨어지고 같은 해상도·modality가 연속된다. 너무 거칠면 tail 표본 하나 때문에 전체 batch가 커진다. bucket별 표본 수, padding ratio, queue age와 source diversity를 함께 본다. curriculum이 resolution을 올리면 기존 cost calibration을 다시 맞춘다.

분산에서는 rank마다 local cost가 비슷해야 step straggler가 줄어든다. 단순 round-robin은 긴 영상이 한 rank에 몰릴 수 있다. global batch planner가 estimated costs를 균형 배치하거나, rank별 batch가 달라도 collective 순서를 맞추는 ragged protocol이 필요하다. data loader가 local OOM 뒤 batch를 조용히 축소하면 global denominator와 optimizer 의미가 바뀐다.

dynamic batching은 재현성에도 영향을 준다. worker completion 순서대로 표본을 묶으면 decode 속도 차이가 batch composition을 바꾼다. sample order와 batch plan을 deterministic artifact로 저장하거나, 비결정성을 허용한다면 seed만으로 exact replay가 불가능함을 명시한다. 실패 재현에는 당시 batch member와 processed shape가 필요하다.

CUDA 관점에서 processor와 model 사이의 숨은 비용을 찾는다.

이미지·음성 decode와 resize가 CPU에서 이루어지면 pinned host buffer와 asynchronous H2D가 GPU compute와 겹칠 수 있다. 그러나 worker가 pageable memory를 반환하거나 main thread가 `.to(device)` 직후 동기화를 일으키면 overlap이 사라진다. profiler에서 decode, collate, pin, H2D와 첫 vision kernel의 stream dependency를 본다.

가변 형상을 매 step 새로 만나면 kernel compilation, allocator fragmentation과 CUDA graph miss가 늘 수 있다. shape bucket은 padding 절감뿐 아니라 compile·graph 재사용의 단위다. processor가 반환하는 grid class별 compile count, graph capture status와 allocator reserved/active bytes를 관측한다. warm benchmark 하나만으로 steady state를 대표하지 않는다.

vision attention이 FlashAttention 또는 fused kernel로 내려갈 때 지원되는 dtype, head dimension, mask와 variable-length metadata를 확인한다. pixel mask에서 만든 arbitrary 2D validity가 kernel의 단순 padding mask로 정확히 표현되는지 검산한다. 지원하지 않는 mask가 dense fallback으로 바뀌면 수치 의미는 같아도 memory와 latency가 급증할 수 있다.

mixed precision에서 vision tower, projector와 language model이 서로 다른 dtype을 쓸 수 있다. projector 앞의 implicit cast, normalization accumulator와 loss scaling을 추적한다. FP8 vision linear를 쓰더라도 softmax, norm과 selected reduction이 더 높은 precision일 수 있다. “FP8 모델”이라는 이름 대신 operator별 input·weight·accumulator·output dtype을 표로 만든다.

audio와 video는 host decode가 병목이 되기 쉬우므로 GPU utilization만 보고 batch를 키우지 않는다. decode queue가 비어 있는지, H2D가 compute stream을 막는지, vision encoder가 실제 병목인지 구분한다. cached features로 모델 최대 throughput을 재고 raw-media end-to-end throughput과 비교하면 전처리 ceiling을 분리할 수 있다.

tensor parallel과 pipeline parallel에서 media feature는 누구의 것인가.

vision tower가 한 rank에만 있고 language model은 TP로 나뉘어 있다면 projector 출력 hidden을 shard하거나 replicate해야 한다. global `[N_media,D]` feature를 각 TP rank가 `[N_media,D/tp]`로 갖는지, full `D`를 복제하는지는 다음 linear와 collective 구현에 달려 있다. source에서 실제 layout을 확인하고 H2D·interconnect bytes를 계산한다.

pipeline parallel에서는 vision stage와 language stage 사이에 feature뿐 아니라 mask, occurrence offsets, grid·position metadata가 이동한다. payload tensor만 보내고 ordinal을 local batch에서 재생성하면 variable media count에서 어긋날 수 있다. microbatch ID와 SampleID, media occurrence, payload shape를 하나의 transfer envelope로 묶는다.

context parallel이 joint sequence를 나누면 media span이 CP boundary를 가를 수 있다. position과 causal/cross-document mask가 global coordinate를 유지해야 한다. media를 한 CP rank에 몰아두는 최적화는 다른 rank가 필요한 KV를 어떻게 얻는지와 backward adjoint를 명시한다. 통신을 줄였다는 설명만으로 correctness를 증명하지 않는다.

encoder를 별도 GPU pool에 두는 비동기 구조에서는 feature가 어느 model generation에서 만들어졌는지가 중요하다. tower가 업데이트되는데 오래된 feature cache를 소비하면 한 optimizer batch 안에 서로 다른 encoder version이 섞인다. publication fence를 두거나 encoder freeze 구간에서만 cache를 허용한다. feature message에는 encoder·processor bundle과 raw asset checksum을 넣는다.

### 21.15.1 checkpoint에 processor·feature identity를 포함한다

멀티모달 checkpoint에는 vision/audio/video tower, projector·resampler, language model, adapters와 optimizer state가 들어간다. 여기에 processor config, tokenizer/chat template, special media IDs, feature selection layer, merge factor와 curriculum state가 함께 고정돼야 한다. weight만 복구하고 processor를 최신 default로 읽으면 첫 forward가 성공해도 다른 입력 공간에서 학습을 이어간다.

tied parameters와 frozen modules는 저장 정책을 복잡하게 한다. frozen tower를 parent checkpoint에서 참조하고 child에는 adapter만 둘 수 있지만 parent가 삭제되면 복구할 수 없다. manifest가 content-addressed dependency를 명시하고 garbage collector가 reachability를 계산해야 한다. 외부 Hub revision을 mutable branch 이름으로만 참조하지 않는다.

optimizer group은 단계별 freeze policy와 맞아야 한다. projector만 학습하던 checkpoint에서 tower 일부를 여는 단계로 resume할 때 새 parameter의 moment를 0으로 시작할지 별도 warm-start할지 정한다. scheduler는 global step을 이어가도 새 group의 effective age가 다를 수 있다. group별 creation step, LR multiplier와 state initialization을 기록한다.

sharded checkpoint에서 modality tower가 특정 ranks에만 존재하면 save 참여와 expected keys가 비대칭이다. rank-local 파일 수가 모두 같아야 한다는 가정을 버리고 logical parameter inventory를 global manifest와 비교한다. incomplete save가 일부 modality keys만 빠뜨렸는데 language-only smoke test가 통과하는 상황을 negative fixture로 둔다.

resume 첫 단계에서는 update하지 않고 processor부터 loss까지 dry-run한다. parent run의 golden media가 같은 processed shapes, logits·loss 허용오차와 gradient ownership을 재현하는지 본다. 이후 실제 한 update를 수행해 optimizer group별 delta와 global denominator를 비교한다. 이 두 단계가 통과하기 전 대규모 data stream을 열지 않는다.

feature cache가 유효한 정확한 조건.

frozen media encoder의 output을 cache하면 비싼 decode·encoder forward를 줄일 수 있다. 하지만 cache key가 raw path뿐이면 파일 교체, processor 변경, crop randomness, encoder revision과 feature selection을 구분하지 못한다. key에는 raw content hash, decode/processor bundle, deterministic transform parameters, encoder weights, selected layer·strategy, output dtype와 schema가 필요하다.

random crop·color augmentation 뒤 feature를 cache하면 첫 augmentation이 영구 고정된다. 다양성을 원한다면 augmentation seed까지 key에 넣어 여러 variant를 저장하거나, deterministic resize까지만 cache하고 stochastic transform 이후는 매번 계산한다. 어느 지점을 경계로 선택했는지 curriculum의 의도와 비용을 함께 설명한다.

encoder를 unfreeze하는 순간 기존 feature cache는 학습 graph와 의미가 모두 틀린다. cached tensor에는 encoder backward 경로가 없고, weight update 뒤 stale representation이다. projector-only stage에서는 유효하던 cache를 joint tuning stage에서 자동으로 차단해야 한다. 경고 로그에 그치지 않고 generation mismatch를 hard error로 만든다.

cache corruption은 value checksum과 shape만으로 충분하지 않다. sample A의 정상 feature가 sample B key 아래 저장되면 둘 다 유효한 tensor다. raw identity와 occurrence ordinal을 value metadata에도 넣고 읽을 때 key와 대조한다. 작은 sentinel media suite를 주기적으로 재계산해 cache hit와 fresh path의 feature·downstream loss를 비교한다.

### 21.15.2 최초 잘못된 경계에서 failure를 진단한다

증상 1은 language loss는 정상인데 image benchmark만 급락하는 경우다. 먼저 evaluation processor와 prompt template drift를 확인한다. 다음으로 admission·decode와 feature cardinality, projector gradient, cross-attention gate를 본다. optimizer 전체를 되돌리기 전에 image path의 최초 divergence를 paired golden sample에서 찾는다.

증상 2는 특정 긴 영상에서만 OOM이 나는 경우다. raw duration이 아니라 sampled frames, grid, visual features와 merged sequence를 확인한다. sampler cap이 적용되지 않았는지, variable FPS가 예상보다 많은 frames를 만들었는지, dense mask fallback이나 compile class가 달라졌는지 본다. batch size를 전역으로 낮추는 것은 원인 규명 뒤의 임시 완화책이다.

증상 3은 resume 뒤 첫 수백 step에서 loss가 튀는 경우다. processor bundle, curriculum phase, optimizer groups와 feature cache generation을 parent와 비교한다. 새로 열린 tower parameter가 full LR로 시작하거나 moment가 누락됐는지 본다. 동일 golden batch의 update delta가 parent preemption 직전과 어디서 처음 달라지는지 추적한다.

증상 4는 분산 규모를 늘렸을 때 contrastive loss만 달라지는 경우다. global negative pool과 temperature, duplicate mask, all-gather gradient와 reduction denominator를 확인한다. global batch가 커졌다면 목적함수 자체가 바뀔 수 있으므로 동일한 결과를 기대하기 전에 수식을 맞춘다. parity test는 같은 effective negative set을 구성해야 한다.

증상 5는 모든 score가 좋아졌지만 text-only 능력이 떨어지는 경우다. mixture의 realized language targets, language parameter gradient와 replay 비율을 본다. visual sequence가 길어져 같은 sample 비율에서 text target mass가 줄었을 수 있다. multimodal 평균만 보지 말고 parent text suite와 forgetting slice를 출시 관문에 둔다.

각 incident 기록에는 symptom, 최초 divergent artifact, 배제한 가설, root cause, 임시 완화, 영구 수정과 regression fixture를 담는다. “데이터 문제”나 “CUDA 불안정”처럼 층을 건너뛴 결론은 허용하지 않는다. 동일 결함이 다음 release에서 어느 assertion과 dashboard로 더 일찍 잡히는지가 종료 조건이다.

한 표본으로 끝까지 계산하는 종합 연습.

비정사각 문서 이미지 한 장과 질문·답변 대화를 고른다. 원본 checksum, width·height, EXIF와 OCR boxes를 기록한다. processor의 resize/crop 뒤 크기와 patch grid를 손으로 계산하고, merge 또는 resampler 뒤 feature count를 구한다. chat template가 만든 token IDs에서 media placeholder와 assistant target byte span을 표시한다.

model 구조가 early fusion이면 placeholder 확장 뒤 최종 text position과 causal/document mask를 그린다. cross-attention이면 text query별 media visibility와 valid media key를 그린다. 2D/3D position이 있으면 각 feature row의 좌표를 작은 표로 만든다. projector input·output과 첫 language residual의 shape와 norm을 예상한다.

정답 token 세 개만 골라 shifted logits와 labels, ignore mask를 확인한다. cross-entropy numerator를 직접 계산하고 전체 valid target count로 나눈다. auxiliary contrastive나 grounding loss가 있으면 각각 sum/count와 weight를 따로 계산한 뒤 total을 합친다. framework 반환 loss와 허용오차 안에서 맞아야 한다.

backward에서는 tower, projector, fusion과 language selected parameter의 gradient 유무와 shape를 예상한다. freeze policy와 다른 gradient가 나타나면 즉시 중단한다. DP·TP가 있다면 local tensor와 global logical tensor를 재구성하고 collective 뒤 denominator와 gradient가 single-device oracle와 맞는지 본다.

마지막으로 checkpoint를 저장한 뒤 새 process에서 같은 processor bundle로 불러온다. feature cache를 일부러 이전 encoder generation으로 바꿔 loader가 거절하는지 확인한다. 정상 경로의 processed tensor, loss와 selected delta가 재현되면 이 표본은 이후 코드·데이터·커널 변경을 감시하는 영구 회귀 fixture가 된다.

visual tokenizer는 압축률과 생성 어휘를 함께 설계한다.

VQ 계열 visual tokenizer는 encoder latent `z_e`를 가장 가까운 codebook vector `e_k`로 치환한다. 이미지 한 장은 연속 pixel 배열에서 이산 index grid로 바뀌고, 생성 모델은 그 index를 vocabulary처럼 예측할 수 있다. 하지만 text tokenizer와 달리 code의 의미는 학습과 함께 움직이며, 인접 index가 비슷한 시각 개념이라는 보장도 없다.

reconstruction loss만 줄이면 perceptual quality나 downstream semantics가 충분하다고 할 수 없다. pixel loss는 작은 위치 차이에 민감하고, perceptual/adversarial loss는 세부 색이나 글자를 희생할 수 있다. OCR·얼굴·도표 같은 목적 slice에서 reconstruction, perceptual metric과 downstream task를 함께 본다. tokenizer의 손실과 최종 생성 모델의 손실은 같은 목표가 아니다.

codebook collapse는 평균 reconstruction loss에 숨는다. entry usage count, entropy, dead-code age와 assignment distance를 추적한다. EMA codebook이면 count/sum accumulator와 decay가 학습 state이고, gradient 방식이면 embedding optimizer state가 필요하다. distributed training에서 rank-local EMA를 독립 적용하면 codebook이 rank마다 갈라지므로 reduce 순서와 분모를 확인한다.

Residual VQ는 여러 codebook이 앞 단계의 잔차를 순차적으로 근사한다. `[B,Q,T]` index에서 `Q`가 늘면 bitrate와 fidelity가 높아지지만 생성 sequence·vocabulary routing이 복잡해진다. coarse code만 먼저 예측하고 fine code를 조건부 생성하는지, time-major로 interleave하는지에 따라 causal mask와 loss shift가 다르다.

tokenizer를 freeze한 뒤 생성 모델을 학습하면 code semantics는 안정적이지만 tokenizer의 결함도 고정된다. 공동 학습하면 생성 objective가 codebook을 움직여 이미 저장한 token dataset을 stale하게 만들 수 있다. offline token shard는 tokenizer generation을 key로 갖고, tokenizer update가 시작되면 자동 무효화해야 한다.

음성 codec token은 시간과 계층, 두 축에 놓인다.

neural audio codec은 waveform을 낮은 frame rate의 latent로 만들고 RVQ codebooks로 양자화한다. 하나의 시간 frame에 여러 code가 있으므로 language token처럼 1차원으로 펼칠 규칙이 필요하다. time-major는 같은 시점의 codebooks를 연속 배치하고, codebook-major는 한 계층의 전 시간을 먼저 배치할 수 있다. attention locality와 streaming latency가 달라진다.

codebook 0이 대략적인 음향을, 뒤 codebook이 잔차 세부를 담는 구조라면 계층별 loss weight와 dropout을 사용할 수 있다. 일부 fine codebooks를 무작위로 생략하면 variable bitrate를 학습할 수 있지만 decoder가 어떤 codebooks가 존재하는지 mask로 알아야 한다. 빠진 code를 0 index로 위장하면 실제 code 0과 충돌한다.

speech-language joint vocabulary에서는 text IDs와 codec IDs의 namespace를 분리하거나 offset으로 합친다. special token, speaker token과 codec range가 겹치지 않는지 config와 embedding table 크기를 확인한다. checkpoint conversion에서 vocabulary resize를 놓치면 일부 rows가 임의 초기화되거나 tied output head와 어긋난다.

streaming 생성은 frame을 다 만든 뒤 vocoder를 돌리는 offline 경로와 다르다. lookahead, chunk overlap과 codec receptive field가 첫 소리 지연과 경계 artifact를 정한다. 학습 chunking이 추론 chunking과 다르면 boundary distribution이 바뀐다. training fixture에 chunk 시작·끝과 cache reset을 넣는다.

멀티모달 LoRA는 어느 선형층에 붙였는지가 전부다.

language attention의 `q_proj`에 LoRA를 붙이는 것과 vision tower attention, projector, cross-attention에 붙이는 것은 학습 가능한 함수가 다르다. target module 문자열에 `q_proj`라고만 쓰면 vision과 language 양쪽의 동명 module이 선택될 수도 있다. 실제 matched parameter의 qualified name, shape와 총 element를 저장한다.

projector-only LoRA는 작은 비용으로 modality 좌표 bridge를 바꾸지만 tower 표현과 language reasoning 자체는 고정된다. cross-attention LoRA는 media를 읽는 방식에 직접 개입한다. language MLP LoRA는 일반 instruction following을 바꾸지만 grounding 병목을 못 풀 수 있다. adapter 위치는 benchmark 이름이 아니라 실패 가설에서 선택한다.

vision tower의 convolution·patch embedding이나 3D tubelet projection은 일반 linear-target 규칙에서 빠질 수 있다. PEFT library가 지원하는 module type과 weight layout을 확인한다. adapter가 생성됐다는 로그보다 selected parameter에 실제 nonzero gradient와 update가 있는지 본다.

여러 modality adapter를 분리하면 image·audio·video별 교체가 쉽지만 shared language layers에서 상호작용을 놓칠 수 있다. 하나로 합치면 transfer가 가능하지만 한 modality의 gradient가 다른 modality를 방해할 수 있다. adapter별 gradient cosine, paired evaluation과 routing state를 관측한다. 단순 parameter 수 비교로 결정하지 않는다.

merge 뒤에는 base plus low-rank delta의 dtype과 scale을 확인한다. quantized base에 adapter를 적용했다가 FP16으로 merge하고 다시 양자화하면 원본 QLoRA runtime과 다른 함수가 된다. processor·adapter·base·merge·quantization generation을 하나의 배포 manifest로 묶고 golden media logits를 비교한다.

선택적 unfreeze는 최적화 문제를 갑자기 바꾼다.

vision tower 마지막 `k` blocks만 여는 전략은 저수준 feature를 보존하면서 고수준 정렬을 바꾸려는 선택이다. 그러나 block 번호만으로 역할을 단정하지 않는다. normalization, positional embedding과 patch projection을 함께 열지 여부가 중요하다. parameter group inventory가 정책을 정확히 반영해야 한다.

오랫동안 frozen이던 layer를 열면 그 parameter에는 optimizer moment가 없고 gradient scale도 projector와 다를 수 있다. 같은 global LR을 적용하면 첫 update가 과도할 수 있다. 별도 LR, warmup 또는 gradient clipping을 고려하되 작은 paired experiment로 결정한다. group별 update/weight norm을 기록한다.

BatchNorm running state가 있는 encoder라면 `requires_grad=False`와 eval mode는 다르다. parameter gradient를 막아도 train mode의 running statistics는 변할 수 있다. ViT의 LayerNorm 중심 구조에서도 dropout과 stochastic depth가 train/eval에 따라 달라진다. frozen tower가 deterministic이어야 feature cache가 유효하다는 전제와 연결한다.

단계 전환 checkpoint는 old optimizer를 그대로 load한 뒤 새 group을 추가하는 코드 경로를 테스트해야 한다. scheduler가 group 수를 가정하거나 state dict ordering에 의존하면 잘못된 LR이 매핑될 수 있다. qualified parameter IDs로 group을 검증하고 첫 update 전에 expected LR·moment presence를 출력한다.

합성 멀티모달 데이터에서는 상위 생성 모델의 착각이 그대로 대물림되는 경로를 추적한다. 캡션이나 시각 질문을 대형 기준 모델로 대량 합성하면 데이터 규모는 빠르게 불어나지만, 상위 생성 모델(teacher)의 환각과 말버릇도 고스란히 스며든다. 원본 매체에서 직접 검증 가능한 객체·문자·시간 사건과 상위 모델이 지어낸 문장을 분리하고, OCR·검출기·사람 검수의 일치와 불일치를 모두 기록해 둔다.

합성 파이프라인은 상위 생성 모델 리비전, 프롬프트, 샘플링, 이미지 전처리, 거절 정책을 고정한다. 똑같은 상위 모델이라도 잘라내기나 프롬프트가 바뀌면 별도의 데이터셋 세대다. 실패하거나 거절된 표본을 조용히 버리면 다루기 쉬운 이미지만 남아 분포가 기우므로 출처·언어·복잡도별 통과 깔때기(acceptance funnel)를 남긴다. 질문을 만든 뒤 똑같은 상위 모델로 답을 달고 다시 같은 계열 심판 모델로 채점하면 오류가 공명할 수 있으므로 독립 규칙과 타 계열 모델, 사람 표본 감사를 섞는다.

커리큘럼 후반부에 합성 데이터를 지나치게 많이 부으면 모델이 상위 모델의 표면 말투만 흉내 낼 수 있으므로 자연 캡션과 합성 캡션의 실제 타깃 질량과 평가 다양성을 함께 살핀다.

modality dropout은 견고성을 만들 수도, shortcut을 가르칠 수도 있다.

학습 중 image를 일정 확률로 제거하면 text-only에서도 동작하도록 만들 수 있다. 하지만 media placeholder만 남기고 zero feature를 넣는지, placeholder와 관련 문장을 함께 제거하는지에 따라 다른 objective다. 정답이 질문 text만으로 추론 가능하면 모델은 media를 무시하는 shortcut을 배울 수 있다.

dropout 정책은 표본마다 어떤 modality가 원래 있었고 무엇이 제거됐는지 기록한다. loss를 동일하게 유지할지, missing-modality special response를 가르칠지 정한다. 무작위 제거와 실제 decode failure fallback을 같은 사건으로 세지 않는다. 전자는 설계된 augmentation이고 후자는 인프라 결함이다.

paired batch에서 원본, image dropout, text hint dropout과 both-present를 비교한다. tower·projector gradient, 답변 정확도와 calibration 변화로 모델이 어느 신호에 의존하는지 본다. 단일 attention visualization보다 이 반사실이 강한 근거다.

classifier-free guidance를 위한 condition dropout은 생성 diffusion의 unconditioned branch를 학습하는 목적이다. VLM의 robustness dropout과 이름이 비슷해도 수식과 사용처가 다르다. 22장에서 noise state와 condition dropout이 어떻게 guidance 식으로 연결되는지 다시 구분한다.

production admission으로 넘어갈 조건.

멀티모달 장을 읽었다는 것은 모델 이름을 구별하는 데서 끝나지 않는다. 독자는 raw media 하나가 어떤 processor state로 tensor가 되고, 어느 feature rows와 positions로 변환되며, 어떤 mask·fusion을 거쳐 어느 target loss와 parameter update에 기여했는지 재구성할 수 있어야 한다.

출구 시험은 네 부분이다. 첫째 image·audio·video·interleaved 표본의 cardinality와 timestamp·position을 손으로 계산한다. 둘째 early fusion, cross-attention, resampler와 deepstack의 gradient 경로를 그린다. 셋째 single device와 distributed loss sum/count, checkpoint resume를 맞춘다. 넷째 media swap·mask one-off·stale cache·processor drift를 최초 경계에서 차단한다.

source 근거는 고정 revision의 실제 processor, model, loss와 tests를 가리켜야 한다. 모델 카드가 전체 training recipe를 공개하지 않았다면 알려진 구현 경계까지만 말한다. inference-only sampler를 training loss의 존재로 확대하지 않는다. gated 또는 접근하지 못한 자료는 추정으로 채우지 않는다.

이 조건을 통과하면 21장은 22장의 diffusion·flow 생성, 24장의 평가, 25장의 red team, 29장의 분산 장애와 30장의 end-to-end recipe에 같은 SampleID·BundleID·UpdateID를 넘긴다. downstream에서 media 정책이 바뀌면 영향받은 변환·mask·loss·cache·평가를 다시 실행한다.

image-text interleave에서 인과 경계를 그린다.

한 문서에 이미지와 문단이 번갈아 나오는 표본은 단일 image-caption pair보다 훨씬 많은 결정을 요구한다. 각 문장이 앞의 이미지, 뒤의 이미지 또는 문서 전체를 설명하는지 관계가 필요하다. 단순히 파일 순서대로 placeholder를 끼우면 페이지 layout과 DOM reading order가 어긋나는 자료에서 잘못된 정렬을 학습한다.

relation은 `(text span, media occurrence, relation type, confidence, source)`로 저장한다. caption, alt text, 근처 문단, OCR 영역과 질문의 관계를 구분한다. 한 text span이 여러 media를 참조하거나 한 image가 여러 문단에 걸쳐 설명될 수 있으므로 일대일 외래키로 축소하지 않는다. 낮은 confidence 관계를 버린 비율과 source별 편향도 기록한다.

packing할 때 두 문서가 같은 sequence에 들어가면 document boundary가 media attention에도 적용돼야 한다. text causal mask만 끊고 cross-attention media pool을 공유하면 둘째 문서가 첫째 이미지에 접근한다. 작은 dense predicate에서 `(query document == media document)` 조건을 확인하고 fused varlen metadata가 이를 보존하는지 비교한다.

long-context curriculum에서는 media span이 context window 밖으로 밀릴 수 있다. 질문은 남았는데 관련 image가 잘렸다면 답변 target을 그대로 학습시키지 않는다. relation-aware truncation으로 질문과 필요한 media를 함께 보존하거나 표본을 제외하고, lost target mass를 기록한다. 단순 left truncation은 multimodal 정렬을 조용히 깨뜨린다.

grounding supervision은 좌표계 변환의 연쇄다.

bounding box는 원본 pixel, resize된 image, crop, normalized `[0,1]`, patch grid와 model token 좌표 중 하나에 존재한다. 어느 좌표인지 생략하면 숫자 네 개가 같은 범위여도 의미가 없다. 원본에서 model 입력까지 모든 affine·crop 변환과 clipping을 합성하고 역변환 가능성을 검사한다.

box regression을 discrete location tokens로 바꾸면 tokenizer bin 수와 rounding policy가 새로운 양자화 오차를 만든다. `x/W`를 `floor`, `round` 중 무엇으로 binning하는지, maximum coordinate가 마지막 bin을 넘지 않는지 확인한다. decode 뒤 원 pixel로 복원해 IoU를 계산한다. token exact match만 보면 서로 가까운 box도 완전 오답이 된다.

segmentation mask는 resize interpolation을 잘못 선택하면 class label이 섞인다. image에는 bilinear를 쓰더라도 categorical mask에는 nearest-neighbor가 필요할 수 있다. ignore region과 padding mask를 구분하고, augmentation 뒤 area가 0이 된 객체의 target을 제거한다. empty target의 loss denominator를 별도로 처리한다.

point·box·text grounding을 함께 학습하면 task token과 output grammar가 충돌할 수 있다. constrained decoding을 평가에만 쓰는지 학습 target에도 canonical serialization을 쓰는지 명시한다. malformed coordinate sequence의 처리, special token collision과 tokenizer round trip을 fixture로 둔다.

text 능력 보존은 별도 데이터와 평가가 필요하다.

멀티모달 instruction tuning은 language-only 표본을 섞더라도 text 능력을 자동 보존하지 않는다. visual tokens가 긴 표본은 같은 sequence budget에서 language targets를 적게 제공하고, optimizer update는 projector·vision branch의 큰 gradient에 영향을 받는다. realized language target mass와 language parameter update를 parent run과 비교한다.

text replay의 비율은 sample 비율이 아니라 유효 target과 gradient 관점에서 정한다. 짧은 text 대화가 긴 multimodal batch에 묻히면 configured 비율이 충분해 보여도 기여가 작다. task별 loss sum/count와 selected language layer gradient norm·cosine을 기록한다. conflict가 크면 batch alternation, loss weight 또는 adapter 분리를 시험한다.

parent text suite는 일반 지식, reasoning, code, multilingual, safety와 chat-template compliance를 포함한다. multimodal 평가가 좋아지는 동안 어느 slice가 떨어졌는지 본다. text-only 입력에서 media branch가 완전히 비어 있을 때 mask, collective와 gate가 정상인지도 테스트한다. dummy image를 강제로 넣는 runtime은 배포 계약과 다를 수 있다.

forgetting이 보이면 곧바로 더 많은 text를 넣기 전에 원인을 분리한다. tokenizer/chat template 변화, optimizer LR, language parameter unfreeze, loss denominator와 data mixture를 차례로 본다. processor가 text-only prompt에도 media special token을 넣는 결함은 데이터 비율로 해결되지 않는다.

멀티모달 preference와 RL은 media identity부터 고정한다.

chosen과 rejected 답변을 비교할 때 두 응답이 반드시 같은 raw media와 같은 processor transform을 조건으로 해야 답변 선호를 학습한다. 한쪽이 다른 crop이나 frame sample을 보면 preference label은 응답과 관측 차이를 섞는다. pair row는 하나의 MediaBundleID를 공유하고 두 branch의 processed checksum을 대조한다.

평가자는 이미지의 사실을 보지 못하고 text 답변만 판단할 수 있다. annotation UI가 실제 media, 확대·재생·음량과 timestamp를 어떻게 제공했는지 기록한다. 접근성 실패나 decode 오류가 있는 pair는 tie·invalid로 분리한다. labeler가 media를 확인했다는 사실을 inference로 채우지 않는다.

멀티모달 reward model은 media encoder를 공유하거나 별도로 둘 수 있다. policy와 reward의 processor가 다르면 동일 raw asset도 다른 관측을 갖는다. reward score를 해석할 때 reward processor generation을 trajectory에 넣는다. image swap, 관련 영역 삭제와 text-only 반사실에서 score가 사실성에 반응하는지 검증한다.

online rollout에서 video sampling이나 random crop이 비결정적이면 trajectory replay가 불가능해진다. 선택 PTS, crop seed와 processed artifact를 보존한다. policy update 뒤 같은 prompt를 다시 생성하는 것은 원 trajectory log-prob 검산을 대신하지 않는다. 19·20장의 policy/reference/reward identity에 MediaBundleID를 추가한다.

멀티모달 보안 경계는 decoder 이전에 시작된다.

외부 URL에서 media를 가져오는 loader는 네트워크, 파일 parser와 model을 잇는 공격면이다. 허용 scheme·host, redirect, 크기·duration, decompression ratio와 decode timeout을 admission에서 제한한다. MIME header만 믿지 않고 parser가 확인한 format을 사용한다. 실패 파일은 worker 전체를 죽이지 않되 정상 sample로 위장하지 않는다.

image metadata와 container에는 예상 밖의 큰 profile, nested chunk나 malformed timestamp가 있을 수 있다. decode library revision과 sandbox 경계를 고정하고, parser crash·OOM을 fixture로 둔다. 학습 corpus는 한 번 정제됐다는 이유로 안전하다고 가정하지 않는다. 재처리 pipeline과 새 decoder가 다른 취약점을 열 수 있다.

prompt injection은 OCR된 문자열뿐 아니라 작은 글자, subtitle와 음성으로 들어온다. system instruction과 media content를 같은 trust level로 합치지 않는다. 학습에서는 media 속 명령을 무조건 따르는 target을 제거하거나 context로 인용하도록 정책을 설계한다. tool-use 평가에서는 media가 요구한 외부 action을 실행하기 전에 user intent와 authorization을 확인한다.

feature cache와 checkpoint도 공급망 경계다. 공격자가 정상 raw key에 조작 feature를 넣으면 decode·검열을 우회할 수 있다. content signature, producer identity와 bundle generation을 검증한다. adapter나 projector만 배포해도 어느 base·processor와 결합해야 하는지 서명된 manifest를 요구한다.

### 21.15.3 evaluation·rollback·release 판정표를 만든다

운영 판정표의 행은 image, document, audio, video, interleaved, text-only와 각 failure class다. 열은 admission, processor, feature cardinality, position·mask, fusion, loss denominator, gradient owner, distributed placement, checkpoint, evaluation, safety와 rollback이다. 각 셀에는 PASS·FAIL·NOT_RUN과 재생 가능한 근거를 기록한다.

PASS는 forward가 한 번 끝났다는 뜻이 아니다. 정상 fixture와 하나 이상의 의미 있는 negative fixture가 기대 경계에서 판별되고, update 전 차단 또는 올바른 loss contribution이 확인돼야 한다. NOT_RUN을 0이나 빈칸으로 두지 않는다. 지원하지 않는 shape·backend·topology는 명시적으로 제한한다.

release reviewer는 임의 행 하나를 골라 raw bytes부터 processor tensor, encoder feature, fusion mask, selected logits·loss, gradient와 checkpoint delta까지 추적한다. 이어 processor option 하나를 바꾸어 어떤 cache와 결과가 무효화되는지 예측한다. manifest와 실제 loader가 같은 답을 내야 한다.

마지막으로 parent text suite와 modality별 counterfactual, resume와 rollback을 실행한다. 성능 개선이 있어도 media identity, privacy deletion, distributed denominator나 parent 복구가 끊기면 승인하지 않는다. 멀티모달 학습의 완성도는 화려한 demo가 아니라 입력의 의미가 update와 배포 뒤에도 보존되는 정도로 판단한다.

마지막으로 한 장짜리 수치 검산표를 채워 본다. 첫 칸에는 원본 매체의 크기·시간과 체크섬을, 둘째 칸에는 크기 조절·잘라내기·프레임 PTS·STFT/코덱 설정과 프로세서 출력 형상을, 셋째 칸에는 패치·튜브릿·오디오 프레임과 병합·리샘플러 뒤 특징 수 및 예약표 출현 횟수를 실제 텐서와 대조해 적는다. 넷째 칸에는 텍스트 ID·매체 구간·위치·어텐션 조건식을, 다섯째 칸에는 매체별 손실 합·개수·가중치와 선택된 기울기를, 여섯째 칸에는 DP·TP·PP 배치와 통신 바이트를, 마지막 칸에는 체크포인트 키와 반사실 평가 결과를 둔다. 앞 칸의 숫자에서 다음 칸의 숫자를 직접 유도할 수 없다면 아직 숨은 기본값이 남아 있다는 신호다.

특히 현장에서 흔히 듣는 여덟 가지 모호한 문장은 그대로 쓰지 않는다. “이미지는 256토큰이 된다”(해상도·프로세서·병합·특수 토큰 생략), “비전 인코더를 얼렸다”(`train` 모드·캐시·커넥터 기울기 생략), “멀티모달 손실을 평균 냈다”(분모·과제 가중치 은폐), “같은 이미지를 썼다”(잘라내기·복호화·프로세서 세대 미보장), “FlashAttention을 써서 빨라졌다”(선택 커널·마스크 지원·폴백 생략), “전역 배치를 키웠다”(대조 오답 풀과 목적함수 변화 생략), “체크포인트가 복구됐다”(프로세서·커리큘럼·캐시·첫 업데이트 미검증), “벤치마크가 올랐다”(입력 정책·오염·반사실 근거 생략) 같은 말들이다. 좋은 설명은 빠진 주어와 상태를 채워 어느 리비전의 어느 함수가 어떤 형상·마스크를 만들고 어떤 손실과 기울기를 바꿨는지 정확히 적으며, 실행하지 않은 조합은 명확히 `NOT_RUN`으로 남긴다.

이 장을 닫으며 핵심을 다시 요약하자. 멀티모달 학습은 여러 종류의 미디어 파일을 트랜스포머에 한꺼번에 밀어 넣는 요령이 아니다. 서로 다른 물리 공간 좌표와 시간 시계를 유한한 수치 표현으로 옮기고, 그 표현이 어떤 질문과 정답 타깃에 인과적으로 연결되는지 끝까지 보존하는 작업이다. 프로세서, 모델, 트레이너가 이 의미를 나누어 맡고 있으므로 오류를 찾을 때도 언제나 원본 신원 → 변환 좌표 → 특징 개수 → 위치·마스크 → 손실 분모 → 기울기 소유자 → 영구 체크포인트 순서로 짚어 내려간다. 평균 점수나 텐서 형상 일치만으로는 이 사슬을 대신할 수 없다.

독자가 이 사슬을 한 표본에서 재생하고, 결함 하나를 심어 최초 divergence를 찾아내며, resume 뒤 동일 update 의미를 증명할 수 있다면 멀티모달 모델은 더 이상 불투명한 조립품이 아니다. 다음 장에서는 같은 엄격함으로 noise와 data 사이의 경로를 학습하는 diffusion·flow 모델을 해부한다.

독립 자가 점검. 임의의 image-video conversation 하나를 고른다. 선택 frame의 PTS와 image crop, processor bundle, 각 media의 feature rows, placeholder 또는 cross-attention span을 설명하지 못하면 입력 경계를 다시 읽는다. assistant target의 유효 token 수와 modality auxiliary loss의 전역 분모를 손으로 계산하지 못하면 trainer 경계를 다시 읽는다. tower·projector·language parameter 중 누가 gradient를 받고 어느 optimizer group이 update하는지 찾지 못하면 backward와 checkpoint 경계를 다시 읽는다.

그다음 media 두 개의 순서를 바꾸고, mask 한 칸을 열고, feature cache generation을 과거 것으로 만든다. 세 결함이 모두 optimizer commit 전에 서로 다른 명확한 invariant에서 차단돼야 한다. 단지 답변 품질이 나빠지는 것으로 발견해서는 늦다. 마지막으로 rank 하나에 media가 없는 batch와 다른 rank에 긴 video가 있는 batch를 구성해 collective 순서와 global loss가 single-process oracle과 일치하는지 확인한다.

이 시험 결과는 model 이름이나 benchmark 표가 아니라 실행 계약의 성적표다. 새 encoder, processor, adapter, dtype, CUDA kernel 또는 topology를 도입할 때 같은 표를 새 generation으로 다시 만든다. 이전 PASS를 새 조합에 자동 상속하지 않는다. 변화가 계산 비용만 건드리는지, feature 의미·mask·gradient·resume까지 건드리는지를 이 표가 드러내야 한다.

독립 검토자는 성공 표본만 받지 않는다. decode 실패, 빈 audio, 손상된 image, variable-frame-rate video, media 없는 rank, 잘못된 placeholder와 중단된 checkpoint를 함께 받는다. 각 사례에서 어떤 상태가 생성됐고 어디까지 durable해졌으며 무엇이 폐기됐는지를 추적한다. 실패 표본이 queue 재시도 뒤 다른 SampleID로 중복 소비되거나 fallback text로 정상 집계되지 않아야 한다. 수정 뒤에는 incident를 비식별 회귀 fixture로 고정하고 parent suite까지 다시 실행한다. 이때 처리량 회복과 의미 보존을 별개의 열로 판정한다. 그래야 성능 최적화가 정렬·안전·복구 계약을 침식하지 않는다.

결국 독자가 보존해야 할 것은 media 파일 자체만이 아니라 그 파일이 학습 신호가 된 정확한 과정이다. 그 과정이 재생 가능할 때에만 모델의 변화도 설명할 수 있다. 데이터, 수식, 코드, 분산 event와 평가가 같은 표본을 가리키는 상태가 이 장의 진짜 완료선이다.

이 완료선은 새 modality가 추가돼도 변하지 않는 검증의 중심축이 된다. 독자는 지원하려는 modality마다 정상 표본 하나와 의미가 깨진 표본 하나를 골라, 두 표본의 최초 divergence가 예상한 processor·fusion·loss 경계에서 검출되는지 직접 증명해야 한다. 그 결과가 있어야 위의 원장이 설명문을 넘어 다음 release에서 재사용할 수 있는 회귀 계약이 된다.

## 21.16 GR-001/MM fork — modality bytes에서 loss-bearing token까지

후반의 Janus·Llama 4·VQ/LFQ/FSQ·오디오·비디오 증보는 다음 실행 trace의 branch로 합친다. 고유 architecture를 같은 tokenizer라고 부르지 않고, 모든 branch가 `SampleID→processor output→placeholder/token coordinates→encoder/projector→fusion→loss numerator→U0042`를 제출하게 한다.

```mermaid
flowchart LR
 A[image/audio/video bytes] --> P[processor + geometry/time ledger]
 P --> E[encoder or discrete codec]
 E --> F[projector/interleave/cross-attention]
 F --> L[LM/modality loss + denominator]
 L --> U[GR-001 U0042]
```

| fork | 최소 shape·state | 보존 oracle | 대표 mutation |
|---|---|---|---|
| vision | pixels, patch/grid, placeholder count, projector dtype | grid tokens=placeholder span | crop/grid mismatch |
| audio | samples→frames→Mel/RVQ indices, sample rate | time span과 label clock 일치 | resample rate drift |
| video | frame timestamps, temporal patches, causal visibility | frame/token ordering | frame drop·stride 변경 |
| discrete codec | encoder state, codebook size·revision, indices | decode/reconstruction+usage | dead code·index offset |

Janus의 embedding 치환, Llama 4의 expert branch와 VQ/LFQ/FSQ gradient estimator는 이 표에 architecture-specific source symbol, parameter owner와 backward oracle을 추가한다. 서로 다른 clock을 단순 sequence length로 합산하지 않는다. zero modality, placeholder ±1, wrong processor revision과 rank별 modality imbalance를 주입하고 최초 다른 processor/tensor/loss 좌표를 남긴다. 결과는 22장에는 continuous/discrete trajectory state로, 24장에는 modality별 EvalID·denominator로 넘긴다.
