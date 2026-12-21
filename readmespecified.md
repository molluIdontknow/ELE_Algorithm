# ELE_Algorithm — 모델 및 모듈 상세 설명

ELEcourse FPGA-BMS 알고리즘팀의 SOH(State of Health) 추정 및 검증 파이프라인을 발표 자료에서 설명하기 위한 기술 문서입니다. 저장소의 기본 사용법과 파일 목록은 [README.md](README.md)를 참고합니다.

## 1. 프로젝트 목적과 전체 처리 과정

알고리즘팀의 목적은 배터리의 충·방전 및 DCIR(Direct Current Internal Resistance) 측정 데이터에서 추출한 Feature를 입력으로 사용하여 SOH를 추정하는 모델을 개발하고, 양자화 전후의 성능과 펌웨어팀 실측 데이터에 대한 모델의 적용 가능성을 검증하는 것입니다.

RPT(Reference Performance Test)의 실측 방전 용량은 모델의 **정답 Label**을 만드는 데 사용합니다. 추론 시에는 실측 용량이나 정답 SOH를 입력하지 않고 5개의 전압·시간·저항 Feature만 사용합니다.

~~~mermaid
flowchart TD
    A[RPT 원본 데이터에서 Feature 추출] --> B[ELEcourse.csv]
    B --> C["01_Train_MLP: 배터리 ID 기준 분할 및 FP32 학습"]
    C --> D["soh_mlp_fp32.pt"]
    D --> E["02_Quantize_INT8: 학습 데이터 기반 PTQ"]
    B --> E
    E --> F["soh_mlp_int8.npz"]
    G[펌웨어 실측 데이터 ZIP] --> H["convert_external_features: CSV 변환"]
    H --> I["03_External_Test: FP32 / INT8 추론 및 검증"]
    D --> I
    F --> I
    I --> J["실측 SOH 비교 및 범위 초과 진단"]
~~~

| 단계 | 사용 모듈 | 입력 | 출력 |
| --- | --- | --- | --- |
| 학습 | soh_training.py | ELEcourse.csv | FP32 모델, 내부 검증 결과 |
| 양자화 | soh_quantization.py | FP32 모델, 원래 학습 데이터 | INT8 파라미터, 성능 비교 및 FPGA 대조용 테스트 벡터 |
| 외부 데이터 변환 | convert_external_features.py | 펌웨어 측정 ZIP | 학습 Feature 형식의 외부 CSV |
| 외부 검증 | predict_external.py | 외부 CSV, 저장된 FP32/INT8 모델 | SOH 추론값, 오차 및 입력 범위 진단 |

## 2. Feature와 Label 정의

학습 데이터는 25°C 조건의 배터리 24개, 총 141개의 RPT 샘플로 구성됩니다.

| 번호 | 모델 입력 Feature | 단위 | 측정 및 사용 목적 |
| --- | --- | --- | --- |
| x₁ | cc_mean_voltage_0p6A | V | 0.6 A 정전류(CC) 충전 구간의 평균 전압. 충전 전압 곡선의 변화와 분극 특성을 반영하는 지표입니다. |
| x₂ | dcirohm | Ω | SOC 50%에서 3 A 방전 펄스의 8, 9, 10초 DCIR 평균. 비교적 긴 펄스 구간에서 발생하는 전압 변화를 전류 변화량으로 나눈 저항 지표입니다. |
| x₃ | soc50_3A_r1s | Ω | 같은 조건의 펄스 시작 후 1초 DCIR. 초기 전압 응답 특성을 반영하며 8~10초 DCIR과 함께 시간에 따른 저항 응답 정보를 제공합니다. |
| x₄ | deltat023840 | s | 0.6 A 정전류 충전 시 3.8 V에서 4.0 V까지 걸리는 시간. 같은 전류에서 해당 전압 구간을 통과하는 데 필요한 충전량과 관련됩니다. |
| x₅ | dt02d_4038 | s | 0.6 A 정전류 방전 시 4.0 V에서 3.8 V까지 걸리는 시간. 동일 전류에서 해당 전압 범위의 방전 응답과 관련됩니다. |

DCIR의 기본적인 계산 원리는 펄스 전후 전압 및 전류 변화량을 이용하는 것입니다.

$$
R(t)=\frac{\Delta V(t)}{\Delta I(t)}
$$

방전 시에는 전압 강하량과 전류 증가량의 크기를 사용합니다. 저항은 SOC, 온도, 펄스 지속시간 및 측정 위치에 따라 달라지므로 동일한 정의와 측정 조건을 맞추는 것이 중요합니다.

일반적인 정전류 구간에서 이동한 전하량은 다음 관계를 가집니다.

$$
\Delta Q[\mathrm{Ah}] = \frac{I[\mathrm{A}]\cdot\Delta t[\mathrm{s}]}{3600}
$$

따라서 전압 구간별 통과 시간은 충·방전 전압 곡선 변화에 대한 정보를 제공합니다. 다만 Feature 각각이 SOH와 항상 단조 관계를 가진다고 가정하지 않으며, MLP가 여러 Feature의 결합된 관계를 학습하도록 설계했습니다.

### 정답 SOH

공개 RPT 학습용 데이터의 SOH는 각 배터리의 첫 RPT에서 측정한 두 번째 0.6 A 방전 용량을 기준으로 계산합니다.

$$
\mathrm{SOH}_{i,k}=\frac{Q_{i,k}}{Q_{i,\mathrm{first}}}\times100
$$

- $Q_{i,k}$: 배터리 i의 현재 RPT 방전 용량
- $Q_{i,\mathrm{first}}$: 같은 배터리의 첫 RPT 방전 용량

cell_global_id는 데이터 분할에만 사용하는 그룹 식별자입니다. soh_label_pct는 학습 및 검증의 정답이며, 두 컬럼 모두 모델 입력에 포함되지 않습니다. 최초 측정 용량 기준 SOH는 정격 용량 기준 SOH와 구별해야 합니다.

## 3. FP32 MLP 학습 — soh_training.py

관련 노트북: [01_Train_MLP.ipynb](01_Train_MLP.ipynb)  
구현 모듈: [soh_training.py](soh_training.py), [predict_external.py](predict_external.py)의 SOHMLP

### 3.1. MLP 아키텍처

MLP(Multi-Layer Perceptron)는 각 Feature의 단일 효과뿐만 아니라 Feature 간의 비선형적인 관계를 학습할 수 있는 Fully Connected 신경망입니다.

~~~mermaid
flowchart LR
    A["입력<br/>5 Features"] --> B["Linear 5 → 16<br/>ReLU"]
    B --> C["Linear 16 → 8<br/>ReLU"]
    C --> D["Linear 8 → 1<br/>SOH (%)"]
~~~

| Layer | 입력 차원 | 출력 차원 | Weight 개수 | Bias 개수 | Activation |
| --- | ---: | ---: | ---: | ---: | --- |
| Linear 1 | 5 | 16 | 80 | 16 | ReLU |
| Linear 2 | 16 | 8 | 128 | 8 | ReLU |
| Linear 3 | 8 | 1 | 8 | 1 | 없음 |
| 합계 | — | — | 216 | 25 | 총 241개 |

각 Layer의 Forward Propagation은 다음과 같습니다.

$$
h_1=\operatorname{ReLU}(W_1x+b_1)
$$

$$
h_2=\operatorname{ReLU}(W_2h_1+b_2)
$$

$$
\widehat{\mathrm{SOH}}=W_3h_2+b_3
$$

ReLU는 $\max(0,z)$를 적용하여 비선형성을 부여합니다. 최종 Layer는 연속적인 SOH 값을 추정하는 회귀 문제이므로 별도의 활성화 함수를 적용하지 않습니다. 현재 구현은 출력 SOH를 0~100%로 강제로 제한하지 않으며, 외부 데이터에서 발생하는 외삽 결과도 그대로 확인합니다.

**모델 선정 이유:** 입력 Feature가 5개의 수치형 값으로 구성되어 있고 시계열 원본을 직접 입력하는 문제가 아니므로, 복잡한 시계열 모델 대신 소형 MLP를 사용했습니다. 241개의 작은 학습 파라미터와 단순한 행렬 곱 구조는 FPGA 정수 연산 구현을 검토하기에도 적합합니다. 이는 구조 선택의 근거이며, 다른 모델 대비 우월성을 별도로 입증하는 실험 결과는 아닙니다.

### 3.2. 배터리 ID 기반 데이터 분할

같은 배터리에서 여러 번 측정한 RPT 데이터는 서로 상관성이 높습니다. 무작위로 행 단위 분할을 수행하면 같은 배터리의 일부 RPT가 학습과 평가에 동시에 포함되어 성능이 과대평가될 수 있습니다.

현재 메인 파이프라인에서는 Cross Validation 대신 GroupShuffleSplit을 사용하여 서로 다른 배터리 ID를 기준으로 단일 Train / Validation / Test 세트를 구성합니다.

| 구분 | 배터리 수 | RPT 샘플 수 | 역할 |
| --- | ---: | ---: | --- |
| Train | 16 | 93 | Scaler 적합, 모델 가중치 학습, 양자화 Calibration |
| Validation | 4 | 22 | Early Stopping, 최적 가중치 선택, Feature Importance |
| Internal Test | 4 | 26 | 최종 FP32 및 INT8 모델 성능 비교 |
| 합계 | 24 | 141 | — |

위 수치는 공개된 데이터셋과 기본 seed 42 설정을 실행한 결과입니다. 목표 분할 비율은 약 70:15:15이며, 배터리 단위 분할이므로 실제 비율은 정확히 일치하지 않을 수 있습니다. 펌웨어 실측 데이터는 위 세 집합에 포함되지 않습니다.

### 3.3. Feature Scaling

전압(V), 저항(Ω), 시간(s)은 서로 값의 범위와 단위가 다릅니다. 따라서 학습 시 StandardScaler를 적용해 각 Feature를 표준화합니다.

$$
x'_{ij}=\frac{x_{ij}-\mu_{j,\mathrm{train}}}{\sigma_{j,\mathrm{train}}}
$$

평균과 표준편차는 Train Set에서만 계산하고, Validation / Internal Test / External Test에서는 기존 평균과 스케일을 재사용합니다. 외부 데이터에 StandardScaler를 새로 적합하지 않습니다.

### 3.4. 학습 과정과 Hyperparameter

1. Train Set에서 Mini-batch를 생성합니다.
2. MLP의 순전파로 SOH 예측값을 계산합니다.
3. 실제 SOH와 예측 SOH 사이의 MSE를 계산합니다.
4. Backpropagation으로 가중치의 Gradient를 계산하고 Adam으로 가중치를 갱신합니다.
5. Epoch마다 Validation Loss를 측정하고 가장 좋은 모델 상태를 저장합니다.
6. Early Stopping 후 가장 낮은 Validation Loss에 해당하는 가중치를 복원합니다.

$$
L_{\mathrm{MSE}}=\frac{1}{N}\sum_{i=1}^{N}(y_i-\widehat{y}_i)^2
$$

| 설정 | 값 | 역할 |
| --- | --- | --- |
| Batch size | 5 | 한 번의 parameter update에 사용하는 표본 수 |
| Maximum epochs | 2,000 | 최대 학습 횟수 |
| Optimizer | Adam | Gradient 기반 가중치 갱신 |
| Initial learning rate | 0.001 | 초기 가중치 갱신 크기 |
| Weight decay | 0.0001 | 가중치 크기에 대한 정규화 |
| Gradient clipping | Max norm 5.0 | 과도하게 큰 Gradient 제한 |
| LR scheduler | ReduceLROnPlateau | Validation Loss 개선이 정체되면 LR을 감소 |
| Scheduler factor / patience | 0.5 / 15 | 학습률 감소 비율 및 정체 조건 |
| Minimum learning rate | 0.000001 | 학습률 하한 |
| Early Stopping | 최소 100 epochs, patience 60 | 과적합 및 불필요한 추가 학습 방지 |
| Random seed | 42 | 데이터 분할 및 난수 설정 재현 |

학습률이 감소하면 Early Stopping의 patience counter를 초기화하여 낮아진 학습률에서 다시 학습할 기회를 제공합니다. 또한 최종 Linear Layer의 초기 Bias를 Train SOH 평균으로 설정하여 출력이 평균적인 SOH 수준에서 시작하도록 유도합니다.

### 3.5. 주요 함수와 산출물

| 함수 | 상세 역할 |
| --- | --- |
| TrainingConfig | 학습 및 검증 설정값을 한곳에서 관리합니다. |
| prepare_data() | 입력 컬럼·결측값을 검증하고 배터리 ID를 기준으로 서로 겹치지 않는 세 집합을 분리합니다. |
| train_model() | StandardScaler 적합, 모델 생성, MSE 학습, Adam 업데이트, LR scheduler 및 Early Stopping을 수행합니다. |
| save_checkpoint() | 최적 모델 가중치, Feature 순서, Scaler 평균·스케일, 학습 범위, 분할 ID, 학습 CSV의 SHA-256 fingerprint와 모델 ID를 .pt에 저장합니다. |
| show_diagnostics() | 내부 Test의 MSE·MAE·R²·오차 분포, 실제값 대비 예측값, Loss Curve, 잔차 및 Feature Importance를 시각화합니다. |

Permutation Feature Importance는 **Validation Set**에서 특정 Feature 하나의 값을 무작위로 섞은 후 MSE의 증가량을 측정하는 방식입니다. 각 Feature에 대해 기본 30회 반복한 증가량의 평균 및 표준편차를 계산합니다. 이는 현재 모델이 어떤 Feature에 의존하는지를 보여주는 진단이며, 물리적 인과관계를 입증하지는 않습니다.

## 4. INT8 양자화 — soh_quantization.py

관련 노트북: [02_Quantize_INT8.ipynb](02_Quantize_INT8.ipynb)  
구현 모듈: [soh_quantization.py](soh_quantization.py), [predict_external.py](predict_external.py)의 정수 연산 함수

### 4.1. PTQ를 사용하는 이유

FP32 가중치는 32bit 실수로 표현되어 모델의 저장 공간이 크고, FPGA에서 실수 연산 구현은 정수 연산에 비해 비용이 더 들 수 있습니다. 이를 줄이기 위해 학습된 FP32 모델을 정수 기반 표현으로 변환합니다.

현재 메인 모델은 **Static INT8 Post-Training Quantization(PTQ)**을 사용합니다. FP32 학습을 완료한 뒤 가중치와 Activation의 Scale을 결정하므로, 새로운 가중치 학습이나 Backpropagation을 수행하지 않습니다. 학습 데이터의 순전파로 Activation 범위를 측정하는 Calibration 단계가 필요합니다.

| 항목 | FP32 | INT8 PTQ |
| --- | --- | --- |
| 입력 Feature (표준화 이후) | FP32 | signed INT8 |
| Weight | FP32 | signed INT8 |
| Hidden Activation | FP32 | INT8, ReLU 이후 0~127 |
| Bias | FP32 | INT32 |
| Accumulator | FP32 | INT32 범위 검증 |
| 최종 출력 | SOH 실수값 | 정수 누산 결과를 SOH 실수값으로 복원 |

이 구현은 대칭형, 레이어별(per-tensor) Scale을 사용하는 PTQ입니다. INT8 표현 범위는 -127~127이며 Zero Point는 0입니다. Python 참조 코드에서는 안전한 Overflow 검사를 위해 INT64 중간 연산을 사용한 후 INT32 누산 범위에 해당하는지 검증합니다.

### 4.2. Scale 계산과 Quantization

먼저 각 레이어의 Weight 및 Calibration 입력·Activation에서 최대 절댓값을 측정하여 Scale을 계산합니다.

$$
s=\frac{\max(|v|)}{127}
$$

실수 값은 다음 방식으로 정수에 대응시킵니다.

$$
q=\operatorname{clip}\left(\operatorname{round}\left(\frac{v}{s}\right),-127,127\right)
$$

복원된 값은 $v\approx s q$입니다. 예를 들어 Scale이 0.01이고 실수 가중치가 0.1234라면 정수 값은 12이며, 복원값은 0.12입니다. 이 과정에서 반올림에 의한 양자화 오차가 발생합니다.

Calibration 범위는 .pt 파일에 저장된 원래 Train ID를 복원한 다음 Train 데이터만 사용하여 결정합니다. Validation, Internal Test, External Test 데이터를 Calibration에 사용하면 평가가 오염될 수 있으므로 제외합니다.

### 4.3. Bias 양자화 및 정수 누산

입력 Scale을 $s_x$, 가중치 Scale을 $s_w$라고 하면 실수 Bias는 입력·가중치 Scale의 곱을 기준으로 INT32로 변환합니다.

$$
q_b=\operatorname{round}\left(\frac{b}{s_x s_w}\right)
$$

이후 각 출력 뉴런에서 INT8 입력과 INT8 가중치를 곱하고 INT32 범위의 Bias를 더합니다.

$$
a_j=\sum_i q_{x,i}q_{w,ji}+q_{b,j}
$$

실수 Layer 출력은 $a_j s_xs_w$에 대응합니다. 구현은 각 Layer에 대해 최대 가능한 누산값이 INT32 범위를 넘지 않는지 검사하고, 실제 추론 중에도 Overflow 검사를 수행합니다.

### 4.4. Requantization과 ReLU

앞 Layer의 누산 결과를 다음 Layer의 INT8 입력으로 넘기기 위해 출력 Scale $s_h$로 다시 변환합니다.

$$
q_h=\operatorname{clip}\left(\operatorname{round}
\left(\max(0,a)\frac{s_xs_w}{s_h}\right),0,127\right)
$$

FPGA 구현을 고려해 실수 Scale 비율은 다음 정수 multiplier와 shift로 근사합니다.

$$
\frac{s_xs_w}{s_h}\approx\frac{M}{2^r}
$$

즉, 정수 곱셈과 Right Shift를 통해 Activation을 다시 INT8로 표현합니다. 두 은닉층에서 ReLU·Requantization을 수행하고 마지막 Layer는 SOH 값을 복원하기 위한 Dequantization을 수행합니다.

~~~mermaid
flowchart LR
    A["INT8 입력"] --> B["INT8 Weight<br/>+ INT32 Bias"]
    B --> C["INT32 누산"]
    C --> D["ReLU + 정수<br/>Requantization"]
    D --> E["다음 Layer의<br/>INT8 입력"]
~~~

### 4.5. 양자화 효과와 산출물

| Parameter | FP32 저장량 | INT8 PTQ 저장량 |
| --- | ---: | ---: |
| Weight 216개 | 864 bytes | 216 bytes |
| Bias 25개 | 100 bytes | 100 bytes |
| 합계 | 964 bytes | 316 bytes |

Weight와 Bias만 계산하면 파라미터 저장 공간이 약 **3.05배 압축(67.2% 감소)**됩니다. 실제 .pt, .npz 파일 크기나 FPGA 자원 사용량은 Scale, 메타데이터, 버퍼 및 하드웨어 구현 비용까지 포함하므로 이 값과 동일하지 않습니다.

| 함수 | 상세 역할 |
| --- | --- |
| load_quantization_data() | FP32 체크포인트를 불러와 모델 구조, 원래 분할 ID, Feature 순서, 입력 CSV fingerprint를 검사합니다. |
| get_scale() / calibrate_int8_mlp() | Weight 및 Train Activation의 최대 절댓값을 이용해 레이어별 Scale을 추출합니다. |
| quantize_bias_int32() | Bias를 입력 Scale과 Weight Scale의 곱을 기준으로 INT32로 변환하며 범위를 확인합니다. |
| fixed_point_multiplier() | Scale 비율을 정수 multiplier와 shift로 근사합니다. |
| quantize() | Calibration을 수행한 뒤 동일한 내부 Test Set에서 INT8 추론을 실행합니다. |
| compare_models() | FP32와 INT8의 MSE, MAE, R², MAPE, 파라미터 크기, 예측 차이 및 그래프를 비교합니다. |
| export_int8() | .npz에 INT8 Weight, INT32 Bias, Scale, multiplier, shift, Feature 순서와 모델 ID를 저장하고, 내부 Test의 정수 입력 벡터 및 예측 결과를 CSV로 생성합니다. |

현재 메인 파이프라인은 Python에서의 정수 추론 참조 구현 및 파라미터 생성까지 수행합니다. 실제 FPGA RTL의 기능 일치, 자원 사용량, 추론 지연시간은 별도의 하드웨어 검증으로 확인해야 합니다.

## 5. 외부 데이터 변환 — convert_external_features.py

관련 노트북: [03_External_Test.ipynb](03_External_Test.ipynb)  
구현 모듈: [convert_external_features.py](convert_external_features.py)

펌웨어팀 측정 결과의 ZIP에는 원본 충·방전 로그와 Feature 요약이 포함되어 있습니다. 현재 변환 모듈은 원본 로그를 다시 계산하는 것이 아니라 ZIP 내부의 **features_summary.csv**를 읽어 학습 데이터와 호환되는 스키마로 변환합니다.

### 5.1. 처리 순서

1. ZIP 내부에서 Feature 요약 파일을 찾습니다.
2. cell_id, RPT, basis 및 필수 Feature가 존재하는지 점검합니다.
3. 동일 셀·RPT에 대한 PACK+ 측정값과 경로저항 보정 셀 추정값 중 하나만 선택합니다. 기본 설정은 보정 셀 기준입니다.
4. 펌웨어 Feature명을 ELEcourse 학습 컬럼명에 대응시킵니다.
5. DCIR의 단위를 mΩ에서 Ω으로 변환합니다.
6. Feature의 유효성 및 중복 RPT를 확인하고 외부 CSV를 출력합니다.

| 펌웨어 요약 Feature | ELEcourse 입력명 | 단위 변환 |
| --- | --- | --- |
| f1_avgV_chg_CC_0p6A_V | cc_mean_voltage_0p6A | V 유지 |
| f2_DCIR_10s_SOC50_3A_mOhm | dcirohm | mΩ ÷ 1,000 → Ω |
| f3_DCIR_1s_SOC50_3A_mOhm | soc50_3A_r1s | mΩ ÷ 1,000 → Ω |
| f4_chg_0p6A_3p8to4p0V_s | deltat023840 | s 유지 |
| f5_dsg_0p6A_4p0to3p8V_s | dt02d_4038 | s 유지 |

예를 들어 펌웨어의 보정 셀 DCIR이 48.4 mΩ이면, 모델 입력은 0.0484 Ω입니다. 단위 변환을 하지 않으면 학습 데이터와 값의 규모가 맞지 않습니다.

단, 펌웨어의 10초 DCIR과 학습 데이터의 8·9·10초 평균 DCIR은 엄밀하게 동일한 정의가 아니므로 수치 형식만 맞춘다고 실험 조건까지 일치하는 것은 아닙니다.

### 5.2. 주요 함수

| 함수 | 상세 역할 |
| --- | --- |
| convert_zip() | ZIP의 여러 Feature 요약을 읽고, 측정 기준 선택, 중복 확인, 컬럼 매핑 및 DCIR 단위 변환을 수행한 DataFrame을 반환합니다. |
| main() | 입력 ZIP, 출력 CSV, 측정 기준을 명령줄에서 받아 변환 결과를 파일로 저장합니다. |

외부에서 제공되는 SOH_rated_3p0Ah_pct는 참고용 Label로 저장하되 모델 입력에 포함하지 않습니다. 정답이 없는 경우에도 추론 자체는 실행할 수 있습니다.

## 6. 공통 모델 및 외부 검증 — predict_external.py

관련 노트북: [03_External_Test.ipynb](03_External_Test.ipynb)  
구현 모듈: [predict_external.py](predict_external.py)

외부 검증은 모델을 다시 학습하는 단계가 아닙니다. 이미 저장된 모델을 고정한 상태에서 실제 펌웨어 Feature를 입력하여 나온 SOH 추론값을 실측 기반 SOH와 비교하는 단계입니다.

### 6.1. 동작 과정

~~~mermaid
flowchart TD
    A["external_test.csv"] --> B["Feature 순서 확인<br/>입력 유효성 검사"]
    B --> C["학습 당시 StandardScaler 복원"]
    D["soh_mlp_fp32.pt"] --> C
    C --> E["FP32 MLP Forward"]
    C --> F["INT8 Quantization + Integer Forward"]
    G["soh_mlp_int8.npz"] --> F
    E --> H["실측 SOH와 비교"]
    F --> H
    H --> I["external_predictions.csv<br/>범위 초과·포화 진단"]
~~~

학습된 FP32 모델과 INT8 파라미터는 같은 모델 ID와 Feature 순서 및 Scaler를 사용해야 합니다. 다른 학습 실행에서 생성한 모델 파일을 혼용하지 못하도록 검사합니다.

| 함수 | 상세 역할 |
| --- | --- |
| SOHMLP / forward() | 5→16→8→1 공통 모델 구조와 FP32 순전파를 정의합니다. |
| standardize() | .pt에서 저장한 학습 평균·스케일을 이용해 외부 입력에 동일한 표준화를 적용합니다. |
| quantize_int8() | 표준화된 값을 Scale에 따라 INT8로 반올림 및 Clipping합니다. |
| requantize_relu() | 은닉층 누산 결과에 ReLU와 정수 multiplier·shift를 적용하여 다음 층 Activation을 만듭니다. |
| predict_int8() | 3개의 Linear Layer를 정수 곱셈·누산으로 계산하고 마지막 출력값을 SOH로 복원합니다. |
| load_quantized() | .npz의 양자화 파라미터를 로드하고 FP32 모델과 동일한 실행 결과·전처리인지 검사합니다. |
| report_metrics() | 실측 SOH가 제공된 경우 MSE, MAE, MAPE 및 계산 가능한 경우 R²를 계산합니다. |
| predict_external() | 외부 CSV 검증, FP32/INT8 추론, 범위 초과·입력 포화 경고, 오차 계산 및 결과 CSV 저장을 모두 수행합니다. |

### 6.2. 외부 입력 진단

- outside_train_range: 입력 Feature가 원래 Train Set의 Feature별 최솟값~최댓값을 벗어났는지 확인합니다.
- outside_train_features: 해당 범위를 벗어난 Feature의 목록입니다.
- int8_input_clipped: 표준화 및 양자화 과정에서 정수 표현 범위를 초과하여 Clipping된 입력이 있는지 확인합니다.
- int8_clipped_features: 포화된 Feature 목록입니다.
- fp32_int8_abs_difference: 같은 외부 입력에 대한 FP32와 INT8 결과의 절대 차이입니다.

학습 범위 초과 여부는 외삽 위험에 대한 진단이지 오차의 신뢰구간이나 정확도 보증은 아닙니다. 출력값을 강제 제한하지 않고 보존하는 이유는 이러한 외삽 문제를 숨기지 않기 위해서입니다.

## 7. 검증 결과 및 발표 시 해석

아래 수치는 저장소의 통합 패키지 및 기본 설정(seed 42)으로 실행한 검증 결과입니다. 새로운 학습 조건에서 항상 동일한 성능을 보장하지 않습니다.

### 7.1. 내부 Test Set (4개 배터리, 26개 RPT 샘플)

| 성능 지표 | FP32 | INT8 PTQ |
| --- | ---: | ---: |
| MSE (%p²) | 0.068144 | 0.066457 |
| MAE (%p) | 0.213255 | 0.207381 |
| R² | 0.998448 | 0.998486 |
| MAPE (%) | 0.247273 | 0.240685 |
| Weight + Bias 저장량 | 964 bytes | 316 bytes |

동일한 Internal Test Set에서 INT8 양자화 후에도 FP32와 유사한 성능을 보였습니다. 평균 FP32–INT8 예측 절대 차이는 약 0.0634 SOH %p였습니다. 이번 분할에서 INT8 지표가 소폭 개선되었지만, 양자화가 일반적으로 정확도를 높인다고 결론 내릴 수는 없습니다.

### 7.2. 펌웨어 Cell C RPT1 외부 검증

| 항목 | SOH 값 | 제공된 Label 대비 절대 차이 |
| --- | ---: | ---: |
| 펌웨어 제공 SOH (정격 용량 3.0 Ah 기준) | 93.10% | — |
| FP32 | 100.70% | 약 7.60%p |
| INT8 PTQ | 100.11% | 약 7.01%p |

외부 실측에서는 다음과 같은 문제가 발견되었습니다.

| Feature | 실제 FP32 학습 범위 | 외부 측정값 |
| --- | ---: | ---: |
| CC 평균 전압 | 3.75675~3.83136 V | 3.7552 V |
| DCIR 8~10초 평균 / 외부 10초 값 | 22.444~35.211 mΩ | 48.4 mΩ |
| DCIR 1초 | 16.661~26.832 mΩ | 40.4 mΩ |
| 충전 3.8→4.0 V 시간 | 3706.96~4180 s | 4230.5 s |

4개 Feature가 학습 범위를 벗어났으며, 두 DCIR 입력은 INT8 Calibration 범위도 초과하여 Clipping되었습니다. 따라서 외부 데이터에서 나타난 차이는 단순한 양자화 오차뿐 아니라 **측정 조건 및 Feature 분포 차이(Distribution Shift)**와 관련될 가능성이 있습니다.

특히 공개 RPT Label은 최초 측정 용량 대비 SOH인 반면, 현재 펌웨어 Label은 정격 용량 기준 SOH입니다. 두 수치는 같은 기준으로 계산된 Label이 아니므로 이 차이를 곧바로 모델의 확정 오차라고 해석하면 안 됩니다. 또한 외부 표본이 1개라 R²는 계산하기에 적합하지 않으며, 일반화 성능을 판단할 수 없습니다.

향후에는 동일한 SOH 기준 용량, SOC, 온도, 전압 측정 기준, DCIR 측정 시점 및 Feature 정의로 여러 셀의 RPT를 확보한 후 외부 검증을 수행해야 합니다.

## 8. 이전 실험 및 별도 FPGA 고정소수점 모델과의 차이

| 파일 | 모델 및 검증 방식 | 메인 파이프라인과의 차이 |
| --- | --- | --- |
| Eliopolis(MLP).ipynb | Input→64→16→4→1 MLP, Group 5-Fold CV | 이전 Feature 데이터셋과 더 큰 모델을 사용한 실험 |
| Eliopolis(MLP)_ipynb의_사본.ipynb | 5→16→8→1 MLP, Group 5-Fold CV | 동일한 ELEcourse.csv를 대상으로 하는 설명용 이전 실험 |
| ELEalgo_FPGA_quant.ipynb | 5→16→8→1 MLP, 고정소수점 PTQ 및 QAT | 별도의 60셀 서브피처 XLSX를 사용하고 고정소수점 규격에 맞춘 FPGA 실험 |

별도 FPGA 실험의 QAT(Quantization-Aware Training)는 Float 모델이 학습된 뒤 Fake Quantization을 순전파에 적용하여 양자화 오차가 반영된 상태로 가중치를 다시 학습합니다. 반올림처럼 미분하기 어려운 연산에는 STE(Straight-Through Estimator)를 적용하여 역전파를 근사합니다. 기본 고정소수점 규격은 Q3.4 Weight/Input 및 Q23.8 Bias/Output이며, Weight 소수부 7bit의 대안도 비교합니다. 해당 실험은 .mem Weight·Bias 파일과 golden_vectors.csv를 출력해 FPGA 테스트벤치 대조에 활용합니다.

반면 메인 모델은 레이어별 Scale을 Calibration으로 계산하는 Static INT8 PTQ이며, 재학습을 수행하지 않고 .npz 및 내부 Test 벡터를 생성합니다. 두 방식은 데이터셋의 Feature 정의와 양자화 규격이 다르므로 서로의 파라미터를 혼용할 수 없습니다.

## 9. 발표용 핵심 요약

- **데이터:** 배터리 24개, RPT 141개, 5개 수치형 Feature를 사용합니다. 배터리 ID 기준으로 Train / Validation / Internal Test를 분리하여 동일 셀의 데이터가 겹치지 않도록 합니다.
- **모델:** 5→16→8→1의 소형 MLP(241개 파라미터)로 Feature와 SOH의 비선형적인 관계를 학습합니다.
- **양자화:** 훈련 데이터만 Calibration에 사용하여 INT8 Weight·Activation, INT32 Bias·누산 및 정수 Requantization을 구현합니다. Weight/Bias 저장량은 964→316 bytes로 감소했습니다.
- **내부 검증:** 동일한 내부 Test Set 기준 FP32와 INT8 간 성능 차이가 작았습니다.
- **외부 검증:** 펌웨어 실측 Feature를 저장된 모델에 입력하고 SOH Label과 비교합니다. 현재는 DCIR 분포, 측정 조건 및 SOH 기준 차이로 인한 외삽 문제가 발견되어 추가 데이터 검증이 필요합니다.
- **FPGA 연계:** 저장된 양자화 파라미터와 정수 Test Vector로 소프트웨어 참조 연산을 제공하며, 실제 하드웨어에서의 일치 여부는 추가 검증 대상입니다.
