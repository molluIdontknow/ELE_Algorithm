# ELE_Algorithm

ELEcourse FPGA-BMS 프로젝트 알고리즘팀의 배터리 SOH(State of Health) 모델 학습, 양자화 및 검증 코드입니다.

현재 메인 파이프라인에서는 RPT 데이터에서 추출한 5개 Feature를 사용하여 MLP(5 → 16 → 8 → 1)를 학습합니다. 학습된 FP32 모델을 INT8로 양자화하고, 펌웨어팀의 실측 데이터를 통해 두 모델의 외부 검증을 수행합니다.

## 1. 실행용 노트북 (메인 파이프라인)

| 파일 | 설명 |
| --- | --- |
| [`01_Train_MLP.ipynb`](01_Train_MLP.ipynb) | `ELEcourse.csv`를 배터리 ID 기준으로 Train / Validation / Test로 분할하고 MLP를 학습합니다. 내부 테스트 성능, Feature Importance 및 학습 그래프를 확인하고 FP32 모델을 `soh_mlp_fp32.pt`로 저장합니다. |
| [`02_Quantize_INT8.ipynb`](02_Quantize_INT8.ipynb) | 저장된 FP32 모델을 불러와 학습 데이터만 사용하여 Static INT8 PTQ(Post-Training Quantization)를 수행합니다. 동일한 내부 Test Set에서 FP32와 INT8 성능을 비교하고 양자화 파라미터를 `soh_mlp_int8.npz`로 저장합니다. |
| [`03_External_Test.ipynb`](03_External_Test.ipynb) | 펌웨어팀의 RPT 측정 결과를 학습 CSV 형식으로 변환하고, 저장된 FP32/INT8 모델의 SOH 출력값을 실측 SOH와 비교합니다. 외부 데이터는 학습이나 양자화 보정에 사용하지 않습니다. |

## 2. Python 모듈

| 파일 | 설명 |
| --- | --- |
| [`soh_training.py`](soh_training.py) | 데이터 전처리, 배터리 ID 기반 분할, MLP 학습, Early Stopping, 모델 저장 및 성능 시각화를 담당합니다. |
| [`soh_quantization.py`](soh_quantization.py) | 학습된 모델의 INT8 가중치·활성값, INT32 Bias 및 정수 Requantization 파라미터를 계산합니다. FP32/INT8 성능 비교와 FPGA 대조용 테스트 벡터를 생성합니다. |
| [`convert_external_features.py`](convert_external_features.py) | 펌웨어 ZIP의 `features_summary.csv`를 `ELEcourse.csv`와 동일한 컬럼 형식으로 변환합니다. DCIR 단위를 mΩ에서 Ω으로 변환하며, 기본적으로 경로저항을 보정한 셀 기준값을 사용합니다. |
| [`predict_external.py`](predict_external.py) | 공통 MLP 모델 구조 및 정수 추론 함수, 저장된 모델과 학습 시 StandardScaler 복원, 외부 데이터 추론·오차 계산을 담당합니다. 학습 범위 초과 및 INT8 입력 포화 여부도 확인합니다. |

세 노트북은 위의 모듈을 import하여 실행하므로, 모든 Python 파일을 동일한 작업 디렉터리에 두어야 합니다.

## 3. 데이터 및 배포 파일

| 파일 | 설명 |
| --- | --- |
| [`ELEcourse.csv`](ELEcourse.csv) | 25°C RPT 데이터의 배터리 24개(141개 RPT 샘플)에서 추출한 Feature 5개와 배터리 ID, SOH Label을 포함한 학습용 데이터셋입니다. |
| [`SOH_features_cellC_RPT1.zip`](SOH_features_cellC_RPT1.zip) | 펌웨어팀의 Cell C RPT 1회 실측 데이터입니다. Feature 요약, DCIR 펄스 상세 기록 및 충·방전 원본 데이터를 포함합니다. PACK+ 기준과 보정된 셀 기준은 같은 RPT의 두 표현입니다. |
| [`찐최종.zip`](%EC%B0%90%EC%B5%9C%EC%A2%85.zip) | 메인 파이프라인의 노트북 3개, Python 모듈, 데이터셋, 학습된 FP32 모델 및 INT8 파라미터, 외부 검증 결과와 실행 안내를 포함한 통합 패키지입니다. |

### 학습 데이터 컬럼

| 컬럼 | 의미 | 단위 |
| --- | --- | --- |
| `cell_global_id` | 배터리 식별자 | — |
| `cc_mean_voltage_0p6A` | 0.6 A 충전 CC 구간 평균 전압 | V |
| `dcirohm` | SOC 50%에서 3 A 방전 펄스의 8, 9, 10초 DCIR 평균 | Ω |
| `soc50_3A_r1s` | SOC 50%에서 3 A 방전 펄스의 1초 DCIR | Ω |
| `deltat023840` | 0.6 A 충전 시 3.8 → 4.0 V 통과 시간 | s |
| `dt02d_4038` | 0.6 A 방전 시 4.0 → 3.8 V 통과 시간 | s |
| `soh_label_pct` | 같은 배터리의 첫 RPT 방전 용량을 기준으로 정규화한 SOH | % |

배터리 ID는 데이터 분할에만 사용하며 모델의 입력 Feature에는 포함하지 않습니다.

## 4. 이전 MLP 실험 및 별도 FPGA 검증 코드

| 파일 | 설명 |
| --- | --- |
| [`Eliopolis(MLP).ipynb`](Eliopolis%28MLP%29.ipynb) | 이전 MLP 모델 실험 코드입니다. `merged_features_top7.csv`를 사용하며 배터리 ID 단위 5-Fold Cross Validation, OOF 평가 및 Permutation Feature Importance를 수행합니다. 해당 데이터셋은 현재 저장소에 포함되어 있지 않습니다. |
| [`Eliopolis(MLP)_ipynb의_사본.ipynb`](Eliopolis%28MLP%29_ipynb%EC%9D%98_%EC%82%AC%EB%B3%B8.ipynb) | 학습·평가 과정을 함수별로 정리한 설명용 MLP 코드입니다. `ELEcourse.csv`와 16 → 8 → 1의 은닉층·출력 구조를 사용하여 배터리 ID 단위 5-Fold Cross Validation을 수행합니다. |
| [`ELEalgo_FPGA_quant.ipynb`](ELEalgo_FPGA_quant.ipynb) | 별도의 60셀 서브피처 데이터를 사용하는 FPGA 고정소수점 양자화 실험 코드입니다. Q3.4/Q23.8 기반 PTQ·QAT, 정수 연산 검증 및 FPGA 전달용 `.mem`, `golden_vectors.csv` 등을 생성합니다. 가중치 소수부 7bit 대안도 비교합니다. 입력 파일 `subfeatures_60cells.xlsx`는 현재 저장소에 포함되어 있지 않으며, 메인 파이프라인의 INT8 PTQ와 데이터 및 양자화 규격이 다릅니다. |

## 5. 실행 방법

모든 노트북, Python 모듈 및 필요한 데이터를 동일한 작업 디렉터리에 배치합니다.

필요 라이브러리:

```bash
pip install torch numpy pandas scikit-learn matplotlib
```

### 모델을 새로 학습하는 경우

1. `01_Train_MLP.ipynb` 실행 → `soh_mlp_fp32.pt`
2. `02_Quantize_INT8.ipynb` 실행 → `soh_mlp_int8.npz`, `soh_test_predictions.csv`
3. `03_External_Test.ipynb` 실행 → `external_test.csv`, `external_predictions.csv`

FP32 모델을 다시 학습했다면 동일한 학습 결과에 대응하는 INT8 파일을 재생성하기 위해 02번 노트북도 다시 실행해야 합니다.

### 저장된 모델로 외부 검증만 진행하는 경우

`찐최종.zip`을 압축 해제하면 이미 학습된 FP32 모델과 대응하는 INT8 모델이 포함되어 있습니다. 01번과 02번을 다시 실행할 필요 없이 03번 노트북을 실행하면 됩니다.

또는 아래 명령어로 실행할 수 있습니다.

```bash
python convert_external_features.py SOH_features_cellC_RPT1.zip --output external_test.csv
python predict_external.py --csv external_test.csv --model soh_mlp_fp32.pt --int8 soh_mlp_int8.npz
```

## 6. 외부 검증 시 유의사항

- 메인 모델의 역할은 펌웨어 실측 Feature를 입력받아 SOH를 추론하고, 실측 SOH와 비교하여 검증하는 것입니다.
- 기존 학습 Label은 배터리별 최초 RPT의 측정 용량을, 현재 펌웨어 SOH Label은 정격 용량 3.0 Ah를 기준으로 계산하므로 정확한 오차 평가 전에 기준을 통일해야 합니다.
- DCIR의 측정 시점, SOC 조건 및 전압 보정 기준이 학습 데이터의 Feature 정의와 일치하는지도 확인해야 합니다.
- 외부 입력이 학습 데이터 범위를 벗어나거나 INT8 입력이 포화되는 경우 결과 해석에 주의해야 합니다. 현재 Cell C RPT 1회 데이터만으로 외부 일반화 성능을 확정할 수 없습니다.
