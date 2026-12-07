# 서울 따릉이 대여 수요 예측 및 분석

## 프로젝트 목적

서울 공공자전거(따릉이) 시간대별 대여 기록과 기상·달력 정보를 이용해 시간당 전체 대여 수요를 예측하고, 조건별 수요를 비교하는 대학 과제용 CLI 프로그램입니다. 결과는 특정 대여소의 자전거 재고나 실제 이용자 수가 아니라 해당 조건에서의 전체 대여 건수 추정치입니다.

## 주요 기능

1. **특정 조건의 대여량 예측**: 날짜, 시각, 기온, 습도, 강수량 등 조건 한 건을 입력해 예측합니다.
2. **시간대별 대여 수요 분석**: 날짜와 기상 조건을 정하고 0~23시까지 24개 시간대를 비교합니다. 기온·습도·강수량 등은 고정하며, 일사량은 학습 데이터에서 계산한 시간별 중앙값을 넣습니다. 실제 하루의 기상 변화를 예보하는 기능은 아닙니다.
3. **기상 조건별 대여 수요 비교**: 공통 날짜·시각에서 2~5개 기상 시나리오를 비교하고 기준 시나리오 대비 차이와 변화율을 출력합니다. 이슬점은 기온과 습도에서 계산하며, 계절별 학습 분포에서 매우 이례적인 값은 경고합니다. 예측 비교는 기상과 대여량의 인과관계를 증명하지 않습니다.

운영하지 않는 시간은 관측 대여량이 모두 0이고 서비스가 실제로 제공되지 않은 상태이므로, 운영 시간의 수요 모델 학습에서는 제외합니다. CLI에서는 비운영 시간의 예측을 구조적인 0으로 처리합니다.

## 데이터셋

- **출처**: Easwaramoorthy, S. (2020). *Seoul Bike Sharing Demand* [Dataset]. UCI Machine Learning Repository.
- **DOI**: [https://doi.org/10.24432/C5F62R](https://doi.org/10.24432/C5F62R)
- **데이터 페이지**: [UCI Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand)
- **라이선스**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- `data/SeoulBikeData.csv`는 2017년 12월부터 2018년 11월까지의 시간별 기록 8,760행으로 구성됩니다. 각 행에는 대여량, 시각, 기상, 계절, 공휴일 및 운영 여부 정보가 있습니다. 원본 데이터의 열 이름은 Latin-1 인코딩으로 읽습니다.
- 현재 확인한 원본에는 결측 셀과 중복 행이 없었습니다. 8,760행 중 295행은 비운영 시간이며, 해당 행의 대여량은 모두 0이었습니다. 따라서 운영 시간 학습에는 8,465행을 사용합니다.

데이터를 재배포하거나 과제 보고서에 사용할 때는 UCI의 출처와 CC BY 4.0 조건에 따른 저작자 표시를 유지하세요.

## 전처리와 입력 변수

- `Date`는 `%d/%m/%Y` 형식으로 파싱합니다. 날짜 문자열은 입력 피처에서 제외하고 `month`, 고정된 영어 요일 이름(`Monday`~`Sunday`), 주말 여부를 파생합니다.
- 중복 행은 제거하고, 사용할 수 없는 날짜·목표값과 음수 대여량은 학습에서 제외합니다. IQR로 이상값 후보를 확인하지만 실제 수요 피크나 기상 현상일 수 있어 자동 삭제 또는 절삭하지 않습니다.
- 수치형 변수는 학습 폴드 안에서 중앙값 대체와 `StandardScaler`를 적용합니다. 범주형 변수는 최빈값 대체와 `OneHotEncoder(handle_unknown="ignore")`를 적용합니다. 이 처리는 `ColumnTransformer`와 `Pipeline` 안에 있어 교차검증 폴드 밖에서 전처리 통계량을 미리 학습하지 않습니다.
- 학습 입력은 `Hour`, 기온, 습도, 풍속, 가시거리, 이슬점, 일사량, 강수량, 적설량, 주말 여부, 계절, 공휴일, 월, 요일입니다. 저장된 모델의 실제 입력 계약은 `outputs/model_metadata.json`에 있습니다.
- CLI의 기온·습도에서 계산한 이슬점은 Magnus 근사식을 사용합니다. 습도 0%는 로그 계산이 정의되지 않아 1~100%만 받습니다. 모델 학습 데이터의 범위를 벗어난 값은 거부 대신 경고하는 경우가 있으며, 이때 예측 신뢰도는 낮을 수 있습니다.

## 모델 비교 및 선택

다섯 회귀 알고리즘의 실제 결과는 기존 `outputs/model_comparison.csv`에서 가져왔습니다. 아래 수치는 5-fold 교차검증 평균이며, RMSE·MAE는 대여 건수 단위입니다.

| 모델 | CV R² | CV MAE | CV RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.582 | 313.074 | 417.465 |
| Ridge | 0.582 | 313.060 | 417.456 |
| Decision Tree | 0.853 | 143.732 | 247.391 |
| Random Forest | **0.932** | **103.425** | **168.184** |
| Gradient Boosting | 0.876 | 153.725 | 227.681 |

기존 비교 결과에서 Random Forest가 가장 높은 CV R²와 낮은 오차를 보여 후속 튜닝 대상으로 선택했습니다. R²는 결정계수로, 실제 대여량 변동에 대한 모델의 설명력을 나타내며 **예측 성공률이나 정답률이 아닙니다**.

최초 다섯 모델 비교 스크립트는 Git 이력의 `74efbc9` 커밋에 있던 `train.py`에서 확인되어 `compare_models.py`로 분리했습니다. 현재 결과를 보존하기 위해 이 스크립트는 새 실행 결과를 `outputs/model_comparison_reproduction.csv`와 `outputs/model_comparison_reproduction.png`에 저장하며, 기존 `model_comparison.csv` 및 그래프를 덮어쓰지 않습니다. 현재 `ml` 환경에서 임시 출력 경로로 재실행한 결과는 기존 CSV의 다섯 모델·모든 수치 열과 완전히 일치했습니다. 다른 Python·라이브러리 버전에서는 결과가 달라질 수 있습니다.

## 튜닝 및 최종 평가

`outputs/tuning_results.csv`와 `outputs/final_evaluation.json`에 저장된 실제 결과입니다.

- 기본 Random Forest CV R²: **0.931153**
- 튜닝 Random Forest CV R²: **0.931670** (개선량 **0.000516**)
- 선택 모델: Tuned RandomForestRegressor
- 선택 파라미터: `n_estimators=200`, `max_depth=20`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=1.0`
- 최종 무작위 20% 평가 세트(1,693행): **R² 0.923458**, MAE 94.213건, RMSE 173.347건
- 학습 데이터: R² 0.991227, MAE 36.364건, RMSE 60.523건
- 학습 데이터에서 가장 최근 구간으로 둔 시간순 검증: 튜닝 모델 **R² 0.658167**, MAE 244.969건, RMSE 349.354건

최종 평가 세트는 모델 선택이나 튜닝에 사용하지 않았습니다. 시간순 검증 점수가 무작위 평가보다 낮으므로, 무작위 분할 점수만으로 미래 시점 성능을 보장할 수 없습니다. 기존 `model_comparison.csv`의 기본 Random Forest 시간순 R² 0.672488은 최초 비교 실행의 별도 결과이며, 최종 튜닝 결과의 0.658167과 서로 다른 실험 결과입니다.

최종 모델은 전처리 단계를 포함한 `model.joblib`로 저장되어 CLI에서 불러옵니다. 실제 모델을 재학습하지 않고 예측 서비스를 실행할 수 있습니다.

## 폴더와 주요 파일

```text
.
├── app.py                         # 한국어 CLI 예측·분석 기능
├── compare_models.py              # Git 이력에서 복원한 5개 모델 비교
├── eda.py                         # 탐색적 데이터 분석 및 그래프
├── train.py                       # Random Forest 튜닝·최종 평가·모델 저장
├── model.joblib                   # 전처리 Pipeline을 포함한 저장 모델
├── data/
│   └── SeoulBikeData.csv          # 원본 데이터
├── outputs/
│   ├── model_metadata.json        # 모델 입력 열·형식·범위·범주
│   ├── model_comparison.csv       # 보관된 최초 모델 비교 결과
│   ├── model_comparison.png
│   ├── tuning_results.csv
│   ├── final_evaluation.json
│   ├── actual_vs_predicted.png
│   ├── feature_importance.csv
│   ├── feature_importance.png
│   ├── 평균·계절·기온 EDA 그래프
│   └── 시간대 및 기상 시나리오 분석 결과
├── requirements.txt               # 검증한 직접 의존성 버전
└── .gitignore
```

## 설치 및 실행

현재 VS Code의 `ml` 환경은 Python 3.12.16이며, `requirements.txt`에는 해당 환경에서 확인한 직접 의존성의 실제 버전을 기록했습니다. VS Code에서 **Python: Select Interpreter**를 실행해 `ml` 환경을 선택한 후 터미널에서 실행하세요.

```powershell
conda activate ml
python --version
python -m pip install -r requirements.txt
python app.py
```

현재 컴퓨터의 `ml` 인터프리터를 직접 지정하려면 다음처럼 실행할 수 있습니다.

```powershell
& "$env:USERPROFILE\miniconda3\envs\ml\python.exe" app.py
```

환경이 이미 준비되어 있다면 패키지를 다시 설치할 필요는 없습니다. 기본 `python` 명령이 다른 환경을 가리키는지 `python --version`과 `python -c "import sklearn"`으로 먼저 확인하세요.

EDA 또는 과거 모델 비교 결과를 새로 만들려면 각각 `python eda.py`, `python compare_models.py`를 실행합니다. `compare_models.py`는 결과 파일에 `_reproduction` 접미사를 붙입니다. `python train.py`는 실제 모델을 다시 학습하고 모델·평가 결과 파일을 갱신하므로, 기존 제출 결과를 유지하려면 실행하지 마세요.

## CLI 사용 방법

프로그램 시작 후 메뉴에서 1, 2, 3 중 하나를 선택하고, 기능이 끝나면 다시 메뉴로 돌아옵니다. `0`을 선택하면 종료합니다.

- 기능 1: 날짜는 `DD/MM/YYYY`(예: `15/06/2018`), 시간은 0~23의 정수로 입력합니다. 운영 여부, 기온, 습도(1~100%), 강수량을 입력합니다. 풍속·가시거리·일사량·적설량은 학습 데이터 중앙값을 기본값으로 사용할 수 있습니다.
- 기능 2: 날짜와 공통 기상 조건을 입력합니다. 일사량은 각 시간의 학습 데이터 대표값을 사용하여 24개 시각의 대여 수요를 비교합니다. 결과는 `outputs/hourly_demand_prediction.csv`와 `.png`에 저장됩니다.
- 기능 3: 날짜·시간 및 공통 운영/공휴일 조건을 입력하고 2~5개 시나리오를 만듭니다. 첫 시나리오가 기준이며, 후속 시나리오에서 Enter를 누르면 직전 기상값을 유지합니다. 결과는 `outputs/weather_scenario_comparison.csv`와 `.png`에 저장됩니다.

비운영 시간은 모델 예측을 하지 않고 구조적 0으로 처리합니다. 대여량 예측은 조건부 추정이며, 실제 운영 상황이나 향후 날씨를 보장하지 않습니다.

## 한계와 해석 주의

- 데이터는 2017~2018년의 약 1년 기록이므로 최근 교통·날씨·운영 환경을 대표하지 않을 수 있습니다.
- 시간순 검증 R²가 무작위 최종 평가 R²보다 낮아 시간 변화에 대한 일반화가 제한적입니다.
- 모델은 시간별 서울 전체 대여량을 예측하며, 특정 대여소의 재고·반납량·자전거 배치 또는 이용자 수를 예측하지 않습니다.
- 일부 CLI 입력의 기본값은 학습 데이터의 중앙값 또는 시간별 일사량 중앙값입니다. 실제 기상 관측값이 아니므로, 해당 기본값을 쓴 시나리오는 가정 조건의 비교입니다.
- Random Forest 피처 중요도와 시나리오 간 차이는 모델의 예측 패턴이지 인과관계의 증거가 아닙니다.
- 모델은 학습 시점의 열 이름·범주와 연결된 Python/scikit-learn/joblib 형식에 의존합니다. 모델을 새로 학습했다면 앱과 메타데이터 계약도 함께 검증해야 합니다.

## GitHub Copilot 활용

GitHub Copilot은 코드 초안 작성, 오류 점검, 테스트 시나리오 구성, 주석 및 사용자 문서 작성에 보조 도구로 활용했습니다. 데이터 전처리와 모델 평가는 실제 저장된 데이터·결과 산출물을 확인했으며, 성능 수치를 임의로 만들지 않았습니다. 생성된 코드는 실행 결과와 프로젝트 입력 계약을 검토한 뒤 반영했습니다.

## 참고 자료

- Easwaramoorthy, S. (2020). *Seoul Bike Sharing Demand* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C5F62R](https://doi.org/10.24432/C5F62R)
- [UCI 데이터셋 페이지](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand)
- [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
