from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
CSV_PATH = PROJECT_DIR / "data" / "SeoulBikeData.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"
TARGET_COLUMN = "Rented Bike Count"
DATE_COLUMN = "Date"

NUMERIC_FEATURES = [
    "Hour",
    "Temperature(°C)",
    "Humidity(%)",
    "Wind speed (m/s)",
    "Visibility (10m)",
    "Dew point temperature(°C)",
    "Solar Radiation (MJ/m2)",
    "Rainfall(mm)",
    "Snowfall (cm)",
    "is_weekend",
]
CATEGORICAL_FEATURES = ["Seasons", "Holiday", "month", "day_of_week"]
ENGLISH_WEEKDAY_NAMES = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def load_and_prepare_data() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """CSV를 검사하고 모델 입력, 정답, 시간 정보를 준비합니다."""
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다: {CSV_PATH}")

    # 원본 파일의 ° 기호가 UTF-8이 아닌 Latin-1 바이트로 저장되어 있습니다.
    data = pd.read_csv(CSV_PATH, encoding="latin1")
    data.columns = data.columns.str.strip()
    print(f"CSV encoding: latin1")
    print(f"실제 열 이름: {data.columns.tolist()}")
    print(f"원본 데이터 크기: {data.shape[0]:,}행 x {data.shape[1]}열")

    required_columns = {
        DATE_COLUMN,
        TARGET_COLUMN,
        "Functioning Day",
        *NUMERIC_FEATURES[:-1],
        "Seasons",
        "Holiday",
    }
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"CSV에 필요한 열이 없습니다: {sorted(missing_columns)}")

    missing_counts = data.isna().sum()
    print(f"열별 결측값 개수:\n{missing_counts.to_string()}")

    duplicate_count = int(data.duplicated().sum())
    print(f"중복 행: {duplicate_count:,}개")
    if duplicate_count:
        data = data.drop_duplicates().copy()

    unexpected_functioning_days = set(
        data["Functioning Day"].dropna().unique()
    ).difference({"Yes", "No"})
    if unexpected_functioning_days:
        raise ValueError(
            "Functioning Day에 예상하지 못한 값이 있습니다: "
            f"{sorted(unexpected_functioning_days)}"
        )

    # 비운영 시간의 대여량 0은 수요가 낮아서가 아니라 대여 서비스가
    # 운영되지 않아 발생한 구조적 0이므로, 운영 시간의 수요 학습에서 제외합니다.
    non_operating_count = int((data["Functioning Day"] == "No").sum())
    non_operating_rentals = int(
        data.loc[data["Functioning Day"] == "No", TARGET_COLUMN].sum()
    )
    print(
        f"비운영 시간 제외: {non_operating_count:,}개 "
        f"(해당 대여량 합계 {non_operating_rentals:,}대)"
    )
    data = data.loc[data["Functioning Day"] == "Yes"].copy()

    # 날짜와 정답을 변환할 수 없는 행, 음수 대여량 행은 학습에 사용할 수 없어 제외합니다.
    parsed_dates = pd.to_datetime(
        data[DATE_COLUMN], format="%d/%m/%Y", errors="coerce"
    )
    numeric_target = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    invalid_date_count = int(parsed_dates.isna().sum())
    invalid_target_count = int(numeric_target.isna().sum())
    negative_target_count = int((numeric_target < 0).sum())
    valid_rows = parsed_dates.notna() & numeric_target.notna() & (numeric_target >= 0)
    removed_invalid_count = int((~valid_rows).sum())
    if removed_invalid_count:
        print(
            "날짜/정답을 사용할 수 없거나 대여량이 음수인 행 제외: "
            f"{removed_invalid_count:,}개 "
            f"(날짜 오류 {invalid_date_count:,}, 정답 결측/오류 "
            f"{invalid_target_count:,}, 음수 정답 {negative_target_count:,})"
        )
    data = data.loc[valid_rows].copy()
    parsed_dates = parsed_dates.loc[valid_rows]
    target = numeric_target.loc[valid_rows].astype(float)

    # IQR 기준으로 극단값을 확인하되, 실제 수요 피크나 드문 기상 현상일 수
    # 있으므로 임의로 삭제하거나 상한/하한으로 자르지 않습니다.
    numeric_for_check = data[NUMERIC_FEATURES[:-1]].apply(
        pd.to_numeric, errors="coerce"
    )
    numeric_for_check[TARGET_COLUMN] = target
    outlier_counts: dict[str, int] = {}
    for column in numeric_for_check.columns:
        values = numeric_for_check[column].dropna()
        if values.empty:
            outlier_counts[column] = 0
            continue
        lower_quartile = values.quantile(0.25)
        upper_quartile = values.quantile(0.75)
        iqr = upper_quartile - lower_quartile
        outlier_counts[column] = int(
            ((values < lower_quartile - 1.5 * iqr)
             | (values > upper_quartile + 1.5 * iqr)).sum()
        )
    print(f"IQR 기준 이상값 후보(삭제하지 않음): {outlier_counts}")

    # 날짜 문자열은 입력에서 제거하고, 날짜에서 추출한 달/요일/주말 피처만 사용합니다.
    features = data.drop(
        columns=[DATE_COLUMN, TARGET_COLUMN, "Functioning Day"]
    ).copy()
    features["Hour"] = pd.to_numeric(features["Hour"], errors="coerce")
    for column in NUMERIC_FEATURES[1:-1]:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    features["month"] = parsed_dates.dt.month.astype(str)
    features["day_of_week"] = parsed_dates.dt.dayofweek.map(
        dict(enumerate(ENGLISH_WEEKDAY_NAMES))
    )
    features["is_weekend"] = (parsed_dates.dt.day_of_week >= 5).astype(int)
    features = features[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    # 시간순 평가에는 날짜뿐 아니라 날짜 안의 시(hour)까지 반영합니다.
    hours = pd.to_numeric(features["Hour"], errors="coerce")
    if hours.isna().any():
        raise ValueError("시간 순서 분할을 위해 Hour 열에 유효한 값이 필요합니다.")
    timestamps = parsed_dates + pd.to_timedelta(hours, unit="h")

    predictor_missing_count = int(features.isna().sum().sum())
    if predictor_missing_count:
        print(
            f"입력 변수 결측값 {predictor_missing_count:,}개는 "
            "Pipeline의 중앙값/최빈값 대체기로 처리합니다."
        )
    print(f"최종 학습 대상 데이터: {len(features):,}행")
    return features, target, timestamps


def build_pipeline(model: BaseEstimator) -> Pipeline:
    """각 교차검증 폴드 안에서 전처리를 학습하도록 파이프라인을 만듭니다."""
    numeric_preprocessor = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_preprocessor = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_preprocessor, NUMERIC_FEATURES),
            ("categorical", categorical_preprocessor, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def calculate_metrics(
    actual: pd.Series, predicted: pd.Series
) -> tuple[float, float, float]:
    """R², MAE, RMSE를 계산합니다."""
    return (
        float(r2_score(actual, predicted)),
        float(mean_absolute_error(actual, predicted)),
        float(mean_squared_error(actual, predicted) ** 0.5),
    )


def build_random_forest_pipeline(
    parameters: dict[str, object] | None = None,
) -> Pipeline:
    """기존 전처리 단계와 랜덤 포레스트를 하나의 Pipeline으로 연결합니다."""
    model_parameters = parameters or {}
    model = RandomForestRegressor(
        random_state=42,
        n_jobs=-1,
        **model_parameters,
    )
    return build_pipeline(model)


def save_input_metadata(training_features: pd.DataFrame) -> Path:
    """앱에서 동일한 입력을 만들 수 있도록 학습 데이터 기준 정보를 저장합니다."""
    numeric_ranges: dict[str, dict[str, float]] = {}
    categorical_choices: dict[str, list[str]] = {}
    feature_types: dict[str, str] = {}

    for column in training_features.columns:
        values = training_features[column]
        if column in NUMERIC_FEATURES:
            feature_types[column] = (
                "integer"
                if pd.api.types.is_integer_dtype(values)
                else "number"
            )
            numeric_ranges[column] = {
                "min": float(values.min()),
                "max": float(values.max()),
            }
        else:
            feature_types[column] = "string"
            categorical_choices[column] = sorted(
                values.dropna().astype(str).unique().tolist()
            )

    metadata = {
        "target": TARGET_COLUMN,
        "model_input_columns": training_features.columns.tolist(),
        "feature_types": feature_types,
        "categorical_choices": categorical_choices,
        "numeric_ranges": numeric_ranges,
        "derived_features": {
            "month": "Date를 %d/%m/%Y 형식으로 파싱한 뒤 월을 문자열로 변환",
            "day_of_week": "Date에서 고정된 영어 요일 이름(Monday~Sunday) 추출",
            "is_weekend": "토요일/일요일이면 1, 그 외에는 0",
        },
        "excluded_from_model_input": [
            DATE_COLUMN,
            "Functioning Day",
            TARGET_COLUMN,
        ],
        "numeric_ranges_source": (
            "Functioning Day=Yes 데이터 중 무작위 분할의 학습 데이터"
        ),
    }

    metadata_path = OUTPUT_DIR / "model_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, ensure_ascii=False, indent=2)
    return metadata_path


def save_evaluation_plots(
    actual: pd.Series,
    predicted: np.ndarray,
    feature_importances: pd.DataFrame,
) -> tuple[Path, Path]:
    """평가 산점도와 랜덤 포레스트 피처 중요도 그래프를 저장합니다."""
    scatter_path = OUTPUT_DIR / "actual_vs_predicted.png"
    figure, axis = plt.subplots(figsize=(7, 7))
    axis.scatter(actual, predicted, alpha=0.4, edgecolors="none")
    lower_bound = min(float(actual.min()), float(predicted.min()))
    upper_bound = max(float(actual.max()), float(predicted.max()))
    axis.plot(
        [lower_bound, upper_bound],
        [lower_bound, upper_bound],
        color="red",
        linestyle="--",
        label="Perfect prediction",
    )
    axis.set_title("Actual vs. Predicted Bike Rentals")
    axis.set_xlabel("Actual Rented Bike Count")
    axis.set_ylabel("Predicted Rented Bike Count")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(scatter_path, dpi=150)
    plt.close(figure)

    importance_path = OUTPUT_DIR / "feature_importance.png"
    top_features = feature_importances.head(20).sort_values("Importance")
    figure, axis = plt.subplots(figsize=(10, 8))
    axis.barh(top_features["Feature"], top_features["Importance"])
    axis.set_title("Random Forest Feature Importance (Top 20)")
    axis.set_xlabel("Importance")
    axis.set_ylabel("Feature")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(importance_path, dpi=150)
    plt.close(figure)
    return scatter_path, importance_path


def main() -> None:
    features, target, timestamps = load_and_prepare_data()

    # 최종 평가 데이터는 처음부터 분리해 튜닝과 모델 선택에 사용하지 않습니다.
    (
        X_train,
        X_final_test,
        y_train,
        y_final_test,
        train_dates,
        _,
    ) = train_test_split(
        features,
        target,
        timestamps,
        test_size=0.2,
        random_state=42,
    )
    print(
        f"\n무작위 분할: 학습 {len(X_train):,}행, "
        f"최종 평가용 보류 데이터 {len(X_final_test):,}행 (random_state=42)"
    )
    print("최종 평가용 보류 데이터는 이 스크립트에서 모델 선택/학습에 사용하지 않습니다.")

    # 학습 데이터에서 가장 최근 20%를 시간순 검증용으로 분리합니다.
    # 이 검증 데이터는 하이퍼파라미터 탐색에도 넣지 않아 미래 정보 누수를 막습니다.
    chronological_indices = train_dates.sort_values(kind="stable").index
    chronological_features = X_train.loc[chronological_indices]
    chronological_target = y_train.loc[chronological_indices]
    time_split_index = int(len(chronological_features) * 0.8)
    X_tuning_train = chronological_features.iloc[:time_split_index]
    X_time_valid = chronological_features.iloc[time_split_index:]
    y_tuning_train = chronological_target.iloc[:time_split_index]
    y_time_valid = chronological_target.iloc[time_split_index:]
    if X_tuning_train.empty or X_time_valid.empty:
        raise ValueError("시간 순서 분할을 수행하기에 데이터가 충분하지 않습니다.")
    time_valid_dates = train_dates.loc[X_time_valid.index]
    print(
        f"시간순 분할: 앞 {len(X_tuning_train):,}행으로 학습/튜닝, "
        f"뒤 {len(X_time_valid):,}행으로 시간 평가 "
        f"({time_valid_dates.min()} ~ {time_valid_dates.max()})"
    )

    cross_validation = KFold(n_splits=5, shuffle=True, random_state=42)
    baseline_pipeline = build_random_forest_pipeline()
    baseline_cv_scores = cross_val_score(
        baseline_pipeline,
        X_tuning_train,
        y_tuning_train,
        cv=cross_validation,
        scoring="r2",
    )

    # 제한된 후보 조합을 무작위로 탐색해 계산량을 관리합니다.
    parameter_space = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 20],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2],
        "model__max_features": ["sqrt", 1.0],
    }
    search = RandomizedSearchCV(
        estimator=build_random_forest_pipeline(),
        param_distributions=parameter_space,
        n_iter=16,
        scoring="r2",
        cv=cross_validation,
        random_state=42,
        n_jobs=1,
        refit=True,
        return_train_score=False,
    )
    search.fit(X_tuning_train, y_tuning_train)

    baseline_cv_mean = float(baseline_cv_scores.mean())
    baseline_cv_std = float(baseline_cv_scores.std())
    tuned_cv_mean = float(search.best_score_)
    tuned_cv_std = float(
        search.cv_results_["std_test_score"][search.best_index_]
    )
    raw_best_parameters = {
        name.split("__", maxsplit=1)[1]: value
        for name, value in search.best_params_.items()
    }
    if tuned_cv_mean > baseline_cv_mean:
        selected_name = "Tuned RandomForestRegressor"
        selected_parameters = raw_best_parameters
    else:
        selected_name = "Default RandomForestRegressor"
        selected_parameters = {}

    print("\n=== 5-Fold 교차검증 및 하이퍼파라미터 탐색 ===")
    print(
        f"기본 Random Forest: R² {baseline_cv_mean:.3f} "
        f"(표준편차 {baseline_cv_std:.3f})"
    )
    print(
        f"튜닝 Random Forest: R² {tuned_cv_mean:.3f} "
        f"(표준편차 {tuned_cv_std:.3f})"
    )
    print(f"최적 탐색 파라미터: {raw_best_parameters}")
    print(f"CV 기준 선택 모델: {selected_name}")
    if selected_name == "Default RandomForestRegressor":
        print("튜닝이 기본 모델을 개선하지 못해 기본 파라미터를 선택했습니다.")

    # 시간순 평가는 가장 이른 시점으로 학습하고 그 이후 구간에서 확인합니다.
    baseline_time_model = build_random_forest_pipeline()
    baseline_time_model.fit(X_tuning_train, y_tuning_train)
    baseline_time_metrics = calculate_metrics(
        y_time_valid, baseline_time_model.predict(X_time_valid)
    )
    tuned_time_metrics = calculate_metrics(
        y_time_valid, search.best_estimator_.predict(X_time_valid)
    )
    print("\n=== 시간순 검증 (튜닝/모델 선택에는 사용하지 않음) ===")
    print(
        "기본 모델 R²/MAE/RMSE: "
        f"{baseline_time_metrics[0]:.3f} / "
        f"{baseline_time_metrics[1]:.3f} / "
        f"{baseline_time_metrics[2]:.3f}"
    )
    print(
        "튜닝 모델 R²/MAE/RMSE: "
        f"{tuned_time_metrics[0]:.3f} / "
        f"{tuned_time_metrics[1]:.3f} / "
        f"{tuned_time_metrics[2]:.3f}"
    )
    print(
        "시간순 점수는 날짜와 시각을 함께 정렬한 뒤 학습 기간 이후 구간에서 "
        "측정했습니다. 데이터가 약 1년뿐이어서 장기 일반화에는 한계가 있습니다."
    )

    # 선택은 CV 점수만으로 끝낸 뒤 전체 무작위 학습 데이터로 최종 모델을 다시 학습합니다.
    final_model = build_random_forest_pipeline(selected_parameters)
    final_model.fit(X_train, y_train)
    train_predictions = final_model.predict(X_train)
    final_predictions = final_model.predict(X_final_test)
    train_metrics = calculate_metrics(y_train, train_predictions)
    final_metrics = calculate_metrics(y_final_test, final_predictions)

    metric_names = ["R2", "MAE", "RMSE"]
    train_metric_dict = dict(zip(metric_names, train_metrics))
    final_metric_dict = dict(zip(metric_names, final_metrics))
    print("\n=== 최종 모델 평가 (선택 후 처음 확인한 무작위 20% 평가 데이터) ===")
    print(
        "학습 데이터 R²/MAE/RMSE: "
        f"{train_metrics[0]:.3f} / {train_metrics[1]:.3f} / {train_metrics[2]:.3f}"
    )
    print(
        "평가 데이터 R²/MAE/RMSE: "
        f"{final_metrics[0]:.3f} / {final_metrics[1]:.3f} / {final_metrics[2]:.3f}"
    )
    print(
        f"학습-평가 R² 차이: {train_metrics[0] - final_metrics[0]:.3f} "
        "(차이가 클수록 과적합 가능성을 살펴보세요.)"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = PROJECT_DIR / "model.joblib"
    joblib.dump(final_model, model_path, compress=3)

    # 저장한 Pipeline을 다시 불러와 실제 예측이 같은지 확인합니다.
    loaded_model = joblib.load(model_path)
    sample_count = min(5, len(X_final_test))
    loaded_predictions = loaded_model.predict(X_final_test.iloc[:sample_count])
    if not np.allclose(final_predictions[:sample_count], loaded_predictions):
        raise RuntimeError("저장 후 불러온 모델의 예측 결과가 일치하지 않습니다.")
    print(f"\njoblib 저장/불러오기 예측 확인 완료: {model_path}")

    metadata_path = save_input_metadata(X_train)
    feature_names = final_model.named_steps["preprocessor"].get_feature_names_out()
    feature_importances = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": final_model.named_steps["model"].feature_importances_,
        }
    ).sort_values("Importance", ascending=False)
    importance_csv_path = OUTPUT_DIR / "feature_importance.csv"
    feature_importances.to_csv(
        importance_csv_path, index=False, encoding="utf-8-sig"
    )
    scatter_path, importance_path = save_evaluation_plots(
        y_final_test, final_predictions, feature_importances
    )

    tuning_summary = pd.DataFrame(
        [
            {
                "Baseline CV R2 Mean": baseline_cv_mean,
                "Baseline CV R2 Std": baseline_cv_std,
                "Tuned CV R2 Mean": tuned_cv_mean,
                "Tuned CV R2 Std": tuned_cv_std,
                "CV R2 Improvement": tuned_cv_mean - baseline_cv_mean,
                "Selected Model": selected_name,
                "Best Search Parameters": json.dumps(
                    raw_best_parameters, ensure_ascii=False
                ),
                "Selected Parameters": json.dumps(
                    selected_parameters, ensure_ascii=False
                ),
            }
        ]
    )
    tuning_csv_path = OUTPUT_DIR / "tuning_results.csv"
    tuning_summary.to_csv(tuning_csv_path, index=False, encoding="utf-8-sig")

    evaluation_summary = {
        "selected_model": selected_name,
        "selected_parameters": selected_parameters,
        "baseline_cv_r2_mean": baseline_cv_mean,
        "tuned_cv_r2_mean": tuned_cv_mean,
        "time_order_validation": {
            "split": "earliest 80% train, latest 20% validate within random training set",
            "baseline": dict(zip(metric_names, baseline_time_metrics)),
            "tuned": dict(zip(metric_names, tuned_time_metrics)),
        },
        "train": train_metric_dict,
        "final_test": final_metric_dict,
        "train_test_gap": {
            "r2_train_minus_test": train_metrics[0] - final_metrics[0],
            "mae_test_minus_train": final_metrics[1] - train_metrics[1],
            "rmse_test_minus_train": final_metrics[2] - train_metrics[2],
        },
        "final_test_rows": len(X_final_test),
        "final_test_used_for_selection_or_tuning": False,
    }
    evaluation_path = OUTPUT_DIR / "final_evaluation.json"
    with evaluation_path.open("w", encoding="utf-8") as evaluation_file:
        json.dump(evaluation_summary, evaluation_file, ensure_ascii=False, indent=2)

    print("\n=== 저장 결과 ===")
    print(f"최종 모델: {model_path}")
    print(f"최종 평가/하이퍼파라미터: {evaluation_path}")
    print(f"튜닝 비교: {tuning_csv_path}")
    print(f"앱 입력 메타데이터: {metadata_path}")
    print(f"실제/예측 산점도: {scatter_path}")
    print(f"피처 중요도 그래프: {importance_path}")
    print(f"피처 중요도 CSV: {importance_csv_path}")
    print("기존 model_comparison.csv와 EDA 그래프는 수정하지 않았습니다.")


if __name__ == "__main__":
    main()
