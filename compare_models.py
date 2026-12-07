"""다섯 회귀 모델의 초기 비교 코드를 Git 이력에서 복원한 스크립트입니다."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeRegressor

from train import build_pipeline, calculate_metrics, load_and_prepare_data


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"


def main() -> None:
    """복원한 5-fold 모델 비교와 시간 순서 검증을 실행합니다."""
    features, target, timestamps = load_and_prepare_data()

    # 74efbc9의 최초 비교 코드는 날짜만 정렬했습니다.
    # 정규화한 날짜에 안정 정렬하면 같은 날짜 안에서는 원본의 시간 순서가 유지됩니다.
    dates = timestamps.dt.normalize()
    (
        X_train,
        X_final_test,
        y_train,
        _,
        train_dates,
        _,
    ) = train_test_split(
        features,
        target,
        dates,
        test_size=0.2,
        random_state=42,
    )
    print(
        f"\n무작위 분할: 학습 {len(X_train):,}행, "
        f"최종 평가용 보류 데이터 {len(X_final_test):,}행 (random_state=42)"
    )
    print("최종 평가용 데이터는 교차검증 및 시간순 평가에 사용하지 않습니다.")

    chronological_indices = train_dates.sort_values(kind="stable").index
    chronological_features = X_train.loc[chronological_indices]
    chronological_target = y_train.loc[chronological_indices]
    time_split_index = int(len(chronological_features) * 0.8)
    X_time_train = chronological_features.iloc[:time_split_index]
    X_time_valid = chronological_features.iloc[time_split_index:]
    y_time_train = chronological_target.iloc[:time_split_index]
    y_time_valid = chronological_target.iloc[time_split_index:]
    if X_time_train.empty or X_time_valid.empty:
        raise ValueError("시간 순서 분할을 수행하기에 데이터가 충분하지 않습니다.")

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(),
        "DecisionTreeRegressor": DecisionTreeRegressor(random_state=42),
        "RandomForestRegressor": RandomForestRegressor(
            random_state=42,
            n_jobs=-1,
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
    }
    cross_validation = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
    }

    results: list[dict[str, float | str]] = []
    for model_name, estimator in models.items():
        pipeline = build_pipeline(estimator)
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cross_validation,
            scoring=scoring,
            return_train_score=False,
        )

        time_pipeline = build_pipeline(estimator)
        time_pipeline.fit(X_time_train, y_time_train)
        time_metrics = calculate_metrics(
            y_time_valid,
            time_pipeline.predict(X_time_valid),
        )
        results.append(
            {
                "Model": model_name,
                "CV R2 Mean": float(cv_scores["test_r2"].mean()),
                "CV R2 Std": float(cv_scores["test_r2"].std()),
                "CV MAE Mean": float(-cv_scores["test_mae"].mean()),
                "CV RMSE Mean": float(-cv_scores["test_rmse"].mean()),
                "Time Split R2": time_metrics[0],
                "Time Split MAE": time_metrics[1],
                "Time Split RMSE": time_metrics[2],
            }
        )

    result_table = pd.DataFrame(results)
    print("\n=== 5-Fold 교차검증 성능 (무작위 분할의 학습 데이터) ===")
    print(
        result_table[
            ["Model", "CV R2 Mean", "CV R2 Std", "CV MAE Mean", "CV RMSE Mean"]
        ].to_string(index=False, float_format=lambda value: f"{value:.3f}")
    )
    print("\n=== 시간 순서 분할 성능 (학습 데이터의 앞 80%로 학습) ===")
    print(
        result_table[
            ["Model", "Time Split R2", "Time Split MAE", "Time Split RMSE"]
        ].to_string(index=False, float_format=lambda value: f"{value:.3f}")
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison_path = OUTPUT_DIR / "model_comparison_reproduction.csv"
    result_table.to_csv(comparison_path, index=False, encoding="utf-8-sig")

    figure, axes = plt.subplots(1, 3, figsize=(18, 5))
    metric_settings = [
        ("CV R2 Mean", "CV R2 Mean", "R2"),
        ("CV MAE Mean", "CV MAE Mean", "MAE (bikes)"),
        ("CV RMSE Mean", "CV RMSE Mean", "RMSE (bikes)"),
    ]
    for axis, (column, title, y_label) in zip(axes, metric_settings):
        axis.bar(result_table["Model"], result_table[column], color="steelblue")
        axis.set_title(title)
        axis.set_xlabel("Model")
        axis.set_ylabel(y_label)
        axis.tick_params(axis="x", labelrotation=35)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Regression Model Comparison (5-Fold Cross-Validation)")
    figure.tight_layout()
    graph_path = OUTPUT_DIR / "model_comparison_reproduction.png"
    figure.savefig(graph_path, dpi=150, bbox_inches="tight")
    plt.close(figure)

    print(f"\n복원 코드 기반 비교 CSV 저장: {comparison_path}")
    print(f"복원 코드 기반 비교 그래프 저장: {graph_path}")
    print(
        "기존 outputs/model_comparison.csv 및 model_comparison.png는 "
        "덮어쓰지 않았습니다."
    )


if __name__ == "__main__":
    main()
