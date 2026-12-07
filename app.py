import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.pipeline import Pipeline


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model.joblib"
METADATA_PATH = PROJECT_DIR / "outputs" / "model_metadata.json"
OUTPUT_DIR = PROJECT_DIR / "outputs"

FEATURE_LABELS = {
    "Hour": "시간",
    "Temperature(°C)": "기온",
    "Humidity(%)": "습도",
    "Wind speed (m/s)": "풍속",
    "Visibility (10m)": "가시거리",
    "Dew point temperature(°C)": "이슬점",
    "Solar Radiation (MJ/m2)": "일사량",
    "Rainfall(mm)": "강수량",
    "Snowfall (cm)": "적설량",
    "is_weekend": "주말 여부",
    "Seasons": "계절",
    "Holiday": "공휴일 여부",
    "month": "월",
    "day_of_week": "요일",
}

# 이 값은 random_state=42로 나눈 학습 데이터의 실제 중앙값입니다.
# 사용자가 쉽게 알기 어려운 기상 항목에서 Enter를 누르면 이 값을 사용합니다.
OPTIONAL_WEATHER_DEFAULTS = {
    "Wind speed (m/s)": 1.5,
    "Visibility (10m)": 1683,
    "Dew point temperature(°C)": 4.9,
    "Solar Radiation (MJ/m2)": 0.01,
    "Snowfall (cm)": 0.0,
}

# 각 시각의 일사량 중앙값입니다. 기존 random_state=42 학습 분할에서
# Hour별로 집계했으며, 최종 평가 데이터는 계산에 사용하지 않았습니다.
HOURLY_SOLAR_RADIATION_MEDIANS = {
    0: 0.0,
    1: 0.0,
    2: 0.0,
    3: 0.0,
    4: 0.0,
    5: 0.0,
    6: 0.0,
    7: 0.01,
    8: 0.21,
    9: 0.64,
    10: 1.16,
    11: 1.565,
    12: 1.945,
    13: 1.96,
    14: 1.83,
    15: 1.59,
    16: 1.1,
    17: 0.7,
    18: 0.24,
    19: 0.03,
    20: 0.0,
    21: 0.0,
    22: 0.0,
    23: 0.0,
}

HOURLY_CSV_PATH = OUTPUT_DIR / "hourly_demand_prediction.csv"
HOURLY_PLOT_PATH = OUTPUT_DIR / "hourly_demand_prediction.png"

# 현재 저장된 모델의 학습 데이터 기간입니다. 모델 메타데이터에는 날짜 범위가
# 없으므로, 학습에 사용된 데이터에서 확인한 기간을 별도로 표시합니다.
TRAINING_DATE_START = date(2017, 12, 1)
TRAINING_DATE_END = date(2018, 11, 30)

SEASON_BY_MONTH = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Autumn",
    10: "Autumn",
    11: "Autumn",
}
SEASON_LABELS_KO = {
    "Winter": "겨울",
    "Spring": "봄",
    "Summer": "여름",
    "Autumn": "가을",
}
WEEKDAY_LABELS_KO = (
    "월요일",
    "화요일",
    "수요일",
    "목요일",
    "금요일",
    "토요일",
    "일요일",
)

WEATHER_FEATURES = [
    "Temperature(°C)",
    "Humidity(%)",
    "Wind speed (m/s)",
    "Visibility (10m)",
    "Dew point temperature(°C)",
    "Solar Radiation (MJ/m2)",
    "Rainfall(mm)",
    "Snowfall (cm)",
]

WEATHER_UNITS = {
    "Temperature(°C)": "°C",
    "Humidity(%)": "%",
    "Wind speed (m/s)": "m/s",
    "Visibility (10m)": "10m 단위",
    "Dew point temperature(°C)": "°C",
    "Solar Radiation (MJ/m2)": "MJ/m²",
    "Rainfall(mm)": "mm",
    "Snowfall (cm)": "cm",
}


@dataclass
class PredictionRequest:
    """CLI에서 받은 조건을 보관합니다."""

    event_date: date
    hour: int
    is_operating: bool
    weather: dict[str, float | int] = field(default_factory=dict)
    holiday: str | None = None
    defaulted_fields: set[str] = field(default_factory=set)


@dataclass
class DailyPredictionRequest:
    """하루 전체 분석에 공통으로 적용하는 날짜와 기상 조건입니다."""

    event_date: date
    is_operating: bool
    weather: dict[str, float | int] = field(default_factory=dict)
    holiday: str | None = None
    defaulted_fields: set[str] = field(default_factory=set)


def load_model_and_metadata() -> tuple[Pipeline, dict[str, Any]]:
    """학습된 Pipeline과 그 입력 계약 정보를 불러옵니다."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"저장된 모델을 찾을 수 없습니다: {MODEL_PATH}")
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(
            f"모델 입력 메타데이터를 찾을 수 없습니다: {METADATA_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    with METADATA_PATH.open("r", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    expected_columns = metadata.get("model_input_columns")
    model_columns = getattr(model, "feature_names_in_", None)
    if not expected_columns or model_columns is None:
        raise ValueError("모델 또는 메타데이터에 입력 변수 목록이 없습니다.")
    if list(model_columns) != expected_columns:
        raise ValueError("모델 입력 변수와 model_metadata.json이 일치하지 않습니다.")
    return model, metadata


def read_date(prompt: str = "날짜 (DD/MM/YYYY, 예: 15/06/2018): ") -> date:
    """올바른 날짜를 받을 때까지 다시 입력을 요청합니다."""
    while True:
        value = input(prompt).strip()
        try:
            return datetime.strptime(value, "%d/%m/%Y").date()
        except ValueError:
            print("날짜 형식이 올바르지 않습니다. 예: 15/06/2018")


def read_integer(
    prompt: str,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """정수 입력을 확인하고 범위를 벗어나면 다시 입력받습니다."""
    while True:
        value = input(prompt).strip()
        try:
            number = int(value)
        except ValueError:
            print("정수로 입력해 주세요.")
            continue

        if minimum is not None and number < minimum:
            print(f"{minimum} 이상의 값을 입력해 주세요.")
            continue
        if maximum is not None and number > maximum:
            print(f"{maximum} 이하의 값을 입력해 주세요.")
            continue
        return number


def read_float(
    prompt: str,
    minimum: float | None = None,
    default: float | None = None,
) -> tuple[float, bool]:
    """실수 입력을 확인합니다. 선택 항목은 빈 입력 시 중앙값을 사용합니다."""
    while True:
        value = input(prompt).strip()
        if not value and default is not None:
            return default, True

        try:
            number = float(value)
        except ValueError:
            print("숫자로 입력해 주세요.")
            continue

        if not math.isfinite(number):
            print("유한한 숫자를 입력해 주세요.")
            continue
        if minimum is not None and number < minimum:
            print(f"{minimum} 이상의 값을 입력해 주세요.")
            continue
        return number, False


def read_operating_status() -> bool:
    """비운영일을 모델 예측과 구분하기 위해 운영 여부를 확인합니다."""
    while True:
        value = input("해당 시간에 서비스가 운영되나요? (1=예, 2=아니요): ").strip()
        if value == "1":
            return True
        if value == "2":
            return False
        print("1 또는 2를 입력해 주세요.")


def read_holiday(metadata: dict[str, Any]) -> str:
    """모델에서 사용한 두 공휴일 범주 중 하나를 명시적으로 입력받습니다."""
    choices = metadata["categorical_choices"]["Holiday"]
    if set(choices) != {"Holiday", "No Holiday"}:
        raise ValueError(f"예상하지 못한 공휴일 범주입니다: {choices}")

    while True:
        value = input(
            "공휴일 여부 (1=공휴일, 2=공휴일 아님): "
        ).strip()
        if value == "1":
            return "Holiday"
        if value == "2":
            return "No Holiday"
        print("1 또는 2를 입력해 주세요.")


def read_training_date() -> date:
    """날짜를 입력받고 학습 기간 바깥이면 예측 범위를 안내합니다."""
    event_date = read_date()
    if not TRAINING_DATE_START <= event_date <= TRAINING_DATE_END:
        print(
            "경고: 입력 날짜가 학습 데이터 기간 "
            f"({TRAINING_DATE_START:%d/%m/%Y}~{TRAINING_DATE_END:%d/%m/%Y}) "
            "밖입니다."
        )
    return event_date


def collect_weather_conditions(
    metadata: dict[str, Any],
    include_solar_radiation: bool = True,
) -> tuple[dict[str, float | int], str, set[str]]:
    """기능 1과 2에서 공통으로 쓰는 기상 조건과 공휴일 정보를 입력받습니다."""
    temperature, _ = read_float("기온 (°C, 예: 18.5): ")
    humidity = read_integer("습도 (0~100%, 예: 55): ", minimum=0, maximum=100)
    rainfall, _ = read_float("강수량 (mm, 예: 0 또는 1.2): ", minimum=0)

    weather: dict[str, float | int] = {
        "Temperature(°C)": temperature,
        "Humidity(%)": humidity,
        "Rainfall(mm)": rainfall,
    }
    defaulted_fields: set[str] = set()

    wind_speed, used_default = read_float(
        "풍속 (m/s, 예: 1.5; Enter=학습 중앙값 1.5): ",
        minimum=0,
        default=OPTIONAL_WEATHER_DEFAULTS["Wind speed (m/s)"],
    )
    weather["Wind speed (m/s)"] = wind_speed
    if used_default:
        defaulted_fields.add("Wind speed (m/s)")

    visibility, used_default = read_integer_or_default(
        "가시거리 (10m 단위, 예: 2000은 20km; Enter=학습 중앙값 1683): ",
        int(OPTIONAL_WEATHER_DEFAULTS["Visibility (10m)"]),
        minimum=0,
    )
    weather["Visibility (10m)"] = visibility
    if used_default:
        defaulted_fields.add("Visibility (10m)")

    dew_point, used_default = read_float(
        "이슬점 (°C, 예: 4.9; Enter=학습 중앙값 4.9): ",
        default=OPTIONAL_WEATHER_DEFAULTS["Dew point temperature(°C)"],
    )
    weather["Dew point temperature(°C)"] = dew_point
    if used_default:
        defaulted_fields.add("Dew point temperature(°C)")

    if include_solar_radiation:
        solar_radiation, used_default = read_float(
            "일사량 (MJ/m², 예: 0.5; Enter=학습 중앙값 0.01): ",
            minimum=0,
            default=OPTIONAL_WEATHER_DEFAULTS["Solar Radiation (MJ/m2)"],
        )
        weather["Solar Radiation (MJ/m2)"] = solar_radiation
        if used_default:
            defaulted_fields.add("Solar Radiation (MJ/m2)")

    snowfall, used_default = read_float(
        "적설량 (cm, 예: 0; Enter=학습 중앙값 0): ",
        minimum=0,
        default=OPTIONAL_WEATHER_DEFAULTS["Snowfall (cm)"],
    )
    weather["Snowfall (cm)"] = snowfall
    if used_default:
        defaulted_fields.add("Snowfall (cm)")

    holiday = read_holiday(metadata)
    return weather, holiday, defaulted_fields


def collect_prediction_request(
    metadata: dict[str, Any],
) -> PredictionRequest:
    """기능 1의 조건을 입력받고 기존의 시간당 예측 흐름을 유지합니다."""
    event_date = read_training_date()
    hour = read_integer("시간 (0~23시, 예: 8): ", minimum=0, maximum=23)
    is_operating = read_operating_status()
    if not is_operating:
        return PredictionRequest(
            event_date=event_date,
            hour=hour,
            is_operating=False,
        )

    weather, holiday, defaulted_fields = collect_weather_conditions(
        metadata,
        include_solar_radiation=True,
    )
    return PredictionRequest(
        event_date=event_date,
        hour=hour,
        is_operating=True,
        weather=weather,
        holiday=holiday,
        defaulted_fields=defaulted_fields,
    )


def collect_daily_prediction_request(
    metadata: dict[str, Any],
) -> DailyPredictionRequest:
    """하루 분석용 날짜와 하루 동안 고정할 조건을 입력받습니다."""
    event_date = read_training_date()
    is_operating = read_operating_status()
    if not is_operating:
        return DailyPredictionRequest(
            event_date=event_date,
            is_operating=False,
        )

    weather, holiday, defaulted_fields = collect_weather_conditions(
        metadata,
        include_solar_radiation=False,
    )
    return DailyPredictionRequest(
        event_date=event_date,
        is_operating=True,
        weather=weather,
        holiday=holiday,
        defaulted_fields=defaulted_fields,
    )


def read_integer_or_default(
    prompt: str,
    default: int,
    minimum: int | None = None,
) -> tuple[int, bool]:
    """정수 선택 입력을 확인하며, 빈 입력에는 학습 중앙값을 적용합니다."""
    while True:
        value = input(prompt).strip()
        if not value:
            return default, True
        try:
            number = int(value)
        except ValueError:
            print("정수로 입력해 주세요.")
            continue
        if minimum is not None and number < minimum:
            print(f"{minimum} 이상의 값을 입력해 주세요.")
            continue
        return number, False


def build_model_input(
    event_date: date,
    hour: int,
    weather: dict[str, float | int],
    holiday: str,
    metadata: dict[str, Any],
) -> pd.DataFrame:
    """날짜에서 파생 피처를 만들고 학습 시점과 같은 열·순서로 구성합니다."""
    season = SEASON_BY_MONTH[event_date.month]
    values: dict[str, str | int | float] = {
        "Hour": hour,
        "Temperature(°C)": float(weather["Temperature(°C)"]),
        "Humidity(%)": int(weather["Humidity(%)"]),
        "Wind speed (m/s)": float(weather["Wind speed (m/s)"]),
        "Visibility (10m)": int(weather["Visibility (10m)"]),
        "Dew point temperature(°C)": float(
            weather["Dew point temperature(°C)"]
        ),
        "Solar Radiation (MJ/m2)": float(weather["Solar Radiation (MJ/m2)"]),
        "Rainfall(mm)": float(weather["Rainfall(mm)"]),
        "Snowfall (cm)": float(weather["Snowfall (cm)"]),
        "is_weekend": int(event_date.weekday() >= 5),
        "Seasons": season,
        "Holiday": holiday,
        "month": str(event_date.month),
        "day_of_week": event_date.strftime("%A"),
    }

    expected_columns = metadata["model_input_columns"]
    missing_columns = set(expected_columns).difference(values)
    if missing_columns:
        raise ValueError(f"모델 입력에 필요한 변수가 없습니다: {sorted(missing_columns)}")

    row = pd.DataFrame(
        [[values[column] for column in expected_columns]],
        columns=expected_columns,
    )
    return row


def warn_out_of_training_range(
    model_input: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    """학습 범위를 벗어난 숫자 입력을 알리되, 사용자가 입력을 유지할 수 있게 합니다."""
    for column, bounds in metadata["numeric_ranges"].items():
        value = float(model_input.iloc[0][column])
        if value < bounds["min"] or value > bounds["max"]:
            label = FEATURE_LABELS.get(column, column)
            print(
                f"경고: {label} 값 {value:g}은 학습 범위 "
                f"{bounds['min']:g}~{bounds['max']:g} 밖입니다."
            )

    for column, choices in metadata["categorical_choices"].items():
        value = str(model_input.iloc[0][column])
        if value not in choices:
            label = FEATURE_LABELS.get(column, column)
            print(
                f"경고: {label} 값 {value}은 학습 데이터에서 보지 못한 범주입니다."
            )


def build_hourly_model_inputs(
    event_date: date,
    weather: dict[str, float | int],
    holiday: str,
    metadata: dict[str, Any],
) -> pd.DataFrame:
    """고정한 하루 기상 조건에 시각별 일사량 중앙값을 넣어 24행을 구성합니다."""
    expected_hours = set(range(24))
    if set(HOURLY_SOLAR_RADIATION_MEDIANS) != expected_hours:
        raise ValueError("시간대별 일사량 대표값은 0시부터 23시까지 필요합니다.")

    hourly_inputs = []
    for hour in range(24):
        hourly_weather = dict(weather)
        hourly_weather["Solar Radiation (MJ/m2)"] = (
            HOURLY_SOLAR_RADIATION_MEDIANS[hour]
        )
        hourly_inputs.append(
            build_model_input(
                event_date=event_date,
                hour=hour,
                weather=hourly_weather,
                holiday=holiday,
                metadata=metadata,
            )
        )
    return pd.concat(hourly_inputs, ignore_index=True)


def predict_rental_counts(
    model: Pipeline,
    model_inputs: pd.DataFrame,
) -> list[int]:
    """Pipeline의 예측값을 확인하고 정수 대여 건수 목록으로 반환합니다."""
    predictions = model.predict(model_inputs)
    if not all(math.isfinite(float(value)) for value in predictions):
        raise ValueError("모델이 유효하지 않은 예측값을 반환했습니다.")
    return [int(round(float(value))) for value in predictions]


def predict_rentals(
    model: Pipeline,
    model_input: pd.DataFrame | None,
    is_operating: bool = True,
) -> int:
    """기능 1을 위한 단일 시간대 예측입니다."""
    if not is_operating:
        return 0
    if model_input is None or len(model_input) != 1:
        raise ValueError("단일 시간대 예측에는 입력 데이터 한 행이 필요합니다.")
    return predict_rental_counts(model, model_input)[0]


def predict_hourly_rentals(
    model: Pipeline,
    model_inputs: pd.DataFrame | None,
    is_operating: bool,
) -> list[int]:
    """운영일은 24개 시간대를 예측하고, 비운영일은 구조적 0으로 처리합니다."""
    if not is_operating:
        return [0] * 24
    if model_inputs is None or len(model_inputs) != 24:
        raise ValueError("시간대별 분석에는 24개 입력 행이 필요합니다.")
    return predict_rental_counts(model, model_inputs)


def create_hourly_results(
    event_date: date,
    predictions: list[int],
) -> pd.DataFrame:
    """날짜, 시간, 예측 대여량을 결과 표로 만듭니다."""
    if len(predictions) != 24:
        raise ValueError("시간대별 예측 결과는 정확히 24개여야 합니다.")
    return pd.DataFrame(
        {
            "Date": [event_date.isoformat()] * 24,
            "Hour": range(24),
            "Predicted Rented Bike Count": predictions,
        }
    )


def print_hourly_summary(hourly_results: pd.DataFrame) -> None:
    """24개 시간대 예측값과 요청된 요약 통계를 출력합니다."""
    demand_column = "Predicted Rented Bike Count"
    maximum = hourly_results.loc[hourly_results[demand_column].idxmax()]
    minimum = hourly_results.loc[hourly_results[demand_column].idxmin()]
    top_three = hourly_results.sort_values(
        [demand_column, "Hour"],
        ascending=[False, True],
    ).head(3)

    print("\n--- 시간대별 예상 대여 건수 ---")
    print(
        hourly_results[["Hour", demand_column]].to_string(
            index=False,
            formatters={demand_column: lambda value: f"{value:,}"},
        )
    )
    print("\n--- 하루 요약 ---")
    print(
        f"최대 수요: {int(maximum['Hour']):02d}:00, "
        f"{int(maximum[demand_column]):,}건"
    )
    print(
        f"최소 수요: {int(minimum['Hour']):02d}:00, "
        f"{int(minimum[demand_column]):,}건"
    )
    print(f"시간당 평균: {hourly_results[demand_column].mean():,.1f}건")
    print(f"24시간 예상 대여 건수 합계: {hourly_results[demand_column].sum():,}건")
    print("수요 상위 3개 시간대:")
    for _, row in top_three.iterrows():
        print(
            f"  {int(row['Hour']):02d}:00 - "
            f"{int(row[demand_column]):,}건"
        )
    print(
        "합계는 예상 대여 건수이며 고유 이용자 수나 실제 자전거 재고가 아닙니다."
    )


def save_hourly_results(hourly_results: pd.DataFrame) -> None:
    """시간대별 CSV와 최대/최소 시각을 강조한 선 그래프를 저장합니다."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    hourly_results.to_csv(HOURLY_CSV_PATH, index=False, encoding="utf-8-sig")

    demand_column = "Predicted Rented Bike Count"
    maximum = hourly_results.loc[hourly_results[demand_column].idxmax()]
    minimum = hourly_results.loc[hourly_results[demand_column].idxmin()]

    figure, axis = plt.subplots(figsize=(11, 6))
    axis.plot(
        hourly_results["Hour"],
        hourly_results[demand_column],
        marker="o",
        color="steelblue",
        label="Predicted Demand",
    )
    axis.scatter(
        maximum["Hour"],
        maximum[demand_column],
        color="green",
        marker="^",
        s=110,
        label="Maximum Demand",
        zorder=3,
    )
    axis.scatter(
        minimum["Hour"],
        minimum[demand_column],
        color="red",
        marker="v",
        s=110,
        label="Minimum Demand",
        zorder=4,
    )
    axis.set_title("Predicted Bike Rental Demand by Hour")
    axis.set_xlabel("Hour of Day")
    axis.set_ylabel("Predicted Rented Bike Count")
    axis.set_xticks(range(24))
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(HOURLY_PLOT_PATH, dpi=150)
    plt.close(figure)


def display_prediction(
    request: PredictionRequest,
    model_input: pd.DataFrame | None,
    prediction: int,
    defaulted_fields: set[str],
) -> None:
    """입력 조건과 예측의 의미를 한국어로 정리해 출력합니다."""
    print("\n--- 입력 조건 ---")
    print(
        f"날짜: {request.event_date:%Y-%m-%d} "
        f"({WEEKDAY_LABELS_KO[request.event_date.weekday()]})"
    )
    print(f"시간: {request.hour}:00")
    print(f"서비스 운영: {'예' if request.is_operating else '아니요'}")

    if model_input is not None:
        row = model_input.iloc[0]
        for column in WEATHER_FEATURES:
            label = FEATURE_LABELS[column]
            unit = WEATHER_UNITS[column]
            value = row[column]
            suffix = " (학습 중앙값 기본값)" if column in defaulted_fields else ""
            print(f"{label}: {value} {unit}{suffix}")
        print(f"계절: {SEASON_LABELS_KO[row['Seasons']]}")
        print(f"공휴일 여부: {'공휴일' if row['Holiday'] == 'Holiday' else '공휴일 아님'}")
        print(f"주말 여부: {'예' if row['is_weekend'] else '아니요'}")

    print("\n--- 예측 결과 ---")
    if request.is_operating:
        print(f"시간당 예상 대여 수요: 약 {prediction:,}대")
    else:
        print("비운영 시간이므로 대여 수요를 0대로 처리했습니다.")
        print("비운영 행은 학습에서 제외됐으며, 학습 데이터의 비운영 대여량은 모두 0이었습니다.")
    print("이 값은 해당 조건의 시간당 전체 대여 수요 추정치이며, 특정 대여소 재고가 아닙니다.")


def run_prediction_feature(
    model: Pipeline,
    metadata: dict[str, Any],
) -> None:
    """기능 1을 실행한 뒤 메인 메뉴로 돌아갑니다."""
    request = collect_prediction_request(metadata)
    model_input: pd.DataFrame | None = None

    if request.is_operating:
        if request.holiday is None:
            raise ValueError("운영일 예측에는 공휴일 여부가 필요합니다.")
        model_input = build_model_input(
            event_date=request.event_date,
            hour=request.hour,
            weather=request.weather,
            holiday=request.holiday,
            metadata=metadata,
        )
        warn_out_of_training_range(model_input, metadata)

    prediction = predict_rentals(
        model=model,
        model_input=model_input,
        is_operating=request.is_operating,
    )
    display_prediction(
        request=request,
        model_input=model_input,
        prediction=prediction,
        defaulted_fields=request.defaulted_fields,
    )


def run_hourly_analysis_feature(
    model: Pipeline,
    metadata: dict[str, Any],
) -> None:
    """기능 2에서 하루의 24개 시간대를 비교하고 결과 파일을 저장합니다."""
    request = collect_daily_prediction_request(metadata)
    hourly_inputs: pd.DataFrame | None = None

    if request.is_operating:
        if request.holiday is None:
            raise ValueError("운영일 분석에는 공휴일 여부가 필요합니다.")
        hourly_inputs = build_hourly_model_inputs(
            event_date=request.event_date,
            weather=request.weather,
            holiday=request.holiday,
            metadata=metadata,
        )
        warn_out_of_training_range(hourly_inputs.iloc[[0]], metadata)

    predictions = predict_hourly_rentals(
        model=model,
        model_inputs=hourly_inputs,
        is_operating=request.is_operating,
    )
    hourly_results = create_hourly_results(request.event_date, predictions)

    print("\n--- 분석 조건 ---")
    print(
        f"날짜: {request.event_date:%Y-%m-%d} "
        f"({WEEKDAY_LABELS_KO[request.event_date.weekday()]})"
    )
    print(f"계절: {SEASON_LABELS_KO[SEASON_BY_MONTH[request.event_date.month]]}")
    print(f"서비스 운영: {'예' if request.is_operating else '아니요'}")
    if request.is_operating:
        print(f"공휴일 여부: {'공휴일' if request.holiday == 'Holiday' else '공휴일 아님'}")
        for column in WEATHER_FEATURES:
            label = FEATURE_LABELS[column]
            if column == "Solar Radiation (MJ/m2)":
                print("일사량: 시간대별 학습 데이터 중앙값 사용")
                continue
            value = request.weather[column]
            unit = WEATHER_UNITS[column]
            suffix = " (학습 중앙값 기본값)" if column in request.defaulted_fields else ""
            print(f"{label}: {value} {unit}{suffix}")
        print(
            "기온·습도·강수량 등 입력한 기상 조건은 하루 동안 고정하고, "
            "일사량만 시간대별 대표값으로 바꿉니다."
        )
        print(
            "따라서 실제 하루의 기상 변화를 예보하는 결과가 아니라 "
            "고정된 기상 조건에서 시간대별 수요를 비교한 결과입니다."
        )
    else:
        print(
            "비운영일의 관측 대여량은 모두 0이었으며 학습에서 제외했으므로, "
            "모델 예측 대신 구조적 0을 표시합니다."
        )

    print_hourly_summary(hourly_results)
    save_hourly_results(hourly_results)
    print(f"시간대별 결과 CSV 저장: {HOURLY_CSV_PATH}")
    print(f"시간대별 그래프 저장: {HOURLY_PLOT_PATH}")


def main() -> None:
    """모델을 한 번 불러오고, 사용자가 종료할 때까지 메뉴를 반복합니다."""
    model, metadata = load_model_and_metadata()
    print("=== 서울 따릉이 대여 수요 예측 ===")
    print("선택 기상 항목의 기본값은 random_state=42 학습 데이터의 중앙값입니다.")

    while True:
        print("\n메뉴")
        print("1. 특정 조건의 대여량 예측")
        print("2. 시간대별 대여 수요 분석")
        print("0. 프로그램 종료")
        choice = input("메뉴 번호를 입력하세요: ").strip()

        if choice == "1":
            run_prediction_feature(model, metadata)
        elif choice == "2":
            run_hourly_analysis_feature(model, metadata)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("메뉴에서 1 또는 0을 선택해 주세요.")


if __name__ == "__main__":
    main()
