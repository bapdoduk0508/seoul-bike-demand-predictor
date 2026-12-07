import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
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

ENGLISH_WEEKDAY_NAMES = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)

# 이 값은 random_state=42로 나눈 학습 데이터의 실제 중앙값입니다.
# 사용자가 쉽게 알기 어려운 기상 항목에서 Enter를 누르면 이 값을 사용합니다.
OPTIONAL_WEATHER_DEFAULTS = {
    "Wind speed (m/s)": 1.5,
    "Visibility (10m)": 1683,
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
WEATHER_SCENARIO_CSV_PATH = OUTPUT_DIR / "weather_scenario_comparison.csv"
WEATHER_SCENARIO_PLOT_PATH = OUTPUT_DIR / "weather_scenario_comparison.png"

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

# 1~99 백분위 범위로, 학습 데이터에서 계절별로 매우 이례적인 기상값을 알립니다.
SEASONAL_WEATHER_RANGES = {
    "Autumn": {
        "Temperature(°C)": (-0.4, 27.9),
        "Humidity(%)": (21.0, 97.0),
        "Wind speed (m/s)": (0.0, 4.443),
        "Visibility (10m)": (246.71, 2000.0),
        "Dew point temperature(°C)": (-14.786, 20.443),
        "Solar Radiation (MJ/m2)": (0.0, 2.8443),
        "Rainfall(mm)": (0.0, 4.0),
        "Snowfall (cm)": (0.0, 3.0),
    },
    "Spring": {
        "Temperature(°C)": (0.1, 26.055),
        "Humidity(%)": (14.0, 98.0),
        "Wind speed (m/s)": (0.3, 4.9),
        "Visibility (10m)": (137.7, 2000.0),
        "Dew point temperature(°C)": (-13.1, 21.2),
        "Solar Radiation (MJ/m2)": (0.0, 3.2565),
        "Rainfall(mm)": (0.0, 3.5),
        "Snowfall (cm)": (0.0, 0.0),
    },
    "Summer": {
        "Temperature(°C)": (17.904, 37.248),
        "Humidity(%)": (29.0, 97.0),
        "Wind speed (m/s)": (0.1, 3.9),
        "Visibility (10m)": (215.56, 2000.0),
        "Dew point temperature(°C)": (7.9, 25.3),
        "Solar Radiation (MJ/m2)": (0.0, 3.2496),
        "Rainfall(mm)": (0.0, 6.5),
        "Snowfall (cm)": (0.0, 0.0),
    },
    "Winter": {
        "Temperature(°C)": (-15.7, 7.7),
        "Humidity(%)": (17.0, 93.86),
        "Wind speed (m/s)": (0.0, 4.8),
        "Visibility (10m)": (122.12, 2000.0),
        "Dew point temperature(°C)": (-28.2, 2.6),
        "Solar Radiation (MJ/m2)": (0.0, 2.2386),
        "Rainfall(mm)": (0.0, 0.4),
        "Snowfall (cm)": (0.0, 3.7),
    },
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


@dataclass
class WeatherScenario:
    """이름과 기상 입력을 묶어 기상 조건별 비교에 사용합니다."""

    name: str
    weather: dict[str, float | int]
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
    maximum: float | None = None,
) -> tuple[float, bool]:
    """실수 입력을 확인하고, 빈 입력에는 지정된 기본값을 적용합니다."""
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
        if maximum is not None and number > maximum:
            print(f"{maximum} 이하의 값을 입력해 주세요.")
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
    temperature, _ = read_float(
        "기온 (-100~60°C, 예: 18.5): ",
        minimum=-100,
        maximum=60,
    )
    humidity = read_integer(
        "습도 (1~100%, 예: 55): ",
        minimum=1,
        maximum=100,
    )
    rainfall, _ = read_float("강수량 (mm, 예: 0 또는 1.2): ", minimum=0)
    dew_point = calculate_dew_point(temperature, humidity)
    print(f"이슬점은 기온·습도로 계산했습니다: {dew_point:.1f}°C")

    weather: dict[str, float | int] = {
        "Temperature(°C)": temperature,
        "Humidity(%)": humidity,
        "Dew point temperature(°C)": dew_point,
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


def read_scenario_name(existing_names: set[str]) -> str:
    """비교표와 그래프에 표시할 비어 있지 않은 고유 이름을 받습니다."""
    while True:
        name = input("시나리오 이름 (예: 기준, 더운 날): ").strip()
        if not name:
            print("시나리오 이름을 입력해 주세요.")
        elif name.casefold() in existing_names:
            print("이미 사용한 이름입니다. 다른 이름을 입력해 주세요.")
        else:
            return name


def read_scenario_float(
    label: str,
    unit: str,
    previous_value: float | None,
    initial_default: float | None = None,
    minimum: float | None = None,
    maximum: float | None = None,
) -> tuple[float, bool]:
    """이전 시나리오 값 또는 명시된 학습 중앙값을 기본으로 실수를 받습니다."""
    if previous_value is not None:
        default = previous_value
        suffix = f"Enter=이전 값 {previous_value:g}"
    elif initial_default is not None:
        default = initial_default
        suffix = f"Enter=학습 기본값 {initial_default:g}"
    else:
        default = None
        suffix = "필수 입력"

    prompt = f"{label} ({unit}, {suffix}): "
    value, used_default = read_float(
        prompt,
        minimum=minimum,
        default=default,
        maximum=maximum,
    )
    return value, previous_value is None and used_default


def read_scenario_integer(
    label: str,
    unit: str,
    previous_value: int | None,
    initial_default: int | None = None,
    minimum: int | None = None,
    maximum: int | None = None,
) -> tuple[int, bool]:
    """이전 시나리오 값 또는 학습 중앙값을 기본으로 정수를 받습니다."""
    if previous_value is not None:
        default = previous_value
        suffix = f"Enter=이전 값 {previous_value}"
    elif initial_default is not None:
        default = initial_default
        suffix = f"Enter=학습 기본값 {initial_default}"
    else:
        default = None
        suffix = "필수 입력"

    prompt = f"{label} ({unit}, {suffix}): "
    if default is None:
        return read_integer(prompt, minimum, maximum), False

    value, used_default = read_integer_or_default(
        prompt,
        default=default,
        minimum=minimum,
        maximum=maximum,
    )
    return value, previous_value is None and used_default


def calculate_dew_point(temperature: float, humidity: int) -> float:
    """기온과 상대습도로 이슬점을 계산해 서로 모순되는 입력을 방지합니다."""
    if not math.isfinite(temperature):
        raise ValueError("이슬점 계산에는 유한한 기온이 필요합니다.")
    if not 1 <= humidity <= 100:
        raise ValueError("이슬점 계산에는 습도 1~100%가 필요합니다.")

    magnus_a = 17.27
    magnus_b = 237.7
    if temperature <= -magnus_b:
        raise ValueError("이슬점 계산에 사용할 수 없는 기온입니다.")
    relative_humidity = humidity / 100
    gamma = (
        magnus_a * temperature / (magnus_b + temperature)
        + math.log(relative_humidity)
    )
    dew_point = magnus_b * gamma / (magnus_a - gamma)
    return min(temperature, dew_point)


def collect_weather_scenario(
    name: str,
    hour: int,
    previous_weather: dict[str, float | int] | None = None,
) -> WeatherScenario:
    """각 시나리오의 기상 조건을 받으며 Enter로 이전 조건을 유지합니다."""
    previous = previous_weather or {}
    defaulted_fields: set[str] = set()

    temperature, used_default = read_scenario_float(
        "기온",
        "°C",
        previous.get("Temperature(°C)"),
        minimum=-100,
        maximum=60,
    )
    if used_default:
        defaulted_fields.add("Temperature(°C)")

    previous_humidity = previous.get("Humidity(%)")
    humidity_prompt = (
        f"습도 (1~100%, Enter=이전 값 {int(previous_humidity)}): "
        if previous_humidity is not None
        else "습도 (1~100%, 필수 입력): "
    )
    if previous_humidity is None:
        humidity = read_integer(humidity_prompt, minimum=1, maximum=100)
    else:
        humidity, _ = read_integer_or_default(
            humidity_prompt,
            default=int(previous_humidity),
            minimum=1,
            maximum=100,
        )

    dew_point = calculate_dew_point(temperature, humidity)
    print(f"이슬점은 기온·습도로 계산했습니다: {dew_point:.1f}°C")

    rainfall, used_default = read_scenario_float(
        "강수량",
        "mm",
        previous.get("Rainfall(mm)"),
        minimum=0,
    )
    if used_default:
        defaulted_fields.add("Rainfall(mm)")

    wind_speed, used_default = read_scenario_float(
        "풍속",
        "m/s",
        previous.get("Wind speed (m/s)"),
        initial_default=OPTIONAL_WEATHER_DEFAULTS["Wind speed (m/s)"],
        minimum=0,
    )
    if used_default:
        defaulted_fields.add("Wind speed (m/s)")

    visibility, used_default = read_scenario_integer(
        "가시거리",
        "10m 단위",
        (
            int(previous["Visibility (10m)"])
            if "Visibility (10m)" in previous
            else None
        ),
        initial_default=int(OPTIONAL_WEATHER_DEFAULTS["Visibility (10m)"]),
        minimum=0,
    )
    if used_default:
        defaulted_fields.add("Visibility (10m)")

    solar_radiation, used_default = read_scenario_float(
        "일사량",
        "MJ/m²",
        previous.get("Solar Radiation (MJ/m2)"),
        initial_default=HOURLY_SOLAR_RADIATION_MEDIANS[hour],
        minimum=0,
    )
    if used_default:
        defaulted_fields.add("Solar Radiation (MJ/m2)")

    snowfall, used_default = read_scenario_float(
        "적설량",
        "cm",
        previous.get("Snowfall (cm)"),
        initial_default=OPTIONAL_WEATHER_DEFAULTS["Snowfall (cm)"],
        minimum=0,
    )
    if used_default:
        defaulted_fields.add("Snowfall (cm)")

    weather: dict[str, float | int] = {
        "Temperature(°C)": temperature,
        "Humidity(%)": humidity,
        "Wind speed (m/s)": wind_speed,
        "Visibility (10m)": visibility,
        "Dew point temperature(°C)": dew_point,
        "Solar Radiation (MJ/m2)": solar_radiation,
        "Rainfall(mm)": rainfall,
        "Snowfall (cm)": snowfall,
    }
    return WeatherScenario(name, weather, defaulted_fields)


def read_integer_or_default(
    prompt: str,
    default: int,
    minimum: int | None = None,
    maximum: int | None = None,
) -> tuple[int, bool]:
    """정수 입력을 확인하고, 빈 입력에는 지정된 기본값을 적용합니다."""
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
        if maximum is not None and number > maximum:
            print(f"{maximum} 이하의 값을 입력해 주세요.")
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
        "day_of_week": ENGLISH_WEEKDAY_NAMES[event_date.weekday()],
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


def warn_seasonal_weather_ranges(
    model_input: pd.DataFrame,
    event_date: date,
    scenario_name: str,
) -> None:
    """계절별 학습 분포의 1~99백분위를 벗어난 기상값을 알립니다."""
    season = SEASON_BY_MONTH[event_date.month]
    seasonal_ranges = SEASONAL_WEATHER_RANGES[season]
    for column, (lower, upper) in seasonal_ranges.items():
        value = float(model_input.iloc[0][column])
        if value < lower or value > upper:
            label = FEATURE_LABELS[column]
            print(
                f"경고 [{scenario_name}]: {season} 계절의 {label} {value:g}은 "
                f"학습 데이터 1~99백분위 범위 {lower:g}~{upper:g} 밖입니다."
            )


def create_weather_scenario_results(
    scenarios: list[WeatherScenario],
    predictions: list[int],
    event_date: date,
    hour: int,
    holiday: str,
) -> pd.DataFrame:
    """공통 날짜·시간 조건과 기준 시나리오 대비 차이를 결과 표로 만듭니다."""
    if not 2 <= len(scenarios) <= 5 or len(scenarios) != len(predictions):
        raise ValueError("2~5개 시나리오와 각 시나리오의 예측값이 필요합니다.")

    baseline_prediction = predictions[0]
    season = SEASON_BY_MONTH[event_date.month]
    records: list[dict[str, Any]] = []
    for index, (scenario, prediction) in enumerate(zip(scenarios, predictions)):
        difference = prediction - baseline_prediction
        percentage = (
            None
            if baseline_prediction == 0
            else difference / baseline_prediction * 100
        )
        records.append(
            {
                "Scenario": scenario.name,
                "Is baseline": index == 0,
                "Date": event_date.isoformat(),
                "Hour": hour,
                "Seasons": season,
                "Holiday": holiday,
                **scenario.weather,
                "Predicted Rented Bike Count": prediction,
                "Difference vs Baseline": difference,
                "Change vs Baseline (%)": percentage,
            }
        )
    return pd.DataFrame(records)


def display_weather_scenario_results(
    results: pd.DataFrame,
    scenarios: list[WeatherScenario],
    event_date: date,
    hour: int,
    holiday: str,
) -> None:
    """시나리오별 입력 기상 조건과 기준 대비 예측 차이를 출력합니다."""
    demand_column = "Predicted Rented Bike Count"
    maximum_index = int(results[demand_column].idxmax())
    minimum_index = int(results[demand_column].idxmin())
    maximum = results.loc[maximum_index]
    minimum = results.loc[minimum_index]

    print("\n--- 모든 시나리오에 공통인 조건 ---")
    print(
        f"날짜: {event_date:%Y-%m-%d} "
        f"({WEEKDAY_LABELS_KO[event_date.weekday()]})"
    )
    print(f"시간: {hour:02d}:00")
    print(f"계절: {SEASON_LABELS_KO[SEASON_BY_MONTH[event_date.month]]}")
    print(f"공휴일 여부: {'공휴일' if holiday == 'Holiday' else '공휴일 아님'}")

    print("\n--- 기상 시나리오별 결과 ---")
    for index, (scenario, row) in enumerate(zip(scenarios, results.to_dict("records"))):
        baseline_label = " (기준)" if index == 0 else ""
        print(f"\n[{scenario.name}]{baseline_label}")
        for column in WEATHER_FEATURES:
            value = scenario.weather[column]
            if column == "Dew point temperature(°C)":
                suffix = " (기온·습도에서 계산)"
            else:
                suffix = (
                    " (학습 중앙값 기본값)"
                    if column in scenario.defaulted_fields
                    else ""
                )
            print(
                f"  {FEATURE_LABELS[column]}: "
                f"{value:g} {WEATHER_UNITS[column]}{suffix}"
            )
        print(f"  예상 시간당 대여량: {int(row[demand_column]):,}건")
        print(f"  기준 대비 차이: {int(row['Difference vs Baseline']):+,}건")
        percentage = row["Change vs Baseline (%)"]
        if percentage is None or pd.isna(percentage):
            print("  기준 대비 변화율: 계산 불가 (기준 예측값이 0건)")
        else:
            print(f"  기준 대비 변화율: {float(percentage):+.1f}%")

    print("\n--- 비교 요약 ---")
    print(
        f"예상 대여량이 가장 높은 조건: {maximum['Scenario']} "
        f"({int(maximum[demand_column]):,}건)"
    )
    print(
        f"예상 대여량이 가장 낮은 조건: {minimum['Scenario']} "
        f"({int(minimum[demand_column]):,}건)"
    )
    print(
        f"최대·최소 예상 대여량 차이: "
        f"{int(maximum[demand_column]) - int(minimum[demand_column]):,}건"
    )
    print(
        "이 결과는 학습된 모델의 조건부 예측 비교이며, "
        "기상 조건과 대여량 사이의 인과관계를 증명하지 않습니다."
    )


def find_korean_font() -> str | None:
    """그래프에서 사용할 수 있는 설치된 한글 글꼴을 찾습니다."""
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font_name in ("Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"):
        if font_name in available_fonts:
            return font_name
    return None


def save_weather_scenario_results(results: pd.DataFrame) -> bool:
    """비교 CSV와 최고·최저 막대를 구분한 그래프를 저장합니다."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(
        WEATHER_SCENARIO_CSV_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    demand_column = "Predicted Rented Bike Count"
    values = results[demand_column].astype(int).tolist()
    maximum_index = int(results[demand_column].idxmax())
    minimum_index = int(results[demand_column].idxmin())
    if len(set(values)) == 1:
        colors = ["darkorange"] * len(results)
        legend_handles = [
            Patch(color="darkorange", label="Highest and Lowest Demand (Tie)")
        ]
    else:
        colors = ["steelblue"] * len(results)
        colors[maximum_index] = "forestgreen"
        colors[minimum_index] = "crimson"
        legend_handles = [
            Patch(color="forestgreen", label="Highest Demand"),
            Patch(color="crimson", label="Lowest Demand"),
        ]

    korean_font = find_korean_font()
    labels = (
        results["Scenario"].astype(str).tolist()
        if korean_font
        else [f"Scenario {index + 1}" for index in range(len(results))]
    )
    with plt.rc_context(
        {
            "font.family": korean_font or "DejaVu Sans",
            "axes.unicode_minus": False,
        }
    ):
        figure, axis = plt.subplots(figsize=(10, 6))
        bars = axis.bar(labels, values, color=colors)
        axis.bar_label(
            bars,
            labels=[f"{value:,}" for value in values],
            padding=4,
        )
        axis.set_title("Weather Scenario Demand Comparison")
        axis.set_xlabel("Weather Scenario")
        axis.set_ylabel("Predicted Rented Bike Count")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.legend(handles=legend_handles)
        figure.tight_layout()
        figure.savefig(WEATHER_SCENARIO_PLOT_PATH, dpi=150)
        plt.close(figure)
    return korean_font is not None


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
            if column == "Dew point temperature(°C)":
                suffix = " (기온·습도에서 계산)"
            else:
                suffix = (
                    " (학습 중앙값 기본값)"
                    if column in defaulted_fields
                    else ""
                )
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
            if column == "Dew point temperature(°C)":
                suffix = " (기온·습도에서 계산)"
            else:
                suffix = (
                    " (학습 중앙값 기본값)"
                    if column in request.defaulted_fields
                    else ""
                )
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


def run_weather_scenario_feature(
    model: Pipeline,
    metadata: dict[str, Any],
) -> None:
    """공통 날짜·시간 조건에서 기상 시나리오를 비교합니다."""
    event_date = read_training_date()
    hour = read_integer("시간 (0~23시, 예: 8): ", minimum=0, maximum=23)
    is_operating = read_operating_status()
    if not is_operating:
        print(
            "비운영일은 학습에서 제외됐고 관측 대여량이 모두 0이므로 "
            "기상 시나리오 모델 비교를 수행하지 않습니다."
        )
        return

    holiday = read_holiday(metadata)
    scenario_count = read_integer(
        "비교할 기상 시나리오 수 (2~5개): ",
        minimum=2,
        maximum=5,
    )
    scenarios: list[WeatherScenario] = []
    normalized_names: set[str] = set()
    previous_weather: dict[str, float | int] | None = None

    for index in range(scenario_count):
        print(f"\n--- 시나리오 {index + 1}/{scenario_count} ---")
        name = read_scenario_name(normalized_names)
        normalized_names.add(name.casefold())
        scenario = collect_weather_scenario(
            name=name,
            hour=hour,
            previous_weather=previous_weather,
        )
        scenarios.append(scenario)
        previous_weather = scenario.weather

    scenario_inputs: list[pd.DataFrame] = []
    for scenario in scenarios:
        model_input = build_model_input(
            event_date=event_date,
            hour=hour,
            weather=scenario.weather,
            holiday=holiday,
            metadata=metadata,
        )
        warn_out_of_training_range(model_input, metadata)
        warn_seasonal_weather_ranges(model_input, event_date, scenario.name)
        scenario_inputs.append(model_input)

    combined_inputs = pd.concat(scenario_inputs, ignore_index=True)
    predictions = predict_rental_counts(model, combined_inputs)
    results = create_weather_scenario_results(
        scenarios=scenarios,
        predictions=predictions,
        event_date=event_date,
        hour=hour,
        holiday=holiday,
    )
    display_weather_scenario_results(
        results=results,
        scenarios=scenarios,
        event_date=event_date,
        hour=hour,
        holiday=holiday,
    )
    has_korean_font = save_weather_scenario_results(results)
    print(f"\n기상 시나리오 비교 CSV 저장: {WEATHER_SCENARIO_CSV_PATH}")
    print(f"기상 시나리오 비교 그래프 저장: {WEATHER_SCENARIO_PLOT_PATH}")
    if not has_korean_font:
        print(
            "경고: 사용할 한글 글꼴이 없어 그래프에는 시나리오 이름 대신 "
            "Scenario 1, Scenario 2 등의 번호를 표시했습니다. CSV에는 원래 이름이 저장됐습니다."
        )


def main() -> None:
    """모델을 한 번 불러오고, 사용자가 종료할 때까지 메뉴를 반복합니다."""
    model, metadata = load_model_and_metadata()
    print("=== 서울 따릉이 대여 수요 예측 ===")
    print("선택 기상 항목의 기본값은 random_state=42 학습 데이터의 중앙값입니다.")

    while True:
        print("\n메뉴")
        print("1. 특정 조건의 대여량 예측")
        print("2. 시간대별 대여 수요 분석")
        print("3. 기상 조건별 대여 수요 비교")
        print("0. 프로그램 종료")
        choice = input("메뉴 번호를 입력하세요: ").strip()

        if choice == "1":
            run_prediction_feature(model, metadata)
        elif choice == "2":
            run_hourly_analysis_feature(model, metadata)
        elif choice == "3":
            run_weather_scenario_feature(model, metadata)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("메뉴에서 1, 2, 3 또는 0을 선택해 주세요.")


if __name__ == "__main__":
    main()
