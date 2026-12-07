from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


# 현재 파일 위치를 기준으로 원본 데이터와 결과 저장 폴더를 찾습니다.
PROJECT_DIR = Path(__file__).resolve().parent
CSV_PATH = PROJECT_DIR / "data" / "SeoulBikeData.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"


def load_data(csv_path: Path) -> pd.DataFrame:
    """CSV를 가능한 인코딩 순서대로 읽고, 실패 시 이유를 보여 줍니다."""
    for encoding in ("utf-8-sig", "latin1"):
        try:
            data = pd.read_csv(csv_path, encoding=encoding)
            print(f"\nCSV encoding: {encoding}")
            return data
        except UnicodeDecodeError:
            continue

    raise UnicodeError(
        "CSV를 utf-8-sig 또는 latin1 인코딩으로 읽지 못했습니다."
    )


def main() -> None:
    # 데이터를 불러오고 실제 열 이름을 확인합니다.
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

    data = load_data(CSV_PATH)
    data.columns = data.columns.str.strip()
    print("\nActual column names:")
    print(data.columns.tolist())

    # 데이터의 기본 구조와 품질을 출력합니다.
    print(f"\nRows: {data.shape[0]:,}")
    print(f"Columns: {data.shape[1]:,}")
    print("\nFirst 5 rows:")
    print(data.head())
    print("\nData types:")
    print(data.dtypes)
    print("\nMissing values by column:")
    print(data.isna().sum())
    print(f"\nDuplicate rows: {data.duplicated().sum():,}")
    print("\nDescriptive statistics:")
    print(data.describe(include="all").transpose())

    # 운영일과 비운영일의 대여량을 나누어 확인합니다.
    functioning_summary = data.groupby("Functioning Day")[
        "Rented Bike Count"
    ].agg(record_count="count", mean_rentals="mean", total_rentals="sum")
    print("\nRentals by functioning day (each record represents one hour):")
    print(functioning_summary)

    non_operating = data.loc[data["Functioning Day"] == "No", "Rented Bike Count"]
    operating = data.loc[data["Functioning Day"] == "Yes", "Rented Bike Count"]
    print(
        "\nNon-operating records with rentals above zero: "
        f"{int((non_operating > 0).sum()):,} of {len(non_operating):,}"
    )
    print(
        "Operating records with rentals above zero: "
        f"{int((operating > 0).sum()):,} of {len(operating):,}"
    )

    # 그래프 파일은 outputs 폴더에 저장합니다.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    hourly_average = data.groupby("Hour", as_index=False)["Rented Bike Count"].mean()
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=hourly_average, x="Hour", y="Rented Bike Count", marker="o")
    plt.title("Average Bike Rentals by Hour")
    plt.xlabel("Hour of Day")
    plt.ylabel("Average Rented Bike Count")
    plt.xticks(range(0, 24))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "average_rentals_by_hour.png", dpi=150)
    plt.close()

    season_order = ["Winter", "Spring", "Summer", "Autumn"]
    season_average = data.groupby("Seasons", as_index=False)["Rented Bike Count"].mean()
    season_average["Seasons"] = pd.Categorical(
        season_average["Seasons"], categories=season_order, ordered=True
    )
    season_average = season_average.sort_values("Seasons")
    plt.figure(figsize=(8, 5))
    sns.barplot(data=season_average, x="Seasons", y="Rented Bike Count")
    plt.title("Average Bike Rentals by Season")
    plt.xlabel("Season")
    plt.ylabel("Average Rented Bike Count")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "average_rentals_by_season.png", dpi=150)
    plt.close()

    temperature_column = "Temperature(°C)"
    plt.figure(figsize=(9, 5))
    sns.scatterplot(
        data=data,
        x=temperature_column,
        y="Rented Bike Count",
        alpha=0.35,
        s=18,
    )
    plt.title("Temperature vs. Bike Rentals")
    plt.xlabel("Temperature (°C)")
    plt.ylabel("Rented Bike Count")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "temperature_vs_rentals.png", dpi=150)
    plt.close()

    numeric_data = data.select_dtypes(include="number")
    plt.figure(figsize=(12, 9))
    sns.heatmap(
        numeric_data.corr(),
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
        square=True,
    )
    plt.title("Correlation Heatmap of Numeric Variables")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "numeric_correlation_heatmap.png", dpi=150)
    plt.close()

    # 주요 통계 결과를 초보자도 읽기 쉬운 한국어로 정리합니다.
    peak_hour = hourly_average.loc[hourly_average["Rented Bike Count"].idxmax()]
    highest_season = season_average.loc[
        season_average["Rented Bike Count"].idxmax()
    ]
    temperature_correlation = data[temperature_column].corr(
        data["Rented Bike Count"]
    )
    print("\n=== 쉬운 말로 보는 주요 결과 ===")
    print(
        f"- 전체 {len(data):,}개 기록(시간 단위)과 "
        f"{data.shape[1]}개 열이 있습니다."
    )
    print(
        f"- 시간대 평균 대여량은 {int(peak_hour['Hour'])}시에 "
        f"가장 높고, 약 {peak_hour['Rented Bike Count']:.1f}대입니다."
    )
    print(
        f"- 계절별 평균 대여량은 {highest_season['Seasons']}에 가장 높고, "
        f"약 {highest_season['Rented Bike Count']:.1f}대입니다."
    )
    print(
        f"- 기온과 대여량의 상관계수는 {temperature_correlation:.2f}입니다. "
        "1에 가까울수록 함께 증가하는 경향, -1에 가까울수록 반대 경향을 뜻합니다."
    )
    print(
        f"- 비운영 기록은 {len(non_operating):,}개이며 이 중 대여량이 0보다 큰 "
        f"기록은 {int((non_operating > 0).sum()):,}개입니다. "
        "각 행이 하루가 아니라 한 시간 기록이라는 점에 유의하세요."
    )
    print(f"- 그래프 4개를 다음 폴더에 저장했습니다: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
