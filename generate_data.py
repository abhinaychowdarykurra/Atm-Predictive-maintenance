import numpy as np 
import pandas as pd

def generate_atm_dataset(n_samples: int = 12000 , seed : int = 42) -> pd.DataFrame:
    rng=np.random.default_rng(seed)

    # Simulate 4 ATM hardware telemetry features
    temperature_c = np.clip(rng.normal(loc=39.0, scale=13.0, size=n_samples), 15.0, 85.0).round(1)
    card_reader_jams_24h = np.clip(rng.negative_binomial(n=1, p=0.38, size=n_samples), 0, 20)
    dispenser_errors_24h = np.clip(rng.negative_binomial(n=1, p=0.33, size=n_samples), 0, 25)
    days_since_service = rng.integers(low=1, high=121, size=n_samples)

    # Nonlinear failure risk formula + realistic random noise
    overheat_jam_interaction = np.maximum(0.0, temperature_c - 55.0) * card_reader_jams_24h
    logit = (
        -5.4
        + 0.065 * (temperature_c - 35.0)
        + 0.36 * card_reader_jams_24h
        + 0.28 * dispenser_errors_24h
        + 0.022 * days_since_service
        + 0.015 * overheat_jam_interaction
        + rng.normal(loc=0.0, scale=0.85, size=n_samples)
    )

    # Convert logit to probability using sigmoid, then sample binary outcome (0 or 1)
    failure_prob = 1.0 / (1.0 + np.exp(-logit))
    failure_48h = (rng.random(n_samples) < failure_prob).astype(int)

    df = pd.DataFrame({
        "temperature_c": temperature_c,
        "card_reader_jams_24h": card_reader_jams_24h,
        "dispenser_errors_24h": dispenser_errors_24h,
        "days_since_service": days_since_service,
        "failure_48h": failure_48h,
    })
    return df


if __name__ == "__main__":
    dataset = generate_atm_dataset()
    output_path = "atm_telemetry.csv"
    dataset.to_csv(output_path, index=False)

    failure_rate = dataset["failure_48h"].mean() * 100
    print(f"Saved {len(dataset):,} records to {output_path}")
    print(f"Failure rate (class 1): {failure_rate:.2f}%")
    print(dataset.head())