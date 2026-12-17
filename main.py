"""End-to-end CLI entrypoint for the Neuro-Fuzzy Bike-Sharing Fleet System (Member 5).

Draws the full execution flow across all project stages:
    1. ``preprocess`` : Load, encode, split (whole-day seasonal), and scale dataset (Member 3)
    2. ``train``      : Train Linear Baseline + tune/save Part 1 NN model (Member 3)
    3. ``demo``       : Run interactive single-hour NN -> Fuzzy rebalancing decision (Member 4)
    4. ``simulate``   : Compare No Rebalancing vs. Fixed-Threshold vs. NN -> Fuzzy (Member 4)
    5. ``plot``       : Generate report-ready charts into ``outputs/`` (Member 5)

Usage:
    python main.py                  # Run full pipeline (skips unimplemented pillars gracefully)
    python main.py --stage train    # Run preprocessing, baseline, and NN training only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from data.preprocessing import (
    DEFAULT_PREPROCESSOR_PATH,
    DEFAULT_RAW_DATA_PATH,
    prepare_datasets,
)
from hybrid_system import (
    DEFAULT_MODEL_PATH,
    DEFAULT_RESULTS_PATH,
    DEFAULT_SIMULATION_RESULTS_PATH,
    FleetRebalancingFIS,
    FleetSimulation,
    NeuroFuzzyFleetSystem,
    run_training_pipeline,
)
from plots import DEFAULT_OUTPUT_DIR, generate_all_plots

# Representative rush-hour scenario for the CLI live demo.
SAMPLE_RUSH_HOUR_SCENARIO: dict[str, Any] = {
    "hour": 18,
    "temperature": 22.0,
    "humidity": 55.0,
    "wind_speed": 1.8,
    "visibility": 1800.0,
    "solar_radiation": 0.45,
    "rainfall": 0.0,
    "snowfall": 0.0,
    "season": "Spring",
    "holiday": "No Holiday",
    "functioning_day": "Yes",
}


def run_preprocess_stage() -> None:
    """Stage 1 (Member 3): Prepare whole-day seasonal splits and save scalers."""
    print("\n[Stage 1/5] Preprocessing & Whole-Day Seasonal Split")
    bundle = prepare_datasets(
        filepath=DEFAULT_RAW_DATA_PATH,
        save_preprocessor_path=DEFAULT_PREPROCESSOR_PATH,
    )
    print(f"  Engineered features ({bundle.input_dim}): {', '.join(bundle.feature_names)}")
    print(json.dumps(bundle.split_summary(), indent=2))


def run_train_stage() -> dict[str, Any]:
    """Stage 2 (Member 3): Train Linear Regression baseline and Part 1 NN."""
    print("\n[Stage 2/5] Model Training & Baseline Comparison")
    return run_training_pipeline(
        raw_data_path=DEFAULT_RAW_DATA_PATH,
        preprocessor_path=DEFAULT_PREPROCESSOR_PATH,
        model_path=DEFAULT_MODEL_PATH,
        results_path=DEFAULT_RESULTS_PATH,
        verbose=True,
    )


def run_demo_stage() -> None:
    """Stage 3 (Member 4): Single-hour NN -> Fuzzy rebalancing decision demo."""
    print("\n[Stage 3/5] Live Neuro-Fuzzy Rebalancing Decision Demo")
    try:
        system = NeuroFuzzyFleetSystem.from_saved(
            model_path=DEFAULT_MODEL_PATH,
            preprocessor_path=DEFAULT_PREPROCESSOR_PATH,
        )
        decision = system.decide_rebalancing(
            record=SAMPLE_RUSH_HOUR_SCENARIO,
            current_bikes=6,
            station_capacity=40,
        )
        print(
            f"  Scenario: Spring 18:00, 22°C, clear weather | Station Stock: 6/40 (15.0%)\n"
            f"  -> Predicted Demand : {decision.predicted_demand:.1f} bikes/hr\n"
            f"  -> Priority Index   : {decision.priority_index:.1f} / 100\n"
            f"  -> Action           : {decision.action} "
            f"(restock +{decision.recommended_restock_bikes} bikes)"
        )
    except NotImplementedError as exc:
        print(f"  [PENDING] {exc}")
    except FileNotFoundError as exc:
        print(f"  [PENDING] Saved model not ready yet: {exc}")


def run_simulate_stage() -> None:
    """Stage 4 (Member 4): Compare fleet rebalancing policies over intact test days."""
    print("\n[Stage 4/5] Fleet Rebalancing Simulation (No Rebalancing vs. Fixed vs. NN -> Fuzzy)")
    try:
        bundle = prepare_datasets(filepath=DEFAULT_RAW_DATA_PATH)
        system = NeuroFuzzyFleetSystem.from_saved(
            model_path=DEFAULT_MODEL_PATH,
            preprocessor_path=DEFAULT_PREPROCESSOR_PATH,
        )
        predicted_demands = system.predict_demand(
            bundle.X_test,
            is_functioning_day=bundle.test_metadata["is_functioning_day"].to_numpy(),
        )
        simulator = FleetSimulation()
        comparison = simulator.compare_policies(
            test_metadata=bundle.test_metadata,
            predicted_demands=predicted_demands,
            fis=system.fis,
        )
        FleetSimulation.save_results(comparison, DEFAULT_SIMULATION_RESULTS_PATH)
        for policy_name, metrics in comparison.items():
            print(
                f"  - {policy_name:<18s} | Lost Rides: {metrics.total_unmet_demand:8.1f} | "
                f"Truck Dispatches: {metrics.total_truck_dispatches:4d} | "
                f"Stockout Hours: {metrics.stockout_hours:4d}"
            )
    except NotImplementedError as exc:
        print(f"  [PENDING] {exc}")
    except FileNotFoundError as exc:
        print(f"  [PENDING] Saved model not ready yet: {exc}")


def run_plot_stage() -> None:
    """Stage 5 (Member 5): Generate report-ready visualizations into outputs/."""
    print("\n[Stage 5/5] Generating Report Figures")
    try:
        fis = FleetRebalancingFIS()
        generated = generate_all_plots(
            results_path=DEFAULT_RESULTS_PATH,
            simulation_results_path=DEFAULT_SIMULATION_RESULTS_PATH,
            fis=fis,
            output_dir=DEFAULT_OUTPUT_DIR,
        )
        print(f"  Generated {len(generated)} plots in {Path(DEFAULT_OUTPUT_DIR)}/")
    except NotImplementedError as exc:
        print(f"  [PENDING] {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smart Bike-Sharing Demand Forecasting & Fleet Rebalancing System (NN -> Fuzzy)"
    )
    parser.add_argument(
        "--stage",
        choices=("preprocess", "train", "demo", "simulate", "plot", "all"),
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stage = args.stage

    if stage == "preprocess":
        run_preprocess_stage()
    elif stage == "train":
        run_train_stage()
    elif stage == "demo":
        run_demo_stage()
    elif stage == "simulate":
        run_simulate_stage()
    elif stage == "plot":
        run_plot_stage()
    else:
        run_preprocess_stage()
        run_train_stage()
        run_demo_stage()
        run_simulate_stage()
        run_plot_stage()


if __name__ == "__main__":
    main()
