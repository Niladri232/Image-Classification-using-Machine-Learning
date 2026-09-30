import argparse
import sys
from pathlib import Path

# Allow execution as: python scripts\run_experiment.py
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train import run_experiment


def main():
    parser = argparse.ArgumentParser(
        description="Run the Hollywood Celebrity classical ML experiment."
    )

    parser.add_argument(
        "--data",
        required=True,
        help="Path to the celebrity dataset.",
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Fraction of data reserved for testing.",
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed.",
    )

    args = parser.parse_args()

    if not 0.0 < args.test_size < 1.0:
        raise ValueError("--test-size must be between 0 and 1.")

    run_experiment(
        dataset_dir=args.data,
        test_size=args.test_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
