"""Run the assays, output-stability checks and main figures on CPU."""

from pathlib import Path
import argparse, subprocess, sys, hashlib
import pandas as pd

root = Path(__file__).resolve().parent


def execute(name, *options):
    print(f"\nRunning {name}", flush=True)
    subprocess.run(
        [sys.executable, str(root / "code" / f"{name}.py"), *options],
        cwd=root,
        check=True,
    )


def compare(directory):
    expected = root / "reference"
    for p in sorted(expected.iterdir()):
        if not p.is_file():
            continue
        name = p.name
        if name in ["aMe26.csv", "timing.csv", "assays102.csv"]:
            continue
        if (
            name
            in [
                "repeatability.csv",
                "margins.csv",
                "silent.csv",
                "input_means.csv",
                "choice.csv",
                "extension.csv",
                "odour_rank.csv",
            ]
            or directory == "full"
        ):
            a, b = pd.read_csv(p), pd.read_csv(root / "results" / name)
            pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-9, rtol=1e-8)
            print(f"OK  {name} ({len(a)} rows)")
    if directory == "full":
        f = root / "results"
        num = pd.read_csv(f / "numerics.csv")
        assert (
            num.comparisons.sum() == 24180
            and (num[["count_errors", "first_errors"]] == 0).all().all()
        )
        trial = pd.read_csv(f / "trial_times.csv.gz")
        pd.testing.assert_frame_equal(
            trial.query("input=='DP1m_adPN' and output=='MBON07'").reset_index(
                drop=True
            ),
            pd.read_csv(expected / "timing.csv"),
        )
        assert len(trial.query("input!='aMe26'")) == 121650
        v = (
            pd.read_csv(f / "route_activity.csv.gz")
            .query("input=='aMe26'")
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(v, pd.read_csv(expected / "aMe26.csv"))
        cells = pd.read_csv(f / "contacts.csv.gz")
        roster = pd.read_csv(f / "atlas114.csv")
        active = cells.merge(
            roster[["side", "input", "output"]],
            on=["side", "input", "output"],
            validate="m:1",
        )
        assert len(active) == 38578
        assert len(active.query("side!='HR'")[["side", "kc"]].drop_duplicates()) == 5048
        print("OK  numerical checks, cell memberships and timing records")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "mode",
        choices=["quick", "assays", "network", "full"],
        nargs="?",
        default="quick",
    )
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to retain assertions.")
    for line in (root / "SHA256SUMS").read_text().splitlines():
        hash_, rel = line.split("  ", 1)
        if hashlib.sha256((root / rel).read_bytes()).hexdigest() != hash_:
            raise ValueError("Reference or input changed: " + rel)
    execute("assays")
    if args.mode == "assays":
        return
    if args.mode in ("network", "full"):
        execute("assay_network")
    if args.mode == "network":
        return
    if args.mode == "full":
        for step in (
            "experiment",
            "stress",
            "confirm",
            "analyse",
            "compare",
            "baseline",
            "dp_probe",
        ):
            execute(step)
    flag = ["--fresh"] if args.mode == "full" else []
    execute("stability", *flag)
    compare(args.mode)
    execute("plots", *flag)
    print("Finished. See results/ and results/figures/.")


if __name__ == "__main__":
    main()
