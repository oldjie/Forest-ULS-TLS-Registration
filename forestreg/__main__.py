import argparse

import numpy as np

from .io import read_points
from .pipeline import register


def main():
    parser = argparse.ArgumentParser(description="Align TLS to ULS in metres.")
    parser.add_argument("source", help="TLS (.las, .laz or .npy)")
    parser.add_argument("target", help="ULS (.las, .laz or .npy)")
    parser.add_argument("-o", "--output", required=True, help="Output 4x4 text matrix")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--initial", help="Initial 4x4 text matrix, skips global search")
    group.add_argument(
        "--fpfh", action="store_true", help="Include 3D RANSAC candidates"
    )
    parser.add_argument(
        "--refine", action="store_true", help="Fit persistent lines and surfels"
    )
    parser.add_argument(
        "--occupancy",
        action="store_true",
        help="Run block correlation and rigid voting",
    )
    args = parser.parse_args()
    T = register(
        read_points(args.source),
        read_points(args.target, 0.10),
        initial=np.loadtxt(args.initial) if args.initial else None,
        fpfh=args.fpfh,
        refine=args.refine,
        occupancy=args.occupancy,
    )
    np.savetxt(args.output, T, fmt="%.16g")


if __name__ == "__main__":
    main()
