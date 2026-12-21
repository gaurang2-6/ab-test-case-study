"""Compare conversion counts from two independent arms."""
import argparse
import math

from .stats import two_proportion_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("conversions_a", "users_a", "conversions_b", "users_b"):
        parser.add_argument(name, type=int)
    args = parser.parse_args()
    try:
        result = two_proportion_test(args.conversions_a, args.users_a,
                                     args.conversions_b, args.users_b)
    except ValueError as exc:
        parser.error(str(exc))
    lift = "undefined (zero baseline)" if math.isnan(result.rel_lift) else f"{result.rel_lift:+.2%}"
    print(f"A {result.rate_a:.2%} | B {result.rate_b:.2%}")
    print(f"Difference (B - A): {100 * result.diff:+.2f} percentage points")
    print(f"Relative lift: {lift}")
    print(f"95% Wald interval: [{100 * result.ci_low:.2f}, {100 * result.ci_high:.2f}] percentage points")
    print(f"Two-sided p-value: {result.p_value:.6g}")
    if min(args.conversions_a, args.conversions_b,
           args.users_a - args.conversions_a, args.users_b - args.conversions_b) < 10:
        print("Small cell count. Normal approximations may be unreliable.")


if __name__ == "__main__":
    main()
