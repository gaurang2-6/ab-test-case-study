# gaurang-abstats

Compare two conversion rates from four counts. The calculator uses NumPy and SciPy and runs locally without downloading the case study datasets.

## Try it with Python 3.11 or newer

```sh
python -m pip install "git+https://github.com/gaurang2-6/ab-test-case-study.git@main"
gaurang-abstats 1200 10000 1290 10000
```

Pass conversions and total users for A, then conversions and total users for B. Here A converts at 12% and B at 12.9%. The difference is **0.90 percentage points**, or **7.50% relative lift**. Relative lift is undefined when A has no conversions.

## Use in a notebook

```python
from gaurang_abstats.stats import two_proportion_test, srm_test

# Check observed counts against a planned 50/50 split.
print(srm_test([10000, 10000]))
result = two_proportion_test(1200, 10000, 1290, 10000)
print(result.diff, result.ci_low, result.ci_high, result.p_value)
```

Use independent groups with one binary outcome per participant and a fixed analysis horizon. The two-sided z-test uses a pooled standard error. The Wald interval uses an unpooled standard error. Both approximations can be unreliable with sparse outcomes. Repeated peeking can inflate false positives.

The [case study](https://github.com/gaurang2-6/ab-test-case-study) includes the original analysis and examples. [Report an issue](https://github.com/gaurang2-6/ab-test-case-study/issues) with synthetic counts and the command you ran.
