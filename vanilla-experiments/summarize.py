import json
import math
import re
import sys
from pathlib import Path

from quine import quantized_quotient


def fmt(v, spec):
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:{spec}}"
    return f"{'---':>{re.match(r'\D*(\d+)', spec).group(1)}}"


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    pattern = sys.argv[2] if len(sys.argv) > 2 else "*"
    print(f"{'run':58s} {'Q':>6s} {'Q0':>6s} {'rel':>7s} {'corr':>6s} {'acc':>6s} {'acc0':>6s} {'mode':>6s} "
          f"{'codes':>5s} {'mean|w|':>8s} {'w σ':>7s}")
    for path in sorted(out.glob(f"{pattern}.json")):
        m = json.loads(path.read_text())[-1]
        if not math.isfinite(m["loss"]):
            print(f"{path.stem:58s} diverged")
            continue
        if "acc" in m:  # recompute so runs logged before the discrete Q existed use it too
            bits = int(re.search(r"_q(\d+)", path.stem).group(1))
            m["quotient"] = quantized_quotient(m["acc"], bits)
            m["quotient_zero"] = quantized_quotient(m["acc_zero"], bits)
        print(f"{path.stem:58s} {fmt(m['quotient'], '6.2f')} {fmt(m['quotient_zero'], '6.2f')} "
              f"{fmt(m['rel_loss'], '7.3f')} {fmt(m['corr'], '+6.2f')} "
              f"{fmt(m.get('acc'), '6.3f')} {fmt(m.get('acc_zero'), '6.3f')} {fmt(m.get('acc_mode'), '6.3f')} "
              f"{fmt(m.get('distinct_codes'), '5d')} {fmt(m['mean_abs_w'], '8.4f')} {fmt(m['w_std'], '7.4f')}")


if __name__ == "__main__":
    main()
