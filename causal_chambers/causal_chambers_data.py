import causalchamber.lab as lab
import numpy as np
import pandas as pd


def mapping(ir_1):
    """Map an ``ir_1`` measurement (0..65535) to an ``led_2_uv`` setting (0..4095)."""
    intercept = 0
    slope = 4095.0 / 65535.0
    led_2_uv = intercept + slope * ir_1
    led_2_uv = max(min(4095, led_2_uv), 0)
    return round(led_2_uv)


def sample(chamber, red, led_1_ir, led_1_uv):
    """Run one chamber sample and return ``(red, led_1_ir, led_1_uv, ir_1, led_2_uv, ir_2)``.

    Sets ``red``, ``led_1_ir``, ``led_1_uv``, measures ``ir_1``, then sets
    ``led_2_uv = mapping(ir_1)`` and measures ``ir_2``.
    """
    batch = chamber.new_batch()
    batch.set("red", red)
    batch.set("led_1_ir", led_1_ir)
    batch.set("led_1_uv", led_1_uv)
    batch.measure(n=1)

    ir_1 = batch.submit().ir_1.values[0]

    led_2_uv = mapping(ir_1)
    batch = chamber.new_batch()
    batch.set("led_2_uv", led_2_uv)
    batch.measure(n=1)

    ir_2 = batch.submit().ir_2.values[0]

    return (red, led_1_ir, led_1_uv, ir_1, led_2_uv, ir_2)


def generate_dataset(m, r, random_state=1957981623):
    """Sample ``m * r`` chamber observations and return them as a dataframe.

    Columns:
      - ``red``: confounder.
      - ``led_1_ir``: instrument.
      - ``led_1_uv``: extra-noise modulator on ``ir_1`` (held at 0 here).
      - ``ir_1``: treatment.
      - ``ir_2``: effect.
      - ``led_2_uv``: mediator (returned for diagnostics).
    """
    rng = np.random.default_rng(random_state)
    red_values = rng.integers(256, size=m * r)  # values in [0, 255]

    # ``led_1_ir`` is bounded by 4095; values above ~500 already start to
    # saturate ``ir_1`` (which maxes out at 65535).
    led_1_ir_values = np.tile(np.arange(0, m), r)
    assert np.max(led_1_ir_values) <= 4095

    # ``led_1_uv = 0`` corresponds to no additional noise on ``ir_1``.
    led_1_uv_values = np.zeros(m * r, dtype=int)

    chamber = lab.Chamber(
        chamber_id="lt-aeon-dlpv",
        config="standard",
        credentials_file="./causal_chambers/.credentials",
    )

    ir_1_values, ir_2_values, led_2_uv_values = [], [], []
    print("Running experiment")
    for i, (red, led_1_ir, led_1_uv) in enumerate(
        zip(red_values, led_1_ir_values, led_1_uv_values)
    ):
        print(f"  collecting obs. {i+1}/{m*r}", end="\r")
        (_, _, _, ir_1, led_2_uv, ir_2) = sample(chamber, red, led_1_ir, led_1_uv)
        ir_1_values.append(ir_1)
        led_2_uv_values.append(led_2_uv)
        ir_2_values.append(ir_2)
    print()

    return pd.DataFrame(
        {
            "red": red_values,
            "led_1_ir": led_1_ir_values,
            "led_1_uv": led_1_uv_values,
            "ir_1": ir_1_values,
            "ir_2": ir_2_values,
            "led_2_uv": led_2_uv_values,
        }
    )


df = generate_dataset(m=750, r=16)
df.to_csv("./causal_chambers/df_standard_16.csv", index=False)
