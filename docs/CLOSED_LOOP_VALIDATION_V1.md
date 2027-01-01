# Closed-loop validation v1

Inverse design in the Studio searches a trained surrogate. The Studio never runs
a solver, so a design it proposes is a prediction until CST has simulated it.
`closed-loop-four-element-array-v1` checks that prediction on the bundled
[four-element patch-array sample](../sample_data/four_element_patch_array_phase_sweep/):
the surrogate proposes excitation phases for five steering targets, CST
simulates those phases, and the simulated patterns are scored against the
predicted ones.

The case answers two questions:

1. **Is the prediction right?** How far is the simulated gain at the target
   from the gain the surrogate predicted for the phases it chose?
2. **Is the design useful?** Does the simulated gain beat the best of the 1,000
   simulated samples the surrogate was trained on? If not, picking the best
   sample from the dataset would have done as well as inverse design.

## The protocol is fixed before CST is run

The targets, the surrogate, the optimizer settings and the metrics are constants
in [`benchmarks/closed_loop_validation.py`](../benchmarks/closed_loop_validation.py).
They are written into the case file, and the case file is committed before any
simulation of the designed phases exists.

| Item | Value |
| --- | --- |
| Training data | The bundled sample: 1,000 CST simulations, inputs `P2`, `P3`, `P4`, output `Gain,Phi=0.0 []` over 361 angles |
| Surrogate | Neural Network, Auto mode, Medium search, the Studio's default 80/20 split |
| Inverse design | Maximise the gain at the target angle; each phase free between -180 and 180 degrees; the Studio's default optimizer settings |
| Targets | Theta -40, -20, 0, 20 and 40 degrees |
| Designed phases | Rounded to three decimals, as CST writes them. The surrogate is evaluated at the rounded values, so the prediction describes exactly the point CST simulates. |

**Every target is simulated once and reported, whatever the outcome.** No target
is dropped, re-optimised or re-simulated with different settings, and no metric
is added or redefined afterwards. A changed protocol is a new case with a new
identifier.

## Files

| File | Purpose |
| --- | --- |
| [`closed_loop_four_element_array_v1.json`](../benchmarks/closed_loop_four_element_array_v1.json) | The frozen case: protocol, designed phases, predicted patterns, the surrogate's held-out error, and the best training sample for each target |
| [`closed_loop_four_element_array_v1_phases.txt`](../benchmarks/closed_loop_four_element_array_v1_phases.txt) | The five designed phase sets, tab-separated, one row per target, in the format the Studio's sample generator exports for CST |

## Run the CST step

1. Open the CST model that produced the sample data. Leave every parameter
   other than `P2`, `P3` and `P4` exactly as it was for the sample. `P1` stays
   at 0.
2. Run a parameter sweep over `P2`, `P3` and `P4` with the five rows in the
   phases file.
3. Export the `Gain,Phi=0.0` result in the same way the sample data was
   exported, so the file has one `#Parameters` block per simulation.
4. Put the exported `.txt` file in a folder of its own.

This step needs a full edition of CST Studio Suite. The CST Studio Suite
Learning Edition cannot run it: the model has about 381,000 hexahedral mesh
cells and the Learning Edition is limited to 100,000, and it does not read
project files saved by a full edition.

## Score the result

```powershell
python -m benchmarks.closed_loop_validation compare `
  --cst-export path\to\export_folder `
  --json-out .test_runs\closed_loop\result.json `
  --markdown-out .test_runs\closed_loop\result.md
```

The export is read with the Studio's own parameter-sweep parser. The comparison
refuses to run if a designed phase set is missing or duplicated, if the angle
axis differs from the training data, or if any other model parameter differs
from the sample's. Extra simulations in the export are ignored and counted.

For each target the report gives:

| Metric | Meaning |
| --- | --- |
| Error at target | Simulated minus predicted gain at the target angle |
| Held-out RMSE at target | The surrogate's error at that angle on its held-out test split, recorded when the case was prepared. It is the scale the error at the target should be read against. |
| Front-hemisphere and full-pattern RMSE | Difference between the simulated and predicted patterns, within 90 degrees of broadside and over the whole cut |
| Simulated peak and pointing error | Where the simulated beam actually points, and how far that is from the target |
| Gain over best sample | Simulated gain at the target minus the best training sample's gain at that angle. Positive means inverse design improved on the dataset. |

Gain values are in dB as CST exported them. The result carries no pass or fail
verdict and no combined score.

## What to expect, and what this does not show

An optimizer that maximises a surrogate tends to settle where the surrogate
errs upward, so the predicted gain at an optimum is usually optimistic. The case
file already hints at this: the surrogate predicts between 8.8 and 11.6 dB at
its five optima, while no training sample exceeds 7.5 dB at any angle. The
closed loop measures how large that gap really is.

This is one antenna, one surrogate and one output cut. It does not compare
surrogate types, test other antennas, or compare against optimising directly on
the solver. It is not a claim about performance on other designs.

## Rebuild the case

```powershell
python -m benchmarks.closed_loop_validation prepare --force
```

Preparation trains the surrogate and runs the five searches through the same
code the GUI calls, in about a minute. It is deterministic: on the same machine
and package versions, repeated runs produce an identical case file. `--force` replaces the committed case, so use it
only before any CST result for the case exists. Working files go to
`.test_runs/closed_loop/`, which git ignores.
