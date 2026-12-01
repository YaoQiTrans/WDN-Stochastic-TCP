# Network inputs and pressure features

| Network | EPANET input | Candidate sensors | Burst locations | Main budget |
| --- | --- | ---: | ---: | ---: |
| Net2 | [Net2.inp](net2/Net2.inp) | 35 | 35 | 7 |
| Net3 | [Tnet2.inp](net3/Tnet2.inp) | 91 | 86 | 10 |
| BWSN1 | [Tnet3.inp](bwsn1/Tnet3.inp) | 126 | 106 | 23 |
| Balerma | [Balerma.inp](balerma/Balerma.inp) | 443 | 443 | 143 |

The main budget is 85% of the smallest nominal layout that matches the identification performance of sensors at all junctions, rounded to the nearest integer.

Net2 is an EPANET example. Its negative demand at junction 1 represents pump-station inflow and remains fixed across scenarios. Net3 and BWSN1 use the transient inputs distributed with TSNet. Junctions adjacent to pumps or valves are excluded from the burst catalog. [EPANET example networks](https://github.com/OpenWaterAnalytics/EPANET/tree/dev/example-networks) 路 [TSNet transient networks](https://github.com/glorialulu/TSNet/tree/master/examples/networks)

The Balerma irrigation network was introduced by Reca and Mart铆nez (2006). The EPANET input comes from WaterBenchmarkHub. [Original case](https://doi.org/10.1029/2005WR004383) 路 [Input file at source](https://api.github.com/repos/WaterFutures/WaterBenchmarkHub/git/blobs/bb79ba9ec790a61ec3d158585f9be154f75b9ee4) 路 [Artelt et al. (2025)](https://doi.org/10.15131/SHEF.DATA.29921051.V1)

## Archive format

Each main network has one nominal state and 54 training states in `train.npz`, 54 independent states in `test.npz`, and the corresponding hydraulic conditions in `states.json`. Each feature array has axes `(scenario, burst location, sensor)`, labeled by `scenarios`, `events` and `sensors`. The `splits` array identifies nominal, training and test records.

- `detected` records whether the sensor registered a qualifying pressure change.
- `amplitude` is the signed head change in metres and `duration` is the change duration in seconds. Both are zero when the change is undetected.
- `completed` marks completed simulations for each scenario and burst location.

Two locations are distinguishable at a sensor if only one is detected, or if both are detected and their amplitudes differ by more than 3.5 m or their durations by more than 1 s. A layout identifies a location if it distinguishes it from every other candidate.

## Regenerating features

For Net2, Net3 and BWSN1, run the named `rebuild_<network>_train` and `rebuild_<network>_test` jobs from the repository root. Each writes `burst_features.npz` under its output directory. The `coefficient_net3_005`, `coefficient_net3_010` and `coefficient_net3_020` jobs compare three burst opening coefficients under nominal demand on Net3. The scripts for generating demand fields, screening no-burst transients and selecting balanced sets are in `scripts/`.

Balerma uses demand multipliers of 0.75, 0.79, 0.83, 0.87, 0.91 and 0.95 relative to nominal demands. Each split contains nine spatial fields per level, subject to a 20 m minimum pre-burst pressure head. The following command regenerates the state list.

```sh
python scripts/build_operating_states.py --inp data/balerma/Balerma.inp --output output/balerma/states --snapshot-times 0 --replications 2 --additional-replications 7 --global-multipliers 0.75,0.79,0.83,0.87,0.91,0.95 --minimum-pressure 20 --train-seed 20260720 --test-seed 20262720
```

To regenerate the Balerma pressure features, build the CPU library with CMake and a C++ compiler. The following example uses the Windows Visual Studio build. On Linux, pass the path to `libpipe_moc.so` produced by CMake. The three commands initialize the supplied states, simulate bursts in parallel and write `train.npz` and `test.npz` to `output/balerma/features/library/`.

```sh
cmake -S wntcp/native -B output/native-build -DCMAKE_BUILD_TYPE=Release
cmake --build output/native-build --config Release
python scripts/build_pipe_library.py prepare --native output/native-build/Release/pipe_moc.dll
python scripts/build_pipe_library.py simulate --native output/native-build/Release/pipe_moc.dll
python scripts/build_pipe_library.py package --native output/native-build/Release/pipe_moc.dll
```

The recorded Balerma library covers 48,287 burst simulations. Its validation record compares the C++ solver with TSNet on one no-burst case and five burst cases. [Validation results](balerma/validation.json)
