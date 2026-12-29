# Occupancy Detection from Scratch

Is anyone in the office? A decision tree, a random forest and a recurrent neural network answer from sensor readings. All three are written in plain NumPy and tested on a week they never saw.

## What I found

**1. With a light sensor, no model is needed.** One rule, light above 375.5 lux, is right 99.4% of the time. The best model reaches 98.3%.

**2. Without it, the models fail on a new week.** They learned the climate of the training week instead of the signs of people. An empty office averaged 490 ppm of CO2 that week and 713 ppm in the test week, so the forest reported people in the room for 49% of the empty time.

**3. Giving them changes instead of raw values repairs much of that.** "CO2 rose by 40 ppm in 25 minutes" means the same thing in any week. The forest's false alarms fell from 49% to 16%.

```mermaid
---
config:
  themeVariables:
    xyChart:
      plotColorPalette: "#4f46b5"
---
xychart-beta
    title "Macro F1 on 11-18 February, without the light sensor"
    x-axis ["Always empty", "RNN raw", "RNN changes", "Forest raw", "Forest changes"]
    y-axis "Macro F1" 0 --> 1
    bar [0.44, 0.42, 0.69, 0.50, 0.71]
```

## Results

Trained on 4-10 February 2015 and tested on 11-18 February. Each model score is the average of five runs with different random seeds.

| Inputs | Decision tree | Random forest | RNN |
|---|---|---|---|
| All sensors | 96.2% (0.94) | 96.1% (0.94) | 98.3% (0.97) |
| No light | 74.3% (0.68) | 53.9% (0.50) | 49.9% (0.42) |
| No light, changes only | 78.5% (0.70) | 79.5% (0.71) | 80.0% (0.69) |

Accuracy, with macro F1 in brackets. The office was empty 79% of the time, so a model that always answers "empty" gets 79.0% accuracy but only 0.44 macro F1. That is why both are shown. [`results.csv`](results.csv) also has the scores for 2-4 February.

## How it works

```mermaid
flowchart LR
    A["One reading per minute:<br/>temperature, humidity, light, CO2"] --> B["Last 25 minutes<br/>as 6 readings"]
    B --> C["Raw values"]
    B --> D["Change since<br/>the first reading"]
    C --> E["Tree, forest, RNN"]
    D --> E
    E --> F["Occupied now?"]
```

| File | Contents |
|---|---|
| [`models.py`](models.py) | The three models |
| [`data.py`](data.py) | Reads the sensor files and builds the sequences |
| [`metrics.py`](metrics.py) | Confusion matrix, accuracy and macro F1 |
| [`evaluate.py`](evaluate.py) | Runs every experiment in the table |
| [`test_models.py`](test_models.py) | Tests |

- **Decision tree:** picks the split with the highest information gain, trying every midpoint between two neighbouring values.
- **Random forest:** 21 trees, each grown on a bootstrap sample, with a random subset of features at every split.
- **RNN:** 12 tanh units trained with backpropagation through time and gradient clipping.

The tests compare the RNN gradients with numerical ones, the tree's first split with scikit-learn's, and the forest's accuracy with scikit-learn's.

## Run

```
pip install numpy scikit-learn
python -m unittest
python evaluate.py
```

scikit-learn is used only by the tests. The full evaluation takes a few minutes.

## Limitations

- The data covers one office and about two weeks.
- Without light, the best model still finds only about 60% of the occupied time, and about half of its "occupied" answers are wrong.
- The model settings were not tuned.

## Data

[Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy+detection) by Luis Candanedo, UCI Machine Learning Repository, [doi.org/10.24432/C5X01N](https://doi.org/10.24432/C5X01N), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files in `data/` are unchanged.

Introduced in: L. Candanedo and V. Feldheim, "Accurate occupancy detection of an office room from light, temperature, humidity and CO2 measurements using statistical learning models", *Energy and Buildings*, 112, 2016.
