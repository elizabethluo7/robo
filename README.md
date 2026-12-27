# Planning how to pack a grocery basket

**Autonomous Manipulation @ Penn · Python · Simulation**

A compact layout can still be a poor packing plan. Imagine placing a heavy carton on a fragile item or putting hot food next to frozen groceries. I’m exploring how to represent those trade-offs when choosing where to place each object.

![Example packing layout](trial_image.png)

## How the experiments fit together

| Experiment | Question |
| --- | --- |
| [Corner-based packing](basic_box_packing.py) | Where can the next box fit given the free space and possible orientations? |
| [Physical constraints](box_packing_added_constraints.py) | How do weight, crushability and temperature affect placement? |
| [Layout comparison](packing_accuracy_experiment.py) | How does changing the scoring priorities affect different baskets? |

The comparison experiment starts with a baseline layout and explores alternatives by rebuilding part of the placement sequence. It reports individual loss components so that a gain in one objective can be checked against costs elsewhere.

## Reproduce the comparison

With Python, NumPy and Matplotlib installed, run the following from the repository root.

```sh
python3 packing_accuracy_experiment.py --seed 19 --iterations 64 --plot layout.png
```

The default run compares five baskets. It writes a plot for each basket and prints mean losses by profile. Lower values are better within each column. Hold the seed fixed to compare scoring choices, then vary the seed to see how sensitive the results are to the sampled placements.

These experiments evaluate simulated layouts. Physical grasp execution is a separate question.
