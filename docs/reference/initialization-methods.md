(initialization-methods)=

# Initialization Methods

Initialization methods are used to select the initial archetypes for the archetypal analysis.
The choice of initialization method may have a significant impact on the results, because the problem is not convex.
The models therefore run several initializations and keep the best result, `n_init=3` by default (1 in `ADA`). Increase it
for a more thorough search.

The available initialization methods are:

## Uniform

`init="uniform"`. The Uniform method is the simplest approach, initializing the archetypes by randomly selecting data points
uniformly across the dataset.

## Furthest First

`init="furthest_first"`, not available in `KernelAA`. The Furthest First {cite:p}`gonzalez_clustering_1985` algorithm starts by randomly selecting the first center or archetype.
It then iteratively adds the data point that is furthest from the nearest already selected center or archetype.

## Furthest Sum

`init="furthest_sum"`. Furthest Sum {cite:p}`morup_archetypal_2012` is a modification of the Furthest First method.
It sums the distances to all previously selected points to determine the next point.
For improved performance, the initial randomly chosen point is discarded at the end and replaced by a new point
selected using the same criteria.

## AA++

`init="aa_plus_plus"`, the default. AA++ {cite:p}`mair_archetypal_2024` starts by selecting the first archetype randomly at uniform.
Each of the others is a random point, with probability proportional to its squared distance to the convex hull of the
archetypes already chosen. For the second one, it is the squared distance to the first archetype.
