# Rung 11: adaptive blocks of moves

The tenth rung moves every new point through the same four blocks of moves, however far one block already takes it.
The eleventh rung runs between one and four blocks in each iteration, as many as the new points need: after each
iteration, the median jump of the new points, in the metric of the survivors, is compared with the geometric mean of
the distance of each live point to its nearest neighbour. The logarithm of their ratio is smoothed over iterations
(with a weight of 0.2 for the last), and the budget of blocks is divided by 1.25 while the points move further than
their neighbours are apart and multiplied by 1.25 otherwise; each iteration runs the budget rounded up, starting from
four (`gwsl.rungs.ADAPT`, `gwsl.latent.latent_nested_sampling`).

## Check

On GW150914, three seeds on 8 threads of an Intel Core i9-14900K give $\ln Z$ of 261.48, 261.25 and 261.58 (tenth
rung: 261.19, 261.50 and 261.25), in 21 s rather than 39–42 s.

```bash
gwsl run GW150914 --rung 11 --seeds 1 2 3 --out results
gwsl run GW170817 --rung 11 --seeds 1 2 3 --out results
```
