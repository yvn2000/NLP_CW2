### (h) Generation with sampling

The pretrained Transformer was evaluated using Top-K values of [5, 10, 20, 30, 40, 50], Top-p values of [0.7, 0.8, 0.9, 0.95, 0.99] and temperatures of [0.5, 0.8, 1.0]. Each of the 90 hyperparameter combinations was evaluated using 15 different random seeds, resulting in 1,350 predictions and 16 distinct translations. The outputs are saved in ../part2/outputs/

**Source:** Two boys are lying in the grass and are looking up.

**Reference:** Zwei Jungen liegen im Gras und schauen nach oben.

**Greedy decoding:** Zwei Jungen liegen im Gras und blicken nach unten.

| Top-K | Top-p | Temperature | Seed | Generated translation |
|---:|---:|---:|---:|---|
| 5 | 0.70 | 0.5 | 42 | Zwei Jungen liegen im Gras und blicken nach oben. |
| 5 | 0.70 | 0.8 | 42 | Zwei Jungen liegen im Gras und schauen nach oben. |
| 5 | 0.70 | 0.5 | 3 | Zwei Jungen liegen im Gras und blicken nach unten. |
| 5 | 0.70 | 1.0 | 14 | Zwei Jungen liegen im Gras und schauen nach unten. |
| 20 | 0.99 | 1.0 | 4 | Zwei Jungen liegen im Gras und blicken sie weg. |
| 5 | 0.99 | 0.8 | 13 | Zwei Jungen liegen in Gras und blicken nach hinten. |
| 5 | 0.99 | 0.8 | 8 | Zwei Jungen liegen im Gras und blicken nach. |
| 5 | 0.90 | 1.0 | 8 | Zwei Jungs liegen im Gras und blicken auf. |

### Does sampling help fix the error?

Sampling successfully corrected the directional error in 726 out of 1,350 predictions (53.78%), demonstrating that the correct directional token can be selected instead of the most probable token chosen through greedy decoding. Furthermore, 264 predictions exactly matched the reference translation, while 462 used the equally valid synonym *blicken* instead of *schauen*. However, sampling did not guarantee correctness and occasionally introduced additional grammatical and semantic errors.

### Sensitivity to hyperparameters

Temperature had a substantial influence on translation diversity. Increasing the temperature from 0.5 to 0.8 and 1.0 increased the number of distinct translations from 3 to 7 and 15, respectively. A temperature of 0.8 achieved the highest observed correction rate (57.33%), whereas a temperature of 1.0 produced greater diversity at the expense of correctness.

Top-K had the least observable influence on directional correctness, with all tested values achieving a correction rate of 53.78%. This may be because the model assigns high probabilities to only a few tokens, and Top-p filtering further reduces the number of tokens available for sampling.

Top-p values between 0.7 and 0.9 produced five distinct translations with a correction rate of 55.56%. Increasing Top-p to 0.99 increased diversity to 12 distinct translations but reduced the correction rate to 48.89%. This suggests that including less probable tokens increases variation but may introduce additional errors.

The random seed also substantially influenced the generated translations. The initial experiments using seed 42 corrected the error in all 90 configurations, whereas experiments using additional seeds revealed that sampling does not consistently correct the error.

Overall, sampling provides an effective alternative to greedy decoding by allowing the generation of alternative, potentially correct translations. However, there is a trade-off between diversity and correctness. These findings are limited to the evaluated sentence and selected random seeds and cannot be generalised to overall translation performance.