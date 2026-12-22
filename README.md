# Movie Recommender with SVD

SVD implemented from scratch with numpy, then truncated SVD applied to MovieLens ratings to recommend movies. The model is evaluated on ratings it has not seen.

## Results

After filtering to active users and popular movies: 385 users, 409 movies, 35,213 known ratings. In each run 20% of the ratings are hidden and then predicted. Figures are averages over 5 random splits.

| Model | RMSE on hidden ratings |
|---|---|
| Global mean (baseline) | 0.978 |
| User mean (baseline) | 0.903 |
| SVD, gaps filled with 2.5, k = 10 | 1.151 |
| **SVD, gaps filled with the user mean, k = 10** | **0.847** |

![Error by number of components](evaluation.png)

- **Filling the gaps matters more than k.** Filling with a constant 2.5 is worse than simply predicting each user's average.
- **More components means overfitting.** From k = 10 to k = 100 the error on fitted ratings falls from 0.732 to 0.304, while the error on hidden ratings rises from 0.847 to 0.893.

## Run

```bash
pip install -r requirements.txt
python task1.py         # SVD from scratch, with checks
python task2_part1.py   # data overview, users and movies in 3D
python task2_part2.py   # recommendations
python evaluate.py      # hold-out evaluation, rebuilds the chart
```

## Limitations

- Only users and movies with many ratings are included, so new users and rare movies are not covered.
- k was compared on the same hidden ratings that are reported, without a separate validation set.

## Data and credits

University project, Kyiv School of Economics. Data: [MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/) by GroupLens; the licence is in `ml-latest-small/README.txt`.

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4: 19:1-19:19.
