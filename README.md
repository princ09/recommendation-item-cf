# Recommendation service (item-item collaborative filtering)

A recommender and a small storefront that updates as you rate items. Runs entirely in the browser (no backend).

- **Live demo:** https://princ09.github.io/recommendation-item-cf/

## How it works
- **Data:** 300 synthetic shoppers rating a 40-item catalog in four taste clusters (generated with a fixed seed).
- **Similarity:** adjusted cosine between items (ratings centered on each user's mean), shrunk by co-rating count so pairs with few common raters count for less.
- **Scoring:** for a profile, each unrated item gets the sum of similarity to the items the user liked, weighted by how much they liked them; the strongest contributing item is shown as "similar to X".
- **Cold start:** with no likes the list falls back to most popular and says so.
- **Evaluation:** leave-one-out. Hide one liked item per user and check whether it appears in the top 10, compared with a most-popular baseline. The page shows the result.

## Run
    npm test
Open `docs/index.html` through any static server (it uses ES modules).

## Honest limits
- The data is synthetic with clean clusters, so the hit rate (above 90%) is far higher than a real catalog would give. It shows the method works, not what accuracy to expect.
- The similarity matrix is rebuilt in the page from scratch. It is O(items squared), fine for 40 items and not for a real store; production systems use approximate neighbour search and incremental updates.
- Ratings you give are not stored anywhere and do not change the model, only your own profile.
