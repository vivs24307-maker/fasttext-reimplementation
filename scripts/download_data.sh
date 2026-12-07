#!/bin/bash
# downloads the Zhang et al. 2015 datasets (same ones used in Table 1 of the paper)
# mirrors from fast.ai since the original google drive links are annoying
mkdir -p data && cd data
for d in ag_news_csv dbpedia_csv yelp_review_polarity_csv yahoo_answers_csv; do
    echo "downloading $d"
    curl -L https://s3.amazonaws.com/fast-ai-nlp/$d.tgz -o $d.tgz
    tar xzf $d.tgz && rm $d.tgz
done
