# Omniglot

1,623 handwritten characters from 50 alphabets, each drawn by 20 people. [Source and license](https://github.com/brendenlake/omniglot).

From this folder:

```bash
curl -LO https://github.com/brendenlake/omniglot/raw/master/python/images_background.zip
curl -LO https://github.com/brendenlake/omniglot/raw/master/python/images_evaluation.zip
unzip -q images_background.zip && unzip -q images_evaluation.zip
```

This gives you `images_background/` (964 characters, for training) and `images_evaluation/` (659 different ones, for testing). If you keep the dataset elsewhere, pass `--train-data` and `--test-data`.
