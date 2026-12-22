# Local scripts

Everything here runs on a laptop CPU, from the `playground-s6e12` folder, after the data is downloaded (see the main README).

| File | Role |
|---|---|
| `common.py` | loads train and test, encodes the target (`Yes` = 1) |
| `eda.py` | first look at the data: shapes, attrition rate, missing values, strongest features |
| `quality.py` | data quality and drift report with [iragi](https://pypi.org/project/iragi/) 0.6.4 |
| `cv.py` | five-fold cross-validation of LightGBM or logistic regression, saves each fold's predictions in `out/` |
| `features.py` | extra features; target encodings only use the training fold |
| `fe.py` | LightGBM with those features (`orig`, `te` or `all`) |
| `blend.py` | compares blends of out-of-fold predictions |
| `submit.py` | averages the given models into `out/submission.csv` |

```bash
.venv/bin/python src/cv.py lgbm 0 1 2 3 4   # LightGBM, CV 0.83582
.venv/bin/python src/submit.py lgbm         # public score 0.83723
```
