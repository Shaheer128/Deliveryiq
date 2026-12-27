# DeliveryIQ: Late-Delivery Warning App

Week 3 Assignment, Track A. Predicts at checkout whether a QuickBite order is at high risk of arriving late.

## Setup (Windows Command Prompt, from this folder)
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bat
python train.py
python predict.py
python -m pytest -q
streamlit run app.py
```
Use `python train.py --test` for the final sealed-test report.

## Project files
| File | Purpose |
| --- | --- |
| `pipeline.py` | Features and preprocessing pipeline |
| `train.py` | Split, model comparison, saves the winning pipeline |
| `predict.py` | Loads the saved pipeline, validates inputs, scores orders |
| `app.py` | Streamlit UI for single and batch scoring |
| `tests/` | Training, prediction and input validation tests |
| `MODEL_CARD.md` | Intended use, metrics and limitations |

## Problem framing and leakage check
- **Target (y):** `is_late`
- **Inputs (X):** `distance_km`, `item_count`, `estimated_prep_mins`, `is_rainy`, `is_peak_hour`
- **Derived feature:** `estimated_total_mins = estimated_prep_mins + 2 * distance_km`
- **Rejected:** `delivery_mins` and `actual_prep_mins` are known only after checkout (future leakage). `order_id` is just an identifier.

## Method
- Stratified 60/20/20 train, validation and test split with `random_state=42`, made before fitting any preprocessing.
- `SimpleImputer`, `StandardScaler` and `OneHotEncoder` inside a `ColumnTransformer` and `Pipeline`.
- A Dummy baseline compared with Logistic Regression, Decision Tree and Random Forest.
- Logistic Regression selected, with a warning cutoff of 0.35.

## Results
| Split | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Validation | 0.75 | 0.86 | 0.80 |
| Sealed test | 0.71 | 0.71 | 0.71 |

## Progress log
- Step 1: created the virtual environment, installed packages, added `.gitignore` and `requirements.txt`.
- Step 2: ran the starter before making changes.
- Step 3 (TODO 1): added `estimated_total_mins` and one-hot encoding.
- Step 4 (TODO 2): compared a baseline and 5 model settings.
- Step 5 (TODO 3): rejected rows are logged with the failing field and reason.
- Step 6 (TODO 4): added batch CSV upload with results download.
- Step 7: completed the model card.