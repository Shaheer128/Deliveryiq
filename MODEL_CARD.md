# Model Card: DeliveryIQ Late-Risk Classifier v1

## Intended use
Warn QuickBite operations and customers at checkout when an order is at high risk of arriving more than 30 minutes late. It is a warning aid, not a basis for penalizing riders or refusing orders.

## Data and features
- 300 fictional orders (`data/delivery_orders.csv`), about 12% late.
- Stratified 60/20/20 split, `random_state=42`, made before fitting any preprocessing.
- Excluded: `delivery_mins` and `actual_prep_mins` (future leakage), `order_id` (identifier).

## Validation results (60 orders, 7 late, cutoff 0.35)
| Model | TN | FP | FN | TP | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| DummyClassifier | 53 | 0 | 7 | 0 | 0.00 | 0.00 | 0.00 |
| **LogisticRegression** | 51 | 2 | 1 | 6 | 0.75 | 0.86 | 0.80 |
| DecisionTree (depth 3) | 48 | 5 | 2 | 5 | 0.50 | 0.71 | 0.59 |
| DecisionTree (depth 5) | 47 | 6 | 2 | 5 | 0.45 | 0.71 | 0.56 |
| RandomForest (100) | 48 | 5 | 2 | 5 | 0.50 | 0.71 | 0.59 |
| RandomForest (depth 4) | 50 | 3 | 2 | 5 | 0.62 | 0.71 | 0.67 |

**Sealed test:** TN 51, FP 2, FN 2, TP 5. Precision 0.71, recall 0.71, F1 0.71.

## Model and cutoff choice
Logistic Regression had the best validation F1 and is simpler than the tree models. A false positive causes an unnecessary warning or voucher. A false negative means a surprised customer with cold food, which we treat as worse. At a cutoff of 0.5, recall falls to 0.43, so we use 0.35.

## Error analysis (validation)
- **Missed case (FN):** 3.4 km, 5 items, 13 min prep, dry, off-peak. Predicted 0.02 but it was late. The visible inputs looked safe, so something the model cannot see may have caused the delay, such as rider availability.
- **False alarm (FP):** 6.8 km, 13 min prep, peak hour. Predicted 0.60 but it was on time. Long distance at peak usually means risk, but this order arrived in time.

## Subgroup fairness and limitations
| Group | Orders | FP | FN | Recall |
|---|---|---|---|---|
| Dry | 48 | 2 | 1 | 0.83 |
| Rainy | 12 | 0 | 0 | 1.00 (1 late order) |
| Off-peak | 38 | 0 | 1 | 0.50 (2 late orders) |
| Peak | 22 | 2 | 0 | 1.00 |

- The groups are too small to prove fairness.
- There is no area or customer data, so fairness across neighbourhoods is untested.
- The data is small and fictional, so these scores may not hold in real use.

## Drift and monitoring
Monsoon season, new delivery areas, rider shortages or menu changes can shift the data. Track precision, recall, late rate and rejected rows each week, and retrain if performance drops.

## When NOT to use ML
Delivery charges follow a fixed rule (`distance_km * PKR 50`), so calculate them directly.