# Is my last sighting still valid? Egocentric object memory on Aria Digital Twin

## Question
In egocentric indoor video, can a system predict when its last sighting of an
object the wearer did not handle is out of date?

## Data
- 73 two-person recordings (first wearer) from Aria Digital Twin (ADT)
- Ground-truth object positions, 2D boxes (RGB camera) and wearer trajectory
- 15,185 out-of-view gaps longer than 2 s; 304 with a move over 0.25 m
- 203 of those moves happened more than 1 m (floor distance) from the wearer's
  head, so they are treated as moved by someone else
  (228 at 0.75 m, 124 at 1.5 m)

## Method
- Query each unseen object 2 s after the last sighting, then every 5 s
- Split by whole recording: in each activity, 1st and 2nd train, 3rd validation,
  4th test, repeating
- Baseline: a shorter time since last seen means higher risk
  (direction chosen on training data)
- Model: logistic regression on object category and log time since last seen

## Results
| Evaluation | Queries (moved) | Separate moves | Baseline AUROC | Model AUROC | 95% range of gain |
|---|---|---|---|---|---|
| Cross-validation (train + validation) | 25,740 (140) | 112 | 0.649 | 0.731 | +0.039 to +0.128 |
| Test, run once after freezing | 7,405 (59) | 41 | 0.606 | 0.651 | +0.003 to +0.084 |

| Test set | Baseline | Model |
|---|---|---|
| Average precision | 0.010 | 0.015 |
| Moved cases caught in riskiest 10% | 12% | 27% |

## What this shows
Object category adds a small amount of information beyond time since last seen.
The gain on the test set is smaller than in cross-validation, and its lower
bound is close to zero. This is **not a usable detector**: moved cases are under
1% of test queries and most flagged objects have not moved.

## Comparison with a persistence filter
A simplified persistence filter (Weibull survival prior per object category),
five-fold cross-validation by recording, train and validation data only.

| Method | AUROC | Average precision | Caught in riskiest 10% |
|---|---|---|---|
| Persistence filter | 0.580 | 0.007 | 12% |
| Category + time model | 0.731 | 0.016 | 37% |

AUROC difference, 95% range: +0.066 to +0.234.

The filter's risk can only rise with unseen time, unlike the pattern in this
data. This is our own simple implementation, not a released system.

## Limitations
- Who moved an object is inferred from distance, not labelled
- All recordings share one apartment and many objects, so nothing is shown about
  new homes
- Sightings and positions come from ground truth, not a detector or tracker
- No comparison with a released object-memory system yet
- Several models were tried on the validation set
- Queries from the same gap are related; intervals resample whole recordings
- Gaps where the wearer was within reach are removed using ground truth
- Objects that moved and came back within a gap are only partly covered

## Run it
Request ADT access, save your links file as `adt_links.json`, then:

```powershell
pip install -r requirements.txt
python scale_up.py
python attribute.py
python make_queries.py
python cross_val.py
python final_test.py
python persistence.py
```

The dataset and download links are not included. ADT is for non-commercial
research under its licence.

Data: Aria Digital Twin Dataset, Meta Reality Labs Research.
