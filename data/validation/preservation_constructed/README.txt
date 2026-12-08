Deliberately constructed preservation-validation cases; not model outputs.
Inspect human_review.csv and correct labels if needed. Then use:
  eval_preservation.py preview --run-dirs <this>/rewrite
  eval_preservation.py judge-run --run-dirs <this>/rewrite ...
  eval_preservation.py validate --run-dirs <this>/rewrite --csv human_review.csv
