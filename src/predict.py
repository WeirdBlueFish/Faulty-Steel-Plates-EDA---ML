import joblib
import pandas as pd

loaded_model = joblib.load('faulty_steel_hgb_model.joblib')

def predict_steel_fault(
    record: dict | pd.DataFrame, model, expected_columns: list[str]
) -> dict:
  if isinstance(record, dict):
    df_input = pd.DataFrame([record])
  elif isinstance(record, pd.DataFrame):
    df_input = record.copy()
  else:
    raise TypeError('Error')

  missing_cols = [c for c in expected_columns if c not in df_input.columns]
  if missing_cols:
    raise ValueError(f'Missing Cols: {missing_cols}')

  df_input = df_input[expected_columns]

  pred_label = model.predict(df_input)[0]
  probabilities = model.predict_proba(df_input)[0]

  prob_dict = {
      cls: round(float(prob), 4)
      for cls, prob in zip(model.classes_, probabilities)
  }
 
  sorted_probs = dict(
      sorted(prob_dict.items(), key=lambda item: item[1], reverse=True)
  )

  return {
      'predicted_fault': pred_label,
      'confidence': sorted_probs[pred_label],
      'probabilities': sorted_probs,
  }