from flask import Flask, render_template, request
import joblib
import os
from collections import Counter
from sklearn.pipeline import Pipeline

app = Flask(__name__)

# Load best available model (logistic > naive bayes)
MODEL_CANDIDATES = [
    'model/logistic_model.pkl',
    'model/logistic_regression.pkl',
    'model/naive_bayes.pkl',
]
model = None
model_name = None
for p in MODEL_CANDIDATES:
    if os.path.exists(p):
        model = joblib.load(p)
        model_name = os.path.basename(p)
        break

if model is None:
    raise FileNotFoundError('No trained model found in model/*.pkl; place one and restart')

is_pipeline_model = isinstance(model, Pipeline)
if not is_pipeline_model:
    print('WARNING: loaded model is not a Pipeline; this app expects a text pipeline (tfidf + classifier).')
    print('Run python train_model.py to train and save a proper pipeline to model/logistic_model.pkl.')

# tracking stats for dashboard (in-memory)
prediction_counts = Counter({'positive': 0, 'negative': 0, 'neutral': 0})
total_predictions = 0
cumulative_confidence = 0.0

@app.route('/')
def home():
    return render_template(
        'home.html',
        review="",
        prediction_text="",
        error_text=None,
        model_name=model_name,
        total_predictions=total_predictions,
        average_confidence=round((cumulative_confidence / total_predictions) * 100, 2) if total_predictions else 0,
        positive_count=prediction_counts['positive'],
        negative_count=prediction_counts['negative'],
        neutral_count=prediction_counts['neutral'],
        last_confidence=0
    )

@app.route('/prediction', methods=['POST'])
def prediction():
    global total_predictions, cumulative_confidence

    review = request.form.get("review")

    if not review:
        return render_template(
            'home.html',
            prediction_text="Please enter a review",
            error_text=None,
            review="",
            model_name=model_name,
            total_predictions=total_predictions,
            average_confidence=round((cumulative_confidence / total_predictions) * 100, 2) if total_predictions else 0,
            positive_count=prediction_counts['positive'],
            negative_count=prediction_counts['negative'],
            neutral_count=prediction_counts['neutral'],
            last_confidence=0
        )

    if not is_pipeline_model:
        return render_template(
            'home.html',
            review=review,
            prediction_text="",
            error_text='Model is not a text pipeline; run `python train_model.py` then restart',
            model_name=model_name,
            total_predictions=total_predictions,
            average_confidence=round((cumulative_confidence / total_predictions) * 100, 2) if total_predictions else 0,
            positive_count=prediction_counts['positive'],
            negative_count=prediction_counts['negative'],
            neutral_count=prediction_counts['neutral'],
            last_confidence=0
        )

    try:
        raw_pred = model.predict([review])[0]
        prediction_text = str(raw_pred)
    except Exception as e:
        return render_template(
            'home.html',
            review=review,
            prediction_text="",
            error_text=f'Prediction error: {e}',
            model_name=model_name,
            total_predictions=total_predictions,
            average_confidence=round((cumulative_confidence / total_predictions) * 100, 2) if total_predictions else 0,
            positive_count=prediction_counts['positive'],
            negative_count=prediction_counts['negative'],
            neutral_count=prediction_counts['neutral'],
            last_confidence=0
        )

    confidence = 0.0
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba([review])[0]
        bound = max(proba)
        confidence = float(bound)

    # Normalize label if output is numeric
    if prediction_text not in prediction_counts:
        # check for binary or temp labels
        if str(prediction_text) in ['0', '1'] and hasattr(model, 'classes_'):
            prediction_text = str(model.classes_[int(prediction_text)])
        elif prediction_text == '0':
            prediction_text = 'negative'
        elif prediction_text == '1':
            prediction_text = 'positive'

    if prediction_text not in prediction_counts:
        prediction_text = 'neutral'

    prediction_counts[prediction_text] += 1
    total_predictions += 1
    cumulative_confidence += confidence

    return render_template(
        'home.html',
        prediction_text=prediction_text,
        review=review,
        model_name=model_name,
        total_predictions=total_predictions,
        average_confidence=round((cumulative_confidence / total_predictions) * 100, 2),
        positive_count=prediction_counts['positive'],
        negative_count=prediction_counts['negative'],
        neutral_count=prediction_counts['neutral'],
        last_confidence=round(confidence * 100, 2)
    )

if __name__ == "__main__":
    app.run(debug=True)