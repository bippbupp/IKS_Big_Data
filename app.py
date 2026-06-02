from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import json
import pandas as pd
import numpy as np
from werkzeug.utils import secure_filename
import threading

from data_processor import DataProcessor
from model_trainer import ModelTrainer

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500 MB

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global state
state = {
    'status': 'idle',         # idle | uploading | preprocessing | training | done | error
    'message': '',
    'progress': 0,
    'stats': None,
    'charts': None,
    'metrics': None,
    'feature_importance': None,
    'predictions_chart': None,
}
processor = DataProcessor()
trainer = ModelTrainer()


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() == 'csv'


def run_pipeline(filepath):
    global state
    try:
        # ── 1. Load ──────────────────────────────────────────────────────────
        state.update(status='preprocessing', message='Загрузка данных...', progress=10)
        df = processor.load(filepath)

        # ── 2. Preprocess ────────────────────────────────────────────────────
        state.update(message='Предобработка данных...', progress=25)
        df_clean, preprocessing_info = processor.preprocess(df)

        # ── 3. EDA / charts ─────────────────────────────────────────────────
        state.update(message='Анализ и визуализация...', progress=45)
        stats = processor.get_stats(df_clean, preprocessing_info)
        charts = processor.get_charts(df_clean)

        state['stats'] = stats
        state['charts'] = charts

        # ── 4. Train ─────────────────────────────────────────────────────────
        state.update(status='training', message='Обучение модели...', progress=60)
        metrics, fi, pred_chart = trainer.train(df_clean)

        state.update(
            status='done',
            message='Готово!',
            progress=100,
            metrics=metrics,
            feature_importance=fi,
            predictions_chart=pred_chart,
        )
    except Exception as e:
        state.update(status='error', message=str(e), progress=0)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    global state
    if 'file' not in request.files:
        return jsonify(error='Файл не выбран'), 400
    f = request.files['file']
    if f.filename == '':
        return jsonify(error='Пустое имя файла'), 400
    if not allowed_file(f.filename):
        return jsonify(error='Только CSV файлы'), 400

    filename = secure_filename(f.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    state.update(status='uploading', message='Загрузка файла...', progress=5, stats=None,
                 charts=None, metrics=None, feature_importance=None, predictions_chart=None)
    f.save(filepath)

    thread = threading.Thread(target=run_pipeline, args=(filepath,), daemon=True)
    thread.start()
    return jsonify(ok=True)


@app.route('/status')
def status():
    return jsonify(state)


@app.route('/dataset/download')
def download_dataset():
    """Generate and serve a ready-made demo dataset."""
    import io
    from generate_dataset import generate_housing_dataset
    csv_bytes = generate_housing_dataset()
    return app.response_class(
        csv_bytes,
        mimetype='text/csv',
        headers={'Content-Disposition': 'attachment; filename=housing_dataset.csv'}
    )


if __name__ == '__main__':
    app.run(debug=True, port=5000)
