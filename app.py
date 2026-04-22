import os
import webbrowser
import threading
import time
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import pandas as pd
import numpy as np
from textblob import TextBlob

app = Flask(__name__, template_folder='.')

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'csv'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_sentiment(text):
    if pd.isna(text) or text == "":
        return "Neutral", 0
    try:
        blob = TextBlob(str(text))
        polarity = blob.sentiment.polarity
        if polarity > 0.1:
            return "Positive", polarity
        elif polarity < -0.1:
            return "Negative", polarity
        else:
            return "Neutral", polarity
    except:
        return "Neutral", 0

def analyze_csv(filepath):
    try:
        df = pd.read_csv(filepath)
        if len(df) == 0:
            return {'success': False, 'error': 'CSV file is empty'}
        
        # Show available columns for debugging
        print(f"Available columns: {list(df.columns)}")
        
        # Find text column - check multiple possibilities
        text_column = None
        possible_columns = ['review', 'text', 'comment', 'feedback', 'message', 
                           'Review', 'Text', 'Comment', 'Feedback', 'Message',
                           'citizen_review', 'Citizen_Review', 'complaint', 
                           'suggestion', 'description', 'content', 'body']
        
        # First check for exact matches
        for col in possible_columns:
            if col in df.columns:
                text_column = col
                break
        
        # If not found, take first string column
        if text_column is None:
            for col in df.columns:
                if df[col].dtype == 'object':
                    # Check if column has text (average length > 10)
                    avg_len = df[col].dropna().astype(str).str.len().mean()
                    if avg_len > 10:
                        text_column = col
                        break
        
        # If still not found, just take first column
        if text_column is None:
            text_column = df.columns[0]
        
        print(f"Using text column: {text_column}")
        
        results = []
        for idx, row in df.iterrows():
            text = str(row[text_column])
            if text and text != 'nan':
                sentiment, score = get_sentiment(text)
            else:
                sentiment, score = "Neutral", 0
            
            results.append({
                'id': idx + 1,
                'text': text[:500] if text and text != 'nan' else "No review text",
                'sentiment': sentiment,
                'score': round(score, 3)
            })
        
        total = len(results)
        positive = len([r for r in results if r['sentiment'] == 'Positive'])
        negative = len([r for r in results if r['sentiment'] == 'Negative'])
        neutral = len([r for r in results if r['sentiment'] == 'Neutral'])
        
        return {
            'success': True,
            'total': total,
            'positive': positive,
            'negative': negative,
            'neutral': neutral,
            'positive_percent': round(positive/total*100, 1) if total > 0 else 0,
            'negative_percent': round(negative/total*100, 1) if total > 0 else 0,
            'neutral_percent': round(neutral/total*100, 1) if total > 0 else 0,
            'results': results,
            'text_column': text_column,
            'columns': list(df.columns)
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'success': False, 'error': 'Please upload CSV file'}), 400
    
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    result = analyze_csv(filepath)
    
    try:
        os.remove(filepath)
    except:
        pass
    
    return jsonify(result)

def open_browser():
    time.sleep(1.5)
    webbrowser.open('http://localhost:5000')

if __name__ == '__main__':
    print("\n" + "="*50)
    print("  SMART CITY SENTIMENT ANALYZER")
    print("  Upload CSV - Get Sentiment Analysis")
    print("  http://localhost:5000")
    print("="*50 + "\n")
    
    threading.Thread(target=open_browser, daemon=True).start()
    app.run(debug=False, port=5000, host='127.0.0.1', use_reloader=False)