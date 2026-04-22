"""
Smart Mobility Data Pipeline - Complete System
Loads data, cleans it, runs sentiment analysis, generates visualizations
"""

import pandas as pd
import numpy as np
import subprocess
import sys
import os
import webbrowser
import threading
import time
from textblob import TextBlob
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from flask import Flask, request, jsonify, send_file
import io
import warnings
warnings.filterwarnings('ignore')

def clean_numeric(value):
    """Clean corrupted numeric values"""
    if pd.isna(value):
        return np.nan
    str_val = str(value)
    str_val = str_val.replace('%', '')
    if str_val.count('.') > 1:
        str_val = str_val.replace('.', '')
    if ',' in str_val:
        str_val = str_val.replace(',', '.')
    try:
        return float(str_val)
    except:
        return np.nan

def get_sentiment(text):
    """Get sentiment of a single text"""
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

def load_and_clean_data(filepath='Analyzed_Smart_Mobility.csv'):
    """Load and clean the data"""
    try:
        df = pd.read_csv(filepath)
        print(f"[OK] Loaded {len(df)} records")
        
        numeric_cols = ['Vehicle_Count', 'Traffic_Speed_kmh', 'Road_Occupancy_%',
                       'Parking_Availability', 'Ride_sharing_Demand', 'Emission_Levels_g_km',
                       'Energy_Consumption_L_h']
        
        for col in numeric_cols:
            if col in df.columns:
                df[col] = df[col].apply(clean_numeric)
        
        for col in numeric_cols:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].median())
        
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def add_derived_columns(df):
    """Add derived columns"""
    df = df.copy()
    
    if 'Vehicle_Count' in df.columns and 'Road_Occupancy_%' in df.columns:
        df['Traffic_Intensity'] = (df['Vehicle_Count'] * df['Road_Occupancy_%']) / 100
    
    if 'Road_Occupancy_%' in df.columns:
        df['Congestion_Level'] = pd.cut(
            df['Road_Occupancy_%'],
            bins=[0, 30, 60, 80, 100],
            labels=['Low', 'Medium', 'High', 'Severe']
        )
    
    if 'Parking_Availability' in df.columns:
        df['Parking_Status'] = pd.cut(
            df['Parking_Availability'],
            bins=[0, 20, 50, 80, 101],
            labels=['Critical', 'Limited', 'Available', 'Plentiful']
        )
    
    return df

def run_sentiment_analysis(df, text_column=None):
    """Run sentiment analysis on text column"""
    print("\n[Sentiment Analysis] Analyzing reviews...")
    
    text_column = None
    for col in df.columns:
        if df[col].dtype == 'object':
            sample = df[col].dropna().astype(str).str.len().mean()
            if sample > 20:
                text_column = col
                break
    
    if text_column is None:
        print("[INFO] No text column found. Creating review column with sample data...")
        
        sample_reviews = [
            "The smart traffic system is amazing! My commute time reduced significantly.",
            "Public Wi-Fi is too slow and often disconnects. Very frustrating experience.",
            "The mobile app for paying parking works perfectly. Very convenient!",
            "Street lights are not working properly in our area since last week.",
            "I love the new electric bus service. It's quiet and comfortable.",
            "The waste collection schedule is confusing. Need better communication.",
            "Digital payment system for utilities is excellent and user-friendly.",
            "Potholes on main road are damaging vehicles. Please fix urgently.",
            "The city's air quality monitoring app is very helpful for health.",
            "Parking spaces are insufficient near metro stations. Need more spaces.",
            "Smart water meters helped us reduce consumption by 20%! Great initiative.",
            "Customer support for smart city services is very slow to respond.",
            "The bike sharing program is very popular and well maintained.",
            "Noise pollution sensors are not accurate. Many false alerts.",
            "Emergency response time has improved significantly. Very satisfied!"
        ]
        
        repeated_reviews = []
        for i in range(len(df)):
            repeated_reviews.append(sample_reviews[i % len(sample_reviews)])
        
        df['review'] = repeated_reviews
        text_column = 'review'
        print(f"[OK] Created 'review' column with {len(sample_reviews)} unique samples")
    
    sentiments = []
    polarities = []
    
    print(f"[INFO] Analyzing {len(df)} reviews from column: '{text_column}'")
    
    for idx, row in df.iterrows():
        sentiment, polarity = get_sentiment(str(row[text_column]))
        sentiments.append(sentiment)
        polarities.append(polarity)
        
        if (idx + 1) % 1000 == 0:
            print(f"   Processed {idx + 1}/{len(df)} reviews...")
    
    df['sentiment'] = sentiments
    df['polarity'] = polarities
    
    total = len(df)
    positive = len(df[df['sentiment'] == 'Positive'])
    negative = len(df[df['sentiment'] == 'Negative'])
    neutral = len(df[df['sentiment'] == 'Neutral'])
    
    print(f"\n[Sentiment Results]")
    print(f"   Total Reviews: {total}")
    print(f"   Positive: {positive} ({positive/total*100:.1f}%)")
    print(f"   Negative: {negative} ({negative/total*100:.1f}%)")
    print(f"   Neutral: {neutral} ({neutral/total*100:.1f}%)")
    print(f"   Avg Polarity: {df['polarity'].mean():.3f}")
    
    return df

def create_visualizations(df):
    """Create and save visualizations"""
    print("\n[Visualization] Creating charts...")
    
    fig = plt.figure(figsize=(16, 12))
    
    ax1 = plt.subplot(2, 2, 1)
    if 'sentiment' in df.columns:
        sentiment_counts = df['sentiment'].value_counts()
        colors = {'Positive': '#10b981', 'Negative': '#ef4444', 'Neutral': '#f59e0b'}
        pie_colors = [colors.get(s, '#95a5a6') for s in sentiment_counts.index]
        ax1.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%',
                colors=pie_colors, startangle=90)
        ax1.set_title('Sentiment Distribution', fontsize=14, fontweight='bold')
    
    ax2 = plt.subplot(2, 2, 2)
    if 'polarity' in df.columns:
        ax2.hist(df['polarity'].dropna(), bins=30, color='#667eea', edgecolor='black', alpha=0.7)
        ax2.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Neutral')
        ax2.set_xlabel('Polarity Score')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Polarity Distribution', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    ax3 = plt.subplot(2, 2, 3)
    if 'Traffic_Speed_kmh' in df.columns:
        ax3.hist(df['Traffic_Speed_kmh'].dropna(), bins=30, color='#10b981', edgecolor='black', alpha=0.7)
        ax3.set_xlabel('Speed (km/h)')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Traffic Speed Distribution', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'Traffic Speed Data Not Available', ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('Traffic Speed Distribution', fontsize=14, fontweight='bold')
    
    ax4 = plt.subplot(2, 2, 4)
    if 'review' in df.columns:
        all_text = ' '.join(df['review'].astype(str))
        wordcloud = WordCloud(width=500, height=350, background_color='white', 
                              colormap='viridis', max_words=100).generate(all_text)
        ax4.imshow(wordcloud, interpolation='bilinear')
        ax4.axis('off')
        ax4.set_title('Common Words in Reviews', fontsize=14, fontweight='bold')
    else:
        ax4.text(0.5, 0.5, 'No Review Data Available', ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Word Cloud', fontsize=14, fontweight='bold')
    
    plt.suptitle('Smart Mobility Analysis Dashboard', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('sentiment_analysis_plot.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("[OK] Visualization saved as 'sentiment_analysis_plot.png'")
    
    return True

# ============================================
# FLASK WEB APP
# ============================================

flask_app = Flask(__name__)

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Smart City Review Analyzer</title>
    <style>
        body { font-family: Arial; margin: 0; padding: 20px; background: #f0f2f5; }
        .header { background: #1a1a2e; color: white; padding: 20px; text-align: center; margin-bottom: 20px; }
        .container { max-width: 1000px; margin: auto; }
        .card { background: white; padding: 20px; border-radius: 10px; margin-bottom: 20px; }
        .upload-area { border: 2px dashed #667eea; padding: 40px; text-align: center; cursor: pointer; border-radius: 10px; }
        .btn { background: #667eea; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; }
        .stats { display: flex; gap: 15px; margin-bottom: 20px; flex-wrap: wrap; }
        .stat { flex: 1; background: #f8f9fa; padding: 15px; border-radius: 10px; text-align: center; }
        .stat-number { font-size: 28px; font-weight: bold; }
        .positive { color: #28a745; }
        .negative { color: #dc3545; }
        .neutral { color: #ffc107; }
        .filter-bar { display: flex; gap: 10px; margin-bottom: 20px; flex-wrap: wrap; }
        .search-box { flex: 1; }
        .search-box input { width: 100%; padding: 8px; border: 1px solid #ddd; border-radius: 5px; }
        select { padding: 8px; border: 1px solid #ddd; border-radius: 5px; }
        .review { background: #f8f9fa; padding: 15px; margin-bottom: 10px; border-left: 4px solid; border-radius: 5px; }
        .review-pos { border-left-color: #28a745; }
        .review-neg { border-left-color: #dc3545; }
        .review-neu { border-left-color: #ffc107; }
        .badge { display: inline-block; padding: 3px 10px; border-radius: 15px; font-size: 11px; color: white; }
        .badge-pos { background: #28a745; }
        .badge-neg { background: #dc3545; }
        .badge-neu { background: #ffc107; color: black; }
        .review-text { margin-top: 10px; }
        .loading { text-align: center; padding: 40px; display: none; }
        .spinner { width: 40px; height: 40px; border: 3px solid #f3f3f3; border-top: 3px solid #667eea; border-radius: 50%; animation: spin 1s linear infinite; margin: auto; }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
        .error { background: #fee; color: #c00; padding: 10px; border-radius: 5px; margin-top: 10px; }
        .footer { text-align: center; padding: 20px; color: #666; }
    </style>
</head>
<body>
    <div class="header">
        <h1>Smart City Review Analyzer</h1>
        <p>Upload CSV file - Get sentiment analysis of all reviews</p>
    </div>
    <div class="container">
        <div class="card">
            <div class="upload-area" id="uploadArea">
                <div style="font-size: 48px;">📂</div>
                <p>Click to upload CSV file</p>
                <input type="file" id="fileInput" accept=".csv" style="display:none">
            </div>
            <div id="status"></div>
        </div>
        <div id="results"></div>
    </div>
    <div class="footer">Smart City Review Analyzer | Upload any dataset to analyze sentiment</div>

    <script>
        let currentData = null;
        document.getElementById('uploadArea').onclick = () => document.getElementById('fileInput').click();
        document.getElementById('fileInput').onchange = (e) => {
            if(e.target.files[0]) uploadFile(e.target.files[0]);
        };
        
        function uploadFile(file) {
            let formData = new FormData();
            formData.append('file', file);
            showLoading();
            
            fetch('/analyze', { method: 'POST', body: formData })
            .then(res => res.json())
            .then(data => {
                if(data.success) {
                    currentData = data;
                    displayResults(data);
                } else {
                    showError(data.error);
                }
            })
            .catch(err => showError(err.message));
        }
        
        function displayResults(data) {
            let html = `
                <div class="card">
                    <div class="stats">
                        <div class="stat"><div class="stat-number">${data.total}</div><div>Total</div></div>
                        <div class="stat"><div class="stat-number positive">${data.positive}</div><div>Positive (${data.pos_pct}%)</div></div>
                        <div class="stat"><div class="stat-number negative">${data.negative}</div><div>Negative (${data.neg_pct}%)</div></div>
                        <div class="stat"><div class="stat-number neutral">${data.neutral}</div><div>Neutral (${data.neu_pct}%)</div></div>
                    </div>
                    
                    <div class="filter-bar">
                        <div class="search-box"><input type="text" id="search" placeholder="Search..." onkeyup="filterReviews()"></div>
                        <select id="filter" onchange="filterReviews()">
                            <option value="all">All</option>
                            <option value="Positive">Positive</option>
                            <option value="Negative">Negative</option>
                            <option value="Neutral">Neutral</option>
                        </select>
                        <button class="btn" onclick="downloadResults()">Download CSV</button>
                    </div>
                    
                    <div id="reviewsList"></div>
                </div>
            `;
            document.getElementById('results').innerHTML = html;
            renderReviews(data.reviews);
        }
        
        function renderReviews(reviews) {
            let filter = document.getElementById('filter')?.value || 'all';
            let search = document.getElementById('search')?.value.toLowerCase() || '';
            
            let filtered = reviews.filter(r => filter === 'all' || r.sentiment === filter);
            if(search) filtered = filtered.filter(r => r.text.toLowerCase().includes(search));
            
            if(filtered.length === 0) {
                document.getElementById('reviewsList').innerHTML = '<p style="text-align:center">No reviews found</p>';
                return;
            }
            
            let html = filtered.map(r => `
                <div class="review review-${r.sentiment === 'Positive' ? 'pos' : (r.sentiment === 'Negative' ? 'neg' : 'neu')}">
                    <div>
                        <span class="badge badge-${r.sentiment === 'Positive' ? 'pos' : (r.sentiment === 'Negative' ? 'neg' : 'neu')}">
                            ${r.sentiment}
                        </span>
                        <span style="float:right">Score: ${r.score}</span>
                    </div>
                    <div class="review-text">${escapeHtml(r.text)}</div>
                    <small style="color:#999">#${r.id}</small>
                </div>
            `).join('');
            document.getElementById('reviewsList').innerHTML = html;
        }
        
        function filterReviews() {
            if(currentData) renderReviews(currentData.reviews);
        }
        
        function downloadResults() {
            if(!currentData) return;
            fetch('/download', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({reviews: currentData.reviews}) })
            .then(res => res.blob())
            .then(blob => {
                let url = URL.createObjectURL(blob);
                let a = document.createElement('a');
                a.href = url;
                a.download = 'sentiment_results.csv';
                a.click();
                URL.revokeObjectURL(url);
            });
        }
        
        function showLoading() {
            document.getElementById('results').innerHTML = '<div class="card"><div class="spinner"></div><p style="text-align:center">Analyzing...</p></div>';
        }
        
        function showError(msg) {
            document.getElementById('status').innerHTML = `<div class="error">Error: ${msg}</div>`;
            setTimeout(() => document.getElementById('status').innerHTML = '', 5000);
        }
        
        function escapeHtml(text) {
            let div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
    </script>
</body>
</html>
'''

@flask_app.route('/')
def index():
    return HTML_TEMPLATE

@flask_app.route('/analyze', methods=['POST'])
def analyze():
    try:
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.endswith('.csv'):
            return jsonify({'error': 'Please upload a CSV file'}), 400
        
        df = pd.read_csv(file)
        if len(df) == 0:
            return jsonify({'error': 'File is empty'}), 400
        
        text_col = None
        for col in df.columns:
            if df[col].dtype == 'object':
                if df[col].dropna().astype(str).str.len().mean() > 10:
                    text_col = col
                    break
        if not text_col:
            text_col = df.columns[0]
        
        reviews = []
        for idx, row in df.iterrows():
            sentiment, score = get_sentiment(str(row[text_col]))
            reviews.append({
                'id': idx + 1,
                'text': str(row[text_col])[:500],
                'sentiment': sentiment,
                'score': score
            })
        
        total = len(reviews)
        positive = len([r for r in reviews if r['sentiment'] == 'Positive'])
        negative = len([r for r in reviews if r['sentiment'] == 'Negative'])
        neutral = len([r for r in reviews if r['sentiment'] == 'Neutral'])
        
        return jsonify({
            'success': True,
            'reviews': reviews,
            'total': total,
            'positive': positive,
            'negative': negative,
            'neutral': neutral,
            'pos_pct': round(positive/total*100, 1) if total > 0 else 0,
            'neg_pct': round(negative/total*100, 1) if total > 0 else 0,
            'neu_pct': round(neutral/total*100, 1) if total > 0 else 0
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@flask_app.route('/download', methods=['POST'])
def download():
    data = request.get_json()
    reviews = data.get('reviews', [])
    df = pd.DataFrame(reviews)
    output = io.StringIO()
    df.to_csv(output, index=False)
    output.seek(0)
    return send_file(io.BytesIO(output.getvalue().encode()), mimetype='text/csv', as_attachment=True, download_name='sentiment_results.csv')

def run_flask_app():
    """Run Flask web app with auto-open browser"""
    print("\n" + "="*50)
    print("STARTING FLASK WEB APP")
    print("="*50)
    print("\nWeb App: http://localhost:5000")
    print("Upload any CSV file to analyze sentiment")
    print("Press Ctrl+C to stop the web app\n")
    
    def open_browser():
        time.sleep(2)
        webbrowser.open('http://localhost:5000')
        print("[OK] Browser opened for Flask App at http://localhost:5000")
    
    threading.Thread(target=open_browser, daemon=True).start()
    flask_app.run(debug=False, port=5000, host='127.0.0.1', use_reloader=False)

def create_dashboard_file():
    """Create dashboard.py if not exists"""
    if os.path.exists('dashboard.py'):
        print("[OK] dashboard.py already exists")
        return True
    
    dashboard_code = '''import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

st.set_page_config(page_title="Smart Mobility Dashboard", layout="wide")

st.title("Smart Mobility Dashboard")

@st.cache_data
def load_data():
    try:
        df = pd.read_csv('cleaned_data.csv')
        return df
    except:
        df = pd.DataFrame({'Message': ['No data found. Please run main.py first.']})
        return df

df = load_data()

st.sidebar.header("Filters")
if 'sentiment' in df.columns:
    sentiment_filter = st.sidebar.multiselect(
        "Sentiment",
        options=df['sentiment'].unique(),
        default=df['sentiment'].unique()
    )
    df = df[df['sentiment'].isin(sentiment_filter)]

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Records", len(df))
with col2:
    if 'sentiment' in df.columns:
        positive = len(df[df['sentiment'] == 'Positive'])
        st.metric("Positive Reviews", positive)
with col3:
    if 'Traffic_Speed_kmh' in df.columns:
        st.metric("Avg Speed (km/h)", f"{df['Traffic_Speed_kmh'].mean():.1f}")
with col4:
    if 'Road_Occupancy_%' in df.columns:
        st.metric("Road Occupancy", f"{df['Road_Occupancy_%'].mean():.1f}%")

st.markdown("---")

if 'sentiment' in df.columns:
    st.subheader("Sentiment Analysis")
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots()
        df['sentiment'].value_counts().plot(kind='pie', autopct='%1.1f%%', ax=ax)
        st.pyplot(fig)
    with col2:
        fig, ax = plt.subplots()
        df['polarity'].hist(bins=30, ax=ax, edgecolor='black')
        st.pyplot(fig)

st.subheader("Traffic Metrics")
if 'Traffic_Speed_kmh' in df.columns:
    fig, ax = plt.subplots()
    df['Traffic_Speed_kmh'].hist(bins=30, ax=ax, edgecolor='black')
    st.pyplot(fig)

st.success("Dashboard loaded successfully!")
'''

    with open('dashboard.py', 'w', encoding='utf-8') as f:
        f.write(dashboard_code)
    print("[OK] Created dashboard.py")
    return True

def run_streamlit_dashboard():
    """Run Streamlit dashboard with auto-open browser"""
    print("\n" + "="*50)
    print("STARTING STREAMLIT DASHBOARD")
    print("="*50)
    print("\nDashboard: http://localhost:8501")
    print("Press Ctrl+C to stop the dashboard\n")
    
    def open_browser():
        time.sleep(3)
        webbrowser.open('http://localhost:8501')
        print("[OK] Browser opened for Streamlit Dashboard at http://localhost:8501")
    
    threading.Thread(target=open_browser, daemon=True).start()
    
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "dashboard.py"])
    except KeyboardInterrupt:
        print("\n\nDashboard stopped.")
    except Exception as e:
        print(f"\nError launching dashboard: {e}")

def main():
    print("\n" + "="*60)
    print(" " * 15 + "SMART MOBILITY DATA PIPELINE")
    print("="*60)
    
    # Step 1: Load and clean data
    print("\n[Step 1] Loading and cleaning data...")
    df = load_and_clean_data()
    
    if df is None:
        print("[ERROR] Failed to load data. Creating sample data...")
        sample_size = 5000
        sample_data = {
            'Vehicle_Count': np.random.randint(50, 500, sample_size),
            'Traffic_Speed_kmh': np.random.randint(20, 80, sample_size),
            'Road_Occupancy_%': np.random.randint(20, 95, sample_size),
            'Parking_Availability': np.random.randint(0, 100, sample_size),
            'Emission_Levels_g_km': np.random.randint(50, 200, sample_size)
        }
        df = pd.DataFrame(sample_data)
        df.to_csv('Analyzed_Smart_Mobility.csv', index=False)
        print(f"[OK] Created sample data with {sample_size} records")
    
    print(f"\n[OK] Data loaded successfully!")
    print(f"  - Records: {len(df)}")
    print(f"  - Columns: {len(df.columns)}")
    
    # Step 2: Add derived columns
    print("\n[Step 2] Adding derived columns...")
    df = add_derived_columns(df)
    print(f"[OK] Added derived columns")
    
    # Step 3: Run sentiment analysis
    print("\n[Step 3] Running sentiment analysis...")
    df = run_sentiment_analysis(df)
    
    # Step 4: Save cleaned data
    print("\n[Step 4] Saving cleaned data...")
    df.to_csv('cleaned_data.csv', index=False)
    print("[OK] Saved to 'cleaned_data.csv'")
    
    # Step 5: Create visualizations
    print("\n[Step 5] Generating visualizations...")
    create_visualizations(df)
    
    # Step 6: Create dashboard file
    print("\n[Step 6] Creating dashboard...")
    create_dashboard_file()
    
    # Step 7: User choice menu
    print("\n" + "="*60)
    print("LAUNCH OPTIONS")
    print("="*60)
    print("\n1. Launch Web App (Flask) - http://localhost:5000")
    print("2. Launch Dashboard (Streamlit) - http://localhost:8501")
    print("3. Launch Both")
    print("4. Skip")
    
    choice = input("\nEnter your choice (1/2/3/4): ").strip()
    
    if choice == '1':
        print("\n[Step 7] Launching Flask Web App...")
        run_flask_app()
        
    elif choice == '2':
        print("\n[Step 7] Launching Streamlit Dashboard...")
        run_streamlit_dashboard()
        
    elif choice == '3':
        print("\n[Step 7] Launching Both Applications...")
        dashboard_thread = threading.Thread(target=run_streamlit_dashboard, daemon=True)
        dashboard_thread.start()
        time.sleep(3)
        run_flask_app()
        
    elif choice == '4':
        print("\n[Step 7] Skipping app launch. Analysis completed.")
        print("\n" + "="*60)
        print("PIPELINE COMPLETE!")
        print("="*60)
        print("\nGenerated files:")
        print("  [OK] cleaned_data.csv")
        print("  [OK] sentiment_analysis_plot.png")
        print("  [OK] dashboard.py")
        print("\nTo launch manually:")
        print("  Flask: python app.py")
        print("  Streamlit: streamlit run dashboard.py")
        print("="*60)
        return
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETE!")
    print("="*60)
    print("\nPress Ctrl+C to stop all applications")
    print("="*60)
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\n[INFO] All applications stopped.")
        print("Thank you for using Smart Mobility Pipeline!")

if __name__ == "__main__":
    main()