"""
Simple Sentiment Model - Works without heavy dependencies
"""

import csv
import random

def load_csv_data(filename='smart_city_dataset.csv'):
    """Load CSV data without pandas"""
    data = []
    try:
        with open(filename, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                data.append(row)
        print(f"✅ Loaded {len(data)} rows from {filename}")
        return data
    except FileNotFoundError:
        print(f"❌ File {filename} not found, creating sample data")
        return create_sample_data()

def create_sample_data():
    """Create sample data"""
    data = []
    for i in range(100):
        row = {
            'City Name': f'City_{i+1}',
            'Smart Infrastructure Score': str(random.randint(20, 100)),
            'Safety Index': str(random.randint(20, 100)),
            'Air Quality Index': str(random.randint(20, 100))
        }
        data.append(row)
    print(f"✅ Created {len(data)} sample rows")
    return data

def calculate_sentiment(score):
    """Calculate sentiment based on score"""
    score = float(score)
    if score >= 70:
        return "Positive"
    elif score <= 40:
        return "Negative"
    else:
        return "Neutral"

def analyze_sentiment(data):
    """Analyze sentiment of the dataset"""
    
    print("\n" + "="*50)
    print("SENTIMENT ANALYSIS")
    print("="*50)
    
    # Find the best column for sentiment
    if data and 'Smart Infrastructure Score' in data[0]:
        col = 'Smart Infrastructure Score'
    elif data and 'Safety Index' in data[0]:
        col = 'Safety Index'
    else:
        col = list(data[0].keys())[1] if len(data[0].keys()) > 1 else list(data[0].keys())[0]
    
    print(f"📊 Using column: {col}")
    
    # Calculate sentiment for each row
    positive = 0
    negative = 0
    neutral = 0
    
    for row in data:
        score = float(row.get(col, 50))
        sentiment = calculate_sentiment(score)
        row['sentiment'] = sentiment
        
        if sentiment == 'Positive':
            positive += 1
        elif sentiment == 'Negative':
            negative += 1
        else:
            neutral += 1
    
    total = len(data)
    
    print("\n📈 SENTIMENT DISTRIBUTION:")
    print(f"  Positive: {positive} ({positive/total*100:.1f}%)")
    print(f"  Negative: {negative} ({negative/total*100:.1f}%)")
    print(f"  Neutral: {neutral} ({neutral/total*100:.1f}%)")
    
    # Save results
    save_results(data)
    
    return data

def save_results(data, filename='sentiment_results.csv'):
    """Save results to CSV"""
    if not data:
        return
    
    keys = data[0].keys()
    with open(filename, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(data)
    
    print(f"\n✅ Results saved to '{filename}'")

def predict_sentiment(value, threshold_high=70, threshold_low=40):
    """Predict sentiment for a single value"""
    if value >= threshold_high:
        return "Positive"
    elif value <= threshold_low:
        return "Negative"
    else:
        return "Neutral"

if __name__ == "__main__":
    # Load data
    data = load_csv_data('smart_city_dataset.csv')
    
    # Analyze sentiment
    data = analyze_sentiment(data)
    
    # Test prediction
    print("\n" + "="*50)
    print("TEST PREDICTION")
    print("="*50)
    
    test_values = [85, 50, 35]
    for val in test_values:
        sentiment = predict_sentiment(val)
        print(f"Score {val} → {sentiment}")
    
    print("\n✅ Sentiment analysis completed!")