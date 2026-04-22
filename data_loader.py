"""
Data Loader for Smart City Datasets
Works with Analyzed_Smart_Mobility.csv or smart_city_dataset.csv
"""

import pandas as pd
import numpy as np
import os

def clean_numeric(series):
    """Clean numeric values from string columns"""
    def clean_num(value):
        if pd.isna(value):
            return np.nan
        str_val = str(value)
        str_val = str_val.replace('%', '').replace(',', '')
        if str_val.count('.') > 1:
            str_val = str_val.replace('.', '')
        try:
            return float(str_val)
        except:
            return np.nan
    
    return series.apply(clean_num)
def load_data(filepath=None):
    """Auto-detect and load available dataset"""
    
    print("="*50)
    print("LOADING SMART CITY DATA")
    print("="*50)
    
    # List of possible filenames
    possible_files = [
        'smart_city_dataset.csv',
        'Analyzed_Smart_Mobility.csv',
        'cleaned_smart_mobility.csv',
        'city_data.csv'
    ]
    
    # If filepath provided, use it
    if filepath:
        possible_files = [filepath]
    
    # Find the first existing file
    selected_file = None
    for file in possible_files:
        if os.path.exists(file):
            selected_file = file
            print(f"✅ Found file: {file}")
            break
    
    if selected_file is None:
        print("❌ No dataset file found!")
        print("📁 Files in current directory:")
        for f in os.listdir('.'):
            if f.endswith('.csv'):
                print(f"   - {f}")
        return None
    
    try:
        # Load the data
        df = pd.read_csv(selected_file)
        print(f"✅ Loaded {len(df)} rows")
        print(f"📊 Columns: {df.columns.tolist()}")
        
        # Function to clean numeric values
        def clean_num(value):
            if pd.isna(value):
                return np.nan
            str_val = str(value)
            str_val = str_val.replace('%', '')
            str_val = str_val.replace(',', '')
            if str_val.count('.') > 1:
                str_val = str_val.replace('.', '')
            try:
                return float(str_val)
            except:
                return np.nan
        
        # Clean numeric columns if they exist
        numeric_cols = df.select_dtypes(include=['object']).columns
        for col in numeric_cols:
            try:
                # Try to convert to numeric
                test_val = df[col].dropna().iloc[0] if len(df[col].dropna()) > 0 else ''
                float(str(test_val).replace('%', '').replace(',', ''))
                df[col] = df[col].apply(clean_num)
                print(f"  ✅ Cleaned column: {col}")
            except:
                pass
        
        # Create sentiment if not exists
        if 'sentiment' not in df.columns:
            if 'Smart Infrastructure Score' in df.columns:
                df['sentiment'] = df['Smart Infrastructure Score'].apply(
                    lambda x: 'Positive' if x >= 70 else ('Negative' if x <= 40 else 'Neutral')
                )
                print("✅ Created sentiment from Smart Infrastructure Score")
            elif 'Vehicle_Count' in df.columns:
                df['sentiment'] = df['Vehicle_Count'].apply(
                    lambda x: 'Positive' if x < 100 else ('Negative' if x > 200 else 'Neutral')
                )
                print("✅ Created sentiment from Vehicle_Count")
            elif 'Sentiment_Score' in df.columns:
                df['sentiment'] = df['Sentiment_Score'].apply(
                    lambda x: 'Positive' if x > 0.1 else ('Negative' if x < -0.1 else 'Neutral')
                )
                print("✅ Created sentiment from Sentiment_Score")
        
        # Create review text if not exists
        if 'review_text' not in df.columns:
            df['review_text'] = df.apply(lambda row: str(row.values)[:200], axis=1)
            print("✅ Created review_text column")
        
        # Save cleaned data
        output_file = 'cleaned_data.csv'
        df.to_csv(output_file, index=False)
        print(f"✅ Saved cleaned data to '{output_file}'")
        
        # Display sentiment distribution
        if 'sentiment' in df.columns:
            print("\n📈 SENTIMENT DISTRIBUTION:")
            sentiment_counts = df['sentiment'].value_counts()
            total = len(df)
            for sent, count in sentiment_counts.items():
                print(f"  {sent}: {count} ({count/total*100:.1f}%)")
        
        return df
        
    except Exception as e:
        print(f"❌ Error loading file: {e}")
        return None

def get_data_summary(df):
    """Get summary of the dataframe"""
    if df is None:
        return None
    
    return {
        'rows': len(df),
        'columns': len(df.columns),
        'column_names': df.columns.tolist(),
        'numeric_columns': df.select_dtypes(include=['number']).columns.tolist(),
        'text_columns': df.select_dtypes(include=['object']).columns.tolist()
    }

def get_sentiment_stats(df):
    """Get sentiment statistics"""
    if df is None or 'sentiment' not in df.columns:
        return None
    
    counts = df['sentiment'].value_counts()
    total = len(df)
    
    return {
        'positive': int(counts.get('Positive', 0)),
        'negative': int(counts.get('Negative', 0)),
        'neutral': int(counts.get('Neutral', 0)),
        'positive_pct': round(counts.get('Positive', 0) / total * 100, 1),
        'negative_pct': round(counts.get('Negative', 0) / total * 100, 1),
        'neutral_pct': round(counts.get('Neutral', 0) / total * 100, 1),
        'total': total
    }

def preview_data(df, n=5):
    """Preview first n rows"""
    if df is None:
        return
    print(f"\n🔍 First {n} rows:")
    display_cols = ['sentiment', 'review_text'] if 'sentiment' in df.columns else df.columns[:3]
    available_cols = [col for col in display_cols if col in df.columns]
    print(df[available_cols].head(n))

if __name__ == "__main__":
    # Load the data
    df = load_data()
    
    if df is not None:
        # Get summary
        summary = get_data_summary(df)
        print(f"\n📊 DATA SUMMARY:")
        print(f"  Rows: {summary['rows']}")
        print(f"  Columns: {summary['columns']}")
        
        # Get sentiment stats
        stats = get_sentiment_stats(df)
        if stats:
            print(f"\n📈 SENTIMENT STATS:")
            print(f"  Positive: {stats['positive']} ({stats['positive_pct']}%)")
            print(f"  Negative: {stats['negative']} ({stats['negative_pct']}%)")
            print(f"  Neutral: {stats['neutral']} ({stats['neutral_pct']}%)")
            print(f"  Total: {stats['total']}")
        
        # Preview data
        preview_data(df)
        
        print("\n✅ Data loader completed successfully!")
    else:
        print("\n❌ Data loader failed!")
        print("\n📝 To fix this:")
        print("   1. Run: python create_dataset.py")
        print("   2. Or place your CSV file in this folder")