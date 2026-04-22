import pandas as pd
import numpy as np

def load_my_data():
    """Load and clean the data"""
    try:
        df = pd.read_csv('cleaned_data.csv')
        print("[OK] Loaded cleaned data")
        return df
    except:
        try:
            df = pd.read_csv('Analyzed_Smart_Mobility.csv')
            print("[OK] Loaded raw data")
            
            def clean_num(x):
                if pd.isna(x):
                    return np.nan
                x = str(x)
                x = x.replace('%', '')
                if x.count('.') > 1:
                    x = x.replace('.', '')
                if ',' in x:
                    x = x.replace(',', '.')
                try:
                    return float(x)
                except:
                    return np.nan
            
            numeric_cols = ['Vehicle_Count', 'Traffic_Speed_kmh', 'Road_Occupancy_%',
                           'Parking_Availability', 'Ride_Sharing_Demand']
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = df[col].apply(clean_num)
                    df[col] = df[col].fillna(df[col].median())
            
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return None

class DataPreprocessor:
    def __init__(self, df=None):
        if df is None:
            self.df = load_my_data()
        else:
            self.df = df
        self.label_encoders = {}
    
    def handle_missing_values(self):
        """Handle missing values in the dataset"""
        print("Handling missing values...")
        for col in self.df.columns:
            if self.df[col].dtype in ['float64', 'int64']:
                if self.df[col].isnull().any():
                    median_val = self.df[col].median()
                    self.df[col] = self.df[col].fillna(median_val)
                    print(f"  - Filled {col} with median: {median_val:.2f}")
            else:
                if self.df[col].isnull().any():
                    if len(self.df[col].mode()) > 0:
                        mode_val = self.df[col].mode()[0]
                    else:
                        mode_val = 'Unknown'
                    self.df[col] = self.df[col].fillna(mode_val)
                    print(f"  - Filled {col} with mode: {mode_val}")
        return self.df
    
    def remove_outliers(self, columns=None, method='iqr'):
        """Remove outliers using IQR method"""
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns
        
        before = len(self.df)
        for col in columns:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            self.df = self.df[(self.df[col] >= lower_bound) & (self.df[col] <= upper_bound)]
        
        after = len(self.df)
        print(f"Removed {before - after} outliers")
        return self.df
    
    def encode_categorical(self):
        """Encode categorical variables"""
        print("Encoding categorical variables...")
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            unique_vals = self.df[col].unique()
            self.label_encoders[col] = {val: i for i, val in enumerate(unique_vals)}
            self.df[f'{col}_encoded'] = self.df[col].map(self.label_encoders[col])
            print(f"  - Encoded {col} with {len(unique_vals)} unique values")
        
        return self.df
    
    def scale_features(self, method='standard'):
        """Scale numerical features manually"""
        print("Scaling features...")
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if not col.endswith('_encoded')]
        
        for col in numeric_cols:
            if method == 'standard':
                mean_val = self.df[col].mean()
                std_val = self.df[col].std()
                if std_val > 0:
                    self.df[f'{col}_scaled'] = (self.df[col] - mean_val) / std_val
                else:
                    self.df[f'{col}_scaled'] = 0
            elif method == 'minmax':
                min_val = self.df[col].min()
                max_val = self.df[col].max()
                if max_val > min_val:
                    self.df[f'{col}_scaled'] = (self.df[col] - min_val) / (max_val - min_val)
                else:
                    self.df[f'{col}_scaled'] = 0
        
        print(f"  - Scaled {len(numeric_cols)} numeric features")
        return self.df
    
    def create_interaction_features(self):
        """Create interaction features"""
        print("Creating interaction features...")
        
        if 'Vehicle_Count' in self.df.columns and 'Traffic_Speed_kmh' in self.df.columns:
            self.df['vehicle_density'] = self.df['Vehicle_Count'] / (self.df['Traffic_Speed_kmh'] + 1)
            print("  - Created vehicle_density")
        
        if 'Road_Occupancy_%' in self.df.columns and 'Vehicle_Count' in self.df.columns:
            self.df['congestion_impact'] = self.df['Road_Occupancy_%'] * self.df['Vehicle_Count'] / 100
            print("  - Created congestion_impact")
        
        if 'Traffic_Speed_kmh' in self.df.columns and 'Vehicle_Count' in self.df.columns:
            self.df['speed_efficiency'] = self.df['Traffic_Speed_kmh'] / (self.df['Vehicle_Count'] + 1)
            print("  - Created speed_efficiency")
        
        if 'Parking_Availability' in self.df.columns:
            self.df['parking_pressure'] = 100 - self.df['Parking_Availability']
            print("  - Created parking_pressure")
        
        return self.df
    
    def get_preprocessing_summary(self):
        """Get summary of preprocessing"""
        return {
            'shape': self.df.shape,
            'columns': len(self.df.columns),
            'numeric_cols': len(self.df.select_dtypes(include=[np.number]).columns),
            'categorical_cols': len(self.df.select_dtypes(include=['object']).columns),
            'missing_values': self.df.isnull().sum().sum()
        }
    
    def run_full_preprocessing(self):
        """Run complete preprocessing pipeline"""
        print("\n" + "="*50)
        print("PREPROCESSING PIPELINE")
        print("="*50)
        
        if self.df is None:
            print("[ERROR] No data loaded!")
            return None
        
        print(f"\nInitial shape: {self.df.shape}")
        
        print("\n[1/5] Handling missing values...")
        self.handle_missing_values()
        
        print("\n[2/5] Removing outliers...")
        self.remove_outliers()
        
        print("\n[3/5] Creating interaction features...")
        self.create_interaction_features()
        
        print("\n[4/5] Encoding categorical variables...")
        self.encode_categorical()
        
        print("\n[5/5] Scaling features...")
        self.scale_features()
        
        print("\n" + "="*50)
        print("PREPROCESSING COMPLETE")
        print("="*50)
        summary = self.get_preprocessing_summary()
        print(f"Final shape: {summary['shape']}")
        print(f"Total columns: {summary['columns']}")
        print(f"Numeric columns: {summary['numeric_cols']}")
        print(f"Categorical columns: {summary['categorical_cols']}")
        print(f"Missing values: {summary['missing_values']}")
        
        return self.df

if __name__ == "__main__":
    print("\n" + "="*50)
    print("DATA PREPROCESSING")
    print("="*50)
    
    preprocessor = DataPreprocessor()
    processed_df = preprocessor.run_full_preprocessing()
    
    if processed_df is not None:
        processed_df.to_csv('preprocessed_data.csv', index=False)
        print("\n[OK] Saved preprocessed data to 'preprocessed_data.csv'")
        
        print("\nSample of preprocessed data (first 5 rows):")
        print(processed_df.head())
        
        print("\nAvailable columns after preprocessing:")
        print(processed_df.columns.tolist())
    else:
        print("[ERROR] Preprocessing failed!")