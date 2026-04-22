import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Simple style settings that always work
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['font.size'] = 10

print("="*70)
print("SMART MOBILITY DATA VISUALIZATION")
print("="*70)

# CORRECTED filename
filename = 'Analyzed_Smart_Mobility.csv'

# Check if file exists
if not os.path.exists(filename):
    print(f"\n❌ ERROR: File '{filename}' not found!")
    print("\n📁 Files found in current directory:")
    for file in os.listdir('.'):
        if file.endswith('.csv'):
            print(f"   • {file}")
    exit()

# Load the dataset
df = pd.read_csv(filename)
print(f"✅ Successfully loaded: {filename}")
print(f"\n📊 Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")

# Display columns
print(f"\n📋 Columns in dataset:")
for i, col in enumerate(df.columns, 1):
    print(f"   {i}. {col}")

# Data preprocessing
print("\n" + "="*70)
print("DATA PREPROCESSING")
print("="*70)

# Convert date columns if present
for col in df.columns:
    if any(word in col.lower() for word in ['date', 'time', 'datetime', 'timestamp']):
        try:
            df[col] = pd.to_datetime(df[col])
            print(f"✅ Converted '{col}' to datetime format")
        except:
            pass

# Handle missing values
missing_before = df.isnull().sum().sum()
if missing_before > 0:
    print(f"\n⚠️ Found {missing_before} missing values")
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ['float64', 'int64']:
                df[col].fillna(df[col].median(), inplace=True)
                print(f"   ✅ Filled missing values in '{col}' with median")
            else:
                df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown', inplace=True)
                print(f"   ✅ Filled missing values in '{col}' with mode")
else:
    print("✅ No missing values found")

# Remove duplicates
initial_rows = len(df)
df = df.drop_duplicates()
if initial_rows > len(df):
    print(f"✅ Removed {initial_rows - len(df)} duplicate rows")
else:
    print("✅ No duplicate rows found")

# Identify column types
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()

print(f"\n📊 Data Type Summary:")
print(f"   • Numeric columns: {len(numeric_cols)}")
print(f"   • Categorical columns: {len(categorical_cols)}")
print(f"   • Datetime columns: {len(datetime_cols)}")

if len(numeric_cols) > 0:
    print(f"\n📈 Numeric columns: {numeric_cols[:5]}")
if len(categorical_cols) > 0:
    print(f"📊 Categorical columns: {categorical_cols[:5]}")

# Create visualizations
print("\n" + "="*70)
print("CREATING VISUALIZATIONS")
print("="*70)

# Create a figure with subplots
fig = plt.figure(figsize=(20, 24))

plot_num = 1

# 1. Histograms of numeric columns
if len(numeric_cols) > 0:
    ax = plt.subplot(4, 3, plot_num)
    for col in numeric_cols[:4]:
        df[col].hist(bins=30, alpha=0.5, label=col, edgecolor='black')
    ax.set_title('Distribution of Key Metrics', fontsize=12, fontweight='bold')
    ax.set_xlabel('Value')
    ax.set_ylabel('Frequency')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plot_num += 1
else:
    plot_num += 1

# 2. Correlation Heatmap
if len(numeric_cols) > 1:
    ax = plt.subplot(4, 3, plot_num)
    corr_matrix = df[numeric_cols].corr()
    im = ax.imshow(corr_matrix, cmap='coolwarm', aspect='auto')
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(numeric_cols)))
    ax.set_yticks(range(len(numeric_cols)))
    ax.set_xticklabels(numeric_cols, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(numeric_cols, fontsize=8)
    ax.set_title('Correlation Matrix', fontsize=12, fontweight='bold')
    plot_num += 1
else:
    plot_num += 1

# 3. Box plots
if len(numeric_cols) > 0:
    ax = plt.subplot(4, 3, plot_num)
    data_to_plot = [df[col].dropna() for col in numeric_cols[:6]]
    bp = ax.boxplot(data_to_plot, labels=numeric_cols[:6], patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    ax.set_title('Box Plots - Outlier Detection', fontsize=12, fontweight='bold')
    ax.set_xlabel('Variables')
    ax.set_ylabel('Values')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)
    plot_num += 1
else:
    plot_num += 1

# 4. Time Series (if datetime columns exist)
if len(datetime_cols) > 0 and len(numeric_cols) > 0:
    ax = plt.subplot(4, 3, plot_num)
    df_sorted = df.sort_values(datetime_cols[0])
    for col in numeric_cols[:3]:
        ax.plot(df_sorted[datetime_cols[0]], df_sorted[col], marker='o', markersize=2, label=col, alpha=0.7)
    ax.set_title('Time Series Trends', fontsize=12, fontweight='bold')
    ax.set_xlabel(datetime_cols[0])
    ax.set_ylabel('Values')
    ax.legend()
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)
    plot_num += 1
else:
    plot_num += 1

# 5. Pie chart for first categorical column
if len(categorical_cols) > 0:
    ax = plt.subplot(4, 3, plot_num)
    top_categories = df[categorical_cols[0]].value_counts().head(6)
    if len(top_categories) > 0:
        colors = plt.cm.Set3(np.linspace(0, 1, len(top_categories)))
        ax.pie(top_categories.values, labels=top_categories.index, autopct='%1.1f%%', 
               colors=colors, startangle=90)
        ax.set_title(f'Distribution of {categorical_cols[0]}', fontsize=12, fontweight='bold')
    plot_num += 1
else:
    plot_num += 1

# 6. Bar chart for categorical data
if len(categorical_cols) > 0:
    ax = plt.subplot(4, 3, plot_num)
    top_categories = df[categorical_cols[0]].value_counts().head(8)
    if len(top_categories) > 0:
        colors = plt.cm.viridis(np.linspace(0, 1, len(top_categories)))
        bars = ax.bar(range(len(top_categories)), top_categories.values, color=colors, edgecolor='black')
        ax.set_title(f'Frequency of {categorical_cols[0]}', fontsize=12, fontweight='bold')
        ax.set_xlabel(categorical_cols[0])
        ax.set_ylabel('Count')
        ax.set_xticks(range(len(top_categories)))
        ax.set_xticklabels(top_categories.index, rotation=45, ha='right')
        for bar, val in zip(bars, top_categories.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                   str(val), ha='center', va='bottom', fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')
    plot_num += 1
else:
    plot_num += 1

# 7. Scatter plot
if len(numeric_cols) >= 2:
    ax = plt.subplot(4, 3, plot_num)
    ax.scatter(df[numeric_cols[0]], df[numeric_cols[1]], alpha=0.5, c='steelblue', edgecolors='black')
    # Add trend line
    z = np.polyfit(df[numeric_cols[0]], df[numeric_cols[1]], 1)
    p = np.poly1d(z)
    ax.plot(df[numeric_cols[0]].sort_values(), p(df[numeric_cols[0]].sort_values()), 
            "r--", alpha=0.8, label=f'Trend (slope: {z[0]:.2f})')
    ax.set_title(f'{numeric_cols[0]} vs {numeric_cols[1]}', fontsize=12, fontweight='bold')
    ax.set_xlabel(numeric_cols[0])
    ax.set_ylabel(numeric_cols[1])
    ax.legend()
    ax.grid(True, alpha=0.3)
    plot_num += 1
else:
    plot_num += 1

# 8. Violin plot
if len(categorical_cols) > 0 and len(numeric_cols) > 0:
    ax = plt.subplot(4, 3, plot_num)
    top_cat = df[categorical_cols[0]].value_counts().head(5).index
    df_filtered = df[df[categorical_cols[0]].isin(top_cat)]
    
    # Prepare data for violin plot
    violin_data = [df_filtered[df_filtered[categorical_cols[0]] == cat][numeric_cols[0]].dropna() 
                   for cat in top_cat]
    parts = ax.violinplot(violin_data, positions=range(len(top_cat)), showmeans=True, showmedians=True)
    ax.set_xticks(range(len(top_cat)))
    ax.set_xticklabels(top_cat, rotation=45, ha='right')
    ax.set_title(f'{numeric_cols[0]} by {categorical_cols[0]}', fontsize=12, fontweight='bold')
    ax.set_xlabel(categorical_cols[0])
    ax.set_ylabel(numeric_cols[0])
    ax.grid(True, alpha=0.3)
    plot_num += 1
else:
    plot_num += 1

# 9. Line plot for trend
if len(numeric_cols) >= 2:
    ax = plt.subplot(4, 3, plot_num)
    for col in numeric_cols[:4]:
        ax.plot(df.index[:100], df[col][:100], linewidth=2, label=col, alpha=0.8)
    ax.set_title('Trend Analysis (First 100 records)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Record Index')
    ax.set_ylabel('Values')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plot_num += 1
else:
    plot_num += 1

# 10. Horizontal bar chart
if len(numeric_cols) > 0 and len(df[numeric_cols[0]].unique()) < 20:
    ax = plt.subplot(4, 3, plot_num)
    top_values = df[numeric_cols[0]].value_counts().head(10).sort_values()
    if len(top_values) > 0:
        bars = ax.barh(range(len(top_values)), top_values.values, color='teal', edgecolor='black')
        ax.set_yticks(range(len(top_values)))
        ax.set_yticklabels([f'{val:.1f}' for val in top_values.index], fontsize=8)
        ax.set_title(f'Top Values: {numeric_cols[0]}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Frequency')
        for bar, val in zip(bars, top_values.values):
            ax.text(val + 0.5, bar.get_y() + bar.get_height()/2, str(val), va='center', fontsize=9)
        ax.grid(True, alpha=0.3, axis='x')
    plot_num += 1
else:
    plot_num += 1

# 11. Density plot
if len(numeric_cols) > 0:
    ax = plt.subplot(4, 3, plot_num)
    for col in numeric_cols[:3]:
        df[col].plot(kind='density', ax=ax, label=col, alpha=0.5)
    ax.set_title('Density Distribution', fontsize=12, fontweight='bold')
    ax.set_xlabel('Values')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plot_num += 1
else:
    plot_num += 1

# 12. Statistics table
ax = plt.subplot(4, 3, plot_num)
ax.axis('tight')
ax.axis('off')
if len(numeric_cols) > 0:
    stats_df = df[numeric_cols].describe().round(2)
    table = ax.table(cellText=stats_df.values,
                     rowLabels=stats_df.index,
                     colLabels=stats_df.columns,
                     cellLoc='center',
                     loc='center',
                     bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.2, 1.5)
    ax.set_title('Summary Statistics', fontsize=12, fontweight='bold', pad=20)

plt.suptitle('SMART MOBILITY DATA VISUALIZATION DASHBOARD', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

print("\n" + "="*70)
print("✅ VISUALIZATION COMPLETE!")
print("="*70)

# Generate summary
print("\n📊 VISUALIZATION SUMMARY:")
print(f"   • Total visualizations: 12")
print(f"   • Numeric features: {len(numeric_cols)}")
print(f"   • Categorical features: {len(categorical_cols)}")
print(f"   • Datetime features: {len(datetime_cols)}")

if len(numeric_cols) > 1:
    print("\n💡 Key Correlations Found:")
    corr_matrix = df[numeric_cols].corr()
    for i in range(len(corr_matrix)):
        for j in range(i+1, len(corr_matrix)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > 0.5:
                direction = "positive" if corr_val > 0 else "negative"
                print(f"   • {direction} correlation ({corr_val:.3f}): {corr_matrix.columns[i]} ↔ {corr_matrix.columns[j]}")

print("\n✨ Analysis complete! The dashboard shows 12 visualizations.")