
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Smart Mobility Dashboard", layout="wide")
st.title("Smart Mobility Data Dashboard")

df = pd.read_csv('Analyzed_Smart_Mobility_Cleaned.csv')

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Records", f"{len(df):,}")
col2.metric("Total Columns", len(df.columns))
col3.metric("Numeric Columns", len(df.select_dtypes(include=['number']).columns))
col4.metric("Categorical Columns", len(df.select_dtypes(include=['object']).columns))

st.subheader("Data Preview")
st.dataframe(df.head(100))

if 'Sentiment' in df.columns:
    st.subheader("Sentiment Analysis")
    sentiment_counts = df['Sentiment'].value_counts()
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots()
        colors = ['#2ecc71', '#e74c3c', '#95a5a6']
        ax.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%', colors=colors)
        ax.set_title('Sentiment Distribution')
        st.pyplot(fig)
    with col2:
        fig, ax = plt.subplots()
        bars = ax.bar(sentiment_counts.index, sentiment_counts.values, color=colors, edgecolor='black')
        ax.set_title('Sentiment Count')
        ax.set_xlabel('Sentiment')
        ax.set_ylabel('Count')
        for bar, val in zip(bars, sentiment_counts.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, str(val), ha='center', va='bottom')
        st.pyplot(fig)

numeric_cols = df.select_dtypes(include=['number']).columns
if len(numeric_cols) > 0:
    st.subheader("Data Distributions")
    cols = st.columns(2)
    for i, col in enumerate(numeric_cols[:4]):
        with cols[i % 2]:
            fig, ax = plt.subplots(figsize=(8, 5))
            df[col].hist(bins=30, ax=ax, edgecolor='black', color='steelblue')
            ax.set_title(f'Distribution of {col}', fontsize=14, fontweight='bold')
            ax.set_xlabel(col)
            ax.set_ylabel('Frequency')
            st.pyplot(fig)

if len(numeric_cols) > 1:
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(df[numeric_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
    st.pyplot(fig)

st.sidebar.markdown("## About")
st.sidebar.info("This dashboard displays Smart Mobility data analysis including sentiment analysis, distributions, and correlations.")
