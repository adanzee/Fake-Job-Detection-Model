import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os
from data_loader import load_data, preprocess_data

def generate_eda_report(df, output_dir):
    """
    Generates visualizations and saves them to the output directory.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print("Generating Class Distribution Plot...")
    plt.figure(figsize=(6, 4))
    sns.countplot(x='fraudulent', data=df)
    plt.title('Class Distribution (0=Real, 1=Fake)')
    plt.savefig(os.path.join(output_dir, 'class_distribution.png'))
    plt.close()
    
    print("Generating Text Length Distribution...")
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='text_length', hue='fraudulent', kde=True, bins=50)
    plt.title('Text Length Distribution by Class')
    plt.savefig(os.path.join(output_dir, 'text_length_distribution.png'))
    plt.close()
    
    print("Generating Word Clouds...")
    # Fake Jobs WordCloud
    fake_text = " ".join(df[df['fraudulent'] == 1]['text'])
    if fake_text:
        wc_fake = WordCloud(width=800, height=400, background_color='white', colormap='Reds').generate(fake_text)
        plt.figure(figsize=(10, 5))
        plt.imshow(wc_fake, interpolation='bilinear')
        plt.axis('off')
        plt.title('Word Cloud - Fake Jobs')
        plt.savefig(os.path.join(output_dir, 'wordcloud_fake.png'))
        plt.close()
    
    # Real Jobs WordCloud (sample to save time/memory)
    real_text = " ".join(df[df['fraudulent'] == 0]['text'].sample(n=min(2000, len(df[df['fraudulent']==0])), random_state=42))
    if real_text:
        wc_real = WordCloud(width=800, height=400, background_color='white', colormap='Greens').generate(real_text)
        plt.figure(figsize=(10, 5))
        plt.imshow(wc_real, interpolation='bilinear')
        plt.axis('off')
        plt.title('Word Cloud - Real Jobs')
        plt.savefig(os.path.join(output_dir, 'wordcloud_real.png'))
        plt.close()
        
    print(f"EDA Report generated in {output_dir}")

if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), '../data/fake_job_postings.csv')
    output_dir = os.path.join(os.path.dirname(__file__), '../eda_reports')
    
    try:
        df = load_data(data_path)
        df = preprocess_data(df)
        generate_eda_report(df, output_dir)
    except Exception as e:
        print(f"Error: {e}")
