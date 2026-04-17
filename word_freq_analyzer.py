#!/usr/bin/env python3
"""
Word Frequency Analyzer for Sentiment Analysis
Builds frequency dictionaries for positive/negative tweets
Visualizes word distributions
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re
import ollama
from openai import OpenAI
from dotenv import load_dotenv
import json

# Load environment variables
load_dotenv()

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

# Configure OpenAI to use Ollama
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

class WordFrequencyAnalyzer:
    def __init__(self):
        self.freqs = defaultdict(lambda: [0, 0])  # {word: [positive_count, negative_count]}
        self.stopwords = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()
        
    def process_tweet(self, tweet):
        """Clean and preprocess tweet text"""
        # Remove hyperlinks
        tweet = re.sub(r'https?:\/\/.*[\r\n]*', '', tweet)
        # Remove hashtags (only remove # but keep the word)
        tweet = re.sub(r'#', '', tweet)
        # Remove mentions
        tweet = re.sub(r'@', '', tweet)
        # Remove punctuation and numbers
        tweet = re.sub(r'[^a-zA-Z#]', ' ', tweet)
        # Convert to lowercase
        tweet = tweet.lower()
        # Split into words
        words = tweet.split()
        # Remove stopwords and stem
        processed = []
        for word in words:
            if word not in self.stopwords and len(word) > 2:
                stemmed = self.stemmer.stem(word)
                processed.append(stemmed)
        return processed
    
    def build_freqs(self, tweets, ys):
        """
        Build frequency dictionary
        
        Args:
            tweets: list of tweets
            ys: list of labels (1 for positive, 0 for negative)
        
        Returns:
            freqs: dictionary mapping (word, label) to count
        """
        for y, tweet in zip(ys, tweets):
            processed_words = self.process_tweet(tweet)
            for word in processed_words:
                if y == 1:  # Positive
                    self.freqs[word][0] += 1
                else:  # Negative
                    self.freqs[word][1] += 1
        
        return self.freqs
    
    def get_word_frequency_df(self):
        """Convert frequency dict to DataFrame"""
        words = []
        pos_counts = []
        neg_counts = []
        total_counts = []
        
        for word, counts in self.freqs.items():
            words.append(word)
            pos_counts.append(counts[0])
            neg_counts.append(counts[1])
            total_counts.append(counts[0] + counts[1])
        
        df = pd.DataFrame({
            'word': words,
            'positive_count': pos_counts,
            'negative_count': neg_counts,
            'total_count': total_counts,
            'sentiment_ratio': [p/(n+1) for p, n in zip(pos_counts, neg_counts)]
        })
        
        return df.sort_values('total_count', ascending=False)
    
    def visualize_top_words(self, n=20):
        """Visualize top N words by frequency"""
        df = self.get_word_frequency_df()
        top_words = df.head(n)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: Top words by total count
        axes[0, 0].barh(top_words['word'], top_words['total_count'], color='skyblue')
        axes[0, 0].set_xlabel('Total Count')
        axes[0, 0].set_title(f'Top {n} Words by Total Frequency')
        axes[0, 0].invert_yaxis()
        
        # Plot 2: Positive vs Negative comparison
        x = np.arange(len(top_words['word']))
        width = 0.35
        axes[0, 1].barh(x - width/2, top_words['positive_count'], width, label='Positive', color='green', alpha=0.7)
        axes[0, 1].barh(x + width/2, top_words['negative_count'], width, label='Negative', color='red', alpha=0.7)
        axes[0, 1].set_yticks(x)
        axes[0, 1].set_yticklabels(top_words['word'])
        axes[0, 1].set_xlabel('Count')
        axes[0, 1].set_title('Positive vs Negative Word Frequency')
        axes[0, 1].legend()
        
        # Plot 3: Sentiment ratio (positive/negative)
        colors = ['green' if ratio > 1 else 'red' for ratio in top_words['sentiment_ratio']]
        axes[1, 0].barh(top_words['word'], top_words['sentiment_ratio'], color=colors)
        axes[1, 0].axvline(x=1, color='black', linestyle='--', label='Neutral (ratio=1)')
        axes[1, 0].set_xlabel('Positive/Negative Ratio')
        axes[1, 0].set_title('Sentiment Ratio (>1 = Positive, <1 = Negative)')
        axes[1, 0].legend()
        axes[1, 0].invert_yaxis()
        
        # Plot 4: Heatmap of top 15 words
        heatmap_data = []
        for _, row in df.head(15).iterrows():
            heatmap_data.append([row['positive_count'], row['negative_count']])
        
        sns.heatmap(heatmap_data, 
                   xticklabels=['Positive', 'Negative'],
                   yticklabels=df.head(15)['word'],
                   annot=True, 
                   fmt='d',
                   cmap='YlOrRd',
                   ax=axes[1, 1])
        axes[1, 1].set_title('Word Frequency Heatmap')
        
        plt.tight_layout()
        plt.savefig('word_frequency_analysis.png', dpi=100, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def visualize_word_cloud(self):
        """Create word cloud visualization"""
        try:
            from wordcloud import WordCloud
            
            # Create positive word cloud
            pos_words = {word: counts[0] for word, counts in self.freqs.items() if counts[0] > 0}
            neg_words = {word: counts[1] for word, counts in self.freqs.items() if counts[1] > 0}
            
            fig, axes = plt.subplots(1, 2, figsize=(15, 6))
            
            if pos_words:
                pos_wc = WordCloud(width=400, height=400, background_color='white', colormap='Greens')
                pos_wc.generate_from_frequencies(pos_words)
                axes[0].imshow(pos_wc, interpolation='bilinear')
                axes[0].set_title('Positive Words', fontsize=16)
                axes[0].axis('off')
            
            if neg_words:
                neg_wc = WordCloud(width=400, height=400, background_color='white', colormap='Reds')
                neg_wc.generate_from_frequencies(neg_words)
                axes[1].imshow(neg_wc, interpolation='bilinear')
                axes[1].set_title('Negative Words', fontsize=16)
                axes[1].axis('off')
            
            plt.tight_layout()
            plt.savefig('word_cloud.png', dpi=100, bbox_inches='tight')
            plt.show()
            
        except ImportError:
            print("WordCloud not installed. Install with: pip install wordcloud")
    
    def get_sentiment_score(self, tweet):
        """Calculate sentiment score for a tweet"""
        processed_words = self.process_tweet(tweet)
        score = 0
        for word in processed_words:
            if word in self.freqs:
                pos_count = self.freqs[word][0]
                neg_count = self.freqs[word][1]
                score += (pos_count - neg_count)
        return score
    
    def analyze_with_ollama(self, tweet):
        """Use Ollama to analyze sentiment"""
        prompt = f"""Analyze the sentiment of this tweet and respond with ONLY one word (positive, negative, or neutral):
        
Tweet: "{tweet}"
        
Sentiment:"""
        
        try:
            response = ollama.chat(model='llama3.2:1b', messages=[
                {'role': 'user', 'content': prompt}
            ])
            return response['message']['content'].strip().lower()
        except:
            return "neutral"

# Sample dataset
def create_sample_dataset():
    """Create sample tweets for demonstration"""
    tweets = [
        "I love this product! It's amazing and works great",
        "This is terrible, worst purchase ever",
        "Happy with the service, very satisfied customer",
        "Disappointed, waste of money",
        "Excellent quality, highly recommend",
        "Bad experience, would not buy again",
        "Awesome features, love it so much",
        "Horrible customer support, very rude",
        "Perfect delivery, exactly what I wanted",
        "Not good, poor quality product"
    ]
    
    labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]  # 1=positive, 0=negative
    
    return tweets, labels

def main():
    print("=" * 60)
    print("WORD FREQUENCY ANALYZER FOR SENTIMENT ANALYSIS")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = WordFrequencyAnalyzer()
    
    # Load sample dataset
    print("\n1. Loading sample tweets...")
    tweets, labels = create_sample_dataset()
    print(f"   Loaded {len(tweets)} tweets")
    
    # Build frequency dictionary
    print("\n2. Building frequency dictionary...")
    freqs = analyzer.build_freqs(tweets, labels)
    print(f"   Found {len(freqs)} unique words")
    
    # Display frequency table
    print("\n3. Top 10 most frequent words:")
    df = analyzer.get_word_frequency_df()
    print(df.head(10).to_string(index=False))
    
    # Visualizations
    print("\n4. Generating visualizations...")
    analyzer.visualize_top_words(n=15)
    print("   ✓ Saved: word_frequency_analysis.png")
    
    try:
        analyzer.visualize_word_cloud()
        print("   ✓ Saved: word_cloud.png")
    except:
        print("   ⚠ Word cloud skipped (install wordcloud for this feature)")
    
    # Test sentiment analysis
    print("\n5. Testing sentiment analysis on new tweets:")
    test_tweets = [
        "I absolutely love this amazing product!",
        "This is the worst thing ever made",
        "It's okay, nothing special"
    ]
    
    for tweet in test_tweets:
        score = analyzer.get_sentiment_score(tweet)
        sentiment = "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"
        print(f"\n   Tweet: {tweet}")
        print(f"   Score: {score} ({sentiment})")
    
    # Export results
    print("\n6. Exporting results...")
    df.to_csv('word_frequencies.csv', index=False)
    print("   ✓ Saved: word_frequencies.csv")
    
    # Save frequency dict as JSON
    freq_dict = {word: {'positive': counts[0], 'negative': counts[1]} 
                 for word, counts in analyzer.freqs.items()}
    with open('frequency_dict.json', 'w') as f:
        json.dump(freq_dict, f, indent=2)
    print("   ✓ Saved: frequency_dict.json")
    
    print("\n" + "=" * 60)
    print("✅ ANALYSIS COMPLETE!")
    print("=" * 60)
    print("\nGenerated files:")
    print("  📊 word_frequency_analysis.png - Visualization plots")
    print("  🖼️ word_cloud.png - Word cloud (if wordcloud installed)")
    print("  📁 word_frequencies.csv - Frequency data table")
    print("  📁 frequency_dict.json - Raw frequency dictionary")

if __name__ == "__main__":
    main()