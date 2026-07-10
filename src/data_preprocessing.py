import re
import os
import urllib.request
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer

# Ensure NLTK resources are available
def download_nltk_resources():
    resources = {
        'stopwords': 'corpora/stopwords',
        'wordnet': 'corpora/wordnet',
        'omw-1.4': 'corpora/omw-1.4'
    }
    for res_name, res_path in resources.items():
        try:
            nltk.data.find(res_path)
        except LookupError:
            try:
                nltk.download(res_name, quiet=True)
            except Exception as e:
                print(f"Warning: Failed to download NLTK resource '{res_name}': {e}")

download_nltk_resources()

class TextPreprocessor:
    def __init__(self):
        try:
            self.stop_words = set(stopwords.words('english'))
        except Exception:
            # Fallback stopword list if nltk fails
            self.stop_words = {
                'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd",
                'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers',
                'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
                'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
                'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
                'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
                'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
                'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
                'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
                'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should',
                "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't",
                'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't",
                'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't",
                'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"
            }
        try:
            self.lemmatizer = WordNetLemmatizer()
        except Exception:
            self.lemmatizer = None

    def clean_text(self, text: str) -> str:
        """
        Cleans raw input text: lowercases, removes HTML tags, special characters, 
        extra spaces, stopwords, and applies lemmatization.
        """
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        
        # Remove HTML tags (if any)
        text = re.sub(r'<[^>]+>', ' ', text)
        
        # Remove special characters, punctuation, and digits
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # Split into tokens
        tokens = text.split()
        
        # Remove stopwords and apply lemmatization
        cleaned_tokens = []
        for token in tokens:
            if token not in self.stop_words and len(token) > 1:
                if self.lemmatizer:
                    try:
                        token = self.lemmatizer.lemmatize(token)
                    except Exception:
                        pass
                cleaned_tokens.append(token)
                
        return " ".join(cleaned_tokens)

def generate_synthetic_data(num_samples: int = 1500) -> pd.DataFrame:
    """
    Generates high-quality simulated email corpus for training and development.
    Ensures the application works flawlessly even when offline.
    """
    np.random.seed(42)
    
    spam_phrases = [
        "URGENT: Click here to claim your $1000 Walmart gift card! Limited time offer, act now!",
        "Double your money in 24 hours! Guaranteed investment returns in Bitcoin. Safe and secure.",
        "Buy cheap Viagra, Cialis and other medications online without prescription! Free shipping.",
        "Dear winner, you have been selected for a cash prize of $50,000. Call this number immediately.",
        "Refinance your mortgage today! Lowest interest rates guaranteed. Click here to apply.",
        "Special promotion! Get 90% off on all software downloads. Click this link to buy.",
        "Lose 10 pounds in 3 days! Natural herbal diet pills. Order your free trial now.",
        "Earn $5000 a week working from home. No experience required. Enroll today!",
        "Your account has been compromised! Click this link immediately to reset your password.",
        "Congratulations! Your email address has won our weekly sweepstakes. Reply to claim."
    ]
    
    ham_phrases = [
        "Hi Team, please find attached the weekly progress report. Let me know if you have any feedback.",
        "Hi, are we still meeting for lunch today at 1:00 PM? Let me know where you want to go.",
        "Your Amazon package has been delivered to your front porch. Please check the items.",
        "Dear student, this is a reminder that your final internship report draft is due next Monday.",
        "Can you send me the updated slides for the client presentation? Thanks!",
        "The server migration was completed successfully last night. Let us know if you find any bugs.",
        "Hey, thanks for the birthday wishes! Hope you are doing well.",
        "Dear customer, your monthly bank statement is now available to view online. Log in to your portal.",
        "Let's schedule a call tomorrow afternoon to discuss the database schema updates.",
        "Could you please review the attached document and sign it by the end of the day?"
    ]
    
    data = []
    # Base spam rate around 20-25%
    for _ in range(num_samples):
        is_spam = np.random.choice([0, 1], p=[0.77, 0.23])
        if is_spam == 1:
            phrase = np.random.choice(spam_phrases)
            # Add some random junk words
            phrase += " " + " ".join(np.random.choice(["free", "click", "now", "offer", "prize", "cash", "account", "link"], 3))
        else:
            phrase = np.random.choice(ham_phrases)
            phrase += " " + " ".join(np.random.choice(["meeting", "report", "update", "project", "time", "review", "work"], 3))
        data.append({"label": "spam" if is_spam == 1 else "ham", "text": phrase})
        
    return pd.DataFrame(data)

def load_dataset() -> pd.DataFrame:
    """
    Attempts to download the SMS Spam Collection dataset from a public URL.
    Falls back to generating synthetic data if the download fails or if offline.
    """
    # Try finding spam_dataset.csv in common relative locations
    possible_paths = [
        "data/spam_dataset.csv",
        "../data/spam_dataset.csv",
        "../../data/spam_dataset.csv",
        "./spam_dataset.csv"
    ]
    for path in possible_paths:
        if os.path.exists(path):
            try:
                return pd.read_csv(path)
            except Exception:
                pass
                
    # Find project root dynamically by checking for src or app.py
    root_dir = "."
    for parent in [".", "..", "../.."]:
        if os.path.exists(os.path.join(parent, "app.py")) or os.path.exists(os.path.join(parent, "src")):
            root_dir = parent
            break
            
    target_dir = os.path.join(root_dir, "data")
    os.makedirs(target_dir, exist_ok=True)
    local_path = os.path.join(target_dir, "spam_dataset.csv")
    
    if os.path.exists(local_path):
        try:
            return pd.read_csv(local_path)
        except Exception:
            pass

    url = "https://raw.githubusercontent.com/justmarkham/DAT8/master/data/sms.tsv"
    print("Attempting to download SMS Spam Collection dataset...")
    try:
        temp_path = os.path.join(target_dir, "temp_sms.tsv")
        urllib.request.urlretrieve(url, temp_path)
        df = pd.read_csv(temp_path, sep="\t", names=["label", "text"])
        os.remove(temp_path)
        # Save to local CSV for future runs
        df.to_csv(local_path, index=False)
        print("Dataset downloaded and saved successfully.")
        return df
    except Exception as e:
        print(f"Failed to download dataset ({e}). Generating high-quality synthetic dataset instead...")
        df = generate_synthetic_data(1500)
        df.to_csv(local_path, index=False)
        return df

if __name__ == "__main__":
    df = load_dataset()
    print(f"Dataset shape: {df.shape}")
    print(df["label"].value_counts())
    
    preprocessor = TextPreprocessor()
    sample = "URGENT! Call 09066362231 to claim your $1000 prize now!"
    cleaned = preprocessor.clean_text(sample)
    print(f"Raw: {sample}")
    print(f"Cleaned: {cleaned}")
