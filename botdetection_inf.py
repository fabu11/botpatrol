import nltk
import regex as re
import numpy as np
import pandas as pd
import codecs
import emoji
from textblob import TextBlob
import joblib
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer


sia = SentimentIntensityAnalyzer()

numeric_features = [
    'Word_Count',
    'Url_Count',
    'Retweet',
    'Mentions_Count',
    'Hashtags_Count',
    'QuesMark_Count',
    'Exclamations_Count',
    'SpecialCharacters_Count',
    'Nouns_Count',
    'Pronouns_Count',
    'Verb_Count',
    'Adverb_Count',
    'Positive_Word_Ratio',
    'Negative_Word_Ratio',
    'Neutral_Word_Ratio'
]

# clean text
# used to normalize text for training and inference
def clean_tweet_bytes(t):
    t = str(t)
    # Remove leading b' or b" and trailing quotes
    if t.startswith("b'") or t.startswith('b"'):
        t = t[2:-1]

    # normalize tweet (credit BERTweet)
    # convert @<user> to just @user
    t = re.sub(r'@\w+', '@user', t)

    # remove links that were added by dataset
    t = re.sub(r'https://t\.co/\S+', '', t)
    t = re.sub(r'http://t\.co/\S+', '', t)

    # Clean escaped newlines / multiple spaces
    t = re.sub(r'\\n', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t


def extract_feats(text):
    d = {}
    d["clean_text"] = clean_tweet_bytes(text)

    # Word Count
    d["Word_Count"] = len(d["clean_text"].split())

    # URL Count
    d["Url_Count"] = len(re.findall(r'http[s]?://\S+', d["clean_text"]))

    # Retweet?
    d["Retweet"] = 1 if d["clean_text"].startswith("RT @") else 0

    # Mentions
    d["Mentions_Count"] = len(re.findall(r'@\w+', d["clean_text"]))

    # Hashtags
    d["Hashtags_Count"] = len(re.findall(r'#\w+', d["clean_text"]))

    # ? and !
    d["QuesMark_Count"] = d["clean_text"].count('?')
    d["Exclamations_Count"] = d["clean_text"].count('!')

    # Special characters
    d["SpecialCharacters_Count"] = len(re.findall(r'[^\w\s]', d["clean_text"]))

    # Nouns
    words = word_tokenize(d["clean_text"])
    pos_tags = pos_tag(words)
    stop_words = set(stopwords.words('english'))

    d["Nouns_Count"] = len([w for w,p in pos_tags if p.startswith("NN") and w.lower() not in stop_words])
    d["Pronouns_Count"] = len([w for w,p in pos_tags if p.startswith("PRP") and w.lower() not in stop_words])
    d["Verb_Count"] = len([w for w,p in pos_tags if p.startswith("VB") and w.lower() not in stop_words])
    d["Adverb_Count"] = len([w for w,p in pos_tags if p.startswith("RB") and w.lower() not in stop_words])

    # Sentiment ratios
    tokens = words
    num_words = len(tokens)

    pos_words = [w for w in tokens if sia.polarity_scores(w)['compound'] > 0]
    neg_words = [w for w in tokens if sia.polarity_scores(w)['compound'] < 0]
    neu_words = [w for w in tokens if sia.polarity_scores(w)['compound'] == 0]

    d["Positive_Word_Ratio"] = len(pos_words) / num_words if num_words else 0
    d["Negative_Word_Ratio"] = len(neg_words) / num_words if num_words else 0
    d["Neutral_Word_Ratio"]  = len(neu_words) / num_words if num_words else 0

    return pd.DataFrame([d])

def run_inf(text, model):
    input_df = extract_feats(text)
    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]
    print("Inf on Tweet:", text)
    print("Prediction:", "Bot" if prediction == 1 else "Human")
    print("Confidence:", f"{proba[prediction]*100:.2f}%")

def main():
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')
    nltk.download('vader_lexicon')
    nltk.download('averaged_perceptron_tagger')
    nltk.download('averaged_perceptron_tagger_eng')


    model = joblib.load("models/bot_classifier.pkl")

    while(1):
        text = input("Enter a tweet (or type 'exit' to quit): ")

        if text.lower().strip() == "exit":
            print("Exiting.")
            break

        run_inf(text, model)



if(__name__ == '__main__'):
    main()
