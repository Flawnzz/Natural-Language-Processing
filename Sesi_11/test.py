import os 
import string 
import numpy as np 
import pandas as pd 
from numpy.linalg import norm 
import spacy 
import pickle 
from nltk.tokenize import word_tokenize 
from nltk.corpus import stopwords 
from nltk.tag import pos_tag 
from nltk.classify import NaiveBayesClassifier, accuracy
from nltk.probability import FreqDist 
from nltk.stem import WordNetLemmatizer 
from sklearn.feature_extraction.text import TfidfVectorizer 

lemmatizer = WordNetLemmatizer()
stopword = stopwords.words('english')
punctuation = string.punctuation 

def gettag(tag):
    if tag.startswith("J"):
        return 'a'
    elif tag.startswith('R'):
        return 'r'
    elif tag.startswith('V'):
        return 'v'
    else:
        return 'n'
    
def lemmatizing(tokens):
    list = []

    tagged = pos_tag(tokens)

    for word, tag in tagged:
        label = gettag(tag)
        result = lemmatizer.lemmatize(word, label)
        list.append(result)
    return list 

def preprocessing(sentence):
    sentence = sentence.lower()

    tokens = word_tokenize(sentence)

    tokens = [word for word in tokens if word not in stopword]
    tokens = [word for word in tokens if word not in punctuation]
    tokens = [word for word in tokens if word.isalpha()]

    tokens = lemmatizing(tokens)

    return tokens 

df = pd.read_csv('jobpostingdata.csv')
x = df['job']
y = df['fraudulent']

allword = " ".join(x)
allword = preprocessing(allword)
freq = FreqDist(allword)

vectorizer = TfidfVectorizer(stop_words='english')
doclist = [word for word in x]
x_tfidf = vectorizer.fit_transform(doclist)

nlp = spacy.load('en_core_web_sm')

def extract_feature(text):
    features = {}
    for word in freq.keys():
        feature[word] = word in text 
    return features 

featuresets = [(extract_feature(preprocessing(word)), label) for word, label in zip(x, y)]

model_path = 'naive_bayes_model.pkl'

def train():
    split = len(featuresets)
    trainset = featuresets[:int(split)]
    testset = featuresets[int(split):]

    classifier = NaiveBayesClassifier.train(trainset)

    acc = accuracy(classifier, testset)

    with open(model_path) as f:
        pickle.dump(classifier, f)
    return classifier 

def test():