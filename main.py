import numpy as np
import pandas as pd
import re
from bs4 import BeautifulSoup
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv("questions.csv", encoding='utf-8')

def preprocess(q):
    q = str(q).lower().strip()
    q = q.replace('%', ' percent').replace('$', ' dollar ').replace('₹', ' rupee ')
    q = q.replace('€', ' euro ').replace('@', ' at ').replace('[math]', '')

    q = re.sub(r'([0-9]+)000000000', r'\1b', q)
    q = re.sub(r'([0-9]+)000000', r'\1m', q)
    q = re.sub(r'([0-9]+)000', r'\1k', q)

    contractions = {
        "can't": "can not","won't": "will not","n't": " not","'re": " are","'s": " is",
        "'d": " would","'ll": " will","'t": " not","'ve": " have","'m": " am"
    }

    q = ' '.join([contractions.get(word, word) for word in q.split()])
    q = BeautifulSoup(q, "html.parser").get_text()
    q = re.sub(r'\W+', ' ', q).strip()
    return q

df['question1'] = df['question1'].apply(preprocess)
df['question2'] = df['question2'].apply(preprocess)

df['q1_len'] = df['question1'].str.len()
df['q2_len'] = df['question2'].str.len()

df['q1_num_words'] = df['question1'].apply(lambda x: len(x.split()))
df['q2_num_words'] = df['question2'].apply(lambda x: len(x.split()))

def common_words(row):
    w1 = set(row['question1'].split())
    w2 = set(row['question2'].split())
    return len(w1 & w2)

def total_words(row):
    w1 = set(row['question1'].split())
    w2 = set(row['question2'].split())
    return len(w1) + len(w2)

df['word_common'] = df.apply(common_words, axis=1)
df['word_total'] = df.apply(total_words, axis=1)
df['word_share'] = df['word_common'] / (df['word_total'] + 1e-6)

import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
STOP_WORDS = set(stopwords.words("english"))

def fetch_token_features(row):
    q1 = row['question1']
    q2 = row['question2']

    SAFE_DIV = 0.0001
    features = [0.0]*8

    q1_tokens = q1.split()
    q2_tokens = q2.split()

    if not q1_tokens or not q2_tokens:
        return features

    q1_words = set([w for w in q1_tokens if w not in STOP_WORDS])
    q2_words = set([w for w in q2_tokens if w not in STOP_WORDS])

    q1_stops = set(q1_tokens) - q1_words
    q2_stops = set(q2_tokens) - q2_words

    common_word = len(q1_words & q2_words)
    common_stop = len(q1_stops & q2_stops)
    common_token = len(set(q1_tokens) & set(q2_tokens))

    features[0] = common_word / (min(len(q1_words), len(q2_words)) + SAFE_DIV)
    features[1] = common_word / (max(len(q1_words), len(q2_words)) + SAFE_DIV)
    features[2] = common_stop / (min(len(q1_stops), len(q2_stops)) + SAFE_DIV)
    features[3] = common_stop / (max(len(q1_stops), len(q2_stops)) + SAFE_DIV)
    features[4] = common_token / (min(len(q1_tokens), len(q2_tokens)) + SAFE_DIV)
    features[5] = common_token / (max(len(q1_tokens), len(q2_tokens)) + SAFE_DIV)
    features[6] = int(q1_tokens[-1] == q2_tokens[-1])
    features[7] = int(q1_tokens[0] == q2_tokens[0])

    return features

token_features = df.apply(fetch_token_features, axis=1)

df["cwc_min"] = token_features.map(lambda x: x[0])
df["cwc_max"] = token_features.map(lambda x: x[1])
df["csc_min"] = token_features.map(lambda x: x[2])
df["csc_max"] = token_features.map(lambda x: x[3])
df["ctc_min"] = token_features.map(lambda x: x[4])
df["ctc_max"] = token_features.map(lambda x: x[5])
df["last_word_eq"] = token_features.map(lambda x: x[6])
df["first_word_eq"] = token_features.map(lambda x: x[7])

def lcs_length(s1, s2):
    m = [[0]*(len(s2)+1) for _ in range(len(s1)+1)]
    longest = 0
    for i in range(1, len(s1)+1):
        for j in range(1, len(s2)+1):
            if s1[i-1] == s2[j-1]:
                m[i][j] = m[i-1][j-1] + 1
                longest = max(longest, m[i][j])
    return longest

def fetch_length_features(row):
    q1 = row['question1']
    q2 = row['question2']

    features = [0.0]*3
    q1_tokens = q1.split()
    q2_tokens = q2.split()

    if not q1_tokens or not q2_tokens:
        return features

    features[0] = abs(len(q1_tokens) - len(q2_tokens))
    features[1] = (len(q1_tokens) + len(q2_tokens)) / 2
    lcs = lcs_length(q1, q2)
    features[2] = lcs / (min(len(q1), len(q2)) + 1)

    return features

length_features = df.apply(fetch_length_features, axis=1)

df['abs_len_diff'] = length_features.map(lambda x: x[0])
df['mean_len'] = length_features.map(lambda x: x[1])
df['longest_substr_ratio'] = length_features.map(lambda x: x[2])


from rapidfuzz import fuzz

def fetch_fuzzy_features(row):
    q1 = row['question1']
    q2 = row['question2']

    return [
        fuzz.QRatio(q1, q2),
        fuzz.partial_ratio(q1, q2),
        fuzz.token_sort_ratio(q1, q2),
        fuzz.token_set_ratio(q1, q2)
    ]

fuzzy_features = df.apply(fetch_fuzzy_features, axis=1)

df['fuzz_ratio'] = fuzzy_features.map(lambda x: x[0])
df['fuzz_partial'] = fuzzy_features.map(lambda x: x[1])
df['token_sort'] = fuzzy_features.map(lambda x: x[2])
df['token_set'] = fuzzy_features.map(lambda x: x[3])

from sklearn.preprocessing import MinMaxScaler
X = MinMaxScaler().fit_transform(df[['cwc_min','cwc_max','csc_min','csc_max','ctc_min','ctc_max','last_word_eq','first_word_eq','abs_len_diff','mean_len','longest_substr_ratio']])
y = df['is_duplicate'].values

ques_df = df[['question1','question2']]
final_df = df.drop(columns=['id','qid1','qid2','question1','question2'])

from sklearn.feature_extraction.text import CountVectorizer
questions = list(ques_df['question1']) + list(ques_df['question2'])

cv = CountVectorizer(max_features=2500)
q1_arr, q2_arr = np.vsplit(cv.fit_transform(questions).toarray(), 2)

temp_df1 = pd.DataFrame(q1_arr, index=ques_df.index)
temp_df2 = pd.DataFrame(q2_arr, index=ques_df.index)
temp_df = pd.concat([temp_df1, temp_df2], axis=1)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(final_df.iloc[:,1:].values, final_df.iloc[:,0].values, test_size=0.2, random_state=1)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

rf = RandomForestClassifier()
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
print(accuracy_score(y_test, y_pred))

from xgboost import XGBClassifier

xgb = XGBClassifier()
xgb.fit(X_train, y_train)
y_pred1 = xgb.predict(X_test)
print(accuracy_score(y_test, y_pred1))

from sklearn.metrics import confusion_matrix
print(confusion_matrix(y_test, y_pred))

import pickle
pickle.dump(rf, open('model.pkl','wb'))
pickle.dump(cv, open('cv.pkl','wb'))