import streamlit as st
import pickle
import numpy as np
import re
from bs4 import BeautifulSoup
from rapidfuzz import fuzz
from nltk.corpus import stopwords

STOP_WORDS = set(stopwords.words("english"))

model = pickle.load(open('model.pkl', 'rb'))

def preprocess(q):
    q = str(q).lower().strip()
    q = q.replace('%',' percent').replace('$',' dollar ').replace('₹',' rupee ')
    q = q.replace('€',' euro ').replace('@',' at ').replace('[math]','')

    q = re.sub(r'([0-9]+)000000000', r'\1b', q)
    q = re.sub(r'([0-9]+)000000', r'\1m', q)
    q = re.sub(r'([0-9]+)000', r'\1k', q)

    contractions = {
        "can't": "can not","won't": "will not","n't": " not","'re": " are","'s": " is",
        "'d": " would","'ll": " will","'t": " not","'ve": " have","'m": " am"
    }

    q = ' '.join([contractions.get(word, word) for word in q.split()])
    q = BeautifulSoup(q,"html.parser").get_text()
    q = re.sub(r'\W+',' ',q).strip()
    return q

def get_features(q1, q2):
    SAFE_DIV = 0.0001

    q1_tokens = q1.split()
    q2_tokens = q2.split()

    if not q1_tokens or not q2_tokens:
        return [0]*22

    q1_len = len(q1)
    q2_len = len(q2)

    q1_num_words = len(q1_tokens)
    q2_num_words = len(q2_tokens)

    w1 = set(q1_tokens)
    w2 = set(q2_tokens)

    word_common = len(w1 & w2)
    word_total = len(w1) + len(w2)
    word_share = word_common / (word_total + 1e-6)

    # token features
    q1_words = set([w for w in q1_tokens if w not in STOP_WORDS])
    q2_words = set([w for w in q2_tokens if w not in STOP_WORDS])

    q1_stops = set(q1_tokens) - q1_words
    q2_stops = set(q2_tokens) - q2_words

    common_word = len(q1_words & q2_words)
    common_stop = len(q1_stops & q2_stops)
    common_token = len(set(q1_tokens) & set(q2_tokens))

    cwc_min = common_word / (min(len(q1_words), len(q2_words)) + SAFE_DIV)
    cwc_max = common_word / (max(len(q1_words), len(q2_words)) + SAFE_DIV)

    csc_min = common_stop / (min(len(q1_stops), len(q2_stops)) + SAFE_DIV)
    csc_max = common_stop / (max(len(q1_stops), len(q2_stops)) + SAFE_DIV)

    ctc_min = common_token / (min(len(q1_tokens), len(q2_tokens)) + SAFE_DIV)
    ctc_max = common_token / (max(len(q1_tokens), len(q2_tokens)) + SAFE_DIV)

    last_word_eq = int(q1_tokens[-1] == q2_tokens[-1])
    first_word_eq = int(q1_tokens[0] == q2_tokens[0])

    # length features
    abs_len_diff = abs(len(q1_tokens) - len(q2_tokens))
    mean_len = (len(q1_tokens) + len(q2_tokens)) / 2

    def lcs_length(s1, s2):
        m = [[0]*(len(s2)+1) for _ in range(len(s1)+1)]
        longest = 0
        for i in range(1,len(s1)+1):
            for j in range(1,len(s2)+1):
                if s1[i-1] == s2[j-1]:
                    m[i][j] = m[i-1][j-1] + 1
                    longest = max(longest, m[i][j])
        return longest

    lcs = lcs_length(q1, q2)
    longest_substr_ratio = lcs / (min(len(q1), len(q2)) + 1)

    # fuzzy
    fuzz_ratio = fuzz.QRatio(q1, q2)
    fuzz_partial = fuzz.partial_ratio(q1, q2)
    token_sort = fuzz.token_sort_ratio(q1, q2)
    token_set = fuzz.token_set_ratio(q1, q2)

    return [
        q1_len, q2_len,
        q1_num_words, q2_num_words,
        word_common, word_total, word_share,
        cwc_min, cwc_max,
        csc_min, csc_max,
        ctc_min, ctc_max,
        last_word_eq, first_word_eq,
        abs_len_diff, mean_len,
        longest_substr_ratio,
        fuzz_ratio, fuzz_partial, token_sort, token_set
    ]

st.set_page_config(page_title="Duplicate Detector", layout="centered")

st.title("🧠 Duplicate Question Detector")

q1 = st.text_input("Question 1")
q2 = st.text_input("Question 2")

if st.button("Check"):
    if q1 and q2:
        q1 = preprocess(q1)
        q2 = preprocess(q2)

        features = get_features(q1, q2)
        features = np.array(features).reshape(1,-1)

        result = model.predict(features)[0]
        prob = model.predict_proba(features)[0][1]

        if result == 1:
            st.success(f"✅ Duplicate ({round(prob*100,2)}%)")
        else:
            st.error(f"❌ Not Duplicate ({round((1-prob)*100,2)}%)")
    else:
        st.warning("Enter both questions")