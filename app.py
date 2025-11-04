from flask import Flask, render_template, request
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import sent_tokenize, word_tokenize
import random
import re

app = Flask(__name__)

# Download NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/summarize', methods=['POST'])
def summarize():
    text_to_summarize = request.form['text_to_summarize']

    if len(text_to_summarize.split()) < 50:
        return render_template('result.html', summary=["Please provide a longer text for better summarization."], quiz=[])

    # Summarization
    parser = PlaintextParser.from_string(text_to_summarize, Tokenizer("english"))
    summarizer = LsaSummarizer()
    summary_sentences = summarizer(parser.document, sentences_count=5)
    summary = [str(sentence) for sentence in summary_sentences]

    # Quiz Generation
    quiz_questions = generate_mcq_quiz(text_to_summarize)

    return render_template('result.html', summary=summary, quiz=quiz_questions)

def get_distractors_wordnet(syn, word):
    distractors = []
    word = word.lower()
    orig_syn = syn
    
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            if lemma.name() != word and lemma.name() not in distractors:
                distractors.append(lemma.name())
        if len(distractors) >= 3:
            break

    # If not enough distractors, get from hypernyms
    if len(distractors) < 3:
        if orig_syn.hypernyms():
            for hypernym in orig_syn.hypernyms():
                for lemma in hypernym.lemmas():
                    if lemma.name() != word and lemma.name() not in distractors:
                        distractors.append(lemma.name())
                    if len(distractors) >= 3:
                        break
            if len(distractors) >= 3:
                return distractors
    
    return distractors

def generate_mcq_quiz(text, num_questions=3):
    sentences = sent_tokenize(text)
    quiz = []
    stop_words = set(stopwords.words('english'))

    for _ in range(num_questions):
        if not sentences:
            break
        
        sentence = random.choice(sentences)
        sentences.remove(sentence)

        words = word_tokenize(sentence)
        
        candidate_blanks = [word for word in words if word.isalnum() and word.lower() not in stop_words]
        
        if not candidate_blanks:
            continue

        blank_word = random.choice(candidate_blanks)
        synsets = wordnet.synsets(blank_word)

        if not synsets:
            continue

        syn = synsets[0]
        distractors = get_distractors_wordnet(syn, blank_word)

        if len(distractors) < 3:
            continue

        distractors = random.sample(distractors, 3)
        options = distractors + [blank_word]
        random.shuffle(options)

        question_text = sentence.replace(blank_word, "_______", 1)
        
        quiz.append({"question": question_text, "options": options, "answer": blank_word})
    
    return quiz

if __name__ == '__main__':
    app.run(debug=True)