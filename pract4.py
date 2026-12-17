# 1. Import required libraries
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Lambda, Dense, Input
from tensorflow.keras.preprocessing.text import Tokenizer

# 2. Prepare the sample text
text = [
    "I love machine learning and deep learning",
    "I enjoy learning new technologies",
    "Machine learning is very interesting"
]

# 3. Tokenize the text
tokenizer = Tokenizer()
tokenizer.fit_on_texts(text)

sequences = tokenizer.texts_to_sequences(text)
word_index = tokenizer.word_index

print("Word Index:", word_index)

# 4. Generate CBOW training data
window_size = 2
X, y = [], []

for sentence in sequences:
    for i in range(window_size, len(sentence) - window_size):

        context = (
            sentence[i-window_size:i] +
            sentence[i+1:i+window_size+1]
        )

        target = sentence[i]

        X.append(context)
        y.append(target)

X = np.array(X)
y = np.array(y)

print("Input Shape:", X.shape)
print("Target Shape:", y.shape)

# 5. Define the CBOW model
vocab_size = len(word_index) + 1

model = Sequential([
    Input(shape=(4,)),
    Embedding(vocab_size, 10),
    Lambda(lambda x: tf.reduce_mean(x, axis=1)),
    Dense(vocab_size, activation='softmax')
])

# 6. Compile the model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 7. Train the CBOW model
model.fit(X, y, epochs=100, verbose=0)

print("CBOW Model Trained Successfully!")

# 8. Predict a word using context
context = np.array([[ 
    word_index['i'],
    word_index['love'],
    word_index['deep'],
    word_index['learning']
]])

prediction = model.predict(context, verbose=0)

predicted_index = np.argmax(prediction)

predicted_word = next(
    (word for word, index in word_index.items()
     if index == predicted_index),
    "Unknown"
)

print("Predicted Word:", predicted_word)