from app.ai.sentiment.transformer import predict_sentiment


texts = [
    "I love this service!",
    "This is terrible, I have been waiting for days.",
    "I received my card today.",
]


for text in texts:
    print(text)
    print(predict_sentiment(text))
    print()