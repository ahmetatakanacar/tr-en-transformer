import os
import fasttext

class LangChecker:
    def __init__(self, model_path="data/raw/lid.176.ftz", min_chars=40, min_prob=0.9):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"{model_path} not found, download lid.176.ftz first")
        self.model = fasttext.load_model(model_path)
        self.min_chars = min_chars
        self.min_prob = min_prob

    def detect(self, text):
        labels, probs = self.model.predict(text, k=1)
        return labels[0].removeprefix("__label__"), float(probs[0])

    def ok(self, tr, en):
        """False only if a long enough side is confidently in the wrong language."""
        for text, expected in ((tr, "tr"), (en, "en")):
            if len(text) >= self.min_chars:
                lang, prob = self.detect(text)
                if lang != expected and prob >= self.min_prob:
                    return False
        return True