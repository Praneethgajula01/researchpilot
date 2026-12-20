import re

def clean_text(text):

    # Replace multiple spaces with one space
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing spaces
    text = text.strip()

    return text