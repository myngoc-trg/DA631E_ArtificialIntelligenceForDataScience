from html import escape
from pathlib import Path

# Exports NLTK output to HTML for teaching visualization.

# Colour scheme for POS categories
POS_COLORS = {
    # bg,fg

    "NN": ("#DCFCE7", "#166534"),  # Nouns
    "VB": ("#FCE7F3", "#9D174D"),  # Verbs
    "JJ": ("#FEF3C7", "#92400E"),  # Adjectives
    "RB": ("#EDE9FE", "#5B21B6"),  # Adverbs
    "DT": ("#DBEAFE", "#1E40AF"),  # Determiners
    "PR": ("#CFFAFE", "#155E75"),  # Pronouns
    "IN": ("#FFEDD5", "#9A3412"),  # Prepositions
    "CC": ("#F3E8FF", "#6B21A8"),  # Conjunctions

    # NER Types
    "ORGANIZATION": ("#DBEAFE", "#1E40AF"),
    "PERSON": ("#FEF3C7", "#92400E"),
    "LOCATION": ("#FFEDD5", "#9A3412"),
    "TIME": ("#CFFAFE", "#155E75"),
    "DATE": ("#F3E8FF", "#6B21A8"),
    "MONEY": ("#CFFAFE", "#155E75"),
    "PERCENT": ("#FFEDD5", "#9A3412"),
    "FACILITY": ("#F3E8FF", "#6B21A8"),
    "GPE": ("#F3E8FF", "#6B21A8"),
    "_": ("#FFFFFF", "#737373"), # 'Blank' span.

    "OTHER": ("#F3F4F6", "#000000")
}

def get_color(tag):
    """Return background and foreground colours."""

    if tag is None:
        return POS_COLORS["OTHER"]

    for prefix, colors in POS_COLORS.items():
        if prefix != "OTHER" and tag.startswith(prefix):
            return colors

    if tag in (".", ",", ":", "``", "''", "-LRB-", "-RRB-"):
        return POS_COLORS["OTHER"]

    return POS_COLORS["OTHER"]


def render_tagged(
        sentences, # List of sentences, each containing (word, POS) tuples.
        title="NLP Annotation", # HTML page title.
        output_file="annotation.html" # File to save. None means return HTML only.
):
    sentence_html = []

    for i, sentence in enumerate(sentences):

        token_html = []

        print(sentence)
        print(len(sentence))

        for word, tag in sentence:

            bg, fg = get_color(tag)

            word = escape(str(word))
            tag_label = escape(str(tag)) if tag else "TOKEN"

            token_html.append(f"""
                <span class="token"
                      style="background:{bg}; color:{fg};">
                    <span class="word">{word}</span>
                    <span class="tag">{tag_label}</span>
                </span>
            """)

        sentence_html.append(f"""
            <section class="sentence">
                <div class="sentence-label">
                    Sentence {i + 1}
                </div>
                <div class="tokens">
                    {''.join(token_html)}
                </div>
            </section>
        """)

    document = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport"
              content="width=device-width, initial-scale=1">

        <title>{escape(title)}</title>

        <style>
            body {{
                font-family: Arial, sans-serif;
                background: #F8FAFC;
                color: #1E293B;
                padding: 30px;
                line-height: 1.5;
            }}

            h1 {{
                margin-bottom: 25px;
            }}

            .sentence {{
                background: white;
                border: 1px solid #E2E8F0;
                border-radius: 12px;
                padding: 18px;
                margin-bottom: 20px;
            }}

            .sentence-label {{
                font-size: 13px;
                color: #64748B;
                margin-bottom: 14px;
                font-weight: bold;
            }}

            .tokens {{
                display: flex;
                flex-wrap: wrap;
                gap: 9px;
                align-items: center;
            }}

            .token {{
                display: inline-flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                padding: 8px 13px;
                border-radius: 9px;
                min-width: 48px;
                box-sizing: border-box;
                border: 1px solid rgba(0,0,0,0.06);
            }}

            .word {{
                font-size: 16px;
                font-weight: 600;
            }}

            .tag {{
                font-size: 11px;
                font-weight: bold;
                opacity: 0.8;
                margin-top: 3px;
            }}

            @media (max-width: 600px) {{
                body {{
                    padding: 12px;
                }}
            }}
        </style>
    </head>

    <body>
        <h1>{escape(title)}</h1>

        {''.join(sentence_html)}

    </body>
    </html>
    """

    if output_file:
        Path(output_file).write_text(
            document,
            encoding="utf-8"
        )

    return document
