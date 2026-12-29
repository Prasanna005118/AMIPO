
from protectors.v1.text import TranslationPbTProtector

EN_DE = "Helsinki-NLP/opus-mt-en-de"
DE_EN = "Helsinki-NLP/opus-mt-de-en"

samples = [
    "Software developer interested in embedded systems and Linux.",
    "Photographer, traveler and coffee enthusiast.",
    "I love working with technology and building software.",
    "Currently studying computer science at university.",
    "Founder and entrepreneur passionate about digital marketing.",
]

print("Loading translation models...")

protector = TranslationPbTProtector(
    source_to_pivot=EN_DE,
    pivot_to_source=DE_EN,
    max_length=256,
    device=-1,
)

print("\nTranslation results:\n")

for original in samples:
    protected = protector.transform(original)

    print("ORIGINAL :", original)
    print("PROTECTED:", protected)
    print("-" * 80)

