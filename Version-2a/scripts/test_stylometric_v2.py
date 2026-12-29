
from protectors.research.text_anonymizer import (
    TextAnonymizerConfig,
    StylometricTextAnonymizer,
)

config = TextAnonymizerConfig(
    seed=42,
    rewrite_probability=1.0,
    endpoint="http://127.0.0.1:8080/v1/chat/completions",
    model="Qwen3-4B",
    temperature=0.2,
)

protector = StylometricTextAnonymizer(config)

samples = [
    "Software engineer, photographer, coffee enthusiast. Building things and exploring the world.",
    "Dad of 3, Vancouver real estate consultant. No pressure, help with real estate. DM me.",
    "Broadcasting sports updates. Follow @antvsports for the latest news.",
    "Software developer at ExampleCorp. Visit https://example.com for more information.",
    "I love photography and travelling around the world.",
    "",
    None,
]

for index, original in enumerate(samples):
    protected = protector.transform_one(original)

    print(f"\n--- Sample {index + 1} ---")
    print("BEFORE:", repr(original))
    print("AFTER: ", repr(protected))

print("\nSTATISTICS")
print(protector.get_statistics())

