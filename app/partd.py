"""Shared settings for the Part D report, which several scripts build section by section."""
REPORT = "reports/partD_support_assistant.md"
TITLE = "Part D - Support assistant: triage, retrieval-augmented answers, guardrails and evaluation"
ORDER = ["setup", "triage", "index", "retrieval", "answers", "guards", "evaluation"]
REFUSAL = "I don't have information about that. Please contact support."