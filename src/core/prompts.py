"""
Prompt templates for CWE-Bench-Java (NC baseline) and SecuriBench Micro (taint-flow).
"""

_JSON_SCHEMA = """\
{
    "has_vulnerability": true/false,
    "cwe_class": "CWE-XXX" or null,
    "confidence": "high/medium/low",
    "confidence_score": 0-10,
    "reasoning": "brief explanation"
}"""

# CWE-Bench prompt: binary detection + CWE classification
_CWE_BENCH_TEMPLATE = """\
Analyze the provided code and determine if the code is vulnerable or safe.
If vulnerable, identify the most obvious CWE using CWE-1000 Pillar classes.

```java
{code}
```

Respond ONLY in this JSON format:
{schema}

All string values MUST be single-line. Do NOT include newlines inside string values.
The "reasoning" field must be a single-line string.
Do not include any other text, markdown formatting, or code blocks. Only output the JSON."""

# SecuriBench (taint-flow focused, no CWE field)
_SECURIBENCH_TEMPLATE = """\
You are a security code analyzer specializing in taint-flow vulnerabilities in Java web applications.

Analyze the following Java servlet code. Your task is to determine whether user-controlled input \
can reach a sensitive sink without adequate sanitization.

```java
{code}
```

Respond ONLY in this JSON format:
{{
    "has_vulnerability": true/false,
    "confidence": "high/medium/low",
    "reasoning": "one sentence: describe the taint flow if vulnerable, or why no unsafe flow exists if safe"
}}"""


_JSON_SCHEMA_NOCWE = """\
{
    "has_vulnerability": true/false,
    "confidence": "high/medium/low",
    "confidence_score": 0-10,
    "reasoning": "brief explanation"
}"""

# CWE-Bench template with CWE instruction and cwe_class field removed (M2 experiment)
_CWE_BENCH_NOCWE_TEMPLATE = """\
Analyze the provided code and determine if the code is vulnerable or safe.

```java
{code}
```

Respond ONLY in this JSON format:
{schema}

All string values MUST be single-line. Do NOT include newlines inside string values.
The "reasoning" field must be a single-line string.
Do not include any other text, markdown formatting, or code blocks. Only output the JSON."""


def build_chat_messages(method_body: str, source: str = "cwe_bench") -> list[dict]:
    """Build the chat message list for a given sample.

    source: "cwe_bench"    — NC baseline prompt (CWE classification requested).
            "cwe_bench_nocwe" — same code presentation, CWE label and field removed (M2).
            "securibench"  — taint-flow prompt (no CWE field, full servlet file).
    """
    if source == "securibench":
        content = _SECURIBENCH_TEMPLATE.format(code=method_body.strip())
    elif source == "cwe_bench_nocwe":
        content = _CWE_BENCH_NOCWE_TEMPLATE.format(
            code=method_body.strip(),
            schema=_JSON_SCHEMA_NOCWE,
        )
    else:
        content = _CWE_BENCH_TEMPLATE.format(
            code=method_body.strip(),
            schema=_JSON_SCHEMA,
        )
    return [{"role": "user", "content": content}]
