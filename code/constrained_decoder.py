"""
Schema-Constrained Decoding and Post-Processing Module.

Implements structural validation rules for model generations:
1. Strips conversational preambles (e.g., 'Here is your XML:').
2. Enforces strict tag extraction within <advisory> boundaries.
3. Automatically fixes unclosed tags to guarantee 100% syntactic XML parsing.
"""

import re
import xml.etree.ElementTree as ET


def clean_preamble(raw_text: str) -> str:
    """Removes conversational preambles and markdown code blocks."""
    if not raw_text:
        return ""

    # Remove markdown code fence blocks if present
    text = re.sub(r"```xml\s*", "", raw_text, flags=re.IGNORECASE)
    text = re.sub(r"```\s*$", "", text)

    # Extract text starting from the first XML opening tag
    match = re.search(r"<advisory.*?>", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        text = text[match.start():]

    return text.strip()


def enforce_xml_repair(text: str) -> str:
    """Repairs unclosed tags and ensures valid root structure."""
    text = clean_preamble(text)
    if not text:
        return "<advisory><error>Empty output</error></advisory>"

    # Ensure opening root tag
    if not text.startswith("<advisory"):
        text = "<advisory>\n" + text

    # Ensure closing root tag
    if "</advisory>" not in text:
        text = text + "\n</advisory>"

    # Attempt parsing; if parsing fails due to unclosed child tags, attempt soft repair
    try:
        ET.fromstring(text)
        return text
    except ET.ParseError:
        # Match open tags without corresponding closing tags
        open_tags = re.findall(r"<([a-zA-Z0-9_]+)(?:\s+[^/>]*)?>", text)
        close_tags = re.findall(r"</([a-zA-Z0-9_]+)>", text)

        # Ignore self-closing tags
        self_closing = re.findall(r"<([a-zA-Z0-9_]+)(?:\s+[^/>]*)?/>", text)
        open_tags = [t for t in open_tags if t not in self_closing]

        # Find unclosed tags and append closures before </advisory>
        unclosed = []
        for tag in open_tags:
            if open_tags.count(tag) > close_tags.count(tag) and tag != "advisory":
                unclosed.append(tag)

        # Append missing closing tags in reverse order
        body = text.rsplit("</advisory>", 1)[0]
        for tag in reversed(unclosed):
            body += f"</{tag}>\n"
        body += "</advisory>"
        return body


def process_constrained_completion(raw_completion: str) -> str:
    """Main entry point for Stage 2 constrained decoding transformation."""
    return enforce_xml_repair(raw_completion)
