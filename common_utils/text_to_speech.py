#!/bin/python3
"""
Convert text in pdf to audio using gemini text-to-speech engine.

Usage:
    python pdf_to_audio.py "$HOME/Downloads/document.pdf" \
        --pages "5-20" \
        --voice en-US-GuyNeural \
        --rate="+20%" \
        --output "$HOME/Downloads/document_5-20.mp3"
"""
import argparse
from pathlib import Path

import pymupdf
import asyncio
import edge_tts

def select_pages(selection, total_pages):
    if selection.lower() == "all":
        return list(range(total_pages))

    pages = []
    for part in selection.split(","):
        part = part.strip()

        if "-" in part:
            start, end = map(int, part.split("-"))
        else:
            start = end = int(part)

        if not 1 <= start <= end <= total_pages:
            raise ValueError(
                f"Invalid page selection: {part}. "
                f"Choose pages between 1 and {total_pages}."
            )

        pages.extend(range(start - 1, end))

    # Remove duplicates while keeping the requested order.
    return list(dict.fromkeys(pages))


def main():
    parser = argparse.ArgumentParser(
        description="Convert selected PDF pages to English MP3 audio."
    )
    parser.add_argument("pdf", type=Path, help="Path to the PDF")
    parser.add_argument(
        "--pages", default="all",
        help='Pages to read, e.g. "1-5,8,12-15" (default: all)'
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output MP3 filename"
    )

    parser.add_argument(
        "--voice",
        default="en-GB-SoniaNeural",
        help="Voice name, e.g. en-GB-LibbyNeural or en-GB-MaisieNeural",
    )
    parser.add_argument(
        "--rate",
        default="+0%",
        help="Speaking rate, e.g. +0%%, +20%%, or -10%%",
    )

    args = parser.parse_args()
    args.pdf = args.pdf.expanduser()

    with pymupdf.open(args.pdf) as document:
        try:
            pages = select_pages(args.pages, len(document))
        except ValueError as error:
            parser.error(str(error))

        text = "\n\n".join(
            document[page].get_text() for page in pages
        )

    if not text.strip():
        parser.error("No readable text found. These pages may require OCR.")

    output = args.output or args.pdf.with_name(
        f"{args.pdf.stem}_audio.mp3"
    )

    print(f"Converting {len(pages)} selected pages...")
    async def generate_audio():
        speech = edge_tts.Communicate(
            text=text,
            voice=args.voice,
            rate=args.rate,
        )
        await speech.save(str(output))

    asyncio.run(generate_audio())

    print(f"Audio saved to: {output}")


if __name__ == "__main__":
    main()
