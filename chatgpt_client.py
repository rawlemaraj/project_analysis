#!/usr/bin/env python3
"""Thin CLI wrapper that delegates LLM and CSV analysis to modules.

This file keeps the previous CLI surface but imports the implementation from
`ai_client.py` and `csv_analysis.py` so functionality is split across files.
"""
from __future__ import annotations

import argparse
import os
import sys

try:
    # local imports (module lives in same folder)
    import utils
    import ai_client
    import csv_analysis
except Exception:
    # fallback to package-style imports when running in other contexts
    from . import utils, ai_client, csv_analysis  # type: ignore


# Load .env early
utils.load_env_file()


def main() -> None:
    parser = argparse.ArgumentParser(description="Call a generative model and print the assistant reply.")
    parser.add_argument("--prompt", "-p", required=False, help="Prompt to send to the model")
    parser.add_argument("--provider", "-P", choices=("google", "openai"), default="google", help="Provider to use (default: google)")
    parser.add_argument("--api-key", "-k", help="API key (for OpenAI). If not provided, reads OPENAI_API_KEY or GOOGLE_API_KEY depending on provider")
    parser.add_argument("--google-api-key", help="Google API key (alternative to GOOGLE_API_KEY env var)")
    parser.add_argument("--model", "-m", default="text-bison-001", help="Model to use. For Google, pass model id like 'text-bison-001' or a Gemini model name; for OpenAI, pass 'gpt-3.5-turbo' etc.")
    parser.add_argument("--temperature", "-t", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--max-tokens", "-M", type=int, default=512, help="Maximum tokens for reply")
    parser.add_argument("--csv-analyze", nargs="+", help="One or more CSV file paths to analyze and send summary to the LLM")
    args = parser.parse_args()

    # CSV analyze mode: local analysis then LLM prompt
    if args.csv_analyze:
        try:
            results_csv, prompt_text, llm_response = csv_analysis.csv_analyze_and_insight(
                args.csv_analyze,
                api_key=args.google_api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
                model=args.model,
                provider=args.provider,
            )
        except Exception as e:
            print(f"CSV analysis failed: {e}")
            sys.exit(1)
        print(f"Wrote summary CSV: {results_csv}")
        print(f"Wrote prompt text: {prompt_text}")
        print(f"LLM response saved to: {llm_response}")
        sys.exit(0)

    # Single prompt mode
    if args.provider == "google":
        api_key = args.google_api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            print("ERROR: No Google/Gemini API key provided. Set GEMINI_API_KEY/GOOGLE_API_KEY or pass --google-api-key.")
            sys.exit(2)
    else:
        api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("ERROR: No OpenAI API key provided. Set OPENAI_API_KEY or pass --api-key.")
            sys.exit(2)

    try:
        reply = ai_client.call_llm(provider=args.provider, api_key=api_key, prompt=args.prompt or "", model=args.model, temperature=args.temperature, max_tokens=args.max_tokens)
    except Exception as e:
        print(f"LLM call failed: {e}")
        sys.exit(1)

    print(reply)


if __name__ == "__main__":
    main()
