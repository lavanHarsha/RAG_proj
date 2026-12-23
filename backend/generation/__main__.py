import argparse
import sys

from pydantic import ValidationError

from . import GenerationError, generate


def main() -> int:
    parser = argparse.ArgumentParser(description="Try the configured local Ollama model.")
    parser.add_argument("prompt", nargs="?", default="Explain retrieval-augmented generation in one sentence.")
    parser.add_argument("--system", default="Answer briefly and plainly.", help="System prompt for the model.")
    args = parser.parse_args()
    try:
        result = generate(args.system, args.prompt)
    except GenerationError as exc:
        print(exc, file=sys.stderr)
        return 1
    except ValidationError:
        print("Project settings are invalid. Check the generation settings in .env.", file=sys.stderr)
        return 1
    print(f"Model {result.model}")
    print(result.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
