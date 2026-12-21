from __future__ import annotations

import argparse
from pathlib import Path

from sentence_transformers import SentenceTransformer


DEFAULT_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MODEL_DIR = Path("models/all-MiniLM-L6-v2")


def download_model(model_id: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading '{model_id}' ...")
    model = SentenceTransformer(model_id, local_files_only=False)
    model.save(str(output_dir))
    print(f"Model saved to: {output_dir.resolve()}")
    return output_dir


def load_model_offline(local_model_dir: Path) -> SentenceTransformer:
    print(f"Loading model offline from: {local_model_dir.resolve()}")
    model = SentenceTransformer(str(local_model_dir), local_files_only=True)
    print(f"Loaded. Embedding dimension: {model.get_embedding_dimension()}")
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a SentenceTransformer once and reuse it locally."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download_parser = subparsers.add_parser("download", help="Download and save model")
    download_parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help="Hugging Face model id",
    )
    download_parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_MODEL_DIR),
        help="Directory where model will be saved",
    )

    offline_parser = subparsers.add_parser("offline", help="Load model from local dir")
    offline_parser.add_argument(
        "--local-model-dir",
        default=str(DEFAULT_MODEL_DIR),
        help="Local directory containing the saved model",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.command == "download":
        download_model(args.model_id, Path(args.output_dir))
        return

    if args.command == "offline":
        load_model_offline(Path(args.local_model_dir))
        return

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
