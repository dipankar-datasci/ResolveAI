"""Upload a model folder, a GGUF file or the dataset to the Hugging Face Hub.

    export HF_TOKEN=hf_xxx        # a token with write access
    python scripts/publish_to_hub.py --repo-id you/ResolveLM-adapter --folder outputs/resolvelm-qlora/adapter --card docs/model_card.md
    python scripts/publish_to_hub.py --repo-id you/ResolveLM-GGUF --file outputs/gguf/resolvelm-q4_k_m.gguf --card docs/model_card.md
    python scripts/publish_to_hub.py --repo-id you/ResolveAI-dataset --repo-type dataset --folder data/processed --card docs/dataset_card.md

Repos are created private. Pass --public once you have checked them.
"""
import argparse
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--repo-type", default="model", choices=["model", "dataset", "space"])
    ap.add_argument("--folder")
    ap.add_argument("--file")
    ap.add_argument("--card", help="markdown file to upload as README.md")
    ap.add_argument("--public", action="store_true")
    args = ap.parse_args()
    if not args.folder and not args.file:
        raise SystemExit("give --folder or --file")

    from huggingface_hub import HfApi

    api = HfApi(token=os.getenv("HF_TOKEN"))
    api.create_repo(args.repo_id, repo_type=args.repo_type, private=not args.public, exist_ok=True)

    if args.folder:
        api.upload_folder(folder_path=args.folder, repo_id=args.repo_id, repo_type=args.repo_type)
    if args.file:
        api.upload_file(path_or_fileobj=args.file, path_in_repo=Path(args.file).name,
                        repo_id=args.repo_id, repo_type=args.repo_type)
    if args.card:
        api.upload_file(path_or_fileobj=args.card, path_in_repo="README.md",
                        repo_id=args.repo_id, repo_type=args.repo_type)

    visibility = "public" if args.public else "private"
    print(f"uploaded to https://huggingface.co/{'datasets/' if args.repo_type == 'dataset' else ''}{args.repo_id} ({visibility})")


if __name__ == "__main__":
    main()
