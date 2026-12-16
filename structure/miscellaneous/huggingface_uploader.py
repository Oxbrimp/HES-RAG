## This code exists only to retrieve publish the datasets to Huggingface, available for download at your convenience 
import argparse
import os

from pathlib import Path

from huggingface_hub import (
    HfApi,
    snapshot_download
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Existing cache location used by RagPipeline.
DATA_DIR = PROJECT_ROOT / "structure" / "data"

# Required retrieval resources.
REQUIRED_FILES = [
    "documents.pkl",
    "embeddings.npy",
    "hotpot.index"
]

BM25_DIRECTORY = "bm25_index"


def verify_resources(data_dir=DATA_DIR):

    print("\nChecking cached retrieval resources...\n")

    missing = []

    for filename in REQUIRED_FILES:

        filepath = data_dir / filename

        if filepath.is_file() and filepath.stat().st_size > 0:

            size_mb = filepath.stat().st_size / (1024 ** 2)

            print(
                f"[OK] {filename} "
                f"({size_mb:.2f} MB)"
            )

        else:

            print(f"[MISSING] {filename}")

            missing.append(filename)

    bm25_path = data_dir / BM25_DIRECTORY

    if (
        bm25_path.is_dir()
        and any(bm25_path.rglob("*.*"))
    ):

        print("[OK] bm25_index/")

    else:

        print("[MISSING] bm25_index/")

        missing.append(BM25_DIRECTORY)

    if missing:

        print("\nMissing resources:")

        for filename in missing:
            print(f" - {filename}")

        return False

    print("\nAll required cached resources are present.")

    return True

def upload_resources(repo_id, private=False):
    if not verify_resources():
        raise RuntimeError(
            "Cannot upload: required resources are missing."
        )

    print("\nPreparing Hugging Face upload...")

    print(f"Repository: {repo_id}")
    print(f"Local directory: {DATA_DIR}")

    api = HfApi()

    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=private,
        exist_ok=True
    )

    print("\nUploading retrieval resources...")

    commit = api.upload_folder(
        folder_path=str(DATA_DIR),
        repo_id=repo_id,
        repo_type="dataset",

        allow_patterns=[
            "documents.pkl",
            "embeddings.npy",
            "hotpot.index",
            "bm25_index/**"
        ],

        commit_message=(
            "Upload precomputed HES-RAG retrieval resources"
        )
    )

    print("\nUpload completed successfully.")

    print(f"Repository: {repo_id}")
    print(f"Commit: {commit.oid}")

    print(
        "\nSave this commit hash in your README "
        "for reproducible downloads."
    )


def download_resources(
    repo_id,
    revision="main",
    force=False
):
    print("\nHugging Face Resource Download")

    print(f"Repository: {repo_id}")
    print(f"Revision: {revision}")
    if verify_resources():

        if not force:

            print(
                "\nResources already exist locally. "
                "Skipping download."
            )

            return

    elif DATA_DIR.exists() and any(DATA_DIR.iterdir()):

        if not force:

            raise RuntimeError(
                "A partial cache already exists. "
                "Use --force to allow downloading into "
                "the existing directory."
            )

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nDownloading resources...")

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,

        local_dir=str(DATA_DIR),

        allow_patterns=[
            "documents.pkl",
            "embeddings.npy",
            "hotpot.index",
            "bm25_index/**"
        ]
    )

    if not verify_resources():

        raise RuntimeError(
            "Download completed, but some resources "
            "are missing."
        )

    print("\nRetrieval cache is ready.")

    print(f"Resources saved to: {DATA_DIR}")


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Upload, download or verify precomputed "
            "HES-RAG retrieval resources."
        )
    )

    parser.add_argument(
        "action",
        choices=[
            "upload",
            "download",
            "verify"
        ],
        help="Operation to perform"
    )

    parser.add_argument(
        "--repo",
        default=os.getenv("HES_RAG_CACHE_REPO"),
        help=(
            "Hugging Face dataset repository ID. "
            "Can also be set using HES_RAG_CACHE_REPO."
        )
    )

    parser.add_argument(
        "--revision",
        default=os.getenv(
            "HES_RAG_CACHE_REVISION",
            "main"
        ),
        help="Repository branch, tag or commit hash"
    )

    parser.add_argument(
        "--private",
        action="store_true",
        help="Create a private repository when uploading"
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow download into an existing cache directory"
    )

    args = parser.parse_args()

    if args.action == "verify":

        if not verify_resources():
            raise SystemExit(1)

        return

    # Validate Repository
    if not args.repo:

        parser.error(
            "A Hugging Face repository is required. "
            "Use --repo USERNAME/REPOSITORY."
        )

    if args.action == "upload":

        upload_resources(
            repo_id=args.repo,
            private=args.private
        )


    elif args.action == "download":

        download_resources(
            repo_id=args.repo,
            revision=args.revision,
            force=args.force
        )

if __name__ == "__main__":
    main()