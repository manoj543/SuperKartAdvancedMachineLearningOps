from huggingface_hub import HfApi
import os


def move_files_to_hf():

    api = HfApi()
    space_id = "manoj112025/superkart-sales-app"

    files = {
        "app.py": "app.py",
        "predict.py": "predict.py",
        "requirements.txt": "requirements.txt",
        "Dockerfile": "Dockerfile"
    }

    operations = []

    for src, dst in files.items():
        with open(src, "rb") as f:
            operations.append(("add_or_update", dst, f.read()))

    api.create_commit(
        repo_id=space_id,
        repo_type="space",
        commit_message="Update deployment files",
        operations=operations
    )

    print("Files uploaded to HF Space:", space_id)
