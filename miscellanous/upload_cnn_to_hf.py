# Upload the original ten CNN .h5 weight files to the Hugging Face model repo.
# Run after authenticating: hf auth login  (or export HF_TOKEN=...)

from pathlib import Path
from huggingface_hub import HfApi


HF_REPO_ID = "Aurumz/RCT-Reviewer"
LOCAL_RCT_DIR = Path(__file__).resolve().parent.parent / "data" / "rct"


def upload_cnn_weights():
    missing = [f"cnn{i}.h5" for i in range(10) if not (LOCAL_RCT_DIR / f"cnn{i}.h5").exists()]
    if missing:
        raise SystemExit(f"Missing CNN weight files in {LOCAL_RCT_DIR}: {missing}")
    api = HfApi()
    api.upload_folder(
        folder_path=str(LOCAL_RCT_DIR),
        repo_id=HF_REPO_ID,
        repo_type="model",
        path_in_repo="rct",
        allow_patterns=["cnn*.h5", "cnn_vocab_map.joblib"],
        commit_message="Add original CNN weights for the restored SVM+CNN ensemble",
    )
    print(f"Uploaded CNN weights to https://huggingface.co/{HF_REPO_ID}/tree/main/rct")


if __name__ == "__main__":
    upload_cnn_weights()
