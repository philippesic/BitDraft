from pathlib import Path

from bitdraft.data import Artifact

TRAINING_FILES = {
    "aya": {
        "51baa85043b569ba117f41516b32d1b0e4e2647fb203a08933f98a556fb1fb06": "data/train-00000-of-00001.parquet"
    },
    "commitpack": {
        "d167da37e1058371c48e057cd8815d03700c867dd8bcf58e61420d4dcd288d73": "data/python/data.jsonl"
    },
    "glaive": {
        "e9b5d671812b5ca2fbd7b625a37d5c99a19576c37252cdc806defe256aea6dad": "glaive-function-calling-v2.json"
    },
    "govreport": {
        "ce7786d8626c94c58163b195b6d4c6ddaa01ff0a9c3574ac21399ae56c3dd3a3": "document/train-00001-of-00002.parquet"
    },
    "gsm8k": {
        "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d": "main/train-00000-of-00001.parquet"
    },
    "hermes": {
        "fb2df9fe3f295dfd65b223c2dbf04d6b90006357d737f8f8927749f0bea09527": "func-calling-singleturn.json"
    },
    "nemotron": {
        "04a8f69fec8989ebf95a598902b242412f43acc140b2333e8b570e4c0605a959": "data/stem-00001-of-00002.parquet",
        "07ea5d70a45c298c38fd518ecb8f4d8834b83ca58cff93f0f10a91874302b6f4": "data/chat-00009-of-00012.parquet",
        "13f27d0c2e84e60c22641ad7ffbeb6117ea1e7be24de12546e768db9e82fae3f": "data/code-00001-of-00002.parquet",
    },
    "oasst2-trees": {
        "7a886a16ccfc1173c4f00a6897523e3c95b2785a86ee44a18a98f4f2807ee29b": "2023-11-05_oasst2_ready.trees.jsonl.gz"
    },
    "orca-math": {
        "38513af71b04e2f710c6cd98f750bf72a87b7a4da1804caaa76f898585c1cfaf": "data/train-00000-of-00001.parquet"
    },
    "oss-instruct": {
        "7bd6092e9940aedebe31f7049c460ba1549a920de5cb4b9bb36b0093cd51fc93": "data/train-00000-of-00001.parquet"
    },
    "pg19": {
        "646d8e8dbe535cbdbab611463a446c32852ee570731635a7109232d34c702bcf": "data/train-00012-of-00023-78d820574bddc6bb.parquet"
    },
    "qasper": {
        "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a": "qasper-train-dev-v0.3.tgz"
    },
    "swe-rebench": {
        "14048dd1fcd22ce094b6e85f8a38f223a9ef1327031aaaad052804870212efa1": "trajectories.parquet"
    },
    "toolace": {"ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e": "data.json"},
    "wildchat": {
        "8cafa7a6d3387f8f15edc77b98108cbd8dedca5a927dbdb626ec720a718bfb2b": "data/train-00002-of-00086.parquet",
        "b09ef3afceb329a0ff6696cda9312ed9b2a4cf5c7d2e0cb72829a3a2c14f101a": "data/train-00011-of-00086.parquet",
    },
}

COMPANIONS = {
    "swe-rebench": (
        "tools.json",
        "d13c473da05d5cd18f6d2fb23146015585f4159fb64cb819fdc9dd8948caae9d",
    ),
    "oasst2-trees": (
        "train.parquet",
        "9638227b41b0a4fb69afa5d5c4b52e3fb6abfd56c9870d81bae32c9981e769b1",
    ),
}


def approved_file(kind: str, digest: str) -> str:
    name = TRAINING_FILES.get(kind, {}).get(digest)
    if name is None:
        raise ValueError("unapproved training file or split for " + kind)
    return name


def verify_companion(kind: str, folder: Path) -> None:
    if kind in COMPANIONS:
        name, digest = COMPANIONS[kind]
        if Artifact.capture(folder / name).sha256 != digest:
            raise ValueError("unapproved training companion for " + kind)
