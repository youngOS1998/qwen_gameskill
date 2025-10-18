import re

# Define placeholders for dataset paths
CAMBRIAN_737K = {
    "annotation_path": "PATH_TO_CAMBRIAN_737K_ANNOTATION",
    "data_path": "",
}

CAMBRIAN_737K_PACK = {
    "annotation_path": f"PATH_TO_CAMBRIAN_737K_ANNOTATION_PACKED",
    "data_path": f"",
}

MP_DOC = {
    "annotation_path": "PATH_TO_MP_DOC_ANNOTATION",
    "data_path": "PATH_TO_MP_DOC_DATA",
}

CLEVR_MC = {
    "annotation_path": "PATH_TO_CLEVR_MC_ANNOTATION",
    "data_path": "PATH_TO_CLEVR_MC_DATA",
}

VIDEOCHATGPT = {
    "annotation_path": "PATH_TO_VIDEOCHATGPT_ANNOTATION",
    "data_path": "PATH_TO_VIDEOCHATGPT_DATA",
}

# Demo datasets for testing
DEMO_SINGLE_IMAGES = {
    "annotation_path": "demo/single_images.json",
    "data_path": "demo/images/",
}

DEMO_VIDEO = {
    "annotation_path": "demo/video.json",
    "data_path": "demo/videos/",
}

# Custom dataset
QWEN_MY_DATA = {
    "annotation_path": "dataset/Qwen_my_data.jsonl",
    "data_path": "dataset/",
}

# Custom dataset
QWEN_VAL_DATA = {
    "annotation_path": "dataset/annotations_converted_fixed.jsonl",
    "data_path": "dataset/",
}

# Custom dataset
QWEN_GAME_DATA = {
    "annotation_path": "dataset/game_commentary_dataset2.jsonl",
    "data_path": "dataset/",
}

data_dict = {
    "cambrian_737k": CAMBRIAN_737K,
    "cambrian_737k_pack": CAMBRIAN_737K_PACK,
    "mp_doc": MP_DOC,
    "clevr_mc": CLEVR_MC,
    "videochatgpt": VIDEOCHATGPT,
    "demo_single_images": DEMO_SINGLE_IMAGES,
    "demo_video": DEMO_VIDEO,
    "Qwen_my_data": QWEN_MY_DATA,
    "Qwen_val_data": QWEN_VAL_DATA,
    "Qwen_game_data": QWEN_GAME_DATA,
}


def parse_sampling_rate(dataset_name):
    match = re.search(r"%(\d+)$", dataset_name)
    if match:
        return int(match.group(1)) / 100.0
    return 1.0


def data_list(dataset_names):
    config_list = []
    for dataset_name in dataset_names:
        sampling_rate = parse_sampling_rate(dataset_name)
        dataset_name = re.sub(r"%(\d+)$", "", dataset_name)
        if dataset_name in data_dict.keys():
            config = data_dict[dataset_name].copy()
            config["sampling_rate"] = sampling_rate
            config_list.append(config)
        else:
            raise ValueError(f"do not find {dataset_name}")
    return config_list


if __name__ == "__main__":
    dataset_names = ["cambrian_737k"]
    configs = data_list(dataset_names)
    for config in configs:
        print(config)
