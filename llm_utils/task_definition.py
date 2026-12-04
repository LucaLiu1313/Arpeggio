import torch
import logging
import json
import random
from pathlib import Path

# For some data types that are large and can hardly be fully stored in memory,
# We do offline tokenization and save them as codec sequences. e.g., audio
def load_pt_data(f):
    print(f"[DEBUG] loading pt file: {f}")
    data = torch.load(f, map_location='cpu')
    print(f"[DEBUG] finished loading: {f}, keys = {len(data)}")
    return data

def load_text_data(f):
    lines = open(f, encoding='utf-8').readlines()
    lines = [line.strip().split() for line in lines]
    ret = {}
    for line in lines:
        if len(line) < 2:
            logging.warning(f"find an empty entry: {line}")
            continue
        example_id, ctx = line[0], " ".join(line[1:])
        ret[example_id] = ctx
    return ret

def unified_loading(f):
    """ allow both format """
    if f.endswith('.pt'):
        return load_pt_data(f)
    else:
        return load_text_data(f)

loading_methods = {
    'audio': load_pt_data,
    "muq": load_pt_data,
    'tag': load_pt_data,
    'audio_prompt': unified_loading,
    'text': unified_loading,
    'hybrid': unified_loading,
}
        
# 2. This part defines all valid task format.
# The data format of each task is defined as below:
# (1)   keys: data keys in order. This determines the order of the components in the sequences
# (2)   type: type of each data key. It determines the tokenizer for each data key
# (3)   features: some features belong to the examples but are not in the training sequence. e.g., speaker-id
# (4)   loss_key: key to predict. it determines which data key the loss should be computed on.
# (5)   encoder_keys: keys that are placed in encoder input when using the encoder-decoder format. 
#         Should always be the first several entry in "keys"
#         If this is set to None or [], it means encoder-decoder format is not supported, e.g., LM
# Note: you may need to add more type beside the current ones. However, to support a new type, you should
# provide a new tokenizer inherited from the AbsTokenizer
# Maybe some TODO: (1) features are text-only -> maybe more types
#                  (2) only one loss_key -> maybe support more than one




''' for the text-audio interleaved format. We add zero_text PAD and zero_semantic, zero_acoustic to non-part
    And we donot calculate loss for the text streaming.
'''
speechllm_v1_format = {
    'keys': ["text_seq", "audio_seq"],
    'type': ["text", "audio"],
    'sp_token': ['zero_text', 'zero_audio'],
    'features': [],
    'loss_key': ['text_seq', 'audio_seq']
}
musicllm_v1_format = {
    'keys': ["text_seq", "audio_seq"],
    'type': ["text", "audio"],
    'features': [],
    'loss_key': ['audio_seq']
}
musicllm_v2_format = {
    'keys': ["muq_seq", "tag_seq", "text_seq",  "audio_seq"],
    'type': ["muq", "text", "text", "audio"],
    'features': [],
    'loss_key': ['audio'],
}
musicllm_v2_0_format = {
    'keys': ["muq_seq", "text_seq",  "audio_seq"],
    'type': ["muq", "text", "audio"],
    'features': [],
    'loss_key': ['audio'],
}
dpo = {
    'keys': ["muq_seq", "tag_seq", "text_seq", "winner_audio_seq", "loser_audio_seq"],
    'type': ["muq", "text", "text", "audio", "audio"],
    'features': [],
    'loss_key': ['winner_audio_seq', 'loser_audio_seq'],
}
moshi_format = {
    'keys': ["hybrid_seq"],    # Stacked sequence of text, moshi_semantic, moshi_acoustic, user_semantic, user_acoustic
    'type': ["hybrid"],
    'features': [],
    'loss_key': ['hybrid_seq']
}
task_formats = {
    'speechllm_v1': speechllm_v1_format,
    "musicllm_v2": musicllm_v2_format,
    'musicllm_v1': musicllm_v1_format,
    'musicllm_v2_0': musicllm_v2_0_format,
    'moshi': moshi_format,
    "dpo": dpo,
}

# 3. This part defins how data is loaded in the data_dict at the loading stage
# It load all data into the memory according to the task format definition.
# It roughly compute the length of each data key, along with the length of the
# whole sequence that can be used for batchfy.
# However, it doesn't do any tokenization and data combination: they are done
# in the collate_fn
# Note, since all data is fully stored in the memory during training, the data
# should only be in light format: e.g., Text / Codec.
# Other raw data are not supported since volume is large: e.g., raw audio
def load_data_for_all_tasks(json_files):
    """ accept and parse multiple json_files, each of which represents a task dataset"""
    data_dict = {}
    text_dict = {}
    for json_file in json_files:
        dataset_json = json.load(open(json_file)) 
        logging.info(f"loading dataset file: {json_file} for {dataset_json['task']} task") 
        print(f"loading dataset file: {json_file} for {dataset_json['task']} task") 
        task_data = load_data_for_one_task(dataset_json)     
        if dataset_json['task'] == 'text_only':
            text_dict.update(task_data)
        else:
            data_dict.update(task_data)
    logging.info(f"from all json files, we have {len(data_dict)} examples and {len(text_dict)} text only examples")
    return data_dict, text_dict

def load_data_for_one_task(dataset_json):
    task_type = dataset_json['task']
    task_format = task_formats[task_type]
    data_dict = {}
    if task_type == 'dpo':
        logging.info(f"Using DPO data loading logic for task: {task_type}")
        print(f"Using DPO data loading logic for task: {task_type}")
        
        loaded_chunks = {}
        for key, data_type in zip(task_format['keys'], task_format['type']):
            file_path = dataset_json['keys'][key]
            logging.info(f"Loading data chunk for key '{key}' from file: {file_path}.")
            loaded_chunks[key] = loading_methods[data_type](file_path)
            logging.info(f"Finished loading {file_path}, got {len(loaded_chunks[key])} examples.")
        
        sample_ids = list(loaded_chunks['muq_seq'].keys())
        logging.info(f"Found {len(sample_ids)} sample IDs. Assembling final data dict.")

        for example_id in sample_ids:
            data_dict[example_id]={}
            is_complete=True
            for key in task_format['keys']:
                if example_id in loaded_chunks[key]:
                    data_dict[example_id][key] = loaded_chunks[key][example_id]
                else:
                    logging.warning(f"For DPO task {task_type}, example_id '{example_id}' not found in pre-loaded chunk for key '{key}'. Skipping this example.")
                    is_complete = False
                    break
            
            if not is_complete:
                del data_dict[example_id]
                continue
    else:
        logging.info(f"Using standard data loading logic for task: {task_type}")
        print(f"Using standard data loading logic for task: {task_type}")
        for key, data_type in zip(task_format['keys'], task_format['type']):
            if key not in dataset_json['keys']:
                raise ValueError(f"For task {task_type}, data key {key} is needed but missing.")
            logging.info(f"loading file: {dataset_json['keys'][key]} as key: {key}")
            print(f"loading file: {dataset_json['keys'][key]} as key: {key}")
            this_data_dict = loading_methods[data_type](dataset_json['keys'][key])
            
            this_data_dict_prefixed = {f"{dataset_json['task']}_{k}": v for k, v in this_data_dict.items()}
            
            for example_id, data in this_data_dict_prefixed.items():
                if example_id not in data_dict:
                    data_dict[example_id] = {}
                data_dict[example_id][key] = data
    
    example_ids = list(data_dict.keys())
    for example_id in example_ids:
        final_example_id = example_id

        is_complete = True
        for key in task_format['keys']:
            if key not in data_dict[example_id]:
                is_complete = False
                break
        
        if not is_complete:
            del data_dict[example_id]
            logging.warning(f"{task_type} example {example_id} is removed since some keys are missing")
            continue

        data_dict[example_id]['task'] = task_type
        data_dict[example_id]['loss_key'] = task_format['loss_key']

    logging.info(f"done loading this raw data dict: {len(data_dict)} valid examples")
    print(f"done loading this raw data dict: {len(data_dict)} valid examples")
    return data_dict

if __name__ == "__main__":
    pass

