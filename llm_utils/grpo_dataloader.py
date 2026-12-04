import json
import os
import sys
import torch
import copy
import random
import logging
import torch.distributed as dist
from tokenizer.Text2ID.text_tokenizer import TextTokenizer
from llm_utils.task_definition import (
    load_data_for_all_tasks,
    task_formats
)

# MOD: HeartCodec codebook is 0..8191; PAD=8192, EOS=8193 (outside codebook range).
AUDIO_CODEBOOK_SIZE = 8192
AUDIO_CODEBOOK_MAX = AUDIO_CODEBOOK_SIZE - 1
DEFAULT_SEMANTIC_PAD = AUDIO_CODEBOOK_SIZE
DEFAULT_SEMANTIC_EOS = AUDIO_CODEBOOK_SIZE + 1

def print_log(content: str):
    logging.info(content)
    print(content)

def build_data_iterator(
        data_dict,
        tokenizers,
        delay_step=1,
        max_length=-1,
        min_length=-1,
        batch_scale=1000,
        is_train=True,
        n_worker=1,
        seed=999,
        minibatch_debug=-1,
        parallel_number=5,
        text_empty_token=0,
        semantic_empty_token=0,
        semantic_pad_token=DEFAULT_SEMANTIC_PAD,
        semantic_eos=DEFAULT_SEMANTIC_EOS,  # MOD
        text_pad_token=128003,
        gt_token_path=None,   # <<< NEW
    ):
    find_all_length(data_dict, tokenizers) # get the length
    valid_utts = filter_data(data_dict, max_length, min_length)
    batches = batchfy(data_dict, valid_utts, batch_scale) # prepare batch
    logging.info(f"Finish pre-process all data. {len(valid_utts)} examples and {len(batches)} batches")
    all_data_dict = {}
    all_data_dict.update(data_dict)
    if minibatch_debug > 0:
        batches = batches[:min(minibatch_debug, len(batches))]
        logging.info(f"only use {len(batches)} as this is a debug mode")
    dataset = Dataset(batches, all_data_dict)
    sampler = DDPSyncSampler(size=len(batches), seed=seed, is_train=is_train)

    collate_fn = Collate_Fn_Factory(
        tokenizers=tokenizers,
        max_length=max_length if max_length > 0 else 15000,
        delay_step=delay_step,
        parallel_number=parallel_number,
        text_empty_token=text_empty_token,
        semantic_empty_token=semantic_empty_token,
        semantic_pad_token=semantic_pad_token,
        semantic_eos=semantic_eos,
        text_pad_token=text_pad_token,
        is_train=is_train,
        gt_token_path=gt_token_path,   # <<< NEW
    )

    print(
        f"[DEBUG] About to create DataLoader. "
        f"The collate_fn object being used has parallel_number = {collate_fn.parallel_number}"
    )

    if minibatch_debug != -1:
        iterator = torch.utils.data.DataLoader(
            dataset=dataset,
            batch_size=1,
            sampler=sampler,
            num_workers=1,
            collate_fn=collate_fn,
        )
        logging.info("disable multi-processing data loading: debug mode")
    else:
        iterator = torch.utils.data.DataLoader(
            dataset=dataset,
            batch_size=1,
            sampler=sampler,
            num_workers=n_worker,
            collate_fn=collate_fn,
        )
    return iterator


def filter_data(data_dict, max_length, min_length):
    keys = list(data_dict.keys())
    if max_length <= 0 and min_length <= 0:
        return keys

    valid_keys = []
    if max_length > 0:
        for k in keys:
            if (data_dict[k]['length'] <= max_length or max_length <= 0) \
               and (data_dict[k]['length'] >= min_length or min_length <= 0):
                valid_keys.append(k)
    logging.info(f"you requires length between [{min_length}, {max_length}] so only {len(valid_keys)} examples are reserved.")
    return valid_keys


def find_all_length(data_dict, tokenizers):
    """ length found here is only for batchfy. it is not the real length as there may be more special tokens """
    for example_id, d in data_dict.items():
        _ = task_formats[d['task']]
        length = 0
        keys = ['text_seq', 'winner_audio_seq', 'loser_audio_seq', 'tag_seq', 'muq_seq']
        types = ['text', 'audio', 'audio', 'text', 'muq']
        max_length_of_audio = 0
        for key, key_type in zip(keys, types):
            if key_type == 'muq':
                continue
            if key_type == 'audio' and key_type not in tokenizers:
                # The dataset already stores codec IDs as [codebooks, frames].
                this_length = d[key].shape[-1]
            else:
                this_length = tokenizers[key_type].find_length(d[key])
            if key_type == 'audio':
                if this_length > max_length_of_audio:
                    max_length_of_audio = this_length
            length += this_length
        d['length'] = length + 1


def batchfy(data_dict, batch_utts, batch_scale):
    batch_utts.sort(key=lambda x: data_dict[x]['length'])
    batch_lengths = [data_dict[k]['length'] for k in batch_utts]

    if batch_lengths:
        max_len = max(batch_lengths)
        logging.info(f"Max sample length in this chunk is: {max_len}. batch_scale is: {batch_scale}")
        if max_len > batch_scale:
            logging.warning(f"Found a sample with length {max_len} which is larger than batch_scale {batch_scale}!")

    batches, batch, summed_tokens = [], [], 0
    for utt, l in zip(batch_utts, batch_lengths):
        if l + summed_tokens > batch_scale:
            assert len(batch) > 0, f"batch_tokens should be larger: {batch_scale}"
            batches.append(copy.deepcopy(batch))
            batch, summed_tokens = [], 0
        summed_tokens += l
        batch.append(utt)

    if len(batch) > 0:
        batches.append(copy.deepcopy(batch))

    logging.info(f'After batchfy, there are {len(batches)} batches')
    return batches


class Dataset(torch.utils.data.Dataset):
    """ Dataset. Each example is exactly a batch """
    def __init__(self, data_split, data_dict):
        self.data_split = data_split
        self.data_dict = data_dict

    def __getitem__(self, index):
        uttids = self.data_split[index]
        return [(uttid, self.data_dict[uttid]) for uttid in uttids]

    def __len__(self):
        return len(self.data_split)


class SequentialSampler(object):
    def __init__(self, sequence):
        self.seq = sequence

    def __iter__(self):
        return iter(self.seq)

    def __len__(self):
        return len(self.seq)

    def refresh(self):
        pass


class DDPSyncSampler(object):
    def __init__(self, size, seed, is_train=True):
        self.size = size
        self.seed = seed
        self.epoch = 0
        self.is_train = is_train

        if dist.is_initialized() and torch.cuda.is_available():
            local_rank = int(os.environ["LOCAL_RANK"])
            device = torch.device(f"cuda:{local_rank}")
            size_t = torch.Tensor([size]).to(device).int()
            dist.all_reduce(size_t, dist.ReduceOp.MAX)

            self.pad_number = size_t.item() - self.size
            self.rank = dist.get_rank()
        else:
            logging.warning("torch.distributed is not available!")
            self.pad_number = 0
            self.rank = 0

        self.refresh()

    def refresh(self):
        seq = list(range(self.size))

        if self.is_train:
            seed = self.seed + self.epoch
            chunk_size, start = 10, 0
            rng_chunk = random.Random(seed)
            while start < self.size:
                seg = seq[start: min(self.size, start + chunk_size)]
                local_random_order = rng_chunk.sample(list(range(len(seg))), len(seg))
                seg = [seg[i] for i in local_random_order]
                seq[start: min(self.size, start + chunk_size)] = seg
                start += len(seg)

            rng_shuffle = random.Random(seed)
            rng_shuffle.shuffle(seq)

        if self.pad_number > 0:
            seq = list(range(self.pad_number)) + seq

        self.seq = seq
        self.epoch += 1

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        return iter(self.seq)

    def __len__(self):
        return len(self.seq)

    def get_state_dict(self):
        return {'epoch': self.epoch, 'seed': self.seed}

    def load_state_dict(self, d):
        for k, v in d.items():
            setattr(self, k, v)


class Collate_Fn_Factory(object):
    '''
    Shape: (B, T, L) where the last col is text streaming, first (L-1) cols are semantic/audio.
    '''
    def __init__(
        self,
        tokenizers=None,
        max_length=15000,
        delay_step=1,
        parallel_number=5,
        text_empty_token=128002,
        text_pad_token=0,
        semantic_empty_token=0,
        semantic_pad_token=DEFAULT_SEMANTIC_PAD,
        semantic_eos=DEFAULT_SEMANTIC_EOS,  # MOD
        is_train=False,
        gt_token_path=None,     # <<< NEW
    ):
        print(f"[DEBUG] Collate_Fn_Factory initialized with parallel_number: {parallel_number}")

        self.max_length = max_length
        self.delay_step = delay_step
        self.text_empty_token = text_empty_token
        self.text_pad_token = text_pad_token
        self.semantic_empty_token = semantic_empty_token
        self.semantic_pad_token = semantic_pad_token
        if semantic_eos < 0:
            logging.warning("[MOD] semantic_eos=%s < 0, clamping to 0.", semantic_eos)
            semantic_eos = 0
        self.semantic_eos = semantic_eos
        self.parallel_number = parallel_number
        self.tokenizers = tokenizers
        codebook_max = int(self.semantic_pad_token) - 1
        self.continuous_token = min(int(semantic_eos) + 1, codebook_max)
        if self.continuous_token < 0:
            logging.warning("[MOD] continuous_token=%s < 0, clamping to 0.", self.continuous_token)
            self.continuous_token = 0
        self.is_train = is_train

        # ===== NEW: GT MAP LOADING =====
        self.gt_map = None
        if gt_token_path is not None:
            self.gt_map = torch.load(gt_token_path, map_location="cpu")  # dict[str, Tensor(K,T)]
            logging.info(f"[GT] loaded gt_tokens from {gt_token_path}, size={len(self.gt_map)}")

    def text_pad(self, x):
        sequences = torch.ones((len(x), self.parallel_number), dtype=torch.int64)
        sequences[:, -1] = x
        sequences[:, :-1] = sequences[:, :-1] * self.semantic_empty_token
        return sequences

    def audio_pad(self, x):
        sequences = torch.ones((x.shape[0], self.parallel_number), dtype=torch.int64) * self.text_empty_token
        sequences[:, :-1] = x
        return sequences

    def splice_sequence(self, d, keys, types, loss_key):
        sequence, seq_mask = [], []
        task = d['task']

        # === tag first ===
        start_tag_tokens = torch.tensor([128000, 17224, 29, 128001], dtype=torch.int64)
        end_tag_tokens = torch.tensor([128000, 524, 4681, 29, 128001], dtype=torch.int64)

        if 'tag_seq' in d.keys():
            if self.is_train and random.random() < 0.0:
                content_tokens = torch.tensor([], dtype=torch.int64)
            else:
                tag_id = random.randint(0, d['tag_seq'].shape[0] - 1)
                tag_id = 0  # fixed
                content_tokens = d['tag_seq'][tag_id, :]
                content_tokens = content_tokens[:(content_tokens != -100).sum()]
                content_tokens = content_tokens[1:-1]  # remove duplicate 128000/128001
        else:
            content_tokens = torch.tensor([], dtype=torch.int64)

        final_tag_tokens = torch.cat([start_tag_tokens, content_tokens, end_tag_tokens])
        this_tag_data = self.text_pad(final_tag_tokens)
        this_tag_mask = torch.zeros((this_tag_data.shape[0], self.parallel_number))
        this_tag_mask[:, -1] = True
        sequence.append(this_tag_data)
        seq_mask.append(this_tag_mask)

        start = this_tag_data.shape[0]

        # === muq next ===
        key = 'muq_seq'
        for _, tp in zip(keys, types):
            if tp == "muq":
                key = _
                break
        this_data = d[key]
        num_embeddings = this_data.shape[0]
        idx = random.randint(0, num_embeddings - 1)
        idx = 0

        if self.is_train and random.random() < 0.0:
            pad_seq = torch.zeros(1, self.parallel_number, dtype=torch.int64)
            this_mu_mask = torch.zeros((pad_seq.shape[0], self.parallel_number))
            this_mu_mask[:, :-1] = True
            sequence.append(pad_seq)
            seq_mask.append(this_mu_mask)
            conti_seg = torch.zeros_like(this_data[idx, :])
        else:
            pad_seq = torch.ones(1, self.parallel_number, dtype=torch.int64) * int(self.continuous_token)
            pad_seq[:, -1] = 0
            this_mu_mask = torch.zeros((pad_seq.shape[0], self.parallel_number))
            this_mu_mask[:, :-1] = True
            sequence.append(pad_seq)
            seq_mask.append(this_mu_mask)
            conti_seg = this_data[idx, :]

        # === text ===
        this_text_data = d['text_seq'].to(torch.int64)
        this_text_data = self.text_pad(this_text_data)
        this_text_mask = torch.zeros((this_text_data.shape[0], self.parallel_number))
        this_text_mask[:, -1] = True
        sequence.append(this_text_data)
        seq_mask.append(this_text_mask)

        prompt_length = this_tag_data.shape[0] + pad_seq.shape[0] + this_text_data.shape[0]

        # === audio ===
        # Here assumes d['audio_seq'] is (K, T) and convert to (T, K)
        this_audio_data = d['audio_seq'].transpose(0, 1).to(torch.int64)
        eos_frame = torch.ones(1, this_audio_data.shape[1], dtype=torch.int64) * int(self.semantic_eos)
        this_audio_data = torch.cat([this_audio_data, eos_frame], dim=0)
        this_audio_data = self.audio_pad(this_audio_data)

        this_audio_mask = torch.zeros((this_audio_data.shape[0], self.parallel_number))
        this_audio_mask[:, :-1] = True
        sequence.append(this_audio_data)
        seq_mask.append(this_audio_mask)

        sequence = torch.cat(sequence, dim=0).to(torch.int64)
        seq_mask = torch.cat(seq_mask, dim=0)

        length = sequence.shape[0]
        return sequence, seq_mask, conti_seg, start, length, prompt_length

    def init_sequence(self, batch_size):
        sequences = torch.ones((batch_size, self.max_length + 8, self.parallel_number), dtype=torch.long)
        sequences[:, :, -1] = sequences[:, :, -1] * self.text_pad_token
        sequences[:, :, :-1] = sequences[:, :, :-1] * self.semantic_pad_token
        return sequences

    def dpo_collate_fn(self, batch):
        batch_size = len(batch)
        winner_sequences = self.init_sequence(batch_size)
        loser_sequences = self.init_sequence(batch_size)
        winner_masks = torch.zeros((batch_size, self.max_length + 8, self.parallel_number))
        loser_masks  = torch.zeros((batch_size, self.max_length + 8, self.parallel_number))

        winner_lengths, loser_lengths = [], []
        winner_starts, loser_starts = [], []
        winner_prompt_lengths, loser_prompt_lengths = [], []
        continuous_segments, example_ids, tasks = [], [], []

        # ===== NEW: GT TOKENS COLLECTION =====
        gt_tok_list = []
        gt_tok_lens = []

        for idx, (example_id, d) in enumerate(batch):
            task = d['task']
            task_format = task_formats[task]

            winner_data = {
                'task': task,
                'muq_seq': d['muq_seq'],
                'text_seq': d['text_seq'],
                'audio_seq': d['winner_audio_seq'],
                'tag_seq': d['tag_seq'],
            }
            w_seq, w_mask, w_conti, w_start, w_len, w_prompt_len = self.splice_sequence(
                winner_data, task_format['keys'], task_format['type'], task_format['loss_key']
            )
            winner_sequences[idx, :w_seq.shape[0], :] = w_seq
            winner_masks[idx, :w_mask.shape[0], :] = w_mask
            winner_lengths.append(w_len)
            winner_starts.append(w_start)
            winner_prompt_lengths.append(w_prompt_len)

            loser_data = {
                'task': task,
                'muq_seq': d['muq_seq'],
                'text_seq': d['text_seq'],
                'audio_seq': d['loser_audio_seq'],
                'tag_seq': d['tag_seq'],
            }
            l_seq, l_mask, l_conti, l_start, l_len, l_prompt_len = self.splice_sequence(
                loser_data, task_format['keys'], task_format['type'], task_format['loss_key']
            )
            loser_sequences[idx, :l_seq.shape[0], :] = l_seq
            loser_masks[idx, :l_mask.shape[0], :] = l_mask
            loser_lengths.append(l_len)
            loser_starts.append(l_start)
            loser_prompt_lengths.append(l_prompt_len)

            continuous_segments.append(w_conti.unsqueeze(0))
            example_ids.append(example_id)
            tasks.append(task)

            # ===== NEW: lookup GT by example_id =====
            if self.gt_map is not None:
                key = str(example_id)
                if key not in self.gt_map:
                    raise KeyError(f"[GT] missing gt token for example_id={example_id} (key={key})")

                gt_kt = self.gt_map[key]  # Tensor(K,T)
                if not torch.is_tensor(gt_kt):
                    raise TypeError(f"[GT] gt_map[{key}] is not a Tensor: {type(gt_kt)}")
                if gt_kt.dim() != 2:
                    raise ValueError(f"[GT] expected 2D (K,T), got shape={tuple(gt_kt.shape)} for key={key}")

                gt_tc = gt_kt.long().transpose(0, 1).contiguous()  # (T,K)
                gt_tok_list.append(gt_tc)
                gt_tok_lens.append(gt_tc.shape[0])

        max_len = max(max(winner_lengths), max(loser_lengths))
        winner_sequences = winner_sequences[:, :max_len, :].long()
        loser_sequences  = loser_sequences[:, :max_len, :].long()
        winner_masks = winner_masks[:, :max_len, :]
        loser_masks  = loser_masks[:, :max_len, :]
        continuous_segments = torch.cat(continuous_segments, dim=0)

        # ===== NEW: pad gt tokens to batch =====
        if self.gt_map is not None:
            max_t = max(gt_tok_lens) if gt_tok_lens else 1
            K = gt_tok_list[0].shape[1] if gt_tok_list else 8
            gt_tokens = torch.full(
                (batch_size, max_t, K),
                fill_value=self.semantic_pad_token,
                dtype=torch.long
            )
            for i, t in enumerate(gt_tok_list):
                gt_tokens[i, :t.shape[0], :] = t
            gt_token_lens = torch.tensor(gt_tok_lens, dtype=torch.long)
        else:
            gt_tokens, gt_token_lens = None, None

        return (
            winner_sequences,
            winner_masks,
            loser_sequences,
            loser_masks,
            continuous_segments,
            example_ids,
            tasks,
            torch.tensor(winner_starts),
            torch.tensor(loser_starts),
            torch.tensor(winner_prompt_lengths),
            torch.tensor(loser_prompt_lengths),
            gt_tokens,         # <<< NEW
            gt_token_lens,     # <<< NEW
        )

    def __call__(self, batch):
        assert len(batch) == 1, "batch size should only be 1"
        batch = batch[0]
        return self.dpo_collate_fn(batch)


def get_data_iterator_tokenizer_vocabulary(
        args,
        train_jsons,
        batch_scale=3000,
        delay_step=1,
        minibatch_debug=-1,
        max_length=-1,
        min_length=-1,
        is_train=True,
        non_acoustic_repeat=1,
        n_worker=4,
        decoder_only=True,
        parallel_number=5,
        text_empty_token=128002,
        semantic_empty_token=0,
        semantic_pad_token=DEFAULT_SEMANTIC_PAD,
        semantic_eos=DEFAULT_SEMANTIC_EOS,  # MOD
        text_pad_token=128003,
        seed=999
    ):
    logging.basicConfig(
        stream=sys.stdout,
        level=logging.DEBUG,
        format=f"%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
    )
    logging.info(f"loading train: {train_jsons}")
    train_data_dict, train_text_dict = load_data_for_all_tasks(train_jsons)

    tokenizers = {}
    if args.text_tokenizer is not None and args.text_tokenizer != "none":
        if args.text_tokenizer == 'llama3-8B' or args.text_tokenizer == 'qwen':
            text_tokenizer = TextTokenizer(args.checkpoint_path)
        else:
            raise NotImplementedError(args.text_tokenizer)
        tokenizers['text'] = text_tokenizer
    else:
        text_tokenizer = None
        logging.info(f"Did not build text tokenizer: {args.text_tokenizer}")

    train_iterator = build_data_iterator(
        train_data_dict,
        tokenizers,
        delay_step=delay_step,
        max_length=max_length,
        min_length=min_length,
        batch_scale=batch_scale,
        is_train=is_train,
        n_worker=n_worker,
        seed=seed,
        minibatch_debug=minibatch_debug,
        parallel_number=parallel_number,
        text_empty_token=text_empty_token,
        semantic_empty_token=semantic_empty_token,
        semantic_pad_token=semantic_pad_token,
        semantic_eos=semantic_eos,
        text_pad_token=text_pad_token,
        gt_token_path=getattr(args, "gt_token_path", None),  # <<< NEW
    )

    logging.info('all iterator built')
    return train_iterator


if __name__ == "__main__":
    from utils.arguments import get_args
    from utils.train_utils import find_data_jsons
    import torchaudio

    args = get_args()
    train_iter = get_data_iterator_tokenizer_vocabulary(
        args,
        find_data_jsons(args.train_data_jsons, rank=0, world_size=1),
        n_worker=2,
        parallel_number=args.parallel_number,
        text_empty_token=args.text_empty_token,
        semantic_empty_token=args.empty_token,
        semantic_pad_token=args.pad_token,
        semantic_eos=args.semantic_eos,
        text_pad_token=args.text_pad_token,
        seed=999
    )

    # Example: consuming the new batch format
    for i, batch in enumerate(train_iter):
        if i > 10:
            break

        (
            winner_seq, winner_mask,
            loser_seq, loser_mask,
            conti_seg,
            example_ids, tasks,
            winner_starts, loser_starts,
            winner_prompt_lens, loser_prompt_lens,
            gt_tokens, gt_token_lens,
        ) = batch

        utt_id = example_ids[0]
        print("utt_id:", utt_id, "task:", tasks[0],
              "w_start:", int(winner_starts[0]), "w_prompt:", int(winner_prompt_lens[0]),
              "gt:", None if gt_tokens is None else tuple(gt_tokens.shape))
