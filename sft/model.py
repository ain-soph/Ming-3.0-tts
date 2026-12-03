# Copyright (c) Ant Group. All rights reserved.
"""Teacher-forced training against the released 0.5B prompt/weight layout."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer

from configuration_bailingmm import BailingMMConfig
from modeling_bailingmm import BailingMMNativeForConditionalGeneration
import prompt_contract
from sft.data import prefix_for, resolve_model
from sft.losses import global_means, stop_statistics


HEADS = ('linear_proj_audio', 'flowloss', 'stop_head', 'spk_head')


def load_network(model_path, device):
    directory = resolve_model(model_path)
    config = BailingMMConfig.from_pretrained(directory)
    if config.model_type != 'dense':
        raise ValueError('SFT currently supports Ming-3.0-tts-0.5b only')
    network = BailingMMNativeForConditionalGeneration.from_pretrained(
        directory, config=config, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    network.tokenizer = AutoTokenizer.from_pretrained(directory, trust_remote_code=True)
    network.audio.requires_grad_(False)
    network.to(device)
    if torch.device(device).type == 'cuda':
        network.audio.to(torch.bfloat16)
    network.audio.eval()
    network.model.config.use_cache = False
    return network, directory


def configure_training(network, config):
    mode = config.get('mode', 'full')
    if mode == 'lora':
        from peft import LoraConfig, get_peft_model
        network.model = get_peft_model(network.model, LoraConfig(
            task_type='CAUSAL_LM', bias='none',
            **config.get('lora', {'r': 8, 'lora_alpha': 16, 'lora_dropout': 0.05,
                                'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj']})))
    elif mode != 'full':
        raise ValueError('mode must be full or lora')
    heads = config.get('train_heads', list(HEADS))
    unknown = set(heads) - set(HEADS)
    if unknown:
        raise ValueError(f'Unknown train_heads: {sorted(unknown)}')
    for name in HEADS:
        getattr(network, name).requires_grad_(name in heads)
    if config.get('gradient_checkpointing', True):
        network.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False})
    return mode


class DenseSFT(nn.Module):
    def __init__(self, network, model_dir, *, speaker_dropout=0.5, shape_bucket=0, batch_inputs=False,
                 embed_bucket=256):
        super().__init__()
        self.network = network
        self.model_dir = model_dir
        self.speaker_dropout = float(speaker_dropout)
        # shape_bucket > 0 (opt-in, e.g. 64): pad the LLM sequence length, the flow-head row count and the stop-head
        # length up to multiples of it, so backends that cache compiled graphs per input shape (torch MPS) see a
        # bounded set of shapes. Padded LLM/stop positions are masked; padded flow rows duplicate real rows (a valid
        # DiT input) and are excluded from the loss, so the loss and gradients are unchanged up to reduction order
        # (the noise stream differs: x0/t are drawn for the padded row count).
        self.shape_bucket = int(shape_bucket)
        # batch_inputs (opt-in): build the LLM input embeddings for the whole batch with ONE token-embedding call on
        # the text ids (padded to a multiple of embed_bucket), ONE linear_proj_audio call on every reference and
        # target patch (padded with zero patches to a multiple of shape_bucket, or 64), and one gather. Per-row calls
        # give every row a new input shape; with trained token embeddings / aggregator (full fine-tuning) each new
        # shape compiles a new forward+backward graph on torch MPS. Same values as the per-row path (each patch and
        # token is independent), up to matmul reduction order.
        self.batch_inputs = bool(batch_inputs)
        self.embed_bucket = int(embed_bucket)
        if not 0 <= self.speaker_dropout <= 1:
            raise ValueError('speaker_dropout must be in [0, 1]')
        self.extractor = None
        self.speaker_cache = {}

    def train(self, mode=True):
        super().train(mode)
        self.network.audio.eval()
        return self

    @property
    def device(self):
        return next(self.network.parameters()).device

    def encode(self, waveform):
        with torch.inference_mode():
            waveform = waveform.to(self.device)
            latent, lengths = self.network.audio.encode_latent(
                waveform[None], torch.tensor([waveform.numel()], device=self.device))
        # Inference tensors cannot be saved for backward by the Aggregator.
        return latent[0, :int(lengths[0])].clone()

    def speaker(self, row):
        condition = row['speaker_condition']
        if condition == 'none':
            return None
        if condition == 'zero':
            return torch.zeros(192, device=self.device)
        path = row.get('speaker_embedding') or (
            row['prompt_wav'] if condition == 'reference' else row['audio'])
        if path not in self.speaker_cache:
            if row.get('speaker_embedding'):
                embedding = torch.from_numpy(np.load(path, allow_pickle=False).reshape(192).copy())
            else:
                if self.extractor is None:
                    from spkemb_extractor import SpkembExtractor
                    campplus = Path(self.model_dir) / 'campplus.onnx'
                    if not campplus.is_file():
                        raise FileNotFoundError(f'Speaker conditioning needs {campplus}')
                    self.extractor = SpkembExtractor(str(campplus))
                import torchaudio
                waveform = row['_reference'] if condition == 'reference' else row['_waveform']
                speech = torchaudio.functional.resample(
                    waveform, self.network.audio.config.sample_rate, 16000)
                embedding = self.extractor(speech[None]).reshape(192)
            self.speaker_cache[path] = embedding.float()
        embedding = self.speaker_cache[path].to(self.device)
        if self.training and torch.rand(()) < self.speaker_dropout:
            embedding = torch.zeros_like(embedding)
        return embedding

    def _speaker_value(self, speaker):
        value = self.network.spk_head(speaker)
        # Match native condition dropout, including the projection bias.
        return value.masked_fill(speaker.abs().lt(1e-9).all(), 0)

    def _row_inputs(self, ids, speaker, speaker_slots, reference, reference_start, target, start):
        net = self.network
        patch = net.patch_size
        embedding = net.get_input_embeddings()(torch.tensor(ids, device=self.device))
        if speaker is not None:
            embedding = embedding.clone()
            embedding[speaker_slots[0]] = self._speaker_value(speaker).to(embedding.dtype)
        if reference is not None:
            projected = net.linear_proj_audio(reference.reshape(-1, patch, net.latent_dim))[:, 0]
            embedding = embedding.clone()
            embedding[reference_start:start] = projected.to(embedding.dtype)
        projected = net.linear_proj_audio(target.reshape(-1, patch, net.latent_dim))[:, 0]
        embedding = embedding.clone()
        embedding[start:] = projected.to(embedding.dtype)
        return embedding

    def _batch_inputs(self, pending):
        """[B, max_len, hidden] input embeddings for the batch, zero beyond each row (as pad_sequence)."""
        net = self.network
        patch, dim = net.patch_size, net.latent_dim
        text_ids, chunks, speakers = [], [], []
        layout = []   # per row: (length, text positions, [(first position, patch offset, count)], speaker slot)
        n_patches = 0
        for ids, speaker, speaker_slots, reference, reference_start, target, start in pending:
            audio = []
            if reference is not None:
                chunk = reference.reshape(-1, patch, dim)
                if chunk.size(0) != start - reference_start:
                    raise ValueError('reference patches differ from the reference span')
                audio.append((reference_start, n_patches, chunk.size(0)))
                chunks.append(chunk)
                n_patches += chunk.size(0)
            chunk = target.reshape(-1, patch, dim)
            audio.append((start, n_patches, chunk.size(0)))
            chunks.append(chunk)
            n_patches += chunk.size(0)
            slot = None
            if speaker is not None:
                slot = (speaker_slots[0], len(speakers))
                speakers.append(speaker)
            covered = {p for first, _, count in audio for p in range(first, first + count)}
            if slot is not None:
                covered.add(slot[0])
            text = [p for p in range(len(ids)) if p not in covered]
            layout.append((len(ids), text, audio, slot, len(text_ids)))
            text_ids += [ids[p] for p in text]
        eb = max(1, self.embed_bucket)
        n_text = len(text_ids)
        text_ids += [0] * ((-n_text) % eb if n_text else eb)
        tokens = net.get_input_embeddings()(torch.tensor(text_ids, device=self.device))
        pq = self.shape_bucket if self.shape_bucket > 0 else 64
        patches = torch.cat(chunks)
        if n_patches % pq:
            patches = F.pad(patches, (0, 0, 0, 0, 0, (-n_patches) % pq))
        projected = net.linear_proj_audio(patches)[:, 0].to(tokens.dtype)
        parts = [tokens, projected]
        speaker_base = tokens.size(0) + projected.size(0)
        if speakers:
            parts.append(torch.stack([self._speaker_value(s) for s in speakers]).to(tokens.dtype))
        zero = speaker_base + len(speakers)
        parts.append(tokens.new_zeros(1, tokens.size(1)))
        table = torch.cat(parts)
        width = max(item[0] for item in layout)
        if self.shape_bucket > 0:   # bucket the gather too (its backward is a scatter of this shape)
            width += (-width) % self.shape_bucket
        index = torch.full((len(layout), width), zero, dtype=torch.long)
        for b, (length, text, audio, slot, text_offset) in enumerate(layout):
            index[b, text] = torch.arange(text_offset, text_offset + len(text))
            for first, offset, count in audio:
                base = tokens.size(0) + offset
                index[b, first:first + count] = torch.arange(base, base + count)
            if slot is not None:
                index[b, slot[0]] = speaker_base + slot[1]
        return table[index.to(self.device)]

    def forward(self, rows):
        net = self.network
        patch, history_size = net.patch_size, net.history_patch_size
        if history_size < patch or history_size % patch:
            raise ValueError('history_patch_size must be a positive multiple of patch_size')
        sequences, targets, histories, starts, counts, valid_masks, pending = [], [], [], [], [], [], []
        for row in rows:
            target = self.encode(row['_waveform'])
            valid_length = target.size(0)
            target = F.pad(target, (0, 0, 0, (-valid_length) % patch))
            n = target.size(0) // patch
            if n < 5:
                raise ValueError(f'{row["_id"]}: too few audio steps for stop supervision')
            reference = self.encode(row['_reference']) if '_reference' in row else None
            if reference is not None:
                reference = F.pad(reference, (0, 0, 0, (-reference.size(0)) % patch))
                if reference.size(0) // patch != row['_reference_steps']:
                    raise ValueError(f'{row["_id"]}: reference length differs from the indexed length')
            ids, speaker_slots, reference_start = prefix_for(
                row, net.tokenizer, 0 if reference is None else reference.size(0) // patch)
            start = len(ids)
            ids += [net.tokenizer.convert_tokens_to_ids(prompt_contract.AUDIO_PATCH)] * n
            if len(ids) != start + row['_steps']:
                raise ValueError(f'{row["_id"]}: actual audio length differs from the indexed length')
            speaker = self.speaker(row)
            if self.batch_inputs:
                pending.append((ids, speaker, speaker_slots, reference, reference_start, target, start))
            else:
                sequences.append(self._row_inputs(ids, speaker, speaker_slots, reference, reference_start, target,
                                                  start))
            targets.append(target.reshape(n, patch, net.latent_dim))
            history = target.new_zeros(history_size, net.latent_dim)
            if reference is not None:
                copied = min(history_size, reference.size(0))
                history[-copied:] = reference[-copied:]
            history = torch.cat([history, target[:-patch]], dim=0)
            histories.append(history.unfold(0, history_size, patch).permute(0, 2, 1))
            valid_masks.append(torch.arange(target.size(0), device=self.device).lt(valid_length).reshape(n, patch))
            starts.append(start)
            counts.append(n)
        q = self.shape_bucket
        if self.batch_inputs:
            lengths = torch.tensor([len(item[0]) for item in pending], device=self.device)
            inputs = self._batch_inputs(pending)
        else:
            lengths = torch.tensor([len(s) for s in sequences], device=self.device)
            inputs = pad_sequence(sequences, batch_first=True)
        if q > 0 and inputs.size(1) % q:
            inputs = F.pad(inputs, (0, 0, 0, (-inputs.size(1)) % q))
        mask = torch.arange(inputs.size(1), device=self.device)[None] < lengths[:, None]
        position_ids = mask.long().cumsum(-1).sub(1).masked_fill(~mask, 0)
        llm = net.model.get_base_model() if hasattr(net.model, 'get_base_model') else net.model
        # TTS has no supervised text tokens; avoid the large vocabulary logits.
        output = llm.model(inputs_embeds=inputs, attention_mask=mask,
                           position_ids=position_ids, use_cache=False, return_dict=True)
        hidden = output.last_hidden_state
        conditions = torch.cat([hidden[i, start-1:start-1+n]
                                for i, (start, n) in enumerate(zip(starts, counts))])[:, None]
        flow_target, flow_history, flow_mask = torch.cat(targets), torch.cat(histories), torch.cat(valid_masks)
        flow_kwargs = {}
        rows = conditions.size(0)
        if q > 0 and rows % q:
            pad = torch.arange((-rows) % q, device=self.device) % rows
            conditions = torch.cat([conditions, conditions[pad]])
            flow_target = torch.cat([flow_target, flow_target[pad]])
            flow_history = torch.cat([flow_history, flow_history[pad]])
            flow_mask = torch.cat([flow_mask, flow_mask[pad]])
            flow_kwargs['loss_rows'] = rows
        flow_sum, flow_count = net.flowloss.cfm(
            cond=conditions, target=flow_target, latent_history=flow_history,
            mask=flow_mask, patch_size=patch, reduction='sum_and_count', **flow_kwargs)
        # Native stop targets include <audio> (or the final reference frame),
        # ignore the three pre-terminal positions, and stop after the last input.
        stop_hidden = pad_sequence([hidden[i, start-1:start+n]
                                    for i, (start, n) in enumerate(zip(starts, counts))], batch_first=True)
        if q > 0 and stop_hidden.size(1) % q:   # padded positions keep label -100
            stop_hidden = F.pad(stop_hidden, (0, 0, 0, (-stop_hidden.size(1)) % q))
        labels = torch.full(stop_hidden.shape[:2], -100, device=self.device, dtype=torch.long)
        for i, n in enumerate(counts):
            labels[i, :n+1] = 0
            labels[i, n-3:n] = -100
            labels[i, n] = 1
        pos_sum, pos_count, neg_sum, neg_count = stop_statistics(net.stop_head(stop_hidden), labels)
        flow_loss, positive, negative = global_means(
            [flow_sum, pos_sum, neg_sum], [flow_count, pos_count, neg_count])
        stop_loss = (positive + negative) / 2
        return {'loss': flow_loss + 0.01 * stop_loss,
                'flow_loss': flow_loss.detach(), 'stop_loss': stop_loss.detach(),
                'audio_steps': sum(counts), 'text_tokens': int(lengths.sum()) - sum(counts)}
