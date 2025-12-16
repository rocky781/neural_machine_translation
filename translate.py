import torch

from config import DEVICE, MAX_SEQ_LEN, N_EMBD, N_HEAD, N_LAYERS, DROPOUT
from model import Seq2SeqTransformer
from tokenizer import SOS_IDX, EOS_IDX, Tokenizer


def greedy_decode(model, src_tensor, src_mask, max_len=MAX_SEQ_LEN):
    model.eval()
    with torch.no_grad():
        encoder_output = model.encode(src_tensor, src_mask)

        tgt_ids = torch.tensor([[SOS_IDX]], device=DEVICE)

        for _ in range(max_len):
            tgt_mask = model.make_tgt_mask(tgt_ids)
            decoder_output = model.decode(tgt_ids, encoder_output, src_mask, tgt_mask)
            logits = model.output_projection(decoder_output[:, -1, :])
            next_token = logits.argmax(dim=-1, keepdim=True)

            tgt_ids = torch.cat([tgt_ids, next_token], dim=1)

            if next_token.item() == EOS_IDX:
                break

    return tgt_ids.squeeze(0).tolist()


def translate(model, sentence, src_tokenizer, tgt_tokenizer):
    model.eval()
    src_ids = src_tokenizer.encode(sentence)
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=DEVICE)
    src_mask = (src_tensor != 0).unsqueeze(1).unsqueeze(2)

    output_ids = greedy_decode(model, src_tensor, src_mask)
    translation = tgt_tokenizer.decode(output_ids)

    return translation


def beam_search_decode(model, src_tensor, src_mask, beam_width=3, max_len=MAX_SEQ_LEN):
    model.eval()
    with torch.no_grad():
        encoder_output = model.encode(src_tensor, src_mask)

        beams = [(torch.tensor([[SOS_IDX]], device=DEVICE), 0.0)]

        for _ in range(max_len):
            all_candidates = []

            for seq, score in beams:
                if seq[0, -1].item() == EOS_IDX:
                    all_candidates.append((seq, score))
                    continue

                tgt_mask = model.make_tgt_mask(seq)
                decoder_output = model.decode(seq, encoder_output, src_mask, tgt_mask)
                logits = model.output_projection(decoder_output[:, -1, :])
                log_probs = torch.log_softmax(logits, dim=-1)

                top_probs, top_ids = log_probs.topk(beam_width, dim=-1)

                for k in range(beam_width):
                    token_id = top_ids[0, k].unsqueeze(0).unsqueeze(0)
                    new_seq = torch.cat([seq, token_id], dim=1)
                    new_score = score + top_probs[0, k].item()
                    all_candidates.append((new_seq, new_score))

            all_candidates.sort(key=lambda x: x[1], reverse=True)
            beams = all_candidates[:beam_width]

            if all(b[0][0, -1].item() == EOS_IDX for b in beams):
                break

    best_seq = beams[0][0].squeeze(0).tolist()
    return best_seq


def translate_beam(model, sentence, src_tokenizer, tgt_tokenizer, beam_width=3):
    model.eval()
    src_ids = src_tokenizer.encode(sentence)
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=DEVICE)
    src_mask = (src_tensor != 0).unsqueeze(1).unsqueeze(2)

    output_ids = beam_search_decode(model, src_tensor, src_mask, beam_width)
    translation = tgt_tokenizer.decode(output_ids)

    return translation
