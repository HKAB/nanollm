"""Strict, free-generation exact match on the same test rows as pretraining CORE."""

from string import ascii_uppercase

import torch
import torch.distributed as dist


def direct_prompt(tokenizer, row):
    names = ascii_uppercase[: len(row["choices"])]
    if len(names) != len(row["choices"]):
        raise ValueError("Too many choices for letter scoring")
    choices = "\n".join(f"{name}. {value}" for name, value in zip(names, row["choices"]))
    prompt = (
        f"{row['query'].strip()}\n{choices}\n\n"
        f"Trả lời ngay bằng đúng một chữ cái in hoa ({', '.join(names)}). "
        "Không giải thích, không thêm dấu câu."
    )
    # Match the separate encoding boundaries in Gemma4Tokenizer.render_conversation.
    ids = [tokenizer.token_to_id("<bos>")]
    for piece in ("<|turn>user\n", prompt + "<turn|>", "\n", "<|turn>model\n"):
        ids.extend(tokenizer.encode(piece))
    return ids, names[row["gold"]], names


def prepare_core(tokenizer, limit, max_len):
    from scripts.base_eval import core_task_batches

    if any(tokenizer.token_to_id(t) is None for t in ("<bos>", "<|turn>", "<turn|>")):
        raise ValueError("Direct CORE requires the Qwen-Ma SFT turn template")
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    tasks = {}
    for task, _, data in core_task_batches(limit):
        rows = [direct_prompt(tokenizer, d) for d in data[rank::world]]
        if any(len(ids) + 4 > max_len for ids, _, _ in rows):
            raise ValueError(f"{task.label} prompt exceeds context")
        tasks[task.label] = rows
    return tasks


def greedy_answers(model, tokenizer, rows, device):
    """Generate until EOS/end-turn. Never constrain logits to the choice set."""
    stop = tokenizer.get_eos_token_ids() | {tokenizer.token_to_id("<turn|>")}
    outputs = [[] for _ in rows]
    answers = [None] * len(rows)
    active = list(range(len(rows)))
    for _ in range(5):
        if not active:
            break
        tokens, positions, edges = [], [], [0]
        for i in active:
            seq = rows[i][0] + outputs[i]
            tokens.extend(seq)
            positions.extend(range(len(seq)))
            edges.append(len(tokens))
        cu = torch.tensor(edges, dtype=torch.int32, device=device)
        logits = model(
            torch.tensor([tokens], device=device),
            cu_seqlens=cu,
            position_ids=torch.tensor([positions], device=device),
            logit_positions=cu[1:].long() - 1,
        )
        next_ids = logits[:, 0].argmax(-1).tolist()
        pending = []
        for i, token in zip(active, next_ids, strict=True):
            if token in stop:
                answers[i] = tokenizer.decode(outputs[i]).strip()
            else:
                outputs[i].append(token)
                text = tokenizer.decode(outputs[i]).strip()
                # No continuation can turn a non-letter prefix into a bare letter.
                if not text or (len(text) == 1 and text in rows[i][2]):
                    pending.append(i)
        active = pending
    return answers


@torch.no_grad()
def evaluate_direct(model, tokenizer, tasks, device, batch_size, max_len):
    training = model.training
    model.eval()
    counts = []
    try:
        for rows in tasks.values():
            correct = valid = 0
            start = 0
            while start < len(rows):
                end, size = start, 0
                while end < min(len(rows), start + batch_size):
                    size += len(rows[end][0]) + 4
                    if size > max_len:
                        break
                    end += 1
                if end == start:
                    raise ValueError("CORE prompt exceeds evaluation token budget")
                batch = rows[start:end]
                guesses = greedy_answers(model, tokenizer, batch, device)
                for answer, (_, gold, names) in zip(guesses, batch, strict=True):
                    correct += answer == gold
                    valid += int(bool(answer) and len(answer) == 1 and answer in names)
                start = end
            counts.append([correct, valid, len(rows)])
    finally:
        model.train(training)
    totals = torch.tensor(counts, device=device, dtype=torch.long)
    if dist.is_initialized():
        dist.all_reduce(totals)
    scores = {task: hits / n for task, (hits, _, n) in zip(tasks, totals.tolist())}
    hits, valid, n = totals.sum(0).tolist()
    return {
        "macro": sum(scores.values()) / len(scores),
        "micro": hits / n,
        "valid_format": valid / n,
        "examples": n,
        **scores,
    }
