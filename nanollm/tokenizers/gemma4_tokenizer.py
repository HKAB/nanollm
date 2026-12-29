from nanollm.tokenizer import Tokenizer


class TurnStops:
    """Only nanoVLLM sees the extra end-of-turn stop, not the saved tokenizer."""

    def __init__(self, tokenizer):
        self.ids = tokenizer.get_eos_token_ids() | {tokenizer.token_to_id("<turn|>")}
        if None in self.ids:
            raise ValueError("Gemma SFT requires <turn|> and <eos>")

    def get_eos_token_ids(self):
        return self.ids


class Gemma4Tokenizer(Tokenizer):
    """Gemma 4 tokenizer for base training and MA chat."""

    def get_bos_token_id(self):
        return self.token_to_id("<bos>")

    def get_eos_token_ids(self):
        return {self.token_to_id("<eos>")}

    def render_conversation(self, conversation, max_tokens=2048, mask_history=False,
                            return_boundaries=False):
        """Render MA chat turns and supervise assistant text through the turn terminator."""
        messages = conversation["messages"]
        ids = [self.get_bos_token_id()]
        mask = [0]
        boundaries = []
        for i, message in enumerate(messages):
            role = message["role"]
            if role == "user":
                boundaries.append(len(ids))
            assistant = role == "assistant"
            train = assistant and (not mask_history or i == len(messages) - 1)
            name = "model" if assistant else role
            for piece, loss in (
                (f"<|turn>{name}\n", 0),
                (message["content"] + "<turn|>", int(train)),
                ("\n", 0),
            ):
                tokens = self.encode(piece)
                ids.extend(tokens)
                mask.extend([loss] * len(tokens))
            if len(ids) >= max_tokens:
                break
        result = ids[:max_tokens], mask[:max_tokens]
        if return_boundaries:
            return (*result, boundaries)
        return result

    def render_for_completion(self, conversation, enable_thinking=False, max_tokens=2048):
        """Use the SFT template with an open model turn for generation."""
        messages = conversation["messages"]
        if messages[-1]["role"] != "assistant":
            raise ValueError("Expected an assistant placeholder")
        ids, _ = self.render_conversation({"messages": messages[:-1]}, max_tokens=max_tokens)
        return ids + self.encode("<|turn>model\n")
