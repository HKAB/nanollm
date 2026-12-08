from nanollm.tokenizer import Tokenizer


class InklingTokenizer(Tokenizer):
    """Token conventions for plain-text pretraining and base evaluation."""

    def get_bos_token_id(self):
        return self.encode_special("<|begin_of_text|>")

    def get_eos_token_ids(self):
        return {self.encode_special("<|content_model_end_sampling|>")}
