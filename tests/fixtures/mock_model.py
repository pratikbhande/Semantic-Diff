import torch
import torch.nn as nn

class MockLayer(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.self_attn = nn.ModuleDict({
            'q_proj': nn.Linear(hidden_size, hidden_size),
            'k_proj': nn.Linear(hidden_size, hidden_size),
            'v_proj': nn.Linear(hidden_size, hidden_size),
            'o_proj': nn.Linear(hidden_size, hidden_size),
        })
        self.mlp = nn.ModuleDict({
            'gate_proj': nn.Linear(hidden_size, hidden_size),
            'up_proj': nn.Linear(hidden_size, hidden_size),
            'down_proj': nn.Linear(hidden_size, hidden_size),
        })
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)

class MockModelInner(nn.Module):
    def __init__(self, num_layers=2, hidden_size=64):
        super().__init__()
        self.embed_tokens = nn.Embedding(1000, hidden_size)
        self.layers = nn.ModuleList([MockLayer(hidden_size) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)

class MockModel(nn.Module):
    def __init__(self, num_layers=2, hidden_size=64):
        super().__init__()
        self.model = MockModelInner(num_layers, hidden_size)
        self.lm_head = nn.Linear(hidden_size, 1000)
        self.device = torch.device("cpu")
        self.config = type("Config", (), {"architectures": ["LlamaForCausalLM"]})()
        self.dtype = torch.float32
        
    def forward(self, input_ids, output_hidden_states=False, output_attentions=False, **kwargs):
        batch_size, seq_len = input_ids.shape
        hidden_size = self.model.embed_tokens.embedding_dim
        num_layers = len(self.model.layers)
        num_heads = 4

        embed = self.model.embed_tokens(input_ids)
        logits = self.lm_head(embed)

        hidden_states = None
        if output_hidden_states:
            hidden_states = tuple(
                torch.randn(batch_size, seq_len, hidden_size) for _ in range(num_layers + 1)
            )

        attentions = None
        if output_attentions:
            raw = torch.randn(batch_size, num_heads, seq_len, seq_len)
            attentions = tuple(
                torch.softmax(raw, dim=-1) for _ in range(num_layers)
            )

        return type("Output", (), {
            "logits": logits,
            "hidden_states": hidden_states,
            "attentions": attentions,
        })()

    def generate(self, input_ids, max_new_tokens=10, **kwargs):
        batch_size = input_ids.shape[0]
        new_tokens = torch.randint(0, 1000, (batch_size, max_new_tokens), device=input_ids.device)
        return torch.cat([input_ids, new_tokens], dim=1)

class MockTokenizer:
    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.bos_token_id = 1
        
    def __call__(self, text, return_tensors="pt", **kwargs):
        if isinstance(text, str):
            text = [text]
        return {"input_ids": torch.tensor([[1, 5, 10] for _ in text]), "attention_mask": torch.tensor([[1, 1, 1] for _ in text])}
        
    def batch_decode(self, sequences, skip_special_tokens=True):
        return ["This is a mock response from the mock model." for _ in sequences]
        
    def decode(self, sequence, skip_special_tokens=True):
        return "This is a mock response from the mock model."

    def encode(self, text, **kwargs):
        return [1, 5, 10]
