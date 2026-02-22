"""
Train character-level language models on Tiny Shakespeare.
Compare standard transformer vs parallel transformer with matched parameters.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import time
from tqdm import tqdm


# ==================== DATA LOADING ====================

def load_shakespeare():
    """Load Tiny Shakespeare dataset."""
    with open('data/tinyshakespeare.txt', 'r') as f:
        text = f.read()

    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    def encode(s): return [stoi[c] for c in s]
    def decode(l): return ''.join([itos[i] for i in l])

    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    return train_data, val_data, vocab_size, encode, decode


def get_batches(data, block_size, batch_size):
    """Create batches for language modeling."""
    n = len(data) // block_size
    data = data[:n * block_size]
    data = data.view(-1, block_size)

    # Create input/target pairs (shift by 1)
    inputs = data[:-1]
    targets = data[1:]

    dataset = TensorDataset(inputs, targets)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return loader


# ==================== MODELS ====================

class StandardTransformerLM(nn.Module):
    """Standard transformer language model (end-to-end)."""
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, ff_dim, block_size):
        super().__init__()
        self.block_size = block_size

        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(block_size, embed_dim)

        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(embed_dim, num_heads, ff_dim, dropout=0.1, batch_first=True)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        tok_emb = self.token_embed(idx)
        pos_emb = self.pos_embed(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        return self.head(x)


class ParallelTransformerLM(nn.Module):
    """Parallel transformer branches for language modeling."""
    def __init__(self, vocab_size, embed_dim, num_heads, num_branches, ff_dim, block_size):
        super().__init__()
        self.block_size = block_size
        self.num_branches = num_branches

        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(block_size, embed_dim)

        self.branches = nn.ModuleList([
            nn.TransformerEncoderLayer(embed_dim, num_heads, ff_dim, dropout=0.1, batch_first=True)
            for _ in range(num_branches)
        ])

        self.branch_heads = nn.ModuleList([
            nn.Linear(embed_dim, vocab_size) for _ in range(num_branches)
        ])

        self.combine_norm = nn.LayerNorm(embed_dim * num_branches)
        self.combine = nn.Linear(embed_dim * num_branches, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        tok_emb = self.token_embed(idx)
        pos_emb = self.pos_embed(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb

        branch_outputs = [branch(x) for branch in self.branches]
        combined = torch.cat(branch_outputs, dim=-1)
        combined = self.combine_norm(combined)
        return self.combine(combined)

    def forward_branch(self, idx, branch_idx):
        """Forward through single branch for local training."""
        B, T = idx.shape
        tok_emb = self.token_embed(idx)
        pos_emb = self.pos_embed(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb

        branch_x = self.branches[branch_idx](x)
        # Predict next token from each position - use last position for loss
        return self.branch_heads[branch_idx](branch_x)

    def freeze_branches(self):
        for branch in self.branches:
            for p in branch.parameters():
                p.requires_grad = False
        for head in self.branch_heads:
            for p in head.parameters():
                p.requires_grad = False
        self.token_embed.requires_grad_(False)
        self.pos_embed.requires_grad_(False)


# ==================== TRAINING ====================

def compute_loss(model, loader, criterion, device):
    """Compute average loss on dataset."""
    model.eval()
    total_loss = 0
    total_tokens = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
            total_loss += loss.item() * targets.numel()
            total_tokens += targets.numel()
    return total_loss / total_tokens


def generate(model, start_tokens, max_new_tokens, decode_fn, device, temperature=1.0):
    """Generate text from model."""
    model.eval()
    tokens = start_tokens.clone()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Crop to block_size
            ctx = tokens[:, -model.block_size:]
            logits = model(ctx)
            # Get last position logits
            logits = logits[:, -1, :] / temperature
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            tokens = torch.cat([tokens, next_token], dim=1)
    return decode_fn(tokens[0].tolist())


def train_standard(model, train_loader, val_loader, num_epochs, lr, device, decode_fn):
    """Train standard transformer end-to-end."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {'train_loss': [], 'val_loss': []}
    start_time = time.time()

    print(f"\n{'='*60}")
    print(f"Training STANDARD transformer (end-to-end)")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'='*60}")

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        val_loss = compute_loss(model, val_loader, criterion, device)
        history['train_loss'].append(epoch_loss / len(train_loader))
        history['val_loss'].append(val_loss)

        print(f"Epoch {epoch+1}: train_loss={history['train_loss'][-1]:.4f}, val_loss={val_loss:.4f}")

    total_time = time.time() - start_time

    # Generate sample
    sample = generate(model, torch.tensor([[0]], device=device), 200, decode_fn, device)
    print(f"\nSample generation:\n{sample[:200]}...")

    return history, total_time


def train_parallel(model, train_loader, val_loader, num_epochs_phase1, num_epochs_phase2, lr, device, decode_fn):
    """Train parallel transformer with two-phase training."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    history = {'phase1_loss': [], 'phase2_loss': [], 'val_loss': []}
    start_time = time.time()

    print(f"\n{'='*60}")
    print(f"Training PARALLEL transformer (two-phase)")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'='*60}")

    # Phase 1: Train branches locally
    print(f"\n--- PHASE 1: Training branches locally ---")
    branch_params = list(model.token_embed.parameters()) + list(model.pos_embed.parameters())
    for branch in model.branches:
        branch_params.extend(branch.parameters())
    for head in model.branch_heads:
        branch_params.extend(head.parameters())

    optimizer = torch.optim.AdamW(branch_params, lr=lr)

    for epoch in range(num_epochs_phase1):
        model.train()
        epoch_loss = 0

        pbar = tqdm(train_loader, desc=f"Phase 1 Epoch {epoch+1}/{num_epochs_phase1}")
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()

            # Each branch computes its own loss
            total_loss = 0
            for i in range(model.num_branches):
                logits = model.forward_branch(inputs, i)
                loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
                total_loss += loss

            avg_loss = total_loss / model.num_branches
            avg_loss.backward()
            optimizer.step()

            epoch_loss += avg_loss.item()
            pbar.set_postfix({'loss': f'{avg_loss.item():.4f}'})

        val_loss = compute_loss(model, val_loader, criterion, device)
        history['phase1_loss'].append(epoch_loss / len(train_loader))
        history['val_loss'].append(val_loss)

        print(f"Phase 1 Epoch {epoch+1}: train_loss={history['phase1_loss'][-1]:.4f}, val_loss={val_loss:.4f}")

    # Phase 2: Freeze branches, train combine layer
    print(f"\n--- PHASE 2: Training combine layer ---")
    model.freeze_branches()
    combine_params = list(model.combine.parameters()) + list(model.combine_norm.parameters())
    optimizer = torch.optim.AdamW(combine_params, lr=lr)

    for epoch in range(num_epochs_phase2):
        model.train()
        epoch_loss = 0

        pbar = tqdm(train_loader, desc=f"Phase 2 Epoch {epoch+1}/{num_epochs_phase2}")
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        val_loss = compute_loss(model, val_loader, criterion, device)
        history['phase2_loss'].append(epoch_loss / len(train_loader))
        history['val_loss'].append(val_loss)

        print(f"Phase 2 Epoch {epoch+1}: train_loss={history['phase2_loss'][-1]:.4f}, val_loss={val_loss:.4f}")

    total_time = time.time() - start_time

    # Generate sample
    sample = generate(model, torch.tensor([[0]], device=device), 200, decode_fn, device)
    print(f"\nSample generation:\n{sample[:200]}...")

    return history, total_time


if __name__ == "__main__":
    # Config
    block_size = 128
    batch_size = 64
    num_epochs_standard = 10
    num_epochs_phase1 = 5
    num_epochs_phase2 = 5
    lr = 3e-4

    # Device
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")

    # Load data
    print("\nLoading Tiny Shakespeare...")
    train_data, val_data, vocab_size, encode, decode = load_shakespeare()
    print(f"Vocab size: {vocab_size}")
    print(f"Train tokens: {len(train_data):,}")
    print(f"Val tokens: {len(val_data):,}")

    train_loader = get_batches(train_data, block_size, batch_size)
    val_loader = get_batches(val_data, block_size, batch_size)
    print(f"Train batches: {len(train_loader)}")

    # Matched configs (~167K params each)
    print("\n" + "="*60)
    print("FAIR PARAMETER COMPARISON ON TINY SHAKESPEARE")
    print("="*60)

    # Standard: embed=64, layers=3, ff=256
    standard_model = StandardTransformerLM(
        vocab_size=vocab_size, embed_dim=64, num_heads=2, num_layers=3, ff_dim=256, block_size=block_size
    )
    print(f"\nStandard model: {sum(p.numel() for p in standard_model.parameters()):,} params")

    # Parallel: embed=80, branches=2, ff=240
    parallel_model = ParallelTransformerLM(
        vocab_size=vocab_size, embed_dim=80, num_heads=2, num_branches=2, ff_dim=240, block_size=block_size
    )
    print(f"Parallel model: {sum(p.numel() for p in parallel_model.parameters()):,} params")

    # Train standard
    h_std, t_std = train_standard(standard_model, train_loader, val_loader, num_epochs_standard, lr, device, decode)

    # Train parallel
    h_par, t_par = train_parallel(parallel_model, train_loader, val_loader, num_epochs_phase1, num_epochs_phase2, lr, device, decode)

    # Results
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(f"Standard Transformer:")
    print(f"  Final val loss: {h_std['val_loss'][-1]:.4f}")
    print(f"  Best val loss:  {min(h_std['val_loss']):.4f}")
    print(f"  Training time:  {t_std:.1f}s")

    print(f"\nParallel Transformer:")
    print(f"  Final val loss: {h_par['val_loss'][-1]:.4f}")
    print(f"  Best val loss:  {min(h_par['val_loss']):.4f}")
    print(f"  Training time:  {t_par:.1f}s")
