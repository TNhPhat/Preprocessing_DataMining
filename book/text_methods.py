"""Text algorithms implemented using the libraries permitted by the course."""

from collections import Counter

import numpy as np
import pandas as pd


def draw_word_cloud(ax, counts, max_words=50, seed=42):
    """Pack frequency-scaled Matplotlib text using measured, nonoverlapping boxes.

    Return the placed words and axes-coordinate boxes for inspection. All requested
    words must fit: layout failure raises instead of silently discarding words.
    """
    ranked = counts.most_common(max_words)
    if not ranked or ranked[0][1] <= 0:
        raise ValueError("A word cloud needs positive word counts.")
    fig = ax.figure
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    extent = ax.get_window_extent(renderer)
    padding_x, padding_y = 2 / extent.width, 2 / extent.height
    rng = np.random.default_rng(seed)
    placed = []
    palette = ("#106385", "#a1351b", "#166e4f", "#6b3d8e")
    for rank, (word, count) in enumerate(ranked):
        initial_size = 8 + 32 * np.sqrt(count / ranked[0][1])
        artist = ax.text(.5, .5, word, ha="center", va="center",
                         transform=ax.transAxes, color=palette[rank % len(palette)],
                         clip_on=True)
        artist.set_in_layout(False)
        phase = rng.uniform(0, 2 * np.pi)
        chosen = None
        for size in np.arange(initial_size, 7, -2):
            artist.set_fontsize(size)
            bounds = artist.get_window_extent(renderer)
            width = bounds.width / extent.width + 2 * padding_x
            height = bounds.height / extent.height + 2 * padding_y
            for step in range(2400):
                radius = .012 * np.sqrt(step)
                angle = phase + step * 2.399963229728653
                x, y = .5 + radius * np.cos(angle), .5 + radius * np.sin(angle)
                box = (x - width / 2, y - height / 2, x + width / 2, y + height / 2)
                if box[0] < .01 or box[1] < .01 or box[2] > .99 or box[3] > .99:
                    continue
                overlaps = any(not (box[2] <= other["left"] or box[0] >= other["right"]
                                       or box[3] <= other["bottom"] or box[1] >= other["top"])
                               for other in placed)
                if not overlaps:
                    chosen = (x, y, box, size)
                    break
            if chosen is not None:
                break
        if chosen is None:
            artist.remove()
            raise RuntimeError(f"Could not place {word!r}; enlarge the figure.")
        x, y, box, size = chosen
        artist.set_position((x, y))
        placed.append(dict(word=word, count=count, font_size=size,
                           left=box[0], bottom=box[1], right=box[2], top=box[3]))
    return pd.DataFrame(placed)


def negative_sampling_loss(centers, contexts, negatives):
    """Mean SGNS loss: one positive and K independent noise contexts per row."""
    import torch.nn.functional as F

    positive_scores = (centers * contexts).sum(dim=1)
    negative_scores = (centers[:, None, :] * negatives).sum(dim=2)
    return -(F.logsigmoid(positive_scores) + F.logsigmoid(-negative_scores).sum(dim=1)).mean()


def train_skipgram(documents, vector_size=100, window=5, min_count=2,
                   epochs=3, negative_samples=5, batch_size=2048,
                   learning_rate=.01, subsample=1e-4, seed=42):
    """Train Word2Vec SGNS from scratch on training documents, using PyTorch CPU.

    Subsample frequent tokens anew each epoch. Choose one signed context offset
    uniformly from {-window,...,-1,1,...,window} for each retained center; discard
    out-of-document offsets. This stochastic approximation does not enumerate all
    window pairs. Negative contexts are independent draws from count**0.75.
    """
    import torch

    if min(vector_size, window, min_count, epochs, negative_samples, batch_size) <= 0:
        raise ValueError("Dimensions and training counts must be positive.")
    if learning_rate <= 0 or subsample <= 0:
        raise ValueError("Learning rate and subsampling threshold must be positive.")
    counts = Counter(word for document in documents for word in document)
    vocabulary = sorted(word for word, count in counts.items() if count >= min_count)
    if len(vocabulary) < 2:
        raise ValueError("At least two words must survive min_count.")
    word_to_id = {word: index for index, word in enumerate(vocabulary)}
    frequencies = np.array([counts[word] for word in vocabulary], dtype=np.float64)
    relative = frequencies / frequencies.sum()
    keep_probability = np.minimum(1, np.sqrt(subsample / relative))
    noise = frequencies ** .75
    noise /= noise.sum()
    encoded = [np.array([word_to_id[word] for word in document if word in word_to_id], dtype=np.int64)
               for document in documents]
    rng = np.random.default_rng(seed)
    history = []
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            input_layer = torch.nn.Embedding(len(vocabulary), vector_size, sparse=True)
            output_layer = torch.nn.Embedding(len(vocabulary), vector_size, sparse=True)
            torch.nn.init.uniform_(input_layer.weight, -.5 / vector_size, .5 / vector_size)
            torch.nn.init.zeros_(output_layer.weight)
            optimizer = torch.optim.SparseAdam(
                list(input_layer.parameters()) + list(output_layer.parameters()), lr=learning_rate)
            noise_tensor = torch.tensor(noise, dtype=torch.float32)
            noise_generator = torch.Generator(device="cpu").manual_seed(seed + 1)
            for epoch in range(epochs):
                chunks = []
                contributing_documents = 0
                for ids in encoded:
                    kept = ids[rng.random(len(ids)) < keep_probability[ids]]
                    if len(kept) < 2:
                        continue
                    centers = np.arange(len(kept))
                    offsets = rng.integers(1, window + 1, size=len(kept))
                    offsets *= rng.choice(np.array([-1, 1]), size=len(kept))
                    contexts = centers + offsets
                    valid = (contexts >= 0) & (contexts < len(kept))
                    if valid.any():
                        chunks.append(np.column_stack((kept[centers[valid]], kept[contexts[valid]])))
                        contributing_documents += 1
                if not chunks:
                    raise ValueError("No context pairs remain; reduce subsampling or window size.")
                pairs = np.concatenate(chunks)
                order = rng.permutation(len(pairs))
                total_loss = 0.0
                for start in range(0, len(order), batch_size):
                    batch = pairs[order[start:start + batch_size]]
                    center_ids = torch.from_numpy(batch[:, 0].copy())
                    context_ids = torch.from_numpy(batch[:, 1].copy())
                    negatives = torch.multinomial(noise_tensor, len(batch) * negative_samples,
                                                 replacement=True, generator=noise_generator)
                    negative_ids = negatives.reshape(len(batch), negative_samples)
                    progress = (epoch + start / len(pairs)) / epochs
                    optimizer.param_groups[0]["lr"] = learning_rate * (1 - .9 * progress)
                    optimizer.zero_grad(set_to_none=True)
                    loss = negative_sampling_loss(input_layer(center_ids), output_layer(context_ids),
                                                  output_layer(negative_ids))
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite SGNS loss.")
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item() * len(batch)
                history.append({"Epoch": epoch + 1, "Positive pairs": len(pairs),
                                "Contributing reviews": contributing_documents,
                                "Mean negative-sampling loss": total_loss / len(pairs)})
                print(f"SGNS epoch {epoch + 1}/{epochs}: {len(pairs):,} pairs, "
                      f"mean loss {history[-1]['Mean negative-sampling loss']:.4f}")
            vectors = input_layer.weight.detach().cpu().numpy().copy()
    finally:
        torch.set_num_threads(previous_threads)
    assert vectors.shape == (len(vocabulary), vector_size) and np.isfinite(vectors).all()
    return word_to_id, vectors, pd.DataFrame(history)
