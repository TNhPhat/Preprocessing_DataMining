"""Numerical and rendering regressions for the course's custom algorithms."""

from collections import Counter
from pathlib import Path
import sys
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "book"))
from text_methods import draw_word_cloud, negative_sampling_loss, train_skipgram


class TextMethodsTests(unittest.TestCase):
    def test_loss_matches_scalar_reference_and_has_finite_gradients(self):
        center = torch.tensor([[.2, -.1]], requires_grad=True)
        context = torch.tensor([[.3, .4]], requires_grad=True)
        negatives = torch.tensor([[[.5, -.2], [-.1, .6]]], requires_grad=True)
        loss = negative_sampling_loss(center, context, negatives)
        positive_score = float((center * context).sum().detach())
        negative_scores = (center[:, None, :] * negatives).sum(2).detach().numpy()
        expected = np.logaddexp(0, -positive_score) + np.logaddexp(0, negative_scores).sum()
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        for values in (center, context, negatives):
            self.assertTrue(torch.isfinite(values.grad).all())

    def test_skipgram_learns_and_repeats_with_the_same_seed(self):
        documents = [["cat", "kitten", "pet"] * 2, ["car", "truck", "road"] * 2] * 80
        settings = dict(vector_size=12, window=2, min_count=2, epochs=4,
                        negative_samples=3, batch_size=128, subsample=1, seed=42)
        vocab, vectors, history = train_skipgram(documents, **settings)
        other_vocab, other_vectors, other_history = train_skipgram(documents, **settings)
        self.assertEqual(vocab, other_vocab)
        np.testing.assert_array_equal(vectors, other_vectors)
        self.assertTrue(history.equals(other_history))
        self.assertEqual(vectors.shape, (6, 12))
        self.assertLess(history.iloc[-1]["Mean negative-sampling loss"],
                        history.iloc[0]["Mean negative-sampling loss"])
        with self.assertRaises(ValueError):
            train_skipgram([["only"]], min_count=2)

    def test_cloud_places_every_word_without_rendered_overlap(self):
        counts = Counter({f"word{index}": 2000 // (index + 1) for index in range(50)})
        fig, ax = plt.subplots(figsize=(6, 5), dpi=100)
        try:
            placed = draw_word_cloud(ax, counts, seed=42)
            fig.canvas.draw()
            self.assertEqual(set(placed.word), set(counts))
            self.assertEqual(len(ax.texts), 50)
            renderer = fig.canvas.get_renderer()
            bounds = ax.get_window_extent(renderer)
            boxes = [artist.get_window_extent(renderer) for artist in ax.texts]
            for index, box in enumerate(boxes):
                self.assertTrue(bounds.contains(box.x0, box.y0) and bounds.contains(box.x1, box.y1))
                self.assertFalse(any(box.overlaps(other) for other in boxes[:index]))
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
