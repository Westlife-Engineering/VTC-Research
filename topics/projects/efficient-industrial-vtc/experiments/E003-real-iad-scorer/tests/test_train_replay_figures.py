from unittest import TestCase

import train_replay_figures as fig


class ReplayFigureTests(TestCase):
    def setUp(self):
        rows = []
        design = {}
        metrics = {name: "0.7" for _, tasks in fig.TASKS.values() for name, _ in tasks}
        for head in fig.PALETTE:
            design[head] = []
            for epoch in fig.EPOCHS:
                ref = dict(epoch=str(epoch), validation_bce="0.15", logits_sha256=f"{head}-{epoch}")
                design[head].append(dict(ref, **metrics, train_bce="0.12"))
                for pop, n in (("train", 4096), ("normal_visible", 2732)):
                    rows.append(dict(ref, **metrics, head=head, online_train_bce="0.12",
                                     design_logits_sha256=ref["logits_sha256"], population=pop,
                                     max_n=n, max_positive=1365, grid_positive=9757, grid_n=576*n))
        self.rows, self.dev = rows, design

    def test_measured_epochs_and_loss(self):
        points = fig.prepare(self.rows, self.dev)
        self.assertEqual(points["global", "replay_bce"].shape, (3, 32))
        self.assertEqual(points["local", "replay_bce"][1, -1], .15)
        self.assertEqual(points["pointwise", "max_accuracy"][0, 0], 70.)
        for title, tasks in fig.TASKS.values():
            canvas = fig.render(points, title, tasks)
            self.assertEqual(len(canvas.axes), 12)
            fig.plt.close(canvas)

    def test_reject_missing_or_wrong_points(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                fig.prepare(rows, self.dev)
        for key, value in (("max_n", 512), ("max_accuracy", "nan"), ("design_logits_sha256", "changed")):
            rows = [dict(self.rows[0], **{key: value})] + self.rows[1:]
            with self.assertRaises(ValueError):
                fig.prepare(rows, self.dev)
