"""Checks whose failure would leak patients between training and test or mislabel classes."""
import numpy as np

from fedskew import physionet2021


def test_scored_classes_merge_the_equivalent_codes(tmp_path):
    (tmp_path / "weights.csv").write_text(",164889003,733534002|164909002,713427006|59118001\n")
    classes = physionet2021.scored_classes(tmp_path)
    assert classes == [("164889003",), ("733534002", "164909002"), ("713427006", "59118001")]
    assert list(physionet2021.label_vector(["59118001", "426783006"], classes)) == [False, False, True]


def test_pn2021_patient_split_keeps_each_patient_in_one_part():
    from fedskew.train_pn2021 import patient_split

    patient = np.repeat(np.arange(50), 3)
    parts = patient_split(patient, seed=0)
    owners = [set(patient[p]) for p in parts]
    assert not (owners[0] & owners[1] or owners[0] & owners[2] or owners[1] & owners[2])
    assert sorted(np.concatenate(parts)) == list(range(len(patient)))


def test_fedmlp_tags_the_most_confident_missing_entries_only():
    import torch
    from fedskew import partial_labels

    feat = torch.tensor([[1.0, 0.0]] * 50 + [[0.0, 1.0]] * 150)
    protos = {1: (torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]))}
    tags = np.full((200, 2), -1, dtype=np.int8)
    active = np.array([True, False])
    partial_labels.tag_missing(tags, feat, active, protos, {1: 1.0})
    # z = +1 for the first 50 (negative side), -1 for the other 150; 0.5% of 50 rounds to 0, 1% of 150 to 2
    assert (tags[:, 0] == -1).all()
    assert (tags[:, 1] == 1).sum() == 2 and (tags[:50, 1] == 1).sum() == 0
    assert (tags[:, 1] == 0).sum() == 0


def test_annotation_model_ignores_its_own_class():
    import torch
    from fedskew import partial_labels

    torch.manual_seed(0)
    prob = torch.rand(2000, 2)
    W, b = partial_labels.annotation_init(2, "cpu")
    with torch.no_grad():
        W2 = W.clone()
        W2[0, 0] = 5.0
    assert torch.allclose(partial_labels.annotation_rate(prob, W, b), partial_labels.annotation_rate(prob, W2, b))


def test_anchored_loss_anchors_only_the_annotated_classes():
    import torch
    from fedskew import partial_labels

    torch.manual_seed(0)
    y = (torch.rand(8, 3) < 0.4).float()
    W, b = partial_labels.annotation_init(3, "cpu")
    active = torch.tensor([True, True, False])
    la = torch.randn(8, 3, requires_grad=True)
    partial_labels.anchored_loss(la, y, W, b, active).backward()
    lb = la.detach().clone().requires_grad_(True)
    partial_labels.annotation_loss(lb, y, W, b).backward()
    assert torch.allclose(la.grad[:, 2], lb.grad[:, 2])
    assert not torch.allclose(la.grad[:, :2], lb.grad[:, :2])
