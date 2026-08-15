import os
import random

import numpy as np
import pytest

from trainer_ia import dataset


@pytest.fixture
def root(tmp_path):
    for category in ("gol", "uno", "airplanes"):
        (tmp_path / category).mkdir()
    (tmp_path / "gol" / "a.jpg").write_bytes(b"")
    (tmp_path / "gol" / "notes.txt").write_bytes(b"")
    (tmp_path / "gol" / "sub").mkdir()
    (tmp_path / "gol" / "sub" / "b.PNG").write_bytes(b"")
    (tmp_path / "uno" / "c.jpeg").write_bytes(b"")
    (tmp_path / "readme.md").write_bytes(b"")
    return str(tmp_path)


def test_list_categories_skips_files_and_excluded(root):
    assert dataset.list_categories(root, exclude=["airplanes"]) == [
        os.path.join(root, "gol"),
        os.path.join(root, "uno"),
    ]


def test_list_categories_without_exclusions(root):
    assert [os.path.basename(c) for c in dataset.list_categories(root)] == [
        "airplanes",
        "gol",
        "uno",
    ]


def test_find_images_is_recursive_and_case_insensitive(root):
    assert dataset.find_images(os.path.join(root, "gol")) == [
        os.path.join(root, "gol", "a.jpg"),
        os.path.join(root, "gol", "sub", "b.PNG"),
    ]


def test_find_images_honors_custom_extensions(root):
    assert dataset.find_images(os.path.join(root, "gol"), extensions=[".TXT"]) == [
        os.path.join(root, "gol", "notes.txt")
    ]


def test_find_images_empty_for_category_without_images(root):
    assert dataset.find_images(os.path.join(root, "airplanes")) == []


def test_load_dataset_indexes_labels_by_category_order(root):
    categories = [os.path.join(root, "uno"), os.path.join(root, "gol")]

    data = dataset.load_dataset(categories, loader=lambda path: [len(path)])

    assert [sample["y"] for sample in data] == [0, 1, 1]
    assert data[0]["x"].tolist() == [len(os.path.join(root, "uno", "c.jpeg"))]


def test_split_dataset_default_fractions():
    train, val, test = dataset.split_dataset(list(range(10)))

    assert train == list(range(7))
    assert val == [7]
    assert test == [8, 9]


def test_split_dataset_keeps_every_sample_exactly_once():
    train, val, test = dataset.split_dataset(list(range(7)), 0.6, 0.2)

    assert sorted(train + val + test) == list(range(7))


def test_split_dataset_does_not_mutate_input():
    data = [1, 2, 3, 4]

    dataset.split_dataset(data, shuffle=True, rng=random.Random(0))

    assert data == [1, 2, 3, 4]


def test_split_dataset_shuffle_is_deterministic_with_seeded_rng():
    data = list(range(10))

    first = dataset.split_dataset(data, shuffle=True, rng=random.Random(1234))
    second = dataset.split_dataset(data, shuffle=True, rng=random.Random(1234))

    assert first == second


def test_split_dataset_shuffle_uses_global_random_by_default(monkeypatch):
    calls = []
    monkeypatch.setattr(dataset.random, "shuffle", lambda items: calls.append(items))

    dataset.split_dataset([1, 2, 3], shuffle=True)

    assert calls == [[1, 2, 3]]


def test_split_dataset_empty_input():
    assert dataset.split_dataset([]) == ([], [], [])


@pytest.mark.parametrize(
    "train_split, val_split", [(-0.1, 0.2), (0.5, -0.2), (0.9, 0.2)]
)
def test_split_dataset_rejects_invalid_fractions(train_split, val_split):
    with pytest.raises(ValueError):
        dataset.split_dataset([1, 2, 3], train_split, val_split)


def test_separate_labels():
    samples = [{"x": np.zeros((2, 2)), "y": 1}, {"x": np.ones((2, 2)), "y": 0}]

    xs, ys = dataset.separate_labels(samples)

    assert xs.shape == (2, 2, 2)
    assert ys == [1, 0]
