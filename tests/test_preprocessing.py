import numpy as np
import pytest
from PIL import Image

from trainer_ia import preprocessing


@pytest.fixture
def image_path(tmp_path):
    path = tmp_path / "car.png"
    Image.new("RGB", (10, 20), color=(10, 20, 30)).save(path)
    return str(path)


def test_preprocess_input_swaps_channels_and_subtracts_mean():
    x = np.zeros((1, 1, 1, 3), dtype="uint8")
    x[..., 0], x[..., 1], x[..., 2] = 10, 20, 30

    out = preprocessing.preprocess_input(x)

    assert out.dtype == np.float32
    assert out[0, 0, 0].tolist() == pytest.approx(
        [30 - 103.939, 20 - 116.779, 10 - 123.68], abs=1e-3
    )


def test_preprocess_input_accepts_unbatched_image():
    out = preprocessing.preprocess_input(np.zeros((4, 4, 3)))

    assert out.shape == (4, 4, 3)


def test_preprocess_input_rejects_wrong_channel_count():
    with pytest.raises(ValueError):
        preprocessing.preprocess_input(np.zeros((4, 4, 1)))


def test_load_image_resizes_and_batches(image_path):
    img, x = preprocessing.load_image(image_path, target_size=(4, 6))

    assert img.size == (4, 6)
    assert x.shape == (1, 6, 4, 3)
    assert x[0, 0, 0].tolist() == pytest.approx(
        [30 - 103.939, 20 - 116.779, 10 - 123.68], abs=1e-3
    )


def test_load_image_default_target_size_matches_vgg(image_path):
    _, x = preprocessing.load_image(image_path)

    assert x.shape == (1, 224, 224, 3)


def test_load_image_converts_grayscale_to_rgb(tmp_path):
    path = tmp_path / "gray.png"
    Image.new("L", (8, 8), color=200).save(path)

    img, x = preprocessing.load_image(str(path), target_size=(2, 2))

    assert img.mode == "RGB"
    assert x.shape == (1, 2, 2, 3)


def test_normalize_scales_to_unit_range():
    out = preprocessing.normalize(np.array([[0, 255]], dtype="uint8"))

    assert out.dtype == np.float32
    assert out.tolist() == [[0.0, 1.0]]


def test_normalize_with_custom_scale():
    assert preprocessing.normalize([2.0, 4.0], scale=2.0).tolist() == [1.0, 2.0]


def test_normalize_rejects_zero_scale():
    with pytest.raises(ValueError):
        preprocessing.normalize([1.0], scale=0)


def test_to_categorical_one_hot_encodes():
    out = preprocessing.to_categorical([0, 2, 1], num_classes=3)

    assert out.dtype == np.float32
    assert out.tolist() == [[1, 0, 0], [0, 0, 1], [0, 1, 0]]


def test_to_categorical_allows_extra_classes():
    assert preprocessing.to_categorical([1], num_classes=4).shape == (1, 4)


def test_to_categorical_empty_labels():
    assert preprocessing.to_categorical([], num_classes=2).shape == (0, 2)


@pytest.mark.parametrize("labels, num_classes", [([3], 3), ([-1], 3), ([0], 0)])
def test_to_categorical_rejects_out_of_range(labels, num_classes):
    with pytest.raises(ValueError):
        preprocessing.to_categorical(labels, num_classes)
