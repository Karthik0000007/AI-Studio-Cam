import numpy as np

from ai_studio_cam.adapters.ly_clip import prepare_image


def test_image_keeps_its_shape_on_a_black_square() -> None:
    image = np.full((100, 200, 3), 255, np.uint8)

    prepared = prepare_image(image)

    assert prepared.shape == (1, 3, 224, 224)
    black = -np.array([0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
    np.testing.assert_allclose(prepared[0, :, 55, 100], black, rtol=1e-5)
    np.testing.assert_allclose(prepared[0, :, 168, 100], black, rtol=1e-5)
    assert (prepared[0, :, 56, 100] > 1.9).all()
    assert (prepared[0, :, 167, 100] > 1.9).all()


def test_colours_are_converted_to_rgb() -> None:
    image = np.zeros((224, 224, 3), np.uint8)
    image[:] = (0, 0, 255)

    red, green, blue = prepare_image(image)[0, :, 100, 100]

    assert red > 1.9
    assert green < -1.4 and blue < -1.4
