from __future__ import annotations

import pytest

from catalog_copilot.schemas import Product
from catalog_copilot.store import product_text
from catalog_copilot.vision import OfflineCaptioner, caption_products


@pytest.fixture
def product() -> Product:
    return Product(
        id="sony-wh-1000xm5",
        source_id="src-001",
        name="Sony WH-1000XM5",
        brand="Sony",
        category="headphones",
        price_usd=349.99,
        summary="Wireless over-ear noise cancelling headphones for commuters and open offices.",
        features=["ANC"],
        image_paths=["data/raw/images/src-001.png"],
    )


async def test_offline_captioner_names_the_product(product):
    caption = await OfflineCaptioner().describe(product, product.image_paths[0])

    assert "Sony WH-1000XM5" in caption
    assert "headphones" in caption


async def test_captions_are_attached_when_the_image_exists(tmp_path, product):
    image = tmp_path / product.image_paths[0]
    image.parent.mkdir(parents=True)
    image.write_bytes(b"not really a png")

    (captioned,) = await caption_products([product], OfflineCaptioner(), tmp_path)

    assert captioned.visual_description is not None
    assert "Sony WH-1000XM5" in captioned.visual_description


async def test_missing_images_leave_the_description_empty(tmp_path, product):
    (captioned,) = await caption_products([product], OfflineCaptioner(), tmp_path)

    assert captioned.visual_description is None


def test_product_text_includes_the_caption(product):
    with_caption = product.model_copy(update={"visual_description": "Matte black over-ear headphones."})

    assert "Visual: Matte black over-ear headphones." in product_text(with_caption)
    assert "Visual:" not in product_text(product)
