import imagehash
from PIL import Image


def get_image_hash(image: Image.Image) -> str:
    return str(imagehash.phash(image))
