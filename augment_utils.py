import random
from PIL import Image, ImageEnhance

def random_horizontal_flip(image, probability=0.5):
    """Randomly flips the image horizontally."""
    if random.random() < probability:
        return image.transpose(Image.FLIP_LEFT_RIGHT)
    return image

def random_rotation(image, max_angle=20):
    """Randomly rotates the image within [-max_angle, max_angle]."""
    angle = random.uniform(-max_angle, max_angle)
    # Using resample=Image.BILINEAR for better quality and expand=False to keep same size
    return image.rotate(angle, resample=Image.BILINEAR)

def color_jitter(image, brightness=(0.8, 1.2), contrast=(0.8, 1.2), color=(0.8, 1.2)):
    """Randomly adjusts brightness, contrast, and color balance."""
    # Brightness
    factor = random.uniform(*brightness)
    image = ImageEnhance.Brightness(image).enhance(factor)
    
    # Contrast
    factor = random.uniform(*contrast)
    image = ImageEnhance.Contrast(image).enhance(factor)
    
    # Color (Saturation)
    factor = random.uniform(*color)
    image = ImageEnhance.Color(image).enhance(factor)
    
    return image

def random_zoom(image, zoom_range=(0.8, 1.0)):
    """Randomly crops a portion of the image and resizes it back to original size."""
    width, height = image.size
    zoom_factor = random.uniform(*zoom_range)
    
    new_w = int(width * zoom_factor)
    new_h = int(height * zoom_factor)
    
    # Random top-left corner
    left = random.randint(0, width - new_w)
    top = random.randint(0, height - new_h)
    right = left + new_w
    bottom = top + new_h
    
    image = image.crop((left, top, right, bottom))
    return image.resize((width, height), resample=Image.BILINEAR)

def apply_training_augmentations(image):
    """
    Applies a standard set of training augmentations:
    - Random horizontal flip
    - Random rotation (±20 deg)
    - Color jitter
    - Random zoom
    """
    img = image.copy()
    img = random_horizontal_flip(img)
    img = random_rotation(img, max_angle=20)
    img = color_jitter(img)
    img = random_zoom(img, zoom_range=(0.8, 1.0))
    return img
