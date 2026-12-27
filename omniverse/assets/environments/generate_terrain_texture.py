#!/usr/bin/env python3
"""
Generate a procedural Kansas farmland terrain texture.

Creates a realistic aerial view of Kansas agricultural land with:
- Rectangular crop fields in a section-line grid
- Center-pivot irrigation circles
- Dirt roads between sections
- Varying crop colors (wheat, corn, alfalfa, fallow)
- Scattered farmsteads

Output: assets/environments/kansas_terrain.png (next to this script)

The texture tiles across the 200nm x 200nm ground plane. Each pixel
covers roughly 100ft at the default resolution.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# Texture size — 4096x4096 covers ~67nm at ~100ft per pixel
WIDTH = 4096
HEIGHT = 4096

# Kansas crop palette (R, G, B) — realistic aerial colors
CROPS = [
    (124, 148, 72),   # Growing wheat — yellow-green
    (87, 120, 52),    # Corn — medium green
    (68, 95, 38),     # Alfalfa — dark green
    (142, 128, 78),   # Mature wheat — golden
    (108, 92, 56),    # Stubble/fallow — light brown
    (95, 80, 48),     # Freshly plowed — dark brown
    (78, 105, 45),    # Soybeans — olive green
    (155, 142, 90),   # Harvested — straw
    (60, 85, 35),     # Pasture — rich green
    (118, 110, 68),   # Milo/sorghum — tan-green
]

# Road/boundary color
ROAD_COLOR = (145, 130, 95)      # Dirt road
PAVED_ROAD_COLOR = (90, 88, 82)  # Paved highway

# Farmstead colors
BUILDING_COLOR = (180, 175, 165)  # Rooftops
TREE_COLOR = (45, 70, 30)        # Shelterbelts


def generate_terrain():
    np.random.seed(42)

    # Base canvas — subtle terrain variation
    img = Image.new('RGB', (WIDTH, HEIGHT))
    pixels = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    # Base color — bare earth
    pixels[:, :] = (98, 88, 58)

    # Section grid: Kansas sections are 1 mile (5280 ft) squares
    # At ~100 ft/pixel, 1 section ≈ 53 pixels
    section_size = 53
    half_section = section_size // 2

    # Draw crop fields in a grid
    for sy in range(0, HEIGHT, section_size):
        for sx in range(0, WIDTH, section_size):
            # Each section gets a random crop or is split into quarters
            split = np.random.random() < 0.35

            if split:
                # Quarter sections — 4 different crops
                for qy in range(2):
                    for qx in range(2):
                        crop = CROPS[np.random.randint(len(CROPS))]
                        y0 = sy + qy * half_section + 1
                        y1 = min(sy + (qy + 1) * half_section - 1, HEIGHT - 1)
                        x0 = sx + qx * half_section + 1
                        x1 = min(sx + (qx + 1) * half_section - 1, WIDTH - 1)
                        # Add subtle per-field color variation
                        variation = np.random.randint(-8, 9, 3)
                        field_color = np.clip(np.array(crop) + variation, 0, 255)
                        pixels[y0:y1, x0:x1] = field_color
            else:
                # Full section — single crop
                crop = CROPS[np.random.randint(len(CROPS))]
                y0 = sy + 1
                y1 = min(sy + section_size - 1, HEIGHT - 1)
                x0 = sx + 1
                x1 = min(sx + section_size - 1, WIDTH - 1)
                variation = np.random.randint(-8, 9, 3)
                field_color = np.clip(np.array(crop) + variation, 0, 255)
                pixels[y0:y1, x0:x1] = field_color

    # Draw center-pivot irrigation circles (~25% of fields)
    for sy in range(0, HEIGHT, section_size):
        for sx in range(0, WIDTH, section_size):
            if np.random.random() < 0.25:
                cx = sx + section_size // 2
                cy = sy + section_size // 2
                radius = section_size // 2 - 2
                # Irrigated crops are greener
                irrig_color = CROPS[np.random.choice([1, 2, 6, 8])]  # Green crops
                variation = np.random.randint(-5, 6, 3)
                irrig_color = tuple(np.clip(np.array(irrig_color) + variation, 0, 255))

                # Draw filled circle
                yy, xx = np.ogrid[:HEIGHT, :WIDTH]
                mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
                pixels[mask] = irrig_color

                # Surrounding corners = different (drier) crop
                corner_color = CROPS[np.random.choice([3, 4, 5, 7])]
                y0 = max(sy + 1, 0)
                y1 = min(sy + section_size - 1, HEIGHT - 1)
                x0 = max(sx + 1, 0)
                x1 = min(sx + section_size - 1, WIDTH - 1)
                # Only fill corners (outside circle)
                corner_mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
                corner_mask[y0:y1, x0:x1] = True
                corner_mask &= ~mask
                pixels[corner_mask] = corner_color

    # Draw section roads (dirt roads between sections)
    for sy in range(0, HEIGHT, section_size):
        # Horizontal roads
        road_y = min(sy, HEIGHT - 1)
        pixels[max(road_y - 0, 0):min(road_y + 1, HEIGHT), :] = ROAD_COLOR
    for sx in range(0, WIDTH, section_size):
        # Vertical roads
        road_x = min(sx, WIDTH - 1)
        pixels[:, max(road_x - 0, 0):min(road_x + 1, WIDTH)] = ROAD_COLOR

    # Draw major highways (every ~6 miles = every 6 sections)
    highway_interval = section_size * 6
    for sy in range(0, HEIGHT, highway_interval):
        pixels[max(sy - 1, 0):min(sy + 2, HEIGHT), :] = PAVED_ROAD_COLOR
    for sx in range(0, WIDTH, highway_interval):
        pixels[:, max(sx - 1, 0):min(sx + 2, WIDTH)] = PAVED_ROAD_COLOR

    # Add scattered farmsteads (small clusters near road intersections)
    for sy in range(section_size, HEIGHT - section_size, section_size):
        for sx in range(section_size, WIDTH - section_size, section_size):
            if np.random.random() < 0.08:
                # Farmstead: small building cluster + shelterbelt
                fx = sx + np.random.randint(-5, 6)
                fy = sy + np.random.randint(-5, 6)
                # Buildings (2-4 pixels)
                bw = np.random.randint(2, 4)
                bh = np.random.randint(2, 4)
                pixels[max(fy, 0):min(fy + bh, HEIGHT),
                       max(fx, 0):min(fx + bw, WIDTH)] = BUILDING_COLOR
                # Shelterbelt (row of trees)
                tx = fx - 2
                pixels[max(fy - 1, 0):min(fy + bh + 2, HEIGHT),
                       max(tx, 0):min(tx + 1, WIDTH)] = TREE_COLOR

    # Convert to PIL image
    img = Image.fromarray(pixels, 'RGB')

    # Apply slight blur for smoother aerial look
    img = img.filter(ImageFilter.GaussianBlur(radius=0.5))

    # Add subtle noise for terrain texture variation
    noise = np.random.normal(0, 3, (HEIGHT, WIDTH, 3)).astype(np.int16)
    result = np.clip(np.array(img).astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(result, 'RGB')

    return img


if __name__ == '__main__':
    from pathlib import Path
    output = Path(__file__).resolve().parent / 'kansas_terrain.png'
    print("Generating Kansas farmland terrain texture...")
    print(f"  Size: {WIDTH}x{HEIGHT}")
    print(f"  Scale: ~100 ft/pixel (~67nm coverage per tile)")
    img = generate_terrain()
    img.save(str(output), quality=95)
    print(f"  Saved to: {output}")
    print(f"  File size: {output.stat().st_size / 1024:.0f} KB")
