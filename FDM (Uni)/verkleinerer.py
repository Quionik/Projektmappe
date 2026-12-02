from PIL import Image

img = Image.open("input.jpg")
img_small = img.resize((100, 100), Image.Resampling.LANCZOS)
img_small.save("smaller.jpg")