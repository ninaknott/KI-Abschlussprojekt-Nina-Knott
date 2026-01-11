import os
from PIL import Image

# !!!!! Pfad zum Ordner mit den Originalbildern hier einfügen 
folder_path = ""

# Unterstützte Formate
extensions = ('.jpg', '.jpeg', '.png', '.webp')

for filename in os.listdir(folder_path):
    if filename.lower().endswith(extensions):
        img_path = os.path.join(folder_path, filename)
        img = Image.open(img_path)
        base_name = os.path.splitext(filename)[0]

        img.rotate(20).save(os.path.join(folder_path, f"{base_name}_rot.png"))

        img.transpose(Image.FLIP_LEFT_RIGHT).save(os.path.join(folder_path, f"{base_name}_flip.png"))

        img.transpose(Image.FLIP_TOP_BOTTOM).save(os.path.join(folder_path, f"{base_name}_vflip.png"))

print("Bilder wurden erfolgreich generiert!")