from PIL import Image
image = Image.open("data\\raw\\images\\new_renamed_train_0.png").convert("RGB")
print(image.size)