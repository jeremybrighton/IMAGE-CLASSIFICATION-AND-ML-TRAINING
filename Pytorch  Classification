import os
import sys
from collections import Counter

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader, random_split
from torchinfo import summary
from torchvision import datasets, transforms
from tqdm.notebook import tqdm

torch.backends.cudnn.deterministic = True



print("Platform:", sys.platform)
print("Python version:", sys.version)
print("---")
print("matplotlib version:", matplotlib.__version__)
print("pandas version:", pd.__version__)
print("PIL version:", PIL.__version__)
print("torch version:", torch.__version__)
print("torchvision version:", torchvision.__version__)



if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Using {device} device.")




class ConvertToRGB:
    def __call__(self, img):
        if img.mode != "RGB":
            img = img.convert("RGB")
        return img



transform = transforms.Compose(
    [
        ConvertToRGB(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ]
)


data_dir = 'data_p1/data_multiclass/' 
train_dir = os.path.join(data_dir, 'train')


print("Will read data from", train_dir)



print("Classes:")
print(dataset.classes)
print(f"That's {len(dataset.classes)} classes")
print()
print("Tensor shape for one image:")
print(dataset[0][0].shape)



batch_size = 32
dataset_loader = DataLoader(dataset, batch_size=batch_size)

# Get one batch
first_batch = next(iter(dataset_loader))

print(f"Shape of one batch: {first_batch[0].shape}")
print(f"Shape of labels: {first_batch[1].shape}")





def get_mean_std(loader):
    """Computes the mean and standard deviation of image data.

    Input: a `DataLoader` producing tensors of shape [batch_size, channels, pixels_x, pixels_y]
    Output: the mean of each channel as a tensor, the standard deviation of each channel as a tensor
            formatted as a tuple (means[channels], std[channels])"""

    channels_sum, channels_squared_sum, num_batches = 0, 0, 0
    for data, _ in tqdm(loader, desc="Computing mean and std", leave=False):
        channels_sum += torch.mean(data, dim=[0, 2, 3])
        channels_squared_sum += torch.mean(data**2, dim=[0, 2, 3])
        num_batches += 1
    mean = channels_sum / num_batches
    std = (channels_squared_sum / num_batches - mean**2) ** 0.5

    return mean, std




mean, std = get_mean_std(dataset_loader)

print(f"Mean: {mean}")
print(f"Standard deviation: {std}")




transform_norm = transforms.Compose(
    [
        ConvertToRGB(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]
)





norm_dataset = datasets.ImageFolder(root=train_dir, transform=transform_norm)

norm_loader = DataLoader(dataset=norm_dataset, batch_size=32)




norm_mean, norm_std = get_mean_std(norm_loader)

print(f"Mean: {norm_mean}")
print(f"Standard deviation: {norm_std}")



1 / 3 - 1 / 5 - 2 / 15


# Important, don't change this!
g = torch.Generator()
g.manual_seed(42)

train_dataset, val_dataset = random_split(norm_dataset, [0.8, 0.2])

length_train = len(train_dataset)
length_val = len(val_dataset)
length_dataset = len(norm_dataset)
percent_train = np.round(100 * length_train / length_dataset, 2)
percent_val = np.round(100 * length_val / length_dataset, 2)

print(f"Train data is {percent_train}% of full data")
print(f"Validation data is {percent_val}% of full data")



def class_counts(dataset):
    c = Counter(x[1] for x in tqdm(dataset))
    class_to_index = dataset.dataset.class_to_idx
    return pd.Series({cat: c[idx] for cat, idx in class_to_index.items()})



train_class_distributions = class_counts(train_dataset)

train_class_distributions



# Create a bar plot from train_class_distribution
train_class_distributions.sort_values().plot(kind='bar')

# Add axis labels and title
plt.xlabel("Class Label")
plt.ylabel("Frequency [count]")
plt.title("Class Distribution in Training Set");



# Get the class distribution
validation_class_distributions = class_counts(val_dataset)

# Create a bar plot from train_class_distribution
validation_class_distributions.sort_values().plot(kind='bar')

# Add axis labels and title
plt.xlabel("Class Label")
plt.ylabel("Frequency [count]")
plt.title("Class Distribution in Validation Set");


fig, ax = plt.subplots(figsize=(12, 5))

# Set width and positions for bars
import numpy as np
width = 0.35
classes = train_class_distributions.sort_values().index
x = np.arange(len(classes))

# Plot both on same graph
ax.bar(x - width/2, train_class_distributions[classes], width, label='Training')
ax.bar(x + width/2, validation_class_distributions[classes], width, label='Validation')

ax.set_xlabel("Class Label")
ax.set_ylabel("Frequency [count]")
ax.set_title("Class Distribution in Training vs Validation Set")
ax.set_xticks(x)
ax.set_xticklabels(classes, rotation=45, ha='right')
ax.legend()

plt.tight_layout()
plt.show()




# Important, don't change this!
g = torch.Generator()
g.manual_seed(42)


batch_size = 32

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

val_loader = DataLoader(val_dataset, batch_size=batch_size)

single_batch = next(iter(train_loader))[0]
print(f"Shape of one batch: {single_batch.shape}")



sample_confidence = torch.tensor([0.13, 0.01, 0.02, 0.12, 0.10, 0.34, 0.16, 0.12])


classes = norm_dataset.classes

class_number = torch.argmax(sample_confidence)
prediction = classes[class_number]

print(f"This image is a {prediction}")



model_seq = torch.nn.Sequential()



conv1 = torch.nn.Conv2d(in_channels=3, out_channels=16, kernel_size=(3, 3), padding=1)
model_seq.append(conv1)




 test_batch = next(iter(train_loader))[0]




batch_shape = test_batch.shape
print(f"Batch shape: {batch_shape}")



first_step_out = model_seq(test_batch)


first_step_shape = first_step_out.shape
print(f"Shape after first convolution layer: {first_step_shape}")




model_seq.append(torch.nn.ReLU())


max_pool1 = torch.nn.MaxPool2d(kernel_size=(2, 2), stride=2)
model_seq.append(max_pool1)



max_pool_out = model_seq(test_batch)
max_pool_shape = max_pool_out.shape

print(f"Shape after first max pool: {max_pool_shape}")



second_conv = torch.nn.Conv2d(in_channels=16, out_channels=32, kernel_size=(3, 3), padding=1)
second_pool = torch.nn.MaxPool2d(kernel_size=(2,2), stride=2)
model_seq.append(second_conv)
model_seq.append(torch.nn.ReLU())
model_seq.append(second_pool)




second_set_out = model_seq(test_batch)
second_set_shape = second_set_out.shape
print(f"Shape after second max pool: {second_set_shape}")



conv3 = torch.nn.Conv2d(32, 64, 3, padding=1)
max_pool3 = torch.nn.MaxPool2d(2)
model_seq.append(conv3)
model_seq.append(torch.nn.ReLU())
model_seq.append(max_pool3)




third_set_out = ...
third_set_shape = ...

print(f"Shape after third max pool: {third_set_shape}")



model_seq.append(torch.nn.Flatten())


64 * 28 * 28


flat_out = ...
flat_shape = ...

print(f"Shape after flattening: {flat_shape}")


linear1 = torch.nn.Linear(in_features=50176, out_features=500)
model_seq.append(linear1)


model_seq.append(torch.nn.ReLU())


linear_out = model_seq(test_batch)
linear_shape = linear_out.shape

print(f"Shape after linear layer: {linear_shape}")



output_layer = torch.nn.Linear(500, 8)
model_seq.append(output_layer)



model_seq(test_batch).shape


# Important! Don't change this
torch.manual_seed(42)
torch.cuda.manual_seed(42)

model = torch.nn.Sequential()

conv1 = torch.nn.Conv2d(in_channels=3, out_channels=16, kernel_size=(3, 3), padding=1)
max_pool1 = torch.nn.MaxPool2d(kernel_size=(2, 2), stride=2)
model.append(conv1)
model.append(torch.nn.ReLU())
model.append(max_pool1)

conv2 = torch.nn.Conv2d(in_channels=16, out_channels=32, kernel_size=(3, 3), padding=1)
max_pool2 = torch.nn.MaxPool2d(kernel_size=(2, 2), stride=2)
model.append(conv2)
model.append(torch.nn.ReLU())
model.append(max_pool2)

conv3 = torch.nn.Conv2d(32, 64, 3, padding=1)
max_pool3 = torch.nn.MaxPool2d(2)
model.append(conv3)
model.append(torch.nn.ReLU())
model.append(max_pool3)

model.append(torch.nn.Flatten())
model.append(torch.nn.Dropout())

linear1 = torch.nn.Linear(in_features=50176, out_features=500)
model.append(linear1)
model.append(torch.nn.ReLU())
model.append(torch.nn.Dropout())

output_layer = torch.nn.Linear(500, 8)
model.append(output_layer)



height, width = 224, 224
summary(model, input_size=(batch_size, 3, height, width))



from training import predict, train


loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
model.to(device)



train(model, 
      optimizer,
      loss_fn, 
      train_loader, 
      val_loader, 
      epochs=8, 
      device=device
     )



model = torch.load("model/load/trained_model.pth", weights_only=False)



probabilities = predict(model, val_loader, device)
predictions = torch.argmax(probabilities, dim=1)



predictions



targets = []

for _, labels in tqdm(val_loader):
    targets.extend(labels.tolist())


targets[:10]


cm = confusion_matrix(targets, predictions.cpu())
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
disp.plot(cmap=plt.cm.Blues, xticks_rotation="vertical")
plt.show();




test_dir = os.path.join(data_dir, "test")

# Read the CSV file
id_file_location = os.path.join(test_dir, 'test_features.csv')
df_ids = pd.read_csv(id_file_location)

df_ids.head()



test_image_location = df_ids.iloc[0, 1]
test_image_location


test_image_path = os.path.join(test_dir, test_image_location)
test_image = PIL.Image.open(test_image_path)
test_image



test_image_trans = transform_norm(test_image)
test_image_trans.shape



test_unsqueeze = test_image_trans.unsqueeze(0)
test_unsqueeze.shape



print(dataset.classes)


test_image_cuda = test_unsqueeze.to(device)
test_out = model(test_image_cuda)
test_out


test_softmax = torch.nn.functional.softmax(test_out, dim=1)
test_softmax


test_softmax.sum( )


pd.DataFrame(test_softmax.tolist())


df_ids.head()



test_df = pd.DataFrame(test_softmax.tolist())
test_df.columns = dataset.classes
test_df



image_id = df_ids.iloc[0, 0]
test_df.index = [image_id]
test_df



model.to(device)


def file_to_confidence(file_path, image_id):
    image = PIL.Image.open(file_path)
    transformed = transform_norm(image)
    unsqueezed = transformed.unsqueeze(0)
    image_cuda = unsqueezed.to(device)

    model.eval()
    with torch.no_grad():
        model_raw = model(image_cuda)
        confidence = torch.nn.functional.softmax(model_raw, dim=1)

    conf_df = pd.DataFrame(confidence.tolist())
    conf_df.columns = dataset.classes
    conf_df.index = [image_id]

    return conf_df



image_id


file_to_confidence(test_image_path, image_id)


# STOP  run this first before anything else
print(df_ids.head())
print(df_ids.columns)
print(df_ids.dtypes)

# also check what folders exist
import os
print(os.listdir())



confidence_df = pd.concat([
    file_to_confidence(
        os.path.join(test_dir, row.filepath),
        row.id
    )
    for row in df_ids.itertuples()
])

print(confidence_df.shape)
print(confidence_df.head())


confidence_df.to_csv("submission.csv")


torch.save(model, "model/deepnet")
