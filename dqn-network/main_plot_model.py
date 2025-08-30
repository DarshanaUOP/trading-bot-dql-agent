import os
# ==== Force TensorFlow to use only CPU ====
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.utils import plot_model

# ==== 1. Load model ====
model_path = "models/model_episode_2.h5"
model = load_model(model_path)

# ==== 2. Print model summary ====
print("\n===== Model Summary =====\n")
model.summary()

# ==== 3. Save architecture diagram ====
plot_model(model,
           to_file="model_architecture.png",
           show_shapes=True,
           show_layer_names=True,
           expand_nested=True,
           dpi=120)
print("\n[+] Saved architecture diagram as model_architecture.png")

# ==== 4. Plot weight distributions ====
print("\n===== Plotting Weights =====\n")
for layer in model.layers:
    weights = layer.get_weights()
    if weights:  # skip layers without weights
        w = weights[0].flatten()
        plt.hist(w, bins=50)
        plt.title(f"Weights Distribution - {layer.name}")
        plt.xlabel("Weight value")
        plt.ylabel("Frequency")
        plt.show()

# ==== 5. Optional: Visualize intermediate activations ====
# Pick a layer name to inspect (not Input layer)
layer_name = model.layers[1].name
intermediate_layer_model = Model(inputs=model.input,
                                 outputs=model.get_layer(layer_name).output)

# Example input (random noise if you don’t have real data)
# If your model expects images, shape like (1, height, width, channels)
sample_input = np.random.rand(1, *model.input_shape[1:])
intermediate_output = intermediate_layer_model.predict(sample_input)

print(f"\n[+] Activation shape from layer '{layer_name}': {intermediate_output.shape}")

# Plot first 10 feature maps if 4D (e.g., CNN feature maps)
if intermediate_output.ndim == 4:
    num_maps = min(10, intermediate_output.shape[-1])
    fig, axes = plt.subplots(1, num_maps, figsize=(15, 5))
    for i in range(num_maps):
        axes[i].imshow(intermediate_output[0, :, :, i], cmap='viridis')
        axes[i].axis("off")
    plt.suptitle(f"Feature Maps from layer {layer_name}")
    plt.show()
