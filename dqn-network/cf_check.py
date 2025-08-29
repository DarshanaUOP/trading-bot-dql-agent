import tensorflow as tf

print("--- TF Version ---")
print(tf.__version__)

print("\n--- Python and CUDA Configs ---")
from tensorflow.python.client import device_lib
def get_available_devices():
    local_device_protos = device_lib.list_local_devices()
    return [x.name for x in local_device_protos]
print(get_available_devices())

import tensorflow as tf
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
