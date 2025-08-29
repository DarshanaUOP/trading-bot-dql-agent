# Run Code in Ubuntu 25.04

Ubuntu 25.04 has python 3.13.1 as default.

and my NVIDIA 940MX supports tensorFlow 2.10.1

hence we need to downgrade python version to python 3.10.1

but installing python will couse to the system

because of that, we need to build and install python 3.10.13 from scratch.

Here are the general steps to follow:

1. Install build dependencies:

    `sudo apt update`

    `sudo apt install build-essential zlib1g-dev libncurses5-dev libgdbm-dev libnss3-dev libssl-dev libreadline-dev libffi-dev libsqlite3-dev wget`

2. Download Python 3.10 source code:
    `wget https://www.python.org/ftp/python/3.10.13/Python-3.10.13.tgz`
    The latest Python 3.10 version at the time of writing is 3.10.13. You can find the latest version on the official Python website.

3. Extract the archive:
    
    `tar -xf Python-3.10.13.tgz`
    
    `cd Python-3.10.13`

4. Configure and compile:

    - `./configure --enable-optimizations`
    - `make -j $(nproc)`

5. Install Python 3.10:
  
    `sudo make altinstall`

    Using altinstall is crucial, as it installs Python 3.10 alongside your system's Python 3.13 without overwriting the default python3 command. This prevents breaking system packages.

After completing these steps, you can create a virtual environment with `python3.10 -m venv venv310` and install TensorFlow 2.10.1 as described in the previous response.

NOTE: This version of ubuntu 25.04 has more higher versions than my GPU required. hence, the OS downgraded to Ubuntu 20.04 LTS.

# Run Code in Ubuntu 20.04 LTS

The NVIDIA GeForce 940MX has a CUDA Compute Capability of 5.0 (Maxwell architecture). For this GPU and Ubuntu 20.04, the best CUDA versions are 11.4 and 11.8.

The NVIDIA GeForce 940MX has a CUDA Compute Capability of 5.0 (Maxwell architecture). For this GPU and Ubuntu 20.04, the best CUDA versions are 11.4 and 11.8.

Why These Versions?

- Compute Capability (CC) 5.0: This is the most crucial factor. CUDA versions are designed to support a range of compute capabilities. While newer versions might offer some backward compatibility, the official and most stable support for older hardware like the 940MX often ends with a specific CUDA release.

- CUDA 11.x: This series, particularly versions 11.4 and 11.8, fully supports the Maxwell architecture (CC 5.0).

- Driver Compatibility: CUDA Toolkit installations come with a compatible driver. The drivers that work well with the 940MX (such as the 470 series) are readily available and stable on Ubuntu 20.04. Newer drivers (for CUDA 12.x) sometimes drop support for older GPUs, so sticking to the 11.x series avoids potential issues.

Summary of CUDA Compatibility

- Compute Capability: 5.0

- Best CUDA Versions: 11.4, 11.8

- Operating System: Ubuntu 20.04 LTS

Choosing a version within the recommended range ensures that you'll have a stable environment for developing and running CUDA-accelerated applications without running into compatibility issues with your specific hardware.

# instructions to install cuda 11.4 in Ubuntu 20.04

Installing CUDA 11.4 on Ubuntu 20.04 requires a specific sequence of steps to ensure proper driver and toolkit compatibility. Using the runfile installer from the NVIDIA website is often the most reliable method for a clean installation.

__Step 1: Pre-installation Cleanup__

First, remove any existing NVIDIA drivers or CUDA installations to prevent conflicts.

1. Open a terminal by pressing Ctrl + Alt + T.

2. Purge any previous NVIDIA packages:

    ```
    sudo apt-get --purge remove "*nvidia*"
    sudo apt-get --purge remove "*cuda*"
    ```
3. Clean up the system and remove unused packages:

    ```
    sudo apt-get autoremove
    sudo apt-get autoclean
    ```
4. Reboot your system to ensure all driver modules are unloaded.

__Step 2: Install Required Dependencies__

Ensure you have the necessary system packages for compilation.

```
sudo apt-get update
sudo apt-get install -y build-essential
sudo apt-get install -y libxmu-dev libxi-dev libglu1-mesa libglu1-mesa-dev
```

__Step 3: Download the CUDA 11.4 Runfile__

Download the official CUDA 11.4 installer from the NVIDIA website.

1. Go to the NVIDIA CUDA Toolkit Archive page.

2. Select CUDA Toolkit 11.4.x. The latest update is usually best.

3. Choose the following options:

    - Operating System: Linux

    - Architecture: x86_64

    - Distribution: Ubuntu

    - Version: 20.04

    Installer Type: runfile (local)

4. Copy the `wget` command provided on the page and run it in your terminal. For example, the command will look similar to this:

```
wget https://developer.download.nvidia.com/compute/cuda/11.4.3/local_installers/cuda_11.4.3_470.82.01_linux.run
```

__Step 4: Run the Installer__

Now, execute the downloaded runfile.

1. Make the runfile executable:

    ```
    chmod +x cuda_11.4.3_470.82.01_linux.run
    ```
2. Run the installer with `sudo`. This will launch a command-line interface installer.

    ```
    sudo sh cuda_11.4.3_470.82.01_linux.run
    ```
3. Follow the on-screen prompts:

    - Read and accept the EULA.

    - The installer will present a list of components. Press `Enter` on the `Driver` option to deselect it. You want to install the CUDA Toolkit but manage the drivers separately to avoid potential conflicts. .

    - Important: If a driver is already installed on your system, the CUDA installer might attempt to overwrite it, leading to issues. Deselecting it during this step is a safe practice.

    - Proceed with the installation of the Toolkit and Samples.

    - The installer will show a summary of what's being installed. Verify that the Driver option is marked as `Not Selected`.

    - Complete the installation.

__Step 5: Configure Environment Variables__

For the system to find the CUDA compiler and libraries, you need to add them to your environment variables.

1. Open your .bashrc file in a text editor:
    ```
    nano ~/.bashrc
    ```
2. Add the following lines to the end of the file:
    ```
    export PATH=/usr/local/cuda-11.4/bin${PATH:+:${PATH}}
    export LD_LIBRARY_PATH=/usr/local/cuda-11.4/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
    ```
    _Note: If you have a different CUDA version or a symlink at /usr/local/cuda, you might need to adjust the path._

3. Save the file and exit the editor (`Ctrl+X`, then `Y`, then `Enter`).
4. Apply the changes by reloading the .bashrc file:
    ```
    source ~/.bashrc
    ```

__Step 6: Verify the Installation__

Confirm that CUDA is correctly installed and accessible.

1. Check the driver status:
    ```
    nvidia-smi
    ```
    _This command should show a table with your GPU information and the CUDA Version supported by the driver._

2. Verify the CUDA compiler version:
    ```
    nvcc --version
    ```
If `nvidia-smi` not supported:

1. Remove all existing NVIDIA components:
    ```
    sudo apt-get --purge remove "*nvidia*"
    sudo apt-get --purge remove "*cuda*"
    sudo apt-get autoremove
    ```

2. Install the correct driver: For your GeForce 940MX on Ubuntu 20.04, the recommended driver is version 470.

    ```
    sudo add-apt-repository ppa:graphics-drivers/ppa
    sudo apt update
    sudo apt install nvidia-driver-470
    ```

3. Reboot your system for the changes to take effect:

    ```
    sudo reboot
    ```
## Setup python compatibility

Issue:

```
Could not create cudnn handle: CUDNN_STATUS_NOT_INITIALIZED
Possibly insufficient driver version: 470.256.2
```

__Causes__

1. Driver too old for your CUDA/cuDNN build

    - Your driver is 470.256.2, which is very old (released years ago).

    - Newer TensorFlow builds expect CUDA 11.8+ and NVIDIA driver ≥ 520.

    - With driver 470, TensorFlow will try to use CUDA but fail on cuDNN init.

2. Mismatch between TensorFlow, CUDA, cuDNN versions

    - TensorFlow 2.10 was the last version supporting GPU via pip.

    - Later versions (2.11+) require building from source or use of special wheels, and they depend on newer CUDA/cuDNN.

3. GPU is very limited (940MX)

    - Only 2GB VRAM, Compute Capability 5.0.

    - cuDNN might fail if memory is too tight, but here it’s mainly a driver/CUDA mismatch.

__✅ Fix Options__

Option 1 (Best chance): Use TensorFlow 2.10 with CUDA 11.2 + cuDNN 8.1

Worked with my GPU and old driver.

Steps:

```
# First uninstall current TF
pip uninstall tensorflow tensorflow-gpu -y

# Install TensorFlow 2.10 (last GPU supported pip wheel)
pip install tensorflow==2.10.*

# Make sure you have CUDA 11.2 and cuDNN 8.1 installed
```
