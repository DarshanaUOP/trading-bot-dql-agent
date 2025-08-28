### Run this in Ubuntu 25.04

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