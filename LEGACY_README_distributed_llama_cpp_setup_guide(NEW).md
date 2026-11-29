# Distributed `llama.cpp` Setup: Docker Container CUDA Master + Android Vulkan RPC Workers

This guide covers building the custom CUDA + RPC container on a server with a CUDA enabled GPU and compiling the Vulkan-accelerated RPC worker on Android phones via Termux.

> **Important:** `llama.cpp`'s RPC protocol is strictly commit-locked. The Docker container and every Android phone worker must be compiled from the **exact same `llama.cpp` git commit hash**. This guide details how to syncronize `llama.cpp` between both kinds of devices.

---

## Part 1: Docker Container Master Setup

### 1. Create the Models Dataset and Download `.gguf` Weights
1. In the TrueNAS UI, go to **Datasets**, select the desired pool to store models, and create a dataset structure there..
2. Open the TrueNAS **Shell** (or SSH in), elevate to `root`, and navigate to the desired pool:
   ```bash
   sudo -i
   cd /mnt/{dataset}/{structure}/{made}/{during}/{step}/{1.1}
   ```
- `sudo -i` gives the active terminal session **root permissions** to execute commands.
- `cd` **moves** the terminal session into the inputted directory.
3. **Download** your quantized `.gguf` model(s) and set world-readable **permissions** so the container can traverse the directories properly (below are example models but any .gguf models can be used assuming the hardware can handle it):
   ```bash
   # Lightweight 1B model (~771 MB) for testing single-phone connectivity
   wget -O Llama-3.2-1B-Instruct-Q4_K_M.gguf https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf

   # Full 30B MoE model (~18 GB) for multi-phone cluster inference
   wget -O Qwen3-30B-A3B-Q4_K_M.gguf https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf

   # Allow container user traversal and read access
   chmod -R a+rX /mnt/app_pool/phone-llama
   ```
- `wget` **downloads** a file from the inputted url. The `-O` flag specifies the **name** of the file being downloaded.
- `chmod` gives **permissions** to the inputted directory. The `-R` flag applies the permissions **recursively** to each file/directory within the inputted directory. The `a+rw` flag gives all users **read** and **write** permissions. 

### 2. Build the Custom `llama-rpc-cuda` Docker Image
The official `ghcr.io/ggml-org/llama.cpp:server-cuda` image **does not** include RPC support (`-DGGML_RPC=ON`) and can fail CUDA forward-compatibility checks on TrueNAS drivers. **Build a local image** targeted to the CUDA enabled GPU:

```bash
mkdir -p /mnt/{dataset}/{structure}/{made}/{during}/{step}/{1.1}/build && cd /mnt/{dataset}/{structure}/{made}/{during}/{step}/{1.1}/build

cat << 'EOF' > Dockerfile
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04
RUN apt-get update && apt-get install -y git cmake build-essential
RUN git clone --depth 1 https://github.com/ggml-org/llama.cpp /app && cd /app && \
    cmake -B build \
      -DGGML_CUDA=ON \
      -DGGML_RPC=ON \
      -DBUILD_SHARED_LIBS=OFF \
      -DCMAKE_CUDA_ARCHITECTURES={desired target compute capability} && \
    cmake --build build --config Release -j $(nproc) --target llama-server
ENTRYPOINT ["/app/build/bin/llama-server"]
EOF

docker build -t llama-rpc-cuda:latest .
```
- `mkdir` **makes** the inputted **directory** where the current terminal session lives. The `-p` flag **creates** any necessary **parent directories** that are not already created to accomplish the full inputted directory.
- `cat << 'EOF' > Dockerfile` denotes the beginning of a "heredoc" where everything between this line and the `EOF` line are **written into a file** named `Dockerfile`.
- `FROM` sets the **base Docker image** to be used and modified.
- `RUN` **runs commands** within the base docker image. Here the commands `apt-get update` and `apt-get install` **update** the Docker image and **install** the inputted **programs** `git`, `cmake`, `build-essential`. These tools will be used to clone a git repository and generate the custom build. The `-y` flag inputs "YES" when the `apt-get install` commands asks for user input.
- `RUN` runs commands like the previous line. The `git clone` command **downloads** the **repository** at the inputted URL into the inputted directory. The `--depth 1` flag specifies to download only the **latest commit** from the repository.
- `cmake -B build` generates the **custom build** in a new `build` directory with the `-B` flag. The **flags** below it are **changes** being made in the build process. `-DGGML_CUDA=ON` enables CUDA GPU acceleration, `DGGML_RPC=ON` enables the GGMP RPC backend, allowing `llama.cpp` to offload layers of an LLM to a remote GPU over the network, `-DBUILD_SHARED_LIBS=OFF` statically links everything in the final binary so there are no `.so` files that need to be copied seperatly during runtime. `DCMAKE_CUDA_ARCHITECTURES={desired target compute capability}` enables the targeted compute capability corresponding to the desired GPU. For example "86" corresponds to NVIDIA RTX 3000 series GPUs. **To find other target compute capability** inputs, reference the **official NVIDIA lookup table** at "https://developer.nvidia.com/cuda/gpus".
- `cmake --build build --config Release -j $(nproc) --target llama-server` **complies** the release mode to use all available CPU cores, while building only the `llama-server` HTTP target.
- `ENTRYPOINT ["/app/build/bin/llama-server"]` sets the containers **default command**. This **starts** the `llama-server` right when the `docker run` command is ran on the host TrueNAS system.
- `docker build -t llama-rpc-cuda:latest` **builds a docker image** and calls it "llama-rpc-cuda and gives it a tag "latest" using the `-t` flag."

### 3. Record the Exact `llama.cpp` Commit Hash
Run the built binary to **get** its **git commit hash**. This exact hash will be checked out on every phone:
```bash
docker run --rm llama-rpc-cuda:latest --version
```
- `docker run` **Creates a container** from the image that was made in part 1 step 2 (llama-rpc-cuda:latest). The `--rm` flag removes the containers filesystem when it exits, and the `--version` argument outputs the build version and exits immediately.

**Copy the commit hash** printed in the `version: XXXX (COMMIT_HASH)` format.

---

## Part 2: Android Phone Worker Setup (Termux + Vulkan)

Install **Termux** from F-Droid or GitHub (avoid the outdated Google Play Store build), then run the steps below on each phone.

### 1. Enable Wake Lock and Optional SSH Access
Keeping a **wake lock** prevents Android from throttling the CPU/GPU or killing the network socket while the screen is off:
```bash
termux-wake-lock
pkg update && pkg upgrade -y

# Optional: Enable SSH (port 8022) to run the remaining commands from a PC
pkg install -y openssh termux-services
```
Restart the phone
```bash
passwd
sshd
whoami
ip addr show wlan0 | grep "inet "
```
- `termux-wake-lock` starts a **wake lock** on the phone.
- `pkg update && pkg upgrade -y` are 2 commands to **retrive** and **apply updates** to the phones packages. The `-y` flag works the same as previously.
- `pkg install -y openssh` **installs ssh and termux-services** on the phone. This is recommended so that the commands listed here can be copied and pasted into the SSH instance without manually typing them on each phone. `termux-services`
- `passwd` is an `openssh` command that prompts the user to input a password to be used as the **users password** when SSHing into the phone from a client PC.
- `sshd` **begins** the **SSH** daemon on the phone.
- `whoami` displays the phones **default username**. This will be the user used by SSH.
- `ip addr show wlan0` outputs the **IP address** tied to the wireless NIC within the phone to the terminal. `grep "inet "` outputs the line "inet " is found in. This line will include an IP address that can be used to remotely access the phone.  

The phone can be remotely accessed via the following SSH command on a client PC:
```
ssh -p 8022 {IP address outputted on the phone}:{output of the whoami command}
```
From now on, any commands to be ran on the phone can be ran within the SSH instance on the client PC instead.

### 2. Install Build Tools, Vulkan Packages, and Mesa Turnip Driver
Qualcomm's stock Android Adreno Vulkan driver crashes with `vk::Device::createComputePipeline: ErrorUnknown` on `Q4_K` quantized shaders. Installing Termux's open-source **Mesa Turnip** driver (`mesa-vulkan-icd-freedreno`) resolves this while keeping full GPU acceleration:
```bash
pkg install -y git cmake clang ninja vulkan-headers vulkan-loader-android python x11-repo
pkg install -y mesa-vulkan-icd-freedreno
```
*(Note: If a phone uses a non-Qualcomm GPU such as ARM Mali or Samsung Xclipse, skip `mesa-vulkan-icd-freedreno` and use the stock Android Vulkan loader in Step 5.)*

### 3. Build `glslc` and Install `SPIRV-Headers`
`ggml-vulkan` requires `glslc` to compile shaders and the standalone `SPIRV-Headers` CMake config:
```bash
git clone https://github.com/google/shaderc.git ~/shaderc
cd ~/shaderc && ./utils/git-sync-deps
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSHADERC_SKIP_TESTS=ON
cmake --build build --target glslc_exe -j$(nproc)

# Install header-only SPIRV-Headers into Termux $PREFIX so CMake finds it
cd ~/shaderc/third_party/spirv-headers
cmake -B build -DCMAKE_INSTALL_PREFIX=$PREFIX
cmake --install build
```

### 4. Clone `llama.cpp`, Apply Android Vulkan Fix, and Compile `ggml-rpc-server`
Two Termux-specific adjustments are required so `ggml-rpc-server` compiles and runs without crashing:
1. **Disable `buffer_device_address`:** Android's Vulkan loader leaves `vkGetBufferDeviceAddress` null on Adreno devices, causing a `SIGSEGV` at `0x0` during model buffer allocation.
2. **Set `Vulkan_INCLUDE_DIR=$PREFIX/include/c++/v1`:** Prevents Termux's Clang 21 from searching C headers before C++ `libc++` headers.

Replace `COMMIT_HASH` below with the exact commit hash from Part 1, Step 3:
```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp
git fetch --depth 50 origin master
git checkout COMMIT_HASH

# Disable buffer_device_address to prevent Android Vulkan null-pointer segfaults
python3 -c '
import re
p = "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
s = open(p).read()
s_new, n = re.subn(r"(device->buffer_device_address\s*=\s*)[^;]+;", r"\1false;", s)
assert n > 0, "Assignment not found"
open(p, "w").write(s_new)
print(f"Disabled buffer_device_address in {n} place(s)")
'

cmake -B build -G Ninja \
  -DGGML_RPC=ON \
  -DGGML_VULKAN=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DVulkan_INCLUDE_DIR=$PREFIX/include/c++/v1 \
  -DVulkan_GLSLC_EXECUTABLE=$HOME/shaderc/build/glslc/glslc

cmake --build build --config Release --target ggml-rpc-server -j$(nproc)
```

### 5. Start the RPC Worker on the Phone
Start the worker **before** launching or restarting the TrueNAS container:
```bash
termux-wake-lock
cd ~/llama.cpp

# For Qualcomm Adreno GPUs (uses Mesa Turnip driver):
VK_ICD_FILENAMES=$PREFIX/share/vulkan/icd.d/freedreno_icd.aarch64.json ./build/bin/ggml-rpc-server -H 0.0.0.0 -p 50052 -d Vulkan0

# For non-Adreno GPUs (Mali / Xclipse using stock Android Vulkan):
# GGML_VK_DISABLE_COOPMAT=1 ./build/bin/ggml-rpc-server -H 0.0.0.0 -p 50052 -d Vulkan0
```
Verify that `Devices:` lists `Vulkan0` and the server is listening on `0.0.0.0:50052`.

---

## Part 3: Deploy the TrueNAS Custom App

1. In TrueNAS, go to **Apps** -> **Discover Apps** -> **Custom App** (or edit your existing `phone-llama` app).
2. Configure the fields as follows:
   * **Application Name:** `phone-llama`
   * **Image Repository:** `llama-rpc-cuda`
   * **Image Tag:** `latest`
   * **Pull Policy:** `Pull the image if it is not already present on the host.`
3. Under **Container Configuration -> Command**, click **Add** for **each individual token** (do **not** combine a flag and its value in the same box, or `llama-server` will fail with `invalid argument`):
   * Box 1: `-m`
   * Box 2: `/models/Qwen3-30B-A3B-Q4_K_M.gguf` *(or `/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf` for testing)*
   * Box 3: `--host`
   * Box 4: `0.0.0.0`
   * Box 5: `--port`
   * Box 6: `8080`
   * Box 7: `--rpc`
   * Box 8: `192.168.1.240:50052,192.168.1.241:50052` *(comma-separated list of all active phone IPs and ports)*
   * Box 9: `--split-mode`
   * Box 10: `layer`
   * Box 11: `--no-warmup`
   * Box 12: `-ngl`
   * Box 13: `99`
   * Box 14: `-c`
   * Box 15: `4096`
   *(Optional: When testing a small model like `Llama-3.2-1B` that fits entirely on the RTX 3070, add two extra boxes `--tensor-split` and `1,1` to force layers onto the phone. Remove `--tensor-split` for large models so `llama-server` splits layers automatically based on free memory.)*
4. **Network Configuration -> Ports:**
   * **Port Bind Mode:** `Publish port on the host for external access`
   * **Host Port:** `8024`
   * **Container Port:** `8080`
   * **Protocol:** `TCP`
5. **Storage Configuration:**
   * **Type:** `Host Path (Path that already exists on the system)`
   * **Mount Path:** `/models`
   * **Host Path:** `/mnt/app_pool/phone-llama/models`
6. **Resources Configuration:**
   * Check **NVIDIA GeForce RTX 3070** -> **Use this GPU**.
7. Click **Save** to start the container.

---

## Part 4: Verify and Configure the Web UI

1. **Confirm Cluster Handshake:**
   * On each phone, Termux will log ~13 rapid `Accepted client connection` / `Client connection closed` capability probes followed by a persistent `Accepted client connection`.
   * In TrueNAS **Apps -> Installed -> phone-llama -> Logs**, verify that `CUDA0` (RTX 3070) and every `RPC` phone device appear with assigned layer buffers, ending with `server is listening on http://0.0.0.0:8080`.
2. **Disable Web UI Tools for Small Test Models:**
   * Open `http://TRUENAS_IP:8024` in a browser, click the **Settings (gear icon)**, and disable built-in **Tools / MCP** if testing smaller models like `Llama-3.2-1B` so background tool-call turns do not trigger `Stream resume produced no new bytes` errors.

---

## Quick Troubleshooting

* **`Failed to create server socket` on the phone:** A previous `ggml-rpc-server` process is still holding the port or Android has the socket in `TIME_WAIT`. Kill lingering processes with `pkill -9 -f ggml-rpc-server` or increment the port (e.g., `-p 50053`) and update the matching IP:port in TrueNAS `--rpc`.
* **Container fails immediately on startup:** Every IP listed in `--rpc` must already have `ggml-rpc-server` running before TrueNAS boots the container; remove any offline phone IPs from the `--rpc` box.